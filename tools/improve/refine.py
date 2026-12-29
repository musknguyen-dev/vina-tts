"""Teaches the model from all its takes, each by how much better it was than the others.

    python refine.py MODEL.safetensors TAKES_FOLDER... OUT.safetensors [--steps N] ...

learn.py compares the clearest with the least clear take of a sentence. This
uses every take: those better than the usual one of their sentence become more
likely, worse ones less (a policy gradient). `Better` is clearer and more alike,
after taking off what comes from speaking slowly. Only the stop and the first
codes of a frame are pushed, as they carry the words; all others are held where
they were by comparing with the model as it was (KL divergence).
"""
import argparse, json, math, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from compress import states
from learn import BOOKS, collate, correct, load


def sentences(folders, like):
    """For every sentence its takes and how much better than usual each was, in standard deviations."""
    voices, groups, out = {}, {}, []
    for f in folders:
        voices.update(json.load(open(f"{f}/voices.json", encoding="utf-8")))
        takes = {(t["line"], t["take"]): t for t in map(json.loads, open(f"{f}/takes.jsonl", encoding="utf-8"))}
        for s in map(json.loads, open(f"{f}/scores.jsonl", encoding="utf-8")):
            groups.setdefault((f, s["line"]), []).append((takes[s["line"], s["take"]], s))
    for g in groups.values():
        # Unusually slow or fast is no way to be clear.
        usual = np.median([s["frames"] for _, s in g])
        g = [(t, s) for t, s in g if s["stopped"] and abs(s["frames"] / usual - 1) < 0.15]
        if len(g) < 4:
            continue
        worth = np.array([s["clear"] + like * s["like"] for _, s in g])
        length = np.array([s["frames"] / usual for _, s in g])
        out.append([[t for t, _ in g], worth - worth.mean(), length - length.mean()])
    w, l = np.concatenate([g[1] for g in out]), np.concatenate([g[2] for g in out])
    slope = np.dot(l, w) / np.dot(l, l)
    spread = (w - slope * l).std()
    print(f"{len(out)} sentences; 10% slower is {slope / 10:+.3f} clearer, spread {spread:.3f}", flush=True)
    return voices, [(t, np.clip((w - slope * l) / spread, -2.5, 2.5)) for t, w, l in out]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model"); p.add_argument("takes", nargs="+"); p.add_argument("out")
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--rate", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch", type=int, default=4, help="sentences a step")
    p.add_argument("--books", type=int, default=4, help="codes of a frame that are pushed, from the first")
    p.add_argument("--gain", type=float, default=1.5, help="how strongly to push")
    p.add_argument("--hold", type=float, default=0.1, help="how strongly to hold on to the model as it was")
    p.add_argument("--like", type=float, default=1.5, help="how much likeness to the voice counts next to clearness")
    a = p.parse_args()
    random.seed(1); torch.manual_seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load(a.model, device)
    made = correct(net, a.rank)
    learn = [q for c in made.values() for q in (c.up, c.down)]
    voices, data = sentences(a.takes, a.like)
    tables = [net.text_embeddings.weight] + [t.weight for t in net.audio_embeddings]
    chances = lambda y: [F.linear(y[:, b], t).float().log_softmax(-1) for b, t in enumerate(tables)]

    def compare(takes, better):
        """How much the change favours the better takes, and how large it is a frame."""
        batch = collate(takes, voices, device)
        want = batch[-1][:, 1:]
        token, code = batch[0][:, 1:][want], batch[1][:, 1:][want]
        of = torch.arange(len(takes), device=device)[:, None].expand_as(want)[want]
        with torch.autocast(device, dtype=torch.bfloat16):
            for c in made.values(): c.on = False
            with torch.no_grad(): old = chances(states(net, batch)[0])
            for c in made.values(): c.on = True
            y, real = states(net, batch)
            new = chances(y)
        change, apart = 0.0, 0.0
        for b in range(BOOKS + 1):
            said = token if b == 0 else code[:, b - 1]
            there = torch.ones_like(real) if b == 0 else real  # the stop has no codes
            apart = apart + ((old[b].exp() * (old[b] - new[b])).sum(1) * there).sum() / len(real)
            if b <= a.books:
                change = change + (new[b] - old[b]).gather(1, said[:, None])[:, 0] * there
        each = torch.zeros(len(takes), device=device).index_add(0, of, change)
        return (torch.tensor(better, device=device, dtype=torch.float) * each).mean(), apart

    opt = torch.optim.AdamW(learn, lr=a.rate, betas=(0.9, 0.95), weight_decay=0.0)
    t0, order, seen = time.time(), [], []
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = a.rate * min(1, (step + 1) / 10) * (0.5 + 0.5 * math.cos(math.pi * step / a.steps))
        for _ in range(a.batch):  # one after the other, to fit in 6 GB
            if not order:
                order = random.sample(range(len(data)), len(data))
            favour, apart = compare(*data[order.pop()])
            ((a.hold * apart - a.gain * favour / 40) / a.batch).backward()
            seen.append((favour.item(), apart.item()))
        nn.utils.clip_grad_norm_(learn, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % 40 == 0:
            f, k = np.mean(seen, 0)
            print(f"step {step + 1}: better takes favoured by {f:+.2f}, {k:.3f} a frame from the model as it was, {time.time() - t0:.0f} s", flush=True)
            seen = []

    with safe_open(a.model, "pt") as f:
        out = {k: f.get_tensor(k) for k in f.keys()}
    for k, c in made.items():
        k = k.replace(".layer.weight", ".weight")
        out[k] = c.weight().detach().to("cpu", out[k].dtype).contiguous()
    save_file(out, a.out, metadata={"format": "pt"})
    print(f"written: {a.out}")


if __name__ == "__main__":
    main()
