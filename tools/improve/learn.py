"""Teaches the model to speak the way of its own best takes.

    python learn.py MODEL.safetensors TAKES_FOLDER OUT.safetensors [--steps N] [--rate R] ...

For every sentence, the clearest take is an example to follow and the least
clear one an example to avoid (direct preference optimisation). Only small
corrections of the weights are learnt (LoRA), so that the model stays what it
is where nothing was wrong. The result has the layout of the original.
"""
import argparse, json, math, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3Model

HIDDEN, BOOKS, CODES, TEXT = 768, 16, 1024, 419
START, END, FRAME, STOP, REFERENCE, STYLE = 3, 4, 5, 6, 7, 16


class Correction(nn.Module):
    """A linear layer that stays as it is, plus a small one that learns."""

    def __init__(self, layer, rank, scale):
        super().__init__()
        self.layer, self.scale, self.on = layer, scale, True
        self.down = nn.Parameter(torch.randn(rank, layer.in_features, device=layer.weight.device) / math.sqrt(rank))
        self.up = nn.Parameter(torch.zeros(layer.out_features, rank, device=layer.weight.device))

    def forward(self, x):
        y = self.layer(x)
        return y + F.linear(F.linear(x, self.down), self.up) * self.scale if self.on else y

    def weight(self):
        return self.layer.weight + self.up @ self.down * self.scale


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(HIDDEN, 3 * HIDDEN, bias=False)
        self.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(96, eps=1e-6), nn.RMSNorm(96, eps=1e-6)

    def forward(self, x):
        b, s, _ = x.shape
        q, k, v = self.qkv(x).reshape(b, s, 3, 8, 96).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(self.q_norm(q), self.k_norm(k), v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).reshape(b, s, HIDDEN))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(HIDDEN, eps=1e-6), nn.RMSNorm(HIDDEN, eps=1e-6)
        self.attn = Attention()
        self.ff_up, self.ff_gate = nn.Linear(HIDDEN, 2048, bias=False), nn.Linear(HIDDEN, 2048, bias=False)
        self.ff_down = nn.Linear(2048, HIDDEN, bias=False)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        y = self.norm2(x)
        return x + self.ff_down(F.silu(self.ff_gate(y)) * self.ff_up(y))


class Acoustic(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Layer()])
        self.slot_pos_emb = nn.Embedding(BOOKS + 1, HIDDEN)
        self.norm = nn.RMSNorm(HIDDEN, eps=1e-6)

    def forward(self, x):
        x = x + self.slot_pos_emb.weight
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic_backbone = Qwen3Model(Qwen3Config(
            vocab_size=TEXT, hidden_size=HIDDEN, num_hidden_layers=12, num_attention_heads=12, num_key_value_heads=4, head_dim=64,
            intermediate_size=3072, max_position_embeddings=1024, rms_norm_eps=1e-6, tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0}, attn_implementation="sdpa"))
        self.text_embeddings = nn.Embedding(TEXT, HIDDEN)
        self.audio_embeddings = nn.ModuleList(nn.Embedding(CODES, HIDDEN) for _ in range(BOOKS))
        self.acoustic_decoder = Acoustic()
        self.xvec_proj = nn.Sequential(nn.Linear(192, HIDDEN), nn.LayerNorm(HIDDEN))

    def forward(self, batch):
        """ln p of every frame of every take: (takes, frames), the stop included."""
        rows, codes, has, mask, speaker, at = batch
        x = self.text_embeddings(rows)
        for b, table in enumerate(self.audio_embeddings):
            x = x + table(codes[:, :, b]) * has[:, :, None]
        x = x + self.xvec_proj(speaker)[:, None]
        h = self.semantic_backbone(inputs_embeds=x[:, :-1], attention_mask=mask[:, :-1].long(), use_cache=False).last_hidden_state
        # The rows that are generated: `at` marks them, each foretold by the one before.
        want = at[:, 1:]
        h, token, code, real = h[want], rows[:, 1:][want], codes[:, 1:][want], has[:, 1:][want]
        parts = [h, self.text_embeddings(token)] + [t(code[:, b]) for b, t in enumerate(self.audio_embeddings[:-1])]
        y = self.acoustic_decoder(torch.stack(parts, 1).to(h.dtype))
        # Codes are only there in frames, not in the stop.
        total = -F.cross_entropy(F.linear(y[:, 0], self.text_embeddings.weight).float(), token, reduction="none")
        for b, table in enumerate(self.audio_embeddings):
            total = total - F.cross_entropy(F.linear(y[:, b + 1], table.weight).float(), code[:, b], reduction="none") * real
        out = torch.zeros(want.shape, device=total.device)
        out[want] = total
        return out


def load(path, device):
    """The network with the weights of a file, or with those given."""
    net = Net()
    if isinstance(path, dict):
        have = {k: v.float() for k, v in path.items() if not k.startswith("heads.")}
    else:
        with safe_open(path, "pt") as f:
            have = {k: f.get_tensor(k).float() for k in f.keys()}
    missing, unknown = net.load_state_dict(have, strict=False)
    assert not unknown and set(missing) == {"semantic_backbone.embed_tokens.weight"}, (missing, unknown)
    return net.to(device).requires_grad_(False)


def correct(net, rank):
    """Lets the attention and feed-forward layers learn."""
    made = {}
    for name, m in list(net.named_modules()):
        if isinstance(m, nn.Linear) and ("backbone" in name or "acoustic" in name):
            parent, _, leaf = name.rpartition(".")
            made[name + ".weight"] = Correction(m, rank, 1.0)
            setattr(net.get_submodule(parent), leaf, made[name + ".weight"])
    return made


def rows_of(t, voices):
    v = voices[t["voice"]]
    text, ref, codes = [STYLE, START, *t["ids"], END], v["reference"], t["codes"]
    rows = text + [REFERENCE] * len(ref) + [FRAME] * len(codes) + [STOP]
    zero = [0] * BOOKS
    return rows, [zero] * len(text) + ref + codes + [zero], [0] * len(text) + [1] * (len(ref) + len(codes)) + [0], len(text) + len(ref), v["speaker"]


def collate(takes, voices, device):
    made = [rows_of(t, voices) for t in takes]
    n = max(len(m[0]) for m in made)
    rows, codes = torch.zeros(len(made), n, dtype=torch.long), torch.zeros(len(made), n, BOOKS, dtype=torch.long)
    has, mask, at = torch.zeros(len(made), n), torch.zeros(len(made), n, dtype=torch.bool), torch.zeros(len(made), n, dtype=torch.bool)
    for i, (r, c, h, p, _) in enumerate(made):
        k = len(r)
        rows[i, :k], codes[i, :k], has[i, :k] = torch.tensor(r), torch.tensor(c), torch.tensor(h, dtype=torch.float)
        mask[i, :k], at[i, p:k] = True, True
    speaker = torch.tensor([m[4] for m in made], dtype=torch.float)
    return [x.to(device) for x in (rows, codes, has, mask, speaker, at)]


def pairs(folder, least, like=0.0, per=1):
    """(best, worst) of the takes of every sentence, if they differ enough; up to `per` for each.

    With `like`, sounding like the voice counts as well: 0.1 more likeness is
    then worth as much as `like` / 10 more clearness."""
    key = lambda t: (t["line"], t["take"])
    takes = {key(t): t for t in map(json.loads, open(f"{folder}/takes.jsonl", encoding="utf-8"))}
    lines = {}
    for s in map(json.loads, open(f"{folder}/scores.jsonl", encoding="utf-8")):
        lines.setdefault(s["line"], []).append(s)
    out = []
    worth = lambda s: s["clear"] + like * s["like"]
    for group in lines.values():
        # Unusually slow or fast is no way to be clear.
        usual = np.median([s["frames"] for s in group])
        fine = sorted((s for s in group if s["stopped"] and abs(s["frames"] / usual - 1) < 0.15), key=worth)
        for _ in range(per):
            # Speaking slowly is the easy way to be clear: the example may not take
            # longer than usual, or every round would be a little slower.
            brisk = [s for s in fine if s["frames"] <= usual]
            if len(fine) < 2 or not brisk:
                break
            good, bad = brisk[-1], fine[0]
            if worth(good) - worth(bad) <= least:
                break
            out.append((takes[key(good)], takes[key(bad)]))
            fine = [s for s in fine if s is not good and s is not bad]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model"); p.add_argument("takes", nargs="+"); p.add_argument("out")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--rate", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--beta", type=float, default=0.1, help="how strongly to hold on to the model as it was")
    p.add_argument("--follow", type=float, default=0.2, help="weight of imitating the good take")
    p.add_argument("--least", type=float, default=0.05, help="smallest difference in clearness that counts")
    p.add_argument("--like", type=float, default=0.0, help="how much likeness to the voice counts next to clearness")
    p.add_argument("--pairs", type=int, default=1, help="most pairs of takes of one sentence")
    a = p.parse_args()
    random.seed(1); torch.manual_seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load(a.model, device)
    made = correct(net, a.rank)
    voices, data = {}, []
    for f in a.takes:
        voices.update(json.load(open(f"{f}/voices.json", encoding="utf-8")))
        data += pairs(f, a.least, a.like, a.pairs)
    learn = [q for c in made.values() for q in (c.up, c.down)]
    print(f"{len(data)} pairs, {sum(q.numel() for q in learn) / 1e6:.1f} M numbers to learn", flush=True)
    half = lambda: torch.autocast(device, dtype=torch.bfloat16)

    def before(takes):
        for c in made.values(): c.on = False
        with torch.no_grad(), half(): y = net(collate(takes, voices, device)).sum(1).cpu()
        for c in made.values(): c.on = True
        return y

    t0 = time.time()
    data.sort(key=lambda d: len(d[0]["ids"]))
    was = []
    for i in range(0, len(data), a.batch):
        g = data[i : i + a.batch]
        y = before([d[0] for d in g] + [d[1] for d in g])
        was += list(zip(y[: len(g)].tolist(), y[len(g) :].tolist()))
    frames = sum(len(d[0]["codes"]) for d in data)
    print(f"as it is: {sum(w[0] for w in was) / frames:.2f} a frame for good takes, "
          f"{sum(w[1] for w in was) / sum(len(d[1]['codes']) for d in data):.2f} for bad ones, {time.time() - t0:.0f} s", flush=True)

    opt = torch.optim.AdamW(learn, lr=a.rate, betas=(0.9, 0.95), weight_decay=0.0)
    order, seen = [], [0.0, 0.0, 0]
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = a.rate * min(1, (step + 1) / 10) * (0.5 + 0.5 * math.cos(math.pi * step / a.steps))
        if len(order) < a.batch:
            order = random.sample(range(len(data)), len(data))
        now = [order.pop() for _ in range(a.batch)]
        g = [data[i] for i in now]
        with half():
            y = net(collate([d[0] for d in g] + [d[1] for d in g], voices, device)).sum(1)
        good, bad = y[: len(g)], y[len(g) :]
        old = torch.tensor([was[i] for i in now], device=device)
        margin = (good - old[:, 0]) - (bad - old[:, 1])
        size = torch.tensor([len(d[0]["codes"]) for d in g], device=device)
        loss = -F.logsigmoid(a.beta * margin).mean() - a.follow * (good / size).mean() / BOOKS
        loss.backward()
        nn.utils.clip_grad_norm_(learn, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        seen = [seen[0] + margin.mean().item(), seen[1] + ((good - old[:, 0]) / size).mean().item(), seen[2] + 1]
        if (step + 1) % 25 == 0:
            print(f"step {step + 1}: margin {seen[0] / seen[2]:.2f}, good takes {seen[1] / seen[2]:+.3f} a frame, {time.time() - t0:.0f} s", flush=True)
            seen = [0.0, 0.0, 0]

    with safe_open(a.model, "pt") as f:
        out = {k: f.get_tensor(k) for k in f.keys()}
    for k, c in made.items():
        k = k.replace(".layer.weight", ".weight")
        out[k] = c.weight().detach().to("cpu", out[k].dtype).contiguous()
    save_file(out, a.out, metadata={"format": "pt"})
    print(f"written: {a.out}")


if __name__ == "__main__":
    main()
