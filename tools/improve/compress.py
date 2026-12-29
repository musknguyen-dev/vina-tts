"""Rounds the weights of the backbone to 4 bits, with as little harm as possible.

    python compress.py MODEL.safetensors TAKES_FOLDER... OUT.safetensors
    vina-tts pack OUT.safetensors speech.vina --precision i4

The folders are made by `vina-tts practice`: 4-bit weights are rounded with
regard to what the network really hears (GPTQ, Frantar et al. 2022), 32 at a
time to a scale of their own. 75 takes are enough for that.
"""
import argparse, json, random
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
from learn import collate, load

BLOCK, LOW, HIGH = 32, -8, 7


def linears(net):
    return {n: m for n, m in net.named_modules() if isinstance(m, nn.Linear) and ("backbone" in n or "acoustic" in n)}


def states(net, batch):
    """What the heads see, the tokens and codes to be foretold, and which rows are frames."""
    rows, codes, has, mask, speaker, at = batch
    x = net.text_embeddings(rows)
    for b, table in enumerate(net.audio_embeddings):
        x = x + table(codes[:, :, b]) * has[:, :, None].to(x.dtype)
    x = x + net.xvec_proj(speaker.to(net.xvec_proj[0].weight.dtype))[:, None]
    h = net.semantic_backbone(inputs_embeds=x[:, :-1], attention_mask=mask[:, :-1].long(), use_cache=False).last_hidden_state
    want = at[:, 1:]
    h, token, code = h[want], rows[:, 1:][want], codes[:, 1:][want]
    parts = [h, net.text_embeddings(token)] + [t(code[:, b]) for b, t in enumerate(net.audio_embeddings[:-1])]
    return net.acoustic_decoder(torch.stack(parts, 1).to(h.dtype)), has[:, 1:][want] > 0


# ---------------------------------------------------------------- rounding

def scale(w):
    """The best scale for every output, by trying many; as exact as it is stored."""
    top = w.gather(1, w.abs().argmax(1, True))
    best = err = None
    for f in torch.linspace(0.55, 1.05, 26).tolist():
        for s in (top / LOW * f, -top / LOW * f):
            s = torch.where(s == 0, torch.full_like(s, 1e-9), s).to(torch.bfloat16).to(w.dtype)
            e = ((w / s).round().clamp(LOW, HIGH) * s - w).square().sum(1, True)
            if best is None:
                best, err = s, e
            else:
                best, err = torch.where(e < err, s, best), torch.where(e < err, e, err)
    return best


def rounded(w, seen, damp=0.01):
    """GPTQ: what rounding one weight spoils, those not yet rounded make good."""
    w, seen = w.clone().float(), seen.clone().double()
    diagonal = seen.diagonal()
    dead = diagonal == 0
    diagonal[dead] = 1
    w[:, dead] = 0
    diagonal.add_(damp * diagonal.mean())
    u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(seen)), upper=True).float()
    out = torch.zeros_like(w)
    for a in range(0, w.shape[1], BLOCK):
        z = a + BLOCK
        now, left, v = w[:, a:z].clone(), torch.zeros_like(w[:, a:z]), u[a:z, a:z]
        s = scale(now)
        for i in range(BLOCK):
            q = (now[:, i : i + 1] / s).round().clamp(LOW, HIGH) * s
            out[:, a + i : a + i + 1] = q
            left[:, i : i + 1] = (now[:, i : i + 1] - q) / v[i, i]
            now[:, i:] -= left[:, i : i + 1] @ v[i : i + 1, i:]
        w[:, z:] -= left @ u[a:z, z:]
    return out


@torch.no_grad()
def inputs(net, names, batches):
    """X^T X of the inputs of every layer."""
    seen = {}

    def add(key, x):
        x = x.float().flatten(0, -2)
        x = x[x.abs().sum(1) > 0]  # not the padding
        seen[key] = seen.get(key, 0) + x.T @ x

    hooks = [net.get_submodule(n).register_forward_hook(lambda m, x, y, n=n: add(n, x[0])) for n in names]
    for batch in batches:
        states(net, batch)
    for h in hooks:
        h.remove()
    return seen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model"); p.add_argument("takes", nargs="+"); p.add_argument("out")
    p.add_argument("--look", type=int, default=150, help="takes to look at while rounding")
    a = p.parse_args()
    random.seed(1), torch.manual_seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    voices, takes = {}, []
    for f in a.takes:
        voices.update(json.load(open(f"{f}/voices.json", encoding="utf-8")))
        takes += [t for t in map(json.loads, open(f"{f}/takes.jsonl", encoding="utf-8")) if t["stopped"]]
    exact = load(a.model, "cpu").half().to(device).eval()
    look = sorted(random.sample(takes, min(a.look, len(takes))), key=lambda t: len(t["ids"]) + len(t["codes"]))
    names = [n for n in linears(exact) if "backbone" in n]
    seen = inputs(exact, names, [collate(look[i : i + 6], voices, device) for i in range(0, len(look), 6)])
    with safe_open(a.model, "pt") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    for n in names:
        tensors[n + ".weight"] = rounded(exact.get_submodule(n).weight, seen.pop(n)).cpu().contiguous()
    save_file(tensors, a.out, metadata={"format": "pt"})
    print(f"written: {a.out}")


if __name__ == "__main__":
    main()
