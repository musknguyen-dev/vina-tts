"""Make mimic.vina, the model that speaks other languages in a cloned voice.

    pip install torch numpy
    python prepare.py FOLDER_OF_MOSS_TTS_NANO OUT
    cargo run --release -p vina-engine --example pack_mimic -- OUT mimic.vina

The folder is a download of https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M
(revision 06763950eac213fec40672af7aed85b025716a59), licence Apache-2.0. Changed:
matrices are rounded to 4 bits with a scale per output and 32 inputs (8 bits in
the small network that spells out the codes), the table of text to 8 bits.
"""
import json, pathlib, re, struct, sys

import torch

source, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out.mkdir(exist_ok=True)


def fields(b):
    """A protocol buffer message: pairs of a number and a value."""
    i = 0

    def number():
        nonlocal i
        r = s = 0
        while True:
            c = b[i]
            i += 1
            r |= (c & 127) << s
            s += 7
            if c < 128:
                return r

    while i < len(b):
        tag = number()
        if tag & 7 == 0:
            v = number()
        elif tag & 7 == 2:
            n = number()
            v = b[i : i + n]
            i += n
        else:
            assert tag & 7 == 5
            (v,) = struct.unpack("<f", b[i : i + 4])
            i += 4
        yield tag >> 3, v


listed = [dict(v) for v in (fields(v) for n, v in fields((source / "tokenizer.model").read_bytes()) if n == 1)]
pieces = [p[1].decode() for p in listed]
first = pieces.index("<0xFF>") + 1
scores = [p.get(2, 0.0) for p in listed[first:]]
# The program joins pieces in the order of the list, and has one per line.
assert first == 271 and all(a > b for a, b in zip(scores, scores[1:])) and not any("\n" in p for p in pieces)
ids = {p: i for i, p in enumerate(pieces)}
signs = ["<user_inst>", "</user_inst>"]


def encode(text):
    text = " ".join(text.split())
    done = []
    for part in re.split("(" + "|".join(signs) + ")", "▁" + text.replace(" ", "▁") if text else ""):
        if part in signs:
            done.append(ids[part])
            continue
        s = list(part)
        while True:
            best = min(((ids.get(s[i] + s[i + 1], 1 << 30), i) for i in range(len(s) - 1)), default=(1 << 30, 0))
            if best[0] == 1 << 30:
                break
            s[best[1] : best[1] + 2] = [s[best[1]] + s[best[1] + 1]]
        done += [ids[p] for p in s]
    return done


# The form the network was trained with.
unused = ("Instruction", "Tokens", "Quality", "Sound Event", "Ambient Sound", "Language")
START, END = ids["<|im_start|>"], ids["<|im_end|>"]
before = [START] + encode("user") + encode("<user_inst> - Reference(s):")
between = encode(" ".join(f"- {u}: None" for u in unused) + " - Text:")
after = encode("</user_inst>") + [END, START] + encode("assistant")

weights = torch.load(source / "pytorch_model.bin", map_location="cpu", weights_only=True)
head, blobs, at = {}, [], 0
for name, w in weights.items():
    assert w.dtype == torch.bfloat16
    b = w.contiguous().view(torch.uint8).numpy().tobytes()
    head[name] = {"dtype": "BF16", "shape": list(w.shape), "data_offsets": [at, at + len(b)]}
    blobs.append(b)
    at += len(b)
head = json.dumps(head).encode()
with open(out / "model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(head)) + head)
    f.writelines(blobs)
(out / "pieces.txt").write_text("\n".join(pieces), encoding="utf-8", newline="\n")
about = {
    "made_from": "MOSS-TTS-Nano-100M by the OpenMOSS team; changed: weights rounded to 4 and 8 bits",
    "license": "Apache-2.0",
}
(out / "meta.json").write_text(json.dumps({"frame": [before, between, after], "about": about}))
print(before, between, after)
