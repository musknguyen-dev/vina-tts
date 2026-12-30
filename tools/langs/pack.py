"""Make langs.vina, the model that speaks other languages, from Supertonic 3.

    pip install onnx numpy
    python pack.py FOLDER_OF_SUPERTONIC_3 langs.vina

The folder is a download of https://huggingface.co/Supertone/supertonic-3
(revision 3cadd1ee6394adea1bd021217a0e650ede09a323). Its weights are under the
BigScience Open RAIL-M licence, and so is the file made here. Changed: large
matrices are rounded to 6 bits with one scale per output and 32 inputs (8 bits
where rounding is heard: see FINE), the character tables to 8 bits, and constant
factors are multiplied in.
"""
import json, pathlib, struct, sys

import numpy as np
import onnx
from onnx import numpy_helper

GROUP = 32
# With 6 bits everywhere, spectra differ by 4.4 dB from those of the original;
# with these in 8 bits by 0.8 dB, as much as with 8 bits everywhere.
FINE = ("dp.", ".proj_in.", ".proj_out.", ".embed.", ".head.", "ae.decoder.convnext.8.", "ae.decoder.convnext.9.")
source, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
# Not rounded, to find out what the rounding changes. The file is 5 times larger.
exact = "--exact" in sys.argv
blobs = {}


def half(x):
    """bfloat16, to the nearest."""
    b = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def whole(h):
    return (h.astype(np.uint32) << 16).view(np.float32)


def floats(name, x):
    blobs[name] = np.ascontiguousarray(x, "<f4").tobytes()


def matrix(name, w):
    """All scales, then the values of each output, four in three bytes."""
    w = np.ascontiguousarray(w, np.float32)
    if exact:
        floats(name, w)
        return 0
    outputs, inputs = w.shape
    g = np.pad(w, ((0, 0), (0, -inputs % GROUP))).reshape(-1, GROUP)
    top = np.take_along_axis(g, np.abs(g).argmax(1)[:, None], 1)
    best, scale = np.full((len(g), 1), np.inf, np.float32), np.zeros((len(g), 1), np.uint16)
    values = np.zeros(g.shape, np.int8)
    fine = any(f in name for f in FINE)
    end = 128 if fine else 32
    # The largest value may be at either end of -32..=31, or a little beyond.
    for steps in (-1, 1 - 0.5 / end, -1.03, 1.015, -1.06, 1.06, -1.12, 1.12, -1.19, 1.19):
        s = half(top / (steps * end))
        f = whole(s)
        v = np.clip(np.rint(np.divide(g, f, out=np.zeros_like(g), where=f != 0)), -end, end - 1)
        e = ((v * f - g) ** 2).sum(1, keepdims=True)
        better = e < best
        best, scale = np.where(better, e, best), np.where(better, s, scale)
        values = np.where(better, v, values).astype(np.int8)
    if fine:
        blobs[name] = scale.astype("<u2").tobytes() + values.tobytes()
        return best.sum() / (w**2).sum()
    u = (values.reshape(-1, 4) + 32).astype(np.uint32)
    u = u[:, 0] | u[:, 1] << 6 | u[:, 2] << 12 | u[:, 3] << 18
    packed = np.stack([u & 255, u >> 8 & 255, u >> 16], 1).astype(np.uint8)
    blobs[name] = scale.astype("<u2").tobytes() + packed.tobytes()
    return best.sum() / (w**2).sum()


def table(name, w):
    """All scales, then the rows in 8 bits."""
    s = np.abs(w).max(1, keepdims=True) / 127
    blobs[name] = s.astype("<f4").tobytes() + np.rint(np.divide(w, s, out=np.zeros_like(w), where=s > 0)).astype(np.int8).tobytes()


def load(file, short, prefix):
    """The weights of a network by the names they had before the export."""
    graph = onnx.load(str(source / "onnx" / file)).graph
    all_ = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    out = {}
    for name, x in all_.items():
        if prefix in name and not name.startswith("/"):
            out[short + name.split(prefix, 1)[1]] = x
        elif name.startswith("/") and name.endswith("Expand_output_0"):
            out[short + "style_key"] = x
    # Matrices that have lost their name are followed by a bias with one.
    use = {}
    for n in graph.node:
        for i in n.input:
            use.setdefault(i, []).append(n)
    for n in graph.node:
        if n.op_type == "MatMul" and n.input[1] in all_:
            (add,) = use[n.output[0]]
            (bias,) = [i for i in add.input if i in all_]
            out[short + bias.split(prefix, 1)[1].removesuffix("bias") + "weight"] = all_[n.input[1]].T
    # The first convolution of the vocoder has lost both names.
    for n in graph.node:
        if n.op_type == "Conv" and n.input[1].startswith("onnx::"):
            out[short + "decoder.embed.net.weight"], out[short + "decoder.embed.net.bias"] = (all_[i] for i in n.input[1:])
    slope = [all_[n.input[1]].item() for n in graph.node if n.op_type == "PRelu"]
    return out, slope


worst = 0
for file, short, prefix in (
    ("duration_predictor.onnx", "dp.", "tts.dp."),
    ("text_encoder.onnx", "te.", "tts.ttl."),
    ("vector_estimator.onnx", "ve.", "tts.ttl."),
    ("vocoder.onnx", "ae.", "tts.ae."),
):
    w, slope = load(file, short, prefix)
    if slope:
        floats(short + "slope", slope)
    if short == "ae.":
        norm = {k: w.pop(f"ae.decoder.final_norm.norm.{k}") for k in ("weight", "bias", "running_mean", "running_var")}
        scale = norm["weight"] / np.sqrt(norm["running_var"] + 1e-5)
        floats("ae.final.scale", scale)
        floats("ae.final.shift", norm["bias"] - norm["running_mean"] * scale)
    for name in [n for n in w if n.endswith(".gamma")]:
        g = w.pop(name).reshape(-1)
        p = name.removesuffix("gamma") + "pwconv2."
        w[p + "weight"] = w[p + "weight"] * g[:, None, None]
        w[p + "bias"] = w[p + "bias"] * g
    for name, x in w.items():
        if name.endswith("increments"):
            continue
        if "char_embedder" in name:
            table(name, x)
        elif "dwconv" in name and x.ndim == 3:
            floats(name, x[:, 0].T)  # taps x channels
        elif name.endswith("weight") and x.ndim == 3:
            # A convolution is a matrix that sees all its frames in a row.
            worst = max(worst, matrix(name, x.transpose(0, 2, 1).reshape(len(x), -1)))
        elif name.endswith("weight") and x.ndim == 2:
            worst = max(worst, matrix(name, x))
        else:
            floats(name, x)

index = np.array(json.loads((source / "onnx/unicode_indexer.json").read_text()))
blobs["characters"] = np.where(index < 0, 0xFFFF, index).astype("<u2").tobytes()
voices = []
for f in sorted((source / "voice_styles").glob("*.json")):
    v = json.loads(f.read_text())
    voices.append(f.stem)
    for part in ("ttl", "dp"):
        blobs[f"voice.{f.stem}.{part}"] = half(np.array(v[f"style_{part}"]["data"], np.float32).ravel()).astype("<u2").tobytes()
blobs["LICENSE"] = (source / "LICENSE").read_bytes()

at, places = 0, {}
for name, b in blobs.items():
    places[name] = [at, len(b)]
    at = -(-(at + len(b)) // 64) * 64
meta = {
    "voices": voices,
    "made_from": "Supertonic 3 by Supertone Inc.; changed: weights rounded to 6 and 8 bits",
    "license": "BigScience Open RAIL-M, see the blob LICENSE",
}
head = json.dumps({"meta": meta, "blobs": places}).encode()
with open(target, "wb") as f:
    f.write(b"VINA" + struct.pack("<IQ", 1, len(head)) + head)
    f.write(bytes(-f.tell() % 64))
    for b in blobs.values():
        f.write(b + bytes(-len(b) % 64))
print(f"{target}: {target.stat().st_size / 1e6:.1f} MB, {len(blobs)} parts, largest error of a matrix {worst:.5f}")
