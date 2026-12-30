"""Write what the original networks make of one sentence, to compare with.

    pip install onnxruntime numpy
    python check.py FOLDER_OF_SUPERTONIC_3 OUTPUT_FOLDER
    cargo run --release -p vina-engine --example parity_flow -- langs.vina OUTPUT_FOLDER
"""
import json, pathlib, sys, unicodedata

import numpy as np
import onnxruntime as ort

source, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out.mkdir(exist_ok=True)
text = "<en>" + unicodedata.normalize("NFKD", "The train to the coast leaves early tomorrow, so please pack your bags tonight.") + "</en>"
index = json.loads((source / "onnx/unicode_indexer.json").read_text())
ids = np.array([[index[ord(c)] for c in text]])
style = json.loads((source / "voice_styles/F1.json").read_text())
ttl, dp = (np.array(style[k]["data"], np.float32).reshape(style[k]["dims"]) for k in ("style_ttl", "style_dp"))


def run(name, **x):
    s = ort.InferenceSession(str(source / f"onnx/{name}.onnx"), providers=["CPUExecutionProvider"])
    return s.run(None, x)[0]


def save(name, x):
    np.ascontiguousarray(x, "<f4").tofile(out / name)


(out / "text").write_text(text, encoding="utf-8")
mask = np.ones((1, 1, ids.shape[1]), np.float32)
seconds = run("duration_predictor", text_ids=ids, style_dp=dp, text_mask=mask)
save("seconds", seconds)
read = run("text_encoder", text_ids=ids, style_ttl=ttl, text_mask=mask)
save("read", read[0].T)
noise = np.random.default_rng(1).standard_normal((1, 144, int(np.ceil(seconds[0] * 44100 / 3072))), np.float32)
save("noise", noise[0].T)
for name, steps in (("one", 1), ("four", 4)):
    x = noise
    for i in range(steps):
        x = run("vector_estimator", noisy_latent=x, text_emb=read, style_ttl=ttl, text_mask=mask,
                latent_mask=np.ones((1, 1, x.shape[2]), np.float32),
                current_step=np.array([i], np.float32), total_step=np.array([steps], np.float32))
    save(name, x[0].T)
save("wav", run("vocoder", latent=x))
