# Checking against the original engine

These scripts run VieNeu-TTS (`pip install vieneu`, 3.9.2 was used) and write
down what it computes. The Rust examples then compare.

In an empty folder, put `sentences.txt`, the original files in `models/vieneu/`
and `models/moss/`, and create `gold/f32/`. For `clone.py`, look at its first
lines for the recording it expects.

```sh
python codes.py        # activations, codes and audio, original release
python codes_f32.py    # codes with the acoustic decoder in real float32
python clone.py        # speaker vector, denoised audio, reference codes

cargo run --release -p vina-engine --example parity -- models gold f32 f32
cargo run --release -p vina-engine --example parity -- models gold/f32 f32 f32
cargo run --release -p vina-engine --example parity_clone -- models gold
```

The original release quantises its acoustic decoder to 7 bits even in its
"fp32" version, so its codes differ from those of the published weights. That is
why the second script exists. With it, all 148 frames of the three sentences
are identical. The codec agrees to 112 dB.
