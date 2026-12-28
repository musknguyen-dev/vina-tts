"""Listens to takes with a speech recogniser and writes down how well each was understood.

    python judge.py TAKES_FOLDER            what is heard, and how clear it was
    python judge.py TAKES_FOLDER --quick    how clear it was only, several times faster

Reads takes.jsonl and the recordings `vina-tts practice` has made; writes
scores.jsonl: for every take the words misheard, the words of the sentence and
`clear`, the mean probability (ln) of the right words given the sound.
"""
import json, os, re, sys, time, unicodedata, wave
import numpy as np

# On Windows, CTranslate2 needs the CUDA libraries: those of PyTorch, or in CUDA_LIBS.
if os.name == "nt":
    lib = os.environ.get("CUDA_LIBS")
    if not lib:
        try:
            import torch
            lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        except ImportError:
            pass
    if lib:
        os.add_dll_directory(lib)
        os.environ["PATH"] = lib + ";" + os.environ["PATH"]
import ctranslate2
from faster_whisper import WhisperModel
from faster_whisper.tokenizer import Tokenizer

BATCH = 8


def words(text):
    text = unicodedata.normalize("NFC", text).lower()
    return re.sub(r"[^\w\s]", " ", text).split()


# Spelt differently, said alike by many: not the voice's fault.
def sound(word):
    for a, b in (("tr", "ch"), ("s", "x"), ("gi", "d"), ("r", "d"), ("qu", "q")):
        if word.startswith(a):
            word = b + word[len(a):]
            break
    return word.replace("y", "i")


def distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            last, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, last + (x != y))
    return d[-1]


def recording(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


class Judge:
    def __init__(self, name="large-v3"):
        cuda = ctranslate2.get_cuda_device_count() > 0
        self.m = WhisperModel(name, device="cuda" if cuda else "cpu", compute_type="int8_float16" if cuda else "int8")
        self.tok = Tokenizer(self.m.hf_tokenizer, True, task="transcribe", language="vi")
        self.start = [*self.tok.sot_sequence, self.tok.no_timestamps]

    def encode(self, sounds):
        def features(x):
            f = self.m.feature_extractor(x)[:, :3000]
            return np.pad(f, ((0, 0), (0, 3000 - f.shape[1])))
        f = np.stack([features(x) for x in sounds]).astype(np.float32)
        return self.m.model.encode(ctranslate2.StorageView.from_array(f), to_cpu=False)

    def fit(self, seen, sounds, right):
        """The probability (ln) of every token of the right texts."""
        fit = self.m.model.align(seen, self.tok.sot_sequence, right, [min(len(x) // 160, 3000) for x in sounds])
        return [np.log(np.maximum(a.text_token_probs[: len(r)], 1e-6)) for a, r in zip(fit, right)]

    def hear(self, sounds, texts):
        """What is heard, and how clear the right words are, for each sound."""
        seen = self.encode(sounds)
        out = self.m.model.generate(seen, [self.start] * len(sounds), beam_size=2, max_length=200, no_repeat_ngram_size=6)
        clear = self.fit(seen, sounds, [self.tok.encode(" " + t) for t in texts])
        return [self.tok.decode(o.sequences_ids[0]) for o in out], [float(c.mean()) for c in clear]

    def clear(self, windows):
        """How clear each take is; a window is a list of (sound, text), 28 seconds in all at most."""
        gap = np.zeros(int(0.4 * 16000), np.float32)
        sounds = [np.concatenate([y for x, _ in w for y in (x, gap)]) for w in windows]
        right = [[self.tok.encode(" " + t) for _, t in w] for w in windows]
        fit = self.fit(self.encode(sounds), sounds, [sum(r, []) for r in right])
        out = []
        for f, r in zip(fit, right):
            for part in r:
                out.append(float(f[: len(part)].mean()))
                f = f[len(part):]
        return out


def note(t, clear, heard=None):
    a = words(t["text"])
    d = dict(line=t["line"], take=t["take"], voice=t["voice"], frames=len(t["codes"]), stopped=t["stopped"], like=round(t["like"], 4), words=len(a), clear=round(clear, 4))
    if heard is not None:
        b = words(heard)
        d.update(errors=distance(a, b), sounds=distance([sound(w) for w in a], [sound(w) for w in b]), heard=heard)
    return d


def main(folder, quick=False, model="large-v3"):
    takes = [json.loads(l) for l in open(f"{folder}/takes.jsonl", encoding="utf-8")]
    judge, t0, done = Judge(model), time.time(), []
    load = lambda t: recording(f"{folder}/{t['line']}_{t['take']}.wav")
    if quick:
        # Neighbours in a window are different sentences: takes in order of number.
        takes.sort(key=lambda t: (t["take"], t["line"]))
        windows, long = [[]], 0.0
        for t in takes:
            seconds = len(t["codes"]) * 0.08 + 0.4
            if long + seconds > 28:
                windows, long = windows + [[]], 0.0
            windows[-1].append(t)
            long += seconds
        for i in range(0, len(windows), 4):
            group = windows[i : i + 4]
            clear = judge.clear([[(load(t), t["text"]) for t in w] for w in group])
            done += [note(t, c) for t, c in zip(sum(group, []), clear)]
    else:
        takes.sort(key=lambda t: len(t["codes"]))
        for i in range(0, len(takes), BATCH):
            group = takes[i : i + BATCH]
            heard, clear = judge.hear([load(t) for t in group], [t["text"] for t in group])
            done += [note(t, c, h) for t, h, c in zip(group, heard, clear)]
    with open(f"{folder}/scores.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in done)
    summary(done, time.time() - t0)


def summary(done, seconds=0.0):
    mean = lambda k: np.mean([d[k] for d in done])
    text = f"{len(done)} takes: clearness {mean('clear'):.3f}, likeness {mean('like'):.3f}, {mean('frames') * 0.08:.2f} s each"
    if "errors" in done[0]:
        n = sum(d["words"] for d in done) / 100
        text += (f", {sum(d['errors'] for d in done) / n:.2f}% of the words misheard,"
                 f" {sum(d['sounds'] for d in done) / n:.2f}% apart from spelling")
    print(f"{text}, {seconds:.0f} s")


if __name__ == "__main__":
    rest = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(rest[0], "--quick" in sys.argv, *rest[1:])
