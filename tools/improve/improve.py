"""Lets the model get better by itself, round after round.

    python improve.py [--rounds N] [--vina PATH] [--home FOLDER]
    python improve.py --undo | --check

One round: the model speaks every practice sentence several times, a speech
recogniser says which take was the clearest, the model learns from that, and
then sits an exam with sentences it never practises. Only a version that does
better there, with the voices still like themselves, takes the place of the
old one; anything else is thrown away. Sentences reported on the web page as
badly spoken (mistakes.tsv in the model's folder) are practised first.
"""
import argparse, json, os, random, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
REPO, REVISION, FILE = "pnnbao-ump/VieNeu-TTS-v3-Turbo", "b5daee790bf7f94da74232259b4d8388dd2b80a7", "update/model.safetensors"


KEPT = 3  # Earlier versions to go back to, besides the original.
# At night nobody wants windows to pop up, by day nobody a slow computer.
QUIET = dict(creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else {}


def run(*command, env=None):
    """Runs a program; its last line says how it went."""
    p = subprocess.run([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONUTF8": "1", **(env or {})}, **QUIET)
    if p.returncode:
        raise SystemExit(f"{command[0]} {command[1]} did not work:\n{p.stderr[-2000:]}")
    lines = p.stdout.strip().splitlines()
    print("  " + (lines[-1] if lines else "done"), flush=True)
    return p.stdout


def lines_of(path):
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip()] if Path(path).exists() else []


def scores(folder):
    return {(s["line"], s["take"]): s for s in map(json.loads, open(folder / "scores.jsonl", encoding="utf-8"))}


def compare(old, new, sentences):
    """The mean change of each measure, and the bounds it is within 19 times out of 20."""
    out = {}
    for k in ("clear", "like", "frames"):
        by = {}
        for at in old:
            by.setdefault(at[0] % sentences, []).append(new[at][k] - old[at][k])
        d = np.array([np.mean(v) for v in by.values()])
        r = np.random.default_rng(0)
        means = d[r.integers(0, len(d), (4000, len(d)))].mean(1)
        out[k] = [round(float(x), 4) for x in (d.mean(), np.quantile(means, 0.025), np.quantile(means, 0.975))]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--vina", default="vina-tts")
    p.add_argument("--home", type=Path, default=Path(os.environ.get("VINA_HOME") or Path.home() / ".vina-tts"))
    p.add_argument("--weights", type=Path, help="the official model.safetensors, if already downloaded")
    p.add_argument("--judge-python", default=sys.executable, help="a Python with faster-whisper, if not this one")
    p.add_argument("--sentences", type=int, default=340)
    p.add_argument("--takes", type=int, default=8)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--undo", action="store_true", help="go back to the version before")
    p.add_argument("--check", action="store_true", help="only see whether everything needed is there")
    p.add_argument("--log", type=Path, help="write to this file instead of the screen")
    a = p.parse_args()
    if a.log:
        sys.stdout = sys.stderr = open(a.log, "a", encoding="utf-8", buffering=1)
        print(time.strftime("\n%Y-%m-%d %H:%M"))
    home, versions = a.home, a.home / "versions"
    speech = home / "speech.vina"
    log = versions / "history.json"
    history = json.load(open(log, encoding="utf-8")) if log.exists() else []

    def remember():
        log.write_text(json.dumps(history, ensure_ascii=False, indent=1), encoding="utf-8")

    def install(source):
        part = home / "speech.vina.new"
        shutil.copyfile(source, part)
        # A program that is running keeps the old file until it is restarted.
        # Windows lets such a file be renamed, but not replaced or deleted.
        os.replace(speech, home / f"speech.vina.old-{time.time_ns()}")
        os.replace(part, speech)
        tidy()

    def tidy():
        for old in home.glob("speech.vina.old-*"):
            try:
                old.unlink()
            except OSError:
                pass

    if a.check:
        import torch
        assert torch.cuda.is_available(), "no NVIDIA card"
        run(a.vina, "voices", env={"VINA_HOME": str(home)})
        run(a.judge_python, "-c", f"import sys; sys.path.insert(0, {str(HERE)!r}); import judge; judge.Judge(); print('the judge is ready')")
        assert speech.exists() and (home / "clone.vina").exists() and (not a.weights or a.weights.exists())
        print("everything is there")
        return

    if a.undo:
        if not history:
            raise SystemExit("there is no earlier version")
        gone = history.pop()
        if history and not (versions / f"{history[-1]['version']}.vina").exists():
            history.clear()  # Too old to be kept: back to the original.
        install(versions / ("original.vina" if not history else f"{history[-1]['version']}.vina"))
        remember()
        print(f"version {gone['version']} is out of use; restart vina-tts to hear the one before")
        return

    versions.mkdir(parents=True, exist_ok=True)
    tidy()
    lock = open(versions / "lock", "w")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("another round is running")
    if not (versions / "original.vina").exists():
        shutil.copyfile(speech, versions / "original.vina")
    first = a.weights
    if not first:
        from huggingface_hub import hf_hub_download
        first = Path(hf_hub_download(REPO, FILE, revision=REVISION))
    out = subprocess.run([a.vina, "voices"], stdout=subprocess.PIPE, encoding="utf-8", **QUIET).stdout
    listed = [l for l in out.splitlines() if l.strip() and "của bạn" not in l]
    voices = [l.split("  ")[0].strip() for l in listed]
    # The recogniser takes the tones of central Vietnam for others (bước for
    # bược): one word in seven, against one in a hundred elsewhere. To please it
    # these voices would have to lose their accent, so they sit the exam only.
    central = {l.split("  ")[0].strip() for l in listed if "miền Trung" in l}
    learners = [v for v in voices if v not in central]
    practice, exam = lines_of(HERE / "practice.txt"), lines_of(HERE / "exam.txt")
    known = set(exam)

    for _ in range(a.rounds):
        t0 = time.time()
        number = max([h["version"] for h in history], default=0) + 1
        weights = versions / f"{history[-1]['version']}.safetensors" if history else first
        seed = random.randrange(1 << 30)
        dice = random.Random(seed)
        work = versions / "work"
        shutil.rmtree(work, ignore_errors=True)
        for d in ("old", "new"):
            (work / d).mkdir(parents=True)
            shutil.copyfile(home / "clone.vina", work / d / "clone.vina")
        shutil.copyfile(versions / (f"{history[-1]['version']}.vina" if history else "original.vina"), work / "old" / "speech.vina")
        print(f"round {number}", flush=True)

        # What somebody found wrong comes first, the rest at random.
        tasks = [m for m in lines_of(home / "mistakes.tsv") if m.split("\t")[-1] not in known and m.split("\t")[0] not in central][-a.sentences // 2 :]
        while len(tasks) < a.sentences:
            tasks += [f"{dice.choice(learners)}\t{t}" for t in dice.sample(practice, len(practice))]
        (work / "practice.tsv").write_text("\n".join(tasks[: a.sentences]) + "\n", encoding="utf-8")
        test = [f"{voices[(i * 3 + r * 8) % len(voices)]}\t{t}" for r in range(2) for i, t in enumerate(exam)]
        (work / "exam.tsv").write_text("\n".join(test) + "\n", encoding="utf-8")

        env = {"VINA_HOME": str(work / "old")}
        run(a.vina, "practice", work / "practice.tsv", work / "takes", "--takes", a.takes, "--seed", seed, env=env)
        run(a.judge_python, HERE / "judge.py", work / "takes", "--quick")
        run(sys.executable, HERE / "learn.py", weights, work / "takes", work / "new.safetensors", "--steps", a.steps)
        run(a.vina, "pack", work / "new.safetensors", work / "new" / "speech.vina", env=env)
        for d, h in (("old", work / "old"), ("new", work / "new")):
            run(a.vina, "practice", work / "exam.tsv", work / f"exam-{d}", "--takes", 2, "--seed", seed, env={"VINA_HOME": str(h)})
            run(a.judge_python, HERE / "judge.py", work / f"exam-{d}", "--quick")

        change = compare(scores(work / "exam-old"), scores(work / "exam-new"), len(exam))
        slower = change["frames"][0] / np.mean([s["frames"] for s in scores(work / "exam-old").values()])
        # Small losses must not add up either, night after night.
        like = change["like"][0] + sum(h["change"]["like"][0] for h in history)
        length = slower + sum(h["slower"] for h in history)
        better = change["clear"][1] > 0 and min(change["like"][0], like) > -0.01 and max(abs(slower), abs(length)) < 0.06
        print(f"  clearness {change['clear'][0]:+.3f} ({change['clear'][1]:+.3f} to {change['clear'][2]:+.3f}), "
              f"likeness {change['like'][0]:+.3f}, length {100 * slower:+.1f}%: {'kept' if better else 'thrown away'}, {(time.time() - t0) / 60:.0f} min", flush=True)
        if better:
            shutil.move(work / "new.safetensors", versions / f"{number}.safetensors")
            shutil.move(work / "new" / "speech.vina", versions / f"{number}.vina")
            history.append({"version": number, "date": time.strftime("%Y-%m-%d"), "seed": seed, "change": change, "slower": round(float(slower), 4)})
            remember()
            install(versions / f"{number}.vina")
            for h in history[: -KEPT - 1]:
                for kind in ("vina", "safetensors"):
                    (versions / f"{h['version']}.{kind}").unlink(missing_ok=True)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
