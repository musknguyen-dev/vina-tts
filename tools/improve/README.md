# Letting the model get better

One round of `improve.py`:

1. **Practise.** The model speaks 340 sentences 8 times each. Sentences that
   users reported as badly read (the button on the page) come first, the rest
   are from `practice.txt`.
2. **Judge.** A speech recogniser (Whisper large-v3) says how clear each take was.
3. **Learn.** The model learns to speak like its clearest take and not like its
   least clear one. Takes that are unusually slow or fast do not count.
4. **Sit an exam.** Old and new version speak the sentences of `exam.txt`, which
   are never practised. The new one is kept only if it is clearer beyond doubt
   (95%), the voices are as alike as before and it does not speak more slowly.
   Otherwise it is thrown away.

No recordings of people are needed: the model learns from its own best takes.

```sh
pip install torch transformers safetensors faster-whisper huggingface_hub
python tools/improve/improve.py --rounds 3
python tools/improve/improve.py --undo      # back to the version before
```

This needs an NVIDIA graphics card with 6 GB. A round takes about half an hour.
The next round starts from the version kept last. Restart `vina-tts serve` to
hear a new version. The original and the last versions are in `versions` in the
folder of the model, with their results in `history.json`.

Two rounds on a GeForce RTX 3050 (27 December 2026) took 19 minutes each. Of the
words of the exam (100 sentences, 25 voices, 400 takes), Whisper large-v2, which
had no part in the training, misheard 14.4% before and 10.6% after. Likeness of
the voices went from 0.768 to 0.762, and speech became 6% slower. Examples that
are slower than usual are no longer learnt from since.

To have a round every night, let the scheduler of your computer run
`improve.py --log FILE`; `--check` says whether everything needed is there.

Voices of central Vietnam sit the exam but do not practise. Whisper hears their
tones as others (bước as bược, cũ as cụ): 13 to 17% of the words, against about
1% for voices of the north and south. Practice to please it would cost them their
accent, and their share of misheard words says little about the model.

## A larger round

After two rounds `learn.py` found little more, and what it found came with slower
speech. `refine.py` learns from every take instead of the best and the worst, and
takes off what slowness brings:

```sh
vina-tts practice LINES.tsv takes --takes 6
python tools/improve/judge.py takes --quick
python tools/improve/refine.py MODEL.safetensors takes new.safetensors
```

With 1,008 sentences (6,784 takes, none of a voice of central Vietnam) on
29 December 2026, two exams of 1,250 takes a side gave: words misheard 12.0% before
and 10.9% after (difference between -1.6 and -0.6, 95%), likeness 0.762 and 0.764,
speech 0.8% shorter. An hour on a GeForce RTX 3050. `improve.py` does not use it yet.

## Fewer bits

```sh
vina-tts practice LINES.tsv takes              # 75 takes or more
python tools/improve/compress.py MODEL.safetensors takes small.safetensors
vina-tts pack small.safetensors speech.vina --precision i4
```

The table of codes is kept once, in 4 bits: the heads are the same numbers. That
makes the file 96 MB instead of 201. What the network says is then off by 0.34
(KL a frame) with this rounding and by 0.51 with the plain one that
`vina-tts shrink` does, but in the exam (1,250 takes) the two were alike: 11.2%
and 11.0% of the words misheard, 10.9% with a second table in 8 bits. The acoustic
decoder stays in 8 bits: it is small and did not stand 4 (0.47 more). 3 bits were
too few for the largest layers (1.2).

What it cannot do: teach what the model never gets right by chance, or how a
new voice sounds. That takes recordings. The recogniser is not a
person either; listen to a version before you publish it.
