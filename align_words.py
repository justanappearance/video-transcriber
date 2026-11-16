"""Forced alignment: re-times Whisper's words against the actual audio.

    align-venv\\Scripts\\python.exe align_words.py <audio.wav 16 kHz mono> <words.json> <out.json>

Whisper's word timestamps are guesses - it sometimes stretches a word over a neighbouring
"um" or pause (a 2.7s "it's"), and which side it stretches changes from run to run. This lines
each word's letters up with the audio using torchaudio's MMS_FA wav2vec2 model, so a word's
start/end are where it's actually spoken, and an "um" Whisper didn't write down becomes a gap
between words. Runs in its own venv (align-venv) because it needs PyTorch, which the main
transcriber doesn't; transcript_cut.py calls it as a subprocess.

words.json: [[start, end, text], ...]. Output: the same list re-timed; words with no letters
(e.g. "14") keep Whisper's times.
"""
import json
import os
import re
import sys
import wave

import numpy as np
import torch
import torchaudio

CHUNK_TARGET = 25.0   # seconds of speech per alignment pass (wav2vec2 attention is quadratic)
CHUNK_GAP = 0.4       # only start a new chunk at a pause at least this long
MARGIN = 0.6          # audio kept around each chunk so edge words aren't cut off

torch.set_num_threads(max(2, (os.cpu_count() or 4) // 2))   # keep the PC usable (Mike, 2026-11-15)


def letters(text: str) -> str:
    return re.sub(r"[^a-z']", "", text.lower().replace("’", "'")).strip("'")


def main(wav_path, words_path, out_path):
    with wave.open(wav_path) as wf:
        assert wf.getframerate() == 16000 and wf.getnchannels() == 1, "expects 16 kHz mono"
        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    words = [list(w) for w in json.load(open(words_path, encoding="utf-8"))]

    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model()
    tokenizer, aligner = bundle.get_tokenizer(), bundle.get_aligner()
    sr = bundle.sample_rate

    # Chunks of words split at pauses, so each alignment pass sees a bounded stretch of audio.
    chunks, current = [], []
    for i, w in enumerate(words):
        if current and (w[0] - words[current[-1]][1] > CHUNK_GAP) and \
                (words[current[-1]][1] - words[current[0]][0] > CHUNK_TARGET):
            chunks.append(current); current = []
        current.append(i)
    if current:
        chunks.append(current)

    for chunk in chunks:
        idx = [i for i in chunk if letters(words[i][2])]
        if not idx:
            continue
        t0 = max(0.0, words[chunk[0]][0] - MARGIN)
        t1 = min(len(audio) / sr, words[chunk[-1]][1] + MARGIN)
        clip = torch.from_numpy(audio[int(t0 * sr):int(t1 * sr)].copy()).unsqueeze(0)
        with torch.inference_mode():
            emission, _ = model(clip)
        spans = aligner(emission[0], tokenizer([letters(words[i][2]) for i in idx]))
        frame = clip.shape[1] / emission.shape[1] / sr   # seconds per emission frame (~20 ms)
        for i, word_spans in zip(idx, spans):
            words[i][0] = round(t0 + word_spans[0].start * frame, 3)
            words[i][1] = round(t0 + word_spans[-1].end * frame, 3)

    json.dump(words, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
