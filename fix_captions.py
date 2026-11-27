"""Applies proofreading fixes to a transcript before its caption overlay is rendered.

Whisper mishears words ("Vagus" -> "Vegas") and sometimes drops all capitals and punctuation
for a stretch. Prompting Whisper doesn't fix either (see CLAUDE.md, "Vocabulary hint"), so the
fix is a proofreading pass afterward: Claude reads the .txt after every `--captions` run and
passes the corrections here.

Each fix replaces a run of words with the same number of words. That way every corrected
word keeps its original timing, and the highlight box still lines up with the audio. Cues are
rebuilt afterward, because cue breaks come from capitalized words and a fix can add or remove
a capital.

    python fix_captions.py "transcripts/<stem>" fixes.json
    fixes.json: [{"find": "i'm a color to", "replace": "I'ma call it a"}, ...]
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from transcribe import _write_captions


def _find_run(words, run):
    matches = [i for i in range(len(words) - len(run) + 1) if words[i:i + len(run)] == run]
    if len(matches) != 1:
        raise SystemExit(f"{' '.join(run)!r} found {len(matches)} times - make it longer so it's unique")
    return matches[0]


def apply_fixes(stem: Path, fixes):
    captions_path = stem.with_name(stem.name + ".captions.json")
    txt_path = stem.with_name(stem.name + ".txt")
    # Keep the recording-time mtimes transcribe.py stamped on these files.
    times = {p: (p.stat().st_atime, p.stat().st_mtime) for p in (captions_path, txt_path)}

    cues = json.loads(captions_path.read_text(encoding="utf-8"))
    words = [w for cue in cues for w in cue["words"]]
    texts = [w["text"] for w in words]

    txt_lines = txt_path.read_text(encoding="utf-8").splitlines()
    line_lengths = [len(line.split()) for line in txt_lines]
    if sum(line_lengths) != len(texts):
        raise SystemExit(".txt and .captions.json have different word counts - was one edited by hand?")

    for fix in fixes:
        old, new = fix["find"].split(), fix["replace"].split()
        if len(old) != len(new):
            raise SystemExit(f"{fix['find']!r} -> {fix['replace']!r}: word counts must match to keep timings")
        start = _find_run(texts, old)
        texts[start:start + len(old)] = new

    _write_captions([SimpleNamespace(word=" " + t, start=w["start"], end=w["end"])
                     for t, w in zip(texts, words)], captions_path)

    # Same words, same line breaks as Whisper's segments.
    lines, i = [], 0
    for n in line_lengths:
        lines.append(" ".join(texts[i:i + n]))
        i += n
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for path, stamp in times.items():
        os.utime(path, stamp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stem", type=Path, help="transcripts/<stem>, without extension")
    parser.add_argument("fixes", type=Path, help='JSON list of {"find": ..., "replace": ...}')
    args = parser.parse_args()
    apply_fixes(args.stem, json.loads(args.fixes.read_text(encoding="utf-8")))
    print(f"Fixed {args.stem}")
