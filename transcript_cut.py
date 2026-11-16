"""Transcript-based cut: removes filler words and shortens pauses, using word timestamps.

    python transcript_cut.py <video or audio>  [-o OUTPUT]
    python transcript_cut.py <other track> --cuts transcripts/<stem>.tcut.json

Writes <stem>_tcut<ext> next to the input (or OUTPUT), plus the cut list as
transcripts/<stem>.tcut.json so the same cuts can be reapplied to other tracks.

Unlike autocut (auto-editor's volume threshold), this knows which sounds are words: an "um"
is as loud as real speech, so volume alone can't remove it. Settings are the ones Mike picked
out of 16 variants on a real minute of OBS footage (2026-11-15, "version 11"): every pause
between words shortened to PAUSE_KEEP, fillers cut, nothing else. Punctuation-based pauses,
cut fades, repeated-word removal and sped-up pauses were all tried and sounded worse to him.
auto-editor still does the rendering, with its own detection off (--edit none).

Word times come from forced alignment (align_words.py, run in align-venv), not Whisper:
Whisper stretches words over neighbouring "um"s and pauses, differently on every run, which
both hid fillers and clipped real words. Aligned, an unwritten "um" is just a gap.
"""
import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from faster_whisper import WhisperModel

TRANSCRIPTS_DIR = Path(__file__).parent / "transcripts"
MODEL = "medium"
FILLERS = {"um", "umm", "uh", "uhh", "uhm", "hmm", "hm", "mm", "mhm", "er", "erm", "ah", "eh"}
PAUSE_KEEP = 0.15   # silence left between words wherever a pause is shortened
# Kept around each aligned word. More after than before: the aligner marks a word's end a
# little before its sound has fully died away. Mike preferred these ("version 18") over
# 0.05/0.10 ("17", too choppy) - though the unaligned "11" still beat both. See DECISIONS.md.
PAD_BEFORE, PAD_AFTER = 0.08, 0.25
ALIGN_PYTHON = Path(__file__).parent / "align-venv" / "Scripts" / "python.exe"
ALIGN_SCRIPT = Path(__file__).parent / "align_words.py"
# Whisper leaves out disfluencies unless the prompt itself is disfluent - a known trick.
FILLER_PROMPT = "Umm, so, uh, I was, like, um, thinking about it, and, uh, hmm, yeah. Um."
VIDEO_EXTS = {".mkv", ".mp4", ".mov", ".avi", ".webm"}
WINDOWS_CMDLINE_LIMIT = 32000


def _letters(word: str) -> str:
    return re.sub(r"[^a-z]", "", word.lower())


def transcribe_words(path: Path) -> tuple[list[tuple[float, float, str]], float]:
    model = WhisperModel(MODEL, device="cuda", compute_type="int8")
    segments, info = model.transcribe(str(path), language="en", word_timestamps=True,
                                      initial_prompt=FILLER_PROMPT,
                                      condition_on_previous_text=False)
    return [(w.start, w.end, w.word.strip()) for s in segments for w in s.words], info.duration


def align(src: Path, words):
    """Re-times words against the audio (see align_words.py). Needs align-venv."""
    if not ALIGN_PYTHON.exists():
        sys.exit(f"{ALIGN_PYTHON} missing - create align-venv (see CLAUDE.md)")
    with tempfile.TemporaryDirectory() as tmp:
        wav, raw, out = Path(tmp, "a.wav"), Path(tmp, "w.json"), Path(tmp, "aligned.json")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:a:0",
                        "-ac", "1", "-ar", "16000", str(wav)], check=True)
        raw.write_text(json.dumps(words), encoding="utf-8")
        subprocess.run([str(ALIGN_PYTHON), str(ALIGN_SCRIPT), str(wav), str(raw), str(out)], check=True)
        return [tuple(w) for w in json.loads(out.read_text(encoding="utf-8"))]


def cut_ranges(words, duration, pad_before=PAD_BEFORE, pad_after=PAD_AFTER):
    """Ranges (start, end) to remove: fillers and every pause beyond PAUSE_KEEP (the middle
    of it - half of PAUSE_KEEP stays on each side)."""
    keep, fillers = [], []
    for start, end, text in words:
        letters = _letters(text)
        if not letters:
            continue
        if letters in FILLERS:
            fillers.append(text)
            continue
        keep.append([max(0.0, start - pad_before), min(duration, end + pad_after)])

    merged = []
    for start, end in keep:
        if merged and start - merged[-1][1] <= PAUSE_KEEP:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    cuts, prev_end = [], None
    for start, end in merged:
        if prev_end is None:
            if start > 0.05:
                cuts.append((0.0, start))
        elif start - prev_end > PAUSE_KEEP:
            cuts.append((prev_end + PAUSE_KEEP / 2, start - PAUSE_KEEP / 2))
        prev_end = end
    if prev_end is not None and duration - prev_end > 0.05:
        cuts.append((prev_end, duration))
    return cuts, fillers


def render(src: Path, out: Path, cuts) -> None:
    exe = shutil.which("auto-editor")
    if not exe:
        sys.exit("auto-editor not found on PATH")
    cmd = [exe, str(src), "--edit", "none"]
    for a, b in cuts:
        cmd += ["--cut-out", f"{a:.3f}s,{b:.3f}s"]
    if src.suffix.lower() in VIDEO_EXTS:
        cmd += ["--video-codec", "libx264"]
    cmd += ["--no-seek", "--no-open", "-o", str(out)]
    if len(subprocess.list2cmdline(cmd)) > WINDOWS_CMDLINE_LIMIT:
        # ~700+ cuts, roughly an hour of talking. auto-editor takes ranges only as arguments.
        sys.exit(f"{len(cuts)} cuts is too many for one Windows command line - split the recording first")
    proc = subprocess.Popen(cmd)
    if os.name == "nt":
        # Half the cores, a hard cap that child processes inherit, so the PC stays usable
        # (Mike, 2026-11-15: keep total CPU under ~90%).
        cores = os.cpu_count() or 2
        mask = ((1 << cores) - 1) ^ ((1 << (cores // 2)) - 1)
        ctypes.windll.kernel32.SetProcessAffinityMask(int(proc._handle), mask)
    if proc.wait() != 0:
        sys.exit("auto-editor failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--pad-before", type=float, default=PAD_BEFORE, help="seconds kept before each word")
    parser.add_argument("--pad-after", type=float, default=PAD_AFTER, help="seconds kept after each word")
    parser.add_argument("--cuts", type=Path,
                        help="reuse a saved .tcut.json instead of transcribing - keeps an OBS "
                             "session's screen/webcam tracks in sync with the cut root")
    args = parser.parse_args()
    src = args.input.resolve()
    out = args.output or src.with_name(f"{src.stem}_tcut{src.suffix}")

    if args.cuts:
        cuts = json.loads(args.cuts.read_text(encoding="utf-8"))["cuts"]
        print(f"Reusing {len(cuts)} cuts from {args.cuts}")
        render(src, out, cuts)
        print(f"Written {out}")
        return

    words, duration = transcribe_words(src)
    words = align(src, words)
    cuts, fillers = cut_ranges(words, duration, args.pad_before, args.pad_after)
    removed = sum(b - a for a, b in cuts)
    TRANSCRIPTS_DIR.mkdir(exist_ok=True)
    cut_file = TRANSCRIPTS_DIR / f"{src.stem}.tcut.json"
    cut_file.write_text(json.dumps({"source": str(src), "duration": duration, "cuts": cuts,
                                    "fillers_removed": fillers, "words": words}, indent=1),
                        encoding="utf-8")
    print(f"{len(fillers)} fillers, {len(cuts)} cuts: keeping {duration - removed:.1f}s of {duration:.1f}s")
    render(src, out, cuts)
    print(f"Written {out}")


if __name__ == "__main__":
    main()
