# video-transcriber

Last trimmed: 2026-12-19

## What it does
A one-file CLI tool: point it at a video, get a full text transcript in
`transcripts/` inside this repo (gitignored - see DECISIONS.md for why that's safe despite
this repo being public on GitHub). Built for Mike's habit of recording himself talking
through his thoughts (e.g. working through a dating situation) and wanting a full,
high-fidelity, private transcript to paste into a Claude chat afterward - not a summary,
the raw rambling as-spoken, since the hedging/repetition/self-correction is itself part of
the signal he wants preserved. Runs entirely locally on GPU, nothing leaves the machine.

## Architecture
Single script, `transcribe.py`. It calls the `faster-whisper` Python API directly, wrapping
`WhisperModel` in a `BatchedInferencePipeline` for GPU throughput - no subprocess, no
cleanup/summarization step. Cleanup, if wanted, is a separate manual pass Mike does himself
afterward so nothing gets silently rewritten.

## File map
- `transcribe.py` - the transcriber. `transcribe(video_path, model="medium", output_dir=TRANSCRIPTS_DIR, captions=False)`
  builds `WhisperModel(model, device="cuda", compute_type="int8")`, wraps it in
  `BatchedInferencePipeline`, and calls `.transcribe(..., batch_size=4, word_timestamps=captions)`,
  writing one segment's text per line to `<output_dir>/<video stem>.txt`. Only with `--captions`
  (opt-in since 2026-11-10; the inbox watcher's auto-transcribed journals don't pass it) does it
  also write `<output_dir>/<video stem>.captions.json` - caption cues built from word-level timestamps,
  not Whisper's own segments: `_chunk_words_into_captions()` groups words into
  `MAX_CAPTION_CHARS` (24) chunks, breaking at phrase starts (capitalized words). Each cue's
  display duration is raised to at least a reading-speed floor (`READING_CHARS_PER_SECOND` =
  20, `MIN_CAPTION_SECONDS` = 5/6 - Netflix's style-guide numbers), clamped to never overlap
  the next cue. Output files' mtimes are stamped to the source's own recording time - see
  DECISIONS.md ("Output files are stamped with the video's own recording time"). `output_dir`
  defaults to `C:\Coding\video-transcriber\transcripts`, overridable with `--output-dir`.
  (No `.srt` any more - written 2026-10-12 to 2026-10-25 for Resolve's subtitle import, then
  dropped once the overlay replaced it; older transcripts may still have one. See DECISIONS.md.)

- `render_captions.py` - turns `<stem>.captions.json` into a transparent overlay: the whole cue,
  with a black rounded box behind the word being spoken (CapCut look), 1080x1920, 30 fps.
  `python render_captions.py "transcripts/<stem>.captions.json" [--position bottom|top|middle]
  [--codec qtrle|png|prores]`. Default qtrle (fast, small, transparent in Resolve - see
  DECISIONS.md). Output `<stem>.captions.mov` for bottom, `<stem>.captions.<position>.mov`
  otherwise. Style constants (font, size, colors, `CAPTION_CENTER_Y`) are at the top. Mike drops
  it on a track above the clip in Resolve, aligned to the audio's start.
  Editing a word in `.captions.json` doesn't touch the `.txt`; re-running `transcribe.py`
  overwrites both, hand fixes included - back them up first.

- `fix_captions.py` - the proofreading pass, run after every `--captions` transcription and
  before `render_captions.py` (Mike, 2026-11-27: "automatically fix them... every time"). Claude
  reads the .txt, writes the fixes as `[{"find": ..., "replace": ...}]` (same word count, so
  each word keeps its timing), and this updates both the `.captions.json` (cues rebuilt, since
  capitals decide cue breaks) and the `.txt`. It fixes misheard words and stretches with no
  capitals or punctuation. Leave anything uncertain alone and mention it to Mike.
  `python fix_captions.py "transcripts/<stem>" fixes.json`
  Mike's known mishears are in Claude's local memory (`feedback_proofread_captions`), not
  here, because this repo is public.
  Also check the last cue ends near the end of the audio: Whisper can drop the final seconds
  (2026-12-15, "try again"); add cues by hand from the audio's loudness if so.

- `transcript_cut.py` - SHELVED experiment (2026-11-16). Cuts "um"s and shortens pauses using word
  timings, then renders with auto-editor (`--edit none`). Nothing in the pipeline calls it. Read
  the "Transcript-based cutting" entry in DECISIONS.md before resuming.
- `align_words.py` - forced alignment for `transcript_cut.py`, because Whisper's word times vary
  between runs. Runs in its own `align-venv` (CPU PyTorch + torchaudio, gitignored), called as a
  subprocess.

## Failed approaches
- **Vocabulary hint (faster-whisper `hotwords`), 2026-10-24 to 2026-10-25.** Passing Mike's
  corrected words to Whisper never fixed one ("hole" stayed "hole"), and any prompt restyles
  the whole transcript: a bare lowercase "hoe" cut sentence ends 80 -> 27 and lowercased "I";
  a punctuated version still changed ~20 unrelated words. Removed along with
  `learn_vocabulary.py`. Don't re-add hotwords/initial_prompt without re-reading DECISIONS.md.

## Usage note
As of 2026-07-31, `C:\Videos\scripts\automatic\watch-inbox.ps1` auto-calls this script the
moment it detects and moves a "video journal" (5+ min camera video) into
`C:\Videos\footage\backlog\phone\` - see that repo's README.md and the watcher script's own
comments. So a freshly-synced journal is often already transcribed by the time Mike asks.
When he still asks to "transcribe the most recent file" (e.g. for an older backlog file, or
if the auto-run failed - check `C:\Videos\scripts\logs\transcribe-auto.log`), that means the
newest file in `C:\Videos\footage\backlog\phone\` (see [[project_video_workflow]] in
Claude's memory for the full pipeline). Check that folder's contents sorted by modified time
rather than asking which file he means.

## Key decisions
See DECISIONS.md. Short version: full transcript fidelity (not fast keyword
classification from short samples, which is what the sibling `footage-triage` project
needs) is why this uses a real Whisper model end-to-end rather than ffmpeg's built-in
whisper filter. Originally built on the `openai-whisper` CLI + CUDA torch; switched to
`faster-whisper` (CTranslate2 backend) once measured ~4x faster on this GPU for the same
quality - see DECISIONS.md for the switch and why torch wasn't tried first.

## Known gotchas
- **`transcripts/` is gitignored, not absent.** The folder lives inside this public repo's
  checkout now (`C:\Coding\video-transcriber\transcripts`) - it's protected from ever being
  committed by `.gitignore`, not by living outside the repo like it used to. Don't remove
  that gitignore entry without re-reading DECISIONS.md.
- **This GPU (GTX 1060, Pascal, sm_61) doesn't support `int8_float16` compute type in
  CTranslate2** - fails with "Requested int8_float16 compute type, but the target device
  or backend do not support efficient int8_float16 computation." Plain `int8` works fine
  and is what `transcribe.py` uses.
- No dedicated venv for this project (unlike most other Coding projects) - relies on the
  machine's global Python install. See DECISIONS.md for why (written when the dependency
  was still torch-based and much heavier; `faster-whisper` alone is light enough that a
  venv would be cheap too, but there was no reason to add one once things worked).
- A 17-minute clip on this GPU with the `medium` model + `int8` took ~90 seconds (vs.
  ~5-6 minutes with the old `openai-whisper` CLI path). Batching (`BatchedInferencePipeline`)
  makes it faster still - see DECISIONS.md.
- **`BATCH_SIZE` is 4, not something larger.** It was originally 16, but that OOM'd on a
  real 31-minute video - `BatchedInferencePipeline` pads every segment in a batch to the
  longest one, so a batch with a couple of unusually long rambling segments (this tool's
  normal input) can spike VRAM well past what a short test clip suggested. If you're
  tempted to raise it for speed, re-verify against a long (30+ min) video first, not just
  a short one - see DECISIONS.md.
