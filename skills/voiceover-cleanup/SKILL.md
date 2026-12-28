---
name: voiceover-cleanup
description: Cleans up a raw voice-over or other single-speaker recording locally with the voiceover-cleanup command line tool. Removes steady noise, shortens long pauses, softens breaths, repairs mouth clicks, sets loudness to -17 LUFS, joins parts. Use when the user shares a WAV, MP3, M4A or other voice recording and asks to clean it, remove noise, cut pauses or silence, remove mouth clicks, or level the volume.
---

# Voiceover Cleanup

Turns a raw voice-over into one that is ready for a video editor: less steady noise, shorter pauses, even loudness,
optional mouth click repair. Everything runs locally on the CPU, nothing is uploaded, and the source file is never changed.

## Before the first run

Run `voiceover-cleanup --version`. If the command is missing, ask the user for permission to install it:

```
uv tool install git+https://github.com/FiraYuld/voiceover-cleanup
```

`pipx install git+https://github.com/FiraYuld/voiceover-cleanup` works too. Python 3.12 or newer is needed.
FFmpeg comes with the dependencies.

## Choose the mode

Use `dense` unless the request says otherwise.

| The user wants | Mode |
|---|---|
| "clean up my voice-over" | `dense` |
| mouth clicks or smacking removed | `dense-gentle`; if clicks remain, `dense-balanced` |
| longer, calmer pauses | `standard` |
| the same duration, or the sound belongs to a video | `no-cuts` |
| only pauses cut, sound untouched | `trim-only` |

Every mode except `no-cuts` changes the timing. If the recording is already synced to a video and the
user did not ask for cuts, use `no-cuts` and say why.

## Run

```
voiceover-cleanup process "<recording>" --name <short-name>
voiceover-cleanup process "<recording>" --mode no-cuts
voiceover-cleanup merge --name <short-name> "<part 1>" "<part 2>"
```

Results are written next to the source; `--out-dir` changes that. Several parts of one voice-over: `merge`
first, then `process` the merged file. Separate pickups stay separate files.

The source file is never changed. If a result already exists, pick a new name such as `<name>-v2`.
Use `--force` only when the user asks to replace that file.

## Check the result

1. A non-zero exit code means nothing usable was made. Pass on the error text.
2. Loudness should be close to -17 LUFS (not in `trim-only`), with 0 clipped samples.
3. Compare the duration before and after. If more than about 40% was removed, tell the user and suggest
   listening before they use it: quiet speech may have been taken for a pause.
4. If the summary has a `WARNING` about the first sound, give its time and ask the user to listen there.

The `*-report.json` file next to the result lists the edits with their times in the source recording.

## Tell the user

Give the path of the result, the duration before and after, the loudness, the number of edits and any
warnings. You checked numbers, not the sound, so say that you have not listened to it.

The tool has been tested by ear mostly on Russian speech, with one male and one female voice. Mention this
when the recording is in another language or has music, several speakers or changing noise.
