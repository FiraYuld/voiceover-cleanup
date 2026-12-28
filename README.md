# voiceover-cleanup

**English** | [Русский](README.ru.md)

Turns a raw voice-over into one you can drop into a video editor. It removes steady background noise,
shortens long pauses, softens breaths between phrases and sets the loudness. Everything runs on your
computer's CPU: no GPU, no account, no uploads.

Use it from the command line, or install the included skill and ask Claude Code or Codex to
"clean up my voice-over".

![The same recording before and after: pauses are shorter and the level is even](docs/before-after.png)

**[▶ Hear it before and after](docs/demo.mp4)** (22-second video with sound).
Noise and longer pauses were added to a public-domain reading, then it was cleaned with the default settings.

I made it for my own YouTube videos and use it regularly.

## Quick start

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/) (or pipx). FFmpeg is installed for you.

```
uv tool install git+https://github.com/FiraYuld/voiceover-cleanup
voiceover-cleanup process my-recording.wav
```

You get two files next to the recording, which itself is never changed:

- `my-recording-cleaned.wav`, 24-bit, 48 kHz, mono;
- `my-recording-cleaned-report.json`, a list of every edit with its time.

WAV, FLAC, MP3, M4A, OGG and anything else FFmpeg can read will work as input.

## Use it with an AI agent

Paste this into Claude Code or Codex:

> Install the voiceover-cleanup tool and its skill by following the README at
> https://github.com/FiraYuld/voiceover-cleanup

Or do it by hand: install the tool as above, then add the skill with [skills.sh](https://skills.sh) (needs Node.js):

```
npx skills add FiraYuld/voiceover-cleanup -g
```

`-g` makes it available in all your projects; leave it out to install into the current one. Without Node.js, copy the
folder [`skills/voiceover-cleanup`](skills/voiceover-cleanup) into `~/.claude/skills/` for Claude Code or
`~/.agents/skills/` for Codex.

After that, give the agent a recording and say what you want: "clean this up", "only remove the noise, keep
the length", "get rid of the mouth clicks". The skill tells it which mode to pick, what to check and what to
report back.

## Modes

| `--mode` | What it does |
|---|---|
| `dense` (default) | Noise reduction, −17 LUFS, pauses over 0.42 s cut to 0.22–0.40 s, sounds in pauses lowered by 34 dB |
| `dense-gentle` | `dense` plus gentle mouth click repair |
| `dense-balanced` | `dense` plus stronger mouth click repair |
| `standard` | Longer pauses (0.27–0.48 s) and softer breath reduction, 28 dB |
| `no-cuts` | Noise and loudness only; duration, sample rate and channels (up to 5) stay the same |
| `trim-only` | Shorter pauses only; the voice itself is not processed |

If the sound is already synced to a video, use `no-cuts`: every other mode changes the timing.

Recorded in several parts? Join them first:

```
voiceover-cleanup merge --name episode-12 part1.wav part2.wav
voiceover-cleanup process episode-12-merged.wav --name episode-12
```

Useful options: `--name`, `--out-dir`, and `--force` to replace an existing result.

## How it works

1. [Silero VAD](https://github.com/snakers4/silero-vad), a 2 MB neural network, finds where you speak.
2. The quietest parts of the recording give a noise profile, which is subtracted from the whole file.
   A 135 Hz high-pass filter removes rumble.
3. Optionally, FFmpeg's `adeclick` finds short clicks. Only repairs that are short and quiet compared with
   the sound around them are kept.
4. Loudness is set to −17 LUFS with peaks limited to −1.2 dBFS.
5. Long pauses are shortened, and what is left in them is turned down. The start of the first word is found
   separately, because soft consonants are easy to cut off.

## Speed

On a laptop with an Intel Core i7-13620H, `dense` runs about 25 times faster than real time: a 10-minute
recording takes about 25 seconds. This is the median of 36 real recordings, each 5 to 23 minutes long. Click repair is slower: 48 seconds in a
10-minute test.

The whole file is kept in memory. That 10-minute test, a 44.1 kHz stereo file, peaked at 3.3 GB of RAM, so
split very long recordings.

## Limitations

- **Tested by ear mostly on Russian**, with one male and one female voice. In English, only the short demo above
  has been checked. Nothing in it is specific to Russian, but other languages and voices are unproven.
  [Tell me how it worked on yours](https://github.com/FiraYuld/voiceover-cleanup/issues/new?template=voice-report.yml).
- It is made for one speaker and steady noise such as a fan or hiss. Music, street noise and several
  speakers have not been tested.
- Noise is reduced, not erased: by about 12 dB in the demo above. If the noise in your recording is already loud,
  you will still hear some of it behind the voice.
- The 135 Hz filter can thin out a very deep voice.
- Breaths inside a phrase stay. Only sounds in the gaps between words are turned down.
- Click repair is a signal filter, not a detector of mouth sounds. Listen to the result.
- `dense` and `standard` modes produce mono.

## Development

```
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"    # .venv/bin/python on Linux and macOS
.venv/Scripts/python -m pytest
```

The tests use generated speech-like sound, so they need no recordings. The only voice in the repository is the
public-domain reading in the demo video.

When you report a problem, attach the `*-report.json` file. It contains file names but no folder paths.

## License

[MIT](LICENSE). Silero VAD is included under its own MIT license; see
[third-party notices](THIRD_PARTY_NOTICES.md).
