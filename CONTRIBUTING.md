# Contributing

The most useful thing you can send is a [voice report](https://github.com/FiraYuld/voiceover-cleanup/issues/new?template=voice-report.yml):
how the tool did on your language, voice and microphone. You don't need to write any code for that.

## Changing the code

Set up the project and run the tests as shown under [Development](README.md#development) in the README.

- For anything bigger than a small fix, open an issue first.
- If the sound of the result changes, say so in the pull request and describe what you compared by ear:
  which language, what kind of voice, what got better and what got worse.
- A bug fix should come with a test that fails without it. `tests/synth.py` generates speech-like sound.
- Don't add recordings to the repository, and don't attach other people's voices without their consent.
- Write code and comments in English. Issues can be in English or Russian.
