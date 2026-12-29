# Soroka

English | [Русский](README.ru.md)

Soroka is a dictation app for Mac. Hold a key and speak, and the text appears in whatever app you are typing in, while
you are still talking. Speech is recognized on the Mac itself, without an account.

**[Download for macOS](https://soroka.ilyagrshn.com/download)** · [Website](https://soroka.ilyagrshn.com/en/)

It is for people who write a lot in Russian or English and don't want to send their voice to a server. Another 73
languages have a small model.

## Features

- Dictation into any text field with a held key: Fn, right ⌥ or right ⌘. Press the key twice to dictate hands-free.
- Text goes in as you speak, phrase by phrase. Words still being recognized show next to the cursor.
- Punctuation and capital letters, each of which you can turn off. Filler words are removed.
- Voice commands such as “new line” and “open quote”.
- Snippets: say “my email” and Soroka types the address you saved.
- A vocabulary for names and terms, a built-in one for design and development, and learning from your corrections.
- Other sound is turned down while you dictate.

The code also has call recording with a transcript for each speaker, and live captions. Both are unfinished and only
appear in Debug builds, not in the app you download.

## Languages

| Language | Model | Word error rate | Installed size |
|---|---|---:|---:|
| Russian | GigaAM v3 | 4.44% | 178.3 MB |
| English | Parakeet Unified EN | 4.13% | 561.3 MB |
| Russian, small model | TinyASR | 5.47% | 40.5 MB, with English and Ukrainian |
| English, small model | TinyASR | 8.26% | same file |
| Ukrainian | TinyASR | 7.51% | same file |
| German | TinyASR | 7.77% | 39.2 MB, with French |
| French | TinyASR | 9.15% | same file |
| Spanish | TinyASR | 5.26% | 39.1 MB, with Italian and Portuguese |
| Italian | TinyASR | 5.56% | same file |
| Portuguese | TinyASR | 7.39% | same file |
| 67 more languages, from Arabic to Vietnamese | TinyASR | see below | about 40–55 MB per file |

A common pack of 102.8 MB is installed as well. Word error rate is the share of words recognized wrongly, lower is
better. It was measured on the test part of FLEURS, clear read speech: 775 phrases for GigaAM and 100 for every other row.
Expect more errors with a distant microphone, above all from the small models. All measurements, with their conditions,
are in [METRICS.md](METRICS.md) (in Russian).

The 67 other languages come with 0.2.16. Of the 60 we could measure, those written with spaces between words range from 5% of
wrong words (Arabic, Slovak, Indonesian) to 32% (Sorani Kurdish). The app marks the weakest ones “Makes more mistakes”. There
were no recordings to measure Albanian, Bashkir, Kurmanji Kurdish, Norwegian Nynorsk, Sinhala, Tatar and Turkmen.

You choose the dictation language in Settings. Dictation does not detect it while you speak. The interface is in Russian
and English.

## Privacy

Recognition runs on the Mac. Your audio, the recognized text and your keystrokes are never sent anywhere, and dictation
audio is not saved to disk. Soroka reads the text around the cursor to continue your sentence correctly and, if learning
from corrections is on, to see which words you fixed. This stays on the Mac too.

The app connects to the internet for these things only:

| What | When | What is sent |
|---|---|---|
| Models | when you pick a language, and about once a day to check for new versions | the Soroka version |
| App updates ([Sparkle](https://sparkle-project.org)) | once a day; can be turned off | a normal web request, without a system profile |
| Technical metrics | once a day, unless you decline: “Send” is selected in advance during setup, and Settings can change it later | delays, counters and error codes, the Mac model, chip and memory, macOS and Soroka versions, interface language, installed packs. No text, audio, app names or persistent identifier |
| Support report | only when you send it from Settings | your note, Soroka's log since its last launch, speed measurements, permissions, settings and model state. No dictated text or audio. It reaches the developer as a file in Telegram |

As with any web request, the server sees your IP address. The code for the
[model and metrics server](Tools/cloudflare/nest-worker) does not store or log it.

Debug builds have developer tools that can save dictations to the Mac's disk for benchmarks. They are off by default and
missing from the released app.

## Requirements

- macOS 15 or later
- a Mac with Apple silicon
- an internet connection to download the models once

macOS asks for access to the microphone and for Accessibility, which Soroka uses to insert text. On macOS 27.3 and later,
Accessibility is called System & App Protection Override. The Fn key also needs Input Monitoring. After the first
download, macOS prepares the large models for the Neural Engine. Dictation runs on the CPU until that is done.

## Build from source

You need Xcode 27, [XcodeGen](https://github.com/yonaskolb/XcodeGen) and, optionally, SwiftLint. Checked with Xcode 27.3.

```sh
brew install xcodegen
git clone https://github.com/IlyaGrshin/Soroka.git
cd Soroka
xcodegen generate
xcodebuild -project Soroka.xcodeproj -target Soroka -configuration Debug ARCHS=arm64 \
  SYMROOT="$PWD/build.noindex" OBJROOT="$PWD/build.noindex/obj" \
  CODE_SIGN_STYLE=Manual CODE_SIGN_IDENTITY=- DEVELOPMENT_TEAM= ENABLE_HARDENED_RUNTIME=NO build
```

The result is `build.noindex/Debug/Soroka Dev.app`. It is signed for this Mac only, so macOS forgets the permissions you
granted after each rebuild. To keep them, sign with your own team: replace the last line with
`DEVELOPMENT_TEAM=<your team ID> build`.

Your build cannot download model packs: the keys to the model server are not in the repository. The TinyASR models are
public, so you can fetch them (about 120 MB) and link them into the app's models folder:

```sh
zsh Tools/convert/tinyasr/fetch.sh
zsh Tools/install_dev_models.sh
```

The script reports the models it did not find, which is expected. The large models have to be exported to Core ML first:
see [Tools/convert](Tools/convert/README.md).

The tests need no models:

```sh
cd Packages/SorokaKit && swift test
```

## Repository

| Folder | Contents |
|---|---|
| `App/Soroka` | the menu bar app: interface, dictation and call control, updates |
| `App/SorokaTestHost` | a test app that records when text was inserted |
| `Packages/SorokaKit` | all the logic, the tests and the `soroka-bench` and `soroka-pack` tools |
| `Bench` | benchmark manifests, scripts and baselines |
| `Tools/convert` | export of the models from PyTorch to Core ML |
| `Tools/cloudflare` | the model and metrics server, and the website |

The modules, project rules, known macOS traps and the backlog are in [CLAUDE.md](CLAUDE.md), written for a coding agent but
readable by people. Signing and release steps are in [Tools/RELEASE.md](Tools/RELEASE.md) (in Russian).

## Credits

| Component | Author | License |
|---|---|---|
| [GigaAM v3](https://huggingface.co/ai-sage/GigaAM-v3) | SaluteDevices | MIT |
| [Parakeet Unified EN 0.6B](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) | NVIDIA | NVIDIA Open Model License |
| [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | NVIDIA | OpenMDW 1.1 |
| [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), models and library | Telegram | Apache 2.0 |
| [Silero VAD](https://github.com/snakers4/silero-vad) | Silero Team | MIT |
| [Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) | Daily | BSD 2-Clause |
| [Sparkle](https://sparkle-project.org) | Sparkle contributors | MIT, with parts under other permissive licenses |

The full license texts are in [App/Soroka/Licenses.txt](App/Soroka/Licenses.txt). The benchmark texts have
[their own licenses](Bench/manifests/README.md).

## License

Copyright 2026 Ilya Grishin. Soroka's own code is licensed under the [Apache License 2.0](LICENSE). The models, third-party
components and benchmark texts keep their own licenses. The license gives no right to use the Soroka name or icon.
