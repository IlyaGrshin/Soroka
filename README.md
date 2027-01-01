<p align="center"><img src="Tools/cloudflare/site-worker/public/icon-512.png" width="144" height="144" alt=""></p>

<h1 align="center">Soroka</h1>

<p align="center"><b>Dictation that stays on your device</b><br>Speak, and your words appear in any app while you are still talking.</p>

<p align="center"><a href="https://soroka.ilyagrshn.com/download"><b>Download for macOS</b></a> &nbsp;·&nbsp; <a href="https://soroka.ilyagrshn.com/en/">Website</a></p>

<p align="center"><sub>Free. macOS 15 or later, Apple silicon.</sub></p>

## Why Soroka?

<table>
<tr>
<td width="33%" align="center" valign="top">

**Private**

Your voice and your text never leave your device. Speech is recognized right on it.

</td>
<td width="33%" align="center" valign="top">

**Live**

Text goes in phrase by phrase as you speak. The newest words show next to the cursor.

</td>
<td width="33%" align="center" valign="top">

**Everywhere**

Mail, chats, documents, code: Soroka types wherever you can.

</td>
</tr>
<tr>
<td width="33%" align="center" valign="top">

**Accurate**

96 of 100 words are right in clear Russian and English speech. [How we measured](#languages)

</td>
<td width="33%" align="center" valign="top">

**Multilingual**

75 languages, from Arabic to Vietnamese. Download only the ones you speak.

</td>
<td width="33%" align="center" valign="top">

**Offline**

Download a language once, then dictate without internet.

</td>
</tr>
<tr>
<td width="33%" align="center" valign="top">

**Tidy**

Punctuation and capital letters are added, filler words are removed.

</td>
<td width="33%" align="center" valign="top">

**Personal**

Soroka knows your names and terms, and learns from your corrections.

</td>
<td width="33%" align="center" valign="top">

**Open**

No account and no subscription. The code is open under Apache 2.0.

</td>
</tr>
</table>

## How it works

1. **Hold** Fn, right ⌥ or right ⌘. Press the key twice to dictate hands-free.
2. **Speak.** Other sound is turned down while you dictate.
3. **Release.** The text is already in place.

Say “new line” or “open quote” to format as you go. Say “my email”, and a snippet types the address you saved.

## Languages

| | Model | Wrong words | On disk |
|---|---|---:|---:|
| **Russian** | GigaAM v3 | 4.44% | 178.3 MB |
| **English** | Parakeet Unified EN | 4.13% | 561.3 MB |
| **73 more languages** | TinyASR | 5–32% | 37–52 MB per file |

Russian and English also have a small model, 40.5 MB for both. You choose the dictation language in Settings: Soroka does not
detect it while you speak. The interface is in Russian and English.

<details>
<summary><b>Accuracy by language and how it was measured</b></summary>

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
| 67 more languages, from Arabic to Vietnamese | TinyASR | see below | 37–52 MB per file |

A common pack of 17.4 MB is installed as well. Word error rate is the share of words recognized wrongly, lower is
better. It was measured on the test part of FLEURS, clear read speech: 775 phrases for GigaAM and 100 for every other row.
Expect more errors with a distant microphone, above all from the small models. All measurements, with their conditions,
are in [METRICS.md](METRICS.md) (in Russian).

Of the 67 other languages we could measure 60. Those written with spaces between words range from 5% of
wrong words (Arabic, Slovak, Indonesian) to 32% (Sorani Kurdish). The app marks the weakest ones “Makes more mistakes”. There
were no recordings to measure Albanian, Bashkir, Kurmanji Kurdish, Norwegian Nynorsk, Sinhala, Tatar and Turkmen.

</details>

## Privacy

**Your audio, your text and your keystrokes are never sent anywhere.** Dictation audio is not saved to disk. Soroka reads
the text around the cursor to continue your sentence correctly and, if learning from corrections is on, to see which words
you fixed. This stays on your device too.

Soroka goes online to download models, check for updates and send technical metrics: delays, counters and error codes. “Send” is
selected in advance during setup. You can decline there or later in Settings.

<details>
<summary><b>Everything Soroka sends, and when</b></summary>

| What | When | What is sent |
|---|---|---|
| Models | when you pick a language, and about once a day to check for new versions | the Soroka version |
| App updates ([Sparkle](https://sparkle-project.org)) | once a day; can be turned off | a normal web request, without a system profile |
| Technical metrics | once a day, unless you decline: “Send” is selected in advance during setup, and Settings can change it later | delays, counters and error codes, the Mac model, chip and memory, macOS and Soroka versions, interface language, installed packs. No text, audio, app names or persistent identifier |
| Technical metrics, Android | once a day, only after you tap “Send”; Settings can change it later | counters of dictations, errors and crashes with their place in Soroka's code, the phone's maker and memory, Android and Soroka versions. No text, audio, app names, languages, phone model or identifier |
| Technical metrics, iPhone | once a day, only after you tap “Send”; Settings can change it later | counters of dictations, errors and crashes with their place in Soroka's code, how long the microphone takes to start, the iPhone's model, iOS and Soroka versions. Only the app sends them, the keyboard has no network code. No text, audio, app names, languages or identifier |
| Support report | only when you send it from Settings | your note, Soroka's log since its last launch, speed measurements, permissions, settings and model state. No dictated text or audio. It reaches the developer as a file in Telegram |

As with any web request, the server sees your IP address. The code for the
[model and metrics server](Tools/cloudflare/nest-worker) does not store or log it.

Debug builds have developer tools that can save dictations to the Mac's disk for benchmarks. They are off by default and
missing from the released app.

</details>

## Requirements

- macOS 15 or later
- a Mac with Apple silicon
- an internet connection to download the models once

macOS asks for access to the microphone and for Accessibility, which Soroka uses to insert text. On macOS 27.3 and later,
Accessibility is called System & App Protection Override. The Fn key also needs Input Monitoring. After the first
download, macOS prepares the large models for the Neural Engine. Dictation runs on the CPU until that is done.

## For developers

Soroka is a native Swift app. The large models run on the Neural Engine through Core ML, the small ones on the CPU. All
measurements are in [METRICS.md](METRICS.md) (in Russian).

<details>
<summary><b>Build from source</b></summary>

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

</details>

<details>
<summary><b>What is where</b></summary>

| Folder | Contents |
|---|---|
| `App/Soroka` | the menu bar app: interface, dictation control, updates |
| `App/SorokaTestHost` | a test app that records when text was inserted |
| `Packages/SorokaKit` | all the logic, the tests and the `soroka-bench` and `soroka-pack` tools |
| `Bench` | benchmark manifests, scripts and baselines |
| `Tools/convert` | export of the models from PyTorch to Core ML |
| `Tools/cloudflare` | the model and metrics server, and the website |

The modules, project rules, known macOS traps and the backlog are in [CLAUDE.md](CLAUDE.md), written for a coding agent but
readable by people. Signing and release steps are in [Tools/RELEASE.md](Tools/RELEASE.md) (in Russian).

</details>

## Credits

| Component | Author | License |
|---|---|---|
| [GigaAM v3](https://huggingface.co/ai-sage/GigaAM-v3) | SaluteDevices | MIT |
| [Parakeet Unified EN 0.6B](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) | NVIDIA | NVIDIA Open Model License |
| [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), models and library | Telegram | Apache 2.0 |
| [Silero VAD](https://github.com/snakers4/silero-vad) | Silero Team | MIT |
| [Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) | Daily | BSD 2-Clause |
| [Sparkle](https://sparkle-project.org) | Sparkle contributors | MIT, with parts under other permissive licenses |

The full license texts are in [App/Soroka/Licenses.txt](App/Soroka/Licenses.txt). The benchmark texts have
[their own licenses](Bench/manifests/README.md).

## License

Copyright 2026 Ilya Grishin. Soroka's own code is licensed under the [Apache License 2.0](LICENSE). The models, third-party
components and benchmark texts keep their own licenses. The license gives no right to use the Soroka name or icon.
