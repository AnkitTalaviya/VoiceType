# VoiceType

Speak in **English, German, Hindi or Gujarati**, and clean, grammatically correct text is typed into whatever text box you're in: browser, WhatsApp, Word, Notepad, email, chat, and so on.

It lives in the system tray and runs entirely on your PC, free and offline:

- **Speech recognition**, through Microsoft's `onnxruntime` via `onnx-asr`:
  - English: **NVIDIA Parakeet v2**
  - German: **NVIDIA Parakeet v3** (multilingual)
  - Hindi and Gujarati: **AI4Bharat IndicConformer** (one model per language, built for Indian languages)
- **Ollama** with `gemma3:4b` fixes the grammar and removes "um", "äh", "मतलब" and self-corrections, in the language you spoke.
- The result is **pasted** into the focused field, and your clipboard text is put back afterwards.

## Use it

1. Start **VoiceType** from the Start menu (or double-click `VoiceType.bat`). A mic icon appears in the system tray, next to the clock.
2. Click in any text box.
3. **Hold Right Ctrl**, speak, then **release**. A small pill at the bottom of the screen shows *Listening · English → Transcribing → Polishing*, then the text appears.

- **Esc** while holding cancels the recording.
- **"scratch that"** removes what it just typed (say it in English, in any language mode).
- A very short tap is ignored, and Right Ctrl + another key (a normal shortcut) cancels the recording.
- **Right-click the tray icon** to switch language, turn AI cleanup on or off, switch style or AI model, mute sounds, start with Windows, open the settings, or quit.

## Languages

| Language | Speech model | Speed (CPU) |
|---|---|---|
| English | Parakeet v2 | about 0.2 s |
| Deutsch (German) | Parakeet v3 | about 0.2 s |
| हिन्दी (Hindi) | IndicConformer (Hindi) | about 0.3 s |
| ગુજરાતી (Gujarati) | IndicConformer (Gujarati) | about 0.3 s |

- **Switch language**: tray → *Speaking language*, or press **Ctrl+Alt+L** to step to the next one (Auto-detect → English → German → Hindi → Gujarati). The pill shows the language while you talk.
- **Auto-detect**: just speak any of the four languages. The English/German model listens first; if it isn't sure, the Hindi and Gujarati models try too, and the most confident one wins. The pill shows what it detected ("Gujarati · Polishing"). It costs nothing extra for English and German, and about 0.3–0.5 s extra for Hindi and Gujarati. Very short phrases that sound the same in several languages ("OK, thank you") can land on the wrong one; pick the language yourself if you need certainty. In this mode English uses Parakeet v3.
- The first time you use a language, its speech model is downloaded (German about 0.65 GB, Hindi and Gujarati about 0.14 GB each) and loaded. Later switches take a few seconds at most.
- **Hindi and Gujarati in Roman letters**: tray → *Speaking language* → *Type Hindi in Roman letters* (or Gujarati). You get chat-style text like "Main kal office aaunga." or "Hu kale office aavish." instead of Devanagari or Gujarati script. This works with or without AI cleanup.
- **Mixing in English words** works best in Roman-letter mode. The speech model writes English words in Hindi/Gujarati script ("first" → "ફસ્ટ"), and the AI spells them back in English: "First to mare office ma meeting chhe." VoiceType checks that every English word sounds like something you said, so the AI can't sneak in translations (मंदिर stays "mandir", never "temple"). Without AI cleanup, about 100 common English words are still recognized.
- Parakeet v3 recognizes German and English by itself, so English sentences still come out right in German mode.
- Voice corrections ("not Tuesday but today") are English only.

## AI models (tray → AI model)

| Model | Speed on this PC (RX 9070 XT GPU) | Speed on CPU only | Quality |
|---|---|---|---|
| `gemma3:4b` (default) | about 0.25 s | about 3–4 s | Best: natural, keeps your tone, handles German, Hindi and Gujarati |
| `qwen2.5:3b` | about 0.15 s | about 1.2 s | Good for English, but sometimes misses a mistake or rewords oddly |

Any model you add with `ollama pull <name>` shows up in the menu.

**GPU:** Ollama 0.40.21 runs the AI on the AMD RX 9070 XT through ROCm 7.1, picked automatically. Loading the model into the GPU takes about 12–15 s, so VoiceType keeps it loaded (`ollama_keep_alive: -1`, about 3 GB of the card's 16 GB). It frees that memory when you quit VoiceType, turn AI cleanup off, or switch models. To check: `ollama ps` should say `100% GPU`.

## Fix a word by voice (English)

If it typed a wrong word, **hold Right Ctrl again right away** and say the correction:

| Say | What happens |
|---|---|
| "not Tuesday but today" | Tuesday → today. Grammar around it is fixed too: "meet on Tuesday" → "meet today" |
| "I meant today, not Tuesday" | Same thing |
| "change Ravi to Ravi Kumar" | Same thing |
| "scratch that" / "undo that" | Removes your last dictation, or undoes your last correction (up to 20 steps back) |

- Works on everything VoiceType typed in that box **since your last click or keypress**, across several dictations. If the word appears more than once, the most recent one is changed.
- Numbers work too: "not five but six" changes 5 → 6.
- VoiceType can't read the text box, so it only remembers what *it* typed. After you click or type, it forgets, and you fix things by hand.
- If it can't find the word, it types what you said exactly and tells you. Say "scratch that" to remove it.
- Need to type a sentence like "Not today, but tomorrow." on purpose? Usually that works, because the AI can tell a sentence from a correction. If it doesn't, use the `raw_hotkey` (see settings).

## Styles

| Style | What it does |
|---|---|
| **Polish** (default) | Fixes grammar and rephrases awkward wording so it sounds natural and fluent. |
| **Fix grammar only** | Fixes mistakes but keeps your own words as much as possible. |
| *Your own* | In `config.json`, set `"style"` to any instruction, for example `"Make it formal and polite."` |

Example: *"um so i am having one doubt regarding the project can you revert back to me"* → *"I have a question about the project. Could you get back to me?"*

## Start automatically with Windows

Right-click the tray icon and tick **Start with Windows** (or run `add_to_startup.bat`; undo with `remove_from_startup.bat`).

VoiceType asks Windows to show its icon on the taskbar instead of hiding it behind the `^` arrow. You can change that in Windows Settings → Personalization → Taskbar → Other system tray icons.

## Settings (`config.json`)

Open it from the tray menu, then choose **Restart** in the tray to apply your changes.

| Setting | Default | Notes |
|---|---|---|
| `hotkey` | `"right ctrl"` | Any single key: `"f9"`, `"scroll lock"`, `"pause"`, `"insert"`… |
| `mode` | `"hold"` | `"toggle"` = press once to start, press again to stop |
| `raw_hotkey` | `""` | A second key that types exactly what you said, with no AI, e.g. `"f9"` or `"scroll lock"` |
| `language` | `"en"` | Speaking language: `"auto"`, `"en"`, `"de"`, `"hi"` or `"gu"` (also set from the tray) |
| `language_hotkey` | `"ctrl+alt+l"` | Steps to the next language. Any key combination; `""` turns it off |
| `cycle_languages` | `["en", "de", "hi", "gu"]` | Which languages the language hotkey steps through, in order, and which ones Auto-detect chooses from |
| `roman_script` | `{"hi": false, "gu": false}` | Type Hindi / Gujarati in Roman letters (also set from the tray) |
| `ai_cleanup` | `true` | Turn grammar fixing on or off |
| `style` | `"polish"` | `"polish"`, `"fix"`, or your own instruction |
| `custom_words` | `[]` | Names or terms the AI should spell right: `["Ankit", "Kubernetes"]` |
| `speech_models` | see Languages | Speech recognizer per language. Alternatives: `"onnx-community/whisper-large-v3-turbo"` (any language, but slow on a CPU and poor at Gujarati), `"nemo-canary-1b-v2"` (European languages) |
| `speech_quantization` | `"int8"` | `"int8"` is smaller and faster; `""` is full precision |
| `ollama_model` | `"gemma3:4b"` | Any Ollama model (`ollama pull <name>` first), also selectable from the tray. Bigger is smarter but slower |
| `ollama_keep_alive` | `-1` | How long the AI stays loaded in (GPU) memory after use. `-1` = always, so replies are instant. Set e.g. `"15m"` to free the memory when idle; the first dictation after that waits about 12–15 s while it reloads |
| `mic_device` | `null` | `null` = Windows default mic, or part of the mic's name |
| `sounds`, `show_overlay` | `true` | Start/stop beeps and the on-screen pill |
| `log_text` | `false` | Also write what you said into `voicetype.log` |

## Troubleshooting

- **Nothing happens**: run `VoiceType-debug.bat` to see the log live, or open `voicetype.log`.
- **"Still loading the Hindi speech model"**: the first use of Hindi or Gujarati downloads its model (about 0.14 GB). The tray icon turns indigo when it's ready.
- **Doesn't type into an admin window** (Task Manager, an elevated terminal): Windows blocks normal apps from typing into admin apps. Run VoiceType as administrator if you need that.
- **"AI not available, typed raw text"**: make sure Ollama is running (it normally starts with Windows) and that `ollama list` shows `gemma3:4b`.
- **Wrong microphone**: set your default mic in Windows Sound settings, or set `mic_device`.
- **Ctrl+Alt+L does something else in an app**: set `language_hotkey` to another combination, e.g. `"ctrl+alt+shift+l"`.
- **"An Application Control policy has blocked this file"**: Windows Smart App Control blocks unsigned add-ons. VoiceType only uses libraries it allows (`onnxruntime` is signed by Microsoft). If you swap in other libraries, they may get blocked.

## Reinstall on another PC

Install [Python](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download), then run `setup.bat`. It installs everything, downloads the models and adds VoiceType to the Start menu.

Command-line options: `voicetype.py --install` (Start menu entry), `--startup on|off`, `--download-models`, `--uninstall` (removes the Start menu and startup entries).
