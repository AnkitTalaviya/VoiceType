"""Fast checks of VoiceType's logic. No microphone, speech models or Ollama needed.

Run from the project folder:  .venv\\Scripts\\python.exe -m unittest discover tests
"""
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import voicetype as v  # noqa: E402


class VoiceCommands(unittest.TestCase):
    def test_corrections(self):
        cases = {
            "Not Tuesday, but today.": ("replace", "Tuesday", "today"),
            "No, not Tuesday, it's today.": ("replace", "Tuesday", "today"),
            "I meant Friday, not Monday.": ("replace", "Monday", "Friday"),
            "Change Ravi to Ravi Kumar.": ("replace", "Ravi", "Ravi Kumar"),
            "Scratch that.": ("undo", "", ""),
        }
        for said, want in cases.items():
            cmd = v.parse_command(said)
            self.assertEqual((cmd.kind, cmd.old, cmd.new), want, said)

    def test_sentences_are_not_commands(self):
        for said in ("Not only fast but also cheap.", "Scratch that, I'll call later.",
                     "Not now but later we can talk about the budget for next quarter and more."):
            self.assertIsNone(v.parse_command(said), said)

    def test_other_languages_only_undo(self):
        self.assertEqual(v.parse_command("Scratch that.", undo_only=True).kind, "undo")
        self.assertIsNone(v.parse_command("Not Tuesday but today.", undo_only=True))

    def test_find_and_replace_word(self):
        buf = "Let's meet on Tuesday at 5 PM. "
        s, e = v.find_target(buf, "five")
        self.assertEqual(buf[s:e], "5")
        self.assertEqual(v.replacement(buf, s, e, "six"), "6")


class AiOutput(unittest.TestCase):
    def test_tidy(self):
        self.assertEqual(v.tidy_llm_output('"Hello there."', "hello there"), "Hello there.")
        self.assertEqual(v.tidy_llm_output("Here's the corrected text: Hello.", "hello"), "Hello.")
        self.assertEqual(v.tidy_llm_output("", "hello there"), "hello there")

    def test_rewrites_pass_the_answer_guard(self):
        for lang, examples in v.EXAMPLES.items():
            for ex in examples:
                for out in ex[1:]:
                    self.assertFalse(v.looks_like_answer(out, ex[0], lang), out)

    def test_answers_are_caught(self):
        answers = [
            ("write a haiku about the ocean", "Blue waves crash and roll,\nSecrets deep within the sea,\nPeaceful, endless blue."),
            ("what is the capital of france", "The capital of France is Paris, a city famous for the Eiffel Tower."),
            ("give me three names for a coffee shop", "Bean There, The Daily Grind, Brew Haven."),
        ]
        for said, out in answers:
            self.assertTrue(v.looks_like_answer(out, said), said)

    def test_translations_are_caught(self):
        self.assertEqual(v.translated_words("First તો મારે bank જવું છે.", "ફસ્ટ તો મારે બેંક જવું છે", "gu"), [])
        self.assertEqual(
            v.translated_words("कल हम temple जाएंगे और market से सब्जी लेंगे।", "कल हम मंदिर जाएंगे और बाजार से सब्जी लेंगे", "hi"),
            ["temple", "market"],
        )

    def test_prompts_for_every_language(self):
        c = v.Cleaner(dict(v.DEFAULT_CONFIG))
        for lang in v.LANGUAGES:
            for style in ("polish", "fix", "Make it formal."):
                for mixed in (False, True):
                    c.cfg["style"] = style
                    msgs = c.messages("x", lang, mixed)
                    self.assertEqual(len(msgs), 2 + 2 * len(v.EXAMPLES[lang]))
                    self.assertNotIn("{", msgs[0]["content"])


class RomanLetters(unittest.TestCase):
    def test_hindi(self):
        self.assertEqual(
            v.romanize("मैं आज शाम को थोड़ा लेट आऊंगा क्योंकि मुझे डॉक्टर के पास जाना है।", "hi"),
            "Main aaj shaam ko thoda late aaunga kyonki mujhe doctor ke paas jana hai.",
        )
        self.assertEqual(v.romanize("हम लंच करेंगे, उसको समझना चाहिए।", "hi"), "Hum lunch karenge, usko samajhna chahiye.")

    def test_gujarati(self):
        self.assertEqual(v.romanize("કેમ છો? મજામાં છું.", "gu"), "Kem chho? Majama chhu.")
        self.assertEqual(v.romanize("હું વિચારતો હતો કે આપણે કાલે 6 વાગ્યે office માં મળીએ.", "gu"),
                         "Hu vicharto hato ke aapne kale 6 vagye office ma maliye.")

    def test_latin_text_is_kept(self):
        self.assertEqual(v.romanize("Meeting at 5 PM, ok?", "hi"), "Meeting at 5 PM, ok?")


class Replacements(unittest.TestCase):
    def test_whole_words_and_capitals(self):
        fixes = {"phast": "first", "Talavia": "Talaviya", "ફસ્ટ": "first"}
        self.assertEqual(v.apply_replacements("Phast I go, phastest stays.", fixes), "First I go, phastest stays.")
        self.assertEqual(v.apply_replacements("ask talavia", fixes), "ask Talaviya")
        self.assertEqual(v.apply_replacements("ફસ્ટ તો મારે", fixes), "first તો મારે")


class Audio(unittest.TestCase):
    SR = v.Recorder.SR

    def test_drop_repeats(self):
        self.assertEqual(v.drop_repeats("आपने तॉम्हा तॉम्हा तॉम्हा तॉम्हा"), "आपने तॉम्हा")
        self.assertEqual(v.drop_repeats("देखा देखा ठीक है"), "देखा देखा ठीक है")

    def test_trim_silence(self):
        rng = np.random.default_rng(0)
        speech = (np.sin(np.arange(self.SR) / 5) * 0.3).astype(np.float32)
        quiet = (rng.standard_normal(self.SR) * 0.002).astype(np.float32)
        out = v.trim_silence(np.concatenate([quiet, speech, quiet]))
        self.assertLess(len(out), 1.5 * self.SR)  # most of the 2 s of quiet is gone
        self.assertGreaterEqual(len(out), self.SR)  # the speech is all there

    def test_split_long_audio(self):
        audio = np.random.default_rng(1).standard_normal(61 * self.SR).astype(np.float32)
        pieces = v.split_long_audio(audio)
        self.assertEqual(sum(map(len, pieces)), len(audio))
        self.assertTrue(all(len(p) <= 28 * self.SR for p in pieces))

    def test_every_model_gets_long_recordings_in_pieces(self):
        # In one go, 2 minutes took 3 GB and 2x the time, with 2-3x the word errors.
        model = v.Transcriber.__new__(v.Transcriber)
        model.trim = True
        audio = (np.random.default_rng(2).standard_normal(150 * self.SR) * 0.1).astype(np.float32)
        pieces = model._pieces(audio)
        self.assertGreaterEqual(len(pieces), 6)
        self.assertTrue(all(len(p) <= 28.25 * self.SR for p in pieces))
        self.assertEqual(model._pieces(np.zeros(self.SR, np.float32)), [])


class AutoDetect(unittest.TestCase):
    LANGS = ["en", "de", "hi", "gu"]

    def test_order_starts_with_last_language(self):
        self.assertEqual(v.detection_order(None, self.LANGS), ["en", "de", "gu", "hi"])
        self.assertEqual(v.detection_order("de", self.LANGS), ["de", "en", "gu", "hi"])
        self.assertEqual(v.detection_order("hi", self.LANGS), ["gu", "hi", "en", "de"])  # Gujarati model judges both
        self.assertEqual(v.detection_order("hi", ["en", "hi"]), ["hi", "en"])

    def test_one_sure_model_is_enough(self):
        self.assertTrue(v.auto_accept("en", {"en": ("Okay, thank you.", -0.02)}))
        self.assertTrue(v.auto_accept("de", {"de": ("Ja, passt.", -0.05)}))
        self.assertFalse(v.auto_accept("de", {"de": ("Ja.", -0.30)}))

    def test_gujarati_needs_gujarati_grammar(self):
        self.assertTrue(v.auto_accept("gu", {"gu": ("મજા નથી આવતી આમાં", -0.03)}))
        # Hindi speech that the Gujarati model wrote down confidently (a real case): not accepted as Gujarati
        hindi_as_gujarati = {"gu": ("મેરા ફોન ચાર્જ નહી હો રહા હૈ મેં તુમહે બાદ મ કોલ કરતા હું", -0.08)}
        self.assertFalse(v.auto_accept("gu", hindi_as_gujarati))
        results = {**hindi_as_gujarati, "hi": ("मेरा फोन चार्ज नहीं हो रहा है मैं तुम्हें बाद में कॉल करता हूं", -0.10)}
        self.assertTrue(v.auto_accept("hi", results) or v.indian_decision(results) == "hi")

    def test_unsure_models_compared_to_their_usual_level(self):
        results = {"en": ("Majana tiamtiama", -0.81), "de": ("Mascha", -0.6), "gu": ("મજા નથી", -0.30), "hi": ("मजा", -0.5)}
        self.assertEqual(v.auto_choose(results), "gu")


class FakeModel:
    def __init__(self, text, score, fail=False):
        self.text, self.score, self.fail, self.heard = text, score, fail, []

    def scored(self, audio, lang):
        if self.fail:
            raise RuntimeError("model crashed")
        self.heard.append(len(audio))
        return self.text, self.score

    def __call__(self, audio, lang):
        self.heard.append(len(audio))
        return "rest"


def bare_app(**cfg) -> v.App:
    """An App without the tray, overlay, keyboard hook or speech models."""
    app = v.App.__new__(v.App)
    app.cfg = {**v.DEFAULT_CONFIG, **cfg}
    app.tray, app.recording, app.busy, app.message_until = None, False, False, 0.0
    app.stt, app.stt_loading, app.stt_guard, app.stt_locks = {}, set(), threading.Lock(), {}
    app.last_auto_lang = None
    app.shown = []
    app.ui = app.shown.append
    app.overlay = type("Overlay", (), {"hide": "HIDE", "show": lambda *a, **k: None})()
    return app


class AppBehavior(unittest.TestCase):
    def test_messages_stay_up_after_a_dictation(self):
        # "Didn't catch that" used to be hidden right away by the "done" state that followed it.
        app = bare_app()
        app.flash("Didn't catch that, try again", "info", 2)
        app.set_state("idle")
        self.assertNotIn("HIDE", app.shown)
        app.message_until = 0.0
        app.set_state("idle")
        self.assertIn("HIDE", app.shown)

    def test_language_key_ignores_modifiers_windows_lost(self):
        app = bare_app()
        app.lang_keys, app.down = ["ctrl", "alt", "l"], {"ctrl", "alt"}
        real = v.user32
        try:
            v.user32 = type("U", (), {"GetAsyncKeyState": staticmethod(lambda vk: 0)})()  # keys are up
            self.assertFalse(app.is_language_hotkey("l"))  # e.g. after Ctrl+Alt+Del
            self.assertEqual(app.down, set())
            app.down = {"left ctrl", "alt"}
            v.user32 = type("U", (), {"GetAsyncKeyState": staticmethod(lambda vk: -0x8000)})()  # held
            self.assertTrue(app.is_language_hotkey("l"))
        finally:
            v.user32 = real

    def test_stepping_through_languages_loads_only_the_last(self):
        app = bare_app(language="gu")
        loaded = []

        def load_model(name, label, startup=False):
            loaded.append(name)
            app.stt[name] = object()

        app.load_model, app.flash, app.set_state = load_model, lambda *a, **k: None, lambda *a, **k: None
        app.stt[app.speech_model("gu")] = object()
        real_save = v.save_config
        v.save_config = lambda cfg: None
        try:
            for lang in (v.AUTO, "en", "de"):  # three quick presses of the language key
                app.set_language(lang, delay=0.2)
            deadline = time.monotonic() + 5
            while (app.stt_loading or not app.speech_ready()) and time.monotonic() < deadline:
                time.sleep(0.02)
        finally:
            v.save_config = real_save
        self.assertEqual(loaded, [app.speech_model("de")])
        self.assertEqual(set(app.stt), {app.speech_model("de")})  # Gujarati freed too

    def test_auto_detect_on_long_recording_and_crashed_model(self):
        app = bare_app(language=v.AUTO)
        models = {"en": FakeModel("", -99.0, fail=True), "de": FakeModel("Ja, das passt so.", -0.02),
                  "gu": FakeModel("x", -1.0), "hi": FakeModel("x", -1.0)}
        app.load_speech = lambda lang, startup=False: models[lang]
        audio = (np.random.default_rng(3).standard_normal(70 * v.Recorder.SR) * 0.1).astype(np.float32)
        lang, text = app.detect(audio)
        self.assertEqual((lang, text), ("de", "Ja, das passt so. rest"))  # the crashed English model was skipped
        first, rest = models["de"].heard
        self.assertLessEqual(first, 28 * v.Recorder.SR)  # detection listens to the first piece only
        self.assertEqual(first + rest, len(audio))
        self.assertEqual(models["gu"].heard, [])

    def test_auto_detect_goes_on_when_a_model_hears_nothing(self):
        # Real case: after English, a German sentence came out of the English model as nothing at all,
        # and auto-detect said "Didn't catch that".
        app = bare_app(language=v.AUTO)
        app.last_auto_lang = "en"
        models = {"en": FakeModel("", -99.0), "de": FakeModel("Ich komme heute etwas später.", -0.03),
                  "gu": FakeModel("x", -1.0), "hi": FakeModel("x", -1.0)}
        app.load_speech = lambda lang, startup=False: models[lang]
        audio = (np.random.default_rng(4).standard_normal(3 * v.Recorder.SR) * 0.1).astype(np.float32)
        self.assertEqual(app.detect(audio), ("de", "Ich komme heute etwas später."))
        self.assertEqual(app.detect(np.zeros(v.Recorder.SR, np.float32))[1], "")  # real silence


class Keyboard(unittest.TestCase):
    def test_key_names(self):
        aliases = v.key_aliases(["right ctrl", "shift", "esc"])
        for key in ("right ctrl", "shift", "esc"):
            self.assertEqual(aliases[key], key)
        self.assertEqual(v.key_vk("right ctrl"), 0xA3)


class Config(unittest.TestCase):
    def test_migration_from_old_config(self):
        path = Path(tempfile.mkdtemp()) / "config.json"
        path.write_text(json.dumps({
            "speech_model": "whisper-base", "language": "xx", "cycle_languages": ["gu", "EN", "zz"],
            "speech_models": {"gu": v.WHISPER_TURBO}, "style": "fix",
        }), encoding="utf-8")
        old, v.CONFIG_PATH = v.CONFIG_PATH, path
        try:
            cfg = v.load_config()
        finally:
            v.CONFIG_PATH = old
        self.assertEqual(cfg["language"], "en")
        self.assertEqual(cfg["cycle_languages"], ["gu", "en"])
        self.assertEqual(cfg["speech_models"]["gu"], v.INDIC_CONFORMER.format("gu"))  # Whisper -> IndicConformer
        self.assertEqual(cfg["style"], "fix")  # your own settings are kept
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["config_version"], 3)

    def test_german_moves_off_parakeet_v3(self):
        path = Path(tempfile.mkdtemp()) / "config.json"
        path.write_text(json.dumps({"config_version": 2, "speech_models": {"de": v.PARAKEET_V3}}), encoding="utf-8")
        old, v.CONFIG_PATH = v.CONFIG_PATH, path
        try:
            self.assertEqual(v.load_config()["speech_models"]["de"], v.GERMAN_FASTCONFORMER)
        finally:
            v.CONFIG_PATH = old

    def test_mistake_in_config_keeps_a_copy(self):
        folder = Path(tempfile.mkdtemp())
        path = folder / "config.json"
        for broken in ('{"replacements": {"phast": "first"},}', "[1, 2]", '{"config_version": "two"}'):
            path.write_text(broken, encoding="utf-8")
            old, v.CONFIG_PATH = v.CONFIG_PATH, path
            try:
                cfg = v.load_config()
                v.save_config(cfg)  # what the next change in the tray does
            finally:
                v.CONFIG_PATH = old
            self.assertEqual(cfg["language"], "en")
            if broken.startswith(("{\"r", "[")):
                self.assertEqual((folder / "config.broken.json").read_text(encoding="utf-8"), broken)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["config_version"], 3)
            self.assertFalse((folder / "config.json.tmp").exists())
        v.config_problem = None

    def test_auto_language_is_kept(self):
        path = Path(tempfile.mkdtemp()) / "config.json"
        path.write_text(json.dumps({"language": "auto", "config_version": 2}), encoding="utf-8")
        old, v.CONFIG_PATH = v.CONFIG_PATH, path
        try:
            self.assertEqual(v.load_config()["language"], "auto")
        finally:
            v.CONFIG_PATH = old


if __name__ == "__main__":
    unittest.main()
