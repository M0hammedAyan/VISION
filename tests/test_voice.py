import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from vision import voice
from vision.constants import AGENT_IDS


class VoiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.config_path = self.root / "config" / "voices.yaml"
        self.config_path.parent.mkdir(parents=True)
        self.voice_dir = self.root / "data" / "voices"
        self.voice_dir.mkdir(parents=True)
        agents = {}
        for index, agent in enumerate(sorted(AGENT_IDS)):
            model_path = f"data/voices/test-{agent}.onnx"
            model_file = self.root / model_path
            model_file.touch()
            Path(str(model_file) + ".json").touch()
            agents[agent] = {
                "model_path": model_path,
                "speed": 1.0,
                "pitch_semitones": 0,
                "noise_scale": 0.667,
                "noise_w_scale": 0.8,
            }
        self.config_path.write_text(
            yaml.safe_dump(
                {
                    "stt": {
                        "model": "small",
                        "device": "cpu",
                        "compute_type": "int8",
                        "sample_rate": 16000,
                    },
                    "agents": agents,
                }
            ),
            encoding="utf-8",
        )
        self.project_root_patch = patch.object(voice, "PROJECT_ROOT", self.root)
        self.config_path_patch = patch.object(voice, "VOICE_CONFIG_PATH", self.config_path)
        self.project_root_patch.start()
        self.config_path_patch.start()
        self.addCleanup(self.project_root_patch.stop)
        self.addCleanup(self.config_path_patch.stop)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_config_has_seven_distinct_valid_voice_profiles(self):
        with patch.object(voice, "VOICE_CONFIG_PATH", Path(__file__).parents[1] / "config" / "voices.yaml"):
            config = voice._voice_config()
        profiles = config["agents"]
        self.assertEqual(set(profiles), AGENT_IDS)
        self.assertEqual(len({profile["model_path"] for profile in profiles.values()}), 7)
        self.assertTrue(all(-3 <= profile["pitch_semitones"] <= 3 for profile in profiles.values()))

    def test_speak_loads_a_different_voice_for_each_agent(self):
        loaded_models = []

        class FakeVoice:
            @staticmethod
            def load(path):
                loaded_models.append(path)
                return FakeVoice()

            def synthesize_wav(self, _text, output, syn_config=None):
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(b"\x00\x00" * 8)

        piper = types.ModuleType("piper_tts")
        piper.PiperVoice = FakeVoice
        piper.SynthesisConfig = lambda **kwargs: kwargs
        winsound = types.ModuleType("winsound")
        winsound.SND_FILENAME = 0
        winsound.PlaySound = Mock()

        with patch.dict(sys.modules, {"piper_tts": piper, "winsound": winsound}):
            with patch.object(voice, "check_permission", return_value=True):
                with patch.object(voice, "append_event") as audit:
                    voice.speak("vision", "Test voice one.")
                    voice.speak("jarvis", "Test voice two.")

        self.assertEqual(len(loaded_models), 2)
        self.assertNotEqual(loaded_models[0], loaded_models[1])
        self.assertEqual(winsound.PlaySound.call_count, 2)
        self.assertEqual(audit.call_count, 2)

    def test_listen_transcribes_audio_on_cpu_and_audits_without_text(self):
        audio_file = self.root / "sample.wav"
        audio_file.touch()
        model_options = {}

        class FakeWhisperModel:
            def __init__(self, model_name, **kwargs):
                model_options["model_name"] = model_name
                model_options.update(kwargs)

            def transcribe(self, source, **kwargs):
                model_options["source"] = source
                model_options["transcribe"] = kwargs
                return iter([SimpleNamespace(text=" hello"), SimpleNamespace(text=" world ")]), None

        whisper = types.ModuleType("faster_whisper")
        whisper.WhisperModel = FakeWhisperModel
        with patch.dict(sys.modules, {"faster_whisper": whisper}):
            with patch.object(voice, "check_permission", return_value=True):
                with patch.object(voice, "append_event") as audit:
                    transcript = voice.listen(audio_file, agent="friday")

        self.assertEqual(transcript, "hello world")
        self.assertEqual(model_options["model_name"], "small")
        self.assertEqual(model_options["device"], "cpu")
        self.assertEqual(model_options["compute_type"], "int8")
        self.assertTrue(model_options["transcribe"]["vad_filter"])
        self.assertEqual(audit.call_args.kwargs["action"], "stt")
        self.assertNotIn(transcript, audit.call_args.kwargs["reason"])


if __name__ == "__main__":
    unittest.main()
