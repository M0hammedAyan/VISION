"""Local Piper TTS and faster-whisper STT for the seven VISION agents."""

from __future__ import annotations

import ctypes
import gc
import os
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

import yaml

from vision.audit import append_event
from vision.constants import AGENT_IDS
from vision.permissions import check_permission
from vision.runtime import LOCAL_INFERENCE_LOCK

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VOICE_CONFIG_PATH = PROJECT_ROOT / "config" / "voices.yaml"
VOICE_LOCK = threading.Lock()
KEY_CODES = {"space": 0x20, "ctrl": 0x11, "alt": 0x12, "shift": 0x10}


class VoiceError(RuntimeError):
    """Raised when a configured local voice operation fails."""


def _voice_config() -> dict[str, Any]:
    with VOICE_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise VoiceError(f"Invalid voice configuration: {VOICE_CONFIG_PATH}")
    return config


def _agent_profile(agent: str) -> dict[str, Any]:
    if agent not in AGENT_IDS:
        raise ValueError(f"Unknown agent: {agent!r}.")
    profiles = _voice_config().get("agents", {})
    profile = profiles.get(agent)
    if not isinstance(profile, dict):
        raise VoiceError(f"No voice profile is configured for agent {agent!r}.")
    model_path = (PROJECT_ROOT / profile["model_path"]).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Piper voice model is missing: {model_path}. "
            "Run scripts/download_voices.ps1 to fetch configured voices."
        )
    if not Path(str(model_path) + ".json").is_file():
        raise FileNotFoundError(f"Piper voice configuration is missing: {model_path}.json")
    profile = dict(profile)
    profile["model_path"] = model_path
    return profile


def _pitch_shift(path: Path, semitones: float) -> None:
    if semitones == 0:
        return
    try:
        import librosa
        import soundfile
    except ImportError as exc:
        raise VoiceError("librosa and soundfile are required for pitch adjustment.") from exc

    samples, sample_rate = soundfile.read(path, dtype="float32")
    shifted = librosa.effects.pitch_shift(
        samples,
        sr=sample_rate,
        n_steps=semitones,
    )
    soundfile.write(path, shifted, sample_rate, subtype="PCM_16")


def speak(agent: str, text: str) -> None:
    """Speak text using an agent's own Piper voice and play it on Windows."""
    if not text.strip():
        raise ValueError("Text to speak cannot be empty.")
    if not check_permission(agent, "tts"):
        append_event(
            agent=agent,
            action="tts",
            route="local",
            model="permissions",
            cost=0.0,
            result="blocked",
            reason="TTS permission was denied.",
        )
        raise VoiceError("Permission was denied for text-to-speech.")
    model_name = "unresolved-voice"
    try:
        profile = _agent_profile(agent)
        model_name = profile["model_path"].stem
        if os.name != "nt":
            raise VoiceError("Piper playback currently requires Windows.")
        try:
            from piper_tts import PiperVoice, SynthesisConfig
        except ImportError as exc:
            raise VoiceError(
                "Piper TTS is not installed. Install requirements.txt; "
                "if its Windows wheel fails, use the official Piper release binary."
            ) from exc

        import winsound

        with VOICE_LOCK, LOCAL_INFERENCE_LOCK:
            voice = PiperVoice.load(str(profile["model_path"]))
            synthesis = SynthesisConfig(
                length_scale=1.0 / float(profile["speed"]),
                noise_scale=float(profile["noise_scale"]),
                noise_w_scale=float(profile["noise_w_scale"]),
            )
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                audio_path = Path(temp_file.name)
            try:
                with wave.open(str(audio_path), "wb") as wav_file:
                    voice.synthesize_wav(text, wav_file, syn_config=synthesis)
                _pitch_shift(audio_path, float(profile["pitch_semitones"]))
                winsound.PlaySound(str(audio_path), winsound.SND_FILENAME)
            finally:
                audio_path.unlink(missing_ok=True)
                del voice
                gc.collect()
    except Exception as exc:
        append_event(
            agent=agent,
            action="tts",
            route="local",
            model=model_name,
            cost=0.0,
            result="error",
            reason=f"TTS failed: {type(exc).__name__}.",
        )
        raise

    append_event(
        agent=agent,
        action="tts",
        route="local",
        model=model_name,
        cost=0.0,
        result="success",
        reason="Speech synthesized and played; text omitted.",
    )


def _key_is_down(key: str) -> bool:
    if os.name != "nt":
        raise VoiceError("Push-to-talk microphone capture currently requires Windows.")
    key_code = KEY_CODES.get(key.casefold())
    if key_code is None:
        raise ValueError(f"Unsupported push-to-talk key: {key!r}.")
    return bool(ctypes.windll.user32.GetAsyncKeyState(key_code) & 0x8000)


def _capture_push_to_talk(sample_rate: int, key: str):
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError as exc:
        raise VoiceError(
            "Microphone capture requires numpy and sounddevice from requirements.txt."
        ) from exc

    recording = threading.Event()
    chunks = []
    callback_errors: list[str] = []

    def collect_audio(indata, _frames, _time_info, status):
        if status:
            callback_errors.append(str(status))
        if recording.is_set():
            chunks.append(indata.copy())

    print(f"Hold {key.upper()} to record; release it to transcribe.")
    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        callback=collect_audio,
    ):
        while not _key_is_down(key):
            time.sleep(0.01)
        recording.set()
        while _key_is_down(key):
            time.sleep(0.01)
        recording.clear()

    if callback_errors:
        raise VoiceError(f"Microphone capture reported: {callback_errors[0]}")
    if not chunks:
        raise VoiceError("No audio was captured while the push-to-talk key was held.")
    return np.concatenate(chunks, axis=0).reshape(-1)


def listen(
    audio_path: Path | str | None = None,
    agent: str = "vision",
    key: str | None = None,
) -> str:
    """Transcribe a local audio file or capture speech while holding a key."""
    if agent not in AGENT_IDS:
        raise ValueError(f"Unknown agent: {agent!r}.")
    if not check_permission(agent, "stt"):
        append_event(
            agent=agent,
            action="stt",
            route="local",
            model="permissions",
            cost=0.0,
            result="blocked",
            reason="STT permission was denied.",
        )
        raise VoiceError("Permission was denied for speech-to-text.")
    try:
        config = _voice_config()
        stt_config = config.get("stt", {})
        sample_rate = int(stt_config.get("sample_rate", 16000))
        push_to_talk_key = key or str(stt_config.get("push_to_talk_key", "space"))
        if audio_path is None:
            audio_source = _capture_push_to_talk(sample_rate, push_to_talk_key)
        else:
            audio_source = Path(audio_path)
            if not audio_source.is_file():
                raise FileNotFoundError(f"Audio file not found: {audio_source}")

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise VoiceError(
                "faster-whisper is not installed. Install requirements.txt first."
            ) from exc

        model_name = str(stt_config.get("model", "small"))
        download_root = PROJECT_ROOT / "data" / "whisper"
        download_root.mkdir(parents=True, exist_ok=True)
        with VOICE_LOCK, LOCAL_INFERENCE_LOCK:
            model = WhisperModel(
                model_name,
                device=str(stt_config.get("device", "cpu")),
                compute_type=str(stt_config.get("compute_type", "int8")),
                download_root=str(download_root),
            )
            segments, _info = model.transcribe(
                audio_source,
                beam_size=3,
                vad_filter=True,
            )
            transcript = "".join(segment.text for segment in segments).strip()
            del model
            gc.collect()
    except Exception as exc:
        append_event(
            agent=agent,
            action="stt",
            route="local",
            model="faster-whisper-small",
            cost=0.0,
            result="error",
            reason=f"Transcription failed: {type(exc).__name__}.",
        )
        raise

    append_event(
        agent=agent,
        action="stt",
        route="local",
        model="faster-whisper-small",
        cost=0.0,
        result="success",
        reason="Audio transcribed; transcript omitted.",
    )
    return transcript
