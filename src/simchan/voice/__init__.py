"""Voiceover: one WAV per beat with sentence-level timings.

Engine: Kokoro (82M parameters, Apache-2.0 weights) through ``kokoro-onnx``,
which runs on CPU at several times real time. Model files are looked up in
``$SIMCHAN_KOKORO_DIR`` (default ``~/models/kokoro``):

    kokoro-v1.0.onnx, voices-v1.0.bin
    (from https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0)

Each beat is synthesised sentence by sentence. That gives sentence timings for
captions, and a short natural pause between sentences. Beat durations feed
:func:`simchan.timeline.build_plan`, so the picture is cut to the voice.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000
SENTENCE_GAP = 0.28  # seconds of silence between sentences


@dataclass
class Caption:
    text: str
    start: float  # seconds from the start of the beat
    end: float


@dataclass
class BeatAudio:
    beat_id: str
    wav: str
    duration: float
    captions: list[Caption]


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p for p in parts if p]


def _engine():
    from kokoro_onnx import Kokoro

    root = Path(os.environ.get("SIMCHAN_KOKORO_DIR", Path.home() / "models" / "kokoro"))
    model, voices = root / "kokoro-v1.0.onnx", root / "voices-v1.0.bin"
    if not model.exists() or not voices.exists():
        raise FileNotFoundError(f"Kokoro model files not found in {root}; see simchan.voice docstring")
    return Kokoro(str(model), str(voices))


def synthesize(spec, out_dir: Path) -> dict[str, BeatAudio]:
    """Synthesise every beat of the spec into ``out_dir`` and write ``voice.json``."""
    import soundfile as sf

    if spec.voice.engine != "kokoro":
        raise NotImplementedError(f"voice engine {spec.voice.engine!r} is not wired up yet")
    out_dir.mkdir(parents=True, exist_ok=True)
    kokoro = _engine()
    gap = np.zeros(int(SENTENCE_GAP * SAMPLE_RATE), dtype=np.float32)
    result: dict[str, BeatAudio] = {}
    for beat in spec.beats:
        chunks, captions, t = [], [], 0.0
        for i, sentence in enumerate(split_sentences(beat.narration)):
            audio, sr = kokoro.create(sentence, voice=spec.voice.voice, speed=spec.voice.speed, lang="en-us")
            assert sr == SAMPLE_RATE
            audio = _trim(audio.astype(np.float32))
            if i:
                chunks.append(gap)
                t += len(gap) / SAMPLE_RATE
            dur = len(audio) / SAMPLE_RATE
            captions.append(Caption(sentence, t, t + dur))
            chunks.append(audio)
            t += dur
        wav = out_dir / f"{beat.id}.wav"
        sf.write(wav, np.concatenate(chunks), SAMPLE_RATE)
        result[beat.id] = BeatAudio(beat.id, str(wav), t, captions)
    (out_dir / "voice.json").write_text(json.dumps({k: asdict(v) for k, v in result.items()}, indent=1))
    return result


def load(out_dir: Path) -> dict[str, BeatAudio]:
    raw = json.loads((out_dir / "voice.json").read_text())
    return {
        k: BeatAudio(v["beat_id"], v["wav"], v["duration"], [Caption(**c) for c in v["captions"]])
        for k, v in raw.items()
    }


def _trim(audio: np.ndarray, threshold: float = 0.01, pad: float = 0.03) -> np.ndarray:
    """Cut leading and trailing near-silence, keeping a few milliseconds of air."""
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio
    p = int(pad * SAMPLE_RATE)
    return audio[max(0, loud[0] - p) : loud[-1] + p]
