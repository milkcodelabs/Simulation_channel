"""Voiceover step (not implemented yet).

Contract: ``synthesize(spec, out_dir) -> dict[beat_id, BeatAudio]`` where
``BeatAudio`` has the WAV path, its duration in seconds and word-level
timestamps. The beat durations feed :func:`simchan.timeline.build_plan`, and
the word timestamps drive captions and on-screen emphasis.

Planned engine: Kokoro (Apache-2.0, small enough for CPU) with word timings
from a forced aligner, or F5-TTS when a cloned voice is wanted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class WordTime:
    word: str
    start: float
    end: float


@dataclass
class BeatAudio:
    beat_id: str
    wav: Path
    duration: float
    words: list[WordTime]


def synthesize(spec, out_dir: Path) -> dict[str, BeatAudio]:
    raise NotImplementedError("TTS is the next milestone; see docs/architecture.md")
