"""Procedural, rule-based music: one track per video, from the channel's palettes.

A palette fixes the channel's sound for a style: key, mode, tempo, chord
progression and instruments. Every palette plays the same four-note channel
motif at the start and the end, so all videos share a sonic signature.

The arrangement follows the video:
* each narration beat has a mood, which sets how many layers play (pad only
  in calm moments, up to full drums at the climax); layer changes land on the
  bar line nearest the beat change;
* a data curve from the sim (here: the mean speed of the population on the
  day on screen) drives the arpeggio's rate and brightness, so the music
  speeds up as the creatures do.

Same spec, same seed, same track.
"""

from __future__ import annotations

from .composer import MOODS, PALETTES, compose, write_wav

__all__ = ["MOODS", "PALETTES", "compose", "write_wav"]
