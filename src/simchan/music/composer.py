"""Rule-based composer and the channel's three palettes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import synth as S
from .synth import SR, midi_to_hz

MODES = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
}

# Mood -> intensity 0..3 (0: pad only, 1: + bass and sparse arp, 2: + rhythm, 3: full).
MOODS = {"calm": 1, "curious": 1, "playful": 2, "tense": 2, "ominous": 2, "driving": 3, "triumphant": 3, "outro": 0}

# The channel motif: scale degrees (0 = root) and lengths in beats.
MOTIF = [(0, 1.0), (4, 0.5), (2, 0.5), (7, 2.0)]


@dataclass
class Palette:
    name: str
    root: int  # MIDI note of the tonic in the bass octave
    mode: str
    bpm: float
    progression: list[int]  # scale degree of each chord root
    bars_per_chord: int
    reverb_s: float
    reverb_wet: float
    levels: dict = field(default_factory=dict)

    def scale_note(self, degree: int, octave: int = 0) -> int:
        steps = MODES[self.mode]
        o, d = divmod(degree, 7)
        return self.root + 12 * (octave + o) + steps[d]

    def chord(self, root_degree: int, octave: int = 1, size: int = 4) -> list[int]:
        return [self.scale_note(root_degree + 2 * i, octave) for i in range(size)]


PALETTES = {
    # Playful tabletop: mallets, plucked strings, wood percussion.
    "diorama": Palette("diorama", root=48, mode="lydian", bpm=108, progression=[0, 4, 5, 3],
                       bars_per_chord=1, reverb_s=1.2, reverb_wet=0.18,
                       levels={"pad": 0.2, "bass": 0.9, "arp": 0.3, "keys": 0.2, "drums": 0.4, "motif": 0.4}),
    # Night-time synthwave: detuned saws, pulsing bass, gated drums.
    "neon": Palette("neon", root=45, mode="minor", bpm=96, progression=[0, 5, 2, 6],
                    bars_per_chord=1, reverb_s=2.4, reverb_wet=0.24,
                    levels={"pad": 0.22, "bass": 0.42, "arp": 0.24, "keys": 0.0, "drums": 0.55, "motif": 0.33}),
    # Cinematic nature documentary: string pad, felt piano, celesta, low drums.
    "documentary": Palette("documentary", root=50, mode="dorian", bpm=72, progression=[0, 3, 5, 4],
                           bars_per_chord=2, reverb_s=4.0, reverb_wet=0.34,
                           levels={"pad": 0.3, "bass": 0.42, "arp": 0.3, "keys": 0.0, "drums": 0.5, "motif": 0.36}),
}


# ----------------------------------------------------------------------------- instruments
def _note(kind: str, palette: str, midi: float, dur: float, rng, bright: float = 0.5) -> np.ndarray:
    f = midi_to_hz(midi)
    n = int(dur * SR)
    if n <= 0:
        return np.zeros(0)
    if palette == "diorama":
        if kind == "pad":
            x = S.sine(f, n) + 0.3 * S.sine(2 * f, n) + 0.1 * S.sine(3 * f, n)
            return S.lowpass(x, 2000) * S.adsr(n, 0.4, 1.0, 0.8, 0.6)
        if kind == "bass":
            return S.lowpass(S.karplus(f, n, rng, 0.35, 0.997), 900) * S.adsr(n, 0.005, 0.4, 0.6, 0.1)
        if kind in ("arp", "motif"):
            ratio = 4.0 if kind == "arp" else 3.5
            x = S.fm(f, n, ratio, 1.2 + 1.0 * bright, 0.02) * S.perc_env(n, 0.35 if kind == "arp" else 0.6)
            x += 0.5 * S.sine(f, n) * S.perc_env(n, 0.5)  # woody fundamental
            return S.lowpass(x, 4500)
        if kind == "keys":
            return S.karplus(f, n, rng, 0.55, 0.993) * S.adsr(n, 0.002, 0.2, 0.4, 0.05)
    if palette == "neon":
        if kind == "pad":
            x = sum(S.saw(f * 2 ** (c / 1200), n, rng.random()) for c in (-9, 0, 8))
            return S.lowpass(x / 3, 1400) * S.adsr(n, 0.5, 1.5, 0.85, 0.5)
        if kind == "bass":
            x = 0.7 * S.saw(f, n) + 0.5 * S.square(f / 2, n)
            env = S.adsr(n, 0.004, 0.18, 0.5, 0.05)
            return S.swept_lowpass(x, 1400, 300, 4) * env
        if kind == "arp":
            x = S.square(f, n, 0.25)
            return S.lowpass(x, 1000 + 5000 * bright) * S.adsr(n, 0.003, 0.12, 0.3, 0.04)
        if kind == "motif":
            t = np.arange(n) / SR
            vib = 1 + 0.004 * np.sin(2 * np.pi * 5.5 * t) * np.clip(t / 0.3, 0, 1)
            phase = np.cumsum(f * vib) / SR
            x = 0.6 * (2 * (phase % 1) - 1) + 0.4 * np.sign(np.sin(2 * np.pi * phase))
            return S.lowpass(x, 3500) * S.adsr(n, 0.02, 0.3, 0.7, 0.2)
    if palette == "documentary":
        if kind == "pad":
            x = sum(S.saw(f * 2 ** (c / 1200), n, rng.random()) for c in (-12, -5, 0, 6, 11))
            return S.lowpass(x / 5, 2600) * S.adsr(n, 1.4, 2.0, 0.85, 1.6)
        if kind == "bass":
            x = S.sine(f, n) + 0.25 * S.lowpass(S.saw(f, n), 300)
            return x * S.adsr(n, 0.3, 1.0, 0.8, 0.8)
        if kind == "arp":
            x = S.fm(f, n, 1.0, 1.2 + bright, 0.25) + 0.3 * S.sine(2 * f, n)
            return S.lowpass(x, 3500 + 3000 * bright) * S.perc_env(n, 0.9)
        if kind == "motif":
            return S.fm(f, n, 7.0, 3.0, 0.05) * S.perc_env(n, 1.2) + 0.5 * S.sine(f, n) * S.perc_env(n, 1.6)
    return np.zeros(n)


def _place(buf: np.ndarray, x: np.ndarray, at: float, gain: float = 1.0) -> None:
    i = int(at * SR)
    if i >= buf.size or x.size == 0:
        return
    k = min(x.size, buf.size - i)
    buf[i : i + k] += gain * x[:k]


# ----------------------------------------------------------------------------- composer
def compose(
    palette_name: str,
    duration: float,
    sections: list[tuple[float, str]],
    data_curve: Callable[[float], float] | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Render a stereo track of exactly `duration` seconds.

    sections: (start time in seconds, mood) for each narration beat, in order.
    data_curve: maps a time in seconds to 0..1 (drives arpeggio rate and brightness).
    """
    pal = PALETTES[palette_name]
    rng = np.random.default_rng(seed)
    data_curve = data_curve or (lambda t: 0.5)
    beat = 60.0 / pal.bpm
    bar = 4 * beat
    tail = 3.0
    n_bars = int(np.ceil(duration / bar))
    total = int((duration + tail) * SR)
    stems = {k: np.zeros(total) for k in ("pad", "bass", "arp", "keys", "drums", "motif")}

    def intensity_at(t: float) -> int:
        level = MOODS.get(sections[0][1], 1)
        for start, mood in sections:
            # Snap each change to the nearest bar line.
            if t + 1e-6 >= round(start / bar) * bar:
                level = MOODS.get(mood, 1)
        return level

    last_bar_start = (n_bars - 1) * bar
    for b in range(n_bars):
        t0 = b * bar
        level = intensity_at(t0)
        ending = t0 >= last_bar_start - bar * 0.5
        chord_deg = pal.progression[(b // pal.bars_per_chord) % len(pal.progression)]
        if ending:
            chord_deg = 0
        chord = pal.chord(chord_deg, octave=1)
        first_of_chord = b % pal.bars_per_chord == 0
        x = float(np.clip(data_curve(t0 + bar / 2), 0, 1))

        # Pad: whole chord, re-struck when the chord changes.
        if first_of_chord or ending:
            hold = bar * pal.bars_per_chord + (tail if ending else 0.3)
            for m in chord[:3] + [chord[0] + 12]:
                _place(stems["pad"], _note("pad", pal.name, m, hold, rng), t0, 0.5)

        # Bass.
        if level >= 1 or ending:
            root = pal.scale_note(chord_deg, 0)
            if pal.name == "neon":
                for k in range(8):
                    _place(stems["bass"], _note("bass", pal.name, root, beat / 2 * 0.9, rng), t0 + k * beat / 2)
            elif pal.name == "diorama":
                for k, (deg_off, at) in enumerate([(0, 0), (4, 2), (0, 3) if level >= 2 else (0, 99)]):
                    if at < 4:
                        m = pal.scale_note(chord_deg + deg_off, 0)
                        _place(stems["bass"], _note("bass", pal.name, m, beat * 1.2, rng), t0 + at * beat)
            elif first_of_chord or ending:
                _place(stems["bass"], _note("bass", pal.name, root, bar * pal.bars_per_chord + 0.5, rng), t0)

        # Arpeggio: rate and brightness follow the data.
        if (level >= 1 and not ending) or (pal.name == "documentary" and not ending):
            sub = 4 if x > 0.55 else 2  # notes per beat
            if pal.name == "documentary":
                sub = 2 if x > 0.55 else 1
            if level == 1 and pal.name != "documentary":
                sub = max(1, sub // 2)
            pattern = [0, 1, 2, 3, 2, 1] if pal.name != "neon" else [0, 2, 1, 3, 2, 1, 3, 2]
            notes = pal.chord(chord_deg, octave=2 if pal.name != "documentary" else 1)
            step = beat / sub
            for k in range(4 * sub):
                if pal.name == "documentary" and level <= 1 and k % 2:
                    continue
                m = notes[pattern[k % len(pattern)] % len(notes)]
                vel = 1.0 if k % sub == 0 else 0.7
                _place(stems["arp"], _note("arp", pal.name, m, step * 2.5, rng, bright=x), t0 + k * step, vel)

        # Off-beat plucks (diorama only).
        if pal.name == "diorama" and level >= 2 and not ending:
            for k in (1, 3):
                for m in chord[1:3]:
                    _place(stems["keys"], _note("keys", pal.name, m + 12, beat * 0.6, rng), t0 + k * beat + beat / 2)

        # Drums.
        if not ending:
            _drums(stems["drums"], pal.name, level, t0, beat, rng)

    # Channel motif at the start (bar 1) and over the final bars.
    for start in (bar * 0.0 + beat * 0.5, max(last_bar_start - bar, 0.0)):
        t = start
        for deg, length in MOTIF:
            m = pal.scale_note(deg, 2 if pal.name != "neon" else 2)
            _place(stems["motif"], _note("motif", pal.name, m, length * beat * 1.5, rng), t)
            t += length * beat

    mix = np.zeros((2, total))
    pans = {"pad": 0.0, "bass": 0.0, "arp": -0.25, "keys": 0.3, "drums": 0.0, "motif": 0.15}
    for name, buf in stems.items():
        stereo = S.pan(buf, pans[name]) * pal.levels.get(name, 0.3)
        if name == "pad":
            # Width: delay one channel slightly.
            d = int(0.012 * SR)
            stereo[1] = np.concatenate([np.zeros(d), stereo[1][:-d]])
        if pal.name == "neon" and name in ("pad", "bass"):
            stereo *= _sidechain(total, beat)
        if name in ("arp", "motif") and pal.name == "neon":
            stereo = S.ping_pong_delay(stereo, beat * 0.75, 0.45, 0.35)
        if name == "motif" and pal.name == "documentary":
            stereo = S.ping_pong_delay(stereo, beat, 0.3, 0.2)
        mix += stereo
    if pal.name == "documentary":
        air = S.lowpass(S.highpass(rng.standard_normal(total), 200), 1200) * 0.012
        mix += S.pan(air, 0.0)
    mix = S.highpass(mix, 30)
    mix = S.apply_reverb(mix, S.reverb_ir(pal.reverb_s, rng), pal.reverb_wet)
    mix = mix[:, : int(duration * SR)]
    fade = int(min(2.5, duration / 4) * SR)
    mix[:, -fade:] *= np.linspace(1, 0, fade) ** 1.5
    mix[:, : int(0.05 * SR)] *= np.linspace(0, 1, int(0.05 * SR))
    return S.soft_limit(mix)


def _sidechain(total: int, beat: float) -> np.ndarray:
    t = np.arange(total) / SR
    phase = (t % beat) / beat
    return 0.45 + 0.55 * np.clip(phase / 0.35, 0, 1) ** 0.7


def _drums(buf: np.ndarray, palette: str, level: int, t0: float, beat: float, rng) -> None:
    if palette == "diorama":
        if level >= 2:
            for k in range(8):
                _place(buf, S.shaker(rng), t0 + k * beat / 2, 0.5 if k % 2 else 0.8)
            for k in (1, 3):
                _place(buf, S.woodblock(rng, 1100), t0 + k * beat, 0.6)
        if level >= 3:
            for k in (0, 2):
                _place(buf, S.kick(rng, 0.6), t0 + k * beat, 0.7)
    elif palette == "neon":
        if level >= 2:
            kicks = range(4) if level >= 3 else (0, 2)
            for k in kicks:
                _place(buf, S.kick(rng), t0 + k * beat, 0.9)
            for k in (1, 3):
                _place(buf, S.snare(rng), t0 + k * beat, 0.6)
            for k in range(8 if level == 2 else 16):
                step = beat / (2 if level == 2 else 4)
                _place(buf, S.hat(rng), t0 + k * step, 0.4 if k % 2 else 0.6)
        elif level == 1:
            _place(buf, S.hat(rng, open_=True), t0 + 3.5 * beat, 0.3)
    elif palette == "documentary":
        if level >= 2:
            _place(buf, S.low_drum(rng, 62), t0, 0.8)
        if level >= 3:
            _place(buf, S.low_drum(rng, 70), t0 + 2.5 * beat, 0.5)
            _place(buf, S.low_drum(rng, 62), t0 + 3 * beat, 0.6)


def write_wav(path: str | Path, stereo: np.ndarray) -> Path:
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, stereo.T.astype(np.float32), SR)
    return path
