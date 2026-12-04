"""A small offline synthesiser in NumPy: oscillators, envelopes, filters, drums, effects.

Everything is deterministic and needs no samples, plug-ins or licences, so the
channel owns every sound it makes.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

SR = 44100


def midi_to_hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def t_axis(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR)) / SR


# ----------------------------------------------------------------------------- envelopes
def adsr(n: int, a: float, d: float, s: float, r: float, gate: float | None = None) -> np.ndarray:
    """Attack/decay/sustain/release envelope over n samples; the note is held for `gate` seconds."""
    t = np.arange(n) / SR
    gate = n / SR - r if gate is None else gate
    env = np.where(t < a, t / max(a, 1e-6), s + (1 - s) * np.exp(-(t - a) / max(d, 1e-6)))
    rel = np.clip((t - gate) / max(r, 1e-6), 0, 1)
    held = np.interp(gate, t, env) if n else 0.0
    return np.where(t < gate, env, held * (1 - rel))


def perc_env(n: int, decay: float) -> np.ndarray:
    return np.exp(-np.arange(n) / SR / decay)


# ----------------------------------------------------------------------------- oscillators
def _polyblep(phase: np.ndarray, dt: float) -> np.ndarray:
    out = np.zeros_like(phase)
    m = phase < dt
    x = phase[m] / dt
    out[m] = x + x - x * x - 1
    m = phase > 1 - dt
    x = (phase[m] - 1) / dt
    out[m] = x * x + x + x + 1
    return out


def saw(freq: float, n: int, phase0: float = 0.0) -> np.ndarray:
    dt = freq / SR
    phase = (phase0 + dt * np.arange(n)) % 1.0
    return 2 * phase - 1 - _polyblep(phase, dt)


def square(freq: float, n: int, width: float = 0.5) -> np.ndarray:
    dt = freq / SR
    p1 = (dt * np.arange(n)) % 1.0
    p2 = (p1 + 1 - width) % 1.0
    return (2 * p1 - 1 - _polyblep(p1, dt)) - (2 * p2 - 1 - _polyblep(p2, dt))


def sine(freq: float, n: int, phase0: float = 0.0) -> np.ndarray:
    return np.sin(2 * np.pi * freq * np.arange(n) / SR + phase0)


def fm(freq: float, n: int, ratio: float, index: float, index_decay: float) -> np.ndarray:
    """Two-operator FM: bells, mallets and electric pianos."""
    t = np.arange(n) / SR
    idx = index * np.exp(-t / index_decay)
    return np.sin(2 * np.pi * freq * t + idx * np.sin(2 * np.pi * freq * ratio * t))


def karplus(freq: float, n: int, rng: np.random.Generator, brightness: float = 0.5, decay: float = 0.996) -> np.ndarray:
    """Karplus-Strong plucked string, computed one period at a time."""
    period = max(2, int(round(SR / freq)))
    buf = rng.uniform(-1, 1, period)
    buf = signal.lfilter([1 - brightness], [1, -brightness], buf)  # soften the noise burst
    out = np.empty(n)
    pos = 0
    while pos < n:
        k = min(period, n - pos)
        out[pos : pos + k] = buf[:k]
        buf = decay * 0.5 * (buf + np.roll(buf, -1))
        pos += k
    return out


def noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-1, 1, n)


# ----------------------------------------------------------------------------- filters
def lowpass(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    cutoff = min(max(cutoff, 20.0), SR * 0.45)
    sos = signal.butter(order, cutoff, "low", fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=-1)


def highpass(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    sos = signal.butter(order, min(max(cutoff, 20.0), SR * 0.45), "high", fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=-1)


def bandpass(x: np.ndarray, lo: float, hi: float, order: int = 2) -> np.ndarray:
    sos = signal.butter(order, [lo, min(hi, SR * 0.45)], "band", fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=-1)


def swept_lowpass(x: np.ndarray, start: float, end: float, steps: int = 8) -> np.ndarray:
    """Approximate a moving cutoff by cross-fading a few fixed filters."""
    cuts = np.geomspace(max(start, 20), max(end, 20), steps)
    versions = np.stack([lowpass(x, c) for c in cuts])
    pos = np.linspace(0, steps - 1, x.shape[-1])
    i = np.clip(pos.astype(int), 0, steps - 2)
    f = pos - i
    cols = np.arange(x.shape[-1])
    return versions[i, cols] * (1 - f) + versions[i + 1, cols] * f


# ----------------------------------------------------------------------------- drums
def kick(rng, punch: float = 1.0) -> np.ndarray:
    n = int(0.45 * SR)
    t = np.arange(n) / SR
    f = 45 + 110 * np.exp(-t / 0.035) * punch
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * perc_env(n, 0.16)
    click = highpass(noise(n, rng), 2000) * perc_env(n, 0.004) * 0.3
    return np.tanh(1.5 * (body + click))


def snare(rng, tone: float = 190.0) -> np.ndarray:
    n = int(0.35 * SR)
    body = sine(tone, n) * perc_env(n, 0.05) * 0.5
    rattle = bandpass(noise(n, rng), 1500, 9000) * perc_env(n, 0.12)
    return body + rattle


def hat(rng, open_: bool = False) -> np.ndarray:
    n = int((0.3 if open_ else 0.06) * SR)
    return highpass(noise(n, rng), 7000) * perc_env(n, 0.09 if open_ else 0.018) * 0.6


def woodblock(rng, pitch: float = 900.0) -> np.ndarray:
    n = int(0.12 * SR)
    return fm(pitch, n, 1.47, 2.0, 0.01) * perc_env(n, 0.03)


def shaker(rng) -> np.ndarray:
    n = int(0.09 * SR)
    env = np.minimum(np.arange(n) / (0.02 * SR), 1) * perc_env(n, 0.03)
    return highpass(noise(n, rng), 5000) * env * 0.5


def low_drum(rng, pitch: float = 70.0) -> np.ndarray:
    """Soft cinematic low hit, like a felt timpani."""
    n = int(1.6 * SR)
    t = np.arange(n) / SR
    f = pitch * (1 + 0.3 * np.exp(-t / 0.05))
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * perc_env(n, 0.6)
    air = lowpass(noise(n, rng), 400) * perc_env(n, 0.25) * 0.6
    return body + air


# ----------------------------------------------------------------------------- effects
def reverb_ir(seconds: float, rng: np.random.Generator, damping: float = 4000.0, stereo: bool = True) -> np.ndarray:
    n = int(seconds * SR)
    t = np.arange(n) / SR
    chans = 2 if stereo else 1
    ir = rng.standard_normal((chans, n)) * np.exp(-6.9 * t / seconds)  # -60 dB at `seconds`
    ir = lowpass(ir, damping)
    ir[:, : int(0.01 * SR)] *= np.linspace(0, 1, int(0.01 * SR))  # soft onset
    return ir / np.sqrt((ir**2).sum(axis=1, keepdims=True))


def apply_reverb(stereo: np.ndarray, ir: np.ndarray, wet: float) -> np.ndarray:
    tail = np.stack([signal.fftconvolve(stereo[c], ir[c])[: stereo.shape[1]] for c in range(2)])
    return stereo * (1 - wet) + tail * wet


def ping_pong_delay(stereo: np.ndarray, delay_s: float, feedback: float, wet: float, taps: int = 5) -> np.ndarray:
    d = int(delay_s * SR)
    out = stereo.copy()
    mono = stereo.mean(axis=0)
    for k in range(1, taps + 1):
        shifted = np.zeros_like(mono)
        if k * d < mono.size:
            shifted[k * d :] = mono[: mono.size - k * d]
        out[k % 2] += wet * feedback ** (k - 1) * lowpass(shifted, 5000)
    return out


def pan(mono: np.ndarray, position: float) -> np.ndarray:
    """Equal-power pan, position in [-1, 1]."""
    a = (position + 1) * np.pi / 4
    return np.stack([mono * np.cos(a), mono * np.sin(a)])


def soft_limit(stereo: np.ndarray, ceiling: float = 0.89) -> np.ndarray:
    peak = np.max(np.abs(stereo)) or 1.0
    x = stereo / peak * 1.4
    return np.tanh(x) / np.tanh(1.4) * ceiling
