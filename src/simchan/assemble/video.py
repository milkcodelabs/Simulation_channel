"""Final assembly: rendered frames + overlays + voice + music -> video.mp4 (+ captions.srt)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from scipy import signal

from simchan.framedata import FrameData
from simchan.music import compose, write_wav
from simchan.music.synth import SR as MUSIC_SR
from simchan.spec.schema import ChartOverlay, CounterOverlay, TitleOverlay, VideoSpec
from simchan.timeline import RenderPlan
from simchan.voice import SAMPLE_RATE as VOICE_SR
from simchan.voice import BeatAudio

from .overlays import THEMES, OverlayRenderer, hex_to_rgb

# Per-style colour maps for charts and legends (kept in step with the Blender styles).
SPEED_STOPS = {
    "diorama": ["#4f7cff", "#a46cff", "#ff6fa8", "#ff8a5c"],
    "neon": ["#18e0ff", "#6a5cff", "#d43cff", "#ff2e88"],
    "documentary": ["#4a6fa5", "#8c7fa8", "#c98a6b", "#c4462d"],
}

# Per-style finishing in FFmpeg: bloom for neon, grain and vignette for documentary.
POST = {
    "diorama": "vignette=angle=PI/6,eq=saturation=1.06",
    "neon": "format=gbrp,split[a][b];[b]curves=all='0/0 0.5/0 1/1',gblur=sigma=16[g];[a][g]blend=all_mode=screen:all_opacity=0.85",
    "documentary": "vignette=angle=PI/4.5,noise=c0s=5:allf=t",
}


def beat_starts(spec: VideoSpec, plan: RenderPlan) -> dict[str, float]:
    starts: dict[str, float] = {}
    for sc in plan.scenes:
        starts.setdefault(sc.beat_id, sc.start_time)
    return starts


def mix_audio(
    spec: VideoSpec, plan: RenderPlan, voice: dict[str, BeatAudio], data: FrameData, palette: str, out: Path, seed: int
) -> Path:
    import soundfile as sf

    total = plan.total_frames / plan.fps
    n = int(total * MUSIC_SR)
    starts = beat_starts(spec, plan)
    vo = np.zeros(n)
    for beat in spec.beats:
        audio, sr = sf.read(voice[beat.id].wav)
        assert sr == VOICE_SR
        audio = signal.resample_poly(audio, 147, 80)  # 24 kHz -> 44.1 kHz
        i = int(starts[beat.id] * MUSIC_SR)
        k = min(len(audio), n - i)
        if k > 0:
            vo[i : i + k] += audio[:k]

    speeds = data.series.get("day_mean_speed")
    lo, hi = plan.color_range

    def curve(t: float) -> float:
        if speeds is None:
            return 0.5
        f = min(int(t * plan.fps), plan.total_frames - 1)
        day = _day_at(plan, data, f)
        v = speeds[min(day, len(speeds) - 1)]
        return float((v - lo) / max(hi - lo, 1e-9))

    sections = [(starts[b.id], b.mood) for b in spec.beats]
    music = compose(palette, total, sections, curve, seed)
    write_wav(out.with_name("music.wav"), music)
    # Duck the music under the voice.
    env = np.abs(vo)
    env = signal.lfilter([1 - np.exp(-1 / (0.25 * MUSIC_SR))], [1, -np.exp(-1 / (0.25 * MUSIC_SR))], env)
    gain = 1 - 0.65 * np.clip(env / 0.04, 0, 1)
    mix = music * (0.55 * gain)[None, :] + np.stack([vo, vo]) * 0.9
    peak = np.max(np.abs(mix)) or 1.0
    mix = mix / peak * 0.95
    sf.write(out, mix.T.astype(np.float32), MUSIC_SR)
    return out


def _day_at(plan: RenderPlan, data: FrameData, frame: int) -> int:
    sc = _scene_at(plan, frame)
    local = frame - sc.first_video_frame
    i = int(round(sc.sim_frames[min(local, len(sc.sim_frames) - 1)]))
    return int(data.frame_day[i])


def _scene_at(plan: RenderPlan, frame: int):
    cur = plan.scenes[0]
    for sc in plan.scenes:
        if sc.first_video_frame <= frame:
            cur = sc
    return cur


def write_srt(spec: VideoSpec, plan: RenderPlan, voice: dict[str, BeatAudio], out: Path) -> Path:
    def ts(t: float) -> str:
        ms = int(round(t * 1000))
        h, ms = divmod(ms, 3600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    lines = []
    for k, (t0, t1, text) in enumerate(all_captions(spec, plan, voice), 1):
        lines += [str(k), f"{ts(t0)} --> {ts(t1)}", text, ""]
    out.write_text("\n".join(lines))
    return out


MAX_CAPTION_WORDS = 11  # about two lines on screen


def caption_chunks(text: str, t0: float, t1: float, max_words: int = MAX_CAPTION_WORDS) -> list[tuple[float, float, str]]:
    """Split a sentence into short on-screen captions, breaking at commas where possible.

    Each chunk gets a share of the sentence's time in proportion to its length.
    """
    words = text.split()
    if len(words) <= max_words:
        return [(t0, t1, text)]
    n = -(-len(words) // max_words)
    cuts = [0]
    for i in range(1, n):
        ideal = round(i * len(words) / n)
        # Prefer a break just after punctuation within two words of the even split.
        near = [j for j in range(ideal - 2, ideal + 3) if cuts[-1] + 2 < j < len(words) - 2 and words[j - 1][-1] in ",;:"]
        cuts.append(min(near, key=lambda j: abs(j - ideal)) if near else ideal)
    cuts.append(len(words))
    chunks = [words[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
    total = sum(len(" ".join(c)) for c in chunks)
    out, t = [], t0
    for c in chunks:
        dt = (t1 - t0) * len(" ".join(c)) / total
        out.append((t, t + dt, " ".join(c)))
        t += dt
    return out


def all_captions(spec: VideoSpec, plan: RenderPlan, voice: dict[str, BeatAudio]) -> list[tuple[float, float, str]]:
    starts = beat_starts(spec, plan)
    return [
        chunk
        for b in spec.beats
        for c in voice[b.id].captions
        for chunk in caption_chunks(c.text, starts[b.id] + c.start, starts[b.id] + c.end)
    ]


def assemble(
    spec: VideoSpec,
    plan: RenderPlan,
    data: FrameData,
    voice: dict[str, BeatAudio],
    frames_root: Path,
    style: str,
    out: Path,
    seed: int = 0,
    burn_captions: bool = True,
) -> Path:
    W, H = int(plan.resolution[0] * plan.render_scale / 100), int(plan.resolution[1] * plan.render_scale / 100)
    fps = plan.fps
    audio = mix_audio(spec, plan, voice, data, style, out.with_name("mix.wav"), seed)
    write_srt(spec, plan, voice, out.with_suffix(".srt"))

    listing = out.with_name("frames.txt")
    entries = []
    for sc in plan.scenes:
        files = sorted((frames_root / sc.id).glob("frame_*.png"))
        if len(files) < len(sc.sim_frames):
            raise FileNotFoundError(f"scene {sc.id}: {len(files)} of {len(sc.sim_frames)} frames rendered")
        entries += [f"file '{f.resolve()}'\nduration {1 / fps:.6f}" for f in files[: len(sc.sim_frames)]]
    listing.write_text("\n".join(entries) + "\n")

    post = POST.get(style, "null")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(listing),
        "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(audio),
        "-filter_complex", f"[0:v]fps={fps},scale={W}:{H},{post}[base];[base][1:v]overlay=format=auto,format=yuv420p[v]",
        "-map", "[v]", "-map", "2:a",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
        "-movflags", "+faststart", "-shortest", str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    renderer = OverlayRenderer(THEMES[style], (W, H))
    colors = [hex_to_rgb(c) for c in SPEED_STOPS[style]]
    captions = all_captions(spec, plan, voice)
    scene_specs = {s.id: s for _, s in spec.scenes()}
    day_length = float(data.meta.get("day_length") or data.meta["params"]["day_length"])
    assert proc.stdin is not None
    for f in range(plan.total_frames):
        t = f / fps
        sc = _scene_at(plan, f)
        local = f - sc.first_video_frame
        i = int(round(sc.sim_frames[min(local, len(sc.sim_frames) - 1)]))
        day = int(data.frame_day[i])
        phase = float(data.frame_time[i]) / day_length
        layer = _layer(W, H)
        fade_in = min(1.0, local / (0.4 * fps) + (0 if local else 0)) if sc.first_video_frame else 1.0
        for ov in scene_specs[sc.id].overlays:
            if isinstance(ov, TitleOverlay):
                a = _title_alpha(local / fps, sc.duration)
                if a > 0:
                    renderer.title(layer, ov.text, ov.subtitle, a)
            elif isinstance(ov, CounterOverlay):
                renderer.clock(layer, day, phase, _rate_label(plan, data, sc), fade_in)
            elif isinstance(ov, ChartOverlay):
                vals = data.series[ov.series]
                renderer.chart(layer, vals, day, len(vals), ov.reference, ov.reference_label,
                               _chart_title(ov.series), colors, plan.color_range, fade_in)
                renderer.speed_legend(layer, colors, plan.color_range, fade_in)
        if burn_captions:
            for c0, c1, text in captions:
                if c0 <= t < c1:
                    renderer.caption(layer, text, min(1.0, (t - c0) / 0.15, (c1 - t) / 0.15))
        proc.stdin.write(layer.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    listing.unlink()
    return out


def _layer(W: int, H: int):
    from PIL import Image

    return Image.new("RGBA", (W, H), (0, 0, 0, 0))


def _title_alpha(t: float, dur: float) -> float:
    hold_end = min(3.2, dur - 0.3)
    if t < 0.5:
        return t / 0.5
    if t < hold_end:
        return 1.0
    return max(0.0, 1 - (t - hold_end) / 0.6)


def _rate_label(plan: RenderPlan, data: FrameData, sc) -> str:
    days = {int(data.frame_day[int(round(x))]) for x in sc.sim_frames}
    first, last = min(days), max(days)
    span = last - first + 1
    if span > len(days):  # montage
        return f"1 s ≈ {span / sc.duration:.1f} days"
    return f"1 day ≈ {sc.duration / span:.1f} s"


def _chart_title(series: str) -> str:
    return {"day_mean_speed": "Average speed", "day_population": "Population"}.get(series, series)
