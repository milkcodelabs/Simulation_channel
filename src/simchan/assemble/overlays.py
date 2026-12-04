"""On-screen graphics drawn with Pillow: titles, the day clock, live charts, captions.

Each video frame gets one transparent RGBA layer, streamed straight into
FFmpeg, so no overlay images are written to disk.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


@dataclass(frozen=True)
class Theme:
    name: str
    font: str
    font_bold: str
    text: tuple
    muted: tuple
    accent: tuple
    box: tuple | None  # RGBA fill behind text, or None for shadowed text without boxes
    box_outline: tuple | None
    radius: int
    glow: bool
    shadow: bool
    uppercase_labels: bool


THEMES = {
    "diorama": Theme(
        "diorama",
        "/usr/share/fonts/opentype/inter/InterDisplay-Medium.otf",
        "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf",
        text=(59, 42, 26, 255), muted=(120, 98, 76, 255), accent=(255, 111, 97, 255),
        box=(246, 238, 225, 225), box_outline=None, radius=22, glow=False, shadow=False, uppercase_labels=False,
    ),
    "neon": Theme(
        "neon",
        "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
        "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf",
        text=(170, 250, 255, 255), muted=(120, 140, 200, 255), accent=(255, 60, 160, 255),
        box=(6, 4, 18, 170), box_outline=(255, 60, 160, 200), radius=6, glow=True, shadow=False, uppercase_labels=True,
    ),
    "documentary": Theme(
        "documentary",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        text=(248, 244, 236, 255), muted=(214, 206, 192, 255), accent=(232, 176, 74, 255),
        box=None, box_outline=None, radius=0, glow=False, shadow=True, uppercase_labels=False,
    ),
}


@lru_cache(maxsize=64)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)


class OverlayRenderer:
    def __init__(self, theme: Theme, size: tuple[int, int]):
        self.t = theme
        self.W, self.H = size
        self.s = self.H / 1080  # scale everything from a 1080p design

    # ------------------------------------------------------------------ primitives
    def _px(self, v: float) -> int:
        return int(round(v * self.s))

    def _panel(self, layer: Image.Image, box: tuple[int, int, int, int], alpha: float) -> None:
        if self.t.box is None:
            return
        d = ImageDraw.Draw(layer)
        fill = self.t.box[:3] + (int(self.t.box[3] * alpha),)
        outline = None if self.t.box_outline is None else self.t.box_outline[:3] + (int(self.t.box_outline[3] * alpha),)
        d.rounded_rectangle(box, radius=self._px(self.t.radius), fill=fill, outline=outline, width=max(1, self._px(2)))

    def _text(self, layer: Image.Image, xy, text: str, size: float, *, bold=False, color=None, alpha=1.0, anchor="la"):
        font = _font(self.t.font_bold if bold else self.t.font, self._px(size))
        color = color or self.t.text
        color = color[:3] + (int(color[3] * alpha),)
        if self.t.shadow or self.t.glow:
            fx = Image.new("RGBA", layer.size, (0, 0, 0, 0))
            dfx = ImageDraw.Draw(fx)
            if self.t.shadow:
                dfx.text((xy[0] + self._px(2), xy[1] + self._px(3)), text, font=font, fill=(0, 0, 0, int(200 * alpha)), anchor=anchor)
                fx = fx.filter(ImageFilter.GaussianBlur(self._px(4)))
            else:
                dfx.text(xy, text, font=font, fill=color[:3] + (int(180 * alpha),), anchor=anchor)
                fx = fx.filter(ImageFilter.GaussianBlur(self._px(8)))
            layer.alpha_composite(fx)
        ImageDraw.Draw(layer).text(xy, text, font=font, fill=color, anchor=anchor)

    def _label(self, s: str) -> str:
        return s.upper() if self.t.uppercase_labels else s

    # ------------------------------------------------------------------ elements
    def title(self, layer, text: str, subtitle: str | None, alpha: float) -> None:
        cx, cy = self.W // 2, int(self.H * 0.42)
        font = _font(self.t.font_bold, self._px(96))
        w = ImageDraw.Draw(layer).textlength(text, font=font)
        pad = self._px(48)
        self._panel(layer, (int(cx - w / 2 - pad), cy - self._px(80), int(cx + w / 2 + pad), cy + self._px(subtitle and 110 or 70)), alpha)
        self._text(layer, (cx, cy), text, 96, bold=True, alpha=alpha, anchor="mm")
        if subtitle:
            self._text(layer, (cx, cy + self._px(70)), subtitle, 40, color=self.t.muted, alpha=alpha, anchor="mm")

    def clock(self, layer, day: int, phase: float, rate: str | None, alpha: float = 1.0) -> None:
        """Day counter with a sun travelling over a small arc: the time-of-day indicator."""
        w, h = self._px(330), self._px(150)
        x0, y0 = self.W - w - self._px(40), self._px(40)
        self._panel(layer, (x0, y0, x0 + w, y0 + h), alpha)
        self._text(layer, (x0 + self._px(28), y0 + self._px(22)), self._label("Day"), 28, color=self.t.muted, alpha=alpha)
        self._text(layer, (x0 + self._px(28), y0 + self._px(52)), f"{day}", 64, bold=True, alpha=alpha)
        # Sun arc
        cx, cy, r = x0 + w - self._px(85), y0 + self._px(105), self._px(58)
        d = ImageDraw.Draw(layer)
        col = self.t.muted[:3] + (int(150 * alpha),)
        d.arc((cx - r, cy - r, cx + r, cy + r), 180, 360, fill=col, width=max(1, self._px(3)))
        d.line((cx - r - self._px(10), cy, cx + r + self._px(10), cy), fill=col, width=max(1, self._px(2)))
        ang = math.pi * (1 - min(max(phase, 0), 1))
        sx, sy = cx + r * math.cos(ang), cy - r * math.sin(ang)
        sr = self._px(11)
        d.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=self.t.accent[:3] + (int(255 * alpha),))
        if rate:
            self._text(layer, (x0 + w - self._px(20), y0 + h + self._px(14)), rate, 24, color=self.t.muted, alpha=alpha, anchor="ra")

    def chart(self, layer, values: np.ndarray, upto: int, total: int, reference: float | None, ref_label: str | None,
              title: str, colors: list[tuple], color_range: tuple[float, float], alpha: float = 1.0) -> None:
        """Line chart of a per-day series, drawn up to the day on screen."""
        w, h = self._px(560), self._px(330)
        x0, y0 = self.W - w - self._px(40), self.H - h - self._px(215)  # clears a two-line caption
        self._panel(layer, (x0, y0, x0 + w, y0 + h), alpha)
        self._text(layer, (x0 + self._px(24), y0 + self._px(18)), self._label(title), 26, color=self.t.muted, alpha=alpha)
        px0, py0, px1, py1 = x0 + self._px(60), y0 + self._px(70), x0 + w - self._px(24), y0 + h - self._px(50)
        vals = np.asarray(values, dtype=float)
        vmax = max(np.nanmax(vals) * 1.1, (reference or 0) * 1.3, 1e-6)
        d = ImageDraw.Draw(layer)
        axis = self.t.muted[:3] + (int(160 * alpha),)
        d.line((px0, py1, px1, py1), fill=axis, width=max(1, self._px(2)))
        d.line((px0, py0, px0, py1), fill=axis, width=max(1, self._px(2)))
        for tick in np.linspace(0, vmax, 4)[1:]:
            ty = py1 - (py1 - py0) * tick / vmax
            self._text(layer, (px0 - self._px(10), ty), f"{tick:.0f}", 20, color=self.t.muted, alpha=alpha, anchor="rm")

        def xy(i, v):
            return px0 + (px1 - px0) * i / max(total - 1, 1), py1 - (py1 - py0) * v / vmax

        if reference is not None:
            ry = xy(0, reference)[1]
            dash = self._px(12)
            for xs in range(px0, px1, 2 * dash):
                d.line((xs, ry, min(xs + dash, px1), ry), fill=self.t.accent[:3] + (int(220 * alpha),), width=max(1, self._px(3)))
            if ref_label:
                self._text(layer, (px1, ry - self._px(8)), ref_label, 20, color=self.t.accent, alpha=alpha, anchor="rb")
        upto = int(min(max(upto, 0), len(vals) - 1))
        pts = [xy(i, vals[i]) for i in range(upto + 1) if np.isfinite(vals[i])]
        if len(pts) > 1:
            lo, hi = color_range
            for (a, b), i in zip(zip(pts[:-1], pts[1:]), range(1, len(pts))):
                c = _ramp(colors, (vals[i] - lo) / max(hi - lo, 1e-9))
                d.line((a, b), fill=c + (int(255 * alpha),), width=max(2, self._px(5)))
        if pts:
            ex, ey = pts[-1]
            rr = self._px(8)
            d.ellipse((ex - rr, ey - rr, ex + rr, ey + rr), fill=self.t.text[:3] + (int(255 * alpha),))
            self._text(layer, (ex + self._px(12), ey), f"{vals[upto]:.1f}", 22, bold=True, alpha=alpha, anchor="lm")
        self._text(layer, ((px0 + px1) / 2, py1 + self._px(12)), self._label("days"), 20, color=self.t.muted, alpha=alpha, anchor="ma")

    def speed_legend(self, layer, colors: list[tuple], color_range: tuple[float, float], alpha: float = 1.0) -> None:
        w, h = self._px(330), self._px(78)
        x0, y0 = self._px(40), self._px(40)
        self._panel(layer, (x0, y0, x0 + w, y0 + h), alpha)
        bx0, bx1, by = x0 + self._px(24), x0 + w - self._px(24), y0 + self._px(22)
        d = ImageDraw.Draw(layer)
        for i in range(bx1 - bx0):
            c = _ramp(colors, i / max(bx1 - bx0 - 1, 1))
            d.line((bx0 + i, by, bx0 + i, by + self._px(14)), fill=c + (int(255 * alpha),))
        lo, hi = color_range
        self._text(layer, (bx0, by + self._px(20)), f"{self._label('slow')} {lo:.0f}", 20, color=self.t.muted, alpha=alpha)
        self._text(layer, (bx1, by + self._px(20)), f"{hi:.0f} {self._label('fast')}", 20, color=self.t.muted, alpha=alpha, anchor="ra")

    def caption(self, layer, text: str, alpha: float = 1.0) -> None:
        font = _font(self.t.font, self._px(40))
        max_w = self.W * 0.62
        words, lines, cur = text.split(), [], ""
        d = ImageDraw.Draw(layer)
        for wd in words:
            trial = (cur + " " + wd).strip()
            if d.textlength(trial, font=font) > max_w and cur:
                lines.append(cur)
                cur = wd
            else:
                cur = trial
        lines.append(cur)
        lh = self._px(54)
        y = self.H - self._px(70) - lh * len(lines)
        widest = max(d.textlength(line, font=font) for line in lines)
        pad = self._px(22)
        self._panel(layer, (int(self.W / 2 - widest / 2 - pad), y - self._px(12), int(self.W / 2 + widest / 2 + pad), y + lh * len(lines) + self._px(6)), alpha)
        for i, line in enumerate(lines):
            self._text(layer, (self.W // 2, y + i * lh + lh // 2), line, 40, alpha=alpha, anchor="mm")


def _ramp(colors: list[tuple], t: float) -> tuple:
    t = min(max(t, 0.0), 1.0) * (len(colors) - 1)
    i = min(int(t), len(colors) - 2)
    f = t - i
    return tuple(int(colors[i][k] * (1 - f) + colors[i + 1][k] * f) for k in range(3))


def hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))
