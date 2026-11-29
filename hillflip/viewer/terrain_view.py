"""Terrain debug viewer (M1).

Scroll along a seeded course with every generated feature color-coded. The viewer only
*reads* the terrain; it never touches simulation state. Wall-clock time is used here
(for smooth scrolling) and nowhere in ``hillflip.sim``.

Controls
--------
  Left/Right or A/D   scroll (Shift = fast, Ctrl = slow)      mouse drag   pan
  mouse wheel         zoom                                    Home         back to x = 0
  N / P               next / previous seed                    R            random seed
  M                   color mode: features <-> slope          L            legend on/off
  C                   chunk boundaries on/off                 T            feature labels on/off
  Esc                 quit
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from hillflip.sim.config import SimConfig, TerrainConfig
from hillflip.sim.terrain import FEATURE_KINDS, Terrain

FEATURE_COLORS: dict[str, tuple[int, int, int]] = {
    "ramp": (255, 150, 30),
    "gap": (240, 70, 60),
    "descent": (70, 140, 250),
    "climb": (30, 205, 200),
    "plateau": (100, 205, 115),
    "whoops": (190, 125, 255),
}
FEATURE_DESC: dict[str, str] = {
    "ramp": "launch ramp",
    "gap": "gap / valley",
    "descent": "long descent",
    "climb": "long climb",
    "plateau": "plateau",
    "whoops": "whoops (bumps)",
}
BASE_COLOR = (175, 185, 205)
BG_COLOR = (17, 21, 33)
GROUND_COLOR = (36, 42, 60)
TEXT_COLOR = (225, 230, 240)
DIM_COLOR = (130, 140, 160)


@dataclass
class ViewOptions:
    mode: str = "features"  # "features" | "slope" | "plain" (clean game look, no overlays)
    legend: bool = True
    chunks: bool = True
    labels: bool = True
    hud: bool = True


def _slope_color(s: float, limit: float) -> tuple[int, int, int]:
    """Green when flat, toward red uphill and blue downhill as |slope| nears the limit."""
    k = min(abs(s) / limit, 1.0)
    base = np.array((90, 200, 110), dtype=float)
    tgt = np.array((240, 80, 60) if s > 0 else (70, 140, 250), dtype=float)
    c = base + (tgt - base) * k
    return int(c[0]), int(c[1]), int(c[2])


class TerrainView:
    """Renders a terrain onto a pygame surface. Pure function of (terrain, camera)."""

    def __init__(self, pygame_module) -> None:
        self.pg = pygame_module
        self.font = self.pg.font.Font(None, 20)
        self.font_small = self.pg.font.Font(None, 17)
        self.font_big = self.pg.font.Font(None, 26)

    # ---- helpers --------------------------------------------------------- #
    def _text(self, surf, text, pos, color=TEXT_COLOR, font=None) -> int:
        img = (font or self.font).render(text, True, color)
        surf.blit(img, pos)
        return img.get_width()

    def render(self, surf, terrain: Terrain, cam_x: float, cam_y: float, scale: float,
               opts: ViewOptions) -> None:
        pg = self.pg
        w, h = surf.get_size()
        cfg = terrain.cfg
        ground_y = h * 0.62
        half_m = w / (2.0 * scale)
        x_lo, x_hi = cam_x - half_m, cam_x + half_m

        def to_screen(xs, ys):
            return ((xs - cam_x) * scale + w / 2.0, ground_y - (ys - cam_y) * scale)

        surf.fill(BG_COLOR)
        first = terrain.chunk_index(x_lo)  # chunks left of the start are flat but drawn
        last = terrain.chunk_index(x_hi)
        feats = terrain.features_between(max(x_lo, 0.0), x_hi)

        # 1. translucent bands behind each feature
        if opts.mode == "features":
            overlay = pg.Surface((w, h), pg.SRCALPHA)
            for f in feats:
                sx0 = (f.x0 - cam_x) * scale + w / 2.0
                sx1 = (f.x1 - cam_x) * scale + w / 2.0
                pg.draw.rect(overlay, (*FEATURE_COLORS[f.kind], 30), (sx0, 0, sx1 - sx0, h))
            surf.blit(overlay, (0, 0))

        # 2. ground fill + base line per chunk
        stride = max(1, int(round(1.5 / (cfg.segment_resolution_m * scale))))
        for i in range(first, last + 1):
            xs, ys = terrain.chunk_samples(i)
            sx, sy = to_screen(xs[::stride], ys[::stride])
            pts = list(zip(sx.tolist(), sy.tolist(), strict=True))
            if len(pts) < 2:
                continue
            pg.draw.polygon(surf, GROUND_COLOR, [*pts, (pts[-1][0], h), (pts[0][0], h)])
            if opts.mode != "slope":
                pg.draw.lines(surf, BASE_COLOR, False, pts, 3)
            else:
                limit = math.tan(math.radians(cfg.max_drivable_slope_deg))
                sl = np.diff(ys[::stride]) / np.diff(xs[::stride])
                for j in range(len(pts) - 1):
                    pg.draw.line(surf, _slope_color(float(sl[j]), limit), pts[j], pts[j + 1], 4)

        # 3. feature overlays
        if opts.mode == "features":
            for f in feats:
                i0 = terrain.chunk_index(f.x0)
                xs, ys = terrain.chunk_samples(i0)
                a = max(int(np.searchsorted(xs, f.x0)) - 1, 0)
                b = min(int(np.searchsorted(xs, f.x1)) + 1, len(xs))
                sx, sy = to_screen(xs[a:b:max(1, stride)], ys[a:b:max(1, stride)])
                pts = list(zip(sx.tolist(), sy.tolist(), strict=True))
                if len(pts) >= 2:
                    pg.draw.lines(surf, FEATURE_COLORS[f.kind], False, pts, 6)

        # 4. chunk boundaries, ruler
        if opts.chunks:
            for i in range(first, last + 2):
                sx = (i * cfg.chunk_length_m - cam_x) * scale + w / 2.0
                for yy in range(0, h, 14):
                    pg.draw.line(surf, (60, 68, 92), (sx, yy), (sx, yy + 6), 1)
                self._text(surf, f"chunk {i}", (sx + 4, h - 44), DIM_COLOR, self.font_small)
        step = 50.0 if scale >= 2.0 else (250.0 if scale >= 0.5 else 1000.0)
        m = math.floor(x_lo / step) * step
        while opts.chunks and m <= x_hi:
            sx = (m - cam_x) * scale + w / 2.0
            pg.draw.line(surf, DIM_COLOR, (sx, h - 22), (sx, h - 12), 1)
            self._text(surf, f"{m:.0f} m", (sx + 3, h - 22), DIM_COLOR, self.font_small)
            m += step

        # 5. feature labels
        if opts.labels and opts.mode == "features":
            for n, f in enumerate(feats):
                sx0 = (f.x0 - cam_x) * scale + w / 2.0
                sx1 = (f.x1 - cam_x) * scale + w / 2.0
                if sx1 - sx0 < 46:
                    continue
                label = f.label if (sx1 - sx0) > 150 else FEATURE_DESC[f.kind]
                tw = self.font_small.size(label)[0]
                self._text(surf, label, ((sx0 + sx1) / 2 - tw / 2, 200 + (n % 3) * 18),
                           FEATURE_COLORS[f.kind], self.font_small)

        if opts.hud:
            self._draw_hud(surf, terrain, cam_x, scale, opts)

    def _draw_hud(self, surf, terrain: Terrain, cam_x: float, scale: float,
                  opts: ViewOptions) -> None:
        pg = self.pg
        w, h = surf.get_size()
        x = max(cam_x, 0.0)
        hh = terrain.height(cam_x)
        sl = terrain.slope(cam_x)
        feat = terrain.feature_at(x)
        d = float(terrain.difficulty(x))
        lines = [
            f"seed {terrain.seed}   x {cam_x:8.1f} m   height {hh:6.1f} m",
            f"slope {math.degrees(math.atan(sl)):5.1f} deg   difficulty {d:.2f}   "
            f"scale {scale:.1f} px/m",
            f"here: {feat.label if feat else 'plain hills'}",
        ]
        pg.draw.rect(surf, (10, 13, 22), (8, 8, 520, 22 * len(lines) + 10), border_radius=6)
        for n, line in enumerate(lines):
            self._text(surf, line, (16, 14 + 22 * n))
        # crosshair at camera x
        pg.draw.line(surf, (255, 255, 255), (w / 2, 0), (w / 2, 5), 1)

        if opts.legend:
            entries = ([(FEATURE_DESC[k], FEATURE_COLORS[k]) for k in FEATURE_KINDS]
                       + [("plain hills", BASE_COLOR)])
            if opts.mode == "slope":
                entries = [("flat", (90, 200, 110)), ("steep uphill", (240, 80, 60)),
                           ("steep downhill", (70, 140, 250))]
            bw = 190
            bh = 22 * len(entries) + 34
            x0, y0 = w - bw - 10, 10
            pg.draw.rect(surf, (10, 13, 22), (x0, y0, bw, bh), border_radius=6)
            self._text(surf, "legend (M: mode)", (x0 + 10, y0 + 8), DIM_COLOR, self.font_small)
            for n, (name, col) in enumerate(entries):
                yy = y0 + 28 + 22 * n
                pg.draw.rect(surf, col, (x0 + 10, yy + 3, 22, 10), border_radius=3)
                self._text(surf, name, (x0 + 42, yy))
        self._text(surf, "arrows/A-D scroll  wheel zoom  N/P seed  M mode  L legend  C chunks",
                   (12, h - 64), DIM_COLOR, self.font_small)


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def _make_terrain(seed: int, cfg: TerrainConfig | None) -> Terrain:
    return Terrain(cfg or SimConfig().terrain, seed)


def save_screenshot(path: str, seed: int = 0, x: float = 400.0, scale: float = 7.0,
                    width: int = 1400, height: int = 720, mode: str = "features",
                    cfg: TerrainConfig | None = None) -> None:
    """Render one frame headlessly (no window) and save it as an image."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    pygame.display.init()
    pygame.font.init()
    try:
        surf = pygame.Surface((width, height))
        terrain = _make_terrain(seed, cfg)
        view = TerrainView(pygame)
        view.render(surf, terrain, x, terrain.height(x), scale, ViewOptions(mode=mode))
        pygame.image.save(surf, path)
    finally:
        pygame.font.quit()
        pygame.display.quit()


def run(seed: int = 0, x: float = 0.0, scale: float = 7.0, width: int = 1280, height: int = 720,
        max_frames: int | None = None, cfg: TerrainConfig | None = None) -> None:
    """Interactive viewer. ``max_frames`` exists so tests can run a few headless frames."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
    pygame.display.set_caption("Hill Flip Racer: terrain viewer")
    clock = pygame.time.Clock()
    view = TerrainView(pygame)
    opts = ViewOptions()
    terrain = _make_terrain(seed, cfg)
    cam_x, cam_y = x, terrain.height(x)
    frames = 0
    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k == pygame.K_ESCAPE:
                    running = False
                elif k in (pygame.K_n, pygame.K_p, pygame.K_r):
                    if k == pygame.K_n:
                        seed += 1
                    elif k == pygame.K_p:
                        seed = max(seed - 1, 0)
                    else:
                        seed = int(np.random.default_rng().integers(0, 1_000_000))
                    terrain = _make_terrain(seed, cfg)
                elif k == pygame.K_m:
                    opts.mode = "slope" if opts.mode == "features" else "features"
                elif k == pygame.K_l:
                    opts.legend = not opts.legend
                elif k == pygame.K_c:
                    opts.chunks = not opts.chunks
                elif k == pygame.K_t:
                    opts.labels = not opts.labels
                elif k == pygame.K_HOME:
                    cam_x = 0.0
            elif ev.type == pygame.MOUSEWHEEL:
                scale = float(np.clip(scale * (1.12 ** ev.y), 0.15, 40.0))
            elif ev.type == pygame.MOUSEMOTION and ev.buttons[0]:
                cam_x -= ev.rel[0] / scale
        keys = pygame.key.get_pressed()
        mods = pygame.key.get_mods()
        speed = (60.0 / max(scale / 7.0, 0.05)) * (5.0 if mods & pygame.KMOD_SHIFT else 1.0)
        speed *= 0.2 if mods & pygame.KMOD_CTRL else 1.0
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            cam_x += speed * dt
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            cam_x -= speed * dt
        cam_y += (terrain.height(cam_x) - cam_y) * min(1.0, dt * 6.0)
        view.render(screen, terrain, cam_x, cam_y, scale, opts)
        pygame.display.flip()
        frames += 1
        if max_frames is not None and frames >= max_frames:
            break
    pygame.font.quit()
    pygame.display.quit()
