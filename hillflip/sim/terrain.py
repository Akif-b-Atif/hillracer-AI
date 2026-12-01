"""Seeded, chunked terrain generator and collision geometry (SDS 3.3).

Model
-----
The height at x is the sum of three layers, all C1-continuous:

  1. **Base hills**: smooth value noise (several octaves) fed by an integer hash, so
     it is a pure function of (seed, x) with no RNG state and works for any x.
     It fades in after the flat spawn zone and grows with distance (difficulty).
  2. **Level offset**: long descents/climbs permanently change the ground level.
     Per-chunk offsets are accumulated sequentially and biased back toward zero so
     the course never drifts away.
  3. **Features** placed per chunk, each a compact cubic-Hermite displacement
     (ramp, gap, descent, climb), a plateau (base hills blended to a flat level) or a row of
     whoops (smooth rolling bumps).

Determinism: chunk ``i`` draws its features from ``default_rng([seed, i])``. A chunk
therefore depends only on the seed and the chunks before it, never on query order
or wall-clock time.

Solvability: the base hills carry an analytic slope bound that is checked against
``max_drivable_slope_deg`` at construction. Every feature is then validated against
the slope limits in context and re-rolled or dropped if it fails, so no run is ever
walled in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pymunk

from . import collision
from .config import TerrainConfig

FEATURE_KINDS = ("ramp", "gap", "descent", "climb", "plateau", "whoops")

_M64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15
_C1 = 0xBF58476D1CE4E5B9
_C2 = 0x94D049BB133111EB

_EDGE_MARGIN_M = 10.0  # features stay this far inside a chunk's edges
_VALIDATE_STEP_M = 0.25
_VALIDATE_PAD_M = 3.0


# --------------------------------------------------------------------------- #
# Hash-based value noise (stateless, random access)
# --------------------------------------------------------------------------- #
def _mix_int(z: int) -> int:
    z = (z + _GOLDEN) & _M64
    z = ((z ^ (z >> 30)) * _C1) & _M64
    z = ((z ^ (z >> 27)) * _C2) & _M64
    return z ^ (z >> 31)


def _lattice(key: int, k: np.ndarray) -> np.ndarray:
    """Deterministic pseudo-random values in [-1, 1) at integer lattice points."""
    z = k.astype(np.int64).astype(np.uint64) * np.uint64(_GOLDEN) + np.uint64(key)
    z = z + np.uint64(_GOLDEN)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(_C1)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(_C2)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * (2.0 / 2.0**53) - 1.0


def _smoother(t: np.ndarray) -> np.ndarray:
    """Quintic smootherstep on [0, 1], clamped outside (C2-continuous)."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Feature:
    """One placed terrain feature. ``knots`` are (u, y, slope) Hermite knots, u in m
    from ``x0``. The last knot's y is the permanent level change (0 for compact
    features). Plateaus use ``level``/``edge`` instead of knots."""

    kind: str
    x0: float
    length: float
    knots: tuple[tuple[float, float, float], ...] = ()
    level: float = 0.0
    edge: float = 0.0
    label: str = ""

    @property
    def x1(self) -> float:
        return self.x0 + self.length

    @property
    def net(self) -> float:
        return self.knots[-1][1] if self.knots else 0.0


@dataclass(frozen=True)
class Chunk:
    index: int
    x0: float
    x1: float
    offset_in: float
    offset_out: float
    features: tuple[Feature, ...]
    rejected: int  # candidate features dropped by the solvability pass


# --------------------------------------------------------------------------- #
# Terrain
# --------------------------------------------------------------------------- #
class Terrain:
    def __init__(self, config: TerrainConfig | None = None, seed: int = 0) -> None:
        self.cfg = config or TerrainConfig()
        if seed < 0:
            raise ValueError("seed must be non-negative")
        self.seed = int(seed)
        self._octaves = self._make_octaves()
        self._check_config()
        self._chunks: dict[int, Chunk] = {}
        self._built_upto = -1
        self._samples: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._empty = Chunk(-1, 0.0, 0.0, 0.0, 0.0, (), 0)

    # ---- configuration checks ------------------------------------------- #
    def base_slope_bound(self) -> float:
        """Analytic upper bound on |dh/dx| of the base hills at maximum difficulty."""
        c = self.cfg
        amps = [a for _, a, _ in self._octaves]
        wls = [w for _, _, w in self._octaves]
        noise_slope = sum(3.75 * a / w for a, w in zip(amps, wls, strict=True))
        bmax = sum(amps)
        env_slope = 1.875 / c.spawn_ramp_in_m
        diff_slope = c.difficulty_ramp_per_km / 1000.0
        d = c.difficulty_cap
        return d * noise_slope + env_slope * d * bmax + diff_slope * bmax

    def _check_config(self) -> None:
        c = self.cfg
        n = c.chunk_length_m / c.segment_resolution_m
        if abs(n - round(n)) > 1e-9:
            raise ValueError("chunk_length_m must be a multiple of segment_resolution_m")
        if c.gap_depth_m[0] < c.gap_min_depth_m or c.gap_width_m[0] < c.gap_min_width_m:
            raise ValueError("gap ranges must respect gap_min_depth_m / gap_min_width_m")
        limit = math.tan(math.radians(c.max_drivable_slope_deg)) * 0.95
        bound = self.base_slope_bound()
        if bound > limit:
            raise ValueError(
                f"base hills can reach slope {bound:.2f} > allowed {limit:.2f}; "
                "lower amplitude/difficulty_cap or lengthen wavelengths"
            )

    def _make_octaves(self) -> list[tuple[int, float, float]]:
        c = self.cfg
        out = []
        for o in range(c.octaves):
            key = _mix_int((self.seed * 0x1000003 + (o + 1) * 0x9E3779B1) & _M64)
            amp = c.base_amplitude_m * c.octave_amplitude_decay**o
            wl = c.base_wavelength_m * c.octave_wavelength_decay**o
            out.append((key, amp, wl))
        return out

    # ---- base layer ------------------------------------------------------ #
    def difficulty(self, xs):
        c = self.cfg
        d = 1.0 + c.difficulty_ramp_per_km * np.maximum(xs, 0.0) / 1000.0
        return np.minimum(d, c.difficulty_cap)

    def _envelope(self, xs: np.ndarray) -> np.ndarray:
        c = self.cfg
        return _smoother((xs - c.spawn_flat_m) / c.spawn_ramp_in_m)

    def _noise(self, xs: np.ndarray) -> np.ndarray:
        total = np.zeros_like(xs)
        for key, amp, wl in self._octaves:
            u = xs / wl
            k = np.floor(u)
            t = _smoother(u - k)
            ki = k.astype(np.int64)
            v0 = _lattice(key, ki)
            v1 = _lattice(key, ki + 1)
            total += amp * (v0 + (v1 - v0) * t)
        return total

    def _base(self, xs: np.ndarray) -> np.ndarray:
        return self._envelope(xs) * self.difficulty(xs) * self._noise(xs)

    # ---- feature evaluation --------------------------------------------- #
    @staticmethod
    def _hermite(f: Feature, xs: np.ndarray) -> np.ndarray:
        u = xs - f.x0
        ku = np.array([k[0] for k in f.knots])
        ky = np.array([k[1] for k in f.knots])
        ks = np.array([k[2] for k in f.knots])
        out = np.zeros_like(xs)
        idx = np.searchsorted(ku, u, side="right") - 1
        after = idx >= len(ku) - 1
        mid = (idx >= 0) & ~after
        out[after] = ky[-1]
        i = idx[mid]
        h = ku[i + 1] - ku[i]
        t = (u[mid] - ku[i]) / h
        t2 = t * t
        t3 = t2 * t
        out[mid] = (
            (2 * t3 - 3 * t2 + 1) * ky[i]
            + (t3 - 2 * t2 + t) * h * ks[i]
            + (-2 * t3 + 3 * t2) * ky[i + 1]
            + (t3 - t2) * h * ks[i + 1]
        )
        return out

    @staticmethod
    def _window(f: Feature, xs: np.ndarray) -> np.ndarray:
        u = xs - f.x0
        return _smoother(u / f.edge) * (1.0 - _smoother((u - (f.length - f.edge)) / f.edge))

    def _eval(self, xs: np.ndarray, offset_in: float, feats) -> np.ndarray:
        base = self._base(xs)
        for f in feats:
            if f.kind == "plateau":
                base = base + self._window(f, xs) * (f.level - base)
        y = base + offset_in
        for f in feats:
            if f.knots:
                y = y + self._hermite(f, xs)
            elif f.kind == "whoops":
                y = y + self._whoops(f, xs)
        return y

    @staticmethod
    def _whoops(f: Feature, xs: np.ndarray) -> np.ndarray:
        """``level`` = bump amplitude, ``edge`` = wavelength. Zero (with zero slope) at both
        ends: the sine is windowed by a half-wavelength smootherstep on each side."""
        u = xs - f.x0
        half = f.edge / 2.0
        env = _smoother(u / half) * (1.0 - _smoother((u - (f.length - half)) / half))
        return f.level * np.sin(2.0 * np.pi * u / f.edge) * env

    # ---- chunks ---------------------------------------------------------- #
    def chunk_index(self, x: float) -> int:
        return int(math.floor(x / self.cfg.chunk_length_m))

    def chunk(self, i: int) -> Chunk:
        """Chunk ``i`` (built lazily, in order). Chunks left of the start are flat."""
        if i < 0:
            return self._empty
        while self._built_upto < i:
            self._build_chunk(self._built_upto + 1)
        return self._chunks[i]

    @staticmethod
    def _pick(rng: np.random.Generator, lohi: list[float], f: float) -> float:
        lo, hi = lohi
        return lo + (hi - lo) * float(rng.random()) ** (1.0 / f)

    def _gen_feature(
        self, rng: np.random.Generator, kind: str, x0: float, d: float, off: float
    ) -> Feature | None:
        c = self.cfg
        f = min(d, 1.8)
        tan = math.tan
        rad = math.radians
        if kind == "ramp":
            h = self._pick(rng, c.ramp_height_m, f) * c.ramp_scale
            lip = tan(rad(self._pick(rng, c.ramp_lip_angle_deg, f)))
            drop = tan(rad(self._pick(rng, c.ramp_drop_angle_deg, f)))
            lr, lf = 2.0 * h / lip, h / drop
            knots = ((0.0, 0.0, 0.0), (lr, h, lip), (lr + lf, 0.0, 0.0))
            return Feature("ramp", x0, lr + lf, knots, label=f"ramp {h:.1f} m")
        if kind == "gap":
            depth = self._pick(rng, c.gap_depth_m, f)
            width = self._pick(rng, c.gap_width_m, f)
            entry = tan(rad(self._pick(rng, c.gap_entry_angle_deg, f)))
            exit_ = tan(rad(self._pick(rng, c.gap_exit_angle_deg, f)))
            le, lx = depth / entry, depth / exit_
            knots = (
                (0.0, 0.0, 0.0),
                (le, -depth, 0.0),
                (le + width, -depth, 0.0),
                (le + width + lx, 0.0, 0.0),
            )
            return Feature(
                "gap", x0, le + width + lx, knots,
                label=f"gap {depth:.1f} m deep, {width:.0f} m wide",
            )
        if kind in ("descent", "climb"):
            rng_h = c.descent_drop_m if kind == "descent" else c.climb_rise_m
            rng_a = c.descent_angle_deg if kind == "descent" else c.climb_angle_deg
            h = self._pick(rng, rng_h, f)
            ang = self._pick(rng, rng_a, f)
            room = off + c.offset_limit_m if kind == "descent" else c.offset_limit_m - off
            h = min(h, room)
            if h < 4.0:
                return None
            length = 1.5 * h / tan(rad(ang))
            sign = -1.0 if kind == "descent" else 1.0
            knots = ((0.0, 0.0, 0.0), (length, sign * h, 0.0))
            return Feature(kind, x0, length, knots, label=f"{kind} {h:.0f} m @ {ang:.0f} deg")
        if kind == "whoops":
            n = int(round(self._pick(rng, c.whoops_count, f)))
            wl = self._pick(rng, c.whoops_wavelength_m, 1.0)
            amp = self._pick(rng, c.whoops_amplitude_m, f) * c.bump_scale
            return Feature("whoops", x0, n * wl, (), amp, wl, label=f"whoops {n} x {amp:.1f} m")
        if kind == "plateau":
            length = self._pick(rng, c.plateau_length_m, f)
            level = float(self._base(np.array([x0 + length / 2.0]))[0])
            return Feature(
                "plateau", x0, length, (), level, c.plateau_edge_m, label=f"plateau {length:.0f} m"
            )
        return None

    def _feature_ok(self, cand: Feature, accepted: list[Feature], off_in: float) -> bool:
        c = self.cfg
        xs = np.arange(
            cand.x0 - _VALIDATE_PAD_M, cand.x1 + _VALIDATE_PAD_M + 1e-9, _VALIDATE_STEP_M
        )
        ys = self._eval(xs, off_in, [*accepted, cand])
        s = np.diff(ys) / _VALIDATE_STEP_M
        up = math.tan(math.radians(c.max_drivable_slope_deg))
        down = math.tan(math.radians(c.max_descent_slope_deg))
        return bool(s.max() <= up and s.min() >= -down)

    def _weights(self, off: float) -> list[tuple[str, float]]:
        c = self.cfg
        w = dict(c.feature_weights)
        if off > c.offset_band_m:
            w["climb"] = 0.0
            w["descent"] = w.get("descent", 0.0) * 3.0
        elif off < -c.offset_band_m:
            w["descent"] = 0.0
            w["climb"] = w.get("climb", 0.0) * 3.0
        return [(k, w[k]) for k in sorted(w) if w[k] > 0.0]

    def _build_chunk(self, i: int) -> None:
        c = self.cfg
        length = c.chunk_length_m
        x0 = i * length
        off_in = self._chunks[i - 1].offset_out if i > 0 else 0.0
        rng = np.random.default_rng([self.seed, i])
        d = float(self.difficulty(x0 + length / 2.0))
        dens = max(c.feature_density, 0.1)
        max_feats = max(1, round((3 + (d > 1.5) + (d > 1.9)) * dens))
        s_lo, s_hi = (v / dens for v in c.feature_spacing_m)
        end = x0 + length - _EDGE_MARGIN_M

        feats: list[Feature] = []
        rejected = 0
        off = off_in
        cursor = max(float(rng.uniform(10.0, 50.0)) / dens, c.spawn_flat_m - x0)
        # Failed placements (too long for the chunk, or too steep) only consume ``tries``,
        # so busy settings are limited by space and not by bad rolls.
        tries = 3 * max_feats
        while len(feats) < max_feats and tries > 0:
            tries -= 1
            if x0 + cursor >= end:
                break
            weights = self._weights(off)
            r = float(rng.random()) * sum(w for _, w in weights)
            kind = weights[-1][0]
            for k, w in weights:
                if r < w:
                    kind = k
                    break
                r -= w
            if kind == "rolling":
                cursor += float(rng.uniform(20.0, 50.0)) / dens
                continue
            accepted = None
            for _attempt in range(c.feature_attempts):
                jitter = float(rng.uniform(0.0, 20.0)) / dens
                cand = self._gen_feature(rng, kind, x0 + cursor + jitter, d, off)
                if cand is None or cand.x1 > end:
                    continue
                if self._feature_ok(cand, feats, off_in):
                    accepted = cand
                    break
                rejected += 1
            if accepted is None:
                cursor += float(rng.uniform(s_lo, s_hi))
                continue
            feats.append(accepted)
            off += accepted.net
            cursor = accepted.x1 - x0 + float(rng.uniform(s_lo, s_hi)) / min(d, 1.6)

        self._chunks[i] = Chunk(i, x0, x0 + length, off_in, off, tuple(feats), rejected)
        self._built_upto = i

    # ---- queries --------------------------------------------------------- #
    def height(self, x):
        """Ground height at ``x`` (float or ndarray)."""
        scalar = np.isscalar(x) or np.ndim(x) == 0
        xs = np.atleast_1d(np.asarray(x, dtype=np.float64))
        out = np.empty_like(xs)
        idx = np.floor(xs / self.cfg.chunk_length_m).astype(np.int64)
        for i in np.unique(idx):
            m = idx == i
            ch = self.chunk(int(i))
            out[m] = self._eval(xs[m], ch.offset_in, ch.features)
        return float(out[0]) if scalar else out

    def slope(self, x: float, eps: float = 0.05) -> float:
        return (self.height(x + eps) - self.height(x - eps)) / (2.0 * eps)

    def features_between(self, x0: float, x1: float) -> list[Feature]:
        out: list[Feature] = []
        for i in range(max(self.chunk_index(x0), 0), self.chunk_index(x1) + 1):
            out.extend(f for f in self.chunk(i).features if f.x1 >= x0 and f.x0 <= x1)
        return out

    def feature_at(self, x: float) -> Feature | None:
        for f in self.features_between(x, x):
            if f.x0 <= x <= f.x1:
                return f
        return None

    def chunk_samples(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Polyline (xs, ys) of chunk ``i`` including both end points."""
        if i not in self._samples:
            c = self.cfg
            n = int(round(c.chunk_length_m / c.segment_resolution_m))
            xs = i * c.chunk_length_m + c.segment_resolution_m * np.arange(n + 1)
            ch = self.chunk(i)
            self._samples[i] = (xs, self._eval(xs, ch.offset_in, ch.features))
        return self._samples[i]


# --------------------------------------------------------------------------- #
# Collision geometry
# --------------------------------------------------------------------------- #
class TerrainCollider:
    """Keeps static Pymunk segments for the chunks around the car.

    Building a chunk means creating ~400 shapes, which takes ~15 ms. Doing that in one step
    is a visible hitch, so chunks needed *soon* are built a slice at a time over several
    steps (and old ones removed the same way). Chunks the car is on, or about to reach, are
    always built immediately, so correctness never depends on the slicing.
    """

    # Radius gives the thin segments some thickness. Do NOT use Segment.set_neighbors here:
    # it made bodies fall through the ground (found in M1 testing).
    RADIUS = 0.1
    SEGMENTS_PER_UPDATE = 60

    def __init__(self, space: pymunk.Space, terrain: Terrain, friction: float = 1.0) -> None:
        self.space = space
        self.terrain = terrain
        self.friction = friction
        self._shapes: dict[int, list[pymunk.Segment]] = {}
        self._building: tuple[int, list, list[pymunk.Segment]] | None = None  # (chunk, pts, done)
        self._removing: list[pymunk.Segment] = []

    @property
    def active_chunks(self) -> tuple[int, ...]:
        """Chunks whose collision geometry is completely built."""
        return tuple(sorted(self._shapes))

    def update(self, x: float, force: bool = False) -> None:
        c = self.terrain.cfg
        ci = self.terrain.chunk_index(x)  # may be negative: flat ground left of the start
        wanted = set(range(ci - c.chunks_behind, ci + c.lookahead_chunks + 1))
        urgent = {ci - 1, ci, ci + 1} & wanted  # the car is on, or about to reach, these

        for i in [i for i in self._shapes if i not in wanted]:
            self._removing.extend(self._shapes.pop(i))
        if self._building is not None and self._building[0] not in wanted:
            self._removing.extend(self._building[2])
            self._building = None

        budget = 1 << 30 if force else self.SEGMENTS_PER_UPDATE
        budget = self._remove_slice(budget)
        for i in sorted(wanted - set(self._shapes)):
            if i in urgent or force:
                self._finish(i)
            elif budget > 0:
                budget = self._build_slice(i, budget)
                break

    # ---- internals --------------------------------------------------------- #
    def _points(self, i: int) -> list[tuple[float, float]]:
        xs, ys = self.terrain.chunk_samples(i)
        # Shift down by the segment radius so the collision *surface* equals h(x).
        return [(float(x), float(y) - self.RADIUS) for x, y in zip(xs, ys, strict=True)]

    def _finish(self, i: int) -> None:
        if self._building is not None and self._building[0] == i:
            self._build_slice(i, 1 << 30)
        else:
            self._shapes[i] = self._make(self._points(i), 0, 1 << 30)
            if self._building is not None and self._building[0] == i:
                self._building = None

    def _make(self, pts, start: int, count: int) -> list[pymunk.Segment]:
        shapes = []
        for j in range(start, min(start + count, len(pts) - 1)):
            seg = pymunk.Segment(self.space.static_body, pts[j], pts[j + 1], self.RADIUS)
            seg.friction = self.friction
            seg.collision_type = collision.TERRAIN
            shapes.append(seg)
        self.space.add(*shapes)
        return shapes

    def _build_slice(self, i: int, budget: int) -> int:
        if self._building is None or self._building[0] != i:
            self._building = (i, self._points(i), [])
        _, pts, done = self._building
        take = min(budget, len(pts) - 1 - len(done))
        done.extend(self._make(pts, len(done), take))
        if len(done) >= len(pts) - 1:
            self._shapes[i] = done
            self._building = None
        return budget - take

    def _remove_slice(self, budget: int) -> int:
        if not self._removing:
            return budget
        batch, self._removing = self._removing[:budget], self._removing[budget:]
        self.space.remove(*batch)
        return budget - len(batch)
