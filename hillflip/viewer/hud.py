"""Game HUD and debug panel (M3). Reads sim state only."""

from __future__ import annotations

from dataclasses import dataclass

from hillflip.sim.events import JumpEnded, JumpStarted
from hillflip.sim.state import EndReason
from hillflip.sim.tricks import TRICK_LABELS, TrickCancelled, TrickPerformed

TEXT = (228, 232, 242)
DIM = (130, 140, 160)
PANEL = (10, 13, 22)
GOOD, WARN, BAD = (95, 205, 120), (240, 195, 70), (240, 80, 70)
KEY_ON = (255, 190, 60)
KEY_OFF = (48, 54, 74)

GRADE_COLORS = {
    "S": (255, 215, 90), "A": (95, 205, 120), "B": (90, 160, 255),
    "C": (170, 175, 190), "F": (240, 80, 70), "CRASH": (240, 80, 70),
}
TRICK_COLORS = {
    "frontflip": (255, 150, 30), "backflip": (70, 140, 250), "double_flip": (255, 110, 200),
    "alternate_flip": (200, 120, 255), "inverted_hold": (30, 205, 200),
    "handsfree": (100, 205, 115), "close_call": (240, 70, 60), "slope_match": (255, 215, 90),
    "gap_jump": (255, 235, 140),
}

END_TEXT = {
    EndReason.DEATH_BODY: "CRASHED",
    EndReason.STALL: "OUT OF FUEL",
    EndReason.OUT_OF_BOUNDS: "FELL OUT OF THE WORLD",
}


def fuel_color(frac: float) -> tuple[int, int, int]:
    return GOOD if frac > 0.5 else (WARN if frac > 0.25 else BAD)


class Hud:
    def __init__(self, pg) -> None:
        self.pg = pg
        self.font = pg.font.Font(None, 22)
        self.small = pg.font.Font(None, 18)
        self.big = pg.font.Font(None, 54)
        self.huge = pg.font.Font(None, 84)

    def _text(self, surf, text, pos, color=TEXT, font=None, center=False) -> None:
        img = (font or self.font).render(text, True, color)
        rect = img.get_rect()
        if center:
            rect.center = pos
        else:
            rect.topleft = pos
        surf.blit(img, rect)

    # ---- game HUD -------------------------------------------------------- #
    def draw(self, surf, world, up: bool, down: bool, air_s: float, note: str = "",
             time_scale: float = 1.0) -> None:
        pg = self.pg
        w, h = surf.get_size()
        s = world.state
        cap = world.config.fuel.capacity
        frac = max(0.0, min(s.fuel / cap, 1.0))
        speed = (s.vx**2 + s.vy**2) ** 0.5

        # distance, top centre
        self._text(surf, f"{s.distance:,.0f} m", (w / 2, 38), TEXT, self.big, center=True)
        style_txt = f"style {s.total_style:,.0f}"
        if s.pending_points > 0:
            style_txt += f"   (+{s.pending_points:.0f} pending)"
        self._text(surf, style_txt, (w / 2, 72), DIM, self.font, center=True)

        # fuel gauge, top left
        pg.draw.rect(surf, PANEL, (14, 14, 290, 58), border_radius=8)
        self._text(surf, "FUEL", (24, 20), DIM, self.small)
        pg.draw.rect(surf, KEY_OFF, (24, 40, 268, 20), border_radius=5)
        if frac > 0:
            pg.draw.rect(surf, fuel_color(frac), (24, 40, 268 * frac, 20), border_radius=5)
        self._text(surf, f"{s.fuel:4.0f}", (262, 20), TEXT, self.small)

        # speed + airtime, top right
        pg.draw.rect(surf, PANEL, (w - 214, 14, 200, 58), border_radius=8)
        self._text(surf, f"{speed * 3.6:4.0f} km/h", (w - 202, 20), TEXT, self.font)
        air_txt = f"air {air_s:4.1f} s" if air_s > 0 else "on the ground"
        self._text(surf, air_txt, (w - 202, 46), WARN if air_s > 0 else DIM, self.small)

        if abs(time_scale - 1.0) > 1e-9:
            self._text(surf, f"time x{time_scale:.2f}", (w - 202, 76), DIM, self.small)
        self._text(surf, "T tuning", (14, h - 26), DIM, self.small)

        # key indicators, bottom centre
        for i, (label, on) in enumerate((("UP  hood up", up), ("DOWN  hood down", down))):
            x = w / 2 - 160 + i * 168
            pg.draw.rect(surf, KEY_ON if on else KEY_OFF, (x, h - 56, 152, 38), border_radius=8)
            self._text(surf, label, (x + 76, h - 37), (20, 22, 30) if on else DIM, self.font,
                       center=True)

        if s.done:
            self._game_over(surf, world, note)

    def _game_over(self, surf, world, note: str = "") -> None:
        pg = self.pg
        w, h = surf.get_size()
        s = world.state
        veil = pg.Surface((w, h), pg.SRCALPHA)
        veil.fill((8, 10, 18, 150))
        surf.blit(veil, (0, 0))
        top = h * 0.17  # kept above the car, which sits low on the screen
        title = END_TEXT.get(s.end_reason, "GAME OVER")
        self._text(surf, title, (w / 2, top), BAD, self.huge, center=True)
        if world.death_zone:
            self._text(surf, f"{world.death_zone} hit the ground", (w / 2, top + 46), TEXT,
                       self.font, center=True)
        if note:
            self._text(surf, note, (w / 2, top + 70), DIM, self.font, center=True)
        self._text(surf, f"{s.distance:,.0f} m   |   {s.time:,.1f} s", (w / 2, top + 112), TEXT,
                   self.big, center=True)
        sc = world.score
        summary = (f"style {sc.total_style:,.0f}   jumps {sc.jumps}   tricks {sc.tricks_landed}"
                   f"   best landing {sc.best_grade}   longest air {sc.longest_air:.1f} s")
        self._text(surf, summary, (w / 2, top + 152), TEXT, self.font, center=True)
        self._text(surf, "R  next seed      Backspace  retry      Esc  quit",
                   (w / 2, top + 186), DIM, self.font, center=True)

    # ---- debug panel ----------------------------------------------------- #
    def draw_debug(self, surf, world, action_name: str, fixed_hz: float) -> None:
        pg = self.pg
        w, h = surf.get_size()
        s = world.state
        x0, y0, pw = w - 300, 90, 286
        pg.draw.rect(surf, PANEL, (x0, y0, pw, 338), border_radius=8)
        self._text(surf, "debug (Tab)", (x0 + 12, y0 + 8), DIM, self.small)

        def bar(y, label, value, vmax, color):
            self._text(surf, label, (x0 + 12, y), DIM, self.small)
            pg.draw.rect(surf, KEY_OFF, (x0 + 110, y + 2, 160, 12), border_radius=3)
            frac = max(0.0, min(abs(value) / vmax, 1.0))
            pg.draw.rect(surf, color, (x0 + 110, y + 2, 160 * frac, 12), border_radius=3)

        bar(y0 + 30, "tilt up", s.tilt_up, 1.0, KEY_ON)
        bar(y0 + 50, "tilt down", s.tilt_down, 1.35, BAD)
        bar(y0 + 70, "spin rad/s", s.omega, 20.0, WARN)
        rows = [
            f"seed {world.seed}   step {s.step}   {fixed_hz:.0f} Hz",
            f"action {action_name}",
            f"angle {s.angle * 57.2958 % 360:6.1f} deg",
            f"omega {s.omega:+6.2f} rad/s",
            f"wheels front {int(s.front_contact)}   rear {int(s.rear_contact)}",
            f"v ({s.vx:+5.1f}, {s.vy:+5.1f}) m/s",
            f"ground h {world.terrain.height(s.x):6.1f} m   slope "
            f"{world.terrain.slope(s.x) * 57.2958:+5.1f}",
            f"difficulty {float(world.terrain.difficulty(s.x)):.2f}",
            f"air {s.air_time:4.2f} s   rot {s.rot_acc * 57.2958:+7.0f} deg",
            f"inverted {s.inverted_s:3.1f} s   handsfree {int(s.handsfree)}",
        ]
        for n, row in enumerate(rows):
            self._text(surf, row, (x0 + 12, y0 + 96 + 22 * n), TEXT, self.small)


@dataclass
class _Popup:
    text: str
    color: tuple[int, int, int]
    life: float
    age: float = 0.0
    big: bool = False
    sub: str = ""


class Popups:
    """Live trick feedback: a running list for the current jump, toasts, a landing summary.

    Wall-clock timing lives here (viewer only); the events themselves come from the sim.
    """

    TOAST_S = 1.6
    LANDING_S = 2.6

    def __init__(self, hud: Hud) -> None:
        self.hud = hud
        self.reset()

    def reset(self) -> None:
        self.live: list[tuple[str, float, str]] = []  # (name, points, detail) this jump
        self.hang = 0.0  # hang-time points so far this jump (set by the app each frame)
        self.toasts: list[_Popup] = []
        self.landing: _Popup | None = None

    def feed(self, events) -> None:
        for ev in events:
            if isinstance(ev, JumpStarted):
                self.live.clear()
            elif isinstance(ev, TrickPerformed):
                if ev.name == "double_flip":  # a double replaces the single flip it extends
                    for i in range(len(self.live) - 1, -1, -1):
                        if self.live[i][0] in ("frontflip", "backflip", "double_flip"):
                            del self.live[i]
                            break
                self.live.append((ev.name, ev.points, ev.detail))
                label = TRICK_LABELS.get(ev.name, ev.name)
                extra = f" {ev.detail}" if ev.name == "double_flip" and ev.detail else ""
                self.toasts.append(_Popup(f"{label}{extra}  +{ev.points:.0f}",
                                          TRICK_COLORS.get(ev.name, TEXT), self.TOAST_S))
            elif isinstance(ev, TrickCancelled):
                self.live = [t for t in self.live if t[0] != ev.name]
            elif isinstance(ev, JumpEnded):
                self._landing(ev.result)
                self.live.clear()

    def _landing(self, r) -> None:
        if r.landing is None:
            lost = f"lost {r.base_points:.0f} pts" if r.base_points else ""
            self.landing = _Popup("CRASH", GRADE_COLORS["CRASH"], self.LANDING_S, big=True,
                                  sub=lost)
            return
        sub = (f"{r.base_points:.0f} x{r.landing.multiplier:g} landing x{r.air_factor:.2f} air"
               f" = {r.style:.0f} style")
        if r.fuel_gain > 0:
            sub += f"   +{r.fuel_gain:.1f} FUEL"
        self.landing = _Popup(r.grade, GRADE_COLORS[r.grade], self.LANDING_S, big=True, sub=sub)

    def update(self, dt: float) -> None:
        for p in self.toasts:
            p.age += dt
        self.toasts = [p for p in self.toasts if p.age < p.life][-6:]
        if self.landing is not None:
            self.landing.age += dt
            if self.landing.age >= self.landing.life:
                self.landing = None

    def draw(self, surf) -> None:
        pg, hud = self.hud.pg, self.hud
        w, h = surf.get_size()
        # running list for the jump in progress
        if self.live or self.hang > 0:
            x0, y0 = 14, 84
            rows = [(TRICK_LABELS.get(n, n), p, TRICK_COLORS.get(n, TEXT)) for n, p, _ in self.live]
            if self.hang > 0:  # the pay for hang time itself, growing as the seconds tick by
                rows.insert(0, ("hang time", self.hang, (150, 190, 255)))
            pg.draw.rect(surf, PANEL, (x0, y0, 290, 30 + 22 * len(rows) + 24), border_radius=8)
            hud._text(surf, "THIS JUMP", (x0 + 10, y0 + 8), DIM, hud.small)
            total = 0.0
            for n, (label, pts, color) in enumerate(rows):
                total += pts
                hud._text(surf, label, (x0 + 10, y0 + 30 + 22 * n), color)
                hud._text(surf, f"+{pts:.0f}", (x0 + 238, y0 + 30 + 22 * n), TEXT, hud.small)
            hud._text(surf, f"{total:.0f} base pts (banked on landing)",
                      (x0 + 10, y0 + 32 + 22 * len(rows)), DIM, hud.small)
        # toasts rise and fade near the centre
        for i, p in enumerate(reversed(self.toasts)):
            t = p.age / p.life
            img = hud.big.render(p.text, True, p.color)
            img.set_alpha(int(255 * (1.0 - t**2)))
            rect = img.get_rect(center=(w / 2, h * 0.20 + 44 * i - 30 * t))
            surf.blit(img, rect)
        # landing summary
        if self.landing is not None:
            p = self.landing
            t = p.age / p.life
            scale = 1.0 + 0.4 * max(0.0, 1.0 - p.age / 0.25)  # pop in
            img = hud.huge.render(p.text, True, p.color)
            if scale != 1.0:
                img = pg.transform.rotozoom(img, 0, scale)
            img.set_alpha(int(255 * min(1.0, (1.0 - t) * 3.0)))
            surf.blit(img, img.get_rect(center=(w / 2, h * 0.38)))
            if p.sub:
                sub = hud.font.render(p.sub, True, TEXT)
                sub.set_alpha(int(255 * min(1.0, (1.0 - t) * 3.0)))
                surf.blit(sub, sub.get_rect(center=(w / 2, h * 0.38 + 52)))
