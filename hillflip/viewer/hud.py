"""Game HUD and debug panel (M3). Reads sim state only."""

from __future__ import annotations

from hillflip.sim.state import EndReason

TEXT = (228, 232, 242)
DIM = (130, 140, 160)
PANEL = (10, 13, 22)
GOOD, WARN, BAD = (95, 205, 120), (240, 195, 70), (240, 80, 70)
KEY_ON = (255, 190, 60)
KEY_OFF = (48, 54, 74)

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
    def draw(self, surf, world, up: bool, down: bool, air_s: float) -> None:
        pg = self.pg
        w, h = surf.get_size()
        s = world.state
        cap = world.config.fuel.capacity
        frac = max(0.0, min(s.fuel / cap, 1.0))
        speed = (s.vx**2 + s.vy**2) ** 0.5

        # distance, top centre
        self._text(surf, f"{s.distance:,.0f} m", (w / 2, 38), TEXT, self.big, center=True)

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

        # key indicators, bottom centre
        for i, (label, on) in enumerate((("UP  hood up", up), ("DOWN  hood down", down))):
            x = w / 2 - 160 + i * 168
            pg.draw.rect(surf, KEY_ON if on else KEY_OFF, (x, h - 56, 152, 38), border_radius=8)
            self._text(surf, label, (x + 76, h - 37), (20, 22, 30) if on else DIM, self.font,
                       center=True)

        if s.done:
            self._game_over(surf, world)

    def _game_over(self, surf, world) -> None:
        pg = self.pg
        w, h = surf.get_size()
        s = world.state
        veil = pg.Surface((w, h), pg.SRCALPHA)
        veil.fill((8, 10, 18, 150))
        surf.blit(veil, (0, 0))
        title = END_TEXT.get(s.end_reason, "GAME OVER")
        self._text(surf, title, (w / 2, h / 2 - 70), BAD, self.huge, center=True)
        if world.death_zone:
            self._text(surf, f"{world.death_zone} hit the ground", (w / 2, h / 2 - 22), TEXT,
                       self.font, center=True)
        self._text(surf, f"{s.distance:,.0f} m   |   {s.time:,.1f} s", (w / 2, h / 2 + 18), TEXT,
                   self.big, center=True)
        self._text(surf, "R  next seed      Backspace  retry      Esc  quit",
                   (w / 2, h / 2 + 70), DIM, self.font, center=True)

    # ---- debug panel ----------------------------------------------------- #
    def draw_debug(self, surf, world, action_name: str, fixed_hz: float) -> None:
        pg = self.pg
        w, h = surf.get_size()
        s = world.state
        x0, y0, pw = w - 300, 90, 286
        pg.draw.rect(surf, PANEL, (x0, y0, pw, 292), border_radius=8)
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
        ]
        for n, row in enumerate(rows):
            self._text(surf, row, (x0 + 12, y0 + 96 + 22 * n), TEXT, self.small)
