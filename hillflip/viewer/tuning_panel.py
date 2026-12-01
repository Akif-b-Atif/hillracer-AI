"""Live tuning panel (M4.1): change the settings that shape difficulty while you play.

Keys (while the panel is open):  [ ]  select    - =  change (Shift = 5x)    0  reset selected
                                 Shift+0  reset all    Enter  restart with pending terrain
                                 K  save your changes to tuned.yaml
Mouse: click a row to select it, click or drag its slider, wheel over a row to change it.

Which settings apply when is decided by ``hillflip.sim.tuning``: *live* ones act on the very next
step, *next run* (terrain) ones wait for a restart, *view* ones never touch the simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

from hillflip.sim.tuning import LIVE, NEXT_RUN, SETTINGS, get_value

from .hud import BAD, DIM, KEY_OFF, KEY_ON, PANEL, TEXT, WARN

ROW_H = 18
HEAD_H = 17
TITLE_H = 28
FOOT_H = 62
PANEL_W = 372
TRACK = (170, 98)  # slider x offset and width inside the panel
MODE_COLORS = {LIVE: TEXT, NEXT_RUN: (190, 160, 255), "view": (110, 215, 225)}


@dataclass
class _Row:
    index: int | None  # index into SETTINGS, or None for a group header
    y: int
    label: str


class TuningPanel:
    def __init__(self, app) -> None:
        self.app = app
        self.visible = False
        self.sel = 0
        self._dragging = False
        self._rows: list[_Row] = []
        self._x0 = self._y0 = 0
        self._first = 0

    # ---- value helpers --------------------------------------------------- #
    def value(self, i: int) -> float:
        return get_value(self.app.config, SETTINGS[i].path)

    def adjust(self, i: int, steps: float) -> float:
        s = SETTINGS[i]
        return self.app.set_setting(s.path, self.value(i) + steps * s.step)

    def set_fraction(self, i: int, frac: float) -> float:
        s = SETTINGS[i]
        return self.app.set_setting(s.path, s.lo + min(max(frac, 0.0), 1.0) * (s.hi - s.lo))

    def reset(self, i: int) -> None:
        self.app.set_setting(SETTINGS[i].path, get_value(self.app.defaults, SETTINGS[i].path))

    def reset_all(self) -> None:
        for i in range(len(SETTINGS)):
            self.reset(i)

    # ---- layout ---------------------------------------------------------- #
    def layout(self, size: tuple[int, int]) -> None:
        """Work out which rows fit and where; also used for mouse hit-testing."""
        w, h = size
        self._x0, self._y0 = w - PANEL_W - 14, 84
        room = h - self._y0 - TITLE_H - FOOT_H - 8
        entries: list[tuple[int | None, str]] = []
        group = None
        for i, s in enumerate(SETTINGS):
            if s.group != group:
                group = s.group
                entries.append((None, group))
            entries.append((i, s.label))
        # scroll so the selected row is always visible
        heights = [HEAD_H if i is None else ROW_H for i, _ in entries]
        sel_pos = next(n for n, (i, _) in enumerate(entries) if i == self.sel)
        first = min(self._first, sel_pos)
        while first < sel_pos and sum(heights[first:sel_pos + 1]) > room:
            first += 1
        self._first = first
        self._rows, y = [], self._y0 + TITLE_H
        for n in range(first, len(entries)):
            if y + heights[n] > self._y0 + TITLE_H + room:
                break
            self._rows.append(_Row(entries[n][0], y, entries[n][1]))
            y += heights[n]

    def _row_at(self, pos) -> _Row | None:
        x, y = pos
        if not (self._x0 <= x <= self._x0 + PANEL_W):
            return None
        for r in self._rows:
            if r.index is not None and r.y <= y < r.y + ROW_H:
                return r
        return None

    def contains(self, pos) -> bool:
        x, y = pos
        return self.visible and self._x0 <= x <= self._x0 + PANEL_W and y >= self._y0

    # ---- input ----------------------------------------------------------- #
    def handle_event(self, ev, size: tuple[int, int]) -> bool:
        """Returns True when the event was used (so the game should ignore it)."""
        pg = self.app.pg
        if ev.type == pg.KEYDOWN and ev.key == pg.K_t:
            self.visible = not self.visible
            return True
        if not self.visible:
            return False
        self.layout(size)
        if ev.type == pg.KEYDOWN:
            shift = bool(ev.mod & pg.KMOD_SHIFT)
            if ev.key == pg.K_LEFTBRACKET:
                self.sel = (self.sel - 1) % len(SETTINGS)
            elif ev.key == pg.K_RIGHTBRACKET:
                self.sel = (self.sel + 1) % len(SETTINGS)
            elif ev.key in (pg.K_MINUS, pg.K_KP_MINUS):
                self.adjust(self.sel, -5 if shift else -1)
            elif ev.key in (pg.K_EQUALS, pg.K_PLUS, pg.K_KP_PLUS):
                self.adjust(self.sel, 5 if shift else 1)
            elif ev.key == pg.K_0:
                self.reset_all() if shift else self.reset(self.sel)
            elif ev.key in (pg.K_RETURN, pg.K_KP_ENTER):
                self.app.retry()
            elif ev.key == pg.K_k:
                self.app.save_tuning()
            else:
                return False
            self.layout(size)  # the selection may have moved: keep it on screen
            return True
        if ev.type == pg.MOUSEBUTTONDOWN and ev.button == 1:
            row = self._row_at(ev.pos)
            if row is None:
                return self.contains(ev.pos)
            self.sel = row.index
            self._dragging = True
            self._drag_to(row, ev.pos[0])
            return True
        if ev.type == pg.MOUSEMOTION and self._dragging:
            row = next((r for r in self._rows if r.index == self.sel), None)
            if row is not None:
                self._drag_to(row, ev.pos[0])
            return True
        if ev.type == pg.MOUSEBUTTONUP and ev.button == 1:
            was, self._dragging = self._dragging, False
            return was
        if ev.type == pg.MOUSEWHEEL:
            row = self._row_at(pg.mouse.get_pos())
            if row is None:
                return False
            self.sel = row.index
            self.adjust(row.index, ev.y)
            return True
        return False

    def _drag_to(self, row: _Row, x: int) -> None:
        left = self._x0 + TRACK[0]
        if left - 6 <= x <= left + TRACK[1] + 6:
            self.set_fraction(row.index, (x - left) / TRACK[1])

    # ---- drawing --------------------------------------------------------- #
    def draw(self, surf, hud) -> None:
        if not self.visible:
            return
        pg = hud.pg
        self.layout(surf.get_size())
        h = surf.get_height()
        x0, y0 = self._x0, self._y0
        pg.draw.rect(surf, PANEL, (x0, y0, PANEL_W, h - y0 - 8), border_radius=8)
        hud._text(surf, "tuning (T)", (x0 + 12, y0 + 8), DIM, hud.small)
        hud._text(surf, "live now  |", (x0 + 120, y0 + 8), MODE_COLORS[LIVE], hud.small)
        hud._text(surf, "next run  |", (x0 + 200, y0 + 8), MODE_COLORS[NEXT_RUN], hud.small)
        hud._text(surf, "view", (x0 + 282, y0 + 8), MODE_COLORS["view"], hud.small)
        for r in self._rows:
            if r.index is None:
                hud._text(surf, r.label.upper(), (x0 + 12, r.y + 6), DIM, hud.small)
                continue
            s = SETTINGS[r.index]
            value = self.value(r.index)
            if r.index == self.sel:
                pg.draw.rect(surf, (30, 36, 56), (x0 + 4, r.y, PANEL_W - 8, ROW_H), border_radius=4)
            hud._text(surf, s.label, (x0 + 12, r.y + 2), MODE_COLORS[s.mode], hud.small)
            tx, tw = x0 + TRACK[0], TRACK[1]
            pg.draw.rect(surf, KEY_OFF, (tx, r.y + 7, tw, 5), border_radius=2)
            frac = (value - s.lo) / (s.hi - s.lo)
            default = get_value(self.app.defaults, s.path)
            changed = abs(value - default) > 1e-9
            dfrac = (default - s.lo) / (s.hi - s.lo)
            pg.draw.rect(surf, DIM, (tx + tw * dfrac - 1, r.y + 4, 2, 11))  # where the default is
            pg.draw.circle(surf, KEY_ON if changed else TEXT, (tx + tw * frac, r.y + 9), 5)
            pending = s.mode == NEXT_RUN and abs(
                value - get_value(self.app.world.config, s.path)) > 1e-9
            txt = f"{value:.{s.decimals}f}" + ("*" if pending else "")
            hud._text(surf, txt, (tx + tw + 14, r.y + 2), WARN if pending else
                      (KEY_ON if changed else TEXT), hud.small)
        # footer: the selected setting's hint, pending state, last notice
        fy = h - FOOT_H - 8 + 4
        sel = SETTINGS[self.sel]
        hud._text(surf, sel.hint or sel.label, (x0 + 12, fy), DIM, hud.small)
        if self.app.pending_restart:
            hud._text(surf, "* applies on the next run: Enter restarts now", (x0 + 12, fy + 18),
                      WARN, hud.small)
        if self.app.notice_text:
            hud._text(surf, self.app.notice_text, (x0 + 12, fy + 36), BAD
                      if self.app.notice_bad else TEXT, hud.small)
        hud._text(surf, "[ ] select  - = change  0 reset  K save", (x0 + 12, fy + 50), DIM,
                  hud.small)
