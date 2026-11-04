"""Real-time arcade viewer.

Left pane: the original environment (press B to show the agent's belief
instead). Right pane: the true, modified environment, with cells that differ
from the original highlighted. Both panes show the agent and its planned path.

Controls:
    SPACE       pause / resume
    RIGHT / .   single step (while paused)
    UP / =      faster
    DOWN / -    slower
    B           toggle left pane: original / agent belief
    R           reset
    click       toggle a wall in the modified environment
    ESC         quit
"""

from __future__ import annotations

from collections.abc import Callable

import arcade
import numpy as np
from PIL import Image

from .agent import Agent, front_rect
from .environment import Cell, Environment
from .simulation import Simulation

SPEEDS = [1, 2, 5, 10, 20, 30, 60, 120, 240, 480]
MAX_STEPS_PER_FRAME = 50

MARGIN = 20
TITLE_H = 26
LINE_H = 20
BG = (32, 34, 40)
TEXT = (230, 230, 230)
MUTED = (150, 155, 165)
OK = (90, 200, 120)
BAD = (235, 85, 85)
ADDED_WALL = (150, 30, 30)
REMOVED_WALL = (255, 190, 190)
AGENT_COLOR = (40, 110, 255)
PATH_COLOR = (255, 150, 0)
SENSOR_COLOR = (255, 220, 0)


class SimulationViewer(arcade.Window):
    def __init__(
        self,
        make_simulation: Callable[[], Simulation],
        cell_size: int | None = None,
        start_paused: bool = True,
        title: str = "Toy tracking",
    ):
        self.make_simulation = make_simulation
        self.sim = make_simulation()
        env = self.sim.original
        self.cell = cell_size or max(2, min(640 // env.width, 560 // env.height))
        self.pane_w = env.width * self.cell
        self.pane_h = env.height * self.cell

        n_lines = 4 + len(self.sim.agents) * (1 + len(self.sim.tracker.assumptions))
        self.hud_h = n_lines * LINE_H + MARGIN
        width = max(900, 2 * self.pane_w + 3 * MARGIN)
        height = self.hud_h + self.pane_h + TITLE_H + 2 * MARGIN
        super().__init__(width, height, title)
        self.background_color = BG

        gap = (width - 2 * self.pane_w) / 3
        self.pane_left = [gap, 2 * gap + self.pane_w]
        self.pane_bottom = self.hud_h + MARGIN

        self.paused = start_paused
        self.speed_idx = SPEEDS.index(10)
        self.show_belief = False
        self._acc = 0.0
        self._textures: dict[str, tuple[tuple, arcade.Texture]] = {}
        self._texts: dict[str, arcade.Text] = {}

    # ----------------------------------------------------------------- update
    @property
    def ticks_per_second(self) -> int:
        return SPEEDS[self.speed_idx]

    def on_update(self, delta_time: float) -> None:
        if self.paused or self.sim.done:
            self._acc = 0.0
            return
        self._acc += delta_time
        interval = 1.0 / self.ticks_per_second
        steps = 0
        while self._acc >= interval and steps < MAX_STEPS_PER_FRAME:
            self._acc -= interval
            steps += 1
            if not self.sim.step():
                break
        if steps == MAX_STEPS_PER_FRAME:
            self._acc = 0.0

    def reset(self) -> None:
        self.sim = self.make_simulation()
        self._acc = 0.0

    # ------------------------------------------------------------------ input
    def on_key_press(self, symbol: int, modifiers: int) -> None:
        k = arcade.key
        if symbol == k.SPACE:
            self.paused = not self.paused
        elif symbol in (k.RIGHT, k.PERIOD) and self.paused:
            self.sim.step()
        elif symbol in (k.UP, k.EQUAL, k.PLUS, k.NUM_ADD):
            self.speed_idx = min(self.speed_idx + 1, len(SPEEDS) - 1)
        elif symbol in (k.DOWN, k.MINUS, k.NUM_SUBTRACT):
            self.speed_idx = max(self.speed_idx - 1, 0)
        elif symbol == k.B:
            self.show_belief = not self.show_belief
        elif symbol == k.R:
            self.reset()
        elif symbol == k.ESCAPE:
            self.close()

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> None:
        cell = self._screen_to_cell(1, x, y)
        if cell is None:
            return
        cx, cy = cell
        env = self.sim.environment
        if env.get(cx, cy) == Cell.GOAL:
            return
        for a in self.sim.agents:
            if a.pose.x <= cx < a.pose.x + a.size and a.pose.y <= cy < a.pose.y + a.size:
                return
        new = Cell.EMPTY if env.get(cx, cy) == Cell.WALL else Cell.WALL
        env.set(cx, cy, new)
        self.sim.change_log.append(
            f"tick {self.sim.tick}: user set ({cx}, {cy}) to {new.name.lower()}"
        )

    # ------------------------------------------------------------------- draw
    def on_draw(self) -> None:
        self.clear()
        sim = self.sim
        agent0 = sim.agents[0] if sim.agents else None
        left_env = sim.original
        left_title = "Original environment"
        if self.show_belief and getattr(agent0, "belief", None) is not None:
            left_env = agent0.belief
            left_title = f"{agent0.name} belief"

        self._draw_grid("left", 0, left_env, reference=None, spawns=True)
        self._draw_grid("right", 1, sim.environment, reference=sim.original, spawns=False)
        for pane, title in ((0, left_title), (1, "Modified environment (truth)")):
            self._label(
                f"title{pane}",
                title,
                self.pane_left[pane],
                self.pane_bottom + self.pane_h + 8,
                TEXT,
                13,
            )
            for agent in sim.agents:
                self._draw_agent(pane, agent, sensor=pane == 1)
        self._draw_hud()

    def _draw_grid(
        self,
        key: str,
        pane: int,
        env: Environment,
        reference: Environment | None,
        spawns: bool,
    ) -> None:
        state = (id(env), env.version, None if reference is None else reference.version)
        cached = self._textures.get(key)
        if cached is None or cached[0] != state:
            texture = arcade.Texture(
                _render(env, reference, spawns), hash=f"{key}-{id(env)}-{env.version}-{state[2]}"
            )
            if cached is not None:
                try:
                    self.ctx.default_atlas.remove(cached[1])
                except Exception:
                    pass
            self._textures[key] = (state, texture)
            cached = self._textures[key]
        rect = arcade.LBWH(self.pane_left[pane], self.pane_bottom, self.pane_w, self.pane_h)
        arcade.draw_texture_rect(cached[1], rect, pixelated=True)
        arcade.draw_lrbt_rectangle_outline(
            rect.left, rect.right, rect.bottom, rect.top, MUTED, 1
        )

    def _draw_agent(self, pane: int, agent: Agent, sensor: bool) -> None:
        path = agent.planned_path
        if path:
            half = agent.size / 2
            points = [self._to_screen(pane, agent.pose.x + half, agent.pose.y + half)]
            points += [self._to_screen(pane, p.x + half, p.y + half) for p in path]
            arcade.draw_line_strip(points, PATH_COLOR, max(1, self.cell / 4))

        if sensor and agent.active and getattr(agent, "sensor_range", 0) > 0:
            fx, fy, fw, fh = front_rect(agent.pose, agent.size, agent.sensor_range)
            l, t = self._to_screen(pane, fx, fy)
            r, b = self._to_screen(pane, fx + fw, fy + fh)
            arcade.draw_lrbt_rectangle_outline(l, r, b, t, SENSOR_COLOR, 1)

        x, y = agent.pose.x, agent.pose.y
        l, t = self._to_screen(pane, x, y)
        r, b = self._to_screen(pane, x + agent.size, y + agent.size)
        arcade.draw_lrbt_rectangle_filled(l, r, b, t, AGENT_COLOR)
        arcade.draw_lrbt_rectangle_outline(l, r, b, t, (255, 255, 255), 1)

        # Heading arrow from the body centre to its front edge.
        cx, cy = (l + r) / 2, (b + t) / 2
        hw = (r - l) / 2
        dx, dy = agent.pose.heading.delta
        dy = -dy  # screen y grows upwards
        tip = (cx + dx * hw, cy + dy * hw)
        base = (cx + dx * hw * 0.1, cy + dy * hw * 0.1)
        px, py = -dy * hw * 0.5, dx * hw * 0.5
        arcade.draw_triangle_filled(
            tip[0], tip[1], base[0] + px, base[1] + py, base[0] - px, base[1] - py,
            (255, 255, 255),
        )

    def _draw_hud(self) -> None:
        sim = self.sim
        x = MARGIN
        y = self.hud_h - LINE_H
        state = "DONE" if sim.done else ("PAUSED" if self.paused else "RUNNING")
        self._label(
            "status",
            f"tick {sim.tick}    speed {self.ticks_per_second} ticks/s    {state}",
            x, y, TEXT, 13,
        )
        y -= LINE_H
        self._label(
            "help",
            "SPACE pause   RIGHT step   UP/DOWN speed   B belief   R reset   "
            "click: toggle wall   ESC quit",
            x, y, MUTED, 10,
        )
        y -= LINE_H
        last_change = sim.change_log[-1] if sim.change_log else "none"
        self._label("changes", f"last change: {last_change}", x, y, MUTED, 10)

        bar_x, bar_w = x + 260, 160
        for agent in sim.agents:
            y -= LINE_H
            cfg = agent.power_config
            s = agent.stats
            self._label(
                f"agent-{agent.name}",
                f"{agent.name}: {agent.status.value}   power {agent.power:.1f}/"
                f"{cfg.capacity:g}   moves {s.moves}  turns {s.turns}  "
                f"bumps {s.bumps}  replans {s.replans}",
                x, y, TEXT, 11,
            )
            history = sim.tracker.history.get(agent.name, {})
            for a in sim.tracker.assumptions:
                y -= LINE_H
                h = history.get(a.name)
                value = h.latest if h and h.latest is not None else 1.0
                broken = value < a.threshold
                color = BAD if broken else OK
                suffix = (
                    f"first broken at tick {h.first_broken_tick}"
                    if h and h.first_broken_tick is not None
                    else ""
                )
                self._label(f"a-{agent.name}-{a.name}", f"  {a.name}", x, y, TEXT, 10)
                arcade.draw_lrbt_rectangle_filled(bar_x, bar_x + bar_w, y - 2, y + 10, (60, 63, 72))
                arcade.draw_lrbt_rectangle_filled(bar_x, bar_x + bar_w * value, y - 2, y + 10, color)
                threshold_x = bar_x + bar_w * a.threshold
                arcade.draw_line(threshold_x, y - 4, threshold_x, y + 12, TEXT, 1)
                self._label(
                    f"v-{agent.name}-{a.name}",
                    f"{value:.2f}  {suffix}",
                    bar_x + bar_w + 10, y, BAD if suffix else MUTED, 10,
                )

    # ---------------------------------------------------------------- helpers
    def _label(self, key: str, text: str, x: float, y: float, color, size: int) -> None:
        t = self._texts.get(key)
        if t is None:
            t = self._texts[key] = arcade.Text(text, x, y, color, size)
        else:
            t.text, t.x, t.y, t.color = text, x, y, color
        t.draw()

    def _to_screen(self, pane: int, gx: float, gy: float) -> tuple[float, float]:
        """Grid coordinates (cell corners, y down) to screen coordinates."""
        return (
            self.pane_left[pane] + gx * self.cell,
            self.pane_bottom + self.pane_h - gy * self.cell,
        )

    def _screen_to_cell(self, pane: int, x: float, y: float) -> tuple[int, int] | None:
        gx = int((x - self.pane_left[pane]) // self.cell)
        gy = int((self.pane_bottom + self.pane_h - y) // self.cell)
        if self.sim.environment.in_bounds(gx, gy) and x >= self.pane_left[pane]:
            return gx, gy
        return None


def _render(env: Environment, reference: Environment | None, spawns: bool) -> Image.Image:
    rgb = np.array(env.to_image(include_spawns=spawns))
    if reference is not None and reference.grid.shape == env.grid.shape:
        rgb[(env.grid == Cell.WALL) & (reference.grid != Cell.WALL)] = ADDED_WALL
        rgb[(env.grid != Cell.WALL) & (reference.grid == Cell.WALL)] = REMOVED_WALL
    return Image.fromarray(rgb, "RGB").convert("RGBA")


def run_viewer(make_simulation: Callable[[], Simulation], **kwargs) -> None:
    SimulationViewer(make_simulation, **kwargs)
    arcade.run()
