"""Real-time arcade viewer.

Left pane: what the agent believes the environment is; cells it has never
observed are dark purple (press B to show the original map instead). Right
pane: the true, modified environment, with cells that differ from the
original highlighted (moving walls are blue; walls that moved, even ones
that have since stopped, are not counted as changes). Both panes show the
agent, its planned path, the direction it is looking (yellow edge) and what
it saw this tick. The window
can be resized, and the panes scale to fill it.

Controls:
    SPACE       pause / resume
    RIGHT / .   single step (while paused)
    UP / =      faster
    DOWN / -    slower
    B           toggle left pane: agent belief / original map
    R           reset (with the current settings)
    S           open / close the settings window
    F           toggle fullscreen
    drag        paint walls in the modified environment; starting on a
                wall erases instead
    ESC         quit
"""

from __future__ import annotations

import itertools
import sys
import time
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess

import arcade
import numpy as np
from PIL import Image

from .agent import Agent, Heading
from .assumptions import Assumption, Progress, checker_description
from .editing import WallBrush
from .environment import PALETTE, Cell, Environment
from .scenarios import ScenarioConfig, build_simulation
from .settings import command_line, error_field, form_values, parse_form, with_changes
from .simulation import Simulation

SPEEDS = [1, 2, 5, 10, 20, 30, 60, 120, 240, 480]
MAX_STEPS_PER_FRAME = 50

MARGIN = 20
MIN_WIDTH = 960
MIN_PANE_HEIGHT = 120
# The default cell size: as large as fits this share of the screen, up to MAX_DEFAULT_CELL.
SCREEN_SHARE = 0.85
MAX_DEFAULT_CELL = 13
TITLE_H = 26
LINE_H = 20
BG = (32, 34, 40)
TEXT = (230, 230, 230)
MUTED = (150, 155, 165)
OK = (90, 200, 120)
BAD = (235, 85, 85)
NOTICE = (255, 200, 90)
# How long a notice (such as why the settings window didn't open) shows.
NOTICE_SECONDS = 12.0
PROGRESS = (90, 150, 230)
# Room for a checker name before its bar, at least: a column is widened to
# fit its longest name (see SimulationViewer._name_width).
CHECKER_NAME_W = 220
# Where a checker's name starts in its column, and the gap after the longest.
CHECKER_NAME_X = 20
CHECKER_NAME_GAP = 12
TOOLTIP_BG = (20, 21, 26)
TOOLTIP_BORDER = (110, 115, 128)
TOOLTIP_MAX_W = 360
TOOLTIP_PAD = 6
ADDED_WALL = (150, 30, 30)
REMOVED_WALL = (255, 190, 190)
MOVING_WALL = (70, 100, 170)
AGENT_COLOR = (40, 110, 255)
PATH_COLOR = (255, 150, 0)
SENSOR_COLOR = (255, 220, 0)
FOV_COLOR = (255, 220, 0, 90)
# Seen cells in the belief pane fade this far towards the unknown colour as
# they go stale, so they stay distinguishable from cells never seen.
MAX_STALE_FADE = 0.7


class SimulationViewer(arcade.Window):
    def __init__(
        self,
        config: ScenarioConfig,
        seed: int | None = 0,
        cell_size: int | None = None,
        start_paused: bool = True,
        title: str = "Toy tracking",
        settings: bool = False,
    ):
        # The settings and seed the next restart uses; the settings window
        # changes them.
        self.scenario = config
        self.seed = seed
        self.sim = self._build()
        env = self.sim.original

        n_lines = 4 + len(self.sim.agents) * (1 + self._tracker_lines())
        self.hud_h = n_lines * LINE_H + MARGIN
        # Window height used by everything except the panes.
        self.chrome_h = self.hud_h + TITLE_H + 2 * MARGIN

        cell = cell_size or self._default_cell()
        width = max(MIN_WIDTH, round(2 * env.width * cell + 3 * MARGIN))
        height = round(env.height * cell + self.chrome_h)
        super().__init__(width, height, title, resizable=True)
        self.set_minimum_size(MIN_WIDTH, self.chrome_h + MIN_PANE_HEIGHT)
        self.background_color = BG
        self._layout(width, height)

        self.paused = start_paused
        self.speed_idx = SPEEDS.index(10)
        self.show_belief = True
        self._acc = 0.0
        self._textures: dict[str, tuple[tuple, arcade.Texture]] = {}
        # Per agent: the observation drawn and its texture.
        self._view_textures: dict[str, tuple[tuple, arcade.Texture]] = {}
        self._texture_ids = itertools.count()
        self._texts: dict[str, arcade.Text] = {}
        self._brush: WallBrush | None = None
        self._settings: tuple[BaseProcess, Connection] | None = None
        # The settings last sent to the settings window, to notice changes
        # made some other way (such as sim.schedule_config).
        self._sent_config: ScenarioConfig | None = None
        self._notice: tuple[list[str], float] | None = None
        # The mouse position (None when it's outside the window), the
        # checker bars drawn this frame as (left, bottom, right, top,
        # checker), and the tooltip showing: (sim, checker, tick, text).
        self._mouse: tuple[float, float] | None = None
        self._bar_spots: list[tuple[float, float, float, float, Assumption | Progress]] = []
        self._tooltip: tuple[Simulation, Assumption | Progress, int, str | None] | None = None
        self._tooltip_text: arcade.Text | None = None
        # Checker name column widths, keyed by the names in the column.
        self._name_widths: dict[tuple[str, ...], float] = {}
        if settings:
            self.toggle_settings()

    # ----------------------------------------------------------------- layout
    def _default_cell(self) -> float:
        """The largest cell size, up to MAX_DEFAULT_CELL, at which the window
        fits in SCREEN_SHARE of the screen."""
        try:
            screen_w, screen_h = arcade.get_display_size()
        except Exception:
            screen_w, screen_h = 1280, 800
        env = self.sim.original
        fit_w = (screen_w * SCREEN_SHARE - 3 * MARGIN) / (2 * env.width)
        fit_h = (screen_h * SCREEN_SHARE - self.chrome_h) / env.height
        return max(1.0, min(MAX_DEFAULT_CELL, fit_w, fit_h))

    def _layout(self, width: float, height: float) -> None:
        """Scale the panes to the largest size that fits the window, keeping
        cells square, and centre them in the space above the HUD."""
        env = self.sim.original
        avail_w = (width - 3 * MARGIN) / 2
        avail_h = height - self.chrome_h
        self.cell = max(0.1, min(avail_w / env.width, avail_h / env.height))
        self.pane_w = env.width * self.cell
        self.pane_h = env.height * self.cell
        gap = (width - 2 * self.pane_w) / 3
        self.pane_left = [gap, 2 * gap + self.pane_w]
        self.pane_bottom = self.hud_h + MARGIN + max(0.0, avail_h - self.pane_h) / 2

    def on_resize(self, width: int, height: int) -> None:
        self._layout(width, height)

    # ----------------------------------------------------------------- update
    @property
    def ticks_per_second(self) -> int:
        return SPEEDS[self.speed_idx]

    def on_update(self, delta_time: float) -> None:
        self._poll_settings()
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
        if self._settings is not None and self.sim.config is not self._sent_config:
            self._send_settings(self._config_change_status())

    def _config_change_status(self) -> str:
        if not self.sim.config_changes:
            return ""
        tick, changes = self.sim.config_changes[-1]
        listed = ", ".join(f"{k} = {v}" for k, v in changes.items())
        return f"Settings changed at tick {tick}: {listed}"

    def notify(self, text: str, short: str | None = None) -> None:
        """Show a message in the viewer for a while, or ``short`` if it doesn't
        fit, and print it in the terminal."""
        print(text, file=sys.stderr)
        versions = [text] if short is None else [text, short]
        self._notice = (versions, time.monotonic() + NOTICE_SECONDS)

    def _build(self) -> Simulation:
        return build_simulation(self.scenario, np.random.default_rng(self.seed))

    def reset(self) -> None:
        self._brush = None
        self._view_textures.clear()
        self.sim = self._build()
        self._layout(self.width, self.height)  # the map may be a different size
        self._acc = 0.0
        self._send_settings("Restarted.")

    def _moving_wall_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """Cells moving walls cover now, and every cell a moving wall has
        covered (see :attr:`Simulation.moved`)."""
        now = np.zeros(self.sim.environment.grid.shape, bool)
        for body in self.sim.bodies:
            if body.kind == Cell.WALL and body.alive:
                now[body.cells[:, 0], body.cells[:, 1]] = True
        return now, self.sim.moved

    # --------------------------------------------------------------- settings
    def toggle_settings(self) -> None:
        """Open the settings window, or close it if it's open."""
        if self._settings is not None:
            self._close_settings()
            return
        from .settings_window import open_settings_window

        try:
            self._settings = open_settings_window()
        except RuntimeError as e:  # no tkinter
            self.notify(str(e), "The settings window needs tkinter, which isn't installed (see the terminal).")
            return
        self._send_settings("Edit the settings and press Apply (or Apply and restart).")

    def _close_settings(self) -> None:
        if self._settings is None:
            return
        process, conn = self._settings
        self._settings = None
        try:
            conn.send({"type": "close"})
        except (EOFError, OSError):
            pass
        process.join(timeout=2)
        if process.is_alive():
            process.terminate()

    def _send_settings(self, status: str = "", error: bool = False) -> None:
        if self._settings is None:
            return
        config = self.sim.config or self.scenario
        self._sent_config = self.sim.config
        try:
            self._settings[1].send(
                {
                    "type": "state",
                    "values": form_values(config, self.seed),
                    "status": status,
                    "error": error,
                    "field": error_field(status) if error else None,
                    "command": command_line(config, self.seed, "view.py"),
                    "batch_command": command_line(config, self.seed, "batch.py"),
                }
            )
        except (EOFError, OSError):
            self._settings_gone()

    def _settings_gone(self) -> None:
        """The settings window's process has ended without being asked to."""
        process, _ = self._settings
        self._settings = None
        process.join(timeout=1)
        if process.exitcode:
            self.notify(
                f"The settings window stopped with exit code {process.exitcode}; "
                "see the terminal for the error. Press S to open it again."
            )

    def _poll_settings(self) -> None:
        if self._settings is None:
            return
        try:
            while self._settings is not None and self._settings[1].poll():
                message = self._settings[1].recv()
                if message.get("type") == "apply":
                    self._apply_settings(message["values"], message.get("restart", False))
        except (EOFError, OSError):
            if self._settings is not None:
                self._settings_gone()  # closed, or it crashed

    def _apply_settings(self, values: dict[str, str], restart: bool) -> None:
        config = self.sim.config or self.scenario
        try:
            changes, seed = parse_form(values, config, self.seed)
            if restart:
                self.scenario = with_changes(config, changes)
                self.seed = seed
                self.reset()
                return
            update = self.sim.update_config(changes) if changes else None
            self.scenario = self.sim.config
            lines = list(update.messages) if update else []
            if seed != self.seed:
                self.seed = seed
                lines.append(f"seed: {seed} (on restart)")
            self._send_settings("\n".join(lines) or "Nothing changed.")
        except ValueError as e:
            self._send_settings(str(e), error=True)

    def on_close(self) -> None:
        self._close_settings()
        super().on_close()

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
        elif symbol == k.S:
            self.toggle_settings()
        elif symbol in (k.F, k.F11):
            self.set_fullscreen(not self.fullscreen)
        elif symbol == k.ESCAPE:
            self.close()

    def on_mouse_motion(self, x: int, y: int, dx: int, dy: int) -> None:
        self._mouse = (x, y)

    def on_mouse_leave(self, x: int, y: int) -> None:
        self._mouse = None

    def on_mouse_press(self, x: int, y: int, button: int, modifiers: int) -> None:
        if not self._in_pane(1, x, y):
            return
        brush = WallBrush(self.sim.environment, self._is_protected)
        if brush.begin(*self._screen_to_grid(1, x, y)):
            self._brush = brush

    def on_mouse_drag(
        self, x: int, y: int, dx: int, dy: int, buttons: int, modifiers: int
    ) -> None:
        if self._brush is not None:
            self._brush.drag_to(*self._screen_to_grid(1, x, y))
        self._mouse = (x, y)

    def on_mouse_release(self, x: int, y: int, button: int, modifiers: int) -> None:
        if self._brush is None:
            return
        verb = "added" if self._brush.mode == Cell.WALL else "removed"
        self.sim.mark_painted(self._brush.cells, wall=self._brush.mode == Cell.WALL)
        changed = self._brush.end()
        self._brush = None
        if changed:
            self.sim.change_log.append(
                f"tick {self.sim.tick}: user {verb} {changed} wall cell(s)"
            )

    def _is_protected(self, cx: int, cy: int) -> bool:
        if self.sim.environment.get(cx, cy) == Cell.GOAL:
            return True
        return any(
            a.pose.x <= cx < a.pose.x + a.size and a.pose.y <= cy < a.pose.y + a.size
            for a in self.sim.agents
        )

    # ------------------------------------------------------------------- draw
    def on_draw(self) -> None:
        self.clear()
        sim = self.sim
        agent0 = sim.agents[0] if sim.agents else None
        left_env = sim.original
        # Each title is a list of versions, longest first; the longest that
        # fits above its pane is drawn.
        left_titles = ["Original environment"]
        staleness = None
        if self.show_belief and getattr(agent0, "belief", None) is not None:
            left_env = agent0.belief
            left_titles = [f"What {agent0.name} believes"]
            if hasattr(agent0, "staleness"):
                staleness = agent0.staleness()
                left_titles.insert(0, left_titles[0] + " (faded = not seen recently)")

        self._draw_grid(
            "left",
            0,
            left_env,
            reference=None,
            spawns=left_env is sim.original,
            staleness=staleness,
            # Staleness changes every tick even when the belief doesn't.
            extra_state=sim.tick if staleness is not None else None,
        )
        self._draw_grid(
            "right",
            1,
            sim.environment,
            reference=sim.original,
            spawns=False,
            moving=self._moving_wall_masks() if sim.moved.any() else None,
            # Walls can start or stop moving without the grid changing.
            extra_state=(tuple(map(id, sim.bodies)), int(sim.moved.sum())),
        )
        right_titles = ["Modified environment (truth)", "Truth"]
        for pane, titles in ((0, left_titles), (1, right_titles)):
            self._label(
                f"title{pane}",
                titles,
                self.pane_left[pane],
                self.pane_bottom + self.pane_h + 8,
                TEXT,
                13,
                max_width=self.pane_w,
            )
            for agent in sim.agents:
                # The belief pane shows agent0 where it believes it is.
                believed = pane == 0 and agent is agent0 and left_env is not sim.original
                self._draw_agent(pane, agent, believed)
        self._draw_hud()
        self._draw_tooltip()

    def _draw_grid(
        self,
        key: str,
        pane: int,
        env: Environment,
        reference: Environment | None,
        spawns: bool,
        staleness: np.ndarray | None = None,
        extra_state: object = None,
        moving: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        # Both environments are identified by object as well as version: a
        # map switch replaces them with new ones whose versions start again.
        state = (
            id(env),
            env.version,
            None if reference is None else (id(reference), reference.version),
            extra_state,
        )
        cached = self._textures.get(key)
        if cached is None or cached[0] != state:
            texture = arcade.Texture(
                _render(env, reference, spawns, staleness, moving),
                hash=f"{key}-{next(self._texture_ids)}",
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

    def _draw_agent(self, pane: int, agent: Agent, believed: bool = False) -> None:
        """Draw the agent, what it saw this tick and its planned path, either
        where it really is or (``believed``) where it believes it is. These
        differ once its movement slips or its localization fails."""
        texture = self._view_texture(agent, believed)
        if texture is not None:
            rect = arcade.LBWH(self.pane_left[pane], self.pane_bottom, self.pane_w, self.pane_h)
            arcade.draw_texture_rect(texture, rect, pixelated=True)

        pose = agent.believed_pose if believed else agent.pose
        look = agent.look if believed else agent.world_heading(agent.look)
        path = agent.planned_path
        if not believed and not agent.localized:
            path = [agent.pose_to_world(p) for p in path]
        if path:
            half = agent.size / 2
            points = [self._to_screen(pane, pose.x + half, pose.y + half)]
            points += [self._to_screen(pane, p.x + half, p.y + half) for p in path]
            arcade.draw_line_strip(points, PATH_COLOR, max(1, self.cell / 4))

        x, y = pose.x, pose.y
        l, t = self._to_screen(pane, x, y)
        r, b = self._to_screen(pane, x + agent.size, y + agent.size)
        arcade.draw_lrbt_rectangle_filled(l, r, b, t, AGENT_COLOR)
        arcade.draw_lrbt_rectangle_outline(l, r, b, t, (255, 255, 255), 1)

        # Heading arrow from the body centre to its front edge.
        cx, cy = (l + r) / 2, (b + t) / 2
        hw = (r - l) / 2
        dx, dy = pose.heading.delta
        dy = -dy  # screen y grows upwards
        tip = (cx + dx * hw, cy + dy * hw)
        base = (cx + dx * hw * 0.1, cy + dy * hw * 0.1)
        px, py = -dy * hw * 0.5, dx * hw * 0.5
        arcade.draw_triangle_filled(
            tip[0], tip[1], base[0] + px, base[1] + py, base[0] - px, base[1] - py,
            (255, 255, 255),
        )

        # Look direction: a yellow bar along the body edge being looked through.
        w = max(2, self.cell / 2)
        if look is Heading.NORTH:
            arcade.draw_lrbt_rectangle_filled(l, r, t - w, t, SENSOR_COLOR)
        elif look is Heading.SOUTH:
            arcade.draw_lrbt_rectangle_filled(l, r, b, b + w, SENSOR_COLOR)
        elif look is Heading.EAST:
            arcade.draw_lrbt_rectangle_filled(r - w, r, b, t, SENSOR_COLOR)
        else:
            arcade.draw_lrbt_rectangle_filled(l, l + w, b, t, SENSOR_COLOR)

    def _view_texture(self, agent: Agent, believed: bool = False) -> arcade.Texture | None:
        """A see-through layer over the grid marking the cells the agent saw
        this tick: where it believes they are if ``believed``, otherwise
        where they really are. A wide field of view covers too many cells to
        draw one by one every frame, so they are drawn once into a texture."""
        obs = agent.last_observation
        if obs is None or not len(obs):
            return None
        key = f"{agent.name}/{'belief' if believed else 'world'}"
        state = (obs, agent.pose, agent.believed_pose)
        cached = self._view_textures.get(key)
        if cached is not None and cached[0][0] is obs and cached[0][1:] == state[1:]:
            return cached[1]
        env = self.sim.original
        xs, ys = obs.xs, obs.ys
        if not believed and not agent.localized:
            xs, ys = agent.to_world(xs, ys)
            keep = (xs >= 0) & (ys >= 0) & (xs < env.width) & (ys < env.height)
            xs, ys = xs[keep], ys[keep]
        rgba = np.zeros((env.height, env.width, 4), np.uint8)
        rgba[ys, xs] = FOV_COLOR
        texture = arcade.Texture(
            Image.fromarray(rgba), hash=f"view-{agent.name}-{next(self._texture_ids)}"
        )
        if cached is not None:
            try:
                self.ctx.default_atlas.remove(cached[1])
            except Exception:
                pass
        self._view_textures[key] = (state, texture)
        return texture

    def _hovered_checker(self) -> Assumption | Progress | None:
        if self._mouse is None:
            return None
        mx, my = self._mouse
        for left, bottom, right, top, checker in self._bar_spots:
            if left <= mx <= right and bottom <= my <= top:
                return checker
        return None

    def _draw_tooltip(self) -> None:
        """While the mouse is over a checker's bar, show the checker's
        description beside it. The description is read when the tooltip
        appears and again every tick while it stays up; with no description,
        there is no tooltip."""
        checker = self._hovered_checker()
        if checker is None:
            self._tooltip = None
            return
        shown = self._tooltip
        if shown is None or shown[0] is not self.sim or shown[1] is not checker or shown[2] != self.sim.tick:
            shown = self._tooltip = (self.sim, checker, self.sim.tick, checker_description(checker))
        text = shown[3]
        if text is None:
            return
        t = self._tooltip_text
        if t is None:
            t = self._tooltip_text = arcade.Text(
                text, 0, 0, TEXT, 10, width=TOOLTIP_MAX_W, multiline=True, anchor_y="top"
            )
        t.text = text
        w = min(TOOLTIP_MAX_W, t.content_width) + 2 * TOOLTIP_PAD
        h = t.content_height + 2 * TOOLTIP_PAD
        mx, my = self._mouse
        # Below and to the right of the pointer, kept inside the window.
        left = min(mx + 14, self.width - w - 2)
        top = my - 14
        if top - h < 2:
            top = my + 14 + h
        left, top = max(2.0, left), min(self.height - 2.0, top)
        arcade.draw_lrbt_rectangle_filled(left, left + w, top - h, top, TOOLTIP_BG)
        arcade.draw_lrbt_rectangle_outline(left, left + w, top - h, top, TOOLTIP_BORDER, 1)
        t.x, t.y = left + TOOLTIP_PAD, top - TOOLTIP_PAD
        t.draw()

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
            "S settings   F fullscreen   drag: paint/erase walls   ESC quit",
            x, y, MUTED, 10,
        )
        y -= LINE_H
        if self._notice is not None and time.monotonic() > self._notice[1]:
            self._notice = None
        if self._notice is not None:
            self._label("changes", self._notice[0], x, y, NOTICE, 10, max_width=self.width - 2 * MARGIN)
        else:
            last_change = sim.change_log[-1] if sim.change_log else "none"
            self._label("changes", f"last change: {last_change}", x, y, MUTED, 10)

        # Checkers go in two columns under the agent's line: assumption
        # checkers on the left, progress checkers on the right.
        col_w = (self.width - 3 * MARGIN) / 2
        right_x = x + col_w + MARGIN
        assumption_w = self._name_width(sim.tracker.assumptions)
        progress_w = self._name_width(sim.tracker.progress_checkers)
        bar_w = max(60.0, min(160.0, col_w - max(assumption_w, progress_w) - 180))
        self._bar_spots = []
        for agent in sim.agents:
            y -= LINE_H
            cfg = agent.power_config
            s = agent.stats
            state = agent.status.value
            mode = getattr(agent, "mode", None)
            if agent.active and mode is not None:
                state = mode.value
            observed = agent.observed_fraction
            vision = agent.vision
            sight = f"   fov {vision.fov_degrees:g}°" if vision.fov_degrees else "   straight beam"
            if vision.max_range is not None:
                sight += f", range {vision.max_range}"
            seen = "" if observed is None else f"   observed {observed:.0%}"
            if s.goal_seen_tick is not None:
                seen += f" (goal seen at tick {s.goal_seen_tick})"
            self._label(
                f"agent-{agent.name}",
                f"{agent.name}: {state}   power {agent.power:.1f}/"
                f"{cfg.capacity:g}   moves {s.moves}  turns {s.turns}  "
                f"bumps {s.bumps}  replans {s.replans}{seen}{sight}",
                x, y, TEXT, 11,
            )
            history = sim.tracker.history.get(agent.name, {})
            top = y
            if sim.tracker.assumptions:
                y = top - LINE_H
                self._label(f"sa-{agent.name}", "Assumption Checkers", x + 8, y, MUTED, 10)
            bar_x = x + assumption_w
            for a in sim.tracker.assumptions:
                y -= LINE_H
                h = history.get(a.name)
                fallback = a.threshold if a.broken_above else 1.0
                value = h.latest if h and h.latest is not None else fallback
                broken = a.broken(value)
                color = BAD if broken else OK
                suffix = (
                    f"broken at tick {h.first_broken_tick}"
                    if h and h.first_broken_tick is not None
                    else ""
                )
                self._label(f"a-{agent.name}-{a.name}", a.name, x + CHECKER_NAME_X, y, TEXT, 10)
                self._bar_spots.append((bar_x, y - 4, bar_x + bar_w, y + 12, a))
                value_x = bar_x + bar_w + 10
                if a.broken_above:
                    # How far off something is has no upper end, so it shows
                    # as a number where the bar would be, red while broken.
                    value_x = bar_x
                else:
                    arcade.draw_lrbt_rectangle_filled(bar_x, bar_x + bar_w, y - 2, y + 10, (60, 63, 72))
                    fill = min(1.0, max(0.0, value))
                    arcade.draw_lrbt_rectangle_filled(bar_x, bar_x + bar_w * fill, y - 2, y + 10, color)
                    threshold_x = bar_x + bar_w * min(1.0, max(0.0, a.threshold))
                    arcade.draw_line(threshold_x, y - 4, threshold_x, y + 12, TEXT, 1)
                self._label(
                    f"v-{agent.name}-{a.name}",
                    f"{value:.5f}  {suffix}",
                    value_x, y, BAD if suffix or (a.broken_above and broken) else MUTED, 10,
                )
            bottom = y
            y = top
            if sim.tracker.progress_checkers:
                y = top - LINE_H
                self._label(f"sp-{agent.name}", "Progress Checkers", right_x + 8, y, MUTED, 10)
            bar_x = right_x + progress_w
            for p in sim.tracker.progress_checkers:
                y -= LINE_H
                h = history.get(p.name)
                value = h.latest if h and h.latest is not None else 0.0
                self._label(f"p-{agent.name}-{p.name}", p.name, right_x + CHECKER_NAME_X, y, TEXT, 10)
                value_x = bar_x
                if p.bar is not None:
                    self._draw_range_bar(bar_x, bar_w, y, value, *p.bar)
                    value_x = bar_x + bar_w + 10
                # A checker without a bar shows its number where the bar
                # would be; hovering over that works the same way.
                self._bar_spots.append((bar_x, y - 4, bar_x + bar_w, y + 12, p))
                self._label(f"pv-{agent.name}-{p.name}", f"{value:.5f}", value_x, y, MUTED, 10)
            y = min(y, bottom)

    def _draw_range_bar(
        self, x: float, w: float, y: float, value: float, low: float, high: float
    ) -> None:
        """A bar for ``value`` on the range ``low`` to ``high``, filled from 0
        (or the end of the range nearer to 0) to the value. Values outside the
        range fill to the nearer end. If 0 is inside the range, small ticks
        above and below the bar mark it."""

        def at(v: float) -> float:
            return x + w * (min(high, max(low, v)) - low) / (high - low)

        arcade.draw_lrbt_rectangle_filled(x, x + w, y - 2, y + 10, (60, 63, 72))
        start, end = sorted((at(0.0), at(value)))
        if end > start:
            arcade.draw_lrbt_rectangle_filled(start, end, y - 2, y + 10, PROGRESS)
        if low < 0 < high:
            zero = at(0.0)
            arcade.draw_line(zero, y + 11, zero, y + 15, TEXT, 1)
            arcade.draw_line(zero, y - 7, zero, y - 3, TEXT, 1)

    def _name_width(self, checkers) -> float:
        """How far into a column the checkers' bars start: far enough for
        the longest name (at the size names are drawn), and at least
        ``CHECKER_NAME_W``. Measured once per set of names."""
        names = tuple(c.name for c in checkers)
        width = self._name_widths.get(names)
        if width is None:
            longest = max((arcade.Text(n, 0, 0, TEXT, 10).content_width for n in names), default=0.0)
            width = self._name_widths[names] = max(
                float(CHECKER_NAME_W), CHECKER_NAME_X + longest + CHECKER_NAME_GAP
            )
        return width

    def _tracker_lines(self) -> int:
        """Lines per agent for the checkers: the taller of the two columns,
        each a title and then one line per checker."""
        tracker = self.sim.tracker
        return max(
            (len(c) + 1 for c in (tracker.assumptions, tracker.progress_checkers) if c), default=0
        )

    # ---------------------------------------------------------------- helpers
    def _label(
        self,
        key: str,
        text: str | list[str],
        x: float,
        y: float,
        color,
        size: int,
        max_width: float | None = None,
    ) -> None:
        """Draw text. Given a list of versions, longest first, draws the first
        one no wider than ``max_width``, or the last one if none fit."""
        versions = [text] if isinstance(text, str) else text
        t = self._texts.get(key)
        if t is None:
            t = self._texts[key] = arcade.Text(versions[0], x, y, color, size)
        t.x, t.y, t.color = x, y, color
        for version in versions:
            t.text = version
            if max_width is None or t.content_width <= max_width:
                break
        t.draw()

    def _to_screen(self, pane: int, gx: float, gy: float) -> tuple[float, float]:
        """Grid coordinates (cell corners, y down) to screen coordinates."""
        return (
            self.pane_left[pane] + gx * self.cell,
            self.pane_bottom + self.pane_h - gy * self.cell,
        )

    def _screen_to_grid(self, pane: int, x: float, y: float) -> tuple[int, int]:
        """Screen coordinates to a grid cell, which may lie outside the grid."""
        return (
            int((x - self.pane_left[pane]) // self.cell),
            int((self.pane_bottom + self.pane_h - y) // self.cell),
        )

    def _in_pane(self, pane: int, x: float, y: float) -> bool:
        left, bottom = self.pane_left[pane], self.pane_bottom
        return left <= x < left + self.pane_w and bottom <= y < bottom + self.pane_h


def _render(
    env: Environment,
    reference: Environment | None,
    spawns: bool,
    staleness: np.ndarray | None = None,
    moving: tuple[np.ndarray, np.ndarray] | None = None,
) -> Image.Image:
    """``moving`` is (cells moving walls cover now, cells any moving wall has
    covered): moving walls are drawn in their own colour, and walls that are
    somewhere else because they moved (even if they have stopped since) are
    not highlighted as added or removed."""
    rgb = np.array(env.to_image(include_spawns=spawns))
    if staleness is not None:
        seen = env.grid != Cell.UNKNOWN
        fade = (np.clip(staleness, 0, 1) * MAX_STALE_FADE)[seen][:, None]
        unknown = np.array(PALETTE[Cell.UNKNOWN], dtype=np.float64)
        rgb[seen] = (rgb[seen] * (1 - fade) + unknown * fade).round().astype(np.uint8)
    if reference is not None and reference.grid.shape == env.grid.shape:
        none = np.zeros(env.grid.shape, bool)
        now, moved = moving if moving is not None else (none, none)
        rgb[(env.grid == Cell.WALL) & (reference.grid != Cell.WALL) & ~moved] = ADDED_WALL
        rgb[(env.grid != Cell.WALL) & (reference.grid == Cell.WALL) & ~moved] = REMOVED_WALL
        if moving is not None:
            rgb[now] = MOVING_WALL
    return Image.fromarray(rgb).convert("RGBA")


def run_viewer(config: ScenarioConfig, seed: int | None = 0, **kwargs) -> None:
    SimulationViewer(config, seed, **kwargs)
    arcade.run()

