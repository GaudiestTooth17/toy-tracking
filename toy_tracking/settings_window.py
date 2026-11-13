"""The settings window: a tkinter form in its own process.

The viewer starts it with :func:`open_settings_window` and the two exchange
small messages over a pipe:

* viewer -> window: ``{"type": "state", "values": {...}, "status": str,
  "error": bool, "field": str | None, "command": str, "batch_command": str}``
  with the current settings as text (``field`` names the setting an error is
  about, shown next to it), or ``{"type": "close"}``.
* window -> viewer: ``{"type": "apply", "values": {...}, "restart": bool}``.

Running in a separate process keeps the form responsive while the
simulation is busy, and keeps tkinter's event loop apart from arcade's.
"""

from __future__ import annotations

import multiprocessing
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess

from .settings import FORM_FIELDS

ERROR_COLOR = "#b00020"


def tkinter_problem() -> str | None:
    """Why the settings window can't open here, or None if it can."""
    try:
        import tkinter  # noqa: F401
    except ImportError as e:
        return (
            f"The settings window needs tkinter, which this Python can't import ({e}). "
            "Install it (for example: sudo apt install python3-tk, or python3.13-tk), "
            "or change settings in code with sim.update_config."
        )
    return None


def open_settings_window() -> tuple[BaseProcess, Connection]:
    """Start the window in a new process. Returns the process and the
    viewer's end of the pipe. Raises ``RuntimeError`` if tkinter is missing."""
    problem = tkinter_problem()
    if problem:
        raise RuntimeError(problem)
    # "spawn" starts a clean interpreter rather than forking one that holds
    # an OpenGL context.
    context = multiprocessing.get_context("spawn")
    ours, theirs = context.Pipe()
    process = context.Process(target=run_settings_window, args=(theirs,), daemon=True)
    process.start()
    theirs.close()
    return process, ours


def run_settings_window(conn: Connection) -> None:
    SettingsWindow(conn).run()


class SettingsWindow:
    def __init__(self, conn: Connection):
        import tkinter as tk
        from tkinter import ttk

        self.conn = conn
        self.tk = tk
        self.root = tk.Tk()
        self.root.title("Toy tracking settings")
        self.vars: dict[str, tk.StringVar] = {}
        # A label after each field for an error about it.
        self.field_errors: dict[str, ttk.Label] = {}
        self.state: dict = {}

        frame = ttk.Frame(self.root, padding=10)
        frame.grid(sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        groups: dict[str, ttk.LabelFrame] = {}
        next_row: dict[str, int] = {}
        for f in FORM_FIELDS:
            box = groups.get(f.group)
            if box is None:
                box = groups[f.group] = ttk.LabelFrame(frame, text=f.group, padding=6)
                box.grid(row=len(groups), column=0, sticky="ew", pady=4)
                box.columnconfigure(1, weight=1)
            # Two rows per field: the field, then room for an error about it.
            row = next_row.get(f.group, 0)
            next_row[f.group] = row + 2
            label = f.label + (" (on restart)" if f.restart_only else "")
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8))
            var = self.vars[f.path] = tk.StringVar()
            if f.choices:
                widget = ttk.Combobox(box, textvariable=var, values=f.choices, state="readonly", width=12)
            else:
                widget = ttk.Entry(box, textvariable=var, width=40 if f.is_file else 14)
            widget.grid(row=row, column=1, sticky="ew" if f.is_file else "w")
            if f.is_file:
                ttk.Button(box, text="Browse…", command=lambda v=var: self.browse(v)).grid(
                    row=row, column=2, padx=(4, 0)
                )
            error = self.field_errors[f.path] = ttk.Label(
                box, text="", foreground=ERROR_COLOR, wraplength=260, justify="left"
            )
            error.grid(row=row + 1, column=0, columnspan=3, sticky="w")
            error.grid_remove()

        buttons = ttk.Frame(frame)
        buttons.grid(row=len(groups) + 1, column=0, sticky="ew", pady=(8, 4))
        ttk.Button(buttons, text="Apply", command=lambda: self.send(restart=False)).pack(side="left")
        ttk.Button(buttons, text="Apply and restart", command=lambda: self.send(restart=True)).pack(
            side="left", padx=4
        )
        ttk.Button(buttons, text="Revert", command=self.revert).pack(side="left")
        ttk.Button(buttons, text="Copy batch command", command=lambda: self.copy_command("batch_command")).pack(
            side="right"
        )
        ttk.Button(buttons, text="Copy view command", command=lambda: self.copy_command("command")).pack(
            side="right", padx=4
        )

        self.status = tk.StringVar(value="Waiting for the viewer…")
        self.status_label = ttk.Label(frame, textvariable=self.status, wraplength=460, justify="left")
        self.status_label.grid(row=len(groups) + 2, column=0, sticky="w")

        # Return applies, as the Apply button does.
        self.root.bind("<Return>", lambda event: self.send(restart=False))
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)
        self.root.after(100, self.poll)

    def run(self) -> None:
        self.root.mainloop()

    def poll(self) -> None:
        try:
            while self.conn.poll():
                message = self.conn.recv()
                if message["type"] == "close":
                    self.root.destroy()
                    return
                if message["type"] == "state":
                    self.show(message)
        except (EOFError, OSError):
            # The viewer has gone.
            self.root.destroy()
            return
        self.root.after(100, self.poll)

    def show(self, state: dict, overwrite: bool = False) -> None:
        """Show the viewer's state. The user's unsaved edits are kept: after
        an error nothing is overwritten, and otherwise only fields the user
        hasn't edited, or whose setting has changed, are (unless
        ``overwrite``)."""
        old = self.state.get("values", {})
        self.state = state
        for path, value in state["values"].items():
            var = self.vars.get(path)
            if var is None:
                continue
            edited = path in old and var.get().strip() != old[path].strip()
            if overwrite or (not state.get("error") and (not edited or value != old.get(path))):
                var.set(value)
        self.status.set(state.get("status") or "")
        self.status_label.configure(foreground=ERROR_COLOR if state.get("error") else "")
        field = state.get("field") if state.get("error") else None
        for path, label in self.field_errors.items():
            if path == field:
                label.configure(text=state.get("status") or "")
                label.grid()
            else:
                label.grid_remove()

    def send(self, restart: bool) -> None:
        values = {path: var.get() for path, var in self.vars.items()}
        try:
            self.conn.send({"type": "apply", "values": values, "restart": restart})
            self.status.set("Restarting…" if restart else "Applying…")
        except (EOFError, OSError):
            self.root.destroy()

    def revert(self) -> None:
        if self.state:
            self.show({**self.state, "status": "Reverted to the current settings.", "error": False}, overwrite=True)

    def copy_command(self, key: str) -> None:
        command = self.state.get(key, "")
        self.root.clipboard_clear()
        self.root.clipboard_append(command)
        self.status.set(f"Copied: {command}")

    def browse(self, var) -> None:
        from tkinter import filedialog

        path = filedialog.askopenfilename(
            title="Choose a map", filetypes=[("Bitmap maps", "*.bmp"), ("All files", "*")]
        )
        if path:
            var.set(path)
