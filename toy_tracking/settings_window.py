"""The settings window: a tkinter form in its own process.

The viewer starts it with :func:`open_settings_window` and the two exchange
small messages over a pipe:

* viewer -> window: ``{"type": "state", "values": {...}, "status": str,
  "error": bool, "command": str}`` with the current settings as text, or
  ``{"type": "close"}``.
* window -> viewer: ``{"type": "apply", "values": {...}, "restart": bool}``.

Running in a separate process keeps the form responsive while the
simulation is busy, and keeps tkinter's event loop apart from arcade's.
"""

from __future__ import annotations

import multiprocessing
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess

from .settings import FORM_FIELDS


def open_settings_window() -> tuple[BaseProcess, Connection]:
    """Start the window in a new process. Returns the process and the
    viewer's end of the pipe."""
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
        self.state: dict = {}

        frame = ttk.Frame(self.root, padding=10)
        frame.grid(sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        groups: dict[str, ttk.LabelFrame] = {}
        for f in FORM_FIELDS:
            box = groups.get(f.group)
            if box is None:
                box = groups[f.group] = ttk.LabelFrame(frame, text=f.group, padding=6)
                box.grid(row=len(groups), column=0, sticky="ew", pady=4)
                box.columnconfigure(1, weight=1)
            row = box.grid_size()[1]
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

        buttons = ttk.Frame(frame)
        buttons.grid(row=len(groups) + 1, column=0, sticky="ew", pady=(8, 4))
        ttk.Button(buttons, text="Apply", command=lambda: self.send(restart=False)).pack(side="left")
        ttk.Button(buttons, text="Apply and restart", command=lambda: self.send(restart=True)).pack(
            side="left", padx=4
        )
        ttk.Button(buttons, text="Revert", command=self.revert).pack(side="left")
        ttk.Button(buttons, text="Copy command line", command=self.copy_command).pack(side="right")

        self.status = tk.StringVar(value="Waiting for the viewer…")
        self.status_label = ttk.Label(frame, textvariable=self.status, wraplength=460, justify="left")
        self.status_label.grid(row=len(groups) + 2, column=0, sticky="w")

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

    def show(self, state: dict) -> None:
        self.state = state
        for path, value in state["values"].items():
            if path in self.vars:
                self.vars[path].set(value)
        self.status.set(state.get("status") or "")
        self.status_label.configure(foreground="#b00020" if state.get("error") else "")

    def send(self, restart: bool) -> None:
        values = {path: var.get() for path, var in self.vars.items()}
        try:
            self.conn.send({"type": "apply", "values": values, "restart": restart})
            self.status.set("Restarting…" if restart else "Applying…")
        except (EOFError, OSError):
            self.root.destroy()

    def revert(self) -> None:
        if self.state:
            self.show({**self.state, "status": "Reverted to the current settings."})

    def copy_command(self) -> None:
        command = self.state.get("command", "")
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
