from __future__ import annotations

import os
import re
import tkinter as tk
from tkinter import messagebox, ttk
from typing import List, Optional, Tuple

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import pandas as pd


def _natural_sort_key(text: str) -> List[Tuple[int, object]]:
    parts: List[Tuple[int, object]] = []
    for tok in re.split(r"(\d+(?:\.\d+)?)", text.strip().lower()):
        if not tok:
            continue
        try:
            parts.append((0, float(tok)))
        except ValueError:
            parts.append((1, tok))
    return parts


def discover_merged_cycles(merged_root: str) -> List[Tuple[str, str, str]]:
    """
    Return list of (display_label, current_density_or_root, csv_path)
    for merged cycle CSVs like 1.csv, 2.csv, ...
    """
    found: List[Tuple[str, str, str]] = []
    if not merged_root or not os.path.isdir(merged_root):
        return found

    direct_csvs = [
        f
        for f in os.listdir(merged_root)
        if os.path.isfile(os.path.join(merged_root, f)) and f.lower().endswith(".csv")
    ]
    for fname in sorted(direct_csvs, key=_natural_sort_key):
        stem = os.path.splitext(fname)[0]
        found.append((f"root / {stem}", "root", os.path.join(merged_root, fname)))

    subdirs = [
        d
        for d in os.listdir(merged_root)
        if os.path.isdir(os.path.join(merged_root, d))
    ]
    for sub in sorted(subdirs, key=_natural_sort_key):
        sub_path = os.path.join(merged_root, sub)
        sub_csvs = [
            f
            for f in os.listdir(sub_path)
            if os.path.isfile(os.path.join(sub_path, f)) and f.lower().endswith(".csv")
        ]
        for fname in sorted(sub_csvs, key=_natural_sort_key):
            stem = os.path.splitext(fname)[0]
            found.append((f"{sub} / {stem}", sub, os.path.join(sub_path, fname)))

    return found


def _load_merged_csv(csv_path: str) -> Tuple[pd.DataFrame, float, float]:
    df = pd.read_csv(csv_path)
    required = {"Time (s)", "Potential (V)"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required columns in '{csv_path}': {list(df.columns)}")

    duration_s = float(df["Time (s)"].iloc[-1] - df["Time (s)"].iloc[0]) if len(df) >= 2 else 0.0
    ir_drop_v = 0.0
    if "Segment" in df.columns:
        c_rows = df[df["Segment"] == "Charge"]
        d_rows = df[df["Segment"] == "Discharge"]
        if len(c_rows) and len(d_rows):
            ir_drop_v = abs(float(c_rows["Potential (V)"].iloc[-1] - d_rows["Potential (V)"].iloc[0]))

    return df, duration_s, ir_drop_v


def _plot_on_axis(ax, df: pd.DataFrame, title: str, duration_s: float, ir_drop_v: float) -> None:
    if "Segment" in df.columns:
        c_rows = df[df["Segment"] == "Charge"]
        d_rows = df[df["Segment"] == "Discharge"]

        for seg_name, grp in df.groupby("Segment", sort=False):
            ax.plot(grp["Time (s)"], grp["Potential (V)"], label=str(seg_name), linewidth=1.8)

        if len(c_rows) > 0 and len(d_rows) > 0:
            t_ir = [float(c_rows["Time (s)"].iloc[-1]), float(d_rows["Time (s)"].iloc[0])]
            v_ir = [float(c_rows["Potential (V)"].iloc[-1]), float(d_rows["Potential (V)"].iloc[0])]
            ax.plot(
                t_ir,
                v_ir,
                color="#d62728",
                linewidth=2.2,
                linestyle="-",
                label="IR Drop",
                zorder=4,
            )

        ax.legend(loc="best", frameon=True)
    else:
        ax.plot(df["Time (s)"], df["Potential (V)"], linewidth=1.8)

    ax.set_title(f"{title}\nDuration: {duration_s:.2f} s | IR Drop: {ir_drop_v:.4f} V", fontsize=10)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Potential (V)")
    ax.grid(True, linestyle="--", alpha=0.4)


def _show_figure_in_toplevel(fig: Figure, window_title: str, parent: Optional[tk.Misc]) -> None:
    """Display a Matplotlib Figure inside a dedicated Toplevel without calling plt.show()."""
    plot_win = tk.Toplevel(parent) if parent is not None else tk.Tk()
    plot_win.title(window_title)
    if parent is not None:
        plot_win.transient(parent)

    canvas = FigureCanvasTkAgg(fig, master=plot_win)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    toolbar_frame = ttk.Frame(plot_win)
    toolbar_frame.pack(fill=tk.X)
    NavigationToolbar2Tk(canvas, toolbar_frame).update()

    if parent is None:
        plot_win.mainloop()


def plot_single_cycle(
    csv_path: str,
    title: Optional[str] = None,
    show: bool = True,
    parent: Optional[tk.Misc] = None,
):
    """Plot a single merged cycle CSV."""
    df, dur, ir = _load_merged_csv(csv_path)
    fig = Figure(figsize=(7.5, 4.8), dpi=100)
    ax = fig.add_subplot(111)
    _plot_on_axis(
        ax,
        df,
        title=title or os.path.basename(csv_path),
        duration_s=dur,
        ir_drop_v=ir,
    )
    fig.tight_layout()
    if show:
        _show_figure_in_toplevel(fig, title or os.path.basename(csv_path), parent=parent)
    return fig, ax


def plot_compare_cycles(
    csv_path_1: str,
    csv_path_2: str,
    title_1: Optional[str] = None,
    title_2: Optional[str] = None,
    show: bool = True,
    parent: Optional[tk.Misc] = None,
):
    """Plot two merged cycle CSVs side by side for direct comparison."""
    df1, dur1, ir1 = _load_merged_csv(csv_path_1)
    df2, dur2, ir2 = _load_merged_csv(csv_path_2)

    fig = Figure(figsize=(13.5, 4.8), dpi=100)
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122, sharey=ax1)
    _plot_on_axis(ax1, df1, title=title_1 or os.path.basename(csv_path_1), duration_s=dur1, ir_drop_v=ir1)
    _plot_on_axis(ax2, df2, title=title_2 or os.path.basename(csv_path_2), duration_s=dur2, ir_drop_v=ir2)

    fig.tight_layout()
    if show:
        _show_figure_in_toplevel(
            fig,
            f"Compare: {title_1 or os.path.basename(csv_path_1)} vs {title_2 or os.path.basename(csv_path_2)}",
            parent=parent,
        )
    return fig, (ax1, ax2)


def launch_merger_viewer(merged_root: str, parent: Optional[tk.Misc] = None) -> None:
    """Selector window to view one merged cycle or compare two side by side."""
    items = discover_merged_cycles(merged_root)
    if not items:
        msg = f"No merged CSV files found under '{merged_root}'."
        if parent is not None:
            messagebox.showinfo("Merged GCD Cycle Viewer", msg, parent=parent)
        else:
            print(msg)
        return

    label_to_path = {lbl: path for lbl, _, path in items}
    labels = list(label_to_path.keys())

    win = tk.Toplevel(parent) if parent is not None else tk.Tk()
    win.title("Merged GCD Cycle Viewer")
    win.geometry("540x240")
    win.resizable(True, False)
    if parent is not None:
        win.transient(parent)

    mode_var = tk.StringVar(master=win, value="single")
    cycle1_var = tk.StringVar(master=win, value=labels[0])
    cycle2_var = tk.StringVar(master=win, value=labels[1] if len(labels) > 1 else labels[0])

    pad = {"padx": 14, "pady": 6}

    ttk.Label(win, text="Viewing Mode:").grid(row=0, column=0, sticky="w", **pad)
    mode_frame = ttk.Frame(win)
    mode_frame.grid(row=0, column=1, sticky="w", **pad)
    ttk.Radiobutton(mode_frame, text="One at a Time", variable=mode_var, value="single").pack(side="left", padx=(0, 12))
    ttk.Radiobutton(mode_frame, text="Compare Two Side-by-Side", variable=mode_var, value="compare").pack(side="left")

    ttk.Label(win, text="Cycle A:").grid(row=1, column=0, sticky="w", **pad)
    combo1 = ttk.Combobox(win, textvariable=cycle1_var, values=labels, state="readonly", width=36)
    combo1.grid(row=1, column=1, sticky="w", **pad)

    ttk.Label(win, text="Cycle B (Compare):").grid(row=2, column=0, sticky="w", **pad)
    combo2 = ttk.Combobox(win, textvariable=cycle2_var, values=labels, state="readonly", width=36)
    combo2.grid(row=2, column=1, sticky="w", **pad)

    def _on_mode_change(*_):
        combo2.configure(state="readonly" if mode_var.get() == "compare" else "disabled")

    mode_var.trace_add("write", _on_mode_change)
    _on_mode_change()

    def _on_plot():
        c1 = cycle1_var.get()
        c2 = cycle2_var.get()
        try:
            if mode_var.get() == "single":
                plot_single_cycle(label_to_path[c1], title=c1, show=True, parent=win)
            else:
                plot_compare_cycles(
                    label_to_path[c1], label_to_path[c2], title_1=c1, title_2=c2, show=True, parent=win
                )
        except Exception as exc:
            messagebox.showerror("Plot Error", str(exc), parent=win)

    ttk.Button(win, text="Plot Selection", command=_on_plot).grid(row=3, column=1, sticky="e", padx=14, pady=14)

    if parent is None:
        win.mainloop()


if __name__ == "__main__":
    default_merged_dir = r"/path/to/GCD/output/GCD_merged"
    launch_merger_viewer(default_merged_dir)