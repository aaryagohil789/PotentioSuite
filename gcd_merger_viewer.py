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


_NB_BG = "#FAF9F6"
_NB_CARD = "#FFFFFF"
_NB_INK = "#121212"
_NB_CYAN = "#A8E6FF"


def _style_nb_figure(fig: Figure, axes) -> None:
    """Apply Neobrutalist styling to a Matplotlib figure and its axes."""
    fig.patch.set_facecolor(_NB_BG)
    ax_list = axes if isinstance(axes, (list, tuple)) else [axes]
    for ax in ax_list:
        ax.set_facecolor(_NB_CARD)
        for spine in ax.spines.values():
            spine.set_edgecolor(_NB_INK)
            spine.set_linewidth(1.6)
        ax.tick_params(colors=_NB_INK, width=1.4, labelsize=9.5)
        ax.xaxis.label.set_color(_NB_INK)
        ax.yaxis.label.set_color(_NB_INK)
        ax.title.set_color(_NB_INK)
        ax.title.set_fontweight("bold")


def _center_window(win: tk.Misc, w: int, h: int) -> None:
    win.update_idletasks()
    sw = win.winfo_screenwidth()
    sh = win.winfo_screenheight()
    x = max(20, (sw - w) // 2)
    y = max(20, (sh - h) // 2)
    win.geometry(f"{w}x{h}+{x}+{y}")


def _plot_on_axis(ax, df: pd.DataFrame, title: str, duration_s: float, ir_drop_v: float) -> None:
    if "Segment" in df.columns:
        c_rows = df[df["Segment"] == "Charge"]
        d_rows = df[df["Segment"] == "Discharge"]

        for seg_name, grp in df.groupby("Segment", sort=False):
            ax.plot(grp["Time (s)"], grp["Potential (V)"], label=str(seg_name), linewidth=2.0)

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

        leg = ax.legend(loc="best", frameon=True, facecolor=_NB_CARD, edgecolor=_NB_INK, fontsize=9)
        leg.get_frame().set_linewidth(1.3)
    else:
        ax.plot(df["Time (s)"], df["Potential (V)"], linewidth=2.0)

    ax.set_title(
        f"{title}\nDuration: {duration_s:.2f} s | IR Drop: {ir_drop_v:.4f} V",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax.set_xlabel("Time (s)", fontsize=10, fontweight="bold", labelpad=6)
    ax.set_ylabel("Potential (V)", fontsize=10, fontweight="bold", labelpad=8)
    ax.grid(True, linestyle="--", color=_NB_INK, alpha=0.18, linewidth=1.0)


def _show_figure_in_toplevel(
    fig: Figure,
    window_title: str,
    parent: Optional[tk.Misc],
    geometry: str = "920x560",
) -> None:
    """Display a Matplotlib Figure inside a Neobrutalist Toplevel without calling plt.show()."""
    plot_win = tk.Toplevel(parent) if parent is not None else tk.Tk()
    plot_win.title(window_title)
    plot_win.configure(bg=_NB_BG)
    try:
        w_str, h_str = geometry.lower().split("x")
        _center_window(plot_win, int(w_str), int(h_str))
    except Exception:
        plot_win.geometry(geometry)
    plot_win.minsize(740, 460)
    if parent is not None:
        plot_win.transient(parent)

    frame = tk.Frame(plot_win, bg=_NB_BG, padx=8, pady=8)
    frame.pack(fill=tk.BOTH, expand=True)

    canvas = FigureCanvasTkAgg(fig, master=frame)
    canvas.draw()
    canvas.get_tk_widget().configure(bg=_NB_BG, highlightthickness=0)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    toolbar_frame = tk.Frame(plot_win, bg=_NB_CARD, highlightbackground=_NB_INK, highlightthickness=1)
    toolbar_frame.pack(fill=tk.X)
    tb = NavigationToolbar2Tk(canvas, toolbar_frame)
    tb.config(background=_NB_CARD)
    tb.update()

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
    fig = Figure(figsize=(8.8, 5.2), dpi=100, facecolor=_NB_BG)
    ax = fig.add_subplot(111)
    _plot_on_axis(
        ax,
        df,
        title=title or os.path.basename(csv_path),
        duration_s=dur,
        ir_drop_v=ir,
    )
    _style_nb_figure(fig, ax)
    fig.tight_layout(pad=2.0)
    if show:
        _show_figure_in_toplevel(fig, title or os.path.basename(csv_path), parent=parent, geometry="920x560")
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

    fig = Figure(figsize=(11.4, 5.2), dpi=100, facecolor=_NB_BG)
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122, sharey=ax1)
    _plot_on_axis(ax1, df1, title=title_1 or os.path.basename(csv_path_1), duration_s=dur1, ir_drop_v=ir1)
    _plot_on_axis(ax2, df2, title=title_2 or os.path.basename(csv_path_2), duration_s=dur2, ir_drop_v=ir2)

    _style_nb_figure(fig, (ax1, ax2))
    fig.tight_layout(pad=2.2, w_pad=3.2)
    if show:
        _show_figure_in_toplevel(
            fig,
            f"Compare: {title_1 or os.path.basename(csv_path_1)} vs {title_2 or os.path.basename(csv_path_2)}",
            parent=parent,
            geometry="1140x560",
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
    win.configure(bg=_NB_BG)
    _center_window(win, 560, 270)
    win.minsize(520, 250)
    win.resizable(True, False)
    if parent is not None:
        win.transient(parent)

    mode_var = tk.StringVar(master=win, value="single")
    cycle1_var = tk.StringVar(master=win, value=labels[0])
    cycle2_var = tk.StringVar(master=win, value=labels[1] if len(labels) > 1 else labels[0])

    # Neobrutalist Header Strip
    hdr = tk.Frame(win, bg=_NB_CYAN, highlightbackground=_NB_INK, highlightthickness=2)
    hdr.pack(fill=tk.X, padx=12, pady=(12, 8))
    tk.Label(
        hdr,
        text="●  MERGED GCD CYCLE VIEWER",
        font=("Consolas", 10, "bold"),
        bg=_NB_CYAN,
        fg=_NB_INK,
        padx=10,
        pady=6,
    ).pack(side=tk.LEFT)

    # Main Neobrutalist Card
    card = tk.Frame(win, bg=_NB_CARD, highlightbackground=_NB_INK, highlightthickness=2, padx=12, pady=10)
    card.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))
    card.columnconfigure(1, weight=1)

    pad = {"padx": 8, "pady": 6}

    tk.Label(card, text="Viewing Mode:", bg=_NB_CARD, fg=_NB_INK, font=("Segoe UI", 9, "bold")).grid(
        row=0, column=0, sticky="w", **pad
    )
    mode_frame = tk.Frame(card, bg=_NB_CARD)
    mode_frame.grid(row=0, column=1, sticky="w", **pad)
    for txt, val in [("One at a Time", "single"), ("Compare Two Side-by-Side", "compare")]:
        tk.Radiobutton(
            mode_frame,
            text=txt,
            variable=mode_var,
            value=val,
            bg=_NB_CARD,
            fg=_NB_INK,
            activebackground=_NB_CARD,
            selectcolor=_NB_CYAN,
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(0, 12))

    tk.Label(card, text="Cycle A:", bg=_NB_CARD, fg=_NB_INK, font=("Segoe UI", 9, "bold")).grid(
        row=1, column=0, sticky="w", **pad
    )
    combo1 = ttk.Combobox(card, textvariable=cycle1_var, values=labels, state="readonly", width=36)
    combo1.grid(row=1, column=1, sticky="ew", **pad)

    tk.Label(card, text="Cycle B (Compare):", bg=_NB_CARD, fg=_NB_INK, font=("Segoe UI", 9, "bold")).grid(
        row=2, column=0, sticky="w", **pad
    )
    combo2 = ttk.Combobox(card, textvariable=cycle2_var, values=labels, state="readonly", width=36)
    combo2.grid(row=2, column=1, sticky="ew", **pad)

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

    bot_bar = tk.Frame(win, bg=_NB_BG)
    bot_bar.pack(fill=tk.X, padx=12, pady=(0, 12))
    ttk.Button(bot_bar, text="Close", command=win.destroy).pack(side=tk.RIGHT, padx=(8, 0))
    ttk.Button(
        bot_bar,
        text="▶ Plot Selection",
        style="Primary.TButton" if parent is not None else "TButton",
        command=_on_plot,
    ).pack(side=tk.RIGHT)

    if parent is None:
        win.mainloop()


if __name__ == "__main__":
    default_merged_dir = r"/path/to/GCD/output/GCD_merged"
    launch_merger_viewer(default_merged_dir)
