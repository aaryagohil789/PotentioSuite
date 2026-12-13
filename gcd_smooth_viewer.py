from __future__ import annotations

import os
import re
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Sequence, Tuple

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

MULTI_COLORS = [
    "#121212",
    "#6C5CE7",
    "#008B9E",
    "#E15F41",
    "#5FA300",
    "#D99B00",
    "#D63074",
    "#1F4E8C",
    "#8E44AD",
    "#00A878",
    "#C0392B",
    "#795548",
    "#2C7BB6",
    "#E67E22",
]


def _get_multi_color(idx: int) -> str:
    if idx < len(MULTI_COLORS):
        return MULTI_COLORS[idx]
    import matplotlib.pyplot as _plt
    cmap = _plt.get_cmap("turbo")
    pos = 0.08 + 0.84 * (((idx - len(MULTI_COLORS)) * 0.61803398875) % 1.0)
    r, g, b, _ = cmap(pos)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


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


def _is_non_curve_csv(fname: str) -> bool:
    """Exclude batch summary tables so only smoothed cycle curve CSVs appear in dropdowns."""
    low = fname.strip().lower()
    return (
        low == "gcd_batch_summary.csv"
        or low.startswith("gcd_batch_summary")
        or low.startswith("gcd_output_smoothed_curves")
        or low.startswith("gcd_rate_capability_summary")
        or low.startswith("summary_")
    )


def discover_smooth_cycles(smooth_root: str) -> List[Tuple[str, str, str]]:
    """
    Return list of (display_label, folder_or_root, csv_path)
    for smoothed cycle CSVs like 1_smooth.csv, 2_smooth.csv, ...
    """
    found: List[Tuple[str, str, str]] = []
    if not smooth_root or not os.path.isdir(smooth_root):
        return found

    direct_csvs = [
        f
        for f in os.listdir(smooth_root)
        if os.path.isfile(os.path.join(smooth_root, f))
        and f.lower().endswith(".csv")
        and not _is_non_curve_csv(f)
    ]
    for fname in sorted(direct_csvs, key=_natural_sort_key):
        stem = os.path.splitext(fname)[0]
        found.append((f"root / {stem}", "root", os.path.join(smooth_root, fname)))

    subdirs = [
        d
        for d in os.listdir(smooth_root)
        if os.path.isdir(os.path.join(smooth_root, d))
    ]
    for sub in sorted(subdirs, key=_natural_sort_key):
        sub_path = os.path.join(smooth_root, sub)
        sub_csvs = [
            f
            for f in os.listdir(sub_path)
            if os.path.isfile(os.path.join(sub_path, f))
            and f.lower().endswith(".csv")
            and not _is_non_curve_csv(f)
        ]
        for fname in sorted(sub_csvs, key=_natural_sort_key):
            stem = os.path.splitext(fname)[0]
            found.append((f"{sub} / {stem}", sub, os.path.join(sub_path, fname)))

    return found


def _load_smooth_csv(csv_path: str) -> Tuple[pd.DataFrame, float, float]:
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
            ir_drop_v = abs(
                float(c_rows["Potential (V)"].iloc[-1] - d_rows["Potential (V)"].iloc[0])
            )

    return df, duration_s, ir_drop_v


_NB_BG = "#FAF9F6"
_NB_CARD = "#FFFFFF"
_NB_INK = "#121212"
_NB_CYAN = "#A8E6FF"
_NB_LAVENDER = "#C8C6FF"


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


def _plot_smooth_on_axis(
    ax, df: pd.DataFrame, title: str, duration_s: float, ir_drop_v: float
) -> None:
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


def _show_smooth_figure_in_toplevel(
    fig: Figure,
    window_title: str,
    parent: Optional[tk.Misc],
    geometry: str = "960x600",
) -> None:
    """Display a smoothed GCD Figure in a Neobrutalist Toplevel window."""
    plot_win = tk.Toplevel(parent) if parent is not None else tk.Tk()
    plot_win.title(window_title)
    plot_win.configure(bg=_NB_BG)
    try:
        w_str, h_str = geometry.lower().split("x")
        _center_window(plot_win, int(w_str), int(h_str))
    except Exception:
        plot_win.geometry(geometry)
    plot_win.minsize(780, 480)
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


def plot_single_smooth_cycle(
    csv_path: str,
    title: Optional[str] = None,
    show: bool = True,
    parent: Optional[tk.Misc] = None,
):
    """Plot a single smoothed cycle CSV."""
    df, dur, ir = _load_smooth_csv(csv_path)
    fig = Figure(figsize=(9.0, 5.4), dpi=100, facecolor=_NB_BG)
    ax = fig.add_subplot(111)
    _plot_smooth_on_axis(
        ax,
        df,
        title=title or os.path.basename(csv_path),
        duration_s=dur,
        ir_drop_v=ir,
    )
    _style_nb_figure(fig, ax)
    fig.tight_layout(pad=2.0)
    if show:
        _show_smooth_figure_in_toplevel(fig, title or os.path.basename(csv_path), parent=parent, geometry="940x580")
    return fig, ax


def plot_compare_smooth_cycles(
    csv_path_1: str,
    csv_path_2: str,
    title_1: Optional[str] = None,
    title_2: Optional[str] = None,
    show: bool = True,
    parent: Optional[tk.Misc] = None,
):
    """Plot two smoothed cycle CSVs side by side for direct comparison."""
    df1, dur1, ir1 = _load_smooth_csv(csv_path_1)
    df2, dur2, ir2 = _load_smooth_csv(csv_path_2)

    fig = Figure(figsize=(11.4, 5.2), dpi=100, facecolor=_NB_BG)
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122, sharey=ax1)
    _plot_smooth_on_axis(
        ax1, df1, title=title_1 or os.path.basename(csv_path_1), duration_s=dur1, ir_drop_v=ir1
    )
    _plot_smooth_on_axis(
        ax2, df2, title=title_2 or os.path.basename(csv_path_2), duration_s=dur2, ir_drop_v=ir2
    )
    _style_nb_figure(fig, (ax1, ax2))
    fig.tight_layout(pad=2.2, w_pad=3.2)
    if show:
        _show_smooth_figure_in_toplevel(
            fig,
            f"Compare: {title_1 or os.path.basename(csv_path_1)} vs {title_2 or os.path.basename(csv_path_2)}",
            parent=parent,
            geometry="1140x560",
        )
    return fig, (ax1, ax2)


def plot_multi_cycle_single_rate(
    cycle_entries: Sequence[Tuple[str, str]],
    rate_label: str,
    overlay_from_zero: bool = True,
    show: bool = True,
    parent: Optional[tk.Misc] = None,
):
    """
    Plot multiple smoothed GCD cycles belonging to a single current density.
    - overlay_from_zero=True: aligns every cycle to start at t = 0 s for cycle stability comparison.
    - overlay_from_zero=False: smoothly bridges the end of each cycle into the start of the next cycle.
    """
    if not cycle_entries:
        raise ValueError("Select at least one cycle to plot.")

    fig = Figure(figsize=(10.5, 6.2), dpi=100)
    ax = fig.add_subplot(111)

    prev_end_t: Optional[float] = None
    prev_end_v: Optional[float] = None
    prev_slope: float = 0.0

    for idx, (cyc_label, csv_path) in enumerate(cycle_entries):
        df, dur, ir = _load_smooth_csv(csv_path)
        t_arr = df["Time (s)"].to_numpy(dtype=float)
        v_arr = df["Potential (V)"].to_numpy(dtype=float)
        if len(t_arr) == 0:
            continue

        t_zeroed = t_arr - t_arr[0]
        diffs = np.diff(t_zeroed)
        pos_diffs = diffs[diffs > 0]
        dt_step = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.2
        color = _get_multi_color(idx)

        if overlay_from_zero:
            t_plot = t_zeroed
        else:
            if idx == 0 or prev_end_t is None or prev_end_v is None:
                t_plot = t_zeroed
            else:
                t_start = prev_end_t + dt_step
                t_plot = t_zeroed + t_start

                next_slope = float((v_arr[1] - v_arr[0]) / dt_step) if len(v_arr) > 1 else 0.0
                bridge_t = np.linspace(prev_end_t, t_plot[0], 12)
                u = (bridge_t - prev_end_t) / dt_step
                h00 = 2 * u**3 - 3 * u**2 + 1
                h10 = u**3 - 2 * u**2 + u
                h01 = -2 * u**3 + 3 * u**2
                h11 = u**3 - u**2
                bridge_v = (
                    h00 * prev_end_v
                    + h10 * dt_step * prev_slope
                    + h01 * float(v_arr[0])
                    + h11 * dt_step * next_slope
                )
                ax.plot(bridge_t, bridge_v, color=color, linewidth=2.0)

            prev_end_t = float(t_plot[-1])
            prev_end_v = float(v_arr[-1])
            prev_slope = float((v_arr[-1] - v_arr[-2]) / dt_step) if len(v_arr) > 1 else 0.0

        clean_name = cyc_label.split("/")[-1].strip()
        ax.plot(
            t_plot,
            v_arr,
            color=color,
            linewidth=2.0,
            label=f"{clean_name} (Δt={dur:.1f}s, IR={ir:.3f}V)",
        )

    align_note = "Overlaid from t = 0 s" if overlay_from_zero else "Continuous Sequence"
    ax.set_title(f"Multi-Cycle Smoothed GCD — Current Density: {rate_label} ({align_note})", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=10.5)
    ax.set_ylabel("Potential (V)", fontsize=10.5)
    ax.legend(loc="best", frameon=True, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    if show:
        _show_smooth_figure_in_toplevel(
            fig,
            f"Multi-Cycle GCD ({rate_label}) — {len(cycle_entries)} Cycle(s)",
            parent=parent,
        )
    return fig, ax


def launch_smooth_viewer(smooth_root: str, parent: Optional[tk.Misc] = None) -> None:
    """
    Selector window to view one smoothed cycle, compare two side by side,
    or plot multiple cycles of a single current density together.
    """
    items = discover_smooth_cycles(smooth_root)
    if not items:
        msg = f"No smoothed cycle CSV files found under '{smooth_root}'."
        if parent is not None:
            messagebox.showinfo("Smoothed GCD Cycle Viewer", msg, parent=parent)
        else:
            print(msg)
        return

    label_to_path = {lbl: path for lbl, _, path in items}
    labels = list(label_to_path.keys())

    by_folder: Dict[str, List[Tuple[str, str]]] = {}
    folder_order: List[str] = []
    for lbl, fld, path in items:
        if fld not in by_folder:
            folder_order.append(fld)
            by_folder[fld] = []
        by_folder[fld].append((lbl, path))

    win = tk.Toplevel(parent) if parent is not None else tk.Tk()
    win.title("Smoothed GCD Cycle Viewer")
    win.configure(bg=_NB_BG)
    _center_window(win, 690, 440)
    win.minsize(640, 380)
    if parent is not None:
        win.transient(parent)

    mode_var = tk.StringVar(master=win, value="multi_rate")
    cycle1_var = tk.StringVar(master=win, value=labels[0])
    cycle2_var = tk.StringVar(master=win, value=labels[1] if len(labels) > 1 else labels[0])
    rate_var = tk.StringVar(master=win, value=folder_order[0])
    overlay_t0_var = tk.BooleanVar(master=win, value=True)

    # Neobrutalist Header Strip
    hdr = tk.Frame(win, bg=_NB_LAVENDER, highlightbackground=_NB_INK, highlightthickness=2)
    hdr.pack(fill=tk.X, padx=12, pady=(12, 8))
    tk.Label(
        hdr,
        text="●  SMOOTHED GCD CYCLE VIEWER",
        font=("Consolas", 10, "bold"),
        bg=_NB_LAVENDER,
        fg=_NB_INK,
        padx=10,
        pady=6,
    ).pack(side=tk.LEFT)

    # Main Neobrutalist Card
    card = tk.Frame(win, bg=_NB_CARD, highlightbackground=_NB_INK, highlightthickness=2, padx=12, pady=10)
    card.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))
    card.columnconfigure(1, weight=1)
    card.rowconfigure(2, weight=1)

    pad = {"padx": 8, "pady": 6}

    tk.Label(card, text="Viewing Mode:", bg=_NB_CARD, fg=_NB_INK, font=("Segoe UI", 9, "bold")).grid(
        row=0, column=0, sticky="w", **pad
    )
    mode_frame = tk.Frame(card, bg=_NB_CARD)
    mode_frame.grid(row=0, column=1, sticky="w", **pad)
    for txt, val in [
        ("Multi-Cycle (Single Rate)", "multi_rate"),
        ("One at a Time", "single"),
        ("Compare Side-by-Side", "compare"),
    ]:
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
        ).pack(side="left", padx=(0, 10))

    # --- Single / Compare widgets ---
    lbl_c1 = tk.Label(card, text="Smooth Cycle A:", bg=_NB_CARD, fg=_NB_INK, font=("Segoe UI", 9, "bold"))
    combo1 = ttk.Combobox(card, textvariable=cycle1_var, values=labels, state="readonly", width=44)

    lbl_c2 = tk.Label(card, text="Smooth Cycle B:", bg=_NB_CARD, fg=_NB_INK, font=("Segoe UI", 9, "bold"))
    combo2 = ttk.Combobox(card, textvariable=cycle2_var, values=labels, state="readonly", width=44)

    # --- Multi-cycle single-rate widgets ---
    lbl_rate = tk.Label(card, text="Current Density:", bg=_NB_CARD, fg=_NB_INK, font=("Segoe UI", 9, "bold"))
    rate_combo = ttk.Combobox(card, textvariable=rate_var, values=folder_order, state="readonly", width=20)

    lbl_multi = tk.Label(card, text="Select Cycles:", bg=_NB_CARD, fg=_NB_INK, font=("Segoe UI", 9, "bold"))
    multi_frame = tk.Frame(card, bg=_NB_CARD)
    multi_lb = tk.Listbox(
        multi_frame,
        selectmode=tk.EXTENDED,
        height=7,
        font=("Consolas", 9),
        bg=_NB_BG,
        fg=_NB_INK,
        selectbackground=_NB_CYAN,
        selectforeground=_NB_INK,
        highlightthickness=2,
        highlightbackground=_NB_INK,
        highlightcolor=_NB_INK,
        relief=tk.FLAT,
    )
    multi_lb.pack(side="left", fill="both", expand=True)
    multi_sb = ttk.Scrollbar(multi_frame, orient="vertical", command=multi_lb.yview)
    multi_sb.pack(side="right", fill="y")
    multi_lb.configure(yscrollcommand=multi_sb.set)

    multi_opts_frame = tk.Frame(card, bg=_NB_CARD)
    ttk.Button(
        multi_opts_frame,
        text="Select All",
        style="Cyan.TButton" if parent is not None else "TButton",
        command=lambda: multi_lb.selection_set(0, tk.END),
    ).pack(side="left", padx=(0, 6))
    ttk.Button(
        multi_opts_frame,
        text="Clear",
        command=lambda: multi_lb.selection_clear(0, tk.END),
    ).pack(side="left", padx=(0, 12))
    ttk.Checkbutton(
        multi_opts_frame,
        text="Overlay from t = 0 s",
        variable=overlay_t0_var,
    ).pack(side="left")

    def _populate_rate_cycles(*_):
        multi_lb.delete(0, tk.END)
        cur_fld = rate_var.get()
        for lbl, _ in by_folder.get(cur_fld, []):
            multi_lb.insert(tk.END, lbl)
        multi_lb.selection_set(0, tk.END)

    rate_combo.bind("<<ComboboxSelected>>", _populate_rate_cycles)
    _populate_rate_cycles()

    def _on_mode_change(*_):
        m = mode_var.get()
        for w in (lbl_c1, combo1, lbl_c2, combo2, lbl_rate, rate_combo, lbl_multi, multi_frame, multi_opts_frame):
            w.grid_remove()

        if m == "multi_rate":
            lbl_rate.grid(row=1, column=0, sticky="w", **pad)
            rate_combo.grid(row=1, column=1, sticky="w", **pad)
            lbl_multi.grid(row=2, column=0, sticky="nw", **pad)
            multi_frame.grid(row=2, column=1, sticky="nsew", **pad)
            multi_opts_frame.grid(row=3, column=1, sticky="w", **pad)
        elif m == "single":
            lbl_c1.grid(row=1, column=0, sticky="w", **pad)
            combo1.grid(row=1, column=1, sticky="ew", **pad)
        else:
            lbl_c1.grid(row=1, column=0, sticky="w", **pad)
            combo1.grid(row=1, column=1, sticky="ew", **pad)
            lbl_c2.grid(row=2, column=0, sticky="nw", **pad)
            combo2.grid(row=2, column=1, sticky="new", **pad)

    mode_var.trace_add("write", _on_mode_change)
    _on_mode_change()

    def _on_plot():
        m = mode_var.get()
        try:
            if m == "multi_rate":
                cur_fld = rate_var.get()
                entries = by_folder.get(cur_fld, [])
                sel_idx = list(multi_lb.curselection())
                chosen = [entries[i] for i in sel_idx if 0 <= i < len(entries)]
                plot_multi_cycle_single_rate(
                    chosen,
                    rate_label=cur_fld,
                    overlay_from_zero=bool(overlay_t0_var.get()),
                    show=True,
                    parent=win,
                )
            elif m == "single":
                c1 = cycle1_var.get()
                plot_single_smooth_cycle(label_to_path[c1], title=c1, show=True, parent=win)
            else:
                c1 = cycle1_var.get()
                c2 = cycle2_var.get()
                plot_compare_smooth_cycles(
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
    default_smooth_dir = r"/path/to/GCD/output/GCD_analyzed"
    launch_smooth_viewer(default_smooth_dir)