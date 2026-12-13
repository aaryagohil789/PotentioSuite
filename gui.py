# Copyright (C) 2026 Aarya Nilesh Gohil
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import ctypes
import json
import os
import shutil
import sys
import tempfile

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

# Enable Windows DPI awareness and set AppUserModelID before creating Tk root
if sys.platform == "win32":
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PotentioSuite.CVGCDAnalyzer.1.0")
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cv_smoothener_analyzer as core

dunn_import_err = None
try:
    import dunn_deconvolution as dunn_mod
except Exception as _dunn_exc:
    dunn_mod = None
    dunn_import_err = f"{type(_dunn_exc).__name__}: {_dunn_exc}"

try:
    import gcd_merger
except Exception:
    gcd_merger = None

try:
    import gcd_smoothener_analyzer as gcd_core
except Exception:
    gcd_core = None

try:
    import gcd_pipeline as gcd_pipe
except Exception:
    gcd_pipe = None

try:
    import gcd_smooth_viewer
except Exception:
    gcd_smooth_viewer = None

try:
    import gcd_merger_viewer
except Exception:
    gcd_merger_viewer = None


# =====================================================================
# APP ICON HELPER (PotentioSuite.png -> Tk PhotoImage + Windows .ico)
# =====================================================================
def resolve_asset_path(filename: str) -> str:
    """Locate an asset next to gui.py, in the current working directory, or in PyInstaller _MEIPASS."""
    candidates = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        candidates.append(os.path.join(sys._MEIPASS, filename))
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(script_dir, filename))
    candidates.append(os.path.join(os.getcwd(), filename))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return ""


def apply_app_icon(root: tk.Tk, icon_filename: str = "PotentioSuite.png"):
    """
    Applies the application icon to the main window, taskbar, and all child Toplevel dialogs.
    Resizes oversized PNGs (e.g., 2048x2048) to crisp 32x32 / 64x64 PhotoImages for Tk and
    explicitly sets both iconbitmap(ico) and iconbitmap(default=ico) on Windows.
    Returns retained PhotoImage references to prevent garbage collection.
    """
    stem = os.path.splitext(icon_filename)[0]
    png_path = resolve_asset_path(icon_filename)
    ico_path = resolve_asset_path(f"{stem}.ico")

    if sys.platform == "win32":
        if not ico_path and png_path:
            candidate_ico = os.path.splitext(png_path)[0] + ".ico"
            try:
                from PIL import Image

                with Image.open(png_path) as im:
                    im = im.convert("RGBA")
                    im.save(
                        candidate_ico,
                        format="ICO",
                        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
                    )
                ico_path = candidate_ico
            except Exception:
                ico_path = ""

        if ico_path and os.path.isfile(ico_path):
            try:
                root.iconbitmap(ico_path)
            except Exception:
                pass
            try:
                root.iconbitmap(default=ico_path)
            except Exception:
                pass
            # Explicitly push sharp ICON_BIG (taskbar/Alt-Tab) and ICON_SMALL (titlebar) via Win32
            try:
                root.update_idletasks()
                hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
                IMAGE_ICON = 1
                LR_LOADFROMFILE = 0x00000010
                WM_SETICON = 0x0080
                ICON_SMALL = 0
                ICON_BIG = 1
                hicon_big = ctypes.windll.user32.LoadImageW(
                    0, ico_path, IMAGE_ICON, 64, 64, LR_LOADFROMFILE
                )
                hicon_small = ctypes.windll.user32.LoadImageW(
                    0, ico_path, IMAGE_ICON, 32, 32, LR_LOADFROMFILE
                )
                if hicon_big:
                    ctypes.windll.user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)
                if hicon_small:
                    ctypes.windll.user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)
            except Exception:
                pass
            # On Windows, calling iconphoto() after iconbitmap() can reset the taskbar icon
            # back to Tk's default blue feather. Return early when .ico is applied cleanly.
            return [ico_path]

    photo_refs = []
    if png_path and os.path.isfile(png_path):
        try:
            from PIL import Image, ImageTk

            with Image.open(png_path) as im:
                im = im.convert("RGBA")
                for sz in (64, 32):
                    resized = im.resize((sz, sz), Image.LANCZOS)
                    photo_refs.append(ImageTk.PhotoImage(resized, master=root))
            if photo_refs:
                root.iconphoto(True, *photo_refs)
        except Exception:
            try:
                ref = tk.PhotoImage(file=png_path, master=root)
                photo_refs = [ref]
                root.iconphoto(True, ref)
            except Exception:
                photo_refs = []

    return photo_refs


def load_scaled_logo(root: tk.Tk, filename: str = "PotentioSuite.png", size: int = 160):
    """Load and resize PotentioSuite.png for display inside Tk labels (Home screen & header)."""
    png_path = resolve_asset_path(filename)
    if not png_path or not os.path.isfile(png_path):
        return None
    try:
        from PIL import Image, ImageTk

        with Image.open(png_path) as im:
            im = im.convert("RGBA").resize((size, size), Image.LANCZOS)
            return ImageTk.PhotoImage(im, master=root)
    except Exception:
        return None


# =====================================================================
# NEOBRUTALIST MULTI-COLOR PALETTE & SUBTLE SCALING HELPERS
# =====================================================================
THEME = {
    "bg": "#FAF9F6",            # Warm cream canvas
    "card_white": "#FFFFFF",    # Pure white card surface
    "ink": "#121212",           # Stark ink-black borders & primary text
    "muted": "#5A5A5A",         # Secondary label text
    "lime": "#B4F83D",          # Primary action CTA (Run button / active tab)
    "lime_hover": "#9EE622",
    "cyan": "#A8E6FF",          # Sky cyan accent (header badge / secondary tools)
    "cyan_soft": "#E6F7FF",
    "lavender": "#C8C6FF",      # Periwinkle lavender accent (GCD tools / hover)
    "lavender_soft": "#F1F0FF",
    "yellow": "#FFE875",        # Warm amber-yellow (table headers / pressed state)
    "peach": "#FFBE98",         # Warm coral-peach (parameters card header)
    "rose": "#FFC6D9",          # Pastel rose (edit card header)
    "dark_bar": "#121212",      # Bottom status bar
}

PLOT_PALETTE = [
    "#121212",  # Ink black
    "#6C5CE7",  # Royal lavender
    "#008B9E",  # Deep cyan-teal
    "#E15F41",  # Coral terracotta
    "#5FA300",  # Leaf green
    "#D99B00",  # Ochre gold
    "#D63074",  # Magenta rose
    "#1F4E8C",  # Deep cobalt blue
    "#8E44AD",  # Rich amethyst
    "#00A878",  # Emerald jade
    "#C0392B",  # Crimson red
    "#795548",  # Warm espresso brown
    "#2C7BB6",  # Steel azure
    "#E67E22",  # Burnt tangerine
]


def get_curve_color(idx: int, total: int = 0) -> str:
    """Return a high-contrast color; uses curated palette up to 14 curves, then perceptually spaced hues."""
    if idx < len(PLOT_PALETTE):
        return PLOT_PALETTE[idx]
    cmap = plt.get_cmap("turbo")
    # Spread overflow indices across [0.08, 0.92] using golden-ratio stepping to avoid adjacent collisions
    pos = 0.08 + 0.84 * (((idx - len(PLOT_PALETTE)) * 0.61803398875) % 1.0)
    r, g, b, _ = cmap(pos)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def compute_ui_scale(root: tk.Tk) -> float:
    """Compute a subtle scaling factor for 100%-scaled Windows monitors."""
    screen_w = root.winfo_screenwidth()
    if screen_w >= 2560:
        return 1.20
    if screen_w >= 1920:
        return 1.12
    return 1.0


def apply_modern_brutalist_theme(root: tk.Tk, scale: float) -> dict:
    """Configure ttk styles and fonts with compact proportions and multi-color accents."""
    root.configure(bg=THEME["bg"])

    base_sz = int(round(9.5 * scale))
    bold_sz = int(round(9.5 * scale))
    header_sz = int(round(11 * scale))
    title_sz = int(round(12.5 * scale))
    mono_sz = int(round(9 * scale))

    fonts = {
        "base": ("Segoe UI", base_sz),
        "bold": ("Segoe UI", bold_sz, "bold"),
        "header": ("Segoe UI", header_sz, "bold"),
        "title": ("Segoe UI", title_sz, "bold"),
        "mono": ("Consolas", mono_sz),
        "mono_bold": ("Consolas", mono_sz, "bold"),
    }

    root.option_add("*Font", fonts["base"])
    root.option_add("*TCombobox*Listbox.font", fonts["base"])
    root.option_add("*TCombobox*Listbox.background", THEME["card_white"])
    root.option_add("*TCombobox*Listbox.foreground", THEME["ink"])
    root.option_add("*TCombobox*Listbox.selectBackground", THEME["cyan"])
    root.option_add("*TCombobox*Listbox.selectForeground", THEME["ink"])

    style = ttk.Style(root)
    style.theme_use("clam")

    pad_x = int(round(8 * scale))
    pad_y = int(round(3 * scale))

    style.configure("TFrame", background=THEME["bg"])
    style.configure("Card.TFrame", background=THEME["card_white"])
    style.configure("TPanedwindow", background=THEME["bg"])
    style.configure("Sash", sashthickness=5, gripcount=0, background=THEME["bg"])

    style.configure("TLabel", background=THEME["bg"], foreground=THEME["ink"], font=fonts["base"])
    style.configure("Card.TLabel", background=THEME["card_white"], foreground=THEME["ink"], font=fonts["base"])
    style.configure("CardBold.TLabel", background=THEME["card_white"], foreground=THEME["ink"], font=fonts["bold"])
    style.configure("Muted.TLabel", background=THEME["bg"], foreground=THEME["muted"], font=fonts["mono"])
    style.configure("Brand.TLabel", background=THEME["bg"], foreground=THEME["ink"], font=fonts["title"])

    style.configure(
        "TLabelframe",
        background=THEME["card_white"],
        bordercolor=THEME["ink"],
        darkcolor=THEME["ink"],
        lightcolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
    )
    style.configure(
        "TLabelframe.Label",
        background=THEME["peach"],
        foreground=THEME["ink"],
        font=fonts["bold"],
        padding=(6, 1),
    )

    style.configure(
        "Tools.TLabelframe",
        background=THEME["card_white"],
        bordercolor=THEME["ink"],
        darkcolor=THEME["ink"],
        lightcolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
    )
    style.configure(
        "Tools.TLabelframe.Label",
        background=THEME["lavender"],
        foreground=THEME["ink"],
        font=fonts["bold"],
        padding=(6, 1),
    )

    style.configure(
        "Guide.TLabelframe",
        background=THEME["card_white"],
        bordercolor=THEME["ink"],
        darkcolor=THEME["ink"],
        lightcolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
    )
    style.configure(
        "Guide.TLabelframe.Label",
        background=THEME["cyan"],
        foreground=THEME["ink"],
        font=fonts["bold"],
        padding=(6, 1),
    )

    style.configure(
        "Edit.TLabelframe",
        background=THEME["card_white"],
        bordercolor=THEME["ink"],
        darkcolor=THEME["ink"],
        lightcolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
    )
    style.configure(
        "Edit.TLabelframe.Label",
        background=THEME["rose"],
        foreground=THEME["ink"],
        font=fonts["bold"],
        padding=(6, 1),
    )

    style.configure(
        "TButton",
        background=THEME["card_white"],
        foreground=THEME["ink"],
        bordercolor=THEME["ink"],
        darkcolor=THEME["ink"],
        lightcolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
        font=fonts["bold"],
        padding=(pad_x, pad_y),
    )
    style.map(
        "TButton",
        background=[("disabled", "#EAE8E3"), ("pressed", THEME["yellow"]), ("active", THEME["cyan"])],
        foreground=[("disabled", "#8C8C8C"), ("active", THEME["ink"])],
    )

    style.configure(
        "Primary.TButton",
        background=THEME["lime"],
        foreground=THEME["ink"],
        bordercolor=THEME["ink"],
        darkcolor=THEME["ink"],
        lightcolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
        font=fonts["bold"],
        padding=(int(round(12 * scale)), pad_y),
    )
    style.map(
        "Primary.TButton",
        background=[("disabled", "#D8E8B8"), ("pressed", THEME["yellow"]), ("active", THEME["lime_hover"])],
        foreground=[("disabled", "#6E7A58"), ("active", THEME["ink"])],
    )

    style.configure(
        "Lavender.TButton",
        background=THEME["lavender_soft"],
        foreground=THEME["ink"],
        bordercolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
        font=fonts["bold"],
        padding=(pad_x, pad_y),
    )
    style.map(
        "Lavender.TButton",
        background=[("disabled", "#EAE8E3"), ("active", THEME["lavender"])],
    )

    style.configure(
        "Cyan.TButton",
        background=THEME["cyan_soft"],
        foreground=THEME["ink"],
        bordercolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
        font=fonts["bold"],
        padding=(pad_x, pad_y),
    )
    style.map(
        "Cyan.TButton",
        background=[("disabled", "#EAE8E3"), ("active", THEME["cyan"])],
    )

    style.configure(
        "TEntry",
        fieldbackground=THEME["card_white"],
        foreground=THEME["ink"],
        bordercolor=THEME["ink"],
        darkcolor=THEME["ink"],
        lightcolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
        padding=(4, 2),
    )
    style.map(
        "TEntry",
        fieldbackground=[("disabled", "#ECEAE4")],
        foreground=[("disabled", "#8A8A8A")],
    )

    style.configure(
        "TCombobox",
        fieldbackground=THEME["card_white"],
        background=THEME["cyan"],
        foreground=THEME["ink"],
        bordercolor=THEME["ink"],
        darkcolor=THEME["ink"],
        lightcolor=THEME["ink"],
        arrowcolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
        padding=(4, 2),
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", THEME["card_white"]), ("disabled", "#ECEAE4")],
        background=[("disabled", "#DCDAD4"), ("active", THEME["yellow"])],
        foreground=[("disabled", "#8A8A8A")],
    )

    style.configure(
        "TCheckbutton",
        background=THEME["card_white"],
        foreground=THEME["ink"],
        font=fonts["base"],
        indicatorcolor=THEME["card_white"],
        indicatordiameter=int(round(12 * scale)),
    )
    style.map(
        "TCheckbutton",
        indicatorcolor=[("selected", THEME["lime"]), ("disabled", "#DCDAD4")],
        background=[("active", THEME["card_white"])],
        foreground=[("disabled", "#8A8A8A")],
    )

    style.configure(
        "TRadiobutton",
        background=THEME["bg"],
        foreground=THEME["ink"],
        font=fonts["base"],
        indicatorcolor=THEME["card_white"],
        indicatordiameter=int(round(12 * scale)),
    )
    style.map(
        "TRadiobutton",
        indicatorcolor=[("selected", THEME["cyan"])],
        background=[("active", THEME["bg"])],
    )

    style.configure(
        "TNotebook",
        background=THEME["bg"],
        bordercolor=THEME["ink"],
        borderwidth=2,
        tabmargins=[0, 0, 0, 0],
    )
    style.configure(
        "TNotebook.Tab",
        background=THEME["card_white"],
        foreground=THEME["ink"],
        bordercolor=THEME["ink"],
        borderwidth=2,
        font=fonts["bold"],
        padding=(int(round(10 * scale)), int(round(4 * scale))),
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", THEME["cyan"]), ("active", THEME["yellow"])],
        foreground=[("selected", THEME["ink"])],
    )

    style.configure(
        "Treeview",
        background=THEME["card_white"],
        fieldbackground=THEME["card_white"],
        foreground=THEME["ink"],
        bordercolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
        font=fonts["mono"],
        rowheight=int(round(22 * scale)),
    )
    style.configure(
        "Treeview.Heading",
        background=THEME["yellow"],
        foreground=THEME["ink"],
        bordercolor=THEME["ink"],
        borderwidth=2,
        relief="solid",
        font=fonts["bold"],
        padding=(4, 4),
    )
    style.map(
        "Treeview",
        background=[("selected", THEME["cyan"])],
        foreground=[("selected", THEME["ink"])],
    )

    style.configure("TSeparator", background=THEME["ink"])

    return fonts


def configure_adaptive_combobox(combo: ttk.Combobox, min_closed_width: int, fonts: dict, max_closed_width: int = 56) -> None:
    """
    Size the closed combobox wide enough to display complete labels without clipping
    and dynamically expand the dropdown popup listbox to fit the longest option.
    """
    vals = list(combo.cget("values") or [])
    longest = max((len(str(v)) for v in vals), default=min_closed_width)
    combo.configure(width=max(min_closed_width, min(longest + 2, max_closed_width)))

    def _widen_popdown(_event=None):
        try:
            popdown = combo.tk.call("ttk::combobox::PopdownWindow", str(combo))
            lb_path = f"{popdown}.f.l"
            cur_vals = list(combo.cget("values") or [])
            req_chars = max((len(str(v)) for v in cur_vals), default=24) + 5
            combo.tk.call(lb_path, "configure", "-width", req_chars, "-font", fonts["base"])
        except Exception:
            pass

    combo.bind("<Button-1>", _widen_popdown, add="+")
    combo.bind("<Down>", _widen_popdown, add="+")

    tip_win = {"win": None}

    def _show_tip(_event=None):
        txt = str(combo.get() or "").strip()
        if not txt or tip_win["win"] is not None:
            return
        tw = tk.Toplevel(combo)
        tw.wm_overrideredirect(True)
        tw.attributes("-topmost", True)
        x = combo.winfo_rootx()
        y = combo.winfo_rooty() + combo.winfo_height() + 4
        tw.wm_geometry(f"+{x}+{y}")
        tk.Label(
            tw,
            text=txt,
            bg=THEME["yellow"],
            fg=THEME["ink"],
            font=fonts["mono_bold"],
            bd=2,
            relief="solid",
            padx=8,
            pady=3,
        ).pack()
        tip_win["win"] = tw

    def _hide_tip(_event=None):
        if tip_win["win"] is not None:
            try:
                tip_win["win"].destroy()
            except Exception:
                pass
            tip_win["win"] = None

    combo.bind("<Enter>", _show_tip, add="+")
    combo.bind("<Leave>", _hide_tip, add="+")
    combo.bind("<Button-1>", _hide_tip, add="+")


def expand_viewer_toplevels(root: tk.Tk, existing_children: set) -> None:
    """
    Resize newly opened viewer Toplevel windows so they open large enough
    to display all controls, options, and plots comfortably without maximizing.
    """
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    target_w = max(1180, int(round(screen_w * 0.86)))
    target_h = max(760, int(round(screen_h * 0.84)))
    pos_x = max(20, (screen_w - target_w) // 2)
    pos_y = max(20, (screen_h - target_h) // 2)

    for child in root.winfo_children():
        if isinstance(child, tk.Toplevel) and str(child) not in existing_children:
            try:
                child.geometry(f"{target_w}x{target_h}+{pos_x}+{pos_y}")
                child.minsize(min(1100, target_w), min(700, target_h))
                child.update_idletasks()
            except Exception:
                pass


USER_STATE_FILE = os.path.join(os.path.expanduser("~"), ".electrochem_analyzer_state.json")
MASS_MISSING_MSG = "This cannot be calculated since mass loading wasn't entered"


def load_user_state() -> dict:
    """Load per-user remembered paths and last-selected mode from home directory."""
    if not os.path.isfile(USER_STATE_FILE):
        return {}
    try:
        with open(USER_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_user_state(updates: dict) -> None:
    """Merge updates into ~/.electrochem_analyzer_state.json safely."""
    state = load_user_state()
    state.update({k: v for k, v in updates.items() if v is not None})
    try:
        with open(USER_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception:
        pass


FILE_MODE_LABELS = {
    "Auto (Excel first, CSV/TXT fallback)": "auto",
    "Excel only (.xlsx / .xls)": "excel",
    "CSV / TXT only": "text",
}

CELL_CONFIG_LABELS = {
    "3-Electrode (1x)": "3-electrode",
    "2-Electrode Symmetric (4x)": "2-electrode",
}

CV_WORKFLOW_LABELS = {
    "Smooth & Capacitance (Standard CV)": "standard_cv",
    "Dunn's Deconvolution (k1 / k2)": "dunn_deconvolution",
}

DUNN_MODEL_FALLBACK = {
    "Standard Two-Term Dunn (k1*v + k2*v^0.5)": "standard_2term",
    "Modified 3-Term Dunn - Lag (k1*v + k2*v^0.5 + k3*v^1.5)": "modified_3term_lag",
    "Modified 3-Term Dunn - Intercept (k0 + k1*v + k2*v^0.5)": "modified_3term_intercept",
    "Variable-Exponent Dunn (k1*v + k2*v^b)": "variable_exponent",
    "Modified Trasatti Charge (Q_cap + k*v^-0.5 + k_lag*v^0.5)": "trasatti_charge",
}

GCD_WORKFLOW_LABELS = {
    "Merge & Smooth (Pipeline)": "merge_and_analyze",
    "Merge Only (Raw -> Merged)": "merge_only",
    "Smoothen & Analyze Only (Merged / Direct)": "analyze_only",
}

CV_TABLE_COLS_3E = ("Scan Rate", "Scan", "V_min (V)", "V_max (V)", "dV (V)", "Area IdV (A*V)", "Cs (F/g)")
CV_TABLE_COLS_2E = ("Scan Rate", "Scan", "V_min (V)", "V_max (V)", "dV (V)", "Area IdV (A*V)", "C_cell (F/g)", "C_electrode (F/g)")

DUNN_TABLE_COLS = (
    "Scan Rate",
    "Scan Rate (mV/s)",
    "Common Window (V)",
    "Total Area (A*V)",
    "Capacitive Area (A*V)",
    "Diffusion Area (A*V)",
    "Capacitive (%)",
    "Diffusion (%)",
    "Mean R2 (Anod)",
    "Mean R2 (Cath)",
    "b (Anod / Cath)",
)

GCD_SMOOTH_COLS_3E = ("Folder", "Cycle", "V_min (V)", "V_max (V)", "t_d (s)", "IR Drop (V)", "CE (%)", "Cs (F/g)", "E (Wh/kg)", "P (W/kg)")
GCD_SMOOTH_COLS_2E = ("Folder", "Cycle", "V_min (V)", "V_max (V)", "t_d (s)", "IR Drop (V)", "CE (%)", "C_cell (F/g)", "C_electrode (F/g)", "E (Wh/kg)", "P (W/kg)")

GCD_MERGE_COLS = ("Folder", "Cycle", "Charge pts", "Dis pts", "Total (s)", "IR Drop (V)", "Merged CSV")

RECOMMENDED_STRUCTURE_TEXT = (
    "Recommended Folder Structure (Outputs saved under <Input_Folder>/output/):\n"
    "  CV_Folder/\n"
    "    ├── 5mV.xlsx, 10mV.xlsx ...    <-- Raw CV files\n"
    "    └── output/\n"
    "         ├── CV_analyzed/          <-- CV_Output_Summary.csv, smoothed & raw curves\n"
    "         └── Dunn_deconvolution/   <-- dunn_deconvolution_summary.csv, curves & profiles\n"
    "  GCD/\n"
    "    ├── 0.5/                       <-- Current density folder (Charge/Discharge or 1.txt, 2.txt)\n"
    "    ├── 1.0/\n"
    "    └── output/\n"
    "         ├── GCD_merged/           <-- Merged cycle CSVs (0.5/1.csv, 2.csv ...)\n"
    "         └── GCD_analyzed/         <-- Smoothed curves (*_smooth.csv) + batch summaries"
)


def derive_gcd_paths(selected_path: str):
    """
    Derive raw_gcd_dir, merged_dir, and analyzed_dir from a chosen folder or file.
    Outputs always live inside <raw_gcd_dir>/output/GCD_merged and <raw_gcd_dir>/output/GCD_analyzed.
    """
    base_dir = os.path.dirname(selected_path) if os.path.isfile(selected_path) else selected_path
    base_dir = os.path.abspath(base_dir)

    # If the user selected a folder or file inside .../output[/GCD_merged|/GCD_analyzed/...],
    # walk back up to the parent input folder above "output".
    probe = base_dir
    input_root = None
    for _ in range(4):
        low = os.path.basename(probe).strip().lower()
        parent = os.path.dirname(probe)
        if low == "output" and parent and parent != probe:
            input_root = parent
            break
        if low in {"gcd_merged", "gcd_analyzed"} and os.path.basename(parent).strip().lower() == "output":
            grandparent = os.path.dirname(parent)
            if grandparent and grandparent != parent:
                input_root = grandparent
                break
        if not parent or parent == probe:
            break
        probe = parent

    if input_root is None:
        # Support selecting a project root that contains a "GCD" subfolder
        gcd_sub = os.path.join(base_dir, "GCD")
        if os.path.basename(base_dir).strip().lower() != "gcd" and os.path.isdir(gcd_sub):
            input_root = gcd_sub
        elif os.path.basename(base_dir).strip().lower() in {"gcd_merged", "gcd_analyzed"}:
            # Legacy sibling layout fallback
            sib_gcd = os.path.join(os.path.dirname(base_dir), "GCD")
            input_root = sib_gcd if os.path.isdir(sib_gcd) else os.path.dirname(base_dir)
        else:
            input_root = base_dir

    raw_gcd_dir = input_root
    out_root = os.path.join(raw_gcd_dir, "output")
    merged_dir = os.path.join(out_root, "GCD_merged")
    analyzed_dir = os.path.join(out_root, "GCD_analyzed")
    return raw_gcd_dir, merged_dir, analyzed_dir


def run_single_cv_file_batch(cfg: dict, callbacks: dict):
    """
    Process and export only a single selected CV file while reusing core.process_cv_batch.
    Copies only the selected file into an isolated temp directory, runs batch smoothing,
    and writes any exported CSVs for that single file back into its original directory.
    """
    src_file = cfg["folder_path"]
    dest_dir = os.path.dirname(src_file)
    base_name = os.path.basename(src_file)
    stem = os.path.splitext(base_name)[0]

    tmp_dir = tempfile.mkdtemp(prefix="cv_single_")
    try:
        shutil.copy2(src_file, os.path.join(tmp_dir, base_name))
        parsed, errors, _, _ = core.process_cv_batch(
            folder_path=tmp_dir,
            mass_g=cfg["mass_g"],
            scan_index=cfg["scan_idx"],
            v_min_limit=cfg["v_min_lim"],
            v_max_limit=cfg["v_max_lim"],
            grid_points=cfg["grid_pts"],
            s_cath_weight=cfg["s_cath"],
            s_anod_weight=cfg["s_anod"],
            save_csvs=cfg["save_csvs"],
            file_mode="auto",
            cell_config=cfg["cell_config"],
            ui_callbacks=callbacks,
        )

        if cfg["save_csvs"]:
            tmp_out_dir = os.path.join(tmp_dir, "output", "CV_analyzed")
            dest_out_dir = os.path.join(dest_dir, "output", "CV_analyzed")
            os.makedirs(dest_out_dir, exist_ok=True)
            if os.path.isdir(tmp_out_dir):
                for fname in os.listdir(tmp_out_dir):
                    src_out = os.path.join(tmp_out_dir, fname)
                    if not os.path.isfile(src_out):
                        continue
                    if fname.lower().startswith("cv_output_summary") or fname.lower().startswith("cv_metrics_summary"):
                        ext = os.path.splitext(fname)[1]
                        dst_name = f"{stem}_{os.path.splitext(fname)[0]}{ext}"
                    else:
                        dst_name = fname
                    shutil.copy2(src_out, os.path.join(dest_out_dir, dst_name))

        return parsed, errors, f"Single CV File ({base_name})"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _validate_merged_input_dir(target_path: str):
    """
    Verify that Smoothen & Analyze Only is given either:
      - merged cycle CSV file(s) containing a 'Segment' column, OR
      - direct/repeated-header cycle file(s) (.txt, .csv, .xlsx, .xls) containing stacked
        charge & discharge blocks.
    """
    supported_exts = {".csv", ".txt", ".xlsx", ".xls"}
    candidates = []

    def _is_valid_candidate(fname: str) -> bool:
        low = fname.lower()
        ext = os.path.splitext(low)[1]
        if ext not in supported_exts:
            return False
        if (
            low.endswith("_smooth.csv")
            or low.startswith("gcd_batch_summary")
            or low.startswith("gcd_rate_capability_summary")
            or low.startswith("gcd_output_smoothed_curves")
        ):
            return False
        return True

    if os.path.isfile(target_path):
        if _is_valid_candidate(os.path.basename(target_path)):
            candidates.append(target_path)
    elif os.path.isdir(target_path):
        for entry in os.listdir(target_path):
            full = os.path.join(target_path, entry)
            if os.path.isfile(full) and _is_valid_candidate(entry):
                candidates.append(full)
            elif os.path.isdir(full) and entry.strip().lower() != "output":
                for sub_entry in os.listdir(full):
                    sub_full = os.path.join(full, sub_entry)
                    if os.path.isfile(sub_full) and _is_valid_candidate(sub_entry):
                        candidates.append(sub_full)

    if not candidates:
        raise ValueError(
            "Smoothen & Analyze Only requires merged cycle CSV files (e.g., 1.csv inside GCD_merged) "
            "or direct/repeated-header cycle files (.txt / .xlsx / .csv).\n"
            "If you have separate unmerged Charge and Discharge files, run 'Merge Only' or 'Merge & Smooth (Pipeline)' first."
        )

    has_direct_or_txt = any(os.path.splitext(p)[1].lower() in {".txt", ".xlsx", ".xls"} for p in candidates)
    if has_direct_or_txt:
        return

    csv_first = candidates[0]
    if gcd_core is not None and hasattr(gcd_core, "_split_repeated_header_blocks"):
        if len(gcd_core._split_repeated_header_blocks(csv_first)) >= 2:
            return

    sample_df = pd.read_csv(csv_first, nrows=5)
    norm_cols = {str(c).strip().lower() for c in sample_df.columns}
    if "segment" not in norm_cols:
        raise ValueError(
            f"'{os.path.basename(csv_first)}' is neither a merged cycle CSV (missing 'Segment' column) "
            "nor a multi-block repeated-header file.\n"
            "Please select your 'GCD_merged' folder or run 'Merge & Smooth (Pipeline)' first."
        )


def run_gcd_full_workflow(cfg: dict):
    """
    Execute any GCD workflow:
      - 'merge_only': pairs raw Charge/Discharge or repeated-header files into GCD_merged
      - 'analyze_only': accepts merged cycle CSVs or direct/repeated-header cycle files (input_mode='auto')
      - 'merge_and_analyze': runs full Merge -> Smoothen & Analyze pipeline
    Viewers are strictly disabled here so they only open on explicit user button click.
    """
    workflow = cfg["gcd_workflow"]
    selected_path = cfg["folder_path"]
    raw_gcd_dir, merged_dir, analyzed_dir = derive_gcd_paths(selected_path)
    skip_first = bool(cfg.get("gcd_skip_first", False))
    cell_cfg = cfg.get("cell_config", "3-electrode")

    if workflow == "analyze_only":
        _validate_merged_input_dir(selected_path)

    if os.path.isfile(selected_path) and workflow == "analyze_only":
        if gcd_core is None:
            raise ImportError("Could not import 'gcd_smoothener_analyzer.py'.")
        if cfg["save_csvs"]:
            os.makedirs(analyzed_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(selected_path))[0]
        file_cycles = gcd_core._load_all_cycle_segments_from_file(
            cycle_file=selected_path,
            v_min=cfg["gcd_v_min"],
            v_max=cfg["gcd_v_max"],
        )
        records = []
        for idx, (c_seg, d_seg, ir_est) in enumerate(file_cycles, start=1):
            cyc_label = stem if len(file_cycles) == 1 else f"{stem}_cyc{idx}"
            out_csv = os.path.join(analyzed_dir, f"{cyc_label}_smooth.csv")
            df_s, summary = gcd_core._smooth_and_analyze_from_segments(
                c_seg=c_seg,
                d_seg=d_seg,
                output_csv=out_csv if cfg["save_csvs"] else None,
                v_min=cfg["gcd_v_min"],
                v_max=cfg["gcd_v_max"],
                dt_resample=cfg["gcd_dt"],
                charge_knots_count=cfg["gcd_c_knots"],
                discharge_knots_count=cfg["gcd_d_knots"],
                mass_loading=cfg["mass_g"],
                charge_current_density=cfg["gcd_j_override"],
                discharge_current_density=cfg["gcd_j_override"],
                ir_drop_override=ir_est,
                cell_config=cell_cfg,
            )
            d_stats = summary.get("discharge", {})
            records.append(
                {
                    "folder": os.path.basename(os.path.dirname(selected_path)),
                    "cycle": cyc_label,
                    "cell_config": summary.get("cell_config", "3-Electrode"),
                    "source_file": selected_path,
                    "output_csv": out_csv if cfg["save_csvs"] else None,
                    "discharge_duration_s": d_stats.get("duration_s", 0.0),
                    "ir_drop_v": d_stats.get("ir_drop_v", 0.0),
                    "cell_capacitance": d_stats.get("cell_capacitance"),
                    "capacitance": d_stats.get("capacitance"),
                    "coulombic_efficiency_pct": summary.get("coulombic_efficiency_pct", 0.0),
                    "energy_wh_kg": summary.get("energy_wh_kg", d_stats.get("energy_wh_kg")),
                    "power_w_kg": summary.get("power_w_kg", d_stats.get("power_w_kg")),
                    "df_smooth": df_s,
                    "summary": summary,
                }
            )
        return {
            "kind": "analyzed",
            "records": records,
            "merged_items": [],
            "merged_dir": merged_dir,
            "analyzed_dir": analyzed_dir,
        }

    scan_dir_for_j = selected_path if (workflow == "analyze_only" and os.path.isdir(selected_path)) else raw_gcd_dir
    j_overrides = {}
    if cfg["gcd_j_override"] is not None and os.path.isdir(scan_dir_for_j):
        j_overrides = {
            d: cfg["gcd_j_override"]
            for d in os.listdir(scan_dir_for_j)
            if os.path.isdir(os.path.join(scan_dir_for_j, d))
        }

    analyzer_input_mode = "auto" if workflow == "analyze_only" else "merged"

    if gcd_pipe is not None:
        save_merged_flag = (
            bool(cfg.get("save_merged", cfg["save_csvs"]))
            if workflow == "merge_and_analyze"
            else (cfg["save_csvs"] if workflow == "merge_only" else True)
        )
        save_analyzed_flag = cfg["save_csvs"] if workflow in {"merge_and_analyze", "analyze_only"} else False

        pipe_cfg = dict(gcd_pipe.PIPELINE_CONFIG)
        pipe_cfg.update(
            {
                "pipeline_mode": workflow,
                "save_merged": save_merged_flag,
                "save_analyzed": save_analyzed_flag,
                "raw_gcd_dir": selected_path if workflow == "analyze_only" else raw_gcd_dir,
                "merged_dir": selected_path if workflow == "analyze_only" else merged_dir,
                "analyzed_dir": analyzed_dir,
                "merger_viewer_mode": None,
                "smooth_viewer_mode": None,
                "v_min": cfg["gcd_v_min"],
                "v_max": cfg["gcd_v_max"],
                "drop_duplicate_junction": cfg["gcd_drop_dup"],
                "input_mode": analyzer_input_mode,
                "dt_resample": cfg["gcd_dt"],
                "charge_knots_count": cfg["gcd_c_knots"],
                "discharge_knots_count": cfg["gcd_d_knots"],
                "mass_loading": cfg["mass_g"],
                "cell_config": cell_cfg,
                "skip_first_cycle": skip_first,
                "current_density_by_folder": j_overrides,
            }
        )
        out = gcd_pipe.run_gcd_pipeline(pipe_cfg)
        if workflow == "merge_only":
            merged_rows = []
            for j_label, cyc_idx, df_m, meta in (out.get("merged") or []):
                merged_rows.append(
                    {
                        "folder": j_label or "root",
                        "cycle": cyc_idx,
                        "charge_points": meta.get("charge_points", 0),
                        "discharge_points": meta.get("discharge_points", 0),
                        "total_duration_s": meta.get("total_duration_s", 0.0),
                        "ir_drop_v": meta.get("ir_drop_v", 0.0),
                        "merged_csv": (
                            os.path.join(merged_dir, j_label, f"{cyc_idx}.csv")
                            if j_label
                            else os.path.join(merged_dir, f"{cyc_idx}.csv")
                        ),
                        "df_merged": df_m,
                    }
                )
            return {
                "kind": "merged",
                "records": [],
                "merged_items": merged_rows,
                "merged_dir": merged_dir,
                "analyzed_dir": analyzed_dir,
            }

        records = out.get("analyzed") or []
        return {
            "kind": "analyzed",
            "records": records,
            "merged_items": [],
            "merged_dir": merged_dir,
            "analyzed_dir": analyzed_dir,
        }

    # Direct fallback if gcd_pipeline.py is absent
    if workflow == "merge_only":
        if gcd_merger is None:
            raise ImportError("Could not import 'gcd_merger.py'.")
        raw_merged = gcd_merger.merge_gcd_batch(
            input_dir=raw_gcd_dir,
            output_dir=merged_dir if cfg["save_csvs"] else None,
            v_min=cfg["gcd_v_min"],
            v_max=cfg["gcd_v_max"],
            drop_duplicate_junction=cfg["gcd_drop_dup"],
        )
        merged_rows = [
            {
                "folder": j_label or "root",
                "cycle": cyc_idx,
                "charge_points": meta.get("charge_points", 0),
                "discharge_points": meta.get("discharge_points", 0),
                "total_duration_s": meta.get("total_duration_s", 0.0),
                "ir_drop_v": meta.get("ir_drop_v", 0.0),
                "merged_csv": (
                    os.path.join(merged_dir, j_label, f"{cyc_idx}.csv")
                    if j_label
                    else os.path.join(merged_dir, f"{cyc_idx}.csv")
                ),
                "df_merged": df_m,
            }
            for j_label, cyc_idx, df_m, meta in raw_merged
        ]
        return {
            "kind": "merged",
            "records": [],
            "merged_items": merged_rows,
            "merged_dir": merged_dir,
            "analyzed_dir": analyzed_dir,
        }

    if gcd_core is None:
        raise ImportError("Could not import 'gcd_smoothener_analyzer.py'.")
    a_cfg = dict(gcd_core.CONFIG)
    a_cfg.update(
        {
            "input_mode": analyzer_input_mode,
            "input_dir": selected_path,
            "output_dir": analyzed_dir if cfg["save_csvs"] else None,
            "v_min": cfg["gcd_v_min"],
            "v_max": cfg["gcd_v_max"],
            "dt_resample": cfg["gcd_dt"],
            "charge_knots_count": cfg["gcd_c_knots"],
            "discharge_knots_count": cfg["gcd_d_knots"],
            "mass_loading": cfg["mass_g"],
            "cell_config": cell_cfg,
            "skip_first_cycle": skip_first,
            "current_density_by_folder": j_overrides,
            "viewer_mode": None,
        }
    )
    records = gcd_core.run_batch_smooth_and_analyze(a_cfg)
    return {
        "kind": "analyzed",
        "records": records,
        "merged_items": [],
        "merged_dir": merged_dir,
        "analyzed_dir": analyzed_dir,
    }


class CVIndividualSmoothingDialog(tk.Toplevel):
    """
    Interactive modal dialog to tune Cathodic & Anodic smoothing weights
    individually for each scan rate in Standard CV or Dunn's Deconvolution mode.
    """

    def __init__(
        self,
        parent,
        results: list,
        per_rate_weights: dict,
        global_cath: float,
        global_anod: float,
        scale: float,
        fonts: dict,
        on_apply_callback,
    ):
        super().__init__(parent)
        self.scale = scale
        self.fonts = fonts
        self.results = results
        self.per_rate_weights = per_rate_weights
        self.global_cath = global_cath
        self.global_anod = global_anod
        self.on_apply_callback = on_apply_callback

        self.title("Per Scan Rate Smoothing")
        self.configure(bg=THEME["bg"])
        w = int(round(600 * scale))
        h = int(round(min(700, 290 + len(results) * 38) * scale))
        self.geometry(f"{w}x{h}")
        self.minsize(int(round(520 * scale)), int(round(360 * scale)))
        self.transient(parent)
        self.grab_set()

        self._build_ui()

    def _build_ui(self):
        s = self.scale
        header_box = ttk.LabelFrame(
            self,
            text="  Per Scan Rate Smoothing  ",
            style="Tools.TLabelframe",
            padding=int(round(10 * s)),
        )
        header_box.pack(fill=tk.X, padx=int(round(12 * s)), pady=(int(round(10 * s)), int(round(6 * s))))

        ttk.Label(
            header_box,
            text=(
                "Tune Cathodic & Anodic smoothing weights independently per scan rate.\n"
                "Click 'Apply & Re-Plot' to update curves and exported CSVs instantaneously."
            ),
            style="Card.TLabel",
            justify=tk.LEFT,
        ).pack(anchor=tk.W)

        bot_bar = ttk.Frame(self, padding=(int(round(12 * s)), int(round(10 * s))))
        bot_bar.pack(side=tk.BOTTOM, fill=tk.X)

        ttk.Button(bot_bar, text="Close", command=self.destroy).pack(side=tk.RIGHT, padx=(8, 0))
        ttk.Button(bot_bar, text="Apply & Re-Plot", style="Primary.TButton", command=self._apply).pack(
            side=tk.RIGHT, padx=(8, 0)
        )
        ttk.Button(bot_bar, text="Reset All to Global", style="Cyan.TButton", command=self._reset_global).pack(
            side=tk.LEFT
        )

        container = ttk.Frame(self, padding=(int(round(12 * s)), 4))
        container.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(
            container,
            bg=THEME["card_white"],
            height=int(round(120 * s)),
            highlightthickness=2,
            highlightbackground=THEME["ink"],
        )
        sb = ttk.Scrollbar(container, orient=tk.VERTICAL, command=canvas.yview)
        table_frame = ttk.Frame(canvas, style="Card.TFrame", padding=int(round(8 * s)))

        table_frame.bind(
            "<Configure>",
            lambda _e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.create_window((0, 0), window=table_frame, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        ttk.Label(table_frame, text="Scan Rate", style="CardBold.TLabel").grid(
            row=0, column=0, padx=10, pady=5, sticky=tk.W
        )
        ttk.Label(table_frame, text="Cathodic wt", style="CardBold.TLabel").grid(
            row=0, column=1, padx=10, pady=5
        )
        ttk.Label(table_frame, text="Anodic wt", style="CardBold.TLabel").grid(
            row=0, column=2, padx=10, pady=5
        )
        ttk.Label(table_frame, text="File", style="CardBold.TLabel").grid(
            row=0, column=3, padx=10, pady=5, sticky=tk.W
        )

        self.row_vars = []
        for idx, r_item in enumerate(self.results, start=1):
            sr_vs = float(r_item["sort_key"])
            lbl = r_item["label"]
            fname = r_item.get("metrics", {}).get("File", "")
            wc_init, wa_init = self.per_rate_weights.get(
                sr_vs,
                (
                    r_item.get("s_cath_used", self.global_cath),
                    r_item.get("s_anod_used", self.global_anod),
                ),
            )
            vc = tk.StringVar(master=self, value=f"{wc_init:g}")
            va = tk.StringVar(master=self, value=f"{wa_init:g}")

            ttk.Label(table_frame, text=lbl, style="Card.TLabel", font=self.fonts["mono_bold"]).grid(
                row=idx, column=0, padx=10, pady=4, sticky=tk.W
            )
            ttk.Entry(table_frame, textvariable=vc, width=10).grid(row=idx, column=1, padx=10, pady=4)
            ttk.Entry(table_frame, textvariable=va, width=10).grid(row=idx, column=2, padx=10, pady=4)
            ttk.Label(table_frame, text=fname, style="Card.TLabel", font=self.fonts["mono"]).grid(
                row=idx, column=3, padx=10, pady=4, sticky=tk.W
            )
            self.row_vars.append((sr_vs, r_item, vc, va))


    def _apply(self):
        updates = {}
        try:
            for sr_vs, r_item, vc, va in self.row_vars:
                wc = float(vc.get().strip())
                wa = float(va.get().strip())
                if wc < 0 or wa < 0:
                    raise ValueError("Smoothing weights must be non-negative.")
                updates[sr_vs] = (wc, wa, r_item)
        except Exception as exc:
            messagebox.showerror("Invalid Weight", str(exc), parent=self)
            return

        if callable(self.on_apply_callback):
            self.on_apply_callback(updates, reset_overrides=False)

    def _reset_global(self):
        updates = {}
        for sr_vs, r_item, vc, va in self.row_vars:
            vc.set(f"{self.global_cath:g}")
            va.set(f"{self.global_anod:g}")
            updates[sr_vs] = (self.global_cath, self.global_anod, r_item)

        if callable(self.on_apply_callback):
            self.on_apply_callback(updates, reset_overrides=True)


class GCDFileOrganizerDialog(tk.Toplevel):
    """
    Persistent interactive staging dialog for standardizing Charge & Discharge filenames.
    """

    def __init__(self, parent, initial_root: str, scale: float = 1.0, on_organized_callback=None):
        super().__init__(parent)
        self.scale = scale
        self.title("GCD File Organizer & Standardizer")
        self.configure(bg=THEME["bg"])
        w = int(round(1080 * scale))
        h = int(round(740 * scale))
        self.geometry(f"{w}x{h}")
        self.minsize(int(round(920 * scale)), int(round(620 * scale)))
        self.transient(parent)

        self.on_organized_callback = on_organized_callback
        self.staged_items = []
        self.state_cache = load_user_state()

        if initial_root and os.path.exists(initial_root):
            raw_dir, _, _ = derive_gcd_paths(initial_root)
            default_target = raw_dir
        else:
            default_target = self.state_cache.get("gcd_organizer_dir") or self.state_cache.get("gcd_raw_dir") or ""

        self._build_ui(default_target)

    def _build_ui(self, default_target: str):
        s = self.scale
        guide_frame = ttk.LabelFrame(
            self,
            text="  Recommended Folder Layout (Auto-Created on Export)  ",
            style="Guide.TLabelframe",
            padding=int(round(10 * s)),
        )
        guide_frame.pack(fill=tk.X, padx=int(round(12 * s)), pady=(int(round(10 * s)), int(round(6 * s))))

        guide_lbl = tk.Label(
            guide_frame,
            text=RECOMMENDED_STRUCTURE_TEXT,
            justify=tk.LEFT,
            font=("Consolas", int(round(9.5 * s))),
            bg=THEME["card_white"],
            fg=THEME["ink"],
            anchor="w",
        )
        guide_lbl.pack(fill=tk.X)

        dest_frame = ttk.Frame(self, padding=(int(round(12 * s)), int(round(4 * s))))
        dest_frame.pack(fill=tk.X)
        ttk.Label(dest_frame, text="Target GCD Folder:").pack(side=tk.LEFT)
        self.target_dir_var = tk.StringVar(master=self, value=default_target)
        ttk.Entry(dest_frame, textvariable=self.target_dir_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=int(round(6 * s)))
        ttk.Button(dest_frame, text="Browse...", command=self._browse_target).pack(side=tk.LEFT)

        add_frame = ttk.LabelFrame(
            self,
            text="  Add Charge / Discharge Files for Any Current Density  ",
            style="Tools.TLabelframe",
            padding=int(round(10 * s)),
        )
        add_frame.pack(fill=tk.X, padx=int(round(12 * s)), pady=int(round(6 * s)))

        ttk.Label(add_frame, text="Current Density (e.g., 0.5, 2, 10):", style="Card.TLabel").pack(side=tk.LEFT)
        self.j_entry_var = tk.StringVar(master=self, value="")
        ttk.Entry(add_frame, textvariable=self.j_entry_var, width=10).pack(side=tk.LEFT, padx=(6, int(round(12 * s))))

        ttk.Button(add_frame, text="+ Add Charge...", style="Cyan.TButton", command=lambda: self._add_files("Charge")).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(add_frame, text="+ Add Discharge...", style="Lavender.TButton", command=lambda: self._add_files("Discharge")).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(add_frame, text="+ Add Mixed...", command=lambda: self._add_files(None)).pack(
            side=tk.LEFT, padx=(0, int(round(12 * s)))
        )
        ttk.Button(add_frame, text="Remove Selected", command=self._remove_selected).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(add_frame, text="Clear All", command=self._clear_all).pack(side=tk.LEFT)

        table_frame = ttk.Frame(self, padding=(int(round(12 * s)), 4))
        table_frame.pack(fill=tk.BOTH, expand=True)

        cols = ("Current Density", "Role", "Cycle #", "Original Filename", "Standardized Target")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", selectmode="extended")
        widths = [int(round(w * s)) for w in (130, 105, 85, 300, 360)]
        for col, w in zip(cols, widths):
            self.tree.heading(col, text=col)
            self.tree.column(col, width=w, anchor=tk.W if "File" in col or "Target" in col else tk.CENTER)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_row_selected)

        sb = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=sb.set)

        edit_frame = ttk.LabelFrame(
            self,
            text="  Edit Selected Staged Row(s)  ",
            style="Edit.TLabelframe",
            padding=int(round(10 * s)),
        )
        edit_frame.pack(fill=tk.X, padx=int(round(12 * s)), pady=(int(round(6 * s)), 4))

        ttk.Label(edit_frame, text="Current Density:", style="Card.TLabel").pack(side=tk.LEFT)
        self.edit_j_var = tk.StringVar(master=self, value="")
        ttk.Entry(edit_frame, textvariable=self.edit_j_var, width=10).pack(side=tk.LEFT, padx=(4, int(round(12 * s))))

        ttk.Label(edit_frame, text="Role:", style="Card.TLabel").pack(side=tk.LEFT)
        self.edit_role_var = tk.StringVar(master=self, value="Charge")
        ttk.Combobox(
            edit_frame,
            textvariable=self.edit_role_var,
            values=["Charge", "Discharge"],
            state="readonly",
            width=12,
        ).pack(side=tk.LEFT, padx=(4, int(round(12 * s))))

        ttk.Label(edit_frame, text="Cycle #:", style="Card.TLabel").pack(side=tk.LEFT)
        self.edit_cycle_var = tk.StringVar(master=self, value="1")
        ttk.Entry(edit_frame, textvariable=self.edit_cycle_var, width=7).pack(side=tk.LEFT, padx=(4, int(round(12 * s))))

        ttk.Button(edit_frame, text="Update Selected Row(s)", command=self._update_selected_rows).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Button(edit_frame, text="Replace File...", command=self._replace_selected_file).pack(side=tk.LEFT)

        bot_frame = ttk.Frame(self, padding=(int(round(12 * s)), int(round(10 * s))))
        bot_frame.pack(fill=tk.X)

        self.copy_mode_var = tk.StringVar(master=self, value="copy")
        ttk.Radiobutton(bot_frame, text="Copy files (keep originals safe)", variable=self.copy_mode_var, value="copy").pack(
            side=tk.LEFT, padx=(0, int(round(14 * s)))
        )
        ttk.Radiobutton(bot_frame, text="Move / Rename in place", variable=self.copy_mode_var, value="move").pack(
            side=tk.LEFT
        )

        ttk.Button(bot_frame, text="Close", command=self.destroy).pack(side=tk.RIGHT, padx=(8, 0))
        ttk.Button(
            bot_frame,
            text="Copy & Standardise to GCD Folder",
            style="Primary.TButton",
            command=self._apply_organization,
        ).pack(side=tk.RIGHT)

    def _browse_target(self):
        start_dir = self.target_dir_var.get().strip() or os.path.expanduser("~")
        chosen = filedialog.askdirectory(initialdir=start_dir, parent=self)
        if chosen:
            self.target_dir_var.set(chosen)
            save_user_state({"gcd_organizer_dir": chosen})

    def _next_cycle_for(self, j_label: str, role: str) -> int:
        existing = [
            item["cycle"]
            for item in self.staged_items
            if item["j_label"] == j_label and item["role"] == role
        ]
        return (max(existing) + 1) if existing else 1

    def _guess_role_from_name(self, path: str) -> str:
        stem = os.path.splitext(os.path.basename(path))[0].lower()
        if "dis" in stem or "dchg" in stem:
            return "Discharge"
        return "Charge"

    def _add_files(self, role):
        j_label = self.j_entry_var.get().strip()
        if not j_label:
            messagebox.showwarning("Current Density Required", "Enter a current density label first (e.g., 0.5).", parent=self)
            return

        start_dir = (
            self.state_cache.get("gcd_organizer_browse_dir")
            or self.target_dir_var.get().strip()
            or os.path.expanduser("~")
        )
        label_str = role if role else "Charge / Discharge"
        paths = filedialog.askopenfilenames(
            title=f"Select {label_str} File(s) for J = {j_label}",
            initialdir=start_dir,
            filetypes=[("Electrochemical Data", "*.txt *.csv *.xlsx *.xls"), ("All Files", "*.*")],
            parent=self,
        )
        if not paths:
            return

        browse_dir = os.path.dirname(paths[0])
        self.state_cache["gcd_organizer_browse_dir"] = browse_dir
        save_user_state({"gcd_organizer_browse_dir": browse_dir})

        for p in paths:
            eff_role = role if role is not None else self._guess_role_from_name(p)
            cyc = self._next_cycle_for(j_label, eff_role)
            self.staged_items.append(
                {
                    "src_path": p,
                    "j_label": j_label,
                    "cycle": cyc,
                    "role": eff_role,
                }
            )
        self._refresh_tree()

    def _on_row_selected(self, _event=None):
        selected = self.tree.selection()
        if not selected:
            return
        idx = int(selected[0])
        if 0 <= idx < len(self.staged_items):
            item = self.staged_items[idx]
            self.edit_j_var.set(item["j_label"])
            self.edit_role_var.set(item["role"])
            self.edit_cycle_var.set(str(item["cycle"]))

    def _update_selected_rows(self):
        selected = self.tree.selection()
        if not selected:
            messagebox.showinfo("No Row Selected", "Select one or more rows in the staging table first.", parent=self)
            return

        new_j = self.edit_j_var.get().strip()
        new_role = self.edit_role_var.get().strip()
        cyc_str = self.edit_cycle_var.get().strip()

        if not new_j:
            messagebox.showwarning("Invalid Input", "Current Density cannot be empty.", parent=self)
            return
        if new_role not in {"Charge", "Discharge"}:
            messagebox.showwarning("Invalid Role", "Role must be either 'Charge' or 'Discharge'.", parent=self)
            return
        try:
            new_cycle = int(cyc_str)
            if new_cycle < 1:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Invalid Cycle #", "Cycle # must be a positive integer (1, 2, 3, ...).", parent=self)
            return

        indices = [int(iid) for iid in selected]
        for offset, idx in enumerate(indices):
            if 0 <= idx < len(self.staged_items):
                self.staged_items[idx]["j_label"] = new_j
                self.staged_items[idx]["role"] = new_role
                self.staged_items[idx]["cycle"] = new_cycle + offset

        self._refresh_tree(reselect_indices=indices)

    def _replace_selected_file(self):
        selected = self.tree.selection()
        if len(selected) != 1:
            messagebox.showinfo("Select One Row", "Select a single row to replace its source file.", parent=self)
            return

        idx = int(selected[0])
        if not (0 <= idx < len(self.staged_items)):
            return

        cur_dir = os.path.dirname(self.staged_items[idx]["src_path"]) or os.path.expanduser("~")
        new_path = filedialog.askopenfilename(
            title="Select Replacement File",
            initialdir=cur_dir,
            filetypes=[("Electrochemical Data", "*.txt *.csv *.xlsx *.xls"), ("All Files", "*.*")],
            parent=self,
        )
        if not new_path:
            return

        self.staged_items[idx]["src_path"] = new_path
        self._refresh_tree(reselect_indices=[idx])

    def _remove_selected(self):
        selected = set(self.tree.selection())
        if not selected:
            return
        indices = {int(iid) for iid in selected}
        self.staged_items = [item for idx, item in enumerate(self.staged_items) if idx not in indices]
        self._refresh_tree()

    def _clear_all(self):
        self.staged_items.clear()
        self._refresh_tree()

    def _refresh_tree(self, reselect_indices=None):
        for item in self.tree.get_children():
            self.tree.delete(item)

        for idx, item in enumerate(self.staged_items):
            ext = os.path.splitext(item["src_path"])[1]
            std_rel = os.path.join(item["j_label"], f"{item['role']} {item['cycle']}{ext}")
            self.tree.insert(
                "",
                tk.END,
                iid=str(idx),
                values=(
                    item["j_label"],
                    item["role"],
                    item["cycle"],
                    os.path.basename(item["src_path"]),
                    std_rel,
                ),
            )

        if reselect_indices:
            valid_iids = [str(i) for i in reselect_indices if 0 <= i < len(self.staged_items)]
            if valid_iids:
                self.tree.selection_set(valid_iids)
                self._on_row_selected()

    def _apply_organization(self):
        if not self.staged_items:
            messagebox.showwarning("No Files Staged", "Add at least one Charge/Discharge file first.", parent=self)
            return

        target_root = self.target_dir_var.get().strip()
        if not target_root:
            messagebox.showwarning("Target Folder Required", "Specify or browse to a target GCD folder.", parent=self)
            return

        seen_targets = {}
        duplicates = []
        for item in self.staged_items:
            key = (item["j_label"], item["role"], item["cycle"])
            if key in seen_targets:
                duplicates.append(f"J={item['j_label']}, {item['role']} {item['cycle']}")
            seen_targets[key] = item["src_path"]

        if duplicates:
            messagebox.showerror(
                "Duplicate Target Names",
                "Two or more staged files map to the same standardized target name:\n"
                + "\n".join(sorted(set(duplicates)))
                + "\n\nPlease edit their Cycle # or Role before applying.",
                parent=self,
            )
            return

        pairs_check = {}
        for item in self.staged_items:
            key = (item["j_label"], item["cycle"])
            pairs_check.setdefault(key, set()).add(item["role"])

        incomplete = [
            f"J={j}, Cycle {c} (has {sorted(roles)})"
            for (j, c), roles in pairs_check.items()
            if len(roles) < 2
        ]
        if incomplete:
            proceed = messagebox.askyesno(
                "Unpaired Cycles Detected",
                "The following cycles do not have both Charge and Discharge files:\n"
                + "\n".join(incomplete)
                + "\n\nDo you still want to copy/rename them?",
                parent=self,
            )
            if not proceed:
                return

        os.makedirs(target_root, exist_ok=True)
        mode = self.copy_mode_var.get()
        written = 0

        try:
            for item in self.staged_items:
                sub_dir = os.path.join(target_root, item["j_label"])
                os.makedirs(sub_dir, exist_ok=True)
                ext = os.path.splitext(item["src_path"])[1]
                dest_path = os.path.join(sub_dir, f"{item['role']} {item['cycle']}{ext}")
                if os.path.abspath(item["src_path"]) == os.path.abspath(dest_path):
                    continue
                if mode == "move":
                    shutil.move(item["src_path"], dest_path)
                else:
                    shutil.copy2(item["src_path"], dest_path)
                written += 1
        except Exception as exc:
            messagebox.showerror("File Operation Error", str(exc), parent=self)
            return

        save_user_state({"gcd_organizer_dir": target_root, "gcd_raw_dir": target_root})
        if callable(self.on_organized_callback):
            self.on_organized_callback(target_root)

        self.staged_items.clear()
        self._refresh_tree()

        messagebox.showinfo(
            "Organization Complete",
            f"Prepared {written} file(s) in:\n{target_root}\n\n"
            "The staging queue has been cleared so you can add more files, or click Close when finished.",
            parent=self,
        )


class GCDWideExportDialog(tk.Toplevel):
    """
    Dialog to pick single, multiple, or all smoothed GCD cycles and export an OriginPro-ready wide CSV.
    """

    def __init__(self, parent, records, default_output_path: str, scale: float = 1.0):
        super().__init__(parent)
        self.scale = scale
        self.title("Export OriginPro Wide Smoothed-Curve CSV")
        self.configure(bg=THEME["bg"])
        self.geometry(f"{int(round(680 * scale))}x{int(round(520 * scale))}")
        self.minsize(int(round(560 * scale)), int(round(420 * scale)))
        self.transient(parent)
        self.grab_set()

        self.records = records
        self.default_output_path = default_output_path

        self._build_ui()
        self._select_default_last_per_rate()

    def _build_ui(self):
        s = self.scale
        info = ttk.Label(
            self,
            text=(
                "Select one, multiple (Ctrl/Shift + Click), or all smoothed GCD cycles to export\n"
                "into a single OriginPro-ready wide CSV (paired Time (s) and Potential (V) columns):"
            ),
            justify=tk.LEFT,
            padding=(int(round(12 * s)), int(round(10 * s))),
        )
        info.pack(fill=tk.X)

        quick_frame = ttk.Frame(self, padding=(int(round(12 * s)), 4))
        quick_frame.pack(fill=tk.X)
        ttk.Button(
            quick_frame,
            text="Last Cycle per Rate (Default)",
            style="Cyan.TButton",
            command=self._select_default_last_per_rate,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(quick_frame, text="Select All", command=self._select_all).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(quick_frame, text="Clear Selection", command=self._clear_selection).pack(side=tk.LEFT)

        list_frame = ttk.Frame(self, padding=(int(round(12 * s)), 8))
        list_frame.pack(fill=tk.BOTH, expand=True)

        self.listbox = tk.Listbox(
            list_frame,
            selectmode=tk.EXTENDED,
            font=("Consolas", int(round(9.5 * s))),
            bg=THEME["card_white"],
            fg=THEME["ink"],
            selectbackground=THEME["cyan"],
            selectforeground=THEME["ink"],
            highlightthickness=2,
            highlightbackground=THEME["ink"],
            highlightcolor=THEME["ink"],
            relief=tk.FLAT,
        )
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        sb = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.listbox.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.listbox.configure(yscrollcommand=sb.set)

        for rec in self.records:
            fld = rec.get("folder") or "root"
            cyc = rec.get("cycle") or "?"
            td = rec.get("discharge_duration_s", 0.0)
            self.listbox.insert(tk.END, f"[{fld}]  Cycle {cyc}   (t_d = {td:.2f} s)")

        path_frame = ttk.Frame(self, padding=(int(round(12 * s)), 6))
        path_frame.pack(fill=tk.X)
        ttk.Label(path_frame, text="Output CSV:").pack(side=tk.LEFT)
        self.out_path_var = tk.StringVar(master=self, value=self.default_output_path)
        ttk.Entry(path_frame, textvariable=self.out_path_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
        ttk.Button(path_frame, text="Browse...", command=self._browse_save).pack(side=tk.LEFT)

        bot_frame = ttk.Frame(self, padding=(int(round(12 * s)), 10))
        bot_frame.pack(fill=tk.X)
        ttk.Button(bot_frame, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=(8, 0))
        ttk.Button(bot_frame, text="Export Wide CSV", style="Primary.TButton", command=self._do_export).pack(side=tk.RIGHT)

    def _select_default_last_per_rate(self):
        self.listbox.selection_clear(0, tk.END)
        if gcd_core is not None and hasattr(gcd_core, "get_default_last_cycle_indices"):
            indices = gcd_core.get_default_last_cycle_indices(self.records)
        else:
            last_by_folder = {}
            for idx, rec in enumerate(self.records):
                last_by_folder[str(rec.get("folder") or "root")] = idx
            indices = sorted(last_by_folder.values())

        for idx in indices:
            if 0 <= idx < self.listbox.size():
                self.listbox.selection_set(idx)

    def _select_all(self):
        self.listbox.selection_set(0, tk.END)

    def _clear_selection(self):
        self.listbox.selection_clear(0, tk.END)

    def _browse_save(self):
        cur = self.out_path_var.get().strip()
        init_dir = os.path.dirname(cur) if cur else os.path.expanduser("~")
        chosen = filedialog.asksaveasfilename(
            title="Save OriginPro Wide Smoothed-Curve CSV",
            initialdir=init_dir,
            initialfile="GCD_Output_Smoothed_Curves.csv",
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv")],
            parent=self,
        )
        if chosen:
            self.out_path_var.set(chosen)

    def _do_export(self):
        selected = list(self.listbox.curselection())
        if not selected:
            messagebox.showwarning("No Cycles Selected", "Select at least one cycle to export.", parent=self)
            return

        out_path = self.out_path_var.get().strip()
        if not out_path:
            messagebox.showwarning("Output Path Required", "Specify an output CSV file path.", parent=self)
            return

        if gcd_core is None or not hasattr(gcd_core, "export_wide_smoothed_curves_csv"):
            messagebox.showerror("Module Unavailable", "Could not find wide CSV exporter in gcd_smoothener_analyzer.py.", parent=self)
            return

        try:
            saved = gcd_core.export_wide_smoothed_curves_csv(
                self.records,
                out_path,
                selected_indices=selected,
            )
        except Exception as exc:
            messagebox.showerror("Export Failed", str(exc), parent=self)
            return

        if saved:
            messagebox.showinfo(
                "Export Complete",
                f"Exported {len(selected)} curve(s) in OriginPro wide format to:\n{saved}",
                parent=self,
            )
            self.destroy()


class ElectrochemGUI:
    def __init__(self, root):
        self.root = root
        self.root.withdraw()
        self.scale = compute_ui_scale(self.root)
        self.fonts = apply_modern_brutalist_theme(self.root, self.scale)

        self.root.title("PotentioSuite - CV & GCD Analyzer")
        self._app_icon = apply_app_icon(self.root, "PotentioSuite.png")
        self.root.geometry(f"{int(round(1340 * self.scale))}x{int(round(840 * self.scale))}")
        self.root.minsize(int(round(1120 * self.scale)), int(round(680 * self.scale)))

        self.user_state = load_user_state()
        self.results = []
        self.cv_per_rate_weights = {}   # {scan_rate_vs: (s_cath, s_anod)}
        self.last_cv_folder = None
        self.dunn_summary_rows = []
        self.dunn_curves_by_rate = {}
        self.gcd_records = []
        self.gcd_merged_items = []
        self.active_technique = self.user_state.get("last_technique", "CV")
        if self.active_technique not in {"CV", "GCD"}:
            self.active_technique = "CV"
        self.active_cv_mode = "standard_cv"
        self.active_gcd_kind = "analyzed"
        self.last_merged_dir = self.user_state.get("last_merged_dir")
        self.last_analyzed_dir = self.user_state.get("last_analyzed_dir")
        self._active_path_key = None
        saved_exports = self.user_state.get("save_csvs_by_mode")
        self.save_csvs_by_mode = (
            dict(saved_exports)
            if isinstance(saved_exports, dict)
            else {
                "cv": True,
                "cv_dunn": True,
                "merge_only": True,
                "analyze_only": True,
                "merge_and_analyze": True,
            }
        )

        self._logo_hero = load_scaled_logo(self.root, "PotentioSuite.png", int(round(176 * self.scale)))
        self._logo_mini = load_scaled_logo(self.root, "PotentioSuite.png", int(round(26 * self.scale)))

        self._build_ui()
        self._build_home_screen()
        self._on_technique_change()
        self._show_home()

        # Reveal directly in maximized state so there is no tiny-window flash
        self.root.update_idletasks()
        try:
            self.root.state("zoomed")
        except tk.TclError:
            try:
                self.root.attributes("-zoomed", True)
            except tk.TclError:
                pass
        self.root.deiconify()
        self._app_icon = apply_app_icon(self.root, "PotentioSuite.png")

    def _current_state_key(self, tech=None, workflow=None) -> str:
        t = tech or self.technique_var.get()
        wf = workflow or GCD_WORKFLOW_LABELS.get(self.gcd_workflow_var.get(), "merge_and_analyze")
        if t == "CV":
            cv_wf = CV_WORKFLOW_LABELS.get(self.cv_workflow_var.get(), "standard_cv")
            return "cv_dunn_dir" if cv_wf == "dunn_deconvolution" else "cv_dir"
        return "gcd_merged_dir" if wf == "analyze_only" else "gcd_raw_dir"

    def _current_save_key(self, tech=None, workflow=None) -> str:
        t = tech or self.technique_var.get()
        if t == "CV":
            cv_wf = CV_WORKFLOW_LABELS.get(self.cv_workflow_var.get(), "standard_cv")
            return "cv_dunn" if cv_wf == "dunn_deconvolution" else "cv"
        return workflow or GCD_WORKFLOW_LABELS.get(self.gcd_workflow_var.get(), "merge_and_analyze")

    def _on_save_csvs_toggle(self):
        s_key = self._current_save_key()
        self.save_csvs_by_mode[s_key] = bool(self.save_csvs_var.get())
        self.user_state["save_csvs_by_mode"] = dict(self.save_csvs_by_mode)
        save_user_state({"save_csvs_by_mode": self.save_csvs_by_mode})

    def _is_two_electrode_selected(self) -> bool:
        return CELL_CONFIG_LABELS.get(self.cell_config_var.get(), "3-electrode") == "2-electrode"

    def _get_dunn_model_map(self) -> dict:
        if dunn_mod is not None and hasattr(dunn_mod, "DUNN_MODEL_LABELS"):
            return dict(dunn_mod.DUNN_MODEL_LABELS)
        return dict(DUNN_MODEL_FALLBACK)

    def _active_table_columns(self):
        tech = self.technique_var.get()
        is_2e = self._is_two_electrode_selected()
        if tech == "CV":
            cv_wf = CV_WORKFLOW_LABELS.get(self.cv_workflow_var.get(), "standard_cv")
            if cv_wf == "dunn_deconvolution":
                return DUNN_TABLE_COLS
            return CV_TABLE_COLS_2E if is_2e else CV_TABLE_COLS_3E
        wf = GCD_WORKFLOW_LABELS.get(self.gcd_workflow_var.get(), "merge_and_analyze")
        if wf == "merge_only" or self.active_gcd_kind == "merged":
            return GCD_MERGE_COLS
        return GCD_SMOOTH_COLS_2E if is_2e else GCD_SMOOTH_COLS_3E

    def _build_ui(self):
        s = self.scale

        # Persistent Bottom Status Bar (visible on both Home screen and Workspace)
        self.status_bar = tk.Frame(self.root, bg=THEME["dark_bar"], height=int(round(28 * s)))
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)

        tk.Label(
            self.status_bar,
            text="●",
            font=self.fonts["mono_bold"],
            bg=THEME["dark_bar"],
            fg=THEME["cyan"],
            padx=8,
        ).pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="Welcome to PotentioSuite. Choose a workflow to begin.")
        tk.Label(
            self.status_bar,
            textvariable=self.status_var,
            font=self.fonts["mono"],
            bg=THEME["dark_bar"],
            fg=THEME["card_white"],
            anchor=tk.W,
            pady=4,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Label(
            self.status_bar,
            text="● POTENTIOSUITE READY",
            font=self.fonts["mono_bold"],
            bg=THEME["dark_bar"],
            fg=THEME["yellow"],
            padx=10,
        ).pack(side=tk.RIGHT)

        # Main Workspace Container (swapped with self.home_frame)
        self.workspace_frame = tk.Frame(self.root, bg=THEME["bg"])

        # Top Framed Header & Workflow Control Strip
        header_wrapper = tk.Frame(
            self.workspace_frame,
            bg=THEME["card_white"],
            highlightthickness=2,
            highlightbackground=THEME["ink"],
        )
        header_wrapper.pack(fill=tk.X, padx=int(round(10 * s)), pady=(int(round(8 * s)), int(round(6 * s))))

        brand_bar = tk.Frame(header_wrapper, bg=THEME["card_white"])
        brand_bar.pack(fill=tk.X, padx=int(round(10 * s)), pady=(int(round(6 * s)), 2))

        if self._logo_mini is not None:
            tk.Label(
                brand_bar,
                image=self._logo_mini,
                bg=THEME["card_white"],
            ).pack(side=tk.LEFT, padx=(0, 8))

        tk.Label(
            brand_bar,
            text="●  POTENTIOSUITE",
            font=self.fonts["mono_bold"],
            bg=THEME["cyan"],
            fg=THEME["ink"],
            bd=2,
            relief="solid",
            padx=8,
            pady=1,
        ).pack(side=tk.LEFT)

        tk.Label(
            brand_bar,
            text="CV & GCD Analyzer.",
            font=self.fonts["title"],
            bg=THEME["card_white"],
            fg=THEME["ink"],
        ).pack(side=tk.LEFT, padx=(10, 0))

        ttk.Button(
            brand_bar,
            text="← Home",
            command=self._show_home,
        ).pack(side=tk.RIGHT, padx=(8, 0))

        self.mode_badge_lbl = tk.Label(
            brand_bar,
            text="CV • 3-Electrode (1x)",
            font=self.fonts["mono_bold"],
            bg=THEME["yellow"],
            fg=THEME["ink"],
            bd=2,
            relief="solid",
            padx=8,
            pady=1,
        )
        self.mode_badge_lbl.pack(side=tk.RIGHT)

        top_frame = tk.Frame(header_wrapper, bg=THEME["card_white"])
        top_frame.pack(fill=tk.X, padx=int(round(10 * s)), pady=(4, int(round(8 * s))))

        tk.Label(top_frame, text="Technique:", bg=THEME["card_white"], fg=THEME["ink"], font=self.fonts["bold"]).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        self.technique_var = tk.StringVar(value=self.active_technique)
        tech_combo = ttk.Combobox(
            top_frame,
            textvariable=self.technique_var,
            width=7,
            state="readonly",
            values=["CV", "GCD"],
        )
        tech_combo.pack(side=tk.LEFT, padx=(0, 8))
        tech_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_technique_change())
        configure_adaptive_combobox(tech_combo, 7, self.fonts)

        # CV Mode selector (shown only in CV mode)
        self.cv_mode_lbl = tk.Label(
            top_frame, text="CV Mode:", bg=THEME["card_white"], fg=THEME["ink"], font=self.fonts["bold"]
        )
        saved_cv_wf = self.user_state.get("last_cv_workflow", "Smooth & Capacitance (Standard CV)")
        if saved_cv_wf not in CV_WORKFLOW_LABELS:
            saved_cv_wf = "Smooth & Capacitance (Standard CV)"
        self.cv_workflow_var = tk.StringVar(value=saved_cv_wf)
        self.cv_workflow_combo = ttk.Combobox(
            top_frame,
            textvariable=self.cv_workflow_var,
            width=36,
            state="readonly",
            values=list(CV_WORKFLOW_LABELS.keys()),
        )
        self.cv_workflow_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_technique_change())
        configure_adaptive_combobox(self.cv_workflow_combo, 36, self.fonts)

        # GCD Mode selector (shown only in GCD mode)
        self.gcd_mode_lbl = tk.Label(
            top_frame, text="GCD Mode:", bg=THEME["card_white"], fg=THEME["ink"], font=self.fonts["bold"]
        )
        saved_wf = self.user_state.get("last_gcd_workflow", "Merge & Smooth (Pipeline)")
        if saved_wf not in GCD_WORKFLOW_LABELS:
            saved_wf = "Merge & Smooth (Pipeline)"
        self.gcd_workflow_var = tk.StringVar(value=saved_wf)
        self.gcd_workflow_combo = ttk.Combobox(
            top_frame,
            textvariable=self.gcd_workflow_var,
            width=42,
            state="readonly",
            values=list(GCD_WORKFLOW_LABELS.keys()),
        )
        self.gcd_workflow_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_technique_change())
        configure_adaptive_combobox(self.gcd_workflow_combo, 42, self.fonts)

        self.input_lbl = tk.Label(
            top_frame, text="Input:", bg=THEME["card_white"], fg=THEME["ink"], font=self.fonts["bold"]
        )
        self.input_lbl.pack(side=tk.LEFT)
        self.folder_var = tk.StringVar(value="")
        self.folder_entry = ttk.Entry(top_frame, textvariable=self.folder_var)
        self.folder_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 6))
        self.folder_btn = ttk.Button(top_frame, text="Folder...", command=self._browse_folder)
        self.folder_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.file_btn = ttk.Button(top_frame, text="File...", command=self._browse_file)
        self.file_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.run_btn = ttk.Button(top_frame, text="▶ Run", style="Primary.TButton", command=self._start_analysis)
        self.run_btn.pack(side=tk.LEFT)

        # Main Split Area
        main_pane = ttk.PanedWindow(self.workspace_frame, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=int(round(10 * s)), pady=(0, int(round(6 * s))))

        left_panel = ttk.Frame(main_pane, padding=(0, 0, int(round(8 * s)), 0), width=int(round(460 * s)))
        right_panel = ttk.Frame(main_pane, padding=0)
        main_pane.add(left_panel, weight=0)
        main_pane.add(right_panel, weight=1)

        # Parameters Card (Warm Coral-Peach header tag)
        opts_box = ttk.LabelFrame(left_panel, text="  Parameters & Options  ", padding=int(round(10 * s)))
        opts_box.pack(fill=tk.X, anchor=tk.N)
        opts_box.columnconfigure(1, weight=1)

        py = 3
        row = 0

        # --- Shared Parameters ---
        ttk.Label(opts_box, text="Mass loading m (g):", style="Card.TLabel").grid(row=row, column=0, sticky=tk.W, pady=py)
        self.mass_var = tk.StringVar(value="")
        ttk.Entry(opts_box, textvariable=self.mass_var, width=16).grid(row=row, column=1, sticky=tk.E, pady=py)

        row += 1
        ttk.Label(opts_box, text="Cell configuration:", style="Card.TLabel").grid(row=row, column=0, sticky=tk.W, pady=py)
        saved_cell_cfg = self.user_state.get("last_cell_config", "3-Electrode (1x)")
        if saved_cell_cfg not in CELL_CONFIG_LABELS:
            saved_cell_cfg = "3-Electrode (1x)"
        self.cell_config_var = tk.StringVar(value=saved_cell_cfg)
        self.cell_config_combo = ttk.Combobox(
            opts_box,
            textvariable=self.cell_config_var,
            width=36,
            state="readonly",
            values=list(CELL_CONFIG_LABELS.keys()),
        )
        self.cell_config_combo.grid(row=row, column=1, sticky=tk.E, pady=py)
        self.cell_config_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_cell_config_change())
        configure_adaptive_combobox(self.cell_config_combo, 36, self.fonts)

        # --- CV-Only Widgets (visible in both Standard CV & Dunn's Deconvolution) ---
        self.cv_widgets = []

        row += 1
        lbl_fmode = ttk.Label(opts_box, text="Input priority (CV):", style="Card.TLabel")
        lbl_fmode.grid(row=row, column=0, sticky=tk.W, pady=py)
        self.file_mode_var = tk.StringVar(value="Auto (Excel first, CSV/TXT fallback)")
        self.file_mode_combo = ttk.Combobox(
            opts_box,
            textvariable=self.file_mode_var,
            width=36,
            state="readonly",
            values=list(FILE_MODE_LABELS.keys()),
        )
        self.file_mode_combo.grid(row=row, column=1, sticky=tk.E, pady=py)
        configure_adaptive_combobox(self.file_mode_combo, 36, self.fonts)
        self.cv_widgets.extend([lbl_fmode, self.file_mode_combo])

        row += 1
        lbl_ref = ttk.Label(opts_box, text="Ref. electrode:", style="Card.TLabel")
        lbl_ref.grid(row=row, column=0, sticky=tk.W, pady=py)
        self.ref_var = tk.StringVar(value=core.REFERENCE_ELECTRODE)
        self.ref_combo = ttk.Combobox(
            opts_box,
            textvariable=self.ref_var,
            width=14,
            values=["Ag/AgCl", "Hg/HgO", "SCE", "RHE", "NHE"],
        )
        self.ref_combo.grid(row=row, column=1, sticky=tk.E, pady=py)
        configure_adaptive_combobox(self.ref_combo, 14, self.fonts)
        self.cv_widgets.extend([lbl_ref, self.ref_combo])

        row += 1
        lbl_scan = ttk.Label(opts_box, text="Target scan cycle index:", style="Card.TLabel")
        lbl_scan.grid(row=row, column=0, sticky=tk.W, pady=py)
        self.scan_idx_var = tk.StringVar(value=str(core.TARGET_SCAN_INDEX))
        self.scan_idx_entry = ttk.Entry(opts_box, textvariable=self.scan_idx_var, width=16)
        self.scan_idx_entry.grid(row=row, column=1, sticky=tk.E, pady=py)
        self.cv_widgets.extend([lbl_scan, self.scan_idx_entry])

        row += 1
        self.dunn_widgets = []
        lbl_dunn = ttk.Label(opts_box, text="Dunn Deconv. Model:", style="Card.TLabel")
        lbl_dunn.grid(row=row, column=0, sticky=tk.W, pady=py)
        dunn_labels = list(self._get_dunn_model_map().keys())
        saved_dunn_model = self.user_state.get("last_dunn_model", dunn_labels[2])
        if saved_dunn_model not in dunn_labels:
            saved_dunn_model = dunn_labels[0]
        self.dunn_model_var = tk.StringVar(value=saved_dunn_model)
        self.dunn_model_combo = ttk.Combobox(
            opts_box,
            textvariable=self.dunn_model_var,
            width=48,
            state="readonly",
            values=dunn_labels,
        )
        self.dunn_model_combo.grid(row=row, column=1, sticky=tk.E, pady=py)
        configure_adaptive_combobox(self.dunn_model_combo, 48, self.fonts, max_closed_width=58)
        self.dunn_widgets.extend([lbl_dunn, self.dunn_model_combo])

        row += 1
        sep_cv1 = ttk.Separator(opts_box, orient=tk.HORIZONTAL)
        sep_cv1.grid(row=row, column=0, columnspan=2, sticky=tk.EW, pady=5)
        self.cv_widgets.append(sep_cv1)

        row += 1
        self.use_limits_var = tk.BooleanVar(value=False)
        self.use_limits_chk = ttk.Checkbutton(
            opts_box,
            text="Apply Hard V_min / V_max Window",
            variable=self.use_limits_var,
            command=self._toggle_limits,
        )
        self.use_limits_chk.grid(row=row, column=0, columnspan=2, sticky=tk.W, pady=(1, py))
        self.cv_widgets.append(self.use_limits_chk)

        row += 1
        lbl_cv_vmin = ttk.Label(opts_box, text="CV V_min (V):", style="Card.TLabel")
        lbl_cv_vmin.grid(row=row, column=0, sticky=tk.W, pady=py)
        self.vmin_var = tk.StringVar(value="")
        self.vmin_entry = ttk.Entry(opts_box, textvariable=self.vmin_var, width=16, state=tk.DISABLED)
        self.vmin_entry.grid(row=row, column=1, sticky=tk.E, pady=py)
        self.cv_widgets.extend([lbl_cv_vmin, self.vmin_entry])

        row += 1
        lbl_cv_vmax = ttk.Label(opts_box, text="CV V_max (V):", style="Card.TLabel")
        lbl_cv_vmax.grid(row=row, column=0, sticky=tk.W, pady=py)
        self.vmax_var = tk.StringVar(value="")
        self.vmax_entry = ttk.Entry(opts_box, textvariable=self.vmax_var, width=16, state=tk.DISABLED)
        self.vmax_entry.grid(row=row, column=1, sticky=tk.E, pady=py)
        self.cv_widgets.extend([lbl_cv_vmax, self.vmax_entry])

        row += 1
        sep_cv2 = ttk.Separator(opts_box, orient=tk.HORIZONTAL)
        sep_cv2.grid(row=row, column=0, columnspan=2, sticky=tk.EW, pady=5)
        self.cv_widgets.append(sep_cv2)

        row += 1
        lbl_gpts = ttk.Label(opts_box, text="Spline grid points:", style="Card.TLabel")
        lbl_gpts.grid(row=row, column=0, sticky=tk.W, pady=py)
        self.grid_pts_var = tk.StringVar(value=str(core.GRID_POINTS))
        self.grid_pts_entry = ttk.Entry(opts_box, textvariable=self.grid_pts_var, width=16)
        self.grid_pts_entry.grid(row=row, column=1, sticky=tk.E, pady=py)
        self.cv_widgets.extend([lbl_gpts, self.grid_pts_entry])

        row += 1
        lbl_scath = ttk.Label(opts_box, text="Cathodic smoothing wt:", style="Card.TLabel")
        lbl_scath.grid(row=row, column=0, sticky=tk.W, pady=py)
        self.s_cath_var = tk.StringVar(value=str(core.SMOOTHING_WEIGHT_CATH))
        self.s_cath_entry = ttk.Entry(opts_box, textvariable=self.s_cath_var, width=16)
        self.s_cath_entry.grid(row=row, column=1, sticky=tk.E, pady=py)
        self.cv_widgets.extend([lbl_scath, self.s_cath_entry])

        row += 1
        lbl_sanod = ttk.Label(opts_box, text="Anodic smoothing wt:", style="Card.TLabel")
        lbl_sanod.grid(row=row, column=0, sticky=tk.W, pady=py)
        self.s_anod_var = tk.StringVar(value=str(core.SMOOTHING_WEIGHT_ANOD))
        self.s_anod_entry = ttk.Entry(opts_box, textvariable=self.s_anod_var, width=16)
        self.s_anod_entry.grid(row=row, column=1, sticky=tk.E, pady=py)
        self.cv_widgets.extend([lbl_sanod, self.s_anod_entry])

        row += 1
        self.cv_indiv_btn = ttk.Button(
            opts_box,
            text="Per Scan Rate Smoothing...",
            style="Lavender.TButton",
            command=self._open_cv_individual_smoothing,
        )
        self.cv_indiv_btn.grid(row=row, column=0, columnspan=2, sticky=tk.EW, pady=(4, py))
        self.cv_widgets.append(self.cv_indiv_btn)

        row += 1
        self.show_raw_dots_var = tk.BooleanVar(value=True)
        self.show_raw_dots_chk = ttk.Checkbutton(
            opts_box,
            text="Show raw data points on plot",
            variable=self.show_raw_dots_var,
            command=self._refresh_plot,
        )
        self.show_raw_dots_chk.grid(row=row, column=0, columnspan=2, sticky=tk.W, pady=(4, py))
        self.cv_widgets.append(self.show_raw_dots_chk)
        self.cv_std_only_widgets = []

        # --- GCD-Only Widgets (grouped so they completely hide in CV mode) ---
        self.gcd_widgets = []
        self.gcd_smooth_only_widgets = []
        self.gcd_merge_only_widgets = []

        gcd_dt_def = str(gcd_core.CONFIG.get("dt_resample", 0.2)) if gcd_core else "0.2"
        gcd_ck_def = str(gcd_core.CONFIG.get("charge_knots_count", 18)) if gcd_core else "18"
        gcd_dk_def = str(gcd_core.CONFIG.get("discharge_knots_count", 25)) if gcd_core else "25"

        row += 1
        lbl_gcd_v = ttk.Label(opts_box, text="GCD V_min / V_max (V):", style="Card.TLabel")
        lbl_gcd_v.grid(row=row, column=0, sticky=tk.W, pady=py)
        gcd_v_frame = ttk.Frame(opts_box, style="Card.TFrame")
        gcd_v_frame.grid(row=row, column=1, sticky=tk.E, pady=py)
        self.gcd_vmin_var = tk.StringVar(value="")
        self.gcd_vmax_var = tk.StringVar(value="")
        self.gcd_vmin_entry = ttk.Entry(gcd_v_frame, textvariable=self.gcd_vmin_var, width=7)
        self.gcd_vmin_entry.pack(side=tk.LEFT, padx=(0, 4))
        self.gcd_vmax_entry = ttk.Entry(gcd_v_frame, textvariable=self.gcd_vmax_var, width=7)
        self.gcd_vmax_entry.pack(side=tk.LEFT)
        self.gcd_widgets.extend([lbl_gcd_v, gcd_v_frame])

        row += 1
        lbl_gcd_dt = ttk.Label(opts_box, text="Resample interval dt (s):", style="Card.TLabel")
        lbl_gcd_dt.grid(row=row, column=0, sticky=tk.W, pady=py)
        self.gcd_dt_var = tk.StringVar(value=gcd_dt_def)
        self.gcd_dt_entry = ttk.Entry(opts_box, textvariable=self.gcd_dt_var, width=16)
        self.gcd_dt_entry.grid(row=row, column=1, sticky=tk.E, pady=py)
        self.gcd_smooth_only_widgets.extend([lbl_gcd_dt, self.gcd_dt_entry])

        row += 1
        lbl_gcd_k = ttk.Label(opts_box, text="Charge / Discharge knots:", style="Card.TLabel")
        lbl_gcd_k.grid(row=row, column=0, sticky=tk.W, pady=py)
        gcd_k_frame = ttk.Frame(opts_box, style="Card.TFrame")
        gcd_k_frame.grid(row=row, column=1, sticky=tk.E, pady=py)
        self.gcd_ck_var = tk.StringVar(value=gcd_ck_def)
        self.gcd_dk_var = tk.StringVar(value=gcd_dk_def)
        self.gcd_ck_entry = ttk.Entry(gcd_k_frame, textvariable=self.gcd_ck_var, width=7)
        self.gcd_ck_entry.pack(side=tk.LEFT, padx=(0, 4))
        self.gcd_dk_entry = ttk.Entry(gcd_k_frame, textvariable=self.gcd_dk_var, width=7)
        self.gcd_dk_entry.pack(side=tk.LEFT)
        self.gcd_smooth_only_widgets.extend([lbl_gcd_k, gcd_k_frame])

        row += 1
        lbl_gcd_j = ttk.Label(opts_box, text="Current density J override:", style="Card.TLabel")
        lbl_gcd_j.grid(row=row, column=0, sticky=tk.W, pady=py)
        self.gcd_j_var = tk.StringVar(value="")
        self.gcd_j_entry = ttk.Entry(opts_box, textvariable=self.gcd_j_var, width=16)
        self.gcd_j_entry.grid(row=row, column=1, sticky=tk.E, pady=py)
        self.gcd_smooth_only_widgets.extend([lbl_gcd_j, self.gcd_j_entry])

        row += 1
        self.gcd_skip_first_var = tk.BooleanVar(value=False)
        self.gcd_skip_first_chk = ttk.Checkbutton(
            opts_box,
            text="Skip 1st cycle (if >1 per subfolder)",
            variable=self.gcd_skip_first_var,
        )
        self.gcd_skip_first_chk.grid(row=row, column=0, columnspan=2, sticky=tk.W, pady=py)
        self.gcd_smooth_only_widgets.append(self.gcd_skip_first_chk)

        row += 1
        self.gcd_drop_dup_var = tk.BooleanVar(value=True)
        self.gcd_drop_dup_chk = ttk.Checkbutton(
            opts_box,
            text="Drop duplicate junction point (Merge)",
            variable=self.gcd_drop_dup_var,
        )
        self.gcd_drop_dup_chk.grid(row=row, column=0, columnspan=2, sticky=tk.W, pady=py)
        self.gcd_merge_only_widgets.append(self.gcd_drop_dup_chk)

        # --- Shared Export Checkbox at Bottom of Card ---
        row += 1
        ttk.Separator(opts_box, orient=tk.HORIZONTAL).grid(row=row, column=0, columnspan=2, sticky=tk.EW, pady=5)

        row += 1
        self.save_csvs_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            opts_box,
            text="Export CSVs to folder",
            variable=self.save_csvs_var,
            command=self._on_save_csvs_toggle,
        ).grid(row=row, column=0, columnspan=2, sticky=tk.W, pady=py)

        # GCD Tools Card (Lavender header tag; shown ONLY in GCD mode)
        self.tools_box = ttk.LabelFrame(
            left_panel,
            text="  GCD File Prep & On-Demand Viewers  ",
            style="Tools.TLabelframe",
            padding=int(round(8 * s)),
        )
        self.tools_box.pack(fill=tk.X, anchor=tk.N, pady=(int(round(8 * s)), 0))

        self.organize_gcd_btn = ttk.Button(
            self.tools_box,
            text="Organize / Rename GCD Files...",
            style="Cyan.TButton",
            command=self._open_gcd_organizer,
        )
        self.organize_gcd_btn.pack(fill=tk.X, pady=(0, 4))

        self.open_smooth_viewer_btn = ttk.Button(
            self.tools_box,
            text="Open Smoothed GCD Viewer...",
            style="Lavender.TButton",
            command=self._open_smooth_viewer,
        )
        self.open_smooth_viewer_btn.pack(fill=tk.X, pady=(0, 4))

        self.open_merger_viewer_btn = ttk.Button(
            self.tools_box,
            text="Open Merged GCD Viewer...",
            style="Cyan.TButton",
            command=self._open_merger_viewer,
        )
        self.open_merger_viewer_btn.pack(fill=tk.X, pady=(0, 4))

        self.export_wide_gcd_btn = ttk.Button(
            self.tools_box,
            text="Export OriginPro Wide CSV...",
            style="Lavender.TButton",
            command=self._open_wide_gcd_exporter,
        )
        self.export_wide_gcd_btn.pack(fill=tk.X)

        # Right Notebook Panel
        self.notebook = ttk.Notebook(right_panel)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.plot_tab = ttk.Frame(self.notebook, style="Card.TFrame")
        self.table_tab = ttk.Frame(self.notebook, style="Card.TFrame")
        self.structure_tab = ttk.Frame(self.notebook, style="Card.TFrame")
        self.notebook.add(self.plot_tab, text="CV Plot")
        self.notebook.add(self.table_tab, text="Metrics Table")
        self.notebook.add(self.structure_tab, text="Guide")

        # Contextual Plot Filter Bar (Dunn Scan Rate in Dunn mode; Current Density + Cycle Filter in GCD mode)
        self.plot_ctrl_bar = ttk.Frame(self.plot_tab, style="Card.TFrame", padding=(8, 6))
        self.plot_ctrl_bar.pack(fill=tk.X)

        # Dunn scan-rate selector
        self.dunn_rate_lbl = ttk.Label(self.plot_ctrl_bar, text="Dunn Scan Rate:", style="CardBold.TLabel")
        self.dunn_rate_var = tk.StringVar(value="")
        self.dunn_rate_combo = ttk.Combobox(
            self.plot_ctrl_bar,
            textvariable=self.dunn_rate_var,
            state="readonly",
            width=24,
            values=[],
        )
        self.dunn_rate_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_plot())
        configure_adaptive_combobox(self.dunn_rate_combo, 24, self.fonts)

        # GCD Single-Current-Density Multi-Cycle Plot Controls
        self.gcd_plot_j_lbl = ttk.Label(self.plot_ctrl_bar, text="Current Density:", style="CardBold.TLabel")
        self.gcd_plot_j_var = tk.StringVar(value="All Rates")
        self.gcd_plot_j_combo = ttk.Combobox(
            self.plot_ctrl_bar,
            textvariable=self.gcd_plot_j_var,
            state="readonly",
            width=18,
            values=["All Rates"],
        )
        self.gcd_plot_j_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_gcd_plot_rate_change())
        configure_adaptive_combobox(self.gcd_plot_j_combo, 18, self.fonts)

        self.gcd_plot_cyc_lbl = ttk.Label(self.plot_ctrl_bar, text="Cycles:", style="CardBold.TLabel")
        self.gcd_plot_cyc_var = tk.StringVar(value="All Cycles")
        self.gcd_plot_cyc_combo = ttk.Combobox(
            self.plot_ctrl_bar,
            textvariable=self.gcd_plot_cyc_var,
            state="readonly",
            width=22,
            values=["All Cycles"],
        )
        self.gcd_plot_cyc_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_plot())
        configure_adaptive_combobox(self.gcd_plot_cyc_combo, 22, self.fonts)

        self.gcd_pick_cycles_btn = ttk.Button(
            self.plot_ctrl_bar,
            text="Select Cycles...",
            style="Cyan.TButton",
            command=self._open_gcd_plot_cycle_picker,
        )

        self.gcd_overlay_t0_var = tk.BooleanVar(value=True)
        self.gcd_overlay_t0_chk = ttk.Checkbutton(
            self.plot_ctrl_bar,
            text="Overlay from t = 0 s",
            variable=self.gcd_overlay_t0_var,
            command=self._refresh_plot,
        )
        self.gcd_custom_selected_cycles = None

        self.fig, self.ax = plt.subplots(figsize=(6.5, 4.8), dpi=100, facecolor=THEME["bg"])
        self._style_matplotlib_axes()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_tab)
        self.canvas.get_tk_widget().configure(bg=THEME["bg"], highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar_frame = ttk.Frame(self.plot_tab, style="Card.TFrame")
        toolbar_frame.pack(fill=tk.X)
        tb = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        tb.config(background=THEME["card_white"])
        tb.update()

        self.tree = ttk.Treeview(self.table_tab, columns=CV_TABLE_COLS_3E, show="headings", height=12)
        for col in CV_TABLE_COLS_3E:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=int(round(115 * s)), anchor=tk.CENTER)
        self.tree.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        guide_text = tk.Text(
            self.structure_tab,
            wrap=tk.WORD,
            font=self.fonts["mono"],
            bg=THEME["card_white"],
            fg=THEME["ink"],
            relief=tk.FLAT,
            padx=14,
            pady=14,
        )
        guide_text.insert(
            "1.0",
            RECOMMENDED_STRUCTURE_TEXT
            + "\n\nWorkflow Rules:\n"
            "1. 'Smooth & Capacitance (Standard CV)': Select either a folder of CV files (batch mode) or a single CV file via 'File...' to smooth and export only that file. Use 'Per Scan Rate Smoothing...' to customize Cathodic/Anodic weights per scan rate.\n"
            "2. 'Merge Only': Pairs Charge <n> and Discharge <n> (or splits combined repeated-header files like 1.txt, 2.txt) inside each current-density folder into <Input_Folder>/output/GCD_merged/<J>/<n>.csv.\n"
            "3. 'Smoothen & Analyze Only (Merged / Direct)': Accepts merged cycle CSV files (from output/GCD_merged) as well as direct/repeated-header .txt, .csv, or .xlsx/.xls cycle files (folder or single file), exporting into <Input_Folder>/output/GCD_analyzed/.\n"
            "4. 'Multi-Cycle GCD Plotting': Use the Current Density & Cycles controls above the GCD Plot (or 'Open Smoothed GCD Viewer...' -> 'Multi-Cycle (Single Current Density)') to compare multiple cycles at one rate.\n"
            "5. 'Dunn's Deconvolution (k1 / k2)': Requires >= 3 raw multi-scan-rate CV files in your CV folder. Aligns sweep branches onto a common potential window, supports 5 deconvolution models (including Modified 3-Term Dunn - Intercept), supports per-scan-rate smoothing weights, and overlays unsmoothed Dunn points when 'Show raw data points on plot' is checked.\n"
            "6. 'Cell configuration': Choose '3-Electrode (1x)' for single-electrode tests, or '2-Electrode Symmetric (4x)' when m is total active mass of both electrodes (shows both C_cell and C_electrode = 4 * C_cell).",
        )
        guide_text.config(state=tk.DISABLED)
        guide_text.pack(fill=tk.BOTH, expand=True)

    def _build_home_screen(self):
        """Build the main welcome/launcher interface showcasing the PotentioSuite logo."""
        s = self.scale
        self.home_frame = tk.Frame(self.root, bg=THEME["bg"])

        center_wrap = tk.Frame(self.home_frame, bg=THEME["bg"])
        center_wrap.place(relx=0.5, rely=0.49, anchor=tk.CENTER)

        hero_card = tk.Frame(
            center_wrap,
            bg=THEME["card_white"],
            highlightthickness=3,
            highlightbackground=THEME["ink"],
            padx=int(round(36 * s)),
            pady=int(round(26 * s)),
        )
        hero_card.pack()

        if self._logo_hero is not None:
            tk.Label(
                hero_card,
                image=self._logo_hero,
                bg=THEME["card_white"],
            ).pack(pady=(0, int(round(12 * s))))

        tk.Label(
            hero_card,
            text="POTENTIOSUITE",
            font=("Segoe UI", int(round(22 * s)), "bold"),
            bg=THEME["card_white"],
            fg=THEME["ink"],
        ).pack()

        tk.Label(
            hero_card,
            text="Electrochemical CV, Dunn's Deconvolution & GCD Analyzer",
            font=("Segoe UI", int(round(10.5 * s))),
            bg=THEME["card_white"],
            fg=THEME["muted"],
        ).pack(pady=(2, int(round(18 * s))))

        cards_row = tk.Frame(hero_card, bg=THEME["card_white"])
        cards_row.pack(fill=tk.X, pady=(0, int(round(14 * s))))

        workflows = [
            (
                "Standard CV",
                "Branch-separated spline smoothing, enclosed-area capacitance (3E / 2E), and per-scan-rate weights.",
                THEME["cyan"],
                "Open CV Analyzer →",
                lambda: self._launch_workflow("CV", cv_wf="Smooth & Capacitance (Standard CV)"),
            ),
            (
                "Dunn's Deconvolution",
                "5 kinetic deconvolution models (k1/k2, lag, intercept, variable-b, Trasatti) with loop diagnostics.",
                THEME["lavender"],
                "Open Dunn's Mode →",
                lambda: self._launch_workflow("CV", cv_wf="Dunn's Deconvolution (k1 / k2)"),
            ),
            (
                "GCD Pipeline",
                "Merge Charge/Discharge cycles, spline smoothing, IR drop, ESR, energy/power & OriginPro wide CSVs.",
                THEME["peach"],
                "Open GCD Analyzer →",
                lambda: self._launch_workflow("GCD", gcd_wf="Merge & Smooth (Pipeline)"),
            ),
        ]

        card_w = int(round(250 * s))
        for idx, (title, desc, accent, btn_txt, cmd) in enumerate(workflows):
            card = tk.Frame(
                cards_row,
                bg=THEME["bg"],
                highlightthickness=2,
                highlightbackground=THEME["ink"],
                width=card_w,
            )
            card.grid(row=0, column=idx, padx=int(round(8 * s)), sticky="nsew")
            cards_row.columnconfigure(idx, weight=1, uniform="wf")

            tk.Label(
                card,
                text=title,
                font=self.fonts["header"],
                bg=accent,
                fg=THEME["ink"],
                anchor=tk.W,
                padx=int(round(10 * s)),
                pady=int(round(6 * s)),
            ).pack(fill=tk.X)

            tk.Label(
                card,
                text=desc,
                font=self.fonts["base"],
                bg=THEME["bg"],
                fg=THEME["ink"],
                wraplength=int(round(220 * s)),
                justify=tk.LEFT,
                anchor=tk.NW,
                padx=int(round(10 * s)),
                pady=int(round(10 * s)),
            ).pack(fill=tk.BOTH, expand=True)

            ttk.Button(
                card,
                text=btn_txt,
                style="Primary.TButton",
                command=cmd,
            ).pack(fill=tk.X, padx=int(round(10 * s)), pady=(0, int(round(10 * s))))

        tk.Label(
            hero_card,
            text="GNU GPL v3.0  •  Exports organized automatically under <Input_Folder>/output/",
            font=self.fonts["mono"],
            bg=THEME["card_white"],
            fg=THEME["muted"],
        ).pack(pady=(4, 0))

    def _show_home(self):
        self.workspace_frame.pack_forget()
        self.home_frame.pack(fill=tk.BOTH, expand=True)
        self.status_var.set("Welcome to PotentioSuite. Choose a workflow to begin.")

    def _launch_workflow(self, tech: str, cv_wf: str = None, gcd_wf: str = None):
        self.technique_var.set(tech)
        if cv_wf is not None:
            self.cv_workflow_var.set(cv_wf)
        if gcd_wf is not None:
            self.gcd_workflow_var.set(gcd_wf)
        self.home_frame.pack_forget()
        self.workspace_frame.pack(fill=tk.BOTH, expand=True)
        self._on_technique_change()
        self.status_var.set("Ready. Select a folder or file to begin.")

    def _style_matplotlib_axes(self):
        """Apply crisp neobrutalist styling to the Matplotlib figure and axes."""
        self.fig.patch.set_facecolor(THEME["bg"])
        self.ax.set_facecolor(THEME["card_white"])
        for spine in self.ax.spines.values():
            spine.set_edgecolor(THEME["ink"])
            spine.set_linewidth(1.6)
        self.ax.tick_params(colors=THEME["ink"], width=1.4, labelsize=9.5)
        self.ax.xaxis.label.set_color(THEME["ink"])
        self.ax.yaxis.label.set_color(THEME["ink"])
        self.ax.title.set_color(THEME["ink"])
        self.ax.title.set_fontweight("bold")

    def _update_header_badge(self):
        tech = self.technique_var.get()
        cell_short = "2-Electrode (4x)" if self._is_two_electrode_selected() else "3-Electrode (1x)"
        self.mode_badge_lbl.config(text=f"{tech} • {cell_short}")

    def _on_cell_config_change(self):
        cell_cfg_label = self.cell_config_var.get()
        self.user_state["last_cell_config"] = cell_cfg_label
        save_user_state({"last_cell_config": cell_cfg_label})
        self._update_header_badge()
        self._rebuild_table_columns(self._active_table_columns())
        self._refresh_table()

    def _on_technique_change(self):
        if self._active_path_key is not None:
            prev_val = self.folder_var.get().strip()
            if prev_val:
                self.user_state[self._active_path_key] = prev_val
                save_user_state({self._active_path_key: prev_val})

        tech = self.technique_var.get()
        cv_wf_label = self.cv_workflow_var.get()
        cv_workflow = CV_WORKFLOW_LABELS.get(cv_wf_label, "standard_cv")
        wf_label = self.gcd_workflow_var.get()
        if wf_label == "Smoothen & Analyze Only (Merged Files)":
            wf_label = "Smoothen & Analyze Only (Merged / Direct)"
            self.gcd_workflow_var.set(wf_label)
        workflow = GCD_WORKFLOW_LABELS.get(wf_label, "merge_and_analyze")

        self.active_technique = tech
        self.active_cv_mode = cv_workflow
        is_cv = tech == "CV"
        is_std_cv = is_cv and (cv_workflow == "standard_cv")
        is_dunn = is_cv and (cv_workflow == "dunn_deconvolution")
        is_gcd = tech == "GCD"

        self._update_header_badge()

        new_key = self._current_state_key(tech=tech, workflow=workflow)
        self._active_path_key = new_key

        restored_path = self.user_state.get(new_key, "")
        if not restored_path and is_gcd and workflow == "analyze_only":
            raw_hint = self.user_state.get("gcd_raw_dir", "")
            if raw_hint and os.path.exists(raw_hint):
                _, derived_merged, _ = derive_gcd_paths(raw_hint)
                if os.path.isdir(derived_merged):
                    restored_path = derived_merged

        self.folder_var.set(restored_path)
        s_key = self._current_save_key(tech=tech, workflow=workflow)
        self.save_csvs_var.set(bool(self.save_csvs_by_mode.get(s_key, True)))
        self.user_state["last_technique"] = tech
        self.user_state["last_cv_workflow"] = cv_wf_label
        self.user_state["last_gcd_workflow"] = wf_label
        save_user_state(
            {
                "last_technique": tech,
                "last_cv_workflow": cv_wf_label,
                "last_gcd_workflow": wf_label,
            }
        )

        # --- Top Bar Contextual Visibility ---
        self.cv_mode_lbl.pack_forget()
        self.cv_workflow_combo.pack_forget()
        self.gcd_mode_lbl.pack_forget()
        self.gcd_workflow_combo.pack_forget()

        if is_cv:
            self.cv_mode_lbl.pack(side=tk.LEFT, padx=(0, 4), before=self.input_lbl)
            self.cv_workflow_combo.pack(side=tk.LEFT, padx=(0, 8), before=self.input_lbl)
        else:
            self.gcd_mode_lbl.pack(side=tk.LEFT, padx=(0, 4), before=self.input_lbl)
            self.gcd_workflow_combo.pack(side=tk.LEFT, padx=(0, 8), before=self.input_lbl)

        can_pick_file = is_std_cv or (is_gcd and workflow == "analyze_only")
        if can_pick_file:
            self.file_btn.pack(side=tk.LEFT, padx=(0, 6), before=self.run_btn)
        else:
            self.file_btn.pack_forget()

        # --- Left Parameter Card Contextual Visibility (Hide irrelevant options completely) ---
        for w in self.cv_widgets:
            if is_cv:
                w.grid()
            else:
                w.grid_remove()

        for w in self.dunn_widgets:
            if is_dunn:
                w.grid()
            else:
                w.grid_remove()

        for w in self.cv_std_only_widgets:
            if is_std_cv:
                w.grid()
            else:
                w.grid_remove()

        if is_cv:
            self._toggle_limits()

        for w in self.gcd_widgets:
            if is_gcd:
                w.grid()
            else:
                w.grid_remove()

        for w in self.gcd_smooth_only_widgets:
            if is_gcd and workflow != "merge_only":
                w.grid()
            else:
                w.grid_remove()

        for w in self.gcd_merge_only_widgets:
            if is_gcd and workflow != "analyze_only":
                w.grid()
            else:
                w.grid_remove()

        # Show GCD Tools Card only in GCD mode
        if is_gcd:
            self.tools_box.pack(fill=tk.X, anchor=tk.N, pady=(int(round(8 * self.scale)), 0))
            self.export_wide_gcd_btn.config(state=tk.NORMAL if workflow != "merge_only" else tk.DISABLED)
        else:
            self.tools_box.pack_forget()

        # --- Right Plot Tab & Contextual Plot Controls ---
        self.notebook.tab(self.plot_tab, text="Dunn Plot" if is_dunn else ("CV Plot" if is_cv else "GCD Plot"))

        self.dunn_rate_lbl.pack_forget()
        self.dunn_rate_combo.pack_forget()
        self.gcd_plot_j_lbl.pack_forget()
        self.gcd_plot_j_combo.pack_forget()
        self.gcd_plot_cyc_lbl.pack_forget()
        self.gcd_plot_cyc_combo.pack_forget()
        self.gcd_pick_cycles_btn.pack_forget()
        self.gcd_overlay_t0_chk.pack_forget()

        if is_dunn:
            self.plot_ctrl_bar.pack(fill=tk.X, before=self.canvas.get_tk_widget())
            self.dunn_rate_lbl.pack(side=tk.LEFT, padx=(0, 6))
            self.dunn_rate_combo.pack(side=tk.LEFT)
        elif is_gcd:
            self.plot_ctrl_bar.pack(fill=tk.X, before=self.canvas.get_tk_widget())
            self.gcd_plot_j_lbl.pack(side=tk.LEFT, padx=(0, 4))
            self.gcd_plot_j_combo.pack(side=tk.LEFT, padx=(0, 10))
            self.gcd_plot_cyc_lbl.pack(side=tk.LEFT, padx=(0, 4))
            self.gcd_plot_cyc_combo.pack(side=tk.LEFT, padx=(0, 6))
            self.gcd_pick_cycles_btn.pack(side=tk.LEFT, padx=(0, 10))
            self.gcd_overlay_t0_chk.pack(side=tk.LEFT)
            self._sync_gcd_plot_selectors()
        else:
            self.plot_ctrl_bar.pack_forget()

        self._rebuild_table_columns(self._active_table_columns())
        self._refresh_table()
        self._refresh_plot()

    def _open_cv_individual_smoothing(self):
        cv_wf = CV_WORKFLOW_LABELS.get(self.cv_workflow_var.get(), "standard_cv")
        is_dunn = cv_wf == "dunn_deconvolution"

        if is_dunn:
            if not self.dunn_curves_by_rate:
                messagebox.showinfo(
                    "No Dunn Batch Loaded",
                    "Click '▶ Run' in Dunn's Deconvolution mode first so scan-rate curves are loaded.",
                    parent=self.root,
                )
                return
            items_for_dialog = [
                {
                    "sort_key": float(cd["scan_rate_vs"]),
                    "label": lbl,
                    "s_cath_used": self.cv_per_rate_weights.get(float(cd["scan_rate_vs"]), (None, None))[0],
                    "s_anod_used": self.cv_per_rate_weights.get(float(cd["scan_rate_vs"]), (None, None))[1],
                    "metrics": {"File": cd.get("file", "")},
                }
                for lbl, cd in self.dunn_curves_by_rate.items()
            ]
        else:
            if not self.results:
                messagebox.showinfo(
                    "No CV Batch Loaded",
                    "Click '▶ Run' on your CV folder first so scan-rate curves are loaded.",
                    parent=self.root,
                )
                return
            items_for_dialog = self.results

        try:
            g_cath = float(self.s_cath_var.get().strip())
            g_anod = float(self.s_anod_var.get().strip())
        except ValueError:
            messagebox.showerror(
                "Invalid Global Weight",
                "Enter valid numeric values in Cathodic / Anodic smoothing wt first.",
                parent=self.root,
            )
            return

        for it in items_for_dialog:
            if it.get("s_cath_used") is None:
                it["s_cath_used"] = g_cath
            if it.get("s_anod_used") is None:
                it["s_anod_used"] = g_anod

        def _on_apply(updates: dict, reset_overrides: bool = False):
            if reset_overrides:
                self.cv_per_rate_weights.clear()
            for sr_vs, (wc, wa, r_item) in updates.items():
                if not reset_overrides:
                    self.cv_per_rate_weights[sr_vs] = (wc, wa)

            if is_dunn:
                self._start_analysis()
                return

            try:
                grid_pts = int(self.grid_pts_var.get().strip())
            except ValueError:
                messagebox.showerror("Invalid Grid Points", "Spline grid points must be an integer.", parent=self.root)
                return

            for sr_vs, (wc, wa, r_item) in updates.items():
                if hasattr(core, "resmooth_single_cv_result"):
                    core.resmooth_single_cv_result(
                        r_item,
                        grid_points=grid_pts,
                        s_cath_weight=wc,
                        s_anod_weight=wa,
                    )
                else:
                    v_s, i_s = core.smooth_cv_cycle(
                        r_item["v_raw"],
                        r_item["i_raw"],
                        grid_points=grid_pts,
                        s_cath_weight=wc,
                        s_anod_weight=wa,
                    )
                    r_item["v_smooth"] = v_s
                    r_item["i_smooth"] = i_s
                    r_item["s_cath_used"] = wc
                    r_item["s_anod_used"] = wa

            if self.save_csvs_var.get() and self.last_cv_folder and os.path.isdir(self.last_cv_folder):
                if hasattr(core, "export_cv_batch_csvs"):
                    cv_out_dir = os.path.join(self.last_cv_folder, "output", "CV_analyzed")
                    core.export_cv_batch_csvs(cv_out_dir, self.results)

            self._refresh_table()
            self._refresh_plot()
            self.status_var.set("Updated per-scan-rate CV smoothing weights and re-plotted.")

        CVIndividualSmoothingDialog(
            parent=self.root,
            results=items_for_dialog,
            per_rate_weights=self.cv_per_rate_weights,
            global_cath=g_cath,
            global_anod=g_anod,
            scale=self.scale,
            fonts=self.fonts,
            on_apply_callback=_on_apply,
        )

    def _load_disk_gcd_items_fallback(self):
        """
        If Run hasn't been clicked yet in this session, auto-load existing smoothed
        or merged CSVs from the derived GCD_analyzed / GCD_merged directory so the
        home screen plot works immediately on startup or folder selection.
        """
        cur_path = self.folder_var.get().strip()
        if not cur_path or not os.path.exists(cur_path):
            return []

        _, merged_dir, analyzed_dir = derive_gcd_paths(cur_path)
        wf = GCD_WORKFLOW_LABELS.get(self.gcd_workflow_var.get(), "merge_and_analyze")
        use_merged = (wf == "merge_only") or (self.active_gcd_kind == "merged")
        target_root = merged_dir if use_merged else analyzed_dir

        if not target_root or not os.path.isdir(target_root):
            return []

        items = []
        df_key = "df_merged" if use_merged else "df_smooth"

        def _scan_dir(dir_path: str, folder_label: str):
            for fname in sorted(os.listdir(dir_path)):
                fpath = os.path.join(dir_path, fname)
                if not os.path.isfile(fpath) or not fname.lower().endswith(".csv"):
                    continue
                low = fname.lower()
                if (
                    low.startswith("gcd_batch_summary")
                    or low.startswith("gcd_rate_capability_summary")
                    or low.startswith("gcd_output_smoothed_curves")
                ):
                    continue
                if not use_merged and not low.endswith("_smooth.csv"):
                    continue
                try:
                    df = pd.read_csv(fpath)
                    if {"Time (s)", "Potential (V)"}.issubset(df.columns):
                        cyc_name = os.path.splitext(fname)[0].replace("_smooth", "")
                        items.append(
                            {
                                "folder": folder_label,
                                "cycle": cyc_name,
                                df_key: df,
                            }
                        )
                except Exception:
                    continue

        for entry in sorted(os.listdir(target_root)):
            sub = os.path.join(target_root, entry)
            if os.path.isdir(sub):
                _scan_dir(sub, entry)
        _scan_dir(target_root, "root")

        return items

    def _active_gcd_items_list(self):
        in_mem = self.gcd_merged_items if self.active_gcd_kind == "merged" else self.gcd_records
        if in_mem:
            return in_mem
        return self._load_disk_gcd_items_fallback()

    def _sync_gcd_plot_selectors(self):
        """Populate Current Density and Cycle dropdowns on the home screen GCD Plot tab."""
        items = self._active_gcd_items_list()
        folders = []
        seen = set()
        for it in items:
            fld = str(it.get("folder") or "root")
            if fld not in seen:
                seen.add(fld)
                folders.append(fld)

        rate_opts = ["All Rates"] + folders
        self.gcd_plot_j_combo["values"] = rate_opts
        configure_adaptive_combobox(self.gcd_plot_j_combo, 16, self.fonts)
        if self.gcd_plot_j_var.get() not in rate_opts:
            self.gcd_plot_j_var.set(folders[0] if folders else "All Rates")

        self._on_gcd_plot_rate_change(redraw=False)

    def _on_gcd_plot_rate_change(self, redraw: bool = True):
        items = self._active_gcd_items_list()
        sel_j = self.gcd_plot_j_var.get()
        self.gcd_custom_selected_cycles = None

        if sel_j == "All Rates":
            cyc_opts = ["Last Cycle per Rate", "All Cycles"]
            default_cyc = "Last Cycle per Rate"
        else:
            matching_cycles = [
                f"Cycle {it.get('cycle')}"
                for it in items
                if str(it.get("folder") or "root") == sel_j
            ]
            cyc_opts = ["All Cycles"] + matching_cycles
            default_cyc = "All Cycles"

        self.gcd_plot_cyc_combo["values"] = cyc_opts
        configure_adaptive_combobox(self.gcd_plot_cyc_combo, 20, self.fonts)
        self.gcd_plot_cyc_var.set(default_cyc)
        if redraw:
            self._refresh_plot()

    def _open_gcd_plot_cycle_picker(self):
        """Allow multi-selecting specific cycles (e.g., Cycles 1, 5, 10) for the chosen current density."""
        items = self._active_gcd_items_list()
        if not items:
            messagebox.showinfo("No GCD Data", "Run a GCD analysis or merge first to populate cycles.", parent=self.root)
            return

        sel_j = self.gcd_plot_j_var.get()
        filtered = [
            it for it in items
            if sel_j == "All Rates" or str(it.get("folder") or "root") == sel_j
        ]
        if not filtered:
            return

        dlg = tk.Toplevel(self.root)
        dlg.title(f"Select GCD Cycles to Plot ({sel_j})")
        dlg.configure(bg=THEME["bg"])
        dlg.geometry("420x380")
        dlg.transient(self.root)
        dlg.grab_set()

        ttk.Label(
            dlg,
            text=f"Select one or more cycles for [{sel_j}] (Ctrl/Shift + Click):",
            padding=(12, 10),
        ).pack(fill=tk.X)

        lb_frame = ttk.Frame(dlg, padding=(12, 4))
        lb_frame.pack(fill=tk.BOTH, expand=True)

        lb = tk.Listbox(
            lb_frame,
            selectmode=tk.EXTENDED,
            font=self.fonts["mono"],
            bg=THEME["card_white"],
            fg=THEME["ink"],
            selectbackground=THEME["cyan"],
            selectforeground=THEME["ink"],
            highlightthickness=2,
            highlightbackground=THEME["ink"],
            relief=tk.FLAT,
        )
        lb.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb = ttk.Scrollbar(lb_frame, orient=tk.VERTICAL, command=lb.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        lb.configure(yscrollcommand=sb.set)

        labels = []
        for idx, it in enumerate(filtered):
            fld = str(it.get("folder") or "root")
            cyc = str(it.get("cycle"))
            lbl = f"[{fld}] Cycle {cyc}"
            labels.append((fld, cyc))
            lb.insert(tk.END, lbl)
            if self.gcd_custom_selected_cycles is None or (fld, cyc) in self.gcd_custom_selected_cycles:
                lb.selection_set(idx)

        btn_row = ttk.Frame(dlg, padding=(12, 10))
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="All", command=lambda: lb.selection_set(0, tk.END)).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="None", command=lambda: lb.selection_clear(0, tk.END)).pack(side=tk.LEFT)

        def _apply():
            chosen = [labels[i] for i in lb.curselection()]
            if not chosen:
                messagebox.showwarning("Select Cycles", "Pick at least one cycle to plot.", parent=dlg)
                return
            self.gcd_custom_selected_cycles = set(chosen)
            self.gcd_plot_cyc_var.set(f"Custom ({len(chosen)} selected)")
            dlg.destroy()
            self._refresh_plot()

        ttk.Button(btn_row, text="Cancel", command=dlg.destroy).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(btn_row, text="Apply Selection", style="Primary.TButton", command=_apply).pack(side=tk.RIGHT)

    def _open_gcd_organizer(self):
        def _on_done(new_gcd_root):
            self.user_state["gcd_raw_dir"] = new_gcd_root
            self.user_state["gcd_organizer_dir"] = new_gcd_root
            save_user_state({"gcd_raw_dir": new_gcd_root, "gcd_organizer_dir": new_gcd_root})
            if self.gcd_workflow_var.get().startswith("Smoothen & Analyze Only"):
                self.gcd_workflow_var.set("Merge & Smooth (Pipeline)")
                self._on_technique_change()
            else:
                self.folder_var.set(new_gcd_root)

        GCDFileOrganizerDialog(
            self.root,
            initial_root=self.folder_var.get().strip(),
            scale=self.scale,
            on_organized_callback=_on_done,
        )

    def _open_smooth_viewer(self):
        if gcd_smooth_viewer is None:
            messagebox.showerror("Viewer Unavailable", "Could not import 'gcd_smooth_viewer.py'.", parent=self.root)
            return

        target_dir = self.last_analyzed_dir
        if not target_dir or not os.path.isdir(target_dir):
            cur = self.folder_var.get().strip()
            if cur and os.path.exists(cur):
                _, _, target_dir = derive_gcd_paths(cur)

        if not target_dir or not os.path.isdir(target_dir):
            target_dir = filedialog.askdirectory(
                title="Select GCD_analyzed Folder",
                initialdir=os.path.expanduser("~"),
                parent=self.root,
            )
        if not target_dir:
            return

        self.last_analyzed_dir = target_dir
        self.user_state["last_analyzed_dir"] = target_dir
        save_user_state({"last_analyzed_dir": target_dir})

        gcd_smooth_viewer.launch_smooth_viewer(target_dir, parent=self.root)

    def _open_merger_viewer(self):
        if gcd_merger_viewer is None:
            messagebox.showerror("Viewer Unavailable", "Could not import 'gcd_merger_viewer.py'.", parent=self.root)
            return

        target_dir = self.last_merged_dir
        if not target_dir or not os.path.isdir(target_dir):
            cur = self.folder_var.get().strip()
            if cur and os.path.exists(cur):
                _, target_dir, _ = derive_gcd_paths(cur)

        if not target_dir or not os.path.isdir(target_dir):
            target_dir = filedialog.askdirectory(
                title="Select GCD_merged Folder",
                initialdir=os.path.expanduser("~"),
                parent=self.root,
            )
        if not target_dir:
            return

        self.last_merged_dir = target_dir
        self.user_state["last_merged_dir"] = target_dir
        save_user_state({"last_merged_dir": target_dir})

        gcd_merger_viewer.launch_merger_viewer(target_dir, parent=self.root)

    def _open_wide_gcd_exporter(self):
        if not self.gcd_records:
            messagebox.showinfo(
                "No Smoothed GCD Cycles",
                "Run 'Merge & Smooth (Pipeline)' or 'Smoothen & Analyze Only' first so smoothed GCD cycles are loaded.",
                parent=self.root,
            )
            return

        out_dir = self.last_analyzed_dir
        if not out_dir:
            cur = self.folder_var.get().strip()
            if cur and os.path.exists(cur):
                _, _, out_dir = derive_gcd_paths(cur)
        if not out_dir:
            out_dir = os.path.expanduser("~")

        default_csv = os.path.join(out_dir, "GCD_Output_Smoothed_Curves.csv")
        GCDWideExportDialog(self.root, self.gcd_records, default_output_path=default_csv, scale=self.scale)

    def _rebuild_table_columns(self, cols):
        self.tree.configure(columns=cols)
        col_w = int(round(115 * self.scale))
        for col in cols:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=col_w, anchor=tk.CENTER)

    def _browse_folder(self):
        cur = self.folder_var.get().strip()
        start_dir = (os.path.dirname(cur) if os.path.isfile(cur) else cur) or os.path.expanduser("~")
        chosen = filedialog.askdirectory(initialdir=start_dir, parent=self.root)
        if chosen:
            self.folder_var.set(chosen)
            key = self._current_state_key()
            self.user_state[key] = chosen
            save_user_state({key: chosen})

    def _browse_file(self):
        cur = self.folder_var.get().strip()
        start_dir = (os.path.dirname(cur) if os.path.isfile(cur) else cur) or os.path.expanduser("~")
        tech = self.technique_var.get()
        if tech == "CV":
            ftypes = [
                ("CV Data Files", "*.xlsx *.xls *.csv *.txt"),
                ("Excel Files", "*.xlsx *.xls"),
                ("CSV / Text Files", "*.csv *.txt"),
                ("All Files", "*.*"),
            ]
        else:
            ftypes = [
                ("GCD Cycle Files", "*.csv *.txt *.xlsx *.xls"),
                ("Merged GCD CSV Files", "*.csv"),
                ("Text Files", "*.txt"),
                ("All Files", "*.*"),
            ]
        chosen = filedialog.askopenfilename(
            initialdir=start_dir,
            filetypes=ftypes,
            parent=self.root,
        )
        if chosen:
            self.folder_var.set(chosen)
            key = self._current_state_key()
            self.user_state[key] = chosen
            save_user_state({key: chosen})

    def _toggle_limits(self):
        state = tk.NORMAL if (self.technique_var.get() == "CV" and self.use_limits_var.get()) else tk.DISABLED
        self.vmin_entry.config(state=state)
        self.vmax_entry.config(state=state)

    def _ask_yes_no_threadsafe(self, title, msg):
        event = threading.Event()
        answer = {"val": False}

        def _prompt():
            answer["val"] = messagebox.askyesno(title, msg, parent=self.root)
            event.set()

        self.root.after(0, _prompt)
        event.wait()
        return answer["val"]

    def _ask_sheet_threadsafe(self, fname, sheets):
        event = threading.Event()
        chosen = {"val": sheets[0]}

        def _prompt():
            listing = "\n".join(f"{i}: {s}" for i, s in enumerate(sheets))
            idx = simpledialog.askinteger(
                "Select Sheet",
                f"Multiple sheets in '{fname}':\n{listing}\n\nEnter index (0-{len(sheets)-1}):",
                minvalue=0,
                maxvalue=len(sheets) - 1,
                initialvalue=0,
                parent=self.root,
            )
            chosen["val"] = sheets[idx] if idx is not None else None
            event.set()

        self.root.after(0, _prompt)
        event.wait()
        return chosen["val"]

    def _parse_optional_float(self, text, name):
        s = text.strip()
        if not s or s.lower() == "none":
            return None
        try:
            return float(s)
        except ValueError:
            raise ValueError(f"Invalid numeric value for {name}: '{s}'")

    def _parse_required_float(self, text, name):
        s = text.strip()
        if not s:
            raise ValueError(f"Please enter a value for {name}.")
        try:
            return float(s)
        except ValueError:
            raise ValueError(f"Invalid numeric value for {name}: '{s}'")

    def _start_analysis(self):
        tech = self.technique_var.get()
        try:
            target_path = self.folder_var.get().strip()
            if not target_path:
                raise ValueError("Please select an Input folder or file first.")
            if not os.path.exists(target_path):
                raise FileNotFoundError(f"Path does not exist: {target_path}")

            mass_g = self._parse_optional_float(self.mass_var.get(), "Mass loading m (g)")
            cell_cfg_label = self.cell_config_var.get()
            cell_cfg = CELL_CONFIG_LABELS.get(cell_cfg_label, "3-electrode")
            save_csvs = self.save_csvs_var.get()

            if tech == "CV":
                cv_wf = CV_WORKFLOW_LABELS.get(self.cv_workflow_var.get(), "standard_cv")
                if cv_wf == "dunn_deconvolution" and not os.path.isdir(target_path):
                    raise NotADirectoryError(
                        f"Dunn's Deconvolution requires a folder of multiple scan-rate CV files: {target_path}"
                    )
                scan_idx = int(self.scan_idx_var.get().strip())
                grid_pts = int(self.grid_pts_var.get().strip())
                s_cath = float(self.s_cath_var.get().strip())
                s_anod = float(self.s_anod_var.get().strip())
                file_mode = FILE_MODE_LABELS[self.file_mode_var.get()]

                v_min_lim = None
                v_max_lim = None
                if self.use_limits_var.get():
                    v_min_lim = self._parse_optional_float(self.vmin_var.get(), "CV V_min")
                    v_max_lim = self._parse_optional_float(self.vmax_var.get(), "CV V_max")
                    if v_min_lim is not None and v_max_lim is not None and v_min_lim >= v_max_lim:
                        raise ValueError("CV V_min must be smaller than CV V_max.")

                dunn_model_label = self.dunn_model_var.get()
                dunn_model_key = self._get_dunn_model_map().get(dunn_model_label, "standard_2term")

                cfg = {
                    "technique": "CV",
                    "cv_workflow": cv_wf,
                    "deconv_model": dunn_model_key,
                    "folder_path": target_path,
                    "mass_g": mass_g,
                    "cell_config": cell_cfg,
                    "scan_idx": scan_idx,
                    "grid_pts": grid_pts,
                    "s_cath": s_cath,
                    "s_anod": s_anod,
                    "apply_limits": self.use_limits_var.get(),
                    "v_min_lim": v_min_lim,
                    "v_max_lim": v_max_lim,
                    "save_csvs": save_csvs,
                    "file_mode": file_mode,
                }
            else:
                workflow = GCD_WORKFLOW_LABELS[self.gcd_workflow_var.get()]
                gcd_vmin = self._parse_required_float(self.gcd_vmin_var.get(), "GCD V_min (V)")
                gcd_vmax = self._parse_required_float(self.gcd_vmax_var.get(), "GCD V_max (V)")
                if gcd_vmin >= gcd_vmax:
                    raise ValueError("GCD V_min (V) must be smaller than GCD V_max (V).")

                gcd_dt = self._parse_optional_float(self.gcd_dt_var.get(), "GCD dt resample (s)")
                gcd_ck = int(self.gcd_ck_var.get().strip())
                gcd_dk = int(self.gcd_dk_var.get().strip())
                gcd_j = self._parse_optional_float(self.gcd_j_var.get(), "GCD J override")

                cfg = {
                    "technique": "GCD",
                    "gcd_workflow": workflow,
                    "folder_path": target_path,
                    "mass_g": mass_g,
                    "cell_config": cell_cfg,
                    "gcd_v_min": gcd_vmin,
                    "gcd_v_max": gcd_vmax,
                    "gcd_dt": gcd_dt,
                    "gcd_c_knots": gcd_ck,
                    "gcd_d_knots": gcd_dk,
                    "gcd_j_override": gcd_j,
                    "gcd_skip_first": self.gcd_skip_first_var.get(),
                    "gcd_drop_dup": self.gcd_drop_dup_var.get(),
                    "save_csvs": save_csvs,
                    "save_merged": bool(self.save_csvs_by_mode.get("merge_only", True)),
                }
        except Exception as exc:
            messagebox.showerror("Input Error", str(exc), parent=self.root)
            return

        key = self._current_state_key()
        self.user_state[key] = target_path
        self.user_state["last_cell_config"] = cell_cfg_label
        save_user_state(
            {
                key: target_path,
                "last_technique": tech,
                "last_cv_workflow": self.cv_workflow_var.get(),
                "last_dunn_model": self.dunn_model_var.get(),
                "last_gcd_workflow": self.gcd_workflow_var.get(),
                "last_cell_config": cell_cfg_label,
            }
        )

        self.run_btn.config(state=tk.DISABLED)
        self.status_var.set(f"Processing {tech} ({cell_cfg_label})...")
        threading.Thread(target=self._run_worker, args=(cfg,), daemon=True).start()

    def _build_cv_weight_args(self, cfg: dict):
        if not self.cv_per_rate_weights:
            return cfg["s_cath"], cfg["s_anod"]
        s_cath_arg = {"default": cfg["s_cath"]}
        s_anod_arg = {"default": cfg["s_anod"]}
        for sr_k, (wc_k, wa_k) in self.cv_per_rate_weights.items():
            s_cath_arg[sr_k] = wc_k
            s_anod_arg[sr_k] = wa_k
        return s_cath_arg, s_anod_arg

    def _run_worker(self, cfg):
        if cfg["technique"] == "CV":
            callbacks = {
                "ask_yes_no": self._ask_yes_no_threadsafe,
                "ask_sheet": self._ask_sheet_threadsafe,
            }
            if cfg.get("cv_workflow") == "dunn_deconvolution":
                try:
                    if dunn_mod is None:
                        detail = f" ({dunn_import_err})" if dunn_import_err else ""
                        raise ImportError(f"Could not import 'dunn_deconvolution.py'{detail}.")
                    s_cath_arg, s_anod_arg = self._build_cv_weight_args(cfg)
                    d_cfg = dict(dunn_mod.DUNN_DEFAULT_CONFIG)
                    d_cfg.update(
                        {
                            "input_dir": cfg["folder_path"],
                            "output_dir": os.path.join(cfg["folder_path"], "output", "Dunn_deconvolution") if cfg["save_csvs"] else None,
                            "save_csvs": cfg["save_csvs"],
                            "input_priority": cfg["file_mode"],
                            "target_scan": cfg["scan_idx"],
                            "deconv_model": cfg.get("deconv_model", "standard_2term"),
                            "grid_points_per_branch": cfg["grid_pts"],
                            "pre_smooth_cycles": True,
                            "s_cath_weight": s_cath_arg,
                            "s_anod_weight": s_anod_arg,
                            "clamp_capacitive": False,
                            "bound_plot_envelope": True,
                            "apply_potential_limits": cfg["apply_limits"],
                            "v_min": cfg["v_min_lim"],
                            "v_max": cfg["v_max_lim"],
                            "ui_callbacks": callbacks,
                        }
                    )
                    d_res = dunn_mod.run_dunn_deconvolution(d_cfg)
                    self.root.after(0, self._finish_dunn_ui, d_res, None)
                except Exception as exc:
                    self.root.after(0, self._finish_dunn_ui, None, str(exc))
            elif os.path.isfile(cfg["folder_path"]):
                try:
                    parsed, errors, source_desc = run_single_cv_file_batch(cfg, callbacks)
                    self.last_cv_folder = os.path.dirname(cfg["folder_path"])
                    self.root.after(0, self._finish_cv_ui, parsed, errors, source_desc)
                except Exception as exc:
                    self.root.after(0, self._finish_cv_ui, [], [str(exc)], "Single CV File")
            else:
                s_cath_arg, s_anod_arg = self._build_cv_weight_args(cfg)
                parsed, errors, _, source_desc = core.process_cv_batch(
                    folder_path=cfg["folder_path"],
                    mass_g=cfg["mass_g"],
                    scan_index=cfg["scan_idx"],
                    v_min_limit=cfg["v_min_lim"],
                    v_max_limit=cfg["v_max_lim"],
                    grid_points=cfg["grid_pts"],
                    s_cath_weight=s_cath_arg,
                    s_anod_weight=s_anod_arg,
                    save_csvs=cfg["save_csvs"],
                    file_mode=cfg["file_mode"],
                    cell_config=cfg["cell_config"],
                    ui_callbacks=callbacks,
                )
                self.last_cv_folder = cfg["folder_path"]
                self.root.after(0, self._finish_cv_ui, parsed, errors, source_desc)
        else:
            errors = []
            payload = {"kind": cfg["gcd_workflow"], "records": [], "merged_items": []}
            try:
                payload = run_gcd_full_workflow(cfg)
            except Exception as exc:
                errors.append(str(exc))

            self.root.after(0, self._finish_gcd_ui, payload, errors, cfg["gcd_workflow"])

    def _finish_cv_ui(self, parsed, errors, source_desc):
        self.run_btn.config(state=tk.NORMAL)
        self.active_technique = "CV"
        self.active_cv_mode = "standard_cv"
        self.results = parsed
        self._rebuild_table_columns(self._active_table_columns())
        self._refresh_table()
        self._refresh_plot()

        if errors:
            messagebox.showwarning("Some Files Skipped/Failed", "\n".join(errors), parent=self.root)

        self.status_var.set(
            f"Done ({source_desc} — {self.cell_config_var.get()}). Processed {len(parsed)} CV file(s)."
        )

    def _finish_dunn_ui(self, d_res, error_msg):
        self.run_btn.config(state=tk.NORMAL)
        self.active_technique = "CV"
        self.active_cv_mode = "dunn_deconvolution"

        if error_msg or not d_res:
            messagebox.showerror("Dunn Deconvolution Error", error_msg or "Unknown error.", parent=self.root)
            self.status_var.set("Dunn's deconvolution failed.")
            return

        self.dunn_summary_rows = d_res.get("summary_rows") or []
        self.dunn_curves_by_rate = d_res.get("curves_by_rate") or {}

        rate_labels = list(self.dunn_curves_by_rate.keys())
        self.dunn_rate_combo["values"] = rate_labels
        configure_adaptive_combobox(self.dunn_rate_combo, 24, self.fonts)
        if rate_labels:
            self.dunn_rate_var.set(rate_labels[-1])

        self._rebuild_table_columns(self._active_table_columns())
        self._refresh_table()
        self._refresh_plot()

        pl = d_res.get("power_law") or {}
        b_note = ""
        if "b_anodic" in pl and "b_cathodic" in pl:
            b_note = f" — b_anod={pl['b_anodic']:.2f}, b_cath={pl['b_cathodic']:.2f}"
        exported = d_res.get("exported_files") or {}
        export_note = "CSVs exported" if exported else "CSV export off"
        self.status_var.set(
            f"Done (Dunn's Deconvolution — {len(self.dunn_summary_rows)} scan rates{b_note} — {export_note})."
        )

        notes = list((d_res.get("validity") or {}).get("messages") or [])
        notes += [w for w in (d_res.get("warnings") or []) if w not in notes and "R2" not in w]
        if notes:
            messagebox.showwarning("Dunn's Deconvolution - please check", "\n\n".join(notes[:8]), parent=self.root)

    def _finish_gcd_ui(self, payload, errors, workflow):
        self.run_btn.config(state=tk.NORMAL)
        self.active_technique = "GCD"
        self.active_gcd_kind = payload.get("kind", "analyzed")
        self.gcd_records = payload.get("records") or []
        self.gcd_merged_items = payload.get("merged_items") or []
        self.last_merged_dir = payload.get("merged_dir")
        self.last_analyzed_dir = payload.get("analyzed_dir")

        save_user_state(
            {
                "last_merged_dir": self.last_merged_dir,
                "last_analyzed_dir": self.last_analyzed_dir,
            }
        )

        self._sync_gcd_plot_selectors()
        self._rebuild_table_columns(self._active_table_columns())
        self._refresh_table()
        self._refresh_plot()

        if errors:
            messagebox.showerror("GCD Error", "\n".join(errors), parent=self.root)

        count = len(self.gcd_merged_items) if self.active_gcd_kind == "merged" else len(self.gcd_records)
        self.status_var.set(
            f"Done (GCD — {workflow} — {self.cell_config_var.get()}). Processed {count} item(s)."
        )

    @staticmethod
    def _format_mass_metric_ui(val, fmt: str) -> str:
        if val is None or not np.isfinite(float(val)):
            return MASS_MISSING_MSG
        return format(float(val), fmt)

    def _refresh_table(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        is_2e = self._is_two_electrode_selected()

        if self.active_technique == "CV":
            cv_wf = CV_WORKFLOW_LABELS.get(self.cv_workflow_var.get(), "standard_cv")
            if cv_wf == "dunn_deconvolution":
                for row in self.dunn_summary_rows:
                    self.tree.insert(
                        "",
                        tk.END,
                        values=(
                            row.get("Scan Rate", ""),
                            row.get("Scan Rate (mV/s)", ""),
                            row.get("Common Window (V)", ""),
                            f"{float(row.get('Total Area (A*V)', 0.0)):.4e}",
                            f"{float(row.get('Capacitive Area (A*V)', 0.0)):.4e}",
                            f"{float(row.get('Diffusion Area (A*V)', 0.0)):.4e}",
                            f"{float(row.get('Capacitive Contribution (%)', 0.0)):.2f}",
                            f"{float(row.get('Diffusion Contribution (%)', 0.0)):.2f}",
                            f"{float(row.get('Mean R2 (Anodic)', 0.0)):.4f}",
                            f"{float(row.get('Mean R2 (Cathodic)', 0.0)):.4f}",
                            f"{float(row.get('b_Anodic', 0.0)):.2f} / {float(row.get('b_Cathodic', 0.0)):.2f}",
                        ),
                    )
                return

            for r in self.results:
                m = r["metrics"]
                cs_val = m.get("Gravimetric_Capacitance (F/g)")
                cell_val = m.get("Cell_Capacitance (F/g)")
                if pd.isna(cell_val) and pd.notna(cs_val):
                    cell_val = float(cs_val) / 4.0 if str(m.get("Cell_Config", "")).startswith("2-") else float(cs_val)

                cs_str = f"{float(cs_val):.3f}" if pd.notna(cs_val) else MASS_MISSING_MSG
                cell_str = f"{float(cell_val):.3f}" if pd.notna(cell_val) else MASS_MISSING_MSG

                if is_2e:
                    row_vals = (
                        r["label"],
                        m["Scan_Cycle"],
                        m["V_min (V)"],
                        m["V_max (V)"],
                        m["Delta_V (V)"],
                        f"{m['Integrated_Area_IdV (A*V)']:.4e}",
                        cell_str,
                        cs_str,
                    )
                else:
                    row_vals = (
                        r["label"],
                        m["Scan_Cycle"],
                        m["V_min (V)"],
                        m["V_max (V)"],
                        m["Delta_V (V)"],
                        f"{m['Integrated_Area_IdV (A*V)']:.4e}",
                        cs_str,
                    )
                self.tree.insert("", tk.END, values=row_vals)

        elif self.active_gcd_kind == "merged":
            for item in self.gcd_merged_items:
                self.tree.insert(
                    "",
                    tk.END,
                    values=(
                        item["folder"],
                        item["cycle"],
                        item["charge_points"],
                        item["discharge_points"],
                        f"{item['total_duration_s']:.2f}",
                        f"{item['ir_drop_v']:.4f}",
                        os.path.basename(item.get("merged_csv") or ""),
                    ),
                )
        else:
            for rec in self.gcd_records:
                d_stats = rec.get("summary", {}).get("discharge", {})
                cap_val = rec.get("capacitance")
                cell_cap_val = rec.get("cell_capacitance", d_stats.get("cell_capacitance"))
                e_val = rec.get("energy_wh_kg", d_stats.get("energy_wh_kg"))
                p_val = rec.get("power_w_kg", d_stats.get("power_w_kg"))

                cell_cs_str = self._format_mass_metric_ui(cell_cap_val, ".3f")
                cs_str = self._format_mass_metric_ui(cap_val, ".3f")
                e_str = self._format_mass_metric_ui(e_val, ".3f")
                p_str = self._format_mass_metric_ui(p_val, ".2f")

                if is_2e:
                    row_vals = (
                        rec["folder"],
                        rec["cycle"],
                        d_stats.get("potential_window_v", ""),
                        self.gcd_vmax_var.get().strip(),
                        f"{rec['discharge_duration_s']:.2f}",
                        f"{rec['ir_drop_v']:.4f}",
                        f"{rec['coulombic_efficiency_pct']:.2f}",
                        cell_cs_str,
                        cs_str,
                        e_str,
                        p_str,
                    )
                else:
                    row_vals = (
                        rec["folder"],
                        rec["cycle"],
                        d_stats.get("potential_window_v", ""),
                        self.gcd_vmax_var.get().strip(),
                        f"{rec['discharge_duration_s']:.2f}",
                        f"{rec['ir_drop_v']:.4f}",
                        f"{rec['coulombic_efficiency_pct']:.2f}",
                        cs_str,
                        e_str,
                        p_str,
                    )
                self.tree.insert("", tk.END, values=row_vals)

    def _filter_gcd_items_for_plot(self):
        """Filter loaded GCD records/merged items by selected Current Density and Cycle(s)."""
        items = self._active_gcd_items_list()
        if not items:
            return []

        sel_j = self.gcd_plot_j_var.get()
        sel_cyc = self.gcd_plot_cyc_var.get()

        if self.gcd_custom_selected_cycles is not None:
            return [
                it for it in items
                if (str(it.get("folder") or "root"), str(it.get("cycle"))) in self.gcd_custom_selected_cycles
            ]

        rate_filtered = [
            it for it in items
            if sel_j == "All Rates" or str(it.get("folder") or "root") == sel_j
        ]

        if sel_cyc == "Last Cycle per Rate":
            last_by_fld = {}
            order = []
            for it in rate_filtered:
                fld = str(it.get("folder") or "root")
                if fld not in last_by_fld:
                    order.append(fld)
                last_by_fld[fld] = it
            return [last_by_fld[fld] for fld in order]

        if sel_cyc.startswith("Cycle "):
            target_c = sel_cyc[len("Cycle "):].strip()
            return [it for it in rate_filtered if str(it.get("cycle")) == target_c]

        return rate_filtered

    def _refresh_plot(self):
        self.ax.clear()
        self._style_matplotlib_axes()

        if self.active_technique == "CV":
            cv_wf = CV_WORKFLOW_LABELS.get(self.cv_workflow_var.get(), "standard_cv")
            if cv_wf == "dunn_deconvolution":
                sel_rate = self.dunn_rate_var.get()
                cdata = self.dunn_curves_by_rate.get(sel_rate)
                if not cdata and self.dunn_curves_by_rate:
                    cdata = next(iter(self.dunn_curves_by_rate.values()))
                if not cdata:
                    self.canvas.draw()
                    return

                ref = self.ref_var.get().strip() or "Ref"
                try:
                    import inspect
                    sig = inspect.signature(dunn_mod.draw_decomposition)
                    if "show_raw" in sig.parameters:
                        dunn_mod.draw_decomposition(
                            self.ax, cdata, ref, show_raw=bool(self.show_raw_dots_var.get())
                        )
                    else:
                        dunn_mod.draw_decomposition(self.ax, cdata, ref)
                except Exception as plot_exc:
                    self.ax.text(
                        0.5, 0.5, f"Dunn Plot Error:\n{plot_exc}",
                        ha="center", va="center", transform=self.ax.transAxes,
                        color="#b00020", fontsize=10, fontweight="bold",
                    )
                self._style_matplotlib_axes()
                self.fig.tight_layout()
                self.canvas.draw()
                return

            if not self.results:
                self.canvas.draw()
                return

            for idx, r in enumerate(self.results):
                color = get_curve_color(idx)
                if self.show_raw_dots_var.get():
                    self.ax.plot(r["v_raw"], r["i_raw"], "o", color=color, alpha=0.25, markersize=3.2)
                self.ax.plot(r["v_smooth"], r["i_smooth"], "-", color=color, linewidth=2.0, label=r["label"])

            ref = self.ref_var.get().strip() or "Ref"
            self.ax.set_xlabel(f"Potential (V vs. {ref})", fontsize=10.5, fontweight="bold")
            self.ax.set_ylabel("Current (A)", fontsize=10.5, fontweight="bold")
            self.ax.set_title("Cyclic Voltammetry Loops", fontsize=12, fontweight="bold", pad=8)
            leg = self.ax.legend(frameon=True, facecolor=THEME["card_white"], edgecolor=THEME["ink"], fontsize=9)
            leg.get_frame().set_linewidth(1.4)
        else:
            plot_items = self._filter_gcd_items_for_plot()
            if not plot_items:
                self.canvas.draw()
                return

            wf = GCD_WORKFLOW_LABELS.get(self.gcd_workflow_var.get(), "merge_and_analyze")
            is_merged = (wf == "merge_only") or (self.active_gcd_kind == "merged")
            df_key = "df_merged" if is_merged else "df_smooth"
            overlay_t0 = bool(self.gcd_overlay_t0_var.get())
            sel_j = self.gcd_plot_j_var.get()

            prev_end_t = None
            prev_end_v = None
            prev_slope = 0.0

            for idx, item in enumerate(plot_items):
                color = get_curve_color(idx)
                df_curve = item.get(df_key)
                if df_curve is None:
                    df_curve = item.get("df_smooth") if "df_smooth" in item else item.get("df_merged")
                if not (isinstance(df_curve, pd.DataFrame) and {"Time (s)", "Potential (V)"}.issubset(df_curve.columns)):
                    continue

                t_arr = pd.to_numeric(df_curve["Time (s)"], errors="coerce").to_numpy(dtype=float)
                v_arr = pd.to_numeric(df_curve["Potential (V)"], errors="coerce").to_numpy(dtype=float)
                valid = np.isfinite(t_arr) & np.isfinite(v_arr)
                t_arr, v_arr = t_arr[valid], v_arr[valid]
                if len(t_arr) == 0:
                    continue

                t_zeroed = t_arr - t_arr[0]
                diffs = np.diff(t_zeroed)
                pos_diffs = diffs[diffs > 1e-9]
                dt_step = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.2

                if overlay_t0 or prev_end_t is None or prev_end_v is None:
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
                    self.ax.plot(bridge_t, bridge_v, "-", color=color, linewidth=2.0)

                prev_end_t = float(t_plot[-1])
                prev_end_v = float(v_arr[-1])
                prev_slope = float((v_arr[-1] - v_arr[-2]) / dt_step) if len(v_arr) > 1 else 0.0

                fld = str(item.get("folder") or "")
                cyc = item.get("cycle")
                if sel_j != "All Rates":
                    lbl = f"Cycle {cyc}"
                else:
                    lbl = f"[{fld}] Cycle {cyc}" if fld else f"Cycle {cyc}"
                self.ax.plot(t_plot, v_arr, "-", color=color, linewidth=2.0, label=lbl)

            kind_tag = "Merged" if is_merged else "Smoothed"
            rate_tag = f" — J = {sel_j}" if sel_j != "All Rates" else ""
            align_tag = "Overlaid t=0s" if overlay_t0 else "Continuous Sequence"
            self.ax.set_xlabel("Time (s)", fontsize=10.5, fontweight="bold")
            self.ax.set_ylabel("Potential (V)", fontsize=10.5, fontweight="bold")
            self.ax.set_title(
                f"Galvanostatic Charge–Discharge ({kind_tag}{rate_tag} • {align_tag})",
                fontsize=12,
                fontweight="bold",
                pad=8,
            )
            handles, _ = self.ax.get_legend_handles_labels()
            if handles:
                leg = self.ax.legend(frameon=True, facecolor=THEME["card_white"], edgecolor=THEME["ink"], fontsize=8.5)
                leg.get_frame().set_linewidth(1.4)

        self.ax.grid(True, linestyle="--", color=THEME["ink"], alpha=0.18, linewidth=1.0)
        self.fig.tight_layout()
        self.canvas.draw()


if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    app = ElectrochemGUI(root)
    root.mainloop()