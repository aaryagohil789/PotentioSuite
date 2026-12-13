"""
dunn_deconvolution.py
=====================
Dunn's deconvolution of cyclic-voltammetry (CV) data recorded at several scan rates
into surface-controlled (capacitive) and diffusion-controlled current.

Supported Deconvolution Models (`deconv_model` / `DUNN_MODEL_LABELS`)
----------------------------------------------------------------------
1. "standard_2term"           : Standard Two-Term Dunn
       i(V, v) = k1(V) * v + k2(V) * v^(1/2)
2. "modified_3term_lag"       : Modified 3-Term Dunn (High-Order Polarization Lag)
       i(V, v) = k1(V) * v + k2(V) * v^(1/2) + k3(V) * v^(3/2)
3. "modified_3term_intercept" : Modified 3-Term Dunn (Background / Leakage Intercept)
       i(V, v) = k0(V) + k1(V) * v + k2(V) * v^(1/2)
4. "variable_exponent"        : Variable-Exponent Modified Dunn
       i(V, v) = k1(V) * v + k2(V) * v^b(V)
5. "trasatti_charge"          : Modified Trasatti Charge Integration
       Q(v) = Q_cap + k_diff * v^(-1/2) + k_lag * v^(1/2)

Public API used by gui.py
-------------------------
    DUNN_DEFAULT_CONFIG                 dict of default settings
    DUNN_MODEL_LABELS                   dict mapping GUI dropdown labels -> internal model IDs
    run_dunn_deconvolution(cfg) -> dict with keys
        summary_rows   list[dict]       one row per scan rate (table in the GUI / summary CSV)
        curves_by_rate OrderedDict      label -> loop arrays used by the GUI plot (scan-rate switch)
        profiles       dict             k1(V), k2(V), k3(V), R2(V), b(V) for both sweeps
        power_law      dict             b_anodic, b_cathodic, R2 of the b fits, ...
        common_window  (v_lo, v_hi)
        exported_files dict             paths of the CSVs written (empty when export is off)
        warnings       list[str]        non-fatal issues (skipped files, clamped scan index, ...)
        skipped        list[str]        files / datasets that could not be used and why
        source_desc    str

Run stand-alone: edit INPUT_FOLDER below and run `python dunn_deconvolution.py`.
"""
from __future__ import annotations

import codecs
import os
import re
import textwrap
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit, lsq_linear

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
INPUT_FOLDER = r"/path/to/cv_data"   # used by the stand-alone CLI only
SHOW_PLOTS_IN_CLI = True

DUNN_MODEL_LABELS: Dict[str, str] = {
    "Standard Two-Term Dunn (k1*v + k2*v^0.5)": "standard_2term",
    "Modified 3-Term Dunn - Lag (k1*v + k2*v^0.5 + k3*v^1.5)": "modified_3term_lag",
    "Modified 3-Term Dunn - Intercept (k0 + k1*v + k2*v^0.5)": "modified_3term_intercept",
    "Variable-Exponent Dunn (k1*v + k2*v^b)": "variable_exponent",
    "Modified Trasatti Charge (Q_cap + k*v^-0.5 + k_lag*v^0.5)": "trasatti_charge",
}

VALID_DECONV_MODELS = set(DUNN_MODEL_LABELS.values())

DUNN_DEFAULT_CONFIG: Dict[str, Any] = {
    # ---- I/O -------------------------------------------------------
    "input_dir": "",
    "output_dir": None,                 # None -> nothing is written
    "save_csvs": True,
    "input_priority": "auto",           # "auto" (Excel first, text fallback) | "excel" | "text"
    # ---- cycle selection ------------------------------------------
    "target_scan": -1,                  # index into the scans of a file: -1 = last, 0 = first ...
    # ---- potential handling ---------------------------------------
    "potential_source": "auto",         # "auto" | "applied" | "measured"
    "apply_potential_limits": False,
    "v_min": None,                      # hard limits (V) on the common window, only if apply_potential_limits
    "v_max": None,
    "window_trim_v": 0.0,               # shrink the common window by this many V at BOTH ends (vertex transients)
    # ---- branch interpolation / Hybrid 2 smoothing ----------------
    "grid_points_per_branch": 500,
    "pre_smooth_cycles": True,          # Hybrid 2 zero-drift noise-scaled spline per sweep branch
    "s_cath_weight": 2.5,               # noise-sigma multiplier (scalar float or dict keyed by scan rate)
    "s_anod_weight": 2.5,               # noise-sigma multiplier (scalar float or dict keyed by scan rate)
    # ---- deconvolution model & regression ---------------------------
    "deconv_model": "standard_2term",   # one of VALID_DECONV_MODELS
    "fit_method": "ols",                # "ols" | "theil_sen" (used for standard_2term)
    "min_scan_rates": 3,                # distinct scan rates required
    "clamp_capacitive": False,          # False preserves turnaround capacitive sign across switching vertices
    "bound_plot_envelope": True,        # where i_cap and i_total share a sign, i_cap may not exceed i_total
    "k1_wrong_warn_pct": 25.0,          # diagnostic threshold for turnaround k1 sign reversal
    # ---- b-value ----------------------------------------------------
    "b_value_mode": "peak",             # value shown in the table: "peak" | "median" | "potential"
    "b_potential": None,                # V, only for b_value_mode == "potential"
    "b_edge_fraction": 0.05,            # ignore this fraction of the window at each end for peak / median b
    # ---- diagnostics ------------------------------------------------
    "r2_warn_threshold": 0.90,
    "verbose": False,
    # ---- GUI hooks ---------------------------------------------------
    "ui_callbacks": None,               # {"ask_yes_no": f(title,msg)->bool, "ask_sheet": f(fname,sheets)->str|None}
}

EXCEL_EXTS = (".xlsx", ".xls")
TEXT_EXTS = (".csv", ".txt")
_OUTPUT_PREFIXES = ("dunn_", "cv_output_", "gcd_", "~$", ".")
_IGNORED_NAMES = {"requirements.txt", "readme.txt", "license.txt"}
SUMMARY_FILE = "dunn_deconvolution_summary.csv"
CURVES_FILE = "dunn_deconvoluted_curves.csv"
PROFILES_FILE = "dunn_k1_k2_profiles.csv"


class DunnError(ValueError):
    """Raised for problems that make a Dunn analysis impossible (shown to the user by the GUI)."""


# =====================================================================
# 2. SMALL HELPERS
# =====================================================================
def _num(series: pd.Series) -> pd.Series:
    """Numeric coercion that also understands decimal commas ('0,005')."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    txt = series.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(txt, errors="coerce")


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _format_rate_label(sr_vs: float) -> str:
    mv = sr_vs * 1000.0
    if np.isclose(mv, round(mv)):
        return f"{int(round(mv))} mV s^-1"
    return f"{mv:g} mV s^-1"


def _resolve_rate_weight(weight_cfg: Any, scan_rate_vs: float, label: Optional[str] = None, default: float = 2.5) -> float:
    """Resolves scalar float or dict keyed by scan rate (V/s or label) to a float weight."""
    if weight_cfg is None:
        return float(default)
    if isinstance(weight_cfg, dict):
        if label is not None and label in weight_cfg and weight_cfg[label] is not None:
            return float(weight_cfg[label])
        for k, v in weight_cfg.items():
            if str(k).strip().lower() == "default":
                continue
            try:
                if np.isclose(float(k), scan_rate_vs, rtol=1e-4, atol=1e-7):
                    return float(v) if v is not None else float(default)
            except (ValueError, TypeError):
                continue
        if "default" in weight_cfg and weight_cfg["default"] is not None:
            return float(weight_cfg["default"])
        return float(default)
    return float(weight_cfg)


def _pick_index(n_items: int, target: Any, what: str, fname: str, warnings: List[str]) -> int:
    try:
        t = -1 if target is None else int(target)
    except (TypeError, ValueError):
        raise DunnError(f"target_scan must be an integer index, got {target!r}.")
    if -n_items <= t < n_items:
        return t
    clamped = n_items - 1 if t > 0 else 0
    warnings.append(
        f"{fname}: requested {what} index {t} but only {n_items} available - used index {clamped} instead."
    )
    return clamped


# =====================================================================
# 3. FILE DISCOVERY & READING (.txt / .csv / .xlsx / .xls)
# =====================================================================
def discover_cv_files(folder: str, priority: str = "auto") -> Tuple[List[str], List[str], str]:
    """
    Returns (primary_files, fallback_files, description).
    'auto' -> Excel is primary, text files are the fallback (used only if Excel does not give enough
    usable scan rates). Output files of this and the other tools are always ignored.
    """
    if not folder or not os.path.isdir(folder):
        raise DunnError(f"Input folder does not exist: {folder!r}")

    excel, text = [], []
    for name in sorted(os.listdir(folder)):
        full = os.path.join(folder, name)
        low = name.lower()
        if not os.path.isfile(full) or low in _IGNORED_NAMES or low.startswith(_OUTPUT_PREFIXES):
            continue
        ext = os.path.splitext(low)[1]
        if ext in EXCEL_EXTS:
            excel.append(full)
        elif ext in TEXT_EXTS:
            text.append(full)

    mode = str(priority or "auto").strip().lower()
    if mode == "excel":
        return excel, [], "Excel (.xlsx/.xls)"
    if mode == "text":
        return text, [], "Text/CSV (.csv/.txt)"
    if excel:
        return excel, text, "Excel (.xlsx/.xls) [Primary]"
    return text, [], "Text/CSV (.csv/.txt) [Fallback]"


_HDR_KEYS = re.compile(r"(potential|current|voltage|ewe|scan|time|\bwe\()", re.I)


def _is_header_cells(cells: List[str]) -> bool:
    hits = [c for c in cells if c and _HDR_KEYS.search(c) and not re.fullmatch(r"[-+\d.,eE\s]+", c)]
    return len(hits) >= 2


def _detect_encoding(path: str) -> str:
    with open(path, "rb") as f:
        raw = f.read(65536)
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            codecs.getincrementaldecoder(enc)().decode(raw, final=False)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin1"


def _pick_delimiter(lines: List[str]) -> Optional[str]:
    best, best_score = None, 0
    for d in ("\t", ";", "|", ","):
        counts = [ln.count(d) for ln in lines if ln.strip()]
        score = min(counts) if counts else 0
        if score > best_score:
            best, best_score = d, score
    return best


def _read_text_table(path: str) -> pd.DataFrame:
    enc = _detect_encoding(path)
    with open(path, "r", encoding=enc, errors="replace") as f:
        head_lines = [next(f, "") for _ in range(400)]
    head_lines = [ln.rstrip("\r\n") for ln in head_lines]

    hdr_idx = 0
    for k, ln in enumerate(head_lines):
        if not ln.strip():
            continue
        cells = [c.strip() for c in re.split(r"[;\t|,]", ln)]
        if _is_header_cells(cells):
            hdr_idx = k
            break

    sample = [ln for ln in head_lines[hdr_idx:hdr_idx + 12] if ln.strip()]
    delim = _pick_delimiter(sample)
    kwargs = dict(encoding=enc, skiprows=hdr_idx, engine="python", on_bad_lines="skip", skipinitialspace=True)
    df = pd.read_csv(path, sep=delim if delim else r"\s+", **kwargs)
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    df = df.loc[:, [c for c in df.columns if not c.lower().startswith("unnamed:")]]
    return df


def _excel_sheet_to_df(xls: pd.ExcelFile, sheet: str) -> Optional[pd.DataFrame]:
    raw = pd.read_excel(xls, sheet_name=sheet, header=None)
    if raw.empty:
        return None
    hdr = 0
    for k in range(min(len(raw), 60)):
        cells = [str(c).strip() for c in raw.iloc[k].tolist() if pd.notna(c)]
        if _is_header_cells(cells):
            hdr = k
            break
    df = raw.iloc[hdr + 1:].reset_index(drop=True)
    df.columns = [str(c).strip() if pd.notna(c) else f"Unnamed: {j}" for j, c in enumerate(raw.iloc[hdr].tolist())]
    return df.loc[:, [c for c in df.columns if not c.lower().startswith("unnamed:")]]


def _read_excel_table(path: str, callbacks: Optional[dict]) -> pd.DataFrame:
    fname = os.path.basename(path)
    try:
        xls = pd.ExcelFile(path)
    except ImportError as exc:
        raise DunnError(f"{exc}  (install it with: pip install xlrd openpyxl)")
    except Exception as exc:
        raise DunnError(f"cannot open workbook (corrupt, password-protected or wrong extension?): {str(exc)[:80]}")
    frames: Dict[str, pd.DataFrame] = {}
    for nm in xls.sheet_names:
        try:
            df = _excel_sheet_to_df(xls, nm)
        except Exception:
            continue
        if df is not None and _find_columns(df) is not None:
            frames[nm] = df
    if not frames:
        raise DunnError("no sheet contains potential and current columns")
    if len(frames) == 1:
        return next(iter(frames.values()))

    names = list(frames.keys())
    chosen = None
    if callbacks and callable(callbacks.get("ask_sheet")):
        chosen = callbacks["ask_sheet"](fname, names)
        if chosen is None:
            raise DunnError("sheet selection cancelled")
    else:
        chosen = names[0]
    return frames[chosen]


def _read_table(path: str, callbacks: Optional[dict]) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in EXCEL_EXTS:
        return _read_excel_table(path, callbacks)
    if ext in TEXT_EXTS:
        return _read_text_table(path)
    raise DunnError(f"unsupported file format '{ext}'")


# =====================================================================
# 4. COLUMN MAPPING, UNITS, SCAN RATE
# =====================================================================
def _unit_factor_current(name: str) -> float:
    m = re.search(r"\(\s*([mnuµμ]?)a\s*\)", name.lower())
    return {"": 1.0, "m": 1e-3, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "n": 1e-9}.get(m.group(1), 1.0) if m else 1.0


def _unit_factor_potential(name: str) -> float:
    return 1e-3 if re.search(r"\(\s*mv\s*\)", name.lower()) else 1.0


def _unit_factor_rate(name: str) -> float:
    return 1e-3 if re.search(r"mv\s*/\s*s", name.lower()) else 1.0


def _find_columns(df: pd.DataFrame) -> Optional[Dict[str, Optional[str]]]:
    """Locate columns without any user interaction. Returns None when potential or current is missing."""
    cols = {str(c).strip().lower(): c for c in df.columns}

    def first(pred):
        for k, c in cols.items():
            if pred(k):
                return c
        return None

    applied = first(lambda k: "potential applied" in k)
    measured = first(lambda k: "we(1).potential" in k) or first(
        lambda k: ("potential" in k or "voltage" in k or k.startswith("ewe")) and "applied" not in k and "scan" not in k
    )
    current = first(lambda k: "we(1).current" in k) or first(lambda k: "current" in k and "density" not in k)
    if current is None or (applied is None and measured is None):
        return None

    scan = first(lambda k: k == "scan") or first(
        lambda k: (k.startswith("scan") and "rate" not in k) or k in ("cycle", "cycle number")
    )
    rate = first(lambda k: "scan rate" in k or "scanrate" in k)
    time_c = first(lambda k: k.startswith("time") or " time" in k)
    return {"applied": applied, "measured": measured, "current": current, "scan": scan, "rate": rate, "time": time_c}


def _choose_potential_column(colmap, fname, cfg, callbacks, state, warnings) -> str:
    src = str(cfg.get("potential_source", "auto")).lower()
    applied, measured = colmap["applied"], colmap["measured"]
    if src == "applied":
        if applied is None:
            raise DunnError("'Potential applied (V)' column missing (potential_source='applied')")
        return applied
    if src == "measured":
        if measured is None:
            raise DunnError("measured potential column missing (potential_source='measured')")
        return measured
    if applied is not None:
        return applied

    if state.get("accept_measured") is None:
        msg = (
            f"'Potential applied (V)' column is missing in '{fname}'.\n"
            f"Do you want to proceed with '{measured}'?\n(This answer is used for all files in this run.)"
        )
        if callbacks and callable(callbacks.get("ask_yes_no")):
            state["accept_measured"] = bool(callbacks["ask_yes_no"]("Missing Potential Applied Column", msg))
        else:
            try:
                state["accept_measured"] = input(f"\n[WARNING] {msg} (y/n): ").strip().lower() == "y"
            except EOFError:
                state["accept_measured"] = True
                warnings.append("Non-interactive run: measured potential used because 'Potential applied' is missing.")
    if not state["accept_measured"]:
        raise DunnError(f"user declined using '{measured}'")
    return measured


def _scan_rate_from_filename(name: str) -> Optional[float]:
    stem = os.path.splitext(os.path.basename(name))[0]
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*[_\- ]*\s*(mv|v)(?![a-z])", stem, re.I)
    if not m:
        return None
    val = float(m.group(1))
    return val / 1000.0 if m.group(2).lower() == "mv" else val


def _find_turning_points(v: np.ndarray, rel_thr: float = 0.10) -> Tuple[List[Tuple[int, int]], int]:
    """
    Noise-tolerant (hysteresis) detection of the potential reversal vertices.
    Returns ([(index, +1 for V_max / -1 for V_min), ...], d0) where d0 is the sweep direction at the first
    sample (+1 rising, -1 falling). Vertices at the very start / end of the record are not listed.
    """
    v = np.asarray(v, dtype=float)
    n = len(v)
    if n < 8:
        return [], 0
    rng = float(np.max(v) - np.min(v))
    if not np.isfinite(rng) or rng <= 0:
        return [], 0

    w = max(3, int(round(n * 0.01)))
    w += (w % 2 == 0)
    vs = median_filter(v, size=w, mode="nearest")
    thr = rel_thr * rng
    eps = max(1.5 * float(np.median(np.abs(np.diff(vs)))), 0.002 * rng)

    tps: List[Tuple[int, int]] = []
    d0, direction = 0, 0
    i_hi = i_lo = 0
    for k in range(1, n):
        x = vs[k]
        if direction == 0:
            if x > vs[i_hi]:
                i_hi = k
            if x < vs[i_lo]:
                i_lo = k
            if vs[i_hi] - x >= thr:
                if i_hi >= 2 and vs[i_hi] - vs[0] >= eps:
                    tps.append((i_hi, +1))
                    d0 = +1
                else:
                    d0 = -1
                direction, i_lo = -1, k
            elif x - vs[i_lo] >= thr:
                if i_lo >= 2 and vs[0] - vs[i_lo] >= eps:
                    tps.append((i_lo, -1))
                    d0 = -1
                else:
                    d0 = +1
                direction, i_hi = +1, k
        elif direction == -1:
            if x < vs[i_lo]:
                i_lo = k
            elif x - vs[i_lo] >= thr:
                tps.append((i_lo, -1))
                direction, i_hi = +1, k
        else:
            if x > vs[i_hi]:
                i_hi = k
            elif vs[i_hi] - x >= thr:
                tps.append((i_hi, +1))
                direction, i_lo = -1, k

    if direction == -1 and i_lo <= n - 2 and vs[-1] - vs[i_lo] >= eps:
        tps.append((i_lo, -1))
    elif direction == +1 and i_hi <= n - 2 and vs[i_hi] - vs[-1] >= eps:
        tps.append((i_hi, +1))
    if direction == 0:
        return [], 0

    refined: List[Tuple[int, int]] = []
    for idx, typ in tps:
        lo, hi = max(0, idx - w), min(n, idx + w + 1)
        j = int(np.argmax(v[lo:hi]) if typ > 0 else np.argmin(v[lo:hi]))
        refined.append((lo + j, typ))
    return refined, d0


def _derive_scan_rate(v: np.ndarray, t: Optional[np.ndarray]) -> Optional[float]:
    """|dE/dt| from the longest monotonic segments (least-squares slope, robust to potential noise)."""
    if t is None or len(v) < 10 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        return None
    tps, _ = _find_turning_points(v)
    bounds = [0] + [i for i, _ in tps] + [len(v) - 1]
    slopes = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a >= 10:
            slopes.append(abs(np.polyfit(t[a:b + 1], v[a:b + 1], 1)[0]))
    if slopes:
        return float(np.median(slopes))
    dv = np.abs(np.diff(v)) / np.diff(t)
    dv = dv[dv > 1e-6]
    return float(np.median(dv)) if len(dv) else None


# =====================================================================
# 5. DATASET EXTRACTION (file -> one cycle per scan rate)
# =====================================================================
def _extract_datasets(df: pd.DataFrame, fname: str, cfg: dict, callbacks, state, warnings) -> List[dict]:
    colmap = _find_columns(df)
    if colmap is None:
        raise DunnError(f"required potential/current columns not found. Columns: {list(df.columns)}")
    pot_col = _choose_potential_column(colmap, fname, cfg, callbacks, state, warnings)

    work = pd.DataFrame(
        {
            "v": _num(df[pot_col]) * _unit_factor_potential(pot_col),
            "i": _num(df[colmap["current"]]) * _unit_factor_current(colmap["current"]),
        }
    )
    work["t"] = _num(df[colmap["time"]]) if colmap["time"] else np.nan
    work["scan"] = _num(df[colmap["scan"]]) if colmap["scan"] else np.nan
    if colmap["rate"]:
        work["sr"] = _num(df[colmap["rate"]]) * _unit_factor_rate(colmap["rate"])
        work["sr"] = work["sr"].where(work["sr"] > 0).ffill()
    else:
        work["sr"] = np.nan

    work = work[np.isfinite(work["v"]) & np.isfinite(work["i"])].reset_index(drop=True)
    if len(work) < 20:
        raise DunnError(f"only {len(work)} valid (potential, current) rows")

    if work["sr"].notna().any():
        keys = np.round(work["sr"].to_numpy(), 9)
        groups = [(float(k), work[keys == k]) for k in pd.unique(keys[~np.isnan(keys)])]
        if work["sr"].isna().any():
            warnings.append(f"{fname}: {int(work['sr'].isna().sum())} rows before the first scan-rate entry were ignored.")
    else:
        groups = [(None, work)]

    datasets = []
    for col_rate, sub in groups:
        sub = sub.reset_index(drop=True)
        tag = fname if len(groups) == 1 else f"{fname} [{_format_rate_label(col_rate)}]"

        scan_ok = sub["scan"].notna().any()
        scan_no: Optional[int] = None
        if scan_ok:
            scans = list(pd.unique(sub["scan"].dropna()))
            sel = scans[_pick_index(len(scans), cfg.get("target_scan"), "scan", tag, warnings)]
            cyc = sub[sub["scan"] == sel].reset_index(drop=True)
            scan_no = int(sel)
        else:
            cyc = sub
            tps, _ = _find_turning_points(cyc["v"].to_numpy())
            if len(tps) >= 3:
                n_cyc = (len(tps) - 1) // 2
                j = _pick_index(n_cyc, cfg.get("target_scan"), "cycle", tag, warnings)
                j = j % n_cyc
                cyc = cyc.iloc[tps[2 * j][0]: tps[2 * j + 2][0] + 1].reset_index(drop=True)
                scan_no = j + 1
            else:
                scan_no = 1

        v = cyc["v"].to_numpy(dtype=float)
        i = cyc["i"].to_numpy(dtype=float)
        t = cyc["t"].to_numpy(dtype=float) if cyc["t"].notna().all() else None

        derived = _derive_scan_rate(v, t)
        if col_rate is not None:
            sr = col_rate
            if derived and abs(derived / col_rate - 1.0) > 0.15:
                warnings.append(
                    f"{tag}: scan rate column says {col_rate * 1000:g} mV/s but E(t) slope gives "
                    f"{derived * 1000:g} mV/s - the column value was used."
                )
        elif derived:
            sr = derived
            warnings.append(f"{tag}: no scan-rate column - {sr * 1000:.4g} mV/s derived from E(t).")
        else:
            sr = _scan_rate_from_filename(fname)
            if sr is None:
                raise DunnError("could not determine the scan rate (no column, no usable Time column, none in file name)")
            warnings.append(f"{tag}: scan rate {sr * 1000:g} mV/s taken from the file name.")
        if not (np.isfinite(sr) and sr > 0):
            raise DunnError(f"invalid scan rate {sr}")

        datasets.append({"file": tag, "scan": scan_no, "scan_rate": float(sr), "v": v, "i": i})
    return datasets


# =====================================================================
# 6. BRANCH SPLITTING & HYBRID 2 ZERO-DRIFT I(V) SMOOTHING
# =====================================================================
def _potential_noise(v: np.ndarray) -> Tuple[float, float]:
    """
    (sigma_v, step): robust noise of the potential record and the median potential step per sample.
    """
    n = len(v)
    step = float(np.median(np.abs(np.diff(median_filter(v, size=7, mode="nearest")))))
    step = max(step, float(np.ptp(v)) / max(n, 1), 1e-12)
    if n < 10:
        return 0.0, step
    d2 = v[2:] - 2.0 * v[1:-1] + v[:-2]
    sigma = 1.4826 * float(np.median(np.abs(d2 - np.median(d2)))) / np.sqrt(6.0)
    uniq = np.unique(np.round(v, 9))
    quantum = float(np.min(np.diff(uniq))) if len(uniq) > 1 else 0.0
    if sigma < 0.05 * step or (quantum > 0 and sigma < 0.5 * quantum):
        sigma = 0.0
    return sigma, step


def _estimate_noise_sigma(y: np.ndarray) -> float:
    """Robustly estimates high-frequency current noise sigma via second differences."""
    if len(y) < 5:
        return float(np.std(y) * 0.01)
    d2 = np.diff(y, n=2)
    mad_d2 = 1.4826 * float(np.median(np.abs(d2 - np.median(d2))))
    return mad_d2 / np.sqrt(6.0)


def _split_branches(v: np.ndarray, tag: str) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Index sets of the cathodic (V decreasing) and anodic (V increasing) sweep.
    """
    tps, d0 = _find_turning_points(v)
    if not tps:
        raise DunnError(f"{tag}: no potential reversal found - a complete CV loop is required")
    sigma, step = _potential_noise(v)
    guard = 0 if sigma == 0.0 else int(np.ceil(3.0 * sigma / step)) + 1
    vertex_set = {i for i, _ in tps}
    bounds = [0] + [i for i, _ in tps] + [len(v) - 1]
    cat, an, d = [], [], d0
    for a, b in zip(bounds[:-1], bounds[1:]):
        a2 = a + guard if a in vertex_set else a
        b2 = b - guard if b in vertex_set else b
        if b2 > a2:
            (cat if d < 0 else an).append(np.arange(a2, b2 + 1))
        d = -d
    if not cat or not an:
        raise DunnError(f"{tag}: could not find both a cathodic and an anodic sweep")
    return np.concatenate(cat), np.concatenate(an), sigma


def _branch_curve(
    v: np.ndarray,
    i: np.ndarray,
    idx: np.ndarray,
    smooth: bool,
    weight: float,
    bin_w: float,
    notes: List[str],
    tag: str,
    i_anchor_low: Optional[float] = None,
    i_anchor_high: Optional[float] = None,
):
    """
    Reduce one sweep to a single-valued I(V) using Hybrid 2 zero-drift noise-scaled
    UnivariateSpline + 4% edge-only sharp vertex closure (matching cv_smoothener_analyzer.py).
    """
    tab = pd.DataFrame({"v": v[idx], "i": i[idx]}).sort_values(by=["v"])
    if bin_w > 0:
        key = np.floor((tab["v"].to_numpy(dtype=float) - float(tab["v"].iloc[0])) / bin_w).astype(np.int64)
        tab = tab.groupby(key).agg(v=("v", "mean"), i=("i", "median"))
    else:
        tab["v"] = np.round(tab["v"], 9)
        tab = tab.groupby("v", as_index=False)["i"].mean()
    tab = tab.sort_values(by=["v"]).reset_index(drop=True)
    vb = tab["v"].to_numpy(dtype=float)
    ib = tab["i"].to_numpy(dtype=float)
    if len(vb) < 4:
        raise DunnError(f"{tag}: a sweep branch has fewer than 4 distinct potentials")

    def linear(q):
        return np.interp(q, vb, ib)

    if not smooth or len(vb) < 8:
        return vb, ib, linear

    try:
        sigma_noise = _estimate_noise_sigma(ib)
        mult = float(weight) if (weight is not None and float(weight) >= 0) else 2.5
        s_val = len(vb) * (mult * sigma_noise) ** 2

        spl = UnivariateSpline(vb, ib, s=s_val, k=3, ext=0)
        mean_drift = float(np.mean(np.asarray(spl(vb), dtype=float) - ib))

        v_lo_b = float(vb[0])
        v_hi_b = float(vb[-1])
        delta_v_b = max(v_hi_b - v_lo_b, 1e-12)
        edge_span = 0.04 * delta_v_b

        target_lo = float(i_anchor_low) if i_anchor_low is not None else float(ib[0])
        target_hi = float(i_anchor_high) if i_anchor_high is not None else float(ib[-1])
        tol = 0.25 * max(float(np.ptp(ib)), 1e-30)

        def _eval_base(q_arr):
            ys_raw = np.asarray(spl(q_arr), dtype=float) - mean_drift
            lin = np.interp(np.clip(q_arr, v_lo_b, v_hi_b), vb, ib)
            return np.where(np.isfinite(ys_raw) & (np.abs(ys_raw - lin) <= tol), ys_raw, lin)

        end_vals = _eval_base(np.array([v_lo_b, v_hi_b], dtype=float))
        y_end_lo = float(end_vals[0])
        y_end_hi = float(end_vals[1])

        def smooth_f(q):
            q_arr = np.asarray(q, dtype=float)
            ys_base = _eval_base(q_arr)
            w_low = np.clip(1.0 - (q_arr - v_lo_b) / edge_span, 0.0, 1.0)
            w_high = np.clip(1.0 - (v_hi_b - q_arr) / edge_span, 0.0, 1.0)
            return ys_base + w_low * (target_lo - y_end_lo) + w_high * (target_hi - y_end_hi)

        probe = np.linspace(v_lo_b, v_hi_b, 4000)
        if np.any(np.abs((np.asarray(spl(probe), dtype=float) - mean_drift) - np.interp(probe, vb, ib)) > tol):
            notes.append(f"{tag}: spline smoothing oscillated near a sweep end - linear interpolation used at those points.")
        return vb, ib, smooth_f
    except Exception:
        return vb, ib, linear


def _prepare_dataset(ds: dict, cfg: dict, notes: Optional[List[str]] = None) -> dict:
    notes = notes if notes is not None else []
    cat_idx, an_idx, sigma = _split_branches(ds["v"], ds["file"])
    if sigma > 0:
        notes.append(
            f"{ds['file']}: potential record is noisy (sigma = {sigma * 1000:.1f} mV) - vertices were guarded and "
            "branches median-binned. 'Potential applied (V)' gives cleaner results when available."
        )
    bin_w = 2.0 * sigma
    smooth = bool(cfg.get("pre_smooth_cycles", True))
    sr_vs = float(ds["scan_rate"])
    lbl = _format_rate_label(sr_vs)

    w_cath = _resolve_rate_weight(cfg.get("s_cath_weight"), sr_vs, label=lbl, default=2.5)
    w_anod = _resolve_rate_weight(cfg.get("s_anod_weight"), sr_vs, label=lbl, default=2.5)

    v_arr = ds["v"]
    i_arr = ds["i"]

    # FIX: each branch is pinned to its OWN end-point currents (no shared vertex current), so the
    # plotted total never departs from the measured data; the loop closes with a vertical segment.
    vc, _, f_cat = _branch_curve(v_arr, i_arr, cat_idx, smooth, w_cath, bin_w, notes, ds["file"])
    va, _, f_an = _branch_curve(v_arr, i_arr, an_idx, smooth, w_anod, bin_w, notes, ds["file"])
    out = dict(ds)
    out.update(
        f_cat=f_cat, f_an=f_an,
        cov=(float(max(vc[0], va[0])), float(min(vc[-1], va[-1]))),
        span=float(max(vc[-1], va[-1]) - min(vc[0], va[0])),
        label=lbl,
        sigma_v=sigma,
    )
    return out


# =====================================================================
# 7. REGRESSION CORE (ALL 5 DECONVOLUTION MODELS — NATURAL TURNAROUNDS)
# =====================================================================
def _fit_k1_k2(rates: np.ndarray, I: np.ndarray, method: str = "ols"):
    """
    Fit i/v^0.5 = k1 * v^0.5 + k2 at every potential (columns of I; rows = scan rates).
    Returns k1, k2, r2 (arrays over potential). R2 refers to the linearised plot i/v^0.5 vs v^0.5.
    """
    x = np.sqrt(rates)
    Y = I / x[:, None]
    n = len(x)
    if method == "theil_sen":
        a, b = np.triu_indices(n, k=1)
        ok = np.abs(x[b] - x[a]) > 1e-12
        a, b = a[ok], b[ok]
        slopes = (Y[b] - Y[a]) / (x[b] - x[a])[:, None]
        k1 = np.median(slopes, axis=0)
        k2 = np.median(Y - k1[None, :] * x[:, None], axis=0)
    else:
        xm = x.mean()
        sxx = float(np.sum((x - xm) ** 2))
        if sxx <= 0:
            raise DunnError("all scan rates are identical - cannot separate k1 and k2")
        Ym = Y.mean(axis=0)
        k1 = ((x - xm)[:, None] * (Y - Ym[None, :])).sum(axis=0) / sxx
        k2 = Ym - k1 * xm
    yhat = k1[None, :] * x[:, None] + k2[None, :]
    ss_res = ((Y - yhat) ** 2).sum(axis=0)
    ss_tot = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 1e-300, 1.0 - ss_res / ss_tot, np.nan)
    return k1, k2, r2


def _constrain_capacitance(k1: np.ndarray, sweep_sign: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Diagnostic check: identifies potentials where k1*v has opposite sign to the main sweep
    direction (which occurs naturally during resistive/RC turnaround transients right after
    switching potential).
    """
    wrong = (sweep_sign * k1) < 0
    return np.where(wrong, 0.0, k1), wrong


def _refit_k2(rates: np.ndarray, I: np.ndarray, k1_used: np.ndarray) -> np.ndarray:
    """Least-squares k2 in  i = k1_used*v + k2*v^0.5  (k1_used fixed)."""
    return ((I - k1_used[None, :] * rates[:, None]) * np.sqrt(rates)[:, None]).sum(axis=0) / np.sum(rates)


def _fit_branch_model(
    rates: np.ndarray,
    I: np.ndarray,
    sweep_sign: int,
    model: str = "standard_2term",
    fit_method: str = "ols",
    clamp: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Unified potential-resolved regression for one CV sweep branch (shape: n_rates x n_grid).
    By default (`clamp=False`), preserves natural regressed k1(V) across capacitive
    turnaround transients so i_cap(V) connects smoothly into both switching vertices
    without flat-lining along 0 mA.

    Supports:
      - "standard_2term"           : i(v) = k1*v + k2*v^0.5
      - "modified_3term_lag"       : i(v) = k1*v + k2*v^0.5 + k3*v^1.5
      - "modified_3term_intercept" : i(v) = k0 + k1*v + k2*v^0.5
      - "variable_exponent"        : i(v) = k1*v + k2*v^b
    """
    if model == "standard_2term":
        k1_tb, k2_tb, r2 = _fit_k1_k2(rates, I, fit_method)
        _, wrong = _constrain_capacitance(k1_tb, sweep_sign)
        if clamp:
            k1 = np.where(wrong, 0.0, k1_tb)
            k2 = np.where(wrong, _refit_k2(rates, I, k1), k2_tb)
        else:
            k1, k2 = k1_tb, k2_tb
        cap = k1[None, :] * rates[:, None]
        diff = k2[None, :] * np.sqrt(rates)[:, None]
        extra = np.zeros_like(I)
        return {
            "cap": cap,
            "diff": diff,
            "extra": extra,
            "fit": cap + diff,
            "k1": k1,
            "k2": k2,
            "k3": np.zeros_like(k1),
            "k1_tb": k1_tb,
            "k2_tb": k2_tb,
            "r2": r2,
            "wrong": wrong,
        }

    n_r, n_g = I.shape
    cap = np.zeros((n_r, n_g))
    diff = np.zeros((n_r, n_g))
    extra = np.zeros((n_r, n_g))
    k1_arr = np.zeros(n_g)
    k2_arr = np.zeros(n_g)
    k3_arr = np.zeros(n_g)
    k1_tb = np.zeros(n_g)
    k2_tb = np.zeros(n_g)
    r2_arr = np.full(n_g, np.nan)

    k1_lo = 0.0 if clamp else -np.inf

    for j in range(n_g):
        y_mag = sweep_sign * I[:, j]  # positive along expected sweep polarity

        if model == "modified_3term_lag":
            X = np.column_stack([rates, np.sqrt(rates), np.power(rates, 1.5)])
            c_uncon, _, _, _ = np.linalg.lstsq(X, y_mag, rcond=None)
            k1_tb[j], k2_tb[j] = sweep_sign * c_uncon[0], sweep_sign * c_uncon[1]
            c = lsq_linear(X, y_mag, bounds=([k1_lo, 0.0, -np.inf], [np.inf, np.inf, np.inf])).x
            k1_m, k2_m, k3_m = c
            cap[:, j] = sweep_sign * k1_m * rates
            diff[:, j] = sweep_sign * k2_m * np.sqrt(rates)
            extra[:, j] = sweep_sign * k3_m * np.power(rates, 1.5)
            k1_arr[j], k2_arr[j], k3_arr[j] = sweep_sign * k1_m, sweep_sign * k2_m, sweep_sign * k3_m

        elif model == "modified_3term_intercept":
            X = np.column_stack([np.ones_like(rates), rates, np.sqrt(rates)])
            c_uncon, _, _, _ = np.linalg.lstsq(X, y_mag, rcond=None)
            k1_tb[j], k2_tb[j] = sweep_sign * c_uncon[1], sweep_sign * c_uncon[2]
            c = lsq_linear(X, y_mag, bounds=([-np.inf, k1_lo, 0.0], [np.inf, np.inf, np.inf])).x
            k0_m, k1_m, k2_m = c
            cap[:, j] = sweep_sign * k1_m * rates
            diff[:, j] = sweep_sign * k2_m * np.sqrt(rates)
            extra[:, j] = sweep_sign * k0_m
            k1_arr[j], k2_arr[j], k3_arr[j] = sweep_sign * k1_m, sweep_sign * k2_m, sweep_sign * k0_m

        elif model == "variable_exponent":
            # profile search over b: for each b the model is linear in (k1, k2) -> exact bounded LSQ
            best = None
            for b_try in np.linspace(0.30, 0.90, 61):
                Xb = np.column_stack([rates, np.power(rates, b_try)])
                sol = lsq_linear(Xb, y_mag, bounds=([k1_lo, 0.0], [np.inf, np.inf]))
                if best is None or sol.cost < best[0]:
                    best = (sol.cost, b_try, sol.x)
            _, b0, (k10, k20) = best
            try:
                sc = max(float(np.max(np.abs(y_mag))), 1e-30)
                popt, _ = curve_fit(lambda v, k1_p, k2_p, b_p: k1_p * v + k2_p * np.power(v, b_p),
                                    rates, y_mag / sc, p0=[k10 / sc, max(k20 / sc, 1e-12), b0],
                                    bounds=([k1_lo, 0.0, 0.30], [np.inf, np.inf, 0.90]), maxfev=5000)
                k1_m, k2_m, b_m = popt[0] * sc, popt[1] * sc, popt[2]
            except Exception:
                k1_m, k2_m, b_m = k10, k20, b0
            k1_tb[j], k2_tb[j] = sweep_sign * k1_m, sweep_sign * k2_m
            cap[:, j] = sweep_sign * k1_m * rates
            diff[:, j] = sweep_sign * k2_m * np.power(rates, b_m)
            k1_arr[j], k2_arr[j], k3_arr[j] = sweep_sign * k1_m, sweep_sign * k2_m, b_m

        else:
            raise DunnError(f"Unknown deconvolution model: {model!r}")

        y_fit = cap[:, j] + diff[:, j] + extra[:, j]
        ss_res = float(np.sum((I[:, j] - y_fit) ** 2))
        ss_tot = float(np.sum((I[:, j] - np.mean(I[:, j])) ** 2))
        if ss_tot > 1e-300:
            r2_arr[j] = 1.0 - ss_res / ss_tot

    wrong = (sweep_sign * k1_tb) < 0
    return {
        "cap": cap,
        "diff": diff,
        "extra": extra,
        "fit": cap + diff + extra,
        "k1": k1_arr,
        "k2": k2_arr,
        "k3": k3_arr,
        "k1_tb": k1_tb,
        "k2_tb": k2_tb,
        "r2": r2_arr,
        "wrong": wrong,
    }


def _bound_inside_cv_loop(
    cap_c: np.ndarray,
    cap_a: np.ndarray,
    tot_c: np.ndarray,
    tot_a: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Keeps the deconvolved capacitive loop strictly nested inside the total CV envelope
    (tot_c <= cap_c <= cap_a <= tot_a) with smooth continuity across zero-current crossings,
    preventing step notches where i_total and i_cap cross 0 mA at slightly different potentials.
    """
    lo_env = np.minimum(tot_c, tot_a)
    hi_env = np.maximum(tot_c, tot_a)

    cap_c_b = np.clip(cap_c, lo_env, hi_env)
    cap_a_b = np.clip(cap_a, lo_env, hi_env)

    # Ensure anodic capacitive branch stays >= cathodic capacitive branch without crossing
    mid = 0.5 * (cap_c_b + cap_a_b)
    cross = cap_c_b > cap_a_b
    cap_c_b = np.where(cross, mid, cap_c_b)
    cap_a_b = np.where(cross, mid, cap_a_b)
    return cap_c_b, cap_a_b


def _close_capacitive_vertices(
    cap_c: np.ndarray,
    cap_a: np.ndarray,
    tot_c: np.ndarray,
    tot_a: np.ndarray,
    w_low: np.ndarray,
    w_high: np.ndarray,
    use_bound: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Connects the cathodic and anodic capacitive current curves cleanly at both
    switching vertices (V_min and V_max) using a localized 4% edge taper to their
    shared vertex current, preserving sharp corners inside the total CV envelope.
    """
    if use_bound:
        cap_c, cap_a = _bound_inside_cv_loop(cap_c, cap_a, tot_c, tot_a)

    cap_v_lo = 0.5 * (float(cap_c[0]) + float(cap_a[0]))
    cap_v_hi = 0.5 * (float(cap_c[-1]) + float(cap_a[-1]))

    cap_c = cap_c + w_low * (cap_v_lo - float(cap_c[0])) + w_high * (cap_v_hi - float(cap_c[-1]))
    cap_a = cap_a + w_low * (cap_v_lo - float(cap_a[0])) + w_high * (cap_v_hi - float(cap_a[-1]))

    if use_bound:
        cap_c, cap_a = _bound_inside_cv_loop(cap_c, cap_a, tot_c, tot_a)

    return cap_c, cap_a


def _current_r2_from_fit(I: np.ndarray, fit: np.ndarray) -> float:
    """Variance-weighted R2 of i(V, v) over all potentials and scan rates (fit quality in current space)."""
    ss_res = float(np.sum((I - fit) ** 2))
    ss_tot = float(np.sum((I - I.mean(axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-300 else np.nan


def _loglog_slope(rates: np.ndarray, vals: np.ndarray) -> Tuple[float, float]:
    """b and R2 of log|val| vs log v; NaN when any value is zero or the sign changes."""
    vals = np.asarray(vals, dtype=float)
    if len(vals) < 2 or np.any(vals == 0) or not (np.all(vals > 0) or np.all(vals < 0)):
        return np.nan, np.nan
    x, y = np.log(rates), np.log(np.abs(vals))
    if np.ptp(x) <= 0:
        return np.nan, np.nan
    b, a = np.polyfit(x, y, 1)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - (b * x + a)) ** 2)) / ss_tot if ss_tot > 1e-300 else np.nan
    return float(b), float(r2)


def _b_profile(rates: np.ndarray, I: np.ndarray) -> np.ndarray:
    """b(V) from log|i| vs log v at every potential (NaN where the current changes sign / is zero)."""
    valid = np.all(I > 0, axis=0) | np.all(I < 0, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        Y = np.log(np.abs(I))
    x = np.log(rates)
    xm = x.mean()
    sxx = float(np.sum((x - xm) ** 2))
    b = np.full(I.shape[1], np.nan)
    if sxx > 0:
        b[valid] = ((x - xm)[:, None] * (Y[:, valid] - Y[:, valid].mean(axis=0))).sum(axis=0) / sxx
    return b


# =====================================================================
# 8. MAIN ENGINE
# =====================================================================
def _load_all(files: List[str], cfg: dict, callbacks, state, warnings, skipped) -> List[dict]:
    prepared: List[dict] = []
    for path in files:
        fname = os.path.basename(path)
        try:
            df = _read_table(path, callbacks)
            for ds in _extract_datasets(df, fname, cfg, callbacks, state, warnings):
                prepared.append(_prepare_dataset(ds, cfg, warnings))
        except Exception as exc:
            skipped.append(f"{fname}: {exc}")
    return prepared


def _validate_bound(val, name):
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        raise DunnError(f"{name} must be a number or None, got {val!r}")


def run_dunn_deconvolution(cfg: Optional[dict] = None) -> Dict[str, Any]:
    c = dict(DUNN_DEFAULT_CONFIG)
    c.update(cfg or {})
    callbacks = c.get("ui_callbacks")
    warnings: List[str] = []
    skipped: List[str] = []
    state: Dict[str, Any] = {"accept_measured": None}
    min_rates = max(2, int(c.get("min_scan_rates", 3)))
    n_grid = int(min(max(int(c.get("grid_points_per_branch", 500)), 20), 20000))

    deconv_model = str(c.get("deconv_model", "standard_2term")).strip().lower()
    if deconv_model not in VALID_DECONV_MODELS:
        raise DunnError(f"deconv_model must be one of {sorted(VALID_DECONV_MODELS)}, got {deconv_model!r}")

    fit_method = str(c.get("fit_method", "ols")).lower()
    if fit_method not in {"ols", "theil_sen"}:
        raise DunnError("fit_method must be 'ols' or 'theil_sen'")
    b_mode = str(c.get("b_value_mode", "peak")).lower()
    if b_mode not in {"peak", "median", "potential"}:
        raise DunnError("b_value_mode must be 'peak', 'median' or 'potential'")

    # ---------------- 1. read every file ------------------------------
    primary, fallback, source_desc = discover_cv_files(c["input_dir"], c.get("input_priority", "auto"))
    if not primary and not fallback:
        raise DunnError(f"No CV files (.txt/.csv/.xlsx/.xls) found in: {c['input_dir']}")
    prepared = _load_all(primary, c, callbacks, state, warnings, skipped)
    if len({round(p["scan_rate"], 9) for p in prepared}) < min_rates and fallback:
        warnings.append("Excel files gave too few scan rates - CSV/TXT files were added as a fallback.")
        prepared += _load_all(fallback, c, callbacks, state, warnings, skipped)
        source_desc += " + Text/CSV fallback"

    if len({round(p["scan_rate"], 9) for p in prepared}) < min_rates:
        detail = "\n".join(f"  - {s}" for s in skipped) or "  (no file could be read)"
        raise DunnError(
            f"Dunn's deconvolution needs at least {min_rates} different scan rates, "
            f"but only {len({round(p['scan_rate'], 9) for p in prepared})} usable were found.\n{detail}"
        )

    unique_sets: List[dict] = []
    for p in prepared:
        dup = next((u for u in unique_sets if abs(u["scan_rate"] - p["scan_rate"]) < 1e-12
                    and u["v"].shape == p["v"].shape and np.array_equal(u["v"], p["v"]) and np.array_equal(u["i"], p["i"])), None)
        if dup is not None:
            warnings.append(f"{p['file']} contains exactly the same data as {dup['file']} - it was used only once.")
        else:
            unique_sets.append(p)
    prepared = unique_sets
    if len({round(p["scan_rate"], 9) for p in prepared}) < min_rates:
        raise DunnError(f"Dunn's deconvolution needs at least {min_rates} different scan rates after removing duplicates.")
    prepared.sort(key=lambda p: p["scan_rate"])
    used: Dict[str, int] = {}
    for p in prepared:
        base = p["label"]
        used[base] = used.get(base, 0) + 1
        if used[base] > 1:
            stem = os.path.splitext(p["file"])[0]
            p["label"] = f"{base} ({stem})"
            warnings.append(f"Duplicate scan rate {base}: both datasets are used as replicates in the fit.")
    rates = np.array([p["scan_rate"] for p in prepared], dtype=float)
    if rates.max() / rates.min() < 2.0:
        warnings.append("Scan rates span less than a factor of 2 - k1/k2 separation will be poorly conditioned.")

    # ---------------- 2. common potential window ----------------------
    lo = max(p["cov"][0] for p in prepared)
    hi = min(p["cov"][1] for p in prepared)
    widest = max(p["span"] for p in prepared)
    if c.get("apply_potential_limits"):
        vmin, vmax = _validate_bound(c.get("v_min"), "v_min"), _validate_bound(c.get("v_max"), "v_max")
        if vmin is not None:
            lo = max(lo, vmin)
        if vmax is not None:
            hi = min(hi, vmax)
    trim = max(0.0, float(c.get("window_trim_v") or 0.0))
    lo, hi = lo + trim, hi - trim
    if not hi - lo > 1e-3:
        table = "\n".join(f"  - {p['file']}: {p['cov'][0]:.4f} to {p['cov'][1]:.4f} V" for p in prepared)
        raise DunnError(f"The scan-rate files share no common potential window (after limits/trim).\n{table}")
    if (hi - lo) < 0.5 * widest:
        warnings.append(
            f"Common window ({lo:.3f} to {hi:.3f} V) is less than half of the widest CV ({widest:.3f} V). "
            "Check that all files use the same potential range."
        )

    vg = np.linspace(lo, hi, n_grid)
    I_cat = np.vstack([p["f_cat"](vg) for p in prepared])       # (n_rates, n_grid)
    I_an = np.vstack([p["f_an"](vg) for p in prepared])

    # ---------------- 3. regression across selected model -------------
    notes_loop: List[str] = []
    clamp = bool(c.get("clamp_capacitive", False))
    bound_env = bool(c.get("bound_plot_envelope", True))
    frac_cap_rates: Optional[np.ndarray] = None

    if deconv_model == "trasatti_charge":
        area_av = np.array([_trapz(np.abs(I_cat[j]), vg) + _trapz(np.abs(I_an[j]), vg) for j in range(len(rates))])
        q_tot = area_av / rates

        X_q = np.column_stack([np.ones_like(rates), np.power(rates, -0.5), np.sqrt(rates)])
        c_q_uncon, _, _, _ = np.linalg.lstsq(X_q, q_tot, rcond=None)
        c_q = lsq_linear(X_q, q_tot, bounds=([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf])).x
        q_cap_global, k_diff_q, k_lag_q = c_q
        q_pred = X_q @ c_q
        ss_res_q = float(np.sum((q_tot - q_pred) ** 2))
        ss_tot_q = float(np.sum((q_tot - np.mean(q_tot)) ** 2))
        r2_q = 1.0 - ss_res_q / ss_tot_q if ss_tot_q > 1e-300 else np.nan

        q_diff_rates = np.maximum(0.0, k_diff_q * np.power(rates, -0.5))
        denom_q = q_cap_global + q_diff_rates
        frac_cap_rates = np.where(denom_q > 0, q_cap_global / denom_q, 0.0)

        i_mid_mat = 0.5 * (I_an + I_cat)
        half_w_mat = 0.5 * (I_an - I_cat)

        delta_v = float(hi - lo)
        u = np.clip((vg - lo) / delta_v, 0.0, 1.0) if delta_v > 0 else np.full_like(vg, 0.5)
        raw_taper = np.sin(np.pi * u) ** 0.25

        local_frac = np.zeros_like(half_w_mat)
        for idx_r, f_c in enumerate(frac_cap_rates):
            if f_c >= 0.999:
                local_frac[idx_r, :] = 1.0
            else:
                w_norm = float(np.sum(half_w_mat[idx_r] * raw_taper))
                r_norm = float(np.sum(half_w_mat[idx_r]))
                scale = (r_norm / w_norm) if w_norm > 1e-30 else 1.0
                local_frac[idx_r, :] = np.minimum(1.0, f_c * raw_taper * scale)

        cap_a_mat = i_mid_mat + local_frac * half_w_mat
        cap_c_mat = i_mid_mat - local_frac * half_w_mat
        fit_c_mat = I_cat.copy()
        fit_a_mat = I_an.copy()

        k1_c = np.full(n_grid, np.nan)
        k2_c = np.full(n_grid, np.nan)
        k3_c = np.full(n_grid, k_lag_q)
        k1_a = np.full(n_grid, np.nan)
        k2_a = np.full(n_grid, np.nan)
        k3_a = np.full(n_grid, k_lag_q)
        k1_c_tb, k2_c_tb = k1_c.copy(), k2_c.copy()
        k1_a_tb, k2_a_tb = k1_a.copy(), k2_a.copy()

        wrong_pct_c = 100.0 if c_q_uncon[0] < 0 else 0.0
        wrong_pct_a = wrong_pct_c
        mr2_c = r2_q
        mr2_a = r2_q
        r2lin_mean_c = r2_q
        r2lin_mean_a = r2_q
        r2_c = np.full(n_grid, r2_q)
        r2_a = np.full(n_grid, r2_q)
    else:
        res_c = _fit_branch_model(rates, I_cat, -1, model=deconv_model, fit_method=fit_method, clamp=clamp)
        res_a = _fit_branch_model(rates, I_an, +1, model=deconv_model, fit_method=fit_method, clamp=clamp)

        cap_c_mat, cap_a_mat = res_c["cap"], res_a["cap"]
        fit_c_mat, fit_a_mat = res_c["fit"], res_a["fit"]

        k1_c, k2_c, k3_c = res_c["k1"], res_c["k2"], res_c["k3"]
        k1_a, k2_a, k3_a = res_a["k1"], res_a["k2"], res_a["k3"]
        k1_c_tb, k2_c_tb = res_c["k1_tb"], res_c["k2_tb"]
        k1_a_tb, k2_a_tb = res_a["k1_tb"], res_a["k2_tb"]

        wrong_pct_c = 100.0 * float(np.mean(res_c["wrong"]))
        wrong_pct_a = 100.0 * float(np.mean(res_a["wrong"]))

        mr2_c = _current_r2_from_fit(I_cat, fit_c_mat)
        mr2_a = _current_r2_from_fit(I_an, fit_a_mat)
        r2_c, r2_a = res_c["r2"], res_a["r2"]
        r2lin_mean_c = float(np.nanmean(r2_c))
        r2lin_mean_a = float(np.nanmean(r2_a))

    # ---------------- 4. b-values ---------------------------------------
    b_c_prof, b_a_prof = _b_profile(rates, I_cat), _b_profile(rates, I_an)
    e = int(max(0, np.floor(float(c.get("b_edge_fraction", 0.05)) * n_grid)))
    sl = slice(e, n_grid - e if n_grid - e > e + 1 else n_grid)
    pk_c, pk_a = np.abs(I_cat[:, sl]).max(axis=1), np.abs(I_an[:, sl]).max(axis=1)
    b_peak_c, r2b_c = _loglog_slope(rates, pk_c)
    b_peak_a, r2b_a = _loglog_slope(rates, pk_a)
    with np.errstate(all="ignore"):
        b_med_c = float(np.nanmedian(b_c_prof[sl])) if np.isfinite(b_c_prof[sl]).any() else np.nan
        b_med_a = float(np.nanmedian(b_a_prof[sl])) if np.isfinite(b_a_prof[sl]).any() else np.nan
    bp = c.get("b_potential")
    if b_mode == "potential":
        if bp is None:
            raise DunnError("b_value_mode='potential' requires b_potential (V).")
        j = int(np.argmin(np.abs(vg - float(bp))))
        b_pot_c, b_pot_a = float(b_c_prof[j]), float(b_a_prof[j])
    else:
        b_pot_c = b_pot_a = np.nan
    b_sel_c, b_sel_a = {"peak": (b_peak_c, b_peak_a), "median": (b_med_c, b_med_a), "potential": (b_pot_c, b_pot_a)}[b_mode]

    # ---------------- 5. contributions per scan rate ----------------------
    window_txt = f"{lo:.4f} to {hi:.4f}"
    summary_rows: List[dict] = []
    curves: "OrderedDict[str, dict]" = OrderedDict()

    def loop(cat: np.ndarray, an: np.ndarray) -> np.ndarray:
        pts = np.concatenate([cat[::-1], an])
        return np.append(pts, pts[0])

    v_loop = loop(vg, vg)
    branch_loop = np.array(["Cathodic"] * n_grid + ["Anodic"] * n_grid + ["Closure"])

    use_bound = bound_env and (deconv_model != "trasatti_charge")
    delta_vg = max(float(hi - lo), 1e-12)
    # FIX: capacitive vertex taper is optional (default OFF) - it drew slanted wedges at the vertices.
    taper = float(c.get("vertex_taper_frac", 0.0))
    if taper > 0:
        edge_span_g = taper * delta_vg
        w_g_low  = np.clip(1.0 - (vg - lo) / edge_span_g, 0.0, 1.0)
        w_g_high = np.clip(1.0 - (hi - vg) / edge_span_g, 0.0, 1.0)
    else:
        w_g_low = np.zeros_like(vg); w_g_high = np.zeros_like(vg)

    for j, p in enumerate(prepared):
        v_rate = rates[j]
        tot_c, tot_a = I_cat[j], I_an[j]
        cap_c_raw, cap_a_raw = cap_c_mat[j], cap_a_mat[j]

        if deconv_model == "trasatti_charge":
            cap_c, cap_a = cap_c_raw, cap_a_raw
        else:
            cap_c, cap_a = _close_capacitive_vertices(
                cap_c_raw, cap_a_raw, tot_c, tot_a, w_g_low, w_g_high, use_bound
            )

        dif_c, dif_a = tot_c - cap_c, tot_a - cap_a

        if deconv_model == "trasatti_charge":
            a_tot_abs = _trapz(np.abs(tot_c), vg) + _trapz(np.abs(tot_a), vg)
            loop_tot = max(_trapz(tot_a - tot_c, vg), 1e-30)
            loop_cap = np.clip(_trapz(cap_a - cap_c, vg), 0.0, loop_tot)
            cap_pct = 100.0 * (loop_cap / loop_tot)
            dif_pct = 100.0 - cap_pct
            a_sum = a_tot_abs
            a_cap = (cap_pct / 100.0) * a_sum
            a_dif = a_sum - a_cap
            cap_vs_total = cap_pct
        else:
            a_cap = _trapz(np.abs(cap_c), vg) + _trapz(np.abs(cap_a), vg)
            a_dif = _trapz(np.abs(dif_c), vg) + _trapz(np.abs(dif_a), vg)
            a_sum = a_cap + a_dif
            a_tot_abs = _trapz(np.abs(tot_c), vg) + _trapz(np.abs(tot_a), vg)
            cap_pct = 100.0 * a_cap / a_sum if a_sum > 0 else np.nan
            if str(c.get("cap_pct_basis", "loop")) == "loop":
                # FIX: report exactly what the pink region shows - the HYSTERESIS (anodic - cathodic) area of the
                # capacitive loop relative to that of the total loop. |i| areas count wrong-sign / non-hysteretic
                # k1 as "capacitive" even though the pink loop then has ~zero area.
                loop_tot = max(_trapz(np.abs(tot_a - tot_c), vg), 1e-30)
                loop_cap = float(np.clip(_trapz(cap_a - cap_c, vg), 0.0, loop_tot))
                cap_pct_abs = cap_pct
                cap_pct = 100.0 * loop_cap / loop_tot
                a_cap = (cap_pct / 100.0) * a_sum
                a_dif = a_sum - a_cap
                if np.isfinite(cap_pct_abs) and abs(cap_pct_abs - cap_pct) > 15.0:
                    notes_loop.append(f"{p['label']}: |i|-area share would be {cap_pct_abs:.0f}% but the capacitive loop holds only {cap_pct:.0f}% of the total loop")
            dif_pct = 100.0 - cap_pct if np.isfinite(cap_pct) else np.nan
            cap_vs_total = 100.0 * a_cap / a_tot_abs if a_tot_abs > 0 else np.nan

        resid = np.concatenate([tot_c - fit_c_mat[j], tot_a - fit_a_mat[j]])
        i_all = np.concatenate([tot_c, tot_a])
        nrmse = 100.0 * float(np.sqrt(np.mean(resid ** 2)) / max(np.ptp(i_all), 1e-300))

        summary_rows.append(
            OrderedDict(
                [
                    ("Scan Rate", p["label"]),
                    ("Scan Rate (mV/s)", round(v_rate * 1000.0, 6)),
                    ("Model", deconv_model),
                    ("File", p["file"]),
                    ("Scan", p["scan"]),
                    ("Common Window (V)", window_txt),
                    ("Total Area (A*V)", a_sum),
                    ("Capacitive Area (A*V)", a_cap),
                    ("Diffusion Area (A*V)", a_dif),
                    ("Capacitive Contribution (%)", cap_pct),
                    ("Diffusion Contribution (%)", dif_pct),
                    ("Total |I| Area (A*V)", a_tot_abs),
                    ("Capacitive Contribution |I| basis (%)", cap_vs_total),
                    ("Mean R2 (Anodic)", mr2_a),
                    ("Mean R2 (Cathodic)", mr2_c),
                    ("Mean R2 linearised (Anodic)", r2lin_mean_a),
                    ("Mean R2 linearised (Cathodic)", r2lin_mean_c),
                    ("Wrong-sign k1 (%) Anodic", wrong_pct_a),
                    ("Wrong-sign k1 (%) Cathodic", wrong_pct_c),
                    ("b_Anodic", b_sel_a),
                    ("b_Cathodic", b_sel_c),
                    ("b_Anodic (peak)", b_peak_a),
                    ("b_Cathodic (peak)", b_peak_c),
                    ("b_Anodic (median over V)", b_med_a),
                    ("b_Cathodic (median over V)", b_med_c),
                    ("Fit NRMSE (%)", nrmse),
                ]
            )
        )
        curves[p["label"]] = {
            "label": p["label"],
            "model": deconv_model,
            "scan_rate_vs": v_rate,
            "v_grid": vg,
            "v_raw": p["v"],
            "i_raw": p["i"],
            "i_total_cat": tot_c,
            "i_total_an": tot_a,
            "i_cap_cat": cap_c,
            "i_cap_an": cap_a,
            "i_diff_cat": dif_c,
            "i_diff_an": dif_a,
            "v_loop": v_loop,
            "i_total_loop": loop(tot_c, tot_a),
            "i_cap_loop": loop(cap_c, cap_a),
            "i_cap_loop_calc": loop(cap_c, cap_a),
            "i_diff_loop": loop(dif_c, dif_a),
            "branch_loop": branch_loop,
            "cap_pct": cap_pct,
            "diff_pct": dif_pct,
            "total_area": a_sum,
            "cap_area": a_cap,
            "diff_area": a_dif,
            "file": p["file"],
            "scan": p["scan"],
        }

    # ---------------- 5b. Unsmoothed Dunn reference loops -------------
    if c.get("pre_smooth_cycles", True):
        unsm_sets = []
        for ds_orig in prepared:
            cat_i, an_i, sig_v = _split_branches(ds_orig["v"], ds_orig["file"])
            bw = 2.0 * sig_v
            _, _, f_cat_raw = _branch_curve(
                ds_orig["v"], ds_orig["i"], cat_i, False, 0.0, bw, [], ds_orig["file"]
            )
            _, _, f_an_raw = _branch_curve(
                ds_orig["v"], ds_orig["i"], an_i, False, 0.0, bw, [], ds_orig["file"]
            )
            unsm_sets.append((f_cat_raw, f_an_raw))

        I_cat_unsm = np.vstack([fc(vg) for fc, _ in unsm_sets])
        I_an_unsm  = np.vstack([fa(vg) for _, fa in unsm_sets])

        if deconv_model == "trasatti_charge":
            area_u = np.array([_trapz(np.abs(I_cat_unsm[j]), vg) + _trapz(np.abs(I_an_unsm[j]), vg) for j in range(len(rates))])
            q_tot_u = area_u / rates
            X_qu = np.column_stack([np.ones_like(rates), np.power(rates, -0.5), np.sqrt(rates)])
            c_qu = lsq_linear(X_qu, q_tot_u, bounds=([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf])).x
            q_cap_u, k_diff_u, _ = c_qu
            q_diff_u = np.maximum(0.0, k_diff_u * np.power(rates, -0.5))
            f_cap_u = np.where((q_cap_u + q_diff_u) > 0, q_cap_u / (q_cap_u + q_diff_u), 0.0)

            i_mid_u = 0.5 * (I_an_unsm + I_cat_unsm)
            half_w_u = 0.5 * (I_an_unsm - I_cat_unsm)
            delta_v = float(hi - lo)
            u_grid = np.clip((vg - lo) / delta_v, 0.0, 1.0) if delta_v > 0 else np.full_like(vg, 0.5)
            raw_taper = np.sin(np.pi * u_grid) ** 0.25
            loc_frac_u = np.zeros_like(half_w_u)
            for idx_r, fc_val in enumerate(f_cap_u):
                if fc_val >= 0.999:
                    loc_frac_u[idx_r, :] = 1.0
                else:
                    wn = float(np.sum(half_w_u[idx_r] * raw_taper))
                    rn = float(np.sum(half_w_u[idx_r]))
                    sc = (rn / wn) if wn > 1e-30 else 1.0
                    loc_frac_u[idx_r, :] = np.minimum(1.0, fc_val * raw_taper * sc)
            cap_c_unsm = i_mid_u - loc_frac_u * half_w_u
            cap_a_unsm = i_mid_u + loc_frac_u * half_w_u
        else:
            res_cu = _fit_branch_model(rates, I_cat_unsm, -1, model=deconv_model, fit_method=fit_method, clamp=clamp)
            res_au = _fit_branch_model(rates, I_an_unsm, +1, model=deconv_model, fit_method=fit_method, clamp=clamp)
            cap_c_unsm = res_cu["cap"]
            cap_a_unsm = res_au["cap"]

        for j, p in enumerate(prepared):
            tot_cu, tot_au = I_cat_unsm[j], I_an_unsm[j]
            if deconv_model == "trasatti_charge":
                cap_cu, cap_au = cap_c_unsm[j], cap_a_unsm[j]
            else:
                cap_cu, cap_au = _close_capacitive_vertices(
                    cap_c_unsm[j], cap_a_unsm[j], tot_cu, tot_au, w_g_low, w_g_high, use_bound
                )
            curves[p["label"]]["i_total_unsmoothed_loop"] = loop(tot_cu, tot_au)
            curves[p["label"]]["i_cap_unsmoothed_loop"] = loop(cap_cu, cap_au)

    # ---------------- 6. validity report ------------------------------
    msgs: List[str] = []
    k1_thr = float(c.get("k1_wrong_warn_pct", 25.0))
    for _n in notes_loop: msgs.append("[loop check] " + _n)
    if max(wrong_pct_a, wrong_pct_c) > k1_thr:
        msgs.append(
            f"[{deconv_model}] Regression gives a NEGATIVE capacitance at {wrong_pct_a:.0f}% (anodic) / {wrong_pct_c:.0f}% (cathodic) "
            "of the potentials."
        )
    b_meds = [x for x in (b_med_a, b_med_c) if np.isfinite(x)]
    if deconv_model == "standard_2term" and b_meds and float(np.median(b_meds)) < 0.45:
        msgs.append(
            f"Median b-value is {float(np.median(b_meds)):.2f} (< 0.5): the current grows more slowly than v^0.5. "
            "Try switching Dunn Model to 'Modified 3-Term Dunn - Lag' or 'Modified Trasatti Charge'."
        )
    thr = float(c.get("r2_warn_threshold", 0.90))
    for nm, val in (("cathodic", mr2_c), ("anodic", mr2_a)):
        if np.isfinite(val) and val < thr:
            msgs.append(f"R2 (current space) of the {nm} sweep is only {val:.3f} (< {thr:.2f}).")
    warnings.extend(msgs)
    validity = {
        "ok": not msgs,
        "messages": msgs,
        "wrong_k1_pct_anodic": wrong_pct_a,
        "wrong_k1_pct_cathodic": wrong_pct_c,
        "r2_current_anodic": mr2_a,
        "r2_current_cathodic": mr2_c,
    }
    note = "" if not msgs else f"Model validity warning: {msgs[0]}"
    for cd in curves.values():
        cd["validity_note"] = note

    profiles = {
        "v_grid": vg,
        "k1_cathodic": k1_c,
        "k2_cathodic": k2_c,
        "k3_cathodic": k3_c,
        "r2_cathodic": r2_c,
        "b_cathodic": b_c_prof,
        "k1_anodic": k1_a,
        "k2_anodic": k2_a,
        "k3_anodic": k3_a,
        "r2_anodic": r2_a,
        "b_anodic": b_a_prof,
        "k1_cathodic_textbook": k1_c_tb,
        "k2_cathodic_textbook": k2_c_tb,
        "k1_anodic_textbook": k1_a_tb,
        "k2_anodic_textbook": k2_a_tb,
    }
    power_law = {
        "mode": b_mode,
        "b_anodic": b_sel_a,
        "b_cathodic": b_sel_c,
        "b_anodic_peak": b_peak_a,
        "b_cathodic_peak": b_peak_c,
        "r2_b_anodic_peak": r2b_a,
        "r2_b_cathodic_peak": r2b_c,
        "b_anodic_median": b_med_a,
        "b_cathodic_median": b_med_c,
    }

    result: Dict[str, Any] = {
        "deconv_model": deconv_model,
        "summary_rows": [dict(r) for r in summary_rows],
        "curves_by_rate": curves,
        "profiles": profiles,
        "power_law": power_law,
        "validity": validity,
        "common_window": (float(lo), float(hi)),
        "scan_rates_vs": rates,
        "exported_files": {},
        "warnings": warnings,
        "skipped": skipped,
        "source_desc": source_desc,
    }

    out_dir = c.get("output_dir")
    if c.get("save_csvs", True) and out_dir:
        result["exported_files"] = export_results(result, out_dir)

    if c.get("verbose"):
        for w in warnings:
            print("[WARN]", w)
        for s in skipped:
            print("[SKIPPED]", s)
    return result


# =====================================================================
# 9. EXPORT
# =====================================================================
def _safe_to_csv(df: pd.DataFrame, path: str) -> str:
    """Write CSV; if the file is locked (open in Excel on Windows) write a time-stamped copy instead."""
    try:
        df.to_csv(path, index=False)
        return path
    except PermissionError:
        root, ext = os.path.splitext(path)
        alt = f"{root}_{time.strftime('%Y%m%d_%H%M%S')}{ext}"
        df.to_csv(alt, index=False)
        return alt


def export_results(result: Dict[str, Any], out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths: Dict[str, str] = {}

    paths["summary"] = _safe_to_csv(pd.DataFrame(result["summary_rows"]), os.path.join(out_dir, SUMMARY_FILE))

    curves = result["curves_by_rate"]
    first = next(iter(curves.values()))
    wide = OrderedDict([("Potential_V", first["v_grid"])])
    for lbl, cd in curves.items():
        for br, key in (("Cathodic", "cat"), ("Anodic", "an")):
            wide[f"{lbl}_{br}_Total_A"] = cd[f"i_total_{key}"]
            wide[f"{lbl}_{br}_Capacitive_A"] = cd[f"i_cap_{key}"]
            wide[f"{lbl}_{br}_Diffusion_A"] = cd[f"i_diff_{key}"]
    paths["curves"] = _safe_to_csv(pd.DataFrame(wide), os.path.join(out_dir, CURVES_FILE))

    p = result["profiles"]
    prof = pd.DataFrame(
        OrderedDict(
            [
                ("Potential_V", p["v_grid"]),
                ("k1_Cathodic (A/(V/s))", p["k1_cathodic"]),
                ("k2_Cathodic (A/(V/s)^0.5)", p["k2_cathodic"]),
                ("k3_or_Extra_Cathodic", p["k3_cathodic"]),
                ("k1_Cathodic_textbook", p["k1_cathodic_textbook"]),
                ("k2_Cathodic_textbook", p["k2_cathodic_textbook"]),
                ("R2_Cathodic", p["r2_cathodic"]),
                ("b_Cathodic", p["b_cathodic"]),
                ("k1_Anodic (A/(V/s))", p["k1_anodic"]),
                ("k2_Anodic (A/(V/s)^0.5)", p["k2_anodic"]),
                ("k3_or_Extra_Anodic", p["k3_anodic"]),
                ("k1_Anodic_textbook", p["k1_anodic_textbook"]),
                ("k2_Anodic_textbook", p["k2_anodic_textbook"]),
                ("R2_Anodic", p["r2_anodic"]),
                ("b_Anodic", p["b_anodic"]),
            ]
        )
    )
    paths["profiles"] = _safe_to_csv(prof, os.path.join(out_dir, PROFILES_FILE))
    return paths


# =====================================================================
# 10. OPTIONAL STAND-ALONE PLOTTING + CLI
# =====================================================================
def draw_decomposition(ax, cdata: dict, reference: str = "Ref", show_raw: bool = False) -> None:
    """
    Dunn decomposition of one scan rate shaded cleanly inside the closed CV loop
    with sharp angular turnaround vertices matching cv_smoothener_analyzer.py.
    When show_raw=True, overlays the unsmoothed Dunn deconvolution points (both total
    and capacitive loops computed without pre-smoothing) on top of the smoothed envelopes.
    """
    from matplotlib.patches import Patch

    mA = 1e3
    pink, orange = "#f7a8df", "#e69138"

    v_loop = cdata["v_loop"]
    i_tot_loop = cdata["i_total_loop"] * mA
    i_cap_loop = cdata["i_cap_loop"] * mA

    # 1. Fill the full closed smoothed CV loop in orange (diffusion background)
    ax.fill(v_loop, i_tot_loop, facecolor=orange, edgecolor="none", alpha=0.88, zorder=1)

    # 2. Fill the inner closed smoothed capacitive loop in pink on top
    ax.fill(v_loop, i_cap_loop, facecolor=pink, edgecolor="none", alpha=0.95, zorder=2)

    # 3. Crisp smoothed boundary outlines with sharp switching vertices
    ax.plot(v_loop, i_tot_loop, color="#1a1a1a", linewidth=1.5, zorder=3)
    ax.plot(v_loop, i_cap_loop, color="#8a2a6e", linewidth=1.2, linestyle="-", zorder=4)

    handles = [
        Patch(facecolor=orange, edgecolor="#1a1a1a", label=f"Diffusion Contribution ({cdata['diff_pct']:.1f}%)"),
        Patch(facecolor=pink, edgecolor="#8a2a6e", label=f"Capacitive Contribution ({cdata['cap_pct']:.1f}%)"),
    ]

    # 4. Unsmoothed Dunn deconvolution points overlay
    if show_raw:
        stride = max(1, len(v_loop) // 250)
        if "i_total_unsmoothed_loop" in cdata:
            raw_tot_pts = ax.plot(
                v_loop[::stride],
                cdata["i_total_unsmoothed_loop"][::stride] * mA,
                "o",
                color="#121212",
                alpha=0.45,
                markersize=2.8,
                zorder=5,
                label="Unsmoothed Dunn Total",
            )[0]
            handles.append(raw_tot_pts)

        if "i_cap_unsmoothed_loop" in cdata:
            raw_cap_pts = ax.plot(
                v_loop[::stride],
                cdata["i_cap_unsmoothed_loop"][::stride] * mA,
                "o",
                color="#6a0d4e",
                alpha=0.55,
                markersize=2.8,
                zorder=6,
                label="Unsmoothed Dunn Capacitive",
            )[0]
            handles.append(raw_cap_pts)

    ax.axhline(0.0, color="#444444", linewidth=0.8, linestyle=":", zorder=0)
    ax.set_xlabel(f"Potential (V vs. {reference})", fontsize=11)
    ax.set_ylabel("Current (mA)", fontsize=11)

    model_tag = cdata.get("model", "standard_2term")
    ax.set_title(
        f"Dunn's Deconvolution ({model_tag}) @ {cdata['label']}  |  "
        f"Capacitive: {cdata['cap_pct']:.1f}%  |  Diffusion: {cdata['diff_pct']:.1f}%",
        fontsize=11.0,
    )
    ax.legend(
        handles=handles,
        loc="lower right", frameon=True, facecolor="white", framealpha=0.85, fontsize=8.5,
    )
    if cdata.get("validity_note"):
        wrapped_note = textwrap.fill(str(cdata["validity_note"]), width=58)
        ax.text(
            0.01, 0.015, wrapped_note, transform=ax.transAxes, fontsize=8.0, color="#b00020",
            ha="left", va="bottom", bbox=dict(facecolor="white", edgecolor="#b00020", alpha=0.90, pad=3.0), zorder=7,
        )
    ax.grid(True, linestyle="--", alpha=0.3)


def plot_results(result: Dict[str, Any], reference: str = "Ag/AgCl", show: bool = True):
    import matplotlib.pyplot as plt

    curves = result["curves_by_rate"]
    labels = list(curves.keys())
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=110)
    draw_decomposition(axes[0], curves[labels[-1]], reference)

    cap = [curves[k]["cap_pct"] for k in labels]
    dif = [curves[k]["diff_pct"] for k in labels]
    axes[1].bar(labels, cap, color="#f7a8df", edgecolor="#1a1a1a", label="Capacitive")
    axes[1].bar(labels, dif, bottom=cap, color="#e69138", edgecolor="#1a1a1a", label="Diffusion")
    axes[1].set_ylabel("Contribution (%)")
    axes[1].set_title("Contribution vs. scan rate")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend(frameon=False)

    pr = result["profiles"]
    axes[2].plot(pr["v_grid"], pr["k1_cathodic"], label="k1 cathodic")
    axes[2].plot(pr["v_grid"], pr["k1_anodic"], label="k1 anodic")
    ax2 = axes[2].twinx()
    ax2.plot(pr["v_grid"], pr["k2_cathodic"], "--", color="tab:green", label="k2 cathodic")
    ax2.plot(pr["v_grid"], pr["k2_anodic"], "--", color="tab:red", label="k2 anodic")
    axes[2].set_xlabel(f"Potential (V vs. {reference})")
    axes[2].set_ylabel("k1 (A/(V/s))")
    ax2.set_ylabel("k2 (A/(V/s)$^{0.5}$)")
    axes[2].set_title("k1(V) and k2(V)")
    axes[2].legend(loc="upper left", frameon=False, fontsize=8)
    ax2.legend(loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    if show:
        plt.show()
    return fig


def run_cli() -> None:
    cfg = dict(DUNN_DEFAULT_CONFIG)
    cfg.update({
        "input_dir": INPUT_FOLDER,
        "output_dir": os.path.join(INPUT_FOLDER, "output", "Dunn_deconvolution"),
        "deconv_model": "modified_3term_lag",
        "verbose": True,
    })
    res = run_dunn_deconvolution(cfg)

    print(f"\nSource: {res['source_desc']}   |   model: {res['deconv_model']}   |   common window: {res['common_window'][0]:.4f} to {res['common_window'][1]:.4f} V")
    print(f"{'Scan rate':>14} {'Cap %':>8} {'Diff %':>8} {'R2 an':>7} {'R2 cat':>7} {'b an':>6} {'b cat':>6}")
    for r in res["summary_rows"]:
        print(
            f"{r['Scan Rate']:>14} {r['Capacitive Contribution (%)']:8.2f} {r['Diffusion Contribution (%)']:8.2f} "
            f"{r['Mean R2 (Anodic)']:7.4f} {r['Mean R2 (Cathodic)']:7.4f} {r['b_Anodic']:6.2f} {r['b_Cathodic']:6.2f}"
        )
    for m in res["validity"]["messages"]:
        print("[VALIDITY]", m)
    for k, v in res["exported_files"].items():
        print(f"Exported {k}: {v}")
    if SHOW_PLOTS_IN_CLI:
        plot_results(res)


if __name__ == "__main__":
    run_cli()