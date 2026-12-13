import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

# =====================================================================
# 1. DEFAULT CLI CONFIGURATION
# =====================================================================
INPUT_FOLDER = r'/path/to/cv_data'

ACTIVE_MASS_G = 0.0001           # Active material mass loading in grams (g); set None to skip Cs calculation
CELL_CONFIG = '3-electrode'     # '3-electrode' (1x) or '2-electrode' (4x symmetric single-electrode factor)
REFERENCE_ELECTRODE = 'Ag/AgCl' # Used in plot axis label: "Potential (V vs. Ag/AgCl)"
TARGET_SCAN_INDEX = -1          # -1 for the final scan cycle, 0 for the first, or any valid scan index

# File format priority mode:
#   'auto'  -> Imports .xlsx/.xls first; falls back to .csv/.txt ONLY if no Excel files are present
#   'excel' -> Strictly imports .xlsx/.xls only
#   'text'  -> Strictly imports .csv/.txt only
FILE_MODE = 'auto'

# Hard potential window limits (in V) — float or dict keyed by scan rate in V/s:
V_MIN_LIMIT = None
V_MAX_LIMIT = None

# Hybrid 2 (Noise-Scaled UnivariateSpline + Zero-Drift Sharp Vertex Closure) parameters:
# s_cath_weight / s_anod_weight can be a single float OR a dict keyed by scan rate (V/s or label),
# e.g. {0.005: 4.5, 0.025: 3.0, 0.080: 2.0}
GRID_POINTS = 500               # Number of interpolated points per sweep branch
SMOOTHING_WEIGHT_CATH = 2.5     # Noise-sigma multiplier for cathodic branch (higher = smoother sweep)
SMOOTHING_WEIGHT_ANOD = 2.5     # Noise-sigma multiplier for anodic branch (higher = smoother sweep)
SHOW_VERIFICATION_PLOT = True   # Displays raw vs. smoothed overlay plot at the end


def resolve_cell_config(cell_config='3-electrode'):
    """
    Normalize cell configuration and return (canonical_label, multiplier):
      - '3-electrode' -> ('3-Electrode', 1.0)
      - '2-electrode' -> ('2-Electrode Symmetric', 4.0)
    """
    norm = str(cell_config or '3-electrode').strip().lower()
    if norm in {'2-electrode', '2-electrode symmetric', '2e', 'symmetric', '2'}:
        return '2-Electrode Symmetric', 4.0
    return '3-Electrode', 1.0


# =====================================================================
# 2. FILE DISCOVERY & UNIVERSAL CV DATA INGESTION
# =====================================================================
def discover_cv_files(folder_path, file_mode='auto'):
    """
    Discovers CV data files with strict Excel-first priority:
      - 'auto': Uses .xlsx/.xls if present; falls back to .csv/.txt only when no Excel files exist.
      - 'excel': Only .xlsx/.xls files.
      - 'text': Only .csv/.txt files.
    Ignores output files ('CV_Output_*'), Excel lock files ('~$*'), and 'requirements.txt'.
    """
    def _clean(paths):
        cleaned = []
        for p in paths:
            base = os.path.basename(p)
            if base.startswith('CV_Output_') or base.startswith('~$'):
                continue
            if base.lower() == 'requirements.txt':
                continue
            cleaned.append(p)
        return sorted(set(cleaned))

    excel_files = _clean(
        glob.glob(os.path.join(folder_path, '*.xlsx')) +
        glob.glob(os.path.join(folder_path, '*.xls'))
    )
    text_files = _clean(
        glob.glob(os.path.join(folder_path, '*.csv')) +
        glob.glob(os.path.join(folder_path, '*.txt'))
    )

    mode = file_mode.lower().strip()
    if mode == 'excel':
        return excel_files, 'Excel (.xlsx/.xls)'
    elif mode == 'text':
        return text_files, 'Text/CSV (.csv/.txt)'
    else:  # 'auto': Excel first, CSV/TXT strictly as fallback
        if excel_files:
            return excel_files, 'Excel (.xlsx/.xls) [Primary]'
        return text_files, 'Text/CSV (.csv/.txt) [Fallback]'


def load_cv_file(filepath, ui_callbacks=None):
    """
    Reads CV data exports in .xlsx, .xls, .csv, or .txt format.
    Automatically detects all delimiters for text/csv files and handles multi-sheet Excel workbooks.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    fname = os.path.basename(filepath)

    if ext in ['.xlsx', '.xls']:
        xls = pd.ExcelFile(filepath)
        sheets = xls.sheet_names
        if len(sheets) == 1:
            return pd.read_excel(xls, sheet_name=sheets[0])

        if ui_callbacks and 'ask_sheet' in ui_callbacks:
            chosen = ui_callbacks['ask_sheet'](fname, sheets)
            if chosen is None:
                raise ValueError(f"Skipped '{fname}': Sheet selection cancelled.")
            return pd.read_excel(xls, sheet_name=chosen)
        else:
            print(f"\nMultiple sheets found in '{fname}':")
            for idx, name in enumerate(sheets):
                print(f"  [{idx}] {name}")
            choice = input("Enter sheet index to load (default 0): ").strip()
            sheet_idx = int(choice) if choice.isdigit() and int(choice) < len(sheets) else 0
            return pd.read_excel(xls, sheet_name=sheets[sheet_idx])

    elif ext in ['.csv', '.txt']:
        with open(filepath, 'rb') as f:
            raw_bytes = f.read(4096)

        encoding = 'latin1'
        for enc in ['utf-8-sig', 'utf-8', 'cp1252', 'latin1']:
            try:
                sample = raw_bytes.decode(enc)
                encoding = enc
                break
            except UnicodeDecodeError:
                continue
        else:
            sample = raw_bytes.decode(encoding)

        lines = [line for line in sample.splitlines() if line.strip()]
        header_sample = "\n".join(lines[:10])

        explicit_delims = [';', ',', '\t', '|']
        counts = {d: header_sample.count(d) for d in explicit_delims}
        best_delim = max(counts, key=lambda k: counts[k])

        if counts[best_delim] > 0:
            return pd.read_csv(filepath, sep=best_delim, encoding=encoding, engine='python')
        else:
            return pd.read_csv(filepath, sep=r'\s+', encoding=encoding, engine='python')

    else:
        raise ValueError(f"Unsupported file format '{ext}'. Supported: .xlsx, .xls, .csv, .txt")


def validate_and_map_columns(df, filename, ui_callbacks=None):
    """
    Validates required columns:
      - Strictly looks for 'Potential applied (V)' first.
      - If missing and 'WE(1).Potential (V)' exists, prompts the user before proceeding.
      - Strictly requires 'WE(1).Current (A)'.
    """
    cols_lower = {str(c).strip().lower(): c for c in df.columns}

    pot_col = None
    for key, orig_name in cols_lower.items():
        if 'potential applied' in key:
            pot_col = orig_name
            break

    if pot_col is None:
        we_pot_col = None
        for key, orig_name in cols_lower.items():
            if 'we(1).potential' in key:
                we_pot_col = orig_name
                break

        if we_pot_col is not None:
            msg = (
                f"'Potential applied (V)' column is missing in '{filename}'.\n"
                f"Do you want to proceed with '{we_pot_col}'?"
            )
            if ui_callbacks and 'ask_yes_no' in ui_callbacks:
                proceed = ui_callbacks['ask_yes_no']("Missing Potential Applied Column", msg)
            else:
                proceed = input(f"\n[WARNING] {msg} (y/n): ").strip().lower() == 'y'

            if proceed:
                pot_col = we_pot_col
            else:
                raise ValueError(f"Skipped '{filename}': User declined using '{we_pot_col}'.")
        else:
            raise KeyError(
                f"Neither 'Potential applied (V)' nor 'WE(1).Potential (V)' found in '{filename}'. "
                f"Available columns: {list(df.columns)}"
            )

    curr_col = None
    for key, orig_name in cols_lower.items():
        if 'we(1).current' in key:
            curr_col = orig_name
            break

    if curr_col is None:
        raise KeyError(
            f"Required column 'WE(1).Current (A)' is missing in '{filename}'. "
            f"Available columns: {list(df.columns)}"
        )

    scan_col = None
    scan_rate_col = None
    time_col = None

    for key, orig_name in cols_lower.items():
        if 'scan rate' in key:
            scan_rate_col = orig_name
        elif key == 'scan' or (key.startswith('scan') and 'rate' not in key):
            scan_col = orig_name
        elif 'time' in key:
            time_col = orig_name

    return {
        'potential': pot_col,
        'current': curr_col,
        'scan': scan_col,
        'scan_rate': scan_rate_col,
        'time': time_col
    }


def extract_scan_rate_info(df, col_map, filename):
    """
    Extracts native scan rate (in V/s, untouched) and builds a journal-style display label
    in mV s^-1 (e.g., '80 mV s^-1').
    """
    sr_vs = None

    if col_map['scan_rate'] is not None:
        sr_series = pd.to_numeric(df[col_map['scan_rate']], errors='coerce').dropna()
        if not sr_series.empty:
            sr_vs = float(sr_series.iloc[0])

    if sr_vs is None and col_map['time'] is not None:
        t = pd.to_numeric(df[col_map['time']], errors='coerce').to_numpy(dtype=float)
        v = pd.to_numeric(df[col_map['potential']], errors='coerce').to_numpy(dtype=float)
        valid = ~np.isnan(t) & ~np.isnan(v)
        if np.sum(valid) > 10:
            dv_dt = np.abs(np.diff(v[valid]) / np.diff(t[valid]))
            non_zero = dv_dt[dv_dt > 1e-5]
            if len(non_zero) > 0:
                sr_vs = round(float(np.median(non_zero)), 5)

    if sr_vs is None:
        match_mv = re.search(r'(\d+(?:\.\d+)?)\s*mv', filename, re.IGNORECASE)
        if match_mv:
            sr_vs = float(match_mv.group(1)) / 1000.0
        else:
            match_v = re.search(r'(\d+(?:\.\d+)?)\s*v', filename, re.IGNORECASE)
            if match_v:
                sr_vs = float(match_v.group(1))

    if sr_vs is None:
        raise ValueError(f"Could not determine scan rate for '{filename}'.")

    sr_mvs_display = sr_vs * 1000.0
    if np.isclose(sr_mvs_display, round(sr_mvs_display)):
        label = f"{int(round(sr_mvs_display))} mV s^-1"
    else:
        label = f"{sr_mvs_display:g} mV s^-1"

    return sr_vs, label


def resolve_bound(bound_cfg, scan_rate_vs):
    """Resolves a float/int bound, a scan-rate-keyed dict, or None."""
    if bound_cfg is None:
        return None
    if isinstance(bound_cfg, dict):
        for k, v in bound_cfg.items():
            if np.isclose(float(k), scan_rate_vs, rtol=1e-4, atol=1e-7):
                return float(v) if v is not None else None
        return None
    return float(bound_cfg)


def resolve_smoothing_weight(weight_cfg, scan_rate_vs, label=None, default=2.5):
    """
    Resolves a smoothing weight parameter that may be:
      - A scalar float/int (applied uniformly to all scan rates), OR
      - A dict mapping scan rate (in V/s, e.g. 0.005) or label (e.g. '5 mV s^-1')
        to an individual weight, with optional 'default' fallback key.
    """
    if weight_cfg is None:
        return float(default)
    if isinstance(weight_cfg, dict):
        if label is not None and label in weight_cfg and weight_cfg[label] is not None:
            return float(weight_cfg[label])
        for k, v in weight_cfg.items():
            if str(k).strip().lower() == 'default':
                continue
            try:
                if np.isclose(float(k), scan_rate_vs, rtol=1e-4, atol=1e-7):
                    return float(v) if v is not None else float(default)
            except (ValueError, TypeError):
                continue
        if 'default' in weight_cfg and weight_cfg['default'] is not None:
            return float(weight_cfg['default'])
        return float(default)
    return float(weight_cfg)


# =====================================================================
# 3. CYCLE EXTRACTION, WINDOW FILTERING & CAPACITANCE CALCULATION
# =====================================================================
def extract_and_prepare_cycle(df, col_map, scan_index=-1, v_min_limit=None, v_max_limit=None):
    """
    Extracts target scan cycle, applies optional hard v_min_limit / v_max_limit bounds,
    and duplicates the first point at the end if the cycle does not close back to start.
    """
    if col_map['scan'] is not None:
        scans = pd.to_numeric(df[col_map['scan']], errors='coerce').dropna().unique()
        if len(scans) == 0:
            raise ValueError("Scan column exists but contains no valid scan numbers.")
        if scan_index < -len(scans) or scan_index >= len(scans):
            raise ValueError(f"Scan index {scan_index} out of range for {len(scans)} available scans.")
        selected_scan = scans[scan_index]
        df_cycle = df[pd.to_numeric(df[col_map['scan']], errors='coerce') == selected_scan].copy()
    else:
        selected_scan = 1
        df_cycle = df.copy()

    v = pd.to_numeric(df_cycle[col_map['potential']], errors='coerce').to_numpy(dtype=float)
    i = pd.to_numeric(df_cycle[col_map['current']], errors='coerce').to_numpy(dtype=float)

    valid = ~np.isnan(v) & ~np.isnan(i)
    v, i = v[valid], i[valid]

    if v_min_limit is not None or v_max_limit is not None:
        mask = np.ones(len(v), dtype=bool)
        if v_min_limit is not None:
            mask &= (v >= v_min_limit)
        if v_max_limit is not None:
            mask &= (v <= v_max_limit)
        v, i = v[mask], i[mask]

    if len(v) < 4:
        raise ValueError("Insufficient valid (Potential, Current) data points after filtering.")

    if not (np.isclose(v[0], v[-1], atol=1e-7) and np.isclose(i[0], i[-1], atol=1e-7)):
        v = np.append(v, v[0])
        i = np.append(i, i[0])

    return int(selected_scan), v, i


def calculate_gravimetric_capacitance(v_raw, i_raw, scan_rate_vs, mass_g, cell_config='3-electrode'):
    """
    Computes exact enclosed area (integral I dV) on the unsmoothed closed loop
    and calculates gravimetric specific capacitance:
      - Cell Capacitance (1x):      C_cell = integral(I dV) / (2 * v * delta_V * m)
      - Electrode Capacitance:      Cs = factor * C_cell (factor = 1 for 3-electrode, 4 for 2-electrode symmetric)
    """
    area_idv = 0.5 * np.abs(np.sum(v_raw[:-1] * i_raw[1:] - v_raw[1:] * i_raw[:-1]))
    config_label, factor = resolve_cell_config(cell_config)

    v_min = float(np.min(v_raw))
    v_max = float(np.max(v_raw))
    delta_v = v_max - v_min

    cs_cell = np.nan
    cs_fg = np.nan
    if mass_g is not None and mass_g > 0 and delta_v > 0 and scan_rate_vs > 0:
        cs_cell = area_idv / (2.0 * scan_rate_vs * delta_v * mass_g)
        cs_fg = factor * cs_cell

    return {
        'Cell_Config': config_label,
        'V_min (V)': round(v_min, 5),
        'V_max (V)': round(v_max, 5),
        'Delta_V (V)': round(delta_v, 5),
        'Max_Anodic_Current (A)': float(np.max(i_raw)),
        'Max_Cathodic_Current (A)': float(np.min(i_raw)),
        'Integrated_Area_IdV (A*V)': area_idv,
        'Cell_Capacitance (F/g)': round(cs_cell, 3) if not np.isnan(cs_cell) else np.nan,
        'Gravimetric_Capacitance (F/g)': round(cs_fg, 3) if not np.isnan(cs_fg) else np.nan
    }


# =====================================================================
# 4. HYBRID 2: ZERO-DRIFT NOISE-SCALED SPLINE + SHARP VERTEX CLOSURE
# =====================================================================
def _estimate_noise_sigma(y):
    """Robustly estimates high-frequency current noise sigma via second differences."""
    if len(y) < 5:
        return float(np.std(y) * 0.01)
    d2 = np.diff(y, n=2)
    mad_d2 = 1.4826 * float(np.median(np.abs(d2 - np.median(d2))))
    return mad_d2 / np.sqrt(6.0)


def smooth_cv_cycle(v, i, grid_points=500, s_cath_weight=2.5, s_anod_weight=2.5):
    """
    Hybrid 2 Branch-Separated Smoothener (Zero-Drift + Sharp Vertex Closure):
      1. Splits CV loop at actual V_max and V_min turnaround vertices.
      2. Scales UnivariateSpline smoothing budget s from the branch's local
         second-difference noise floor (sigma_noise).
      3. Removes global spline convexity drift so the curve stays centered on the
         raw data at any smoothing weight.
      4. Confines linear vertex closure strictly to the outer 4% of Delta_V at each
         end so both vertices remain sharp corners with zero interior lever-arm shift.
    """
    if np.isclose(v[0], v[-1], atol=1e-7) and np.isclose(i[0], i[-1], atol=1e-7):
        v_open, i_open = v[:-1], i[:-1]
    else:
        v_open, i_open = v, i

    max_idx = int(np.argmax(v_open))
    v_rolled = np.roll(v_open, -max_idx)
    i_rolled = np.roll(i_open, -max_idx)

    min_idx = int(np.argmin(v_rolled))
    if min_idx == 0 or min_idx == len(v_rolled) - 1:
        raise ValueError("Cycle does not contain a valid potential turnaround.")

    # Exact raw turnaround currents shared by cathodic and anodic sweeps
    i_raw_vmax = float(i_rolled[0])
    i_raw_vmin = float(i_rolled[min_idx])

    v_cat = v_rolled[:min_idx + 1]
    i_cat = i_rolled[:min_idx + 1]

    v_an = v_rolled[min_idx:]
    i_an = i_rolled[min_idx:]

    def prep_and_fit(vb, ib, noise_mult):
        df_b = pd.DataFrame({'v': vb, 'i': ib}).groupby('v', as_index=False)['i'].mean()
        df_b = df_b.sort_values(by=['v']).reset_index(drop=True)
        vs = df_b['v'].to_numpy(dtype=float)
        is_ = df_b['i'].to_numpy(dtype=float)
        n = len(vs)

        sigma_noise = _estimate_noise_sigma(is_)
        mult = float(noise_mult) if (noise_mult is not None and noise_mult >= 0) else 2.5
        s_val = n * (mult * sigma_noise) ** 2

        spl = UnivariateSpline(vs, is_, s=s_val, k=3, ext=0)
        mean_drift = float(np.mean(np.asarray(spl(vs), dtype=float) - is_))
        return vs, spl, mean_drift

    v_cat_s, spl_c, drift_c = prep_and_fit(v_cat, i_cat, s_cath_weight)
    v_an_s, spl_a, drift_a  = prep_and_fit(v_an, i_an, s_anod_weight)

    v_low  = float(min(v_cat_s[0], v_an_s[0]))
    v_high = float(max(v_cat_s[-1], v_an_s[-1]))
    v_fine = np.linspace(v_low, v_high, grid_points)

    # Subtract convexity drift so increasing weights never lifts/drops the curve vertically
    i_cat_eval = np.asarray(spl_c(v_fine), dtype=float) - drift_c
    i_an_eval  = np.asarray(spl_a(v_fine), dtype=float) - drift_a

    # Local 4% edge-only linear closure: anchors sharp vertices without tilting the interior
    delta_v = max(v_high - v_low, 1e-12)
    edge_span = 0.04 * delta_v
    w_low  = np.clip(1.0 - (v_fine - v_low) / edge_span, 0.0, 1.0)
    w_high = np.clip(1.0 - (v_high - v_fine) / edge_span, 0.0, 1.0)

    i_cat_eval = i_cat_eval + w_low * (i_raw_vmin - float(i_cat_eval[0])) + w_high * (i_raw_vmax - float(i_cat_eval[-1]))
    i_an_eval  = i_an_eval  + w_low * (i_raw_vmin - float(i_an_eval[0]))  + w_high * (i_raw_vmax - float(i_an_eval[-1]))

    v_loop = np.concatenate([v_fine, v_fine[::-1], [v_fine[0]]])
    i_loop = np.concatenate([i_an_eval, i_cat_eval[::-1], [i_an_eval[0]]])

    return v_loop, i_loop


def resmooth_single_cv_result(result_item, grid_points=500, s_cath_weight=2.5, s_anod_weight=2.5):
    """
    Re-smooths a single already-loaded CV result dict in place without re-reading disk files
    or changing unsmoothed capacitance metrics.
    """
    w_c = float(s_cath_weight)
    w_a = float(s_anod_weight)
    v_smooth, i_smooth = smooth_cv_cycle(
        result_item['v_raw'],
        result_item['i_raw'],
        grid_points=int(grid_points),
        s_cath_weight=w_c,
        s_anod_weight=w_a,
    )
    result_item['v_smooth'] = v_smooth
    result_item['i_smooth'] = i_smooth
    result_item['s_cath_used'] = w_c
    result_item['s_anod_used'] = w_a
    if 'metrics' in result_item:
        result_item['metrics']['Cathodic_Smooth_Wt'] = w_c
        result_item['metrics']['Anodic_Smooth_Wt'] = w_a
    return result_item


def export_cv_batch_csvs(output_dir, results):
    """Writes Summary, Smoothed Curves, and Raw Closed Curves CSVs for a batch of CV results."""
    if not results:
        return {}
    os.makedirs(output_dir, exist_ok=True)
    summary_cols = [
        'File', 'Cell_Config', 'Scan_Cycle', 'Scan_Rate_Label', 'Scan_Rate (V/s)',
        'V_min_Limit_Applied', 'V_max_Limit_Applied',
        'V_min (V)', 'V_max (V)', 'Delta_V (V)',
        'Max_Anodic_Current (A)', 'Max_Cathodic_Current (A)',
        'Integrated_Area_IdV (A*V)', 'Cell_Capacitance (F/g)', 'Gravimetric_Capacitance (F/g)',
        'Cathodic_Smooth_Wt', 'Anodic_Smooth_Wt'
    ]
    df_all = pd.DataFrame([r['metrics'] for r in results])
    for col in summary_cols:
        if col not in df_all.columns:
            df_all[col] = np.nan
    summary_df = df_all[summary_cols]
    summary_path = os.path.join(output_dir, 'CV_Output_Summary.csv')
    summary_df.to_csv(summary_path, index=False)

    smoothed_export = {}
    raw_export = {}
    for r in results:
        lbl = r['label']
        smoothed_export[f'{lbl}_Potential_V'] = r['v_smooth']
        smoothed_export[f'{lbl}_Current_A']   = r['i_smooth']
        raw_export[f'{lbl}_Raw_Potential_V']  = pd.Series(r['v_raw'])
        raw_export[f'{lbl}_Raw_Current_A']    = pd.Series(r['i_raw'])

    smoothed_path = os.path.join(output_dir, 'CV_Output_Smoothed_Curves.csv')
    raw_path = os.path.join(output_dir, 'CV_Output_Raw_Closed_Curves.csv')
    pd.DataFrame(smoothed_export).to_csv(smoothed_path, index=False)
    pd.DataFrame(raw_export).to_csv(raw_path, index=False)

    return {
        'summary': summary_path,
        'smoothed': smoothed_path,
        'raw': raw_path
    }


# =====================================================================
# 5. REUSABLE BATCH PIPELINE & CSV EXPORTER
# =====================================================================
def process_cv_batch(
    folder_path,
    mass_g=None,
    scan_index=-1,
    v_min_limit=None,
    v_max_limit=None,
    grid_points=500,
    s_cath_weight=2.5,
    s_anod_weight=2.5,
    save_csvs=True,
    file_mode='auto',
    cell_config='3-electrode',
    output_dir=None,
    ui_callbacks=None
):
    """
    Processes CV data files in folder_path (Excel first by default; CSV/TXT fallback),
    sorts them from lowest to highest scan rate, and optionally exports CSVs.
    `s_cath_weight` and `s_anod_weight` accept a scalar float OR a dict keyed by scan rate (V/s or label).
    Returns (results_list, errors_list, export_paths_dict, active_source_desc).
    """
    all_files, source_desc = discover_cv_files(folder_path, file_mode=file_mode)

    if not all_files:
        return [], [f"No valid CV data files found in: {folder_path}"], {}, source_desc

    results = []
    errors = []

    for filepath in all_files:
        filename = os.path.basename(filepath)
        try:
            df_raw = load_cv_file(filepath, ui_callbacks=ui_callbacks)
            col_map = validate_and_map_columns(df_raw, filename, ui_callbacks=ui_callbacks)
            sr_vs, label = extract_scan_rate_info(df_raw, col_map, filename)

            v_min_eff = resolve_bound(v_min_limit, sr_vs)
            v_max_eff = resolve_bound(v_max_limit, sr_vs)

            w_cath_eff = resolve_smoothing_weight(s_cath_weight, sr_vs, label=label, default=2.5)
            w_anod_eff = resolve_smoothing_weight(s_anod_weight, sr_vs, label=label, default=2.5)

            scan_num, v_raw, i_raw = extract_and_prepare_cycle(
                df_raw, col_map,
                scan_index=scan_index,
                v_min_limit=v_min_eff,
                v_max_limit=v_max_eff
            )

            metrics = calculate_gravimetric_capacitance(
                v_raw, i_raw, sr_vs, mass_g, cell_config=cell_config
            )
            metrics['File'] = filename
            metrics['Scan_Cycle'] = scan_num
            metrics['Scan_Rate_Label'] = label
            metrics['Scan_Rate (V/s)'] = sr_vs
            metrics['V_min_Limit_Applied'] = v_min_eff
            metrics['V_max_Limit_Applied'] = v_max_eff
            metrics['Cathodic_Smooth_Wt'] = w_cath_eff
            metrics['Anodic_Smooth_Wt'] = w_anod_eff

            v_smooth, i_smooth = smooth_cv_cycle(
                v_raw, i_raw,
                grid_points=grid_points,
                s_cath_weight=w_cath_eff,
                s_anod_weight=w_anod_eff
            )

            results.append({
                'sort_key': sr_vs,
                'label': label,
                's_cath_used': w_cath_eff,
                's_anod_used': w_anod_eff,
                'metrics': metrics,
                'v_raw': v_raw,
                'i_raw': i_raw,
                'v_smooth': v_smooth,
                'i_smooth': i_smooth
            })

        except Exception as e:
            errors.append(f"{filename}: {e}")

    results.sort(key=lambda x: x['sort_key'])

    target_out = output_dir if output_dir else os.path.join(folder_path, 'output', 'CV_analyzed')
    export_paths = export_cv_batch_csvs(target_out, results) if (results and save_csvs) else {}
    return results, errors, export_paths, source_desc


# =====================================================================
# 6. CLI ENTRY POINT
# =====================================================================
def run_cli():
    results, errors, paths, source_desc = process_cv_batch(
        folder_path=INPUT_FOLDER,
        mass_g=ACTIVE_MASS_G,
        scan_index=TARGET_SCAN_INDEX,
        v_min_limit=V_MIN_LIMIT,
        v_max_limit=V_MAX_LIMIT,
        grid_points=GRID_POINTS,
        s_cath_weight=SMOOTHING_WEIGHT_CATH,
        s_anod_weight=SMOOTHING_WEIGHT_ANOD,
        save_csvs=True,
        file_mode=FILE_MODE,
        cell_config=CELL_CONFIG,
        ui_callbacks=None
    )

    print(f"Import Mode Selected: {source_desc}")

    for err in errors:
        print(f"[SKIPPED/ERROR] {err}")

    if not results:
        print("\nNo datasets were successfully processed.")
        return

    print("\n--- Processed Results (Lowest to Highest Scan Rate) ---")
    for r in results:
        m = r['metrics']
        print(
            f"[OK] {m['File']} | {r['label']} | {m['Cell_Config']} | Scan {m['Scan_Cycle']} | "
            f"w=({r['s_cath_used']:.2f}, {r['s_anod_used']:.2f}) | "
            f"Area = {m['Integrated_Area_IdV (A*V)']:.4e} A*V | "
            f"Cs = {m['Gravimetric_Capacitance (F/g)']} F/g"
        )

    print("\n--- Export Complete ---")
    print(f"1. Summary Table   : {paths['summary']}")
    print(f"2. Smoothed Curves : {paths['smoothed']}")
    print(f"3. Raw Closed Data : {paths['raw']}")

    if SHOW_VERIFICATION_PLOT:
        plt.figure(figsize=(8, 6), dpi=120)
        colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(results)))

        for r, color in zip(results, colors):
            plt.plot(r['v_raw'], r['i_raw'], '.', color=color, alpha=0.25, markersize=3)
            plt.plot(r['v_smooth'], r['i_smooth'], '-', color=color, linewidth=1.8, label=r['label'])

        plt.xlabel(f"Potential (V vs. {REFERENCE_ELECTRODE})", fontsize=12)
        plt.ylabel("Current (A)", fontsize=12)
        plt.title("Cyclic Voltammetry: Raw vs. Hybrid 2 Smoothed", fontsize=13)
        plt.legend(frameon=False, fontsize=10)
        plt.grid(True, linestyle='--', alpha=0.35)
        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    run_cli()