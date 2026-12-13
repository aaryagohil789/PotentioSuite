from __future__ import annotations

import csv
import difflib
import io
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import LSQUnivariateSpline, interp1d

MASS_MISSING_MSG = "This cannot be calculated since mass loading wasn't entered"


def resolve_cell_config(cell_config: Optional[str] = "3-electrode") -> Tuple[str, float]:
    """
    Normalize cell configuration and return (canonical_label, electrode_multiplier):
      - '3-electrode' -> ('3-Electrode', 1.0)
      - '2-electrode' -> ('2-Electrode Symmetric', 4.0)
    """
    norm = str(cell_config or "3-electrode").strip().lower()
    if norm in {"2-electrode", "2-electrode symmetric", "2e", "symmetric", "2"}:
        return "2-Electrode Symmetric", 4.0
    return "3-Electrode", 1.0


# ==============================================================================
# SINGLE-SPOT CONFIGURATION (edit paths & parameters here only)
# ==============================================================================
CONFIG = {
    "input_mode": "auto",  # "auto" | "merged" | "direct"
    "input_dir": r"/path/to/GCD",
    "output_dir": r"/path/to/GCD/output/GCD_analyzed",
    "extensions": [".csv", ".txt", ".xlsx", ".xls"],
    "skip_first_cycle": False,
    "skip_first_cycle_by_folder": {},  # e.g., {"0.5": True, "20": False}
    "current_density_by_folder": {},  # optional override e.g., {"0.5": 0.5}
    "v_min": -0.90,
    "v_max": 0.0,
    "dt_resample": 0.2,
    "charge_knots_count": 18,
    "discharge_knots_count": 25,
    "mass_loading": None,
    "cell_config": "3-electrode",  # "3-electrode" | "2-electrode"
    "potential_difference": None,
    "time_col": None,
    "potential_col": None,
    "current_col": None,
    "viewer_mode": None,  # None | "single" | "compare"
}


def _normalize_header(name: object) -> str:
    """Normalize header text for fuzzy/alias matching while keeping raw names intact."""
    s = str(name).strip().lower()
    s = re.sub(r"[\(\)\[\]\{\}\.\-_/]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _natural_sort_key(text: str) -> List[Tuple[int, object]]:
    """Sort folder/file names naturally without mixing float and str comparisons."""
    name = os.path.basename(text).strip().lower()
    parts: List[Tuple[int, object]] = []
    for tok in re.split(r"(\d+(?:\.\d+)?)", name):
        if not tok:
            continue
        try:
            parts.append((0, float(tok)))
        except ValueError:
            parts.append((1, tok))
    return parts


def _parse_folder_current_density(
    folder_label: Optional[str],
    overrides: Optional[Dict[str, float]] = None,
) -> Optional[float]:
    """Infer current density from folder name or optional per-folder override map."""
    if not folder_label:
        return None
    if overrides and folder_label in overrides:
        return float(overrides[folder_label])
    match = re.search(r"[-+]?\d+(?:\.\d+)?", folder_label.strip())
    if match:
        try:
            return float(match.group(0))
        except ValueError:
            return None
    return None


def _should_skip_first_cycle(
    folder_label: Optional[str],
    default_skip: bool,
    overrides: Optional[Dict[str, bool]] = None,
) -> bool:
    """Resolve whether to skip the first cycle file for a given folder/subfolder."""
    if overrides and folder_label:
        if folder_label in overrides:
            return bool(overrides[folder_label])
        low_map = {str(k).strip().lower(): bool(v) for k, v in overrides.items()}
        if folder_label.strip().lower() in low_map:
            return low_map[folder_label.strip().lower()]
    return bool(default_skip)


def _resolve_file_path(file_path: str) -> str:
    """
    Resolve a file path even if:
      - the exact path exists,
      - the extension differs (.xlsx <-> .xls <-> .csv <-> .txt), or
      - the filename has minor typos/casing/spacing differences in the same directory.
    """
    if os.path.isfile(file_path):
        return file_path

    parent_dir = os.path.dirname(file_path) or "."
    base_name = os.path.basename(file_path)
    stem, ext = os.path.splitext(base_name)
    supported_exts = [".xlsx", ".xls", ".csv", ".txt"]

    if os.path.isdir(parent_dir):
        ext_candidates = [ext.lower()] if ext else []
        for candidate_ext in supported_exts:
            if candidate_ext not in ext_candidates:
                ext_candidates.append(candidate_ext)

        for cand_ext in ext_candidates:
            candidate_path = os.path.join(parent_dir, f"{stem}{cand_ext}")
            if os.path.isfile(candidate_path):
                return candidate_path

        entries = [
            f
            for f in os.listdir(parent_dir)
            if os.path.isfile(os.path.join(parent_dir, f))
            and os.path.splitext(f)[1].lower() in supported_exts
        ]
        if entries:
            norm_target_stem = _normalize_header(stem)
            stems_norm = [_normalize_header(os.path.splitext(f)[0]) for f in entries]

            for f, s_norm in zip(entries, stems_norm):
                if s_norm == norm_target_stem:
                    return os.path.join(parent_dir, f)

            best_matches = difflib.get_close_matches(
                norm_target_stem, stems_norm, n=1, cutoff=0.65
            )
            if best_matches:
                idx = stems_norm.index(best_matches[0])
                return os.path.join(parent_dir, entries[idx])

    raise FileNotFoundError(
        f"Could not find or match GCD data file '{file_path}' in '{parent_dir}'."
    )


def _detect_line_delimiter(lines: Sequence[str]) -> str:
    """Detect delimiter (; , \t or whitespace) across non-empty text lines."""
    candidates = [";", ",", "\t"]
    counts = {d: 0 for d in candidates}
    for ln in lines[:40]:
        for d in candidates:
            if d in ln:
                counts[d] += ln.count(d)
    best = max(counts, key=counts.get)
    if counts[best] > 0:
        return best
    return " "


def _split_line_tokens(line: str, sep: str) -> List[str]:
    if sep == " ":
        return line.split()
    return [p.strip() for p in line.split(sep)]


def _is_repeated_header_row(parts: Sequence[str]) -> bool:
    """Return True if a row looks like a repeated column header rather than numeric data."""
    if len(parts) < 2:
        return False
    norm_parts = [_normalize_header(p) for p in parts]
    header_markers = {
        "time",
        "time s",
        "corrected time",
        "corrected time s",
        "potential",
        "potential v",
        "we 1 potential v",
        "current",
        "current a",
        "we 1 current a",
        "index",
        "column 1 s",
        "column 2 s",
    }
    marker_hits = sum(1 for np_str in norm_parts if np_str in header_markers)
    if marker_hits >= 2:
        return True

    non_num_count = 0
    for p in parts[:4]:
        if p == "":
            continue
        try:
            float(p)
        except ValueError:
            non_num_count += 1
    return non_num_count >= 2 and marker_hits >= 1


def _split_repeated_header_blocks(file_path: str) -> List[pd.DataFrame]:
    """
    Split a .txt/.csv file that contains repeated header rows stacking sequential
    blocks (e.g., charge block followed by repeated header and discharge block).
    Returns an empty list if fewer than two repeated header blocks exist.
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in {".txt", ".csv"}:
        return []

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        lines = [line.strip() for line in f if line.strip()]

    if len(lines) < 3:
        return []

    sep = _detect_line_delimiter(lines)
    header_indices = [
        idx for idx, ln in enumerate(lines) if _is_repeated_header_row(_split_line_tokens(ln, sep))
    ]
    if len(header_indices) < 2:
        return []

    csv_sep = sep if sep != " " else r"\s+"
    blocks: List[pd.DataFrame] = []

    for b_i, h_idx in enumerate(header_indices):
        end_idx = header_indices[b_i + 1] if b_i + 1 < len(header_indices) else len(lines)
        chunk = lines[h_idx:end_idx]
        if len(chunk) < 2:
            continue
        try:
            df_blk = pd.read_csv(io.StringIO("\n".join(chunk)), sep=csv_sep, engine="python")
        except Exception:
            continue
        if df_blk.shape[1] >= 2 and len(df_blk) >= 1:
            blocks.append(df_blk.reset_index(drop=True))

    return blocks


def _read_tabular_file(file_path: str) -> pd.DataFrame:
    """Load tabular data from .xlsx/.xls, .csv, or .txt (including comment/header-prefixed files)."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path)
        if df.shape[1] >= 2 and not df.columns.astype(str).str.startswith("Unnamed").all():
            return df
        raw_df = pd.read_excel(file_path, header=None)
        for r_idx in range(min(30, len(raw_df))):
            row_vals = raw_df.iloc[r_idx].dropna()
            if len(row_vals) >= 2 and r_idx + 1 < len(raw_df):
                next_num = pd.to_numeric(raw_df.iloc[r_idx + 1], errors="coerce").notna().sum()
                curr_num = pd.to_numeric(raw_df.iloc[r_idx], errors="coerce").notna().sum()
                if next_num >= 2 and curr_num < 2:
                    headers = [
                        str(v).strip() if pd.notna(v) else f"col_{c}"
                        for c, v in enumerate(raw_df.iloc[r_idx])
                    ]
                    out = raw_df.iloc[r_idx + 1 :].copy()
                    out.columns = headers
                    return out.reset_index(drop=True)
        return df

    if ext == ".csv":
        for sep in [None, ",", ";", "\t"]:
            try:
                df = pd.read_csv(file_path, sep=sep, engine="python")
                if df.shape[1] >= 2:
                    return df
            except Exception:
                continue
        raise ValueError(f"Could not parse CSV file '{file_path}'.")

    if ext == ".txt":
        try:
            df = pd.read_csv(file_path, sep=None, engine="python")
            if df.shape[1] >= 2:
                return df
        except Exception:
            pass

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            raise ValueError(f"Text file '{file_path}' is empty.")

        sample = "\n".join(lines[: min(30, len(lines))])
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters="\t,;| ")
            sep: Optional[str] = dialect.delimiter
        except csv.Error:
            sep = _detect_line_delimiter(lines) if _detect_line_delimiter(lines) != " " else None

        def _split_line(line: str) -> List[str]:
            if sep and sep != " ":
                return [p.strip() for p in line.split(sep)]
            return line.split()

        for idx, line in enumerate(lines):
            parts = _split_line(line)
            if len(parts) < 2:
                continue
            try:
                _ = [float(p) for p in parts[:2]]
                if idx > 0:
                    prev_parts = _split_line(lines[idx - 1])
                    if len(prev_parts) == len(parts):
                        try:
                            _ = [float(p) for p in prev_parts[:2]]
                        except ValueError:
                            csv_sep = sep if (sep and sep != " ") else r"\s+"
                            return pd.read_csv(
                                file_path,
                                sep=csv_sep,
                                engine="python",
                                skiprows=idx - 1,
                            )

                csv_sep = sep if (sep and sep != " ") else r"\s+"
                return pd.read_csv(
                    file_path,
                    sep=csv_sep,
                    engine="python",
                    header=None,
                    skiprows=idx,
                )
            except ValueError:
                continue

        raise ValueError(f"Could not parse tabular columns from '{file_path}'.")

    raise ValueError(
        f"Unsupported file extension '{ext}' for '{file_path}'. "
        "Supported extensions: .xlsx, .xls, .csv, .txt."
    )


def _resolve_column(
    df: pd.DataFrame,
    explicit_col: Optional[str],
    exact_or_aliases: Sequence[str],
    keywords: Sequence[str],
    label: str,
) -> str:
    """Resolve column names via exact match, alias/keyword matching, or fuzzy fallback."""
    cols = list(df.columns)
    norm_to_col: Dict[str, str] = {}
    for c in cols:
        nc = _normalize_header(c)
        if nc and nc not in norm_to_col:
            norm_to_col[nc] = c

    if explicit_col is not None:
        if explicit_col in df.columns:
            return explicit_col
        n_exp = _normalize_header(explicit_col)
        if n_exp in norm_to_col:
            return norm_to_col[n_exp]
        fuzzy_exp = difflib.get_close_matches(n_exp, list(norm_to_col.keys()), n=1, cutoff=0.6)
        if fuzzy_exp:
            return norm_to_col[fuzzy_exp[0]]
        raise ValueError(
            f"Specified {label} column '{explicit_col}' not found. Available columns: {cols}"
        )

    for alias in exact_or_aliases:
        n_alias = _normalize_header(alias)
        if n_alias in norm_to_col:
            return norm_to_col[n_alias]

    for n_col, orig_col in norm_to_col.items():
        tokens = set(n_col.split())
        if any(kw in tokens or kw in n_col for kw in keywords):
            return orig_col

    candidate_keys = list(norm_to_col.keys())
    for alias in exact_or_aliases:
        matches = difflib.get_close_matches(
            _normalize_header(alias), candidate_keys, n=1, cutoff=0.65
        )
        if matches:
            return norm_to_col[matches[0]]

    for kw in keywords:
        matches = difflib.get_close_matches(kw, candidate_keys, n=1, cutoff=0.6)
        if matches:
            return norm_to_col[matches[0]]

    raise ValueError(
        f"Could not identify {label} column. Available columns: {cols}"
    )


def _try_resolve_current_column(
    df: pd.DataFrame,
    current_col: Optional[str],
) -> Optional[str]:
    """Resolve current column if present; return None instead of raising when absent."""
    try:
        return _resolve_column(
            df,
            current_col,
            exact_or_aliases=[
                "WE(1).Current (A)",
                "Current (A)",
                "current",
                "i",
                "step current",
            ],
            keywords=["current", "amp", "ma", "ua", "i"],
            label="current",
        )
    except ValueError:
        return None


def _normalize_current_to_amperes(i_arr: np.ndarray, col_name: str) -> np.ndarray:
    """Convert common current unit prefixes in column headers to Amperes (A) when obvious."""
    n_col = _normalize_header(col_name)
    tokens = set(n_col.split())
    if "ma" in tokens or "milliamp" in n_col or "milliampere" in n_col:
        return i_arr * 1e-3
    if "ua" in tokens or "microamp" in n_col or "microampere" in n_col:
        return i_arr * 1e-6
    if "na" in tokens or "nanoamp" in n_col or "nanoampere" in n_col:
        return i_arr * 1e-9
    return i_arr


def _extract_raw_t_e_i(
    df: pd.DataFrame,
    source_label: str,
    time_col: Optional[str] = None,
    potential_col: Optional[str] = None,
    current_col: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Extract numeric t, E, and optional I arrays from a DataFrame/block, zero elapsed time,
    and avoid clipping V before transition/window inspection. Returns None for I if no
    current column exists in the block.
    """
    t_col = _resolve_column(
        df,
        time_col,
        exact_or_aliases=["Corrected time (s)", "Time (s)", "time", "t", "elapsed time", "test time"],
        keywords=["time", "sec", "s"],
        label="time",
    )
    v_col = _resolve_column(
        df,
        potential_col,
        exact_or_aliases=[
            "WE(1).Potential (V)",
            "Potential (V)",
            "potential",
            "voltage",
            "cell voltage",
            "ewe",
            "v",
        ],
        keywords=["potential", "voltage", "volt", "ewe", "v"],
        label="potential",
    )
    i_col = _try_resolve_current_column(df, current_col)

    t_raw = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=float)
    e_raw = pd.to_numeric(df[v_col], errors="coerce").to_numpy(dtype=float)

    if i_col is not None:
        i_raw: Optional[np.ndarray] = pd.to_numeric(df[i_col], errors="coerce").to_numpy(dtype=float)
        i_raw = _normalize_current_to_amperes(i_raw, i_col)
        valid = np.isfinite(t_raw) & np.isfinite(e_raw) & np.isfinite(i_raw)
        t_raw, e_raw, i_raw = t_raw[valid], e_raw[valid], i_raw[valid]
    else:
        i_raw = None
        valid = np.isfinite(t_raw) & np.isfinite(e_raw)
        t_raw, e_raw = t_raw[valid], e_raw[valid]

    if len(t_raw) == 0:
        raise ValueError(f"No valid numeric rows found in '{source_label}'.")

    if len(t_raw) > 1 and np.any(np.diff(t_raw) < 0):
        dt = np.diff(t_raw)
        if np.sum(dt < 0) == 1 and t_raw[-1] < t_raw[0]:
            dt_pos = np.where(dt > 0, dt, 0.0)
            t_raw = np.concatenate([[0.0], np.cumsum(dt_pos)])
        else:
            order = np.argsort(t_raw, kind="mergesort")
            t_raw, e_raw = t_raw[order], e_raw[order]
            if i_raw is not None:
                i_raw = i_raw[order]

    t_raw = t_raw - t_raw[0]
    return t_raw, e_raw, i_raw


def _filter_segment_potential_window(
    seg: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    v_min: float,
    v_max: float,
    source_label: str,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Filter a (t, e, optional i) segment to [v_min, v_max] and re-zero time on the filtered window."""
    t_arr, e_arr, i_arr = seg
    low_v, high_v = min(v_min, v_max), max(v_min, v_max)
    mask = (e_arr >= low_v) & (e_arr <= high_v)
    if not np.any(mask):
        raise ValueError(
            f"No points in '{source_label}' lie within [{low_v}, {high_v}] V. "
            f"Observed potential range: [{np.min(e_arr):.4f}, {np.max(e_arr):.4f}] V."
        )
    t_out = t_arr[mask]
    e_out = e_arr[mask]
    i_out = i_arr[mask] if i_arr is not None else None
    t_out = t_out - t_out[0]
    return t_out, e_out, i_out


def _extract_t_e_i(
    df: pd.DataFrame,
    source_label: str,
    v_min: float,
    v_max: float,
    time_col: Optional[str] = None,
    potential_col: Optional[str] = None,
    current_col: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Extract numeric t, E, and optional I arrays from a DataFrame/slice, filter to [v_min, v_max], zero time."""
    raw_seg = _extract_raw_t_e_i(
        df=df,
        source_label=source_label,
        time_col=time_col,
        potential_col=potential_col,
        current_col=current_col,
    )
    return _filter_segment_potential_window(raw_seg, v_min=v_min, v_max=v_max, source_label=source_label)


def _load_segment(
    file_path: str,
    v_min: float,
    v_max: float,
    time_col: Optional[str] = None,
    potential_col: Optional[str] = None,
    current_col: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Load a GCD segment with file/header fallbacks, filter to [v_min, v_max], and zero time."""
    resolved_path = _resolve_file_path(file_path)
    df = _read_tabular_file(resolved_path)
    return _extract_t_e_i(
        df,
        source_label=resolved_path,
        v_min=v_min,
        v_max=v_max,
        time_col=time_col,
        potential_col=potential_col,
        current_col=current_col,
    )


def _infer_block_role(
    e_b: np.ndarray,
    i_b: Optional[np.ndarray],
    block_idx: int,
    total_blocks: int,
) -> str:
    """
    Infer 'charge' or 'discharge' for a block:
      1. Use current sign when a valid current column is present.
      2. Otherwise use net potential change (delta_E = e_b[-1] - e_b[0]) and median step slope.
      3. Fall back to block order (even index -> charge, odd index -> discharge).
    """
    if i_b is not None and len(i_b) > 0 and np.any(np.isfinite(i_b)):
        med_i = float(np.nanmedian(i_b))
        if abs(med_i) > 1e-15:
            return "charge" if med_i >= 0 else "discharge"

    if len(e_b) >= 2:
        net_de = float(e_b[-1] - e_b[0])
        med_de = float(np.nanmedian(np.diff(e_b)))
        if abs(net_de) > 1e-4:
            return "charge" if net_de > 0 else "discharge"
        if abs(med_de) > 1e-6:
            return "charge" if med_de > 0 else "discharge"

    if total_blocks == 2:
        return "charge" if block_idx == 0 else "discharge"
    return "charge" if (block_idx % 2 == 0) else "discharge"


def _load_all_cycle_segments_from_file(
    cycle_file: str,
    v_min: float,
    v_max: float,
    time_col: Optional[str] = None,
    potential_col: Optional[str] = None,
    current_col: Optional[str] = None,
) -> List[
    Tuple[
        Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
        Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
        float,
    ]
]:
    """
    Load one or more (c_seg, d_seg, ir_drop_est) cycle tuples from a single file:
      1. Repeated-header multi-block files (e.g., 1.txt with 2 blocks = 1 cycle, or
         stacked multi-cycle .txt files with 2N blocks = N cycles).
      2. Merged files with an explicit 'Segment' column.
      3. Continuous single-cycle tables where current reverses sign or potential peaks cleanly.
    """
    resolved_path = _resolve_file_path(cycle_file)

    # 1. Repeated-header multi-block parser (1 cycle = 2 blocks, or N cycles = 2N blocks)
    blocks = _split_repeated_header_blocks(resolved_path)
    if len(blocks) >= 2:
        parsed_blocks: List[Tuple[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]] = []
        for b_idx, blk in enumerate(blocks):
            t_b, e_b, i_b = _extract_raw_t_e_i(
                blk,
                source_label=f"{resolved_path} [Block {b_idx + 1}]",
                time_col=time_col,
                potential_col=potential_col,
                current_col=current_col,
            )
            role = _infer_block_role(e_b, i_b, block_idx=b_idx, total_blocks=len(blocks))
            parsed_blocks.append((role, (t_b, e_b, i_b)))

        # Pair sequential (charge, discharge) blocks into individual cycles
        cycle_pairs: List[
            Tuple[
                Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
                Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
                float,
            ]
        ] = []
        idx = 0
        while idx < len(parsed_blocks):
            role_a, seg_a = parsed_blocks[idx]
            if role_a == "charge" and idx + 1 < len(parsed_blocks) and parsed_blocks[idx + 1][0] == "discharge":
                _, seg_b = parsed_blocks[idx + 1]
                ir_drop_est = abs(float(seg_a[1][-1] - seg_b[1][0])) if (len(seg_a[1]) and len(seg_b[1])) else 0.0
                c_num = len(cycle_pairs) + 1
                c_seg = _filter_segment_potential_window(
                    seg_a, v_min, v_max, f"{resolved_path} [Cycle {c_num} Charge]"
                )
                d_seg = _filter_segment_potential_window(
                    seg_b, v_min, v_max, f"{resolved_path} [Cycle {c_num} Discharge]"
                )
                cycle_pairs.append((c_seg, d_seg, ir_drop_est))
                idx += 2
            else:
                idx += 1

        if cycle_pairs:
            return cycle_pairs

        roles_found = [r for r, _ in parsed_blocks]
        raise ValueError(
            f"Repeated-header file '{os.path.basename(resolved_path)}' has {len(blocks)} block(s) "
            f"with roles {roles_found}, but no complete (Charge -> Discharge) pair was found."
        )

    df = _read_tabular_file(resolved_path)

    # 2. Explicit 'Segment' column (e.g., merged CSVs)
    seg_col = None
    for c in df.columns:
        if _normalize_header(c) in {"segment", "seg", "step", "mode", "phase"}:
            seg_col = c
            break

    if seg_col is not None:
        seg_series = df[seg_col].astype(str).str.strip().str.lower()
        c_df = df[seg_series.str.startswith("charg") | (seg_series == "c")]
        d_df = df[
            seg_series.str.startswith("discharg")
            | seg_series.str.startswith("dis")
            | (seg_series == "d")
        ]
        if len(c_df) > 0 and len(d_df) > 0:
            c_raw = _extract_raw_t_e_i(c_df, f"{resolved_path} [Charge]", time_col, potential_col, current_col)
            d_raw = _extract_raw_t_e_i(d_df, f"{resolved_path} [Discharge]", time_col, potential_col, current_col)
            ir_drop_est = abs(float(c_raw[1][-1] - d_raw[1][0])) if (len(c_raw[1]) and len(d_raw[1])) else 0.0
            c_seg = _filter_segment_potential_window(c_raw, v_min, v_max, f"{resolved_path} [Charge]")
            d_seg = _filter_segment_potential_window(d_raw, v_min, v_max, f"{resolved_path} [Discharge]")
            return [(c_seg, d_seg, ir_drop_est)]

    # 3. Single continuous cycle table fallback
    t_all, e_all, i_all = _extract_raw_t_e_i(df, resolved_path, time_col, potential_col, current_col)
    if len(e_all) < 4:
        raise ValueError(f"Cycle file '{resolved_path}' has too few points to split charge/discharge.")

    # Guard against single-segment time-cutoff files (e.g., charge-only file that hit 3600 s cutoff)
    if i_all is not None and len(i_all) > 0 and np.any(np.isfinite(i_all)):
        i_nz = i_all[np.isfinite(i_all) & (np.abs(i_all) > 1e-15)]
        if len(i_nz) > 0 and (np.all(i_nz > 0) or np.all(i_nz < 0)):
            seg_kind = "charge-only" if np.all(i_nz > 0) else "discharge-only"
            raise ValueError(
                f"'{os.path.basename(resolved_path)}' is a single-segment ({seg_kind}) file "
                f"without a matching discharge/charge half-cycle (likely stopped at time cutoff)."
            )

        # Prefer splitting at the exact current sign reversal when available
        pos_mask = i_all > 1e-15
        neg_mask = i_all < -1e-15
        if np.any(pos_mask) and np.any(neg_mask):
            last_pos = int(np.where(pos_mask)[0][-1])
            first_neg_after = np.where(neg_mask & (np.arange(len(i_all)) > last_pos))[0]
            if len(first_neg_after) > 0:
                d_start_idx = int(first_neg_after[0])
                t_c_raw = t_all[: last_pos + 1] - t_all[0]
                e_c_raw = e_all[: last_pos + 1]
                i_c_raw = i_all[: last_pos + 1]
                t_d_raw = t_all[d_start_idx:] - t_all[d_start_idx]
                e_d_raw = e_all[d_start_idx:]
                i_d_raw = i_all[d_start_idx:]
                ir_drop_est = abs(float(e_c_raw[-1] - e_d_raw[0]))
                c_seg = _filter_segment_potential_window(
                    (t_c_raw, e_c_raw, i_c_raw), v_min, v_max, f"{resolved_path} [Charge]"
                )
                d_seg = _filter_segment_potential_window(
                    (t_d_raw, e_d_raw, i_d_raw), v_min, v_max, f"{resolved_path} [Discharge]"
                )
                return [(c_seg, d_seg, ir_drop_est)]

    peak_idx = int(np.argmax(e_all))
    if peak_idx <= 0 or peak_idx >= len(e_all) - 1:
        raise ValueError(
            f"'{os.path.basename(resolved_path)}' has no valid charge-to-discharge turnaround peak."
        )

    t_c_raw = t_all[: peak_idx + 1] - t_all[0]
    e_c_raw = e_all[: peak_idx + 1]
    i_c_raw = i_all[: peak_idx + 1] if i_all is not None else None

    d_start_idx = peak_idx + 1 if peak_idx + 1 < len(e_all) else peak_idx
    t_d_raw = t_all[d_start_idx:] - t_all[d_start_idx]
    e_d_raw = e_all[d_start_idx:]
    i_d_raw = i_all[d_start_idx:] if i_all is not None else None

    ir_drop_est = abs(float(e_c_raw[-1] - e_d_raw[0])) if (len(e_c_raw) and len(e_d_raw)) else 0.0
    c_seg = _filter_segment_potential_window((t_c_raw, e_c_raw, i_c_raw), v_min, v_max, f"{resolved_path} [Charge]")
    d_seg = _filter_segment_potential_window((t_d_raw, e_d_raw, i_d_raw), v_min, v_max, f"{resolved_path} [Discharge]")
    return [(c_seg, d_seg, ir_drop_est)]


def _load_cycle_segments(
    cycle_file: str,
    v_min: float,
    v_max: float,
    time_col: Optional[str] = None,
    potential_col: Optional[str] = None,
    current_col: Optional[str] = None,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    float,
]:
    """Load the first (or only) cycle from a cycle file."""
    cycles = _load_all_cycle_segments_from_file(
        cycle_file=cycle_file,
        v_min=v_min,
        v_max=v_max,
        time_col=time_col,
        potential_col=potential_col,
        current_col=current_col,
    )
    return cycles[0]


def _smooth_segment_spline(
    t: np.ndarray,
    y: np.ndarray,
    requested_knots: int,
    spline_order: int = 3,
) -> np.ndarray:
    """Fit a spline with safe knot bounds and fall back cleanly when data is short/irregular."""
    n = len(t)
    if n < 2:
        return y.copy()

    keep = np.ones(n, dtype=bool)
    keep[1:] = np.diff(t) > 0
    t_fit = t[keep]
    y_fit = y[keep]

    if len(t_fit) < 2:
        return y.copy()

    k = min(spline_order, len(t_fit) - 1)
    if k < 1:
        return y.copy()

    max_allowed_knots = max(0, (len(t_fit) - (k + 1)) // 2)
    n_knots = min(max(0, int(requested_knots)), max_allowed_knots)
    if n_knots == 0:
        return y.copy()

    pad_idx = max(1, min(len(t_fit) // 10, (len(t_fit) - 1) // 2))
    t_low = float(t_fit[pad_idx])
    t_high = float(t_fit[-1 - pad_idx])

    if not (t_high > t_low):
        span = float(t_fit[-1] - t_fit[0])
        if span <= 0:
            return y.copy()
        t_low = float(t_fit[0]) + 1e-6 * span
        t_high = float(t_fit[-1]) - 1e-6 * span

    if not (t_high > t_low):
        return y.copy()

    knots = np.linspace(t_low, t_high, n_knots)
    knots = knots[(knots > float(t_fit[0])) & (knots < float(t_fit[-1]))]
    if len(knots) == 0:
        return y.copy()

    try:
        spline = LSQUnivariateSpline(t_fit, y_fit, knots, k=k)
        out = np.asarray(spline(t), dtype=float)
        if not np.all(np.isfinite(out)):
            return y.copy()
        return out
    except Exception:
        return y.copy()


def _resample_segment(
    t: np.ndarray,
    e_smooth: np.ndarray,
    i_arr: Optional[np.ndarray],
    dt_resample: Optional[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample segment onto a uniform grid while retaining start/end points."""
    has_valid_i = i_arr is not None and len(i_arr) == len(t) and np.any(np.isfinite(i_arr))
    i_safe = i_arr if i_arr is not None else np.full(len(t), np.nan, dtype=float)

    if dt_resample is None or dt_resample <= 0 or len(t) < 2:
        return t.copy(), e_smooth.copy(), i_safe.copy()

    t_start, t_end = float(t[0]), float(t[-1])
    if t_end <= t_start:
        return t.copy(), e_smooth.copy(), i_safe.copy()

    keep = np.ones(len(t), dtype=bool)
    keep[1:] = np.diff(t) > 0
    t_u, e_u = t[keep], e_smooth[keep]
    if len(t_u) < 2:
        return t.copy(), e_smooth.copy(), i_safe.copy()

    grid = np.arange(t_start, t_end, float(dt_resample), dtype=float)
    if len(grid) == 0 or not np.isclose(grid[-1], t_end, atol=1e-9, rtol=0.0):
        grid = np.append(grid, t_end)

    interp_e = interp1d(t_u, e_u, kind="linear", bounds_error=False, fill_value="extrapolate")
    e_grid = np.asarray(interp_e(grid), dtype=float)

    if has_valid_i:
        i_u = i_safe[keep]
        interp_i = interp1d(t_u, i_u, kind="nearest", bounds_error=False, fill_value="extrapolate")
        i_grid = np.asarray(interp_i(grid), dtype=float)
    else:
        i_grid = np.full_like(grid, np.nan, dtype=float)

    return grid, e_grid, i_grid


def calculate_gcd_capacitance(
    discharge_time: float,
    mass_loading: float,
    current_density: float,
    potential_difference: float,
) -> float:
    """
    Calculate GCD capacitance using:
        C = (discharge_time * mass_loading * current_density) / potential_difference
    """
    if float(potential_difference) == 0.0:
        raise ValueError("Potential difference cannot be zero.")
    if float(discharge_time) < 0.0:
        raise ValueError("Discharge time cannot be negative.")
    return (
        float(discharge_time)
        * float(mass_loading)
        * float(current_density)
    ) / float(potential_difference)


def calculate_gcd_energy_power(
    cell_capacitance_fg: float,
    effective_potential_v: float,
    discharge_duration_s: float,
) -> Tuple[float, float]:
    """
    Calculate specific energy (Wh/kg) and specific power (W/kg) of the device/cell from:
      - cell_capacitance_fg: specific cell capacitance in F/g (1x; never 4x-inflated)
      - effective_potential_v: IR-corrected potential window in V
      - discharge_duration_s: discharge duration t_d in seconds
    """
    c_val = float(cell_capacitance_fg)
    dv_val = abs(float(effective_potential_v))
    td_val = float(discharge_duration_s)

    if not (np.isfinite(c_val) and np.isfinite(dv_val)) or c_val <= 0.0 or dv_val <= 0.0:
        return 0.0, 0.0

    energy_wh_kg = 0.5 * c_val * (dv_val ** 2) * (1000.0 / 3600.0)
    if not np.isfinite(td_val) or td_val <= 0.0:
        return float(energy_wh_kg), 0.0

    power_w_kg = (3600.0 * energy_wh_kg) / td_val
    return float(energy_wh_kg), float(power_w_kg)


def analyze_gcd_segment(
    t: np.ndarray,
    e: np.ndarray,
    i: Optional[np.ndarray],
    mass_loading: Optional[float] = None,
    current_density: Optional[float] = None,
    potential_difference: Optional[float] = None,
    ir_drop: float = 0.0,
    cell_config: Optional[str] = "3-electrode",
) -> Dict[str, object]:
    """
    Compute raw segment duration, potential span, IR drop, cell capacitance (1x),
    and single-electrode specific capacitance (1x for 3-electrode; 4x for 2-electrode symmetric).
    """
    duration = float(t[-1] - t[0]) if len(t) >= 2 else 0.0
    raw_delta_v = (
        abs(float(potential_difference))
        if potential_difference is not None
        else (abs(float(np.max(e) - np.min(e))) if len(e) > 0 else 0.0)
    )
    eff_delta_v = max(1e-9, raw_delta_v - abs(float(ir_drop)))

    if i is not None and len(i) > 0 and np.any(np.isfinite(i)):
        eff_current_a = float(np.nanmean(np.abs(i)))
    elif current_density is not None:
        eff_current_a = abs(float(current_density))
    else:
        eff_current_a = 0.0

    config_label, factor = resolve_cell_config(cell_config)

    if mass_loading is None or float(mass_loading) <= 0.0:
        m_val: Optional[float] = None
        cap_cell: Optional[float] = None
        cap_electrode: Optional[float] = None
    else:
        m_val = float(mass_loading)
        cap_cell = float(
            calculate_gcd_capacitance(
                discharge_time=duration,
                mass_loading=1.0,
                current_density=eff_current_a,
                potential_difference=eff_delta_v,
            )
            / m_val
        )
        cap_electrode = float(factor * cap_cell)

    return {
        "cell_config": config_label,
        "duration_s": duration,
        "potential_window_v": raw_delta_v,
        "effective_potential_v": eff_delta_v,
        "ir_drop_v": abs(float(ir_drop)),
        "current_a_used": eff_current_a,
        "mass_loading_used": m_val,
        "cell_capacitance": cap_cell,
        "capacitance": cap_electrode,
    }


def _smooth_and_analyze_from_segments(
    c_seg: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    d_seg: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
    output_csv: Optional[str] = None,
    v_min: float = -0.90,
    v_max: float = 0.0,
    dt_resample: Optional[float] = 0.2,
    charge_knots_count: int = 18,
    discharge_knots_count: int = 25,
    mass_loading: Optional[float] = None,
    charge_current_density: Optional[float] = None,
    discharge_current_density: Optional[float] = None,
    potential_difference: Optional[float] = None,
    ir_drop_override: Optional[float] = None,
    cell_config: Optional[str] = "3-electrode",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Calculate raw electrochemical metrics first, then smooth and resample for export."""
    t_c, e_c, i_c = c_seg
    t_d_raw, e_d_raw, i_d_raw = d_seg
    config_label, _ = resolve_cell_config(cell_config)

    if ir_drop_override is not None:
        ir_drop_est = abs(float(ir_drop_override))
    elif len(e_c) and len(e_d_raw) and not np.isclose(float(e_c[-1]), float(e_d_raw[0]), atol=1e-12):
        ir_drop_est = abs(float(e_c[-1] - e_d_raw[0]))
    else:
        ir_drop_est = 0.0

    # Use actual potential span if the run terminated early (e.g., time cutoff before reaching v_max/v_min)
    observed_span = float(max(np.max(e_c), np.max(e_d_raw)) - min(np.min(e_c), np.min(e_d_raw)))
    nominal_span = abs(float(v_max - v_min))
    if potential_difference is not None:
        delta_v_arg = abs(float(potential_difference))
    elif observed_span > 1e-4 and (nominal_span - observed_span) > 0.02:
        delta_v_arg = observed_span
    else:
        delta_v_arg = nominal_span

    charge_stats = analyze_gcd_segment(
        t=t_c,
        e=e_c,
        i=i_c,
        mass_loading=mass_loading,
        current_density=charge_current_density,
        potential_difference=delta_v_arg,
        ir_drop=0.0,
        cell_config=cell_config,
    )
    discharge_stats = analyze_gcd_segment(
        t=t_d_raw,
        e=e_d_raw,
        i=i_d_raw,
        mass_loading=mass_loading,
        current_density=discharge_current_density,
        potential_difference=delta_v_arg,
        ir_drop=ir_drop_est,
        cell_config=cell_config,
    )

    c_dur = float(charge_stats["duration_s"])
    d_dur = float(discharge_stats["duration_s"])
    coulombic_eff_pct = (d_dur / c_dur * 100.0) if c_dur > 0 else 0.0

    cap_cell_val = discharge_stats["cell_capacitance"]
    if cap_cell_val is None or not np.isfinite(float(cap_cell_val)):
        energy_wh_kg: Optional[float] = None
        power_w_kg: Optional[float] = None
    else:
        energy_wh_kg, power_w_kg = calculate_gcd_energy_power(
            cell_capacitance_fg=float(cap_cell_val),
            effective_potential_v=float(discharge_stats["effective_potential_v"]),
            discharge_duration_s=d_dur,
        )

    discharge_stats["energy_wh_kg"] = energy_wh_kg
    discharge_stats["power_w_kg"] = power_w_kg

    e_c_smooth = _smooth_segment_spline(t_c, e_c, charge_knots_count)
    e_d_smooth = _smooth_segment_spline(t_d_raw, e_d_raw, discharge_knots_count)

    low_v, high_v = min(v_min, v_max), max(v_min, v_max)
    
    # Pin endpoints to start_v / end_v only when the raw segment actually reached within 15 mV
    if len(e_c_smooth) > 0:
        e_c_smooth = np.clip(e_c_smooth, low_v, high_v)

    if len(e_d_smooth) > 0:
        e_d_smooth = np.clip(e_d_smooth, low_v, high_v)

    t_c_out, e_c_out, i_c_out = _resample_segment(t_c, e_c_smooth, i_c, dt_resample)
    t_d_local, e_d_out, i_d_out = _resample_segment(t_d_raw, e_d_smooth, i_d_raw, dt_resample)

    c_end = float(t_c_out[-1]) if len(t_c_out) > 0 else 0.0
    t_d_out = t_d_local + c_end
    if len(t_d_out) > 0 and len(t_c_out) > 0 and np.isclose(t_d_out[0], c_end, atol=1e-9, rtol=0.0):
        t_d_out = t_d_out[1:]
        e_d_out = e_d_out[1:]
        i_d_out = i_d_out[1:]

    df_out = pd.DataFrame(
        {
            "Time (s)": np.concatenate([t_c_out, t_d_out]),
            "Potential (V)": np.concatenate([e_c_out, e_d_out]),
            "Current (A)": np.concatenate([i_c_out, i_d_out]),
            "Segment": ["Charge"] * len(t_c_out) + ["Discharge"] * len(t_d_out),
        }
    )

    if output_csv:
        out_dir = os.path.dirname(output_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        df_out.to_csv(output_csv, index=False)

    summary: Dict[str, object] = {
        "cell_config": config_label,
        "charge": charge_stats,
        "discharge": discharge_stats,
        "coulombic_efficiency_pct": float(coulombic_eff_pct),
        "total_points": int(len(df_out)),
        "cell_capacitance": cap_cell_val,
        "capacitance": discharge_stats["capacitance"],
        "energy_wh_kg": energy_wh_kg,
        "power_w_kg": power_w_kg,
    }
    return df_out, summary


def smooth_and_analyze_gcd(
    charge_file: str,
    discharge_file: str,
    output_csv: Optional[str] = None,
    v_min: float = -0.90,
    v_max: float = 0.0,
    dt_resample: Optional[float] = 0.2,
    charge_knots_count: int = 18,
    discharge_knots_count: int = 25,
    mass_loading: Optional[float] = None,
    charge_current_density: Optional[float] = None,
    discharge_current_density: Optional[float] = None,
    potential_difference: Optional[float] = None,
    time_col: Optional[str] = None,
    potential_col: Optional[str] = None,
    current_col: Optional[str] = None,
    cell_config: Optional[str] = "3-electrode",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Smooth GCD charge/discharge files, export CSV if requested, and return metrics."""
    c_seg = _load_segment(charge_file, v_min, v_max, time_col, potential_col, current_col)
    d_seg = _load_segment(discharge_file, v_min, v_max, time_col, potential_col, current_col)
    return _smooth_and_analyze_from_segments(
        c_seg=c_seg,
        d_seg=d_seg,
        output_csv=output_csv,
        v_min=v_min,
        v_max=v_max,
        dt_resample=dt_resample,
        charge_knots_count=charge_knots_count,
        discharge_knots_count=discharge_knots_count,
        mass_loading=mass_loading,
        charge_current_density=charge_current_density,
        discharge_current_density=discharge_current_density,
        potential_difference=potential_difference,
        cell_config=cell_config,
    )


def smooth_and_analyze_cycle_file(
    cycle_file: str,
    output_csv: Optional[str] = None,
    v_min: float = -0.90,
    v_max: float = 0.0,
    dt_resample: Optional[float] = 0.2,
    charge_knots_count: int = 18,
    discharge_knots_count: int = 25,
    mass_loading: Optional[float] = None,
    current_density: Optional[float] = None,
    potential_difference: Optional[float] = None,
    time_col: Optional[str] = None,
    potential_col: Optional[str] = None,
    current_col: Optional[str] = None,
    cell_config: Optional[str] = "3-electrode",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Smooth and analyze a single per-cycle file (merged 1.csv or direct 1.txt / 1.xlsx)."""
    c_seg, d_seg, ir_drop_est = _load_cycle_segments(
        cycle_file=cycle_file,
        v_min=v_min,
        v_max=v_max,
        time_col=time_col,
        potential_col=potential_col,
        current_col=current_col,
    )
    return _smooth_and_analyze_from_segments(
        c_seg=c_seg,
        d_seg=d_seg,
        output_csv=output_csv,
        v_min=v_min,
        v_max=v_max,
        dt_resample=dt_resample,
        charge_knots_count=charge_knots_count,
        discharge_knots_count=discharge_knots_count,
        mass_loading=mass_loading,
        charge_current_density=current_density,
        discharge_current_density=current_density,
        potential_difference=potential_difference,
        ir_drop_override=ir_drop_est,
        cell_config=cell_config,
    )


def _discover_cycle_files_in_folder(
    folder_path: str,
    valid_exts: set,
    input_mode: str,
) -> List[str]:
    """Discover cycle files in a folder for merged ('1.csv', ...) or direct ('1.txt', '1.xlsx', ...) workflows."""
    candidates: List[str] = []
    for entry in os.listdir(folder_path):
        full_path = os.path.join(folder_path, entry)
        if not os.path.isfile(full_path):
            continue
        ext = os.path.splitext(entry)[1].lower()
        if ext not in valid_exts:
            continue
        low_name = entry.lower()
        if (
            low_name.startswith("smooth_")
            or low_name.endswith("_smooth.csv")
            or low_name.startswith("gcd_batch_summary")
            or low_name.startswith("gcd_rate_capability_summary")
            or low_name.startswith("gcd_output_smoothed_curves")
            or "originpro_gcd_smooth" in low_name
        ):
            continue
        if input_mode == "merged" and ext != ".csv":
            continue
        candidates.append(full_path)

    return sorted(candidates, key=_natural_sort_key)


def _process_folder_cycles(
    folder_path: str,
    folder_label: Optional[str],
    output_dir: Optional[str],
    valid_exts: set,
    cfg: dict,
) -> List[Dict[str, object]]:
    """Process cycle files in one folder/subfolder, supporting multi-cycle files and per-folder skip_first_cycle."""
    input_mode = str(cfg.get("input_mode", "auto")).lower()
    cycle_files = _discover_cycle_files_in_folder(folder_path, valid_exts, input_mode)
    if not cycle_files:
        return []

    skip_first = _should_skip_first_cycle(
        folder_label=folder_label,
        default_skip=bool(cfg.get("skip_first_cycle", False)),
        overrides=cfg.get("skip_first_cycle_by_folder"),
    )
    display_folder = folder_label if folder_label else os.path.basename(folder_path)

    j_val = _parse_folder_current_density(
        folder_label=folder_label,
        overrides=cfg.get("current_density_by_folder"),
    )
    target_out_dir = (
        os.path.join(output_dir, folder_label)
        if (output_dir and folder_label)
        else output_dir
    )

    raw_mass = cfg.get("mass_loading")
    mass_val: Optional[float] = float(raw_mass) if raw_mass is not None else None
    cell_cfg = cfg.get("cell_config", "3-electrode")
    config_label, _ = resolve_cell_config(cell_cfg)

    expanded_cycles: List[Tuple[str, str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]], float]] = []
    for f_path in cycle_files:
        stem = os.path.splitext(os.path.basename(f_path))[0]
        try:
            file_cycles = _load_all_cycle_segments_from_file(
                cycle_file=f_path,
                v_min=float(cfg.get("v_min", -0.90)),
                v_max=float(cfg.get("v_max", 0.0)),
                time_col=cfg.get("time_col"),
                potential_col=cfg.get("potential_col"),
                current_col=cfg.get("current_col"),
            )
        except ValueError as exc:
            print(f"[{display_folder}] [SKIPPED] {exc}")
            continue

        for cyc_sub_idx, (c_seg, d_seg, ir_est) in enumerate(file_cycles, start=1):
            cyc_label = stem if len(file_cycles) == 1 else f"{stem}_cyc{cyc_sub_idx}"
            expanded_cycles.append((cyc_label, f_path, c_seg, d_seg, ir_est))

    if not expanded_cycles:
        return []

    if skip_first:
        if len(expanded_cycles) <= 1:
            print(
                f"[{display_folder}] 'skip_first_cycle' is enabled, but only {len(expanded_cycles)} "
                f"cycle(s) found (<= 1), so keeping '{expanded_cycles[0][0]}'."
            )
        else:
            skipped_label = expanded_cycles[0][0]
            expanded_cycles = expanded_cycles[1:]
            print(f"[{display_folder}] Skipped first cycle: '{skipped_label}'")

    records: List[Dict[str, object]] = []
    for cyc_label, f_path, c_seg, d_seg, ir_est in expanded_cycles:
        out_csv = os.path.join(target_out_dir, f"{cyc_label}_smooth.csv") if target_out_dir else None
        df_s, summary = _smooth_and_analyze_from_segments(
            c_seg=c_seg,
            d_seg=d_seg,
            output_csv=out_csv,
            v_min=float(cfg.get("v_min", -0.90)),
            v_max=float(cfg.get("v_max", 0.0)),
            dt_resample=cfg.get("dt_resample", 0.2),
            charge_knots_count=int(cfg.get("charge_knots_count", 18)),
            discharge_knots_count=int(cfg.get("discharge_knots_count", 25)),
            mass_loading=mass_val,
            charge_current_density=j_val,
            discharge_current_density=j_val,
            potential_difference=cfg.get("potential_difference"),
            ir_drop_override=ir_est,
            cell_config=cell_cfg,
        )
        d_stats = summary["discharge"]  # type: ignore[index]
        records.append(
            {
                "folder": display_folder,
                "cycle": cyc_label,
                "cell_config": config_label,
                "source_file": f_path,
                "output_csv": out_csv,
                "discharge_duration_s": d_stats["duration_s"],  # type: ignore[index]
                "ir_drop_v": d_stats["ir_drop_v"],  # type: ignore[index]
                "cell_capacitance": d_stats["cell_capacitance"],  # type: ignore[index]
                "capacitance": d_stats["capacitance"],  # type: ignore[index]
                "coulombic_efficiency_pct": summary["coulombic_efficiency_pct"],
                "energy_wh_kg": summary["energy_wh_kg"],
                "power_w_kg": summary["power_w_kg"],
                "df_smooth": df_s,
                "summary": summary,
            }
        )
    return records


def get_default_last_cycle_indices(records: Sequence[Dict[str, object]]) -> List[int]:
    """
    Return indices of the final cycle in each folder/current-density group
    (Option A: one representative cycle per rate, preserving natural folder order).
    """
    last_by_folder: Dict[str, int] = {}
    folder_order: List[str] = []
    for idx, rec in enumerate(records):
        fld = str(rec.get("folder") or "root")
        if fld not in last_by_folder:
            folder_order.append(fld)
        last_by_folder[fld] = idx
    return [last_by_folder[fld] for fld in folder_order]


def export_wide_smoothed_curves_csv(
    records: Sequence[Dict[str, object]],
    output_path: str,
    selected_indices: Optional[Sequence[int]] = None,
) -> Optional[str]:
    """
    Export smoothed GCD curves into a single OriginPro-ready wide CSV with paired
    <Label>_Time (s) and <Label>_Potential (V) columns.
    Defaults to Option A (final cycle per folder) when selected_indices is None.
    """
    if not records:
        return None

    indices = (
        get_default_last_cycle_indices(records)
        if selected_indices is None
        else [i for i in selected_indices if 0 <= i < len(records)]
    )
    if not indices:
        return None

    folder_counts: Dict[str, int] = {}
    for i in indices:
        fld = str(records[i].get("folder") or "").strip()
        folder_counts[fld] = folder_counts.get(fld, 0) + 1

    wide_cols: Dict[str, pd.Series] = {}
    used_prefixes: set = set()

    for i in indices:
        rec = records[i]
        df_s = rec.get("df_smooth")
        if not isinstance(df_s, pd.DataFrame) or not {"Time (s)", "Potential (V)"}.issubset(df_s.columns):
            continue

        fld = str(rec.get("folder") or "").strip()
        cyc = str(rec.get("cycle") or "").strip()

        if fld:
            try:
                float(fld)
                rate_label = f"{fld} A g^-1"
            except ValueError:
                rate_label = fld
            prefix = rate_label if folder_counts.get(fld, 1) == 1 else f"{rate_label}_Cyc{cyc}"
        else:
            prefix = f"Cycle_{cyc}" if cyc else f"Curve_{i + 1}"

        base_prefix = prefix
        suffix_n = 2
        while prefix in used_prefixes:
            prefix = f"{base_prefix}_{suffix_n}"
            suffix_n += 1
        used_prefixes.add(prefix)

        wide_cols[f"{prefix}_Time (s)"] = pd.Series(df_s["Time (s)"].to_numpy(dtype=float))
        wide_cols[f"{prefix}_Potential (V)"] = pd.Series(df_s["Potential (V)"].to_numpy(dtype=float))

    if not wide_cols:
        return None

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    pd.DataFrame(wide_cols).to_csv(output_path, index=False)
    return output_path


def _format_mass_metric_for_export(val: object) -> object:
    if val is None:
        return MASS_MISSING_MSG
    fval = float(val)
    return fval if np.isfinite(fval) else MASS_MISSING_MSG


def export_rate_capability_summary_csv(
    records: Sequence[Dict[str, object]],
    output_path: str,
    esr_current_factor: float = 2.0,
) -> Optional[str]:
    """
    Build an OriginPro-ready rate-capability & ESR summary table using one representative
    cycle (the final cycle) per current-density folder:
      - Rate Retention (%) = Cs(J) / Cs(J_min) * 100
      - ESR (Ohm) = IR_drop_V / (esr_current_factor * |I_discharge_A|)
    """
    if not records:
        return None

    rep_indices = get_default_last_cycle_indices(records)
    if not rep_indices:
        return None

    rows: List[Dict[str, object]] = []
    for idx in rep_indices:
        rec = records[idx]
        fld = str(rec.get("folder") or "").strip()
        j_num = _parse_folder_current_density(fld)
        d_stats = rec.get("summary", {}).get("discharge", {})  # type: ignore[union-attr]

        i_used = float(d_stats.get("current_a_used") or 0.0)
        ir_v = float(rec.get("ir_drop_v") or 0.0)
        denom = float(esr_current_factor) * abs(i_used)
        esr_ohm: Optional[float] = (ir_v / denom) if denom > 0.0 else None

        cap_val = rec.get("capacitance")
        cap_float: Optional[float] = (
            float(cap_val)
            if cap_val is not None and np.isfinite(float(cap_val))
            else None
        )

        rows.append(
            {
                "_j_sort": j_num if j_num is not None else float("inf"),
                "_cap_float": cap_float,
                "Folder": fld,
                "Current Density (A/g)": j_num if j_num is not None else fld,
                "Representative Cycle": rec.get("cycle"),
                "Cell Config": rec.get("cell_config", "3-Electrode"),
                "Cell Capacitance (F/g)": _format_mass_metric_for_export(rec.get("cell_capacitance")),
                "Specific Capacitance Cs (F/g)": _format_mass_metric_for_export(cap_val),
                "Rate Retention (%)": None,
                "Discharge Time (s)": rec.get("discharge_duration_s"),
                "IR Drop (V)": ir_v,
                "ESR (Ohm)": round(esr_ohm, 4) if esr_ohm is not None else np.nan,
                "Coulombic Efficiency (%)": rec.get("coulombic_efficiency_pct"),
                "Specific Energy (Wh/kg)": _format_mass_metric_for_export(rec.get("energy_wh_kg")),
                "Specific Power (W/kg)": _format_mass_metric_for_export(rec.get("power_w_kg")),
            }
        )

    rows.sort(key=lambda r: r["_j_sort"])

    baseline_cs: Optional[float] = None
    for r in rows:
        if r["_cap_float"] is not None and r["_cap_float"] > 0.0:
            baseline_cs = r["_cap_float"]
            break

    for r in rows:
        c_f = r.pop("_cap_float")
        r.pop("_j_sort")
        if baseline_cs is None:
            r["Rate Retention (%)"] = MASS_MISSING_MSG
        elif c_f is not None:
            r["Rate Retention (%)"] = round((c_f / baseline_cs) * 100.0, 2)
        else:
            r["Rate Retention (%)"] = MASS_MISSING_MSG

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path


def run_batch_smooth_and_analyze(cfg: dict = CONFIG) -> List[Dict[str, object]]:
    """Batch-discover and process cycle files across subfolders (or a flat folder)."""
    input_dir = cfg.get("input_dir", "")
    if not input_dir or not os.path.isdir(input_dir):
        print("gcd_smoothener_analyzer.py loaded. Set CONFIG['input_dir'] to a valid folder.")
        return []

    raw_exts = cfg.get("extensions", [".csv", ".txt", ".xlsx", ".xls"])
    valid_exts = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in raw_exts}
    output_dir = cfg.get("output_dir")
    abs_out = os.path.abspath(output_dir) if output_dir else None

    _skip_dirs = {"output", "gcd_merged", "gcd_analyzed"}
    subfolders = []
    for d in sorted(os.listdir(input_dir), key=_natural_sort_key):
        sub_full = os.path.join(input_dir, d)
        if not os.path.isdir(sub_full):
            continue
        if d.strip().lower() in _skip_dirs:
            continue
        sub_abs = os.path.abspath(sub_full)
        if abs_out is not None and (abs_out == sub_abs or abs_out.startswith(sub_abs + os.sep)):
            continue
        subfolders.append(d)

    all_records: List[Dict[str, object]] = []
    for sub in subfolders:
        all_records.extend(
            _process_folder_cycles(
                folder_path=os.path.join(input_dir, sub),
                folder_label=sub,
                output_dir=output_dir,
                valid_exts=valid_exts,
                cfg=cfg,
            )
        )

    all_records.extend(
        _process_folder_cycles(
            folder_path=input_dir,
            folder_label=None,
            output_dir=output_dir,
            valid_exts=valid_exts,
            cfg=cfg,
        )
    )

    for rec in all_records:
        f_tag = f"[{rec['folder']}] " if rec["folder"] else ""
        cap_val = rec.get("capacitance")
        c_str = (
            f"{float(cap_val):.4f}"
            if cap_val is not None and np.isfinite(float(cap_val))
            else MASS_MISSING_MSG
        )
        print(
            f"{f_tag}Cycle {rec['cycle']} ({rec.get('cell_config', '3-Electrode')}): "
            f"Cs = {c_str}, "
            f"t_d = {rec['discharge_duration_s']:.2f} s, "
            f"IR drop = {rec['ir_drop_v']:.4f} V, "
            f"CE = {rec['coulombic_efficiency_pct']:.2f}%"
        )

    if all_records and cfg.get("output_dir"):
        summary_df = pd.DataFrame(
            [
                {
                    "Folder": rec["folder"],
                    "Cycle": rec["cycle"],
                    "Cell Config": rec.get("cell_config", "3-Electrode"),
                    "Cell Capacitance (F/g)": _format_mass_metric_for_export(rec.get("cell_capacitance")),
                    "Specific Capacitance Cs (F/g)": _format_mass_metric_for_export(rec.get("capacitance")),
                    "Discharge Time (s)": rec["discharge_duration_s"],
                    "IR Drop (V)": rec["ir_drop_v"],
                    "Coulombic Efficiency (%)": rec["coulombic_efficiency_pct"],
                    "Specific Energy (Wh/kg)": _format_mass_metric_for_export(rec.get("energy_wh_kg")),
                    "Specific Power (W/kg)": _format_mass_metric_for_export(rec.get("power_w_kg")),
                    "Source File": rec["source_file"],
                    "Output CSV": rec["output_csv"],
                }
                for rec in all_records
            ]
        )
        os.makedirs(cfg["output_dir"], exist_ok=True)
        summary_path = os.path.join(cfg["output_dir"], "gcd_batch_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"Batch summary saved to: {summary_path}")

        wide_path = os.path.join(cfg["output_dir"], "GCD_Output_Smoothed_Curves.csv")
        saved_wide = export_wide_smoothed_curves_csv(all_records, wide_path, selected_indices=None)
        if saved_wide:
            print(f"OriginPro wide smoothed curves saved to: {saved_wide}")

        rate_path = os.path.join(cfg["output_dir"], "gcd_rate_capability_summary.csv")
        saved_rate = export_rate_capability_summary_csv(all_records, rate_path)
        if saved_rate:
            print(f"Rate-capability & ESR summary saved to: {saved_rate}")

    viewer_mode = cfg.get("viewer_mode")
    if viewer_mode and cfg.get("output_dir"):
        try:
            from gcd_smooth_viewer import launch_smooth_viewer

            launch_smooth_viewer(cfg["output_dir"])
        except Exception as exc:
            print(f"Smooth viewer skipped: {exc}")

    return all_records


if __name__ == "__main__":
    run_batch_smooth_and_analyze(CONFIG)