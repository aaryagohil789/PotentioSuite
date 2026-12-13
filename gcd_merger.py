from __future__ import annotations

import csv
import difflib
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from gcd_smoothener_analyzer import (
    _extract_raw_t_e_i,
    _filter_segment_potential_window,
    _infer_block_role,
    _load_segment,
    _resolve_file_path,
    _split_repeated_header_blocks,
)

# ==============================================================================
# SINGLE-SPOT CONFIGURATION (edit paths & parameters here only)
# ==============================================================================
CONFIG = {
    "input_dir": r"/path/to/GCD",
    "output_dir": r"/path/to/GCD/output/GCD_merged",
    "extensions": [".xlsx", ".xls", ".csv", ".txt"],
    "v_min": -0.90,
    "v_max": 0.0,
    "time_col": None,
    "potential_col": None,
    "current_col": None,
    "drop_duplicate_junction": True,
    "viewer_mode": None,  # None | "single" | "compare"
}


def _normalize_text(name: object) -> str:
    """Normalize filenames or column headers for alias and fuzzy matching."""
    s = str(name).strip().lower()
    s = re.sub(r"[\(\)\[\]\{\}\.\-_/]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _natural_sort_key(path: str) -> List[Tuple[int, object]]:
    """Sort paths or folder names naturally without mixing float and str comparisons."""
    name = os.path.basename(path).strip().lower()
    parts: List[Tuple[int, object]] = []
    for tok in re.split(r"(\d+(?:\.\d+)?)", name):
        if not tok:
            continue
        try:
            parts.append((0, float(tok)))
        except ValueError:
            parts.append((1, tok))
    return parts


def _resolve_file_path_local(file_path: str) -> str:
    """Resolve file path across exact match, alternate extensions, or fuzzy stem match."""
    if os.path.isfile(file_path):
        return file_path

    parent_dir = os.path.dirname(file_path) or "."
    base_name = os.path.basename(file_path)
    stem, ext = os.path.splitext(base_name)
    supported_exts = [".xlsx", ".xls", ".csv", ".txt"]

    if os.path.isdir(parent_dir):
        ext_candidates: List[str] = []
        if ext and ext.lower() in supported_exts:
            ext_candidates.append(ext.lower())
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
            norm_target_stem = _normalize_text(stem)
            stems_norm = [_normalize_text(os.path.splitext(f)[0]) for f in entries]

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
        f"Could not locate data file '{file_path}' in '{parent_dir}'."
    )


def _read_tabular_file(file_path: str) -> pd.DataFrame:
    """Load tabular data from .xlsx/.xls, .csv, or .txt (including header-prefixed files)."""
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
            sep = None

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
        nc = _normalize_text(c)
        if nc and nc not in norm_to_col:
            norm_to_col[nc] = c

    if explicit_col is not None:
        if explicit_col in df.columns:
            return explicit_col
        n_exp = _normalize_text(explicit_col)
        if n_exp in norm_to_col:
            return norm_to_col[n_exp]
        fuzzy_exp = difflib.get_close_matches(n_exp, list(norm_to_col.keys()), n=1, cutoff=0.6)
        if fuzzy_exp:
            return norm_to_col[fuzzy_exp[0]]
        raise ValueError(
            f"Specified {label} column '{explicit_col}' not found. Available columns: {cols}"
        )

    for alias in exact_or_aliases:
        n_alias = _normalize_text(alias)
        if n_alias in norm_to_col:
            return norm_to_col[n_alias]

    for n_col, orig_col in norm_to_col.items():
        tokens = set(n_col.split())
        if any(kw in tokens or kw in n_col for kw in keywords):
            return orig_col

    candidate_keys = list(norm_to_col.keys())
    for alias in exact_or_aliases:
        matches = difflib.get_close_matches(
            _normalize_text(alias), candidate_keys, n=1, cutoff=0.65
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


def _normalize_current_to_amperes(i_arr: np.ndarray, col_name: str) -> np.ndarray:
    """Scale obvious current unit prefixes in column names to Amperes (A)."""
    n_col = _normalize_text(col_name)
    tokens = set(n_col.split())
    if "ma" in tokens or "milliamp" in n_col or "milliampere" in n_col:
        return i_arr * 1e-3
    if "ua" in tokens or "microamp" in n_col or "microampere" in n_col:
        return i_arr * 1e-6
    if "na" in tokens or "nanoamp" in n_col or "nanoampere" in n_col:
        return i_arr * 1e-9
    return i_arr


def _load_segment_local(
    file_path: str,
    v_min: float,
    v_max: float,
    time_col: Optional[str] = None,
    potential_col: Optional[str] = None,
    current_col: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one GCD segment (.xlsx, .xls, .csv, .txt), filter to [v_min, v_max], and zero time."""
    resolved_path = _resolve_file_path_local(file_path)
    df = _read_tabular_file(resolved_path)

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
    i_col = _resolve_column(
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

    t_raw = pd.to_numeric(df[t_col], errors="coerce").to_numpy(dtype=float)
    e_raw = pd.to_numeric(df[v_col], errors="coerce").to_numpy(dtype=float)
    i_raw = pd.to_numeric(df[i_col], errors="coerce").to_numpy(dtype=float)
    i_raw = _normalize_current_to_amperes(i_raw, i_col)

    valid = np.isfinite(t_raw) & np.isfinite(e_raw) & np.isfinite(i_raw)
    t_raw, e_raw, i_raw = t_raw[valid], e_raw[valid], i_raw[valid]
    if len(t_raw) == 0:
        raise ValueError(f"No valid numeric rows found in '{resolved_path}'.")

    if len(t_raw) > 1 and np.any(np.diff(t_raw) < 0):
        order = np.argsort(t_raw, kind="mergesort")
        t_raw, e_raw, i_raw = t_raw[order], e_raw[order], i_raw[order]

    low_v, high_v = min(v_min, v_max), max(v_min, v_max)
    mask = (e_raw >= low_v) & (e_raw <= high_v)
    if not np.any(mask):
        raise ValueError(
            f"No points in '{resolved_path}' lie within [{low_v}, {high_v}] V. "
            f"Observed potential range: [{np.min(e_raw):.4f}, {np.max(e_raw):.4f}] V."
        )

    t_seg = t_raw[mask]
    e_seg = e_raw[mask]
    i_seg = i_raw[mask]
    t_seg = t_seg - t_seg[0]
    return t_seg, e_seg, i_seg


def _classify_segment_role(file_path: str) -> Optional[str]:
    """Classify a file as 'charge' or 'discharge' from its filename."""
    norm_stem = _normalize_text(os.path.splitext(os.path.basename(file_path))[0])
    tokens = set(norm_stem.split())
    if tokens & {"discharge", "dchg", "dis", "discharging"} or "discharg" in norm_stem:
        return "discharge"
    if tokens & {"charge", "chg", "charging"} or re.search(r"\bcharg", norm_stem):
        return "charge"
    return None


def _extract_cycle_index(filename: str) -> Optional[int]:
    """Extract cycle number from filenames like 'Charge 1.xlsx' or 'discharge_2.csv'."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    cleaned = re.sub(
        r"\b(charge|chg|charging|discharge|dchg|dis|discharging|cycle|cyc)\b",
        " ",
        stem,
        flags=re.IGNORECASE,
    )
    matches = re.findall(r"\d+", cleaned)
    if matches:
        return int(matches[-1])
    fallback = re.findall(r"\d+", stem)
    return int(fallback[-1]) if fallback else None


def pair_charge_discharge_files(
    charge_files: List[str],
    discharge_files: List[str],
) -> List[Tuple[Optional[int], str, str]]:
    """Pair charge and discharge files by matching cycle index (1 with 1, 2 with 2, etc.)."""
    charge_by_idx: Dict[int, str] = {}
    unindexed_c: List[str] = []
    for f in sorted(charge_files, key=_natural_sort_key):
        idx = _extract_cycle_index(f)
        if idx is not None and idx not in charge_by_idx:
            charge_by_idx[idx] = f
        else:
            unindexed_c.append(f)

    discharge_by_idx: Dict[int, str] = {}
    unindexed_d: List[str] = []
    for f in sorted(discharge_files, key=_natural_sort_key):
        idx = _extract_cycle_index(f)
        if idx is not None and idx not in discharge_by_idx:
            discharge_by_idx[idx] = f
        else:
            unindexed_d.append(f)

    paired: List[Tuple[Optional[int], str, str]] = []
    common_indices = sorted(set(charge_by_idx.keys()) & set(discharge_by_idx.keys()))
    for idx in common_indices:
        paired.append((idx, charge_by_idx[idx], discharge_by_idx[idx]))

    unmatched_c = [f for idx, f in charge_by_idx.items() if idx not in discharge_by_idx] + unindexed_c
    unmatched_d = [f for idx, f in discharge_by_idx.items() if idx not in charge_by_idx] + unindexed_d

    if unmatched_c or unmatched_d:
        for c_file, d_file in zip(unmatched_c, unmatched_d):
            paired.append((None, c_file, d_file))

    return paired


def _build_merged_dataframe(
    t_c: np.ndarray,
    e_c: np.ndarray,
    i_c: Optional[np.ndarray],
    t_d_raw: np.ndarray,
    e_d_raw: np.ndarray,
    i_d_raw: Optional[np.ndarray],
    charge_source: str,
    discharge_source: str,
    output_path: Optional[str] = None,
    drop_duplicate_junction: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """Assemble a standardized merged cycle DataFrame from charge and discharge arrays."""
    i_c_arr = i_c if i_c is not None else np.full(len(t_c), np.nan, dtype=float)
    i_d_arr = i_d_raw if i_d_raw is not None else np.full(len(t_d_raw), np.nan, dtype=float)

    charge_end_t = float(t_c[-1]) if len(t_c) > 0 else 0.0
    t_d = t_d_raw + charge_end_t
    e_d = e_d_raw.copy()
    i_d = i_d_arr.copy()

    if (
        drop_duplicate_junction
        and len(t_c) > 0
        and len(t_d) > 0
        and np.isclose(t_d[0], t_c[-1], atol=1e-9, rtol=0.0)
    ):
        t_d = t_d[1:]
        e_d = e_d[1:]
        i_d = i_d[1:]

    df_merged = pd.DataFrame(
        {
            "Time (s)": np.concatenate([t_c, t_d]),
            "Potential (V)": np.concatenate([e_c, e_d]),
            "Current (A)": np.concatenate([i_c_arr, i_d]),
            "Segment": ["Charge"] * len(t_c) + ["Discharge"] * len(t_d),
        }
    )

    ir_drop_est = abs(float(e_c[-1] - e_d_raw[0])) if (len(e_c) and len(e_d_raw)) else 0.0
    merge_info = {
        "charge_source": charge_source,
        "discharge_source": discharge_source,
        "charge_points": int(len(t_c)),
        "discharge_points": int(len(t_d)),
        "charge_duration_s": float(t_c[-1] - t_c[0]) if len(t_c) >= 2 else 0.0,
        "discharge_duration_s": float(t_d_raw[-1] - t_d_raw[0]) if len(t_d_raw) >= 2 else 0.0,
        "total_duration_s": float(df_merged["Time (s)"].iloc[-1] - df_merged["Time (s)"].iloc[0])
        if len(df_merged) >= 2
        else 0.0,
        "ir_drop_v": ir_drop_est,
    }

    if output_path:
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        ext = os.path.splitext(output_path)[1].lower()
        if ext in {".xlsx", ".xls"}:
            df_merged.to_excel(output_path, index=False)
        else:
            df_merged.to_csv(output_path, index=False)

    return df_merged, merge_info


def merge_charge_discharge_pair(
    charge_file: str,
    discharge_file: str,
    output_path: Optional[str] = None,
    v_min: float = -0.90,
    v_max: float = 0.0,
    time_col: Optional[str] = None,
    potential_col: Optional[str] = None,
    current_col: Optional[str] = None,
    drop_duplicate_junction: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """Merge a single charge + discharge file pair into one continuous cycle DataFrame."""
    resolve_fn = _resolve_file_path if callable(_resolve_file_path) else _resolve_file_path_local
    load_fn = _load_segment if callable(_load_segment) else _load_segment_local

    resolved_c = resolve_fn(charge_file)
    resolved_d = resolve_fn(discharge_file)

    t_c, e_c, i_c = load_fn(
        resolved_c,
        v_min=v_min,
        v_max=v_max,
        time_col=time_col,
        potential_col=potential_col,
        current_col=current_col,
    )
    t_d_raw, e_d_raw, i_d_raw = load_fn(
        resolved_d,
        v_min=v_min,
        v_max=v_max,
        time_col=time_col,
        potential_col=potential_col,
        current_col=current_col,
    )

    return _build_merged_dataframe(
        t_c=t_c,
        e_c=e_c,
        i_c=i_c,
        t_d_raw=t_d_raw,
        e_d_raw=e_d_raw,
        i_d_raw=i_d_raw,
        charge_source=resolved_c,
        discharge_source=resolved_d,
        output_path=output_path,
        drop_duplicate_junction=drop_duplicate_junction,
    )


def _extract_repeated_header_cycles(
    file_path: str,
    v_min: float,
    v_max: float,
    time_col: Optional[str],
    potential_col: Optional[str],
    current_col: Optional[str],
) -> List[Tuple[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]]:
    """
    Split a repeated-header multi-block file (e.g., 1.txt with stacked charge + discharge blocks)
    into sequential (c_seg, d_seg) pairs.
    """
    blocks = _split_repeated_header_blocks(file_path)
    if len(blocks) < 2:
        return []

    parsed_blocks: List[Tuple[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]] = []
    for b_idx, blk in enumerate(blocks):
        t_b, e_b, i_b = _extract_raw_t_e_i(
            blk,
            source_label=f"{file_path} [Block {b_idx + 1}]",
            time_col=time_col,
            potential_col=potential_col,
            current_col=current_col,
        )
        role = _infer_block_role(e_b, i_b, block_idx=b_idx, total_blocks=len(blocks))
        parsed_blocks.append((role, (t_b, e_b, i_b)))

    pairs: List[Tuple[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]] = []
    idx = 0
    while idx < len(parsed_blocks):
        role_a, seg_a = parsed_blocks[idx]
        if role_a == "charge" and idx + 1 < len(parsed_blocks) and parsed_blocks[idx + 1][0] == "discharge":
            _, seg_b = parsed_blocks[idx + 1]
            c_num = len(pairs) + 1
            c_seg = _filter_segment_potential_window(seg_a, v_min, v_max, f"{file_path} [Cycle {c_num} Charge]")
            d_seg = _filter_segment_potential_window(seg_b, v_min, v_max, f"{file_path} [Cycle {c_num} Discharge]")
            pairs.append((c_seg, d_seg))
            idx += 2
        else:
            idx += 1

    return pairs


def _merge_single_folder(
    folder_path: str,
    output_dir: Optional[str],
    valid_exts: set,
    v_min: float,
    v_max: float,
    time_col: Optional[str],
    potential_col: Optional[str],
    current_col: Optional[str],
    drop_duplicate_junction: bool,
    current_density_label: Optional[str] = None,
) -> List[Tuple[Optional[str], int, pd.DataFrame, dict]]:
    """
    Pair and merge charge/discharge files inside a single folder into 1.csv, 2.csv, ...
    Supports both separate Charge/Discharge files and combined repeated-header files (e.g. 1.txt, 2.txt).
    """
    charge_files: List[str] = []
    discharge_files: List[str] = []
    unclassified_files: List[str] = []

    for entry in sorted(os.listdir(folder_path), key=_natural_sort_key):
        full_path = os.path.join(folder_path, entry)
        if not os.path.isfile(full_path):
            continue
        if os.path.splitext(entry)[1].lower() not in valid_exts:
            continue
        low_name = entry.lower()
        if (
            low_name.endswith("_smooth.csv")
            or low_name.startswith("gcd_batch_summary")
            or low_name.startswith("gcd_rate_capability_summary")
            or low_name.startswith("gcd_output_smoothed_curves")
        ):
            continue

        role = _classify_segment_role(full_path)
        if role == "charge":
            charge_files.append(full_path)
        elif role == "discharge":
            discharge_files.append(full_path)
        else:
            unclassified_files.append(full_path)

    results: List[Tuple[Optional[str], int, pd.DataFrame, dict]] = []
    target_out_dir = (
        os.path.join(output_dir, current_density_label)
        if (output_dir and current_density_label)
        else output_dir
    )

    seq_idx = 0

    # 1. Pair explicit Charge / Discharge files when present
    pairs = pair_charge_discharge_files(charge_files, discharge_files)
    for cycle_idx, c_path, d_path in pairs:
        seq_idx += 1
        out_file = os.path.join(target_out_dir, f"{seq_idx}.csv") if target_out_dir else None
        df_m, info = merge_charge_discharge_pair(
            charge_file=c_path,
            discharge_file=d_path,
            output_path=out_file,
            v_min=v_min,
            v_max=v_max,
            time_col=time_col,
            potential_col=potential_col,
            current_col=current_col,
            drop_duplicate_junction=drop_duplicate_junction,
        )
        info["current_density"] = current_density_label
        info["raw_cycle_index"] = cycle_idx
        info["output_cycle_index"] = seq_idx
        results.append((current_density_label, seq_idx, df_m, info))

    # 2. Fallback for numeric / repeated-header files (e.g., 1.txt, 2.txt, 3.txt)
    folder_tag = f"[{current_density_label}] " if current_density_label else ""
    for f_path in unclassified_files:
        try:
            stacked_cycles = _extract_repeated_header_cycles(
                file_path=f_path,
                v_min=v_min,
                v_max=v_max,
                time_col=time_col,
                potential_col=potential_col,
                current_col=current_col,
            )
        except ValueError as exc:
            print(f"{folder_tag}[SKIPPED] {exc}")
            continue

        if not stacked_cycles:
            print(
                f"{folder_tag}[SKIPPED] '{os.path.basename(f_path)}' has no 'charge'/'discharge' "
                f"in its filename and fewer than 2 repeated header blocks (e.g. single-segment time-cutoff run)."
            )
            continue

        raw_cyc_idx = _extract_cycle_index(f_path)
        for sub_idx, (c_seg, d_seg) in enumerate(stacked_cycles, start=1):
            seq_idx += 1
            out_file = os.path.join(target_out_dir, f"{seq_idx}.csv") if target_out_dir else None
            src_tag = f"{f_path}#block{sub_idx}" if len(stacked_cycles) > 1 else f_path
            df_m, info = _build_merged_dataframe(
                t_c=c_seg[0],
                e_c=c_seg[1],
                i_c=c_seg[2],
                t_d_raw=d_seg[0],
                e_d_raw=d_seg[1],
                i_d_raw=d_seg[2],
                charge_source=src_tag,
                discharge_source=src_tag,
                output_path=out_file,
                drop_duplicate_junction=drop_duplicate_junction,
            )
            info["current_density"] = current_density_label
            info["raw_cycle_index"] = raw_cyc_idx if len(stacked_cycles) == 1 else sub_idx
            info["output_cycle_index"] = seq_idx
            results.append((current_density_label, seq_idx, df_m, info))

    return results


def merge_gcd_batch(
    input_dir: str,
    output_dir: Optional[str] = None,
    extensions: Sequence[str] = (".xlsx", ".xls", ".csv", ".txt"),
    v_min: float = -0.90,
    v_max: float = 0.0,
    time_col: Optional[str] = None,
    potential_col: Optional[str] = None,
    current_col: Optional[str] = None,
    drop_duplicate_junction: bool = True,
) -> List[Tuple[Optional[str], int, pd.DataFrame, dict]]:
    """
    Batch-merge charge/discharge files across GCD/<current_density>/ subfolders
    (or directly inside input_dir if no subfolders contain pairs).
    """
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input folder not found: '{input_dir}'")

    valid_exts = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}
    abs_out = os.path.abspath(output_dir) if output_dir else None

    _skip_dirs = {"output", "gcd_merged", "gcd_analyzed"}
    subfolders = []
    for entry in sorted(os.listdir(input_dir), key=_natural_sort_key):
        sub_full = os.path.join(input_dir, entry)
        if not os.path.isdir(sub_full):
            continue
        if entry.strip().lower() in _skip_dirs:
            continue
        sub_abs = os.path.abspath(sub_full)
        if abs_out is not None and (abs_out == sub_abs or abs_out.startswith(sub_abs + os.sep)):
            continue
        subfolders.append(entry)

    all_results: List[Tuple[Optional[str], int, pd.DataFrame, dict]] = []

    for sub in subfolders:
        sub_path = os.path.join(input_dir, sub)
        all_results.extend(
            _merge_single_folder(
                folder_path=sub_path,
                output_dir=output_dir,
                valid_exts=valid_exts,
                v_min=v_min,
                v_max=v_max,
                time_col=time_col,
                potential_col=potential_col,
                current_col=current_col,
                drop_duplicate_junction=drop_duplicate_junction,
                current_density_label=sub,
            )
        )

    all_results.extend(
        _merge_single_folder(
            folder_path=input_dir,
            output_dir=output_dir,
            valid_exts=valid_exts,
            v_min=v_min,
            v_max=v_max,
            time_col=time_col,
            potential_col=potential_col,
            current_col=current_col,
            drop_duplicate_junction=drop_duplicate_junction,
            current_density_label=None,
        )
    )

    return all_results


def run_from_config(cfg: dict = CONFIG):
    """Run batch GCD merging from the single CONFIG dictionary at the top."""
    input_dir = cfg.get("input_dir", "")
    if not input_dir or not os.path.isdir(input_dir):
        print("gcd_merger.py loaded successfully. Set CONFIG['input_dir'] to your GCD root folder.")
        return []

    merged_batch = merge_gcd_batch(
        input_dir=input_dir,
        output_dir=cfg.get("output_dir"),
        extensions=cfg.get("extensions", (".xlsx", ".xls", ".csv", ".txt")),
        v_min=float(cfg.get("v_min", -0.90)),
        v_max=float(cfg.get("v_max", 0.0)),
        time_col=cfg.get("time_col"),
        potential_col=cfg.get("potential_col"),
        current_col=cfg.get("current_col"),
        drop_duplicate_junction=bool(cfg.get("drop_duplicate_junction", True)),
    )

    if not merged_batch:
        print(f"No matching charge/discharge pairs found under '{input_dir}'.")
        return []

    for j_label, cyc_idx, _, meta in merged_batch:
        prefix = f"[{j_label}] " if j_label else ""
        print(
            f"{prefix}Cycle {cyc_idx} -> {cyc_idx}.csv: {meta['total_duration_s']:.2f} s, "
            f"IR drop = {meta['ir_drop_v']:.4f} V"
        )

    viewer_mode = cfg.get("viewer_mode")
    if viewer_mode and cfg.get("output_dir"):
        try:
            from gcd_merger_viewer import launch_merger_viewer
            launch_merger_viewer(cfg["output_dir"])
        except Exception as exc:
            print(f"Viewer skipped: {exc}")

    return merged_batch


if __name__ == "__main__":
    run_from_config(CONFIG)