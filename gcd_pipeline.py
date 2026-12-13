from __future__ import annotations

import os
from typing import Any, Dict

from gcd_merger import CONFIG as MERGER_DEFAULT_CONFIG
from gcd_merger import run_from_config as run_merger
from gcd_smoothener_analyzer import CONFIG as ANALYZER_DEFAULT_CONFIG
from gcd_smoothener_analyzer import run_batch_smooth_and_analyze


BASE_ROOT = r"/path/to/GCD"

PIPELINE_CONFIG: Dict[str, Any] = {
    # "merge_and_analyze" | "analyze_only" | "merge_only"
    "pipeline_mode": "merge_and_analyze",

    # Export toggles
    "save_merged": True,
    "save_analyzed": True,

    # Paths
    "raw_gcd_dir": BASE_ROOT,
    "merged_dir": os.path.join(BASE_ROOT, "output", "GCD_merged"),
    "analyzed_dir": os.path.join(BASE_ROOT, "output", "GCD_analyzed"),

    # Viewers: None | "single" | "compare"
    "merger_viewer_mode": None,
    "smooth_viewer_mode": None,

    # Shared electrochemical & file settings
    "extensions": [".xlsx", ".xls", ".csv", ".txt"],
    "v_min": -0.90,
    "v_max": 0.0,
    "time_col": None,
    "potential_col": None,
    "current_col": None,

    # Merger-specific settings
    "drop_duplicate_junction": True,

    # Smoothener & analyzer settings
    "input_mode": "auto",  # "auto" | "merged" | "direct"
    "dt_resample": 0.2,
    "charge_knots_count": 18,
    "discharge_knots_count": 25,
    "mass_loading": None,
    "cell_config": "3-electrode",  # "3-electrode" | "2-electrode"
    "potential_difference": None,
    "skip_first_cycle": False,
    "skip_first_cycle_by_folder": {},  # e.g., {"0.5": True, "20": False}
    "current_density_by_folder": {},  # optional override e.g., {"0.5": 0.5}
}


def run_gcd_pipeline(cfg: Dict[str, Any] = PIPELINE_CONFIG) -> Dict[str, Any]:
    mode = str(cfg.get("pipeline_mode", "merge_and_analyze")).strip().lower()
    save_merged = bool(cfg.get("save_merged", True))
    save_analyzed = bool(cfg.get("save_analyzed", True))
    results: Dict[str, Any] = {"merged": None, "analyzed": None}

    if mode not in {"merge_and_analyze", "analyze_only", "merge_only"}:
        raise ValueError(
            f"Invalid pipeline_mode '{mode}'. Choose from: 'merge_and_analyze', 'analyze_only', 'merge_only'."
        )

    # Step 1: Merger (when requested)
    if mode in {"merge_and_analyze", "merge_only"}:
        merger_cfg = dict(MERGER_DEFAULT_CONFIG)
        merger_cfg.update(
            {
                "input_dir": cfg["raw_gcd_dir"],
                "output_dir": cfg["merged_dir"] if save_merged else None,
                "extensions": cfg["extensions"],
                "v_min": cfg["v_min"],
                "v_max": cfg["v_max"],
                "time_col": cfg["time_col"],
                "potential_col": cfg["potential_col"],
                "current_col": cfg["current_col"],
                "drop_duplicate_junction": cfg["drop_duplicate_junction"],
                "viewer_mode": cfg.get("merger_viewer_mode"),
            }
        )
        results["merged"] = run_merger(merger_cfg)

    # Step 2: Smoothener & Analyzer (when requested)
    if mode in {"merge_and_analyze", "analyze_only"}:
        if mode == "merge_and_analyze" and not save_merged:
            # In-memory smoothing when merged CSVs were not written to disk
            from gcd_smoothener_analyzer import (
                _extract_raw_t_e_i,
                _filter_segment_potential_window,
                _parse_folder_current_density,
                _should_skip_first_cycle,
                _smooth_and_analyze_from_segments,
                export_rate_capability_summary_csv,
                export_wide_smoothed_curves_csv,
                resolve_cell_config,
            )
            import pandas as pd

            merged_items = results.get("merged") or []
            grouped: Dict[str, list] = {}
            folder_order: list = []
            for j_label, cyc_idx, df_m, meta in merged_items:
                key = str(j_label or "")
                if key not in grouped:
                    grouped[key] = []
                    folder_order.append(key)
                grouped[key].append((cyc_idx, df_m, meta))

            all_records = []
            out_dir = cfg["analyzed_dir"] if save_analyzed else None
            cell_cfg = cfg.get("cell_config", "3-electrode")
            config_label, _ = resolve_cell_config(cell_cfg)

            for fld in folder_order:
                items = grouped[fld]
                skip_first = _should_skip_first_cycle(
                    folder_label=fld or None,
                    default_skip=bool(cfg.get("skip_first_cycle", False)),
                    overrides=cfg.get("skip_first_cycle_by_folder"),
                )
                if skip_first and len(items) > 1:
                    items = items[1:]

                j_val = _parse_folder_current_density(
                    folder_label=fld or None,
                    overrides=cfg.get("current_density_by_folder"),
                )
                target_out = os.path.join(out_dir, fld) if (out_dir and fld) else out_dir

                for cyc_idx, df_m, _meta in items:
                    seg_col = next(
                        (c for c in df_m.columns if str(c).strip().lower() in {"segment", "seg", "step", "mode", "phase"}),
                        None,
                    )
                    if seg_col is None:
                        continue
                    seg_s = df_m[seg_col].astype(str).str.strip().str.lower()
                    c_df = df_m[seg_s.str.startswith("charg") | (seg_s == "c")]
                    d_df = df_m[seg_s.str.startswith("dis") | (seg_s == "d")]
                    if len(c_df) == 0 or len(d_df) == 0:
                        continue

                    c_raw = _extract_raw_t_e_i(c_df, f"Cycle {cyc_idx} [Charge]", cfg["time_col"], cfg["potential_col"], cfg["current_col"])
                    d_raw = _extract_raw_t_e_i(d_df, f"Cycle {cyc_idx} [Discharge]", cfg["time_col"], cfg["potential_col"], cfg["current_col"])
                    ir_est = abs(float(c_raw[1][-1] - d_raw[1][0])) if (len(c_raw[1]) and len(d_raw[1])) else 0.0
                    c_seg = _filter_segment_potential_window(c_raw, cfg["v_min"], cfg["v_max"], f"Cycle {cyc_idx} [Charge]")
                    d_seg = _filter_segment_potential_window(d_raw, cfg["v_min"], cfg["v_max"], f"Cycle {cyc_idx} [Discharge]")

                    out_csv = os.path.join(target_out, f"{cyc_idx}_smooth.csv") if target_out else None
                    df_s, summary = _smooth_and_analyze_from_segments(
                        c_seg=c_seg,
                        d_seg=d_seg,
                        output_csv=out_csv,
                        v_min=cfg["v_min"],
                        v_max=cfg["v_max"],
                        dt_resample=cfg.get("dt_resample", 0.2),
                        charge_knots_count=cfg.get("charge_knots_count", 18),
                        discharge_knots_count=cfg.get("discharge_knots_count", 25),
                        mass_loading=cfg.get("mass_loading"),
                        charge_current_density=j_val,
                        discharge_current_density=j_val,
                        potential_difference=cfg.get("potential_difference"),
                        ir_drop_override=ir_est,
                        cell_config=cell_cfg,
                    )
                    d_stats = summary["discharge"]
                    all_records.append(
                        {
                            "folder": fld if fld else os.path.basename(cfg["raw_gcd_dir"]),
                            "cycle": str(cyc_idx),
                            "cell_config": config_label,
                            "source_file": f"in-memory:{fld}/{cyc_idx}",
                            "output_csv": out_csv,
                            "discharge_duration_s": d_stats["duration_s"],
                            "ir_drop_v": d_stats["ir_drop_v"],
                            "cell_capacitance": d_stats["cell_capacitance"],
                            "capacitance": d_stats["capacitance"],
                            "coulombic_efficiency_pct": summary["coulombic_efficiency_pct"],
                            "energy_wh_kg": summary["energy_wh_kg"],
                            "power_w_kg": summary["power_w_kg"],
                            "df_smooth": df_s,
                            "summary": summary,
                        }
                    )

            if all_records and out_dir:
                os.makedirs(out_dir, exist_ok=True)
                pd.DataFrame(
                    [
                        {
                            "Folder": r["folder"],
                            "Cycle": r["cycle"],
                            "Cell Config": r["cell_config"],
                            "Cell Capacitance (F/g)": r["cell_capacitance"],
                            "Specific Capacitance Cs (F/g)": r["capacitance"],
                            "Discharge Time (s)": r["discharge_duration_s"],
                            "IR Drop (V)": r["ir_drop_v"],
                            "Coulombic Efficiency (%)": r["coulombic_efficiency_pct"],
                            "Specific Energy (Wh/kg)": r["energy_wh_kg"],
                            "Specific Power (W/kg)": r["power_w_kg"],
                            "Source File": r["source_file"],
                            "Output CSV": r["output_csv"],
                        }
                        for r in all_records
                    ]
                ).to_csv(os.path.join(out_dir, "gcd_batch_summary.csv"), index=False)
                export_wide_smoothed_curves_csv(
                    all_records,
                    os.path.join(out_dir, "GCD_Output_Smoothed_Curves.csv"),
                    selected_indices=None,
                )
                export_rate_capability_summary_csv(
                    all_records,
                    os.path.join(out_dir, "gcd_rate_capability_summary.csv"),
                )

            results["analyzed"] = all_records
        else:
            smooth_input_dir = (
                cfg["merged_dir"] if mode == "merge_and_analyze" else cfg["raw_gcd_dir"]
            )
            smooth_input_mode = (
                "merged" if mode == "merge_and_analyze" else cfg.get("input_mode", "auto")
            )

            analyzer_cfg = dict(ANALYZER_DEFAULT_CONFIG)
            analyzer_cfg.update(
                {
                    "input_mode": smooth_input_mode,
                    "input_dir": smooth_input_dir,
                    "output_dir": cfg["analyzed_dir"] if save_analyzed else None,
                    "extensions": cfg["extensions"],
                    "skip_first_cycle": cfg.get("skip_first_cycle", False),
                    "skip_first_cycle_by_folder": cfg.get("skip_first_cycle_by_folder", {}),
                    "current_density_by_folder": cfg.get("current_density_by_folder", {}),
                    "v_min": cfg["v_min"],
                    "v_max": cfg["v_max"],
                    "dt_resample": cfg.get("dt_resample", 0.2),
                    "charge_knots_count": cfg.get("charge_knots_count", 18),
                    "discharge_knots_count": cfg.get("discharge_knots_count", 25),
                    "mass_loading": cfg.get("mass_loading"),
                    "cell_config": cfg.get("cell_config", "3-electrode"),
                    "potential_difference": cfg.get("potential_difference"),
                    "time_col": cfg["time_col"],
                    "potential_col": cfg["potential_col"],
                    "current_col": cfg["current_col"],
                }
            )
            results["analyzed"] = run_batch_smooth_and_analyze(analyzer_cfg)

        smooth_viewer_mode = cfg.get("smooth_viewer_mode")
        if smooth_viewer_mode and cfg.get("analyzed_dir") and save_analyzed:
            try:
                from gcd_smooth_viewer import launch_smooth_viewer
                launch_smooth_viewer(cfg["analyzed_dir"])
            except Exception as exc:
                print(f"Smooth viewer skipped: {exc}")

    return results


if __name__ == "__main__":
    run_gcd_pipeline(PIPELINE_CONFIG)