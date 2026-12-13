<img width="1008" height="702" alt="image" src="https://github.com/user-attachments/assets/3936caea-9687-4bd5-8090-b7d32db81ecf" />


# PotentioSuite

A desktop Python application (`tkinter` + `matplotlib` + `scipy`) for automated processing, smoothing, capacitance/energy/power analysis, and Dunn's deconvolution of **Cyclic Voltammetry (CV)** and **Galvanostatic Charge-Discharge (GCD)** supercapacitor data.

---

## Features

### Cyclic Voltammetry (CV)
* **Standard CV Smoothing & Capacitance:** Branch-separated zero-drift noise-scaled spline smoothing (`Hybrid 2`) with sharp vertex closure, exact enclosed-area capacitance calculation, and support for **3-electrode (1x)** and **2-electrode symmetric (4x)** configurations.
* **Per Scan Rate Smoothing:** Interactive dialog to tune cathodic and anodic smoothing weights individually per scan rate with live re-plotting and CSV re-export.
* **Dunn's Deconvolution (5 Models):**
  1. Standard Two-Term Dunn: `i(V, v) = k1*v + k2*v^0.5`
  2. Modified 3-Term Dunn - Lag: `i(V, v) = k1*v + k2*v^0.5 + k3*v^1.5`
  3. Modified 3-Term Dunn - Intercept: `i(V, v) = k0 + k1*v + k2*v^0.5`
  4. Variable-Exponent Dunn: `i(V, v) = k1*v + k2*v^b`
  5. Modified Trasatti Charge: `Q(v) = Q_cap + k_diff*v^-0.5 + k_lag*v^0.5`
* **Built-in Diagnostics:** Enclosed hysteresis loop-area capacitive share (`cap_pct_basis="loop"`), automatic loop-collapse `[loop check]` and negative-$k_1$ validity warnings, $b$-value calculation (peak, median, or potential-specific), and unsmoothed overlay plotting.
* **Universal File Ingestion:** Reads `.xlsx`, `.xls`, `.csv`, and `.txt` exports with automatic delimiter, encoding, unit (`mV`, `mA`, `uA`), and European decimal-comma handling.

### Galvanostatic Charge-Discharge (GCD)
* **Automated Merger & Organizer:** Pairs separate `Charge <n>` / `Discharge <n>` files or splits combined repeated-header multi-block `.txt` files into standardized per-cycle CSVs.
* **Spline Smoothing & Electrochemical Metrics:** Computes discharge time ($t_d$), IR drop, ESR, Coulombic efficiency (CE), specific capacitance ($C_s$), specific energy ($E$, Wh/kg), and specific power ($P$, W/kg) on raw data before spline smoothing and uniform resampling.
* **OriginPro-Ready Exports:** Exports batch summaries, rate-capability/ESR tables, and wide-format smoothed curve CSVs (`GCD_Output_Smoothed_Curves.csv`) ready for direct import into OriginPro.
* **Interactive Viewers:** Built-in single-cycle, side-by-side comparison, and multi-cycle single-rate GCD viewers.

---

## Installation

```bash
git clone https://github.com/aaryagohil789/PotentioSuite.git
cd PotentioSuite
pip install -r requirements.txt
```

Launch the desktop GUI:

```bash
python gui.py
```

---

## Folder & Output Structure

All exported CSVs are automatically written inside an `output/` directory within your selected input folder so raw experimental files remain untouched:

```text
CV_Folder/
├── 5mV.xlsx, 10mV.xlsx, 20mV.xlsx ...    # Raw CV files (.xlsx/.xls/.csv/.txt)
└── output/
    ├── CV_analyzed/                      # CV_Output_Summary.csv, smoothed & raw curves
    └── Dunn_deconvolution/               # dunn_deconvolution_summary.csv, curves & k1/k2 profiles

GCD_Folder/
├── 0.5/                                  # Current density subfolder (e.g., 0.5 A/g)
│   ├── Charge 1.txt & Discharge 1.txt    # Separate files OR combined 1.txt, 2.txt ...
│   └── Charge 2.txt & Discharge 2.txt
├── 1.0/
└── output/
    ├── GCD_merged/                       # Standardized merged cycle CSVs (0.5/1.csv, ...)
    └── GCD_analyzed/                     # *_smooth.csv + batch, rate-capability & OriginPro wide CSVs
```

---

## Repository Contents

* `gui.py` — Main desktop GUI application
* `cv_smoothener_analyzer.py` — Standard CV ingestion, smoothing, and capacitance engine
* `dunn_deconvolution.py` — 5-model Dunn's deconvolution engine and plotting utilities
* `gcd_merger.py` — Batch charge/discharge file pairing and merging
* `gcd_smoothener_analyzer.py` — GCD spline smoothing, metrics, and OriginPro wide CSV exporter
* `gcd_pipeline.py` — End-to-end GCD merge + smooth/analyze pipeline
* `gcd_merger_viewer.py` & `gcd_smooth_viewer.py` — Interactive merged and smoothed GCD cycle viewers

---

## License

Copyright (C) 2026 Aarya Nilesh Gohil

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see the [LICENSE](LICENSE) file for details.
