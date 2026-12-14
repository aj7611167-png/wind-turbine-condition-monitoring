# Exploratory Data Analysis (EDA) Report — Wind Turbine Gearbox Vibration (`738.zip`)

> **EDA Script:** [03_eda.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/03_eda.py)  
> **Summary Metrics:** [eda_summary.json](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/eda_summary.json)

---

## 1. Dataset Overview & Class / Fault Distribution

- **Recordings:** `20` `.mat` files (`10` Healthy `H1`–`H10`, `10` Damaged `D1`–`D10`), `60.0 s` each at `40,000 Hz` (`2,400,000` samples/channel/file).
- **Physical Units:** All `20` recordings come from **1 test turbine** (`750 kW` NREL Dynamometer Test Facility, `22.09 rpm` main shaft, `1800 rpm` nominal HSS, `50%` rated power) and **2 physical gearboxes** (1 Healthy unit, 1 Damaged unit).
- **Segmented Windows (`1.0 s`, non-overlapping):** `1,200` windows (`600` Healthy, `600` Damaged — exact `50% / 50%` balance).
- **Segmented Windows (`2.0 s`, non-overlapping):** `600` windows (`300` Healthy, `300` Damaged).
- **Visual:** [01_class_distribution.png](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/figures/01_class_distribution.png)

---

## 2. Missing-Value & Channel Availability Audit

- All `8` shared vibration accelerometers (`AN3`–`AN10`) are **100% present** across all `20` files with **`0` NaNs**, **`0` Infs**, and **`0` flatline windows**.
- **`Speed`** is present in all 20 files, but uses incompatible scaling (`~0.092` in Healthy vs. `~1800 rpm` in Damaged).
- **`Torque`** is **100% missing** in all 10 Healthy recordings and present only in `D1`–`D10` (`~150–152`). Both `Speed` and `Torque` are excluded to prevent trivial leakage.
- **Visual:** [02_missing_and_channel_audit.png](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/figures/02_missing_and_channel_audit.png)

---

## 3. Sensor Distributions & Damaged-vs-Healthy Amplification

Across all 8 vibration channels, DC-centered `1s` RMS acceleration is substantially elevated in the Damaged gearbox (`D1`–`D10`) compared to the Healthy gearbox (`H1`–`H10`):

| Channel | Physical Location | Healthy Mean RMS ($\text{m/s}^2$) | Damaged Mean RMS ($\text{m/s}^2$) | Damaged / Healthy Ratio |
|---|---|---|---|---|
| `AN3` | Ring gear radial 6 o'clock | `1.1320` | `2.8553` | `2.522×` |
| `AN4` | Ring gear radial 12 o'clock | `1.9147` | `2.8205` | `1.473×` |
| `AN5` | Low-speed shaft (LS-SH) radial | `1.7186` | `3.9499` | `2.298×` |
| `AN6` | Intermediate-speed shaft (IMS-SH) radial | `2.8089` | `4.3042` | `1.532×` |
| `AN7` | High-speed shaft (HS-SH) radial | `2.6189` | `3.9424` | `1.505×` |
| `AN8` | HS-SH upwind bearing radial | `4.7470` | `7.8841` | `1.661×` |
| `AN9` | HS-SH downwind bearing radial | `2.0386` | `7.2269` | **`3.545×`** |
| `AN10` | Planet carrier downwind radial | `1.9117` | `4.0366` | `2.112×` |

- **Strongest physical contrast:** `AN9` (HS-SH downwind bearing, `3.545×`), `AN3` (ring gear 6 o'clock, `2.522×`), `AN5` (LS-SH, `2.298×`), and `AN10` (planet carrier, `2.112×`) align directly with NREL's post-disassembly damage findings (HS-SH downwind bearing overheating, HS-ST scuffing, ring gear/sun pinion scuffing, and planet carrier fretting corrosion).
- **Visuals:** [03_sensor_rms_distributions.png](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/figures/03_sensor_rms_distributions.png), [06_recording_wise_comparison.png](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/figures/06_recording_wise_comparison.png)

---

## 4. Correlation Analysis & Spectral Shifts

- **Inter-sensor correlation:** Within each gearbox state, `1s` RMS correlations show moderate cross-channel coupling (`AN5`/`AN6`/`AN8`/`AN9`), while between classes the vibration amplitude and spectral energy distribution shift markedly.
- **Top positively correlated features with `Damaged` label (`1s` windows):** `AN9_rms` (`+0.9997`), `AN9_iqr` (`+0.9997`), `AN9_spectral_total_power` (`+0.9994`), `AN9_spectral_bandwidth_hz` (`+0.9994`), `AN9_band_2000_6000hz` (`+0.9993`), `AN3_rms` (`+0.9992`).
- **Top negatively correlated features:** `AN7_spectral_bandwidth_hz` (`-0.9996`), `AN7_band_12000_20000hz` (`-0.9966`), `AN6_dominant_freq_hz` (`-0.9960`), `AN9_band_500_2000hz` (`-0.9931`).
- **Important statistical note:** Correlations near `±1.0` reflect clear physical separation between the **2 specific dynamometer test gearboxes** at a **single steady operating point** (`50%` power, `1800 rpm`), not across a large multi-turbine fleet.
- **Visuals:** [04_correlation_heatmaps.png](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/figures/04_correlation_heatmaps.png), [08_spectral_band_comparison.png](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/figures/08_spectral_band_comparison.png)

---

## 5. Time-Series Trends & Outlier Investigation

- **Within-recording stationarity:** Across `60 s`, `1s` RMS stays tightly stationary (`within_rec_10s_rms_cv_pct < 0.8%`).
- **Across-recording drift:** Subtle progression occurs from `D1` to `D10` (e.g., `AN8` `rms_ac` rises from `7.564` in `D1` to `8.338 m/s²` in `D10`), motivating holding out `H9, H10, D9, D10` as the outer test set.
- **Outliers:** Tukey `1.5×IQR` tail rates average `0.5775%` (Healthy) and `0.6380%` (Damaged) with peak amplitudes up to `6.6σ`—all consistent with continuous physical vibration rather than sensor glitches.
- **Visuals:** [05_timeseries_trends.png](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/figures/05_timeseries_trends.png), [07_outlier_analysis.png](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/figures/07_outlier_analysis.png)

---

## 6. Alarm Information Status

- **No SCADA alarm log exists in `738.zip`.** The dataset consists purely of high-frequency (`40 kHz`) `.mat` vibration waveforms plus high-speed shaft speed (and torque in Damaged files).
- Instead of operational alarms, NREL's teardown report (`Table 5` of the included PDF) confirms **7 concurrent damage modes** on the Damaged unit: (1) HS-ST gear set scuffing, (2) HS-SH downwind bearings overheating, (3) IMS-ST gear set fretting corrosion/scuffing/polishing wear, (4) IMS-SH upwind bearing assembly damage/scuffing/dents, (5) IMS-SH downwind bearings assembly damage/dents, (6) Annulus/ring gear or sun pinion scuffing/polishing/fretting corrosion, and (7) Planet carrier upwind bearing fretting corrosion.
