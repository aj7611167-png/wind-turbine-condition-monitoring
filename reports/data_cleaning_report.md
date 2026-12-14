# Data Cleaning Report — Wind Turbine Gearbox Vibration Dataset (NREL `738.zip`)

> **Pipeline Script:** [02_clean_data.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/02_clean_data.py)  
> **Raw Data Preserved:** [738.zip](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/738.zip) and `data/raw/` remain strictly read-only and unmodified.

---

## 1. Raw Dataset Integrity & Validation Summary

| Audit Check | Result | Action Taken |
|---|---|---|
| Total `.mat` Recordings | `20` (`H1`–`H10` Healthy, `D1`–`D10` Damaged) | Verified all 20 extracted cleanly against ZIP headers |
| Samples per Recording & Channel | `2,400,000 × 1` (`60.0 s` at `40,000 Hz`) | Verified uniform sampling length across all 20 files |
| Total Samples Audited | `48,000,000` per channel (`384,000,000` across `AN3`–`AN10`) | All `8` shared vibration channels validated |
| Missing Values (`NaN`) | `0` across all vibration channels (`AN3`–`AN10`) | No vibration imputation required; linear interpolation guard implemented in pipeline |
| Infinite Values (`Inf` / `-Inf`) | `0` across all recordings | Verified via `np.isfinite` checks |
| Data Types | `float64` across all variables | Explicitly enforced `np.float64` casting on load |
| Duplicate Recordings | `0` (verified by SHA-256 hash of `AN3`–`AN10` arrays) | Retained all 20 unique recordings |
| Duplicate `1s` Windows | `0` across `1,200` windows | Non-overlapping `40,000`-sample segmentation verified |
| Flatline / Dead-Sensor Windows | `0` across all `1,200 × 8 = 9,600` channel-windows | Precision-limited ULP (`8 * eps`) + `1e-150` RMS check verified |

---

## 2. Leakage-Prone & Irrelevant Channels Excluded

Inspection of the `.mat` variable headers revealed two non-vibration metadata channels that introduce severe data leakage if left in the feature matrix:

1. **`Speed` (Excluded):** Present in all 20 files, but encoded incompatibly between the two units:
   - Healthy (`H1`–`H10`): `speed_mean` is `0.09197` – `0.09224` (pulse/tachometer format, range `-0.43` to `5.29`).
   - Damaged (`D1`–`D10`): `speed_mean` is `1799.68` – `1800.98 rpm`.
   - **Action:** Excluded `Speed` completely so models cannot classify Healthy vs. Damaged from encoding format differences.
2. **`Torque` (Excluded):** Present **only** in `Damaged` recordings (`D1`–`D10`, mean `150.35` – `151.92`), and **100% absent** in all `Healthy` recordings (`H1`–`H10`).
   - **Action:** Excluded `Torque` completely to avoid missing-channel leakage.

---

## 3. Static DC Offset Removal (Anchored Conditioning)

Raw accelerometer channels exhibited non-zero static DC offsets that differ systematically between the Healthy and Damaged setups (most notably on `AN9` and `AN6`):

- **`AN9` mean raw DC offset:** `-0.37921 m/s²` (Healthy) vs. `-0.08375 m/s²` (Damaged)
- **`AN6` mean raw DC offset:** `-0.23748 m/s²` (Healthy) vs. `-0.04362 m/s²` (Damaged)
- **`AN5` mean raw DC offset:** `-0.09253 m/s²` (Healthy) vs. `-0.13194 m/s²` (Damaged)

Leaving raw DC offsets intact would allow a classifier to exploit sensor mounting/bias shifts instead of dynamic gearbox vibration. Therefore, every `1.0 s` window undergoes **anchored DC centering** (`x_shifted = x - x[0]; x_c = x_shifted - mean(x_shifted)`), eliminating static bias while preserving full IEEE-754 `float64` AC precision.

---

## 4. Outlier Investigation & Retention Decision

Instead of blindly deleting statistical outliers, all `384,000,000` conditioned vibration samples (`AN3`–`AN10`) were audited using Tukey `1.5 × IQR` fences and `|z| > 3σ` / `|z| > 5σ` thresholds (saved in [outlier_audit.csv](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/data/cleaned/outlier_audit.csv)):

- **Overall `1.5 × IQR` tail rate:** `0.5775%` (Healthy) vs. `0.6380%` (Damaged)
- **Overall `|z| > 3σ` tail rate:** `0.2272%` (Healthy) vs. `0.2413%` (Damaged)
- **Peak amplitudes (`max_ac` / `min_ac`):** Up to `±45.28 m/s²` on `AN8` and `±35.86 m/s²` on `AN9` in Damaged recordings vs. `±23.08 m/s²` (`AN8`) and `±8.72 m/s²` (`AN9`) in Healthy recordings.
- **Decision:** Every high-amplitude sample falls smoothly within `4.1σ–6.6σ` of continuous vibration dynamics with `0` sensor glitches, dropouts, or non-finite spikes. Deleting or clipping these peaks would erase the exact impulsive signatures caused by gear scuffing and bearing dents. **All physical dynamic samples are retained.**

---

## 5. Timestamp & Sampling Validation

- Per NREL documentation (§3.5c), no explicit wall-clock timestamp channel is stored inside the `.mat` files.
- All 20 recordings are uniformly sampled at $f_s = 40,000\text{ Hz}$ (`60.0 s` per file, `Δt = 25 µs`).
- Deterministic relative elapsed time (`t = sample_index / 40,000 s`) is derived strictly for temporal ordering, non-overlapping window segmentation, and visualization.

---

## 6. Cleaned Outputs Saved Separately (`data/cleaned/`)

- [cleaned_timeseries_100hz.parquet](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/data/cleaned/cleaned_timeseries_100hz.parquet) — `120,000` rows (`100 Hz` 10 ms block-RMS & peak envelopes of DC-centered `AN3`–`AN10` across all 20 recordings).
- [cleaned_windows_1s.parquet](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/data/cleaned/cleaned_windows_1s.parquet) — `1,200` cleaned `1.0 s` window summaries (`RMS`, `peak_abs`, `min`, `max` per channel).
- [outlier_audit.csv](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/data/cleaned/outlier_audit.csv) — Per-recording, per-channel DC offset and outlier audit table (`160` rows).
- [cleaning_summary.json](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/data/cleaned/cleaning_summary.json) — Machine-readable cleaning audit metrics consumed by the dashboard.
