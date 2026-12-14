# ML Implementation Plan (Final Revision): Wind Turbine Gearbox Fault Detection (NREL `738.zip`)

> **Status:** Planning Phase (Final Revision) — **No extraction, feature engineering, training, or dashboard implementation has been executed yet.** No metrics or model selections will be fabricated; all results will be computed strictly from actual runs after your approval. The original dataset (`738.zip`) will remain completely untouched.

---

## 1. Extraction and Processing of Vibration Channels (`AN3`–`AN10`)

### 1.1 Archive Extraction (Non-Destructive)
- Keep [738.zip](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/738.zip) strictly read-only and unmodified. Never delete, overwrite, or combine original datasets.
- Run [00_extract_dataset.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/00_extract_dataset.py) to extract into `data/raw/`:
  - `data/raw/Healthy/H1.mat` – `H10.mat` (10 recordings, label `0` = `Healthy`)
  - `data/raw/Damaged/D1.mat` – `D10.mat` (10 recordings, label `1` = `Faulty` / `Damaged`)
  - `data/raw/Vibration Condition Monitoring Benchmarking Datasets.pdf`
  - `data/raw/WindTurbineConditionMonitoringLicenseInfo.txt`
- Verify extracted byte sizes against inner ZIP headers and run [01_inspect_data.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/01_inspect_data.py) to write `data/processed/recording_inspection.csv` and `data/processed/channel_summary.csv`.

### 1.2 Channel Selection & Leakage Exclusion
Each `.mat` file contains 60 seconds of data sampled at $f_s = 40,000\text{ Hz}$ (`2,400,000 × 1` `float64` samples per channel, `0` NaNs, `0` Infs):
- **Included input channels (8 shared vibration accelerometers in $\text{m/s}^2$):**
  - `AN3`: Ring gear radial 6 o'clock (IMI 626B02)
  - `AN4`: Ring gear radial 12 o'clock (IMI 626B02)
  - `AN5`: Low-speed shaft (LS-SH) radial (IMI 622B01)
  - `AN6`: Intermediate-speed shaft (IMS-SH) radial (IMI 622B01)
  - `AN7`: High-speed shaft (HS-SH) radial (IMI 622B01)
  - `AN8`: HS-SH upwind bearing radial (IMI 622B01)
  - `AN9`: HS-SH downwind bearing radial (IMI 622B01)
  - `AN10`: Planet carrier downwind radial (IMI 626B02)
- **Strictly excluded channels:**
  - `Speed`: Encoded inconsistently across classes (`-0.43` to `5.29` in `H1.mat` vs. `1792.9`–`1805.7` rpm in `D1.mat`). Including it would introduce trivial format leakage.
  - `Torque`: Present only in `Damaged/D1`–`D10` and absent in `Healthy/H1`–`H10`. Including it would introduce missing-channel leakage.

### 1.3 Deterministic Signal Conditioning per Window
- Cast each channel `AN3`–`AN10` to a contiguous 1D `float64` NumPy array.
- Validate finiteness (`np.isfinite(arr).all()`) before segmentation.
- **Order of operations & anchored DC centering:** Pre-centering finiteness and precision-limited flatline checks are performed first on the raw window $x$ (Section 3.1). For valid non-flatline windows, DC offset removal is performed via anchored subtraction: $x_{\text{shifted}}[n] = x[n] - x[0]$, followed by $x_c[n] = x_{\text{shifted}}[n] - \frac{1}{N}\sum_{m=0}^{N-1} x_{\text{shifted}}[m]$. This is algebraically identical to $x - \bar{x}$ in exact arithmetic while canceling any large DC offset prior to summation (by Sterbenz's lemma), preventing floating-point summation drift and avoiding spurious static-bias shortcuts (e.g., `AN9` mean `-0.379` in `H1.mat` vs `-0.081` in `D1.mat`).

---

## 2. Signal Segmentation and Window-Size Selection (Controlled Experiment)

### 2.1 Kinematic Basis (from NREL Test Specifications)
From NREL PDF `Table 1` and `Table 4`:
- Sampling rate: $f_s = 40,000\text{ Hz}$ (Nyquist frequency $f_{\text{Nyq}} = 20,000\text{ Hz}$)
- Main shaft / planet carrier speed (LS-SH): $22.09\text{ rpm} \approx 0.368\text{ Hz}$ (1 revolution $= 2.716\text{ s}$)
- Intermediate-speed shaft (IMS-SH): $\approx 2.10\text{ Hz}$ (1 revolution $= 0.475\text{ s}$)
- High-speed shaft (HS-SH): $1800\text{ rpm} = 30.0\text{ Hz}$ (1 revolution $= 33.33\text{ ms}$)
- Gear mesh frequencies (GMF):
  - Planetary stage: $99 \times 0.368\text{ Hz} \approx 36.45\text{ Hz}$
  - Intermediate stage: $82 \times 2.104\text{ Hz} \approx 172.5\text{ Hz}$
  - High-speed stage: $22 \times 30.0\text{ Hz} = 660\text{ Hz}$

### 2.2 Controlled Comparison: `1.0 s` vs. `2.0 s` Non-Overlapping Windows
We will evaluate **`1.0 s` and `2.0 s` non-overlapping windows** (`0%` overlap, stride $= N$) as a controlled experiment:

| Configuration | Window Samples ($N$) | Bin Spacing ($\Delta f = f_s / N$) | Shaft Cycles Captured (HS / IMS / LS) | Windows per Recording | Total Windows Across 20 Recordings |
|---|---|---|---|---|---|
| **Config A: `1.0 s`** | `40,000` | `1.0 Hz` | 30 / 2.10 / 0.37 | 60 | `1,200` (`600` Healthy, `600` Damaged) |
| **Config B: `2.0 s`** | `80,000` | `0.5 Hz` | 60 / 4.21 / 0.74 | 30 | `600` (`300` Healthy, `300` Damaged) |

- **Experimental controls:**
  - Both configurations use **strictly non-overlapping windows** (`stride = N`) to eliminate duplicate-sample inflation.
  - Both configurations use the **exact same recording-level split**: the same 16 development recordings (`H1`–`H8`, `D1`–`D8`) and the **exact same 4-fold `StratifiedGroupKFold` recording assignments** (Section 7).
  - **Selection rule (zero test-set peeking):** The winning window size (`1.0 s` vs. `2.0 s`) will be selected **exclusively from 4-fold development CV metrics** (and practical inference/CSV upload considerations if CV metrics are tied). **Held-out test recordings will NEVER be used to select the window size.**

### 2.3 Nested / Correlated Observation Structure
- **Crucial statistical clarification:** The `1,200` windows (`1.0 s`) or `600` windows (`2.0 s`) are **temporally correlated observations nested within 20 recordings**, which in turn originate from **only 2 physical gearboxes** (1 Healthy, 1 Damaged). They are **NOT** `1,200` (or `600`) independent physical samples.

---

## 3. Feature Extraction (Time & Frequency Domains)

All feature extraction lives in a single deterministic module (`src/features.py`) shared identically by offline training, CV, test evaluation, and Streamlit inference. Every DC-centered window $x_c[n]$ ($n = 0, \dots, N-1$) produces **19 features × 8 channels (`AN3`–`AN10`) = `152` deterministic `float64` features** in fixed canonical order (`FEATURE_NAMES`).

### 3.1 Order of Operations, Flatline Detection & Normal-Range Underflow Safeguards
A naive fixed absolute power floor (such as $10^{-12}$) rejects valid low-amplitude oscillations, while comparing raw $\text{ptp}(x)$ against a coarse multiplier like $10^3\,\varepsilon_{\text{mach}}\,\max|x|$ can falsely classify valid low-amplitude vibrations sitting on a large DC offset (e.g., $10^5 + 10^{-9}\sin(\omega t)$) as flatline even though the oscillation spans thousands of `float64` ULPs. To handle DC offsets, floating-point precision limits, and small amplitudes rigorously, each window channel $x \in \mathbb{R}^N$ is processed in the following strict order:

1. **Finiteness check:** Verify `np.isfinite(x).all()` before any computation.
2. **Pre-centering raw range & precision-limited flatline check:**
   Compute raw extrema $x_{\min} = \min_n x[n]$, $x_{\max\_\text{val}} = \max_n x[n]$, raw peak-to-peak span $\text{ptp}_{\text{raw}} = x_{\max\_\text{val}} - x_{\min}$, and magnitude scale $x_{\text{abs\_max}} = \max(|x_{\min}|, |x_{\max\_\text{val}}|)$.
   - In IEEE-754 `float64`, one unit in the last place at scale $x_{\text{abs\_max}}$ is $\text{ulp}(x_{\text{abs\_max}}) = \text{np.spacing}(x_{\text{abs\_max}})$ (approximately $\varepsilon_{\text{mach}} \cdot x_{\text{abs\_max}}$ for $x_{\text{abs\_max}} > 0$, where $\varepsilon_{\text{mach}} \approx 2.2204 \times 10^{-16}$).
   - Define the **precision-limited flatline tolerance** as $k_{\text{ulp}} \cdot \text{np.spacing}(x_{\text{abs\_max}})$ with $k_{\text{ulp}} = 8$:
     $$\text{is\_precision\_flatline} \iff (\text{ptp}_{\text{raw}} == 0.0) \;\;\text{OR}\;\; \big(\text{ptp}_{\text{raw}} \le 8.0 \cdot \text{np.spacing}(x_{\text{abs\_max}})\big)$$
   - **Why this handles both DC offsets and valid low-amplitude signals:**
     - *Exact constant signals with any DC offset* (e.g., $x[n] = 0.0$, $x[n] = 5.0$, $x[n] = 10^6$): $\text{ptp}_{\text{raw}} = 0.0$ is caught **before** mean subtraction can introduce $1$-ULP rounding residuals.
     - *Constant signals perturbed only by $\le 8$ ULPs of serialization/cast rounding noise*: caught cleanly as precision-limited flatline because fewer than ~3 bits of waveform variation exist above `float64` quantization at scale $x_{\text{abs\_max}}$.
     - *Valid low-amplitude vibration signals without DC offset* (e.g., $10^{-8}\sin(\omega t)$): $\text{ptp}_{\text{raw}} = 2 \times 10^{-8} \gg 8 \cdot \text{np.spacing}(10^{-8}) \approx 1.32 \times 10^{-23}$ → **valid**.
     - *Valid low-amplitude vibration signals with a substantial DC offset* (e.g., $10^4 + 10^{-8}\sin(\omega t)$): $\text{np.spacing}(10^4) \approx 1.82 \times 10^{-12}$, so $8 \cdot \text{np.spacing}(10^4) \approx 1.46 \times 10^{-11} \ll \text{ptp}_{\text{raw}} = 2 \times 10^{-8}$ → **valid** (preserved as long as the AC variation exceeds 8 ULPs at the DC scale, i.e., is meaningfully representable in `float64`).
3. **Anchored DC centering:**
   If `not is_precision_flatline`, compute $x_{\text{shifted}} = x - x[0]$ and then $x_c = x_{\text{shifted}} - \text{mean}(x_{\text{shifted}})$. Because $x[n] - x[0]$ cancels any large DC offset prior to summing $N$ samples, $x_c$ retains full `float64` precision of the AC component.
4. **Post-centering normal-range underflow guards (`AMP_FLOOR` and `POWER_FLOOR`):**
   Compute $\text{rms} = \sqrt{\frac{1}{N}\sum_{n=0}^{N-1} x_c[n]^2}$ and $\mu_{|x_c|} = \frac{1}{N}\sum_{n=0}^{N-1} |x_c[n]|$.
   - In IEEE-754 `float64`, the **smallest positive normal** value is `np.finfo(np.float64).tiny` $\approx 2.225 \times 10^{-308}$, while the **smallest positive subnormal** value is $\approx 4.94 \times 10^{-324}$.
   - We define conservative **normal-range underflow-prevention guards** well above `tiny`:
     - $\tau_{\text{power}} = 10^{-300}$ (ensures PSD values and squared amplitudes remain strictly inside the full-precision normal `float64` range and never underflow into subnormals or flush to `0.0` during division).
     - $\tau_{\text{amp}} = 10^{-150} = \sqrt{\tau_{\text{power}}}$ (ensures $\text{rms}^2 \ge \tau_{\text{power}}$ stays inside the normal `float64` range).
   - Combined flatline / degenerate flag:
     $$\text{is\_flatline} \iff \text{is\_precision\_flatline} \;\;\text{OR}\;\; (\text{rms} \le \tau_{\text{amp}})$$
   - Note that physical vibration signals (even ultra-low amplitudes such as $10^{-12}\text{ m/s}^2$) lie >130 orders of magnitude above $\tau_{\text{amp}} = 10^{-150}$, so this second check only catches pathological zero/near-underflow arrays while guaranteeing numerically safe division.

### 3.2 Time-Domain Features (8 per channel → 64 features)
Using the anchored DC-centered signal $x_c$, `is_flatline`, $\tau_{\text{amp}} = 10^{-150}$, and $\mu_{|x_c|} = \frac{1}{N}\sum_{n=0}^{N-1} |x_c[n]|$:
1. `rms` $= \sqrt{\frac{1}{N}\sum_{n=0}^{N-1} x_c[n]^2}$ (if `is_flatline`, set explicitly to `0.0`)
2. `iqr` $= Q_{75}(x_c) - Q_{25}(x_c)$ (if `is_flatline`, `0.0`; `std` is omitted because `std == rms` on DC-centered windows)
3. `peak_abs` $= \max_n |x_c[n]|$ (if `is_flatline`, `0.0`)
4. `peak_to_peak` $= \max_n x_c[n] - \min_n x_c[n]$ (if `is_flatline`, `0.0`)
5. `crest_factor` $= \text{peak\_abs} / \text{rms}$ if `(not is_flatline)` and $\text{rms} > \tau_{\text{amp}}$, else `0.0`
6. `kurtosis_excess` = Fisher excess kurtosis (`scipy.stats.kurtosis(x_c, fisher=True, bias=False)`) if `(not is_flatline)` and $\text{rms} > \tau_{\text{amp}}$, else `0.0`
7. `skewness` = sample skewness (`scipy.stats.skew(x_c, bias=False)`) if `(not is_flatline)` and $\text{rms} > \tau_{\text{amp}}$, else `0.0`
8. `shape_factor` $= \text{rms} / \mu_{|x_c|}$ if `(not is_flatline)` and $\mu_{|x_c|} > \tau_{\text{amp}}$, else `0.0`

### 3.3 Frequency-Domain Features (11 per channel → 88 features)
#### Mathematically Exact Hann-Windowed PSD & Power-Spectrum Normalization
1. Apply the **DFT-periodic Hann window** (`scipy.signal.windows.hann(N, sym=False)`), denoted $w[n]$:
   $$S_2 = \sum_{n=0}^{N-1} w[n]^2$$
2. Compute the real FFT (`np.fft.rfft(x_c * w)`), yielding complex coefficients $X[k]$ for $k = 0, 1, \dots, N/2$ ($N$ is even for both $40,000$ and $80,000$), with frequency bins:
   $$f_k = k \cdot \Delta f, \quad \Delta f = \frac{f_s}{N} \in \{1.0\text{ Hz},\; 0.5\text{ Hz}\}, \quad f_k \in [0,\; f_s/2]$$
3. **Single-sided Power Spectral Density ($\text{PSD}[k]$, units $(\text{m/s}^2)^2/\text{Hz}$) and single-sided Power-per-Bin ($P_{\text{bin}}[k]$, units $(\text{m/s}^2)^2$):**
   - **DC ($k = 0$) and Nyquist ($k = N/2$) receive factor $1$** (not doubled, since they have no negative-frequency conjugate pair).
   - **Interior bins ($1 \le k \le N/2 - 1$) receive factor $2$** to conserve total energy in the single-sided spectrum:
     $$\text{PSD}[k] = \begin{cases} \dfrac{|X[k]|^2}{f_s \cdot S_2}, & k \in \{0,\; N/2\} \\[6pt] \dfrac{2\,|X[k]|^2}{f_s \cdot S_2}, & 1 \le k \le \frac{N}{2} - 1 \end{cases}, \qquad P_{\text{bin}}[k] = \text{PSD}[k] \cdot \Delta f = \begin{cases} \dfrac{|X[k]|^2}{N \cdot S_2}, & k \in \{0,\; N/2\} \\[6pt] \dfrac{2\,|X[k]|^2}{N \cdot S_2}, & 1 \le k \le \frac{N}{2} - 1 \end{cases}$$
   - **Parseval consistency:** Under this normalization, $\sum_{k=0}^{N/2} \text{PSD}[k]\,\Delta f = \sum_{k=0}^{N/2} P_{\text{bin}}[k] = \frac{1}{S_2}\sum_{n=0}^{N-1} (w[n]\,x_c[n])^2$, matching the window-weighted signal mean-square power exactly.
4. **DC & Nyquist Treatment in Feature Computation:**
   - Because $x_c$ is DC-removed, bin $k=0$ represents only negligible window-mainlobe DC leakage. **Exclude DC ($k = 0$)** and include all positive-frequency bins $k \in \{1, \dots, N/2\}$ (up to and including Nyquist $f_{N/2} = 20,000\text{ Hz}$).
   - Total AC spectral power:
     $$P_{\text{total}} = \sum_{k=1}^{N/2} P_{\text{bin}}[k]$$

#### Normal-Range Spectral Safeguards & Spectral Features
Define normalized spectral weights $p[k] = \frac{P_{\text{bin}}[k]}{P_{\text{total}}}$ for $k = 1, \dots, N/2$ whenever `(not is_flatline)` and $P_{\text{total}} > \tau_{\text{power}}$ ($\tau_{\text{power}} = 10^{-300}$). If `is_flatline` is `True` or $P_{\text{total}} \le \tau_{\text{power}}$, `spectral_total_power` and **all** normalized spectral features below safely return `0.0`:
1. `spectral_total_power` $= P_{\text{total}}$ (or `0.0` if `is_flatline`)
2. `dominant_freq_hz` $= f_{k^*}$ where $k^* = \arg\max_{1 \le k \le N/2} \text{PSD}[k]$
3. `spectral_centroid_hz` $= \sum_{k=1}^{N/2} f_k\, p[k]$
4. `spectral_bandwidth_hz` $= \sqrt{\sum_{k=1}^{N/2} (f_k - \text{centroid})^2\, p[k]}$
5. `spectral_entropy` $= -\frac{1}{\ln(N/2)} \sum_{k=1,\, p[k] > 0}^{N/2} p[k]\, \ln(p[k])$ (filtered strictly to $p[k] > 0$ so $0 \ln 0$ never produces `NaN`; normalized to $[0, 1]$)
6. **Six non-overlapping relative band-power ratios** (each computed as $\frac{\sum_{k \in \text{band}} P_{\text{bin}}[k]}{P_{\text{total}}}$; half-open intervals prevent double-counting boundary bins, with Nyquist $20,000\text{ Hz}$ included in the final band):
   - `band_10_100hz`: $10 \le f_k < 100\text{ Hz}$ (HS-SH `30 Hz`, planetary GMF `36.45 Hz`, low harmonics)
   - `band_100_500hz`: $100 \le f_k < 500\text{ Hz}$ (IMS GMF `172.5 Hz` & harmonics)
   - `band_500_2000hz`: $500 \le f_k < 2,000\text{ Hz}$ (HS GMF `660 Hz`, 2×/3× harmonics & sidebands)
   - `band_2000_6000hz`: $2,000 \le f_k < 6,000\text{ Hz}$ (structural / gear-mesh resonances)
   - `band_6000_12000hz`: $6,000 \le f_k < 12,000\text{ Hz}$ (bearing defect / scuffing resonances)
   - `band_12000_20000hz`: $12,000 \le f_k \le 20,000\text{ Hz}$ (high-frequency impact/friction energy up to Nyquist)

---

## 4. Preprocessing, Determinism & Pipeline Safeguards

### 4.1 Identical & Deterministic Training/Inference Preprocessing
- Every candidate model is wrapped in an identical `sklearn.pipeline.Pipeline`:
  1. `VarianceThreshold(threshold=0.0)` (removes any zero-variance training columns inside each fold)
  2. `StandardScaler()` (fit exclusively on each training fold; required for `SVC` margin/kernel geometry and provides a uniform `Pipeline` contract across all 4 models without affecting tree split ordering)
  3. Classifier (`RandomForestClassifier`, `ExtraTreesClassifier`, `SVC`, or `XGBClassifier`)
- Fixed `random_state=42` across splits and model initialization, plus deterministic column ordering (`FEATURE_NAMES`) enforced identically in training, CV, test evaluation, and `src/inference.py`.

### 4.2 Fold-Strict Healthy Baseline Z-Scores (Abnormal Condition Warnings)
- For per-sensor diagnostic warnings (`AN3`–`AN10` z-scores on `rms`, `kurtosis_excess`, and `crest_factor`):
  - **During cross-validation:** Within each fold $f$, healthy-baseline mean $\mu_{c,\text{train}}^{(f)}$ and standard deviation $\sigma_{c,\text{train}}^{(f)}$ are computed **strictly from Healthy windows belonging to that fold's training recordings**—never from validation or held-out test recordings.
  - **For the final saved model:** Saved Healthy baseline statistics in `models/model_metadata.json` are computed **strictly from the Healthy recordings in the 16-recording development set (`H1`–`H8`)**—never using `H9`–`H10` or any Damaged recordings.
  - Z-score division uses $\max(\sigma_{c,\text{train}}, \tau_{\text{amp}})$ or flags near-zero baseline variance cleanly.

### 4.3 Data Quality & Malformed-CSV Safeguards
- **During offline training/evaluation:**
  - Assert finite feature matrices (`np.isfinite(X).all()`) after extraction; abort with a descriptive error if any `.mat` file contains `NaN` or `Inf`.
  - Detect constant/flatline channels (`is_flatline`) and log explicit warnings without crashing.
- **During Streamlit CSV upload (`src/inference.py`):**
  - Catch malformed CSV syntax, encoding errors, and empty files with clear user-facing error messages.
  - Enforce exact schema validation: either **Raw Sensor CSV** (all 8 columns `AN3`–`AN10` present, numeric dtype, `0` NaN/Inf values, row count $\ge N$) or **Pre-extracted Feature CSV** (all `152` `FEATURE_NAMES` present, numeric dtype, `0` NaN/Inf values). Reject missing columns, non-numeric text, or non-finite values rather than silently imputing zeros.
  - If a raw uploaded CSV length is not an exact multiple of $N$, clearly notify the user of trailing samples dropped (never zero-pad partial windows).
  - If any uploaded sensor channel triggers `is_flatline` in a window, flag a **"Possible Flatline / Disconnected Sensor"** warning while safely returning finite features.

---

## 5. Binary Classification Formulation

- **Target classes:** `0` = `Healthy` (`H1.mat`–`H10.mat`), `1` = `Faulty` (`D1.mat`–`D10.mat`).
- **Scope:** Binary health detection only. Although disassembly of the damaged gearbox documented 7 concurrent damage modes (`Table 5` of the NREL PDF), all 10 damaged files come from that single assembled unit with no per-fault labels.

---

## 6. Candidate Models

All 4 candidate models will be trained and compared on the exact same recording-grouped development folds (`random_state=42`):
1. **Random Forest (`RandomForestClassifier`)** — bagged tree ensemble (`n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`).
2. **Extra Trees (`ExtraTreesClassifier`)** — randomized split ensembles (`n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`).
3. **Support Vector Machine (`SVC(probability=True)`)** — `rbf` and `linear` kernels (`C`, `gamma`), relying on in-fold `StandardScaler`.
4. **XGBoost (`XGBClassifier`)** — regularized gradient boosted trees (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `reg_lambda`).

---

## 7. Recording-Aware Validation, Final Refit & Zero-Test-Leakage Protocol

### 7.1 Explicit Scope Disclaimer on Recording-Grouped Validation
- **What recording-grouped validation DOES test:** Whether a model trained on a subset of 1-minute recordings from these two gearboxes generalizes across **different 1-minute time segments** of the same two units without temporal/overlapping-window leakage.
- **What recording-grouped validation DOES NOT establish:** Because **all 20 recordings come from only two physical gearboxes** (1 Healthy gearbox, 1 Damaged gearbox), recording-grouped validation **does NOT establish generalization to unseen physical gearboxes, unseen wind turbines, or different operating speeds/loads**.

### 7.2 Fixed Recording Splits, Final Refit & Strict Anti-Peeking Rules
- **Development Set (16 recordings, `80%`):** `H1`–`H8` (Healthy) and `D1`–`D8` (Damaged) → `960` windows (`1.0 s`) or `480` windows (`2.0 s`).
  - Inner CV: **`StratifiedGroupKFold(n_splits=4)`** with `groups=recording_id`. Each fold trains on `12` recordings (`6 Healthy + 6 Damaged`) and validates on `4` unseen recordings (`2 Healthy + 2 Damaged`).
  - The exact same fold mapping (`recording_id -> fold_id`) is reused identically across both window sizes (`1.0 s` and `2.0 s`) and all 4 candidate models.
- **Outer Held-Out Test Set (4 recordings, `20%`):** `H9, H10` (Healthy) and `D9, D10` (Damaged) → `240` windows (`1.0 s`) or `120` windows (`2.0 s`).
- **Execution sequence (Strict Final Refit & Single Evaluation):**
  1. Run 4-fold `StratifiedGroupKFold` CV across both window sizes (`1.0 s`, `2.0 s`) and all 4 candidate models strictly on the **16 development recordings**.
  2. Finalize **all** design choices (winning window size, winning model family, and hyperparameters) strictly from development CV metrics.
  3. **Final Model Refit:** Fit the finalized `Pipeline` **once on all 16 development recordings (`H1`–`H8`, `D1`–`D8`)**, and compute the saved Healthy baseline statistics (`models/model_metadata.json`) strictly from `H1`–`H8`.
  4. **Single Final Evaluation:** Evaluate that fitted final pipeline **exactly once** on the **4 held-out test recordings (`H9`, `H10`, `D9`, `D10`)**. No modifications to window size, features, hyperparameters, decision threshold, aggregation method, or model choice are permitted after viewing held-out test results.
- **Strict Anti-Peeking Rules (Held-out test recordings `H9, H10, D9, D10` are NEVER used for):**
  1. Window-size selection (`1.0 s` vs `2.0 s`)
  2. Feature selection or variance filtering
  3. Scaler fitting or Healthy-baseline z-score computation
  4. Hyperparameter tuning
  5. Decision threshold tuning or recording-level aggregation method selection
  6. Model selection among Random Forest, Extra Trees, SVM, and XGBoost

---

## 8. Evaluation Protocol & Statistical Interpretation Limits

### 8.1 Dual-Granularity Reporting (Window-Level & Recording-Level)
For both 4-fold pooled Out-of-Fold (OOF) CV predictions (`16` development recordings) and the single final evaluation on the held-out test set (`4` recordings), report **both**:
1. **Window-Level Metrics (threshold = fixed `0.50`):**
   - Confusion Matrix (`TN`, `FP`, `FN`, `TP`)
   - Precision, Recall, F1-Score, Balanced Accuracy
   - ROC-AUC (computed from continuous `predict_proba[:, 1]`)
2. **Recording-Level Metrics:**
   - **Primary recording-level evaluation:** **Mean predicted fault probability** across all $M$ non-overlapping windows of recording $r$ ($\bar{p}_r = \frac{1}{M}\sum_{j=1}^{M} \hat{p}_{r,j}$) with a **fixed pre-specified decision threshold of `0.50`** ($\hat{y}_r = \mathbb{I}[\bar{p}_r \ge 0.50]$). Report Confusion Matrix, Precision, Recall, F1-Score, and ROC-AUC (computed from $\bar{p}_r$) across the `16` OOF development recordings and the `4` held-out test recordings.
   - **Secondary recording-level metric:** Majority vote across each recording's $M$ window-level binary predictions (`0.50` tie-break), reported for transparency only.
   - **No post-hoc selection:** Neither the `0.50` threshold nor the primary aggregation rule (`mean_prob >= 0.50`) may be changed or selected using held-out test performance.

### 8.2 Statistical Validity & Interpretation Limits
- **Valid vs. Invalid evaluations:**
  - Every `StratifiedGroupKFold(4)` validation fold and the 4-recording held-out test set contain **both classes** (`Healthy` and `Faulty`), so confusion matrices, precision, recall, F1, and ROC-AUC are mathematically defined.
  - Single-recording Leave-One-Out folds (20-fold LORO) contain only 1 class per fold, making per-fold ROC-AUC/precision/F1 mathematically undefined; therefore LORO per-fold AUC will not be used.
- **Limits of statistical interpretation (`N = 2` gearboxes):**
  - **Clustered / non-i.i.d. windows:** Window-level counts (`960` dev / `240` test at `1.0 s`) overstate effective sample size because windows within a recording are serially correlated. Standard i.i.d. p-values or confidence intervals across windows are invalid and will **not** be reported as independent proof of significance.
  - **Small recording count:** Only `16` development recordings and `4` held-out test recordings exist (`1` recording-level misprediction changes held-out recording accuracy by `25%`), and all `20` recordings represent **only 2 physical gearboxes**.
  - **Selection criterion:** Model and window-size selection will rely strictly on development CV metrics (`StratifiedGroupKFold(4)` at both window and primary recording levels), preferring higher Recall/F1/ROC-AUC and simpler/faster inference on ties—never test metrics.

---

## 9. Summary of Limitations (Two Physical Gearboxes)

1. **No Cross-Turbine / Cross-Gearbox Generalization Proof:** Because `H1`–`H10` come from one gearbox and `D1`–`D10` from one damaged gearbox, high accuracy reflects discrimination between these two specific benchmark units, not proven generalization to a fleet of unseen gearboxes.
2. **Single Steady Operating Point:** All recordings were collected on a dynamometer at `22.09 rpm` main shaft, `1800 rpm` nominal HSS, and `50%` rated power; variable wind/load conditions in the field would shift vibration amplitude and spectral frequencies.
3. **Binary Fault Detection Only:** The 7 documented failure modes cannot be classified individually due to lack of per-fault labels; per-sensor z-score warnings (`AN3`–`AN10`) indicate localized abnormal vibration relative to the healthy unit rather than verified root-cause diagnosis.

---

## 10. Consistent Prediction Pipeline for Streamlit Integration

Once approved and executed, the finalized pipeline (trained on all 16 development recordings) will be exported for `streamlit run app.py`:
- **`src/features.py`:** Shared deterministic segmentation + 152-feature extraction (identical code path for training and Streamlit).
- **`models/best_pipeline.joblib`:** Saved `sklearn.pipeline.Pipeline` (`VarianceThreshold` + `StandardScaler` + winning model) fit on the 16 development recordings (`H1`–`H8`, `D1`–`D8`) using the CV-selected window size and hyperparameters.
- **`models/model_metadata.json`:** Records selected window size (`WINDOW_SAMPLES`), `FEATURE_NAMES`, `SAMPLING_RATE_HZ`, class labels, fixed threshold (`0.50`), **development-Healthy-only (`H1`–`H8`)** per-channel baseline `mean`/`std`, and genuine CV + single-run held-out test metrics (window-level & primary/secondary recording-level).
- **`src/inference.py`:** Validates uploaded CSVs (schema, numeric types, finiteness, row counts, flatline checks), calls `src/features.py` when raw `AN3`–`AN10` waveforms are uploaded, applies `best_pipeline.joblib`, computes Healthy-baseline z-score warning flags, and clearly separates offline/batch dataset analysis from live physical IoT monitoring.
- **`data/samples/`:** Small demo CSVs exported strictly from the **held-out test recordings** (`H9/H10/D9/D10`) for live college presentation demos.

---

## 11. Automated Verification & Unit Tests (`tests/test_features_and_pipeline.py`)

Before and alongside model training, an automated test suite (using synthetic signals only, never modifying `738.zip`) will verify all critical invariants:
1. **Exact Feature Count & Canonical Ordering:** Assert `extract_features_from_window(...)` / `extract_features_from_dataframe(...)` outputs **exactly `152` features** matching `FEATURE_NAMES` in exact order for both `1.0 s` (`40,000` samples) and `2.0 s` (`80,000` samples).
2. **Strict Determinism:** Running feature extraction repeatedly on identical 8-channel raw arrays produces bit-for-bit identical (`np.array_equal`) feature vectors.
3. **PSD Parseval / Energy Consistency:** Assert that integrating the single-sided PSD ($\sum_{k=0}^{N/2} \text{PSD}[k]\,\Delta f = \sum_{k=0}^{N/2} P_{\text{bin}}[k]$) matches the windowed time-domain mean-square power $\frac{1}{S_2}\sum_{n=0}^{N-1} (w[n]\,x_c[n])^2$ within `rtol=1e-10` on multi-tone synthetic signals (including DC, interior, and Nyquist components).
4. **Constant & Low-Amplitude Signal Safeguards (with and without DC Offset):**
   - **Constant signals with zero and nonzero DC offsets** ($x[n] = 0.0$, $x[n] = 5.0$, $x[n] = 10^6$): produce strictly finite (`np.isfinite`), zero-valued dynamic/normalized spectral features and trigger `is_flatline=True` without `NaN` or `Inf`.
   - **Low-amplitude valid vibration signal** (e.g., $x[n] = 10^{-8}\sin(2\pi \cdot 660 t)$): produces finite features, triggers `is_flatline=False`, and accurately recovers `rms` and `dominant_freq_hz ≈ 660.0 Hz`.
   - **Low-amplitude valid vibration signal with a substantial DC offset** (e.g., $x[n] = 10^4 + 10^{-8}\sin(2\pi \cdot 660 t)$, where the $10^{-8}$ variation spans $> 10^4$ ULPs at $10^4$ and is well above the 8-ULP precision floor): produces finite features, triggers `is_flatline=False` (not misclassified as flatline), and accurately recovers `rms ≈ 10^{-8}/\sqrt{2}` and `dominant_freq_hz ≈ 660.0 Hz`.
5. **Training-vs-Inference Feature Parity:** Assert that extracting features via the offline training feature-builder path and via the Streamlit `src/inference.py` raw-CSV path on the same raw 8-channel signal produces identical (`np.allclose(..., rtol=0, atol=0)` / `np.array_equal`) 152-feature vectors.
