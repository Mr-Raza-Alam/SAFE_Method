# SAFE Method

A Python implementation and benchmark of **SAFE v2** (Station-Aware Fusion with Cross-Station Residual Estimation), a missing-data inference method for spatiotemporal readings. The repository evaluates SAFE against spatial-temporal KNN baselines, a time-first KNN baseline, low-rank compressive sensing, and same-station interpolation.

The included datasets contain hourly measurements from Seoul, Mumbai, and Rome. Seoul and Mumbai data cover air-pollution measurements (`PM2.5`, `PM10`, and `NO2`), while Rome provides taxi-based temperature measurements.

## Features

- Converts timestamped station readings into a station-by-hour NumPy grid
- Normalizes station coordinates before spatial inference
- Combines same-station linear interpolation with cross-station residual estimates
- Estimates a temporal autocorrelation scale directly from observed readings
- Uses held-out observed readings to select a gap-decay parameter
- Benchmarks inference under 10%, 40%, 60%, 80%, and 90% simulated measurement loss
- Reports normalized error, point-wise accuracy, and runtime
- Supports terminal-only execution and optional headless EPS figure export

## Repository Structure

```text
safe.py            SAFE v2 prediction and reconstruction visualization
run.py             Main benchmark runner and dataset preprocessing
knn_st.py          Weighted spatiotemporal KNN baseline
knn_t.py           Time-first KNN-T baseline
cs.py              Low-rank alternating least-squares baseline
run_knnst.py       Interactive KNN-family baseline audit
Seoul.csv          Seoul PM2.5, PM10, and NO2 observations
Mumbai.csv         Mumbai PM2.5, PM10, and NO2 observations
Rome.csv           Rome taxi ID, location, and temperature observations
results_30d.txt    Stored benchmark output for a 30-day run
results_120d.txt   Stored benchmark output for a 120-day run
```

## How It Works

SAFE builds separate temporal and spatial estimates for each missing station-hour cell:

1. `v_t` uses linear interpolation between known readings from the same station.
2. `v_s_cross` estimates the missing value from nearby stations using residuals from station-specific means.
3. A gap-adaptive weight combines the two estimates. Short interpolation gaps receive more temporal weight; larger gaps favor cross-station evidence.
4. The decay parameter `gamma` is selected with a small validation subset taken only from known readings.

The low-rank baseline, `cs_predict`, completes the station-by-time matrix with alternating least-squares updates. KNN baselines use normalized spatial coordinates and normalized time distance to find inverse-distance-weighted neighbors.

## Requirements

- Python 3.9 or newer
- NumPy
- pandas
- Matplotlib

## Installation

```bash
git clone https://github.com/Mr-Raza-Alam/SAFE_Method.git
cd SAFE_Method
python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Install the dependencies:

```bash
python -m pip install numpy pandas matplotlib
```

## Run the Main Benchmark

```bash
python run.py
```

The script prompts for:

- Dataset: `seoul`, `mumbai`, `rome`, `fix-station`, `fix2`, or `all`
- Time span in days; the default is 1 day / 24 hours

For example, choose `fix-station` to run Seoul and Mumbai, or `all` to include the Rome taxi-temperature dataset. Results are printed to the terminal and appended to `results_<days>d.txt`.

## Run the KNN Baseline Audit

```bash
python run_knnst.py
```

This interactive runner compares:

- KNN-ST with `alpha = 0.5`
- KNN-ST with `alpha = 0.34`
- KNN-T / temporal-first inference
- KNN-S / spatial-only inference

It prompts for dataset selection, time span, and the neighbor count `k` (default `4`).

## Plot or Visualization Mode

The default value in `run.py` is:

```python
PLOT_MODE = "none"
```

Set `PLOT_MODE = "save_eps"` to export a headless comparison figure as an EPS file. This mode does not open an interactive window.

## Dataset Format

CSV inputs should contain columns that can be mapped to:

- Timestamp/date and time
- Station or location identifier
- Latitude
- Longitude
- The target pollutant or temperature value

The loader recognizes common names such as `timestamp`, `datetime`, `date`, `time`, `station`, `station_id`, `taxi_id`, `site`, `lat`, `latitude`, `lon`, `longitude`, `lng`, `PM2.5`, `PM10`, `NO2`, and `Temperature`.

The loader:

1. Parses timestamps and floors them to hourly bins.
2. Converts invalid or nonnumeric values to missing values.
3. Aggregates duplicate station-hour readings by mean.
4. Creates a `(stations, hours)` matrix.
5. Normalizes latitude and longitude to `[0, 1]`.

## Benchmarks

Stored reports include 30-day and 120-day evaluations over 10 random seeds. The benchmark uses paired random masks so SAFE and every baseline evaluate the same missing cells for each loss probability and seed.

The reports show normalized error for:

- SAFE
- KNN-ST
- KNN-T
- Compressive sensing
- Linear interpolation with KNN fallback

## Core API

```python
from safe import safe_predict

predictions = safe_predict(
    known_grid,
    coords_norm,
    target_indices,
    k=4,
    seed=42,
)
```

Arguments:

- `known_grid`: station-by-hour NumPy array; missing readings are `np.nan`
- `coords_norm`: station latitude/longitude array normalized to `[0, 1]`
- `target_indices`: `(row, column)` indices of cells to infer
- `k`: number of spatial neighbors or peer estimates
- `seed`: reproducible validation seed

## License

No license file is currently included. Please contact the repository owner before using this project in a way that requires licensing or redistribution.
