import inspect
import os
import time
import numpy as np
import pandas as pd

# Choose: "none" (fastest, terminal only) | "save_eps" (headless .eps export, no popup)
PLOT_MODE = "none"

if PLOT_MODE != "none":
    import matplotlib
    matplotlib.use("Agg")  # Headless backend: never opens or freezes a GUI window
    import matplotlib.pyplot as plt

from safe import safe_predict
from knn_st import knn_st_predict
from knn_t import knn_t_predict
from cs import cs_predict


def compute_normalized_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)

def compute_quality_distribution(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Computes point-wise relative error percentiles and accuracy tiers (unit-scale aware)."""
    nz = np.abs(y_true[y_true != 0])
    if nz.size == 0:
        return {"med": 0.0, "p70": 0.0, "le5": 100.0, "le10": 100.0, "gt20": 0.0}
    floor = 0.05 * float(np.median(nz))
    valid = np.abs(y_true) > floor
    if not np.any(valid):
        return {"med": 0.0, "p70": 0.0, "le5": 100.0, "le10": 100.0, "gt20": 0.0}
    ape = 100.0 * np.abs(y_true[valid] - y_pred[valid]) / np.abs(y_true[valid])
    return {
        "med": float(np.median(ape)),
        "p70": float(np.percentile(ape, 70)),
        "le5": float(np.mean(ape <= 5.0) * 100.0),
        "le10": float(np.mean(ape <= 10.0) * 100.0),
        "gt20": float(np.mean(ape > 20.0) * 100.0),
    }

def interp_only_predict(
    known_grid: np.ndarray,
    coords_norm: np.ndarray,
    target_indices: np.ndarray,
    k: int = 4,
) -> np.ndarray:
    """Ablation baseline: pure same-station linear interpolation with KNN-ST fallback."""
    n_stations, _ = known_grid.shape
    station_times = [np.where(~np.isnan(known_grid[s]))[0] for s in range(n_stations)]
    station_vals = [known_grid[s, station_times[s]] for s in range(n_stations)]

    preds = np.full(target_indices.shape[0], np.nan, dtype=np.float64)
    fallback_positions = []

    for idx in range(target_indices.shape[0]):
        s = int(target_indices[idx, 0])
        t = int(target_indices[idx, 1])
        t_arr = station_times[s]
        v_arr = station_vals[s]
        pos = np.searchsorted(t_arr, t)
        if 0 < pos < len(t_arr):
            t_b, v_b = t_arr[pos - 1], v_arr[pos - 1]
            t_a, v_a = t_arr[pos], v_arr[pos]
            w = (t - t_b) / (t_a - t_b)
            preds[idx] = (1.0 - w) * v_b + w * v_a
        else:
            fallback_positions.append(idx)

    if len(fallback_positions) > 0:
        fb_idx = np.array(fallback_positions, dtype=np.int32)
        preds[fb_idx] = knn_st_predict(
            known_grid, coords_norm, target_indices[fb_idx], k=k, alpha=0.5
        )
    return preds


def load_and_audit_dataset(
    csv_path: str,
    pollutant: str = "PM2.5",
    max_hours: int = 24,  # Default: 1 day (1 * 24 = 24 hours)
):
    """Loads CSV, cleans invalid values, audits flat segments, and builds (n_stations, n_hours) grid."""
    df = pd.read_csv(csv_path)
    target_key = pollutant.lower().replace(".", "").replace("_", "").strip()

    # If separate Date and Time columns exist without a combined timestamp column, merge them
    lower_cols = {c: c.strip().lower() for c in df.columns}
    has_combined_ts = any(("timestamp" in cl or "datetime" in cl) for cl in lower_cols.values())
    date_cols = [c for c, cl in lower_cols.items() if cl == "date" or cl.endswith("_date") or cl.endswith(" date")]
    time_cols = [c for c, cl in lower_cols.items() if cl == "time" or cl.endswith("_time") or cl.endswith(" time")]

    if not has_combined_ts and len(date_cols) == 1 and len(time_cols) == 1:
        df["timestamp"] = df[date_cols[0]].astype(str).str.strip() + " " + df[time_cols[0]].astype(str).str.strip()

    col_map = {}
    assigned = set()

    # Pass 1: High-priority matches (prevents mapping two columns to the same target name)
    for c in df.columns:
        if c == "timestamp":
            assigned.add("timestamp")
            continue
        cl = c.strip().lower()
        cl_clean = cl.replace(".", "").replace("_", "").strip()

        if "timestamp" not in assigned and ("timestamp" in cl or "datetime" in cl or "measurement date" in cl):
            col_map[c] = "timestamp"
            assigned.add("timestamp")
        elif "station" not in assigned and cl in (
            "station", "station_id", "station code", "station_code",
            "taxi_id", "taxi", "site", "location_id", "id"
        ):
            col_map[c] = "station"
            assigned.add("station")
        elif "lat" not in assigned and (cl == "lat" or cl == "latitude" or cl.startswith("lat")):
            col_map[c] = "lat"
            assigned.add("lat")
        elif "lon" not in assigned and (cl == "lon" or cl == "lng" or cl == "longitude" or cl.startswith("lon")):
            col_map[c] = "lon"
            assigned.add("lon")
        elif "value" not in assigned and (cl_clean == target_key or (target_key == "temperature" and "temp" in cl)):
            col_map[c] = "value"
            assigned.add("value")

    # Pass 2: Fallback matches for any remaining unassigned columns
    for c in df.columns:
        if c in col_map or c in assigned:
            continue
        cl = c.strip().lower()
        if "timestamp" not in assigned and ("date" in cl or "time" in cl):
            col_map[c] = "timestamp"
            assigned.add("timestamp")
        elif "station" not in assigned and ("station" in cl or "taxi" in cl or "site" in cl):
            col_map[c] = "station"
            assigned.add("station")

    df = df.rename(columns=col_map)
    df = df.loc[:, ~df.columns.duplicated()]

    required = {"timestamp", "station", "lat", "lon", "value"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"[{csv_path}] Missing columns for '{pollutant}'. "
            f"Mapped: {col_map} | Available: {list(df.columns)}"
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["timestamp", "station", "lat", "lon"])
    df["timestamp"] = df["timestamp"].dt.floor("h")

    if target_key == "temperature":
        df.loc[(df["value"] < -30.0) | (df["value"] > 60.0), "value"] = np.nan
    else:
        upper_bound = 1.0 if target_key == "no2" and df["value"].median() < 1.0 else 1000.0
        df.loc[(df["value"] <= 0) | (df["value"] > upper_bound), "value"] = np.nan

    df = (
        df.groupby(["station", "timestamp"], as_index=False)
        .agg({"lat": "median", "lon": "median", "value": "mean"})
        .sort_values(["station", "timestamp"])
    )

    min_time = df["timestamp"].min()
    max_time = df["timestamp"].max()
    total_available_hours = int((max_time - min_time).total_seconds() // 3600) + 1
    use_hours = min(max_hours, total_available_hours)

    all_hours = pd.date_range(min_time, periods=use_hours, freq="h")
    # Slice to selected time window BEFORE extracting active stations/taxis
    df = df[df["timestamp"].isin(all_hours)]
    stations = sorted(df["station"].unique())

    n_stations = len(stations)
    n_hours = len(all_hours)
    grid = np.full((n_stations, n_hours), np.nan, dtype=np.float64)
    coords = np.zeros((n_stations, 2), dtype=np.float64)

    time_to_idx = {ts: i for i, ts in enumerate(all_hours)}
    for s_idx, st_id in enumerate(stations):
        sub = df[df["station"] == st_id]
        coords[s_idx, 0] = sub["lat"].median()
        coords[s_idx, 1] = sub["lon"].median()
        t_indices = sub["timestamp"].map(time_to_idx).dropna().astype(int).values
        grid[s_idx, t_indices] = sub["value"].values[: len(t_indices)]

    c_min = np.nanmin(coords, axis=0)
    c_max = np.nanmax(coords, axis=0)
    c_span = np.where((c_max - c_min) == 0, 1.0, c_max - c_min)
    coords_norm = np.nan_to_num((coords - c_min) / c_span, nan=0.0)

    flat_runs = 0
    for s_idx in range(n_stations):
        valid = grid[s_idx][~np.isnan(grid[s_idx])]
        if len(valid) > 5:
            flat_runs += int(np.sum(np.abs(np.diff(valid)) == 0.0))

    obs_rate = 100.0 * np.sum(~np.isnan(grid)) / grid.size
    print(f"\n[Audit: {os.path.basename(csv_path)} | {pollutant}]")
    print(f"  Stations/Sensors: {n_stations} | Hours: {n_hours} ({n_hours / 24.0:.1f} days) | Observed: {obs_rate:.1f}%")
    print(f"  Exact zero-diff consecutive pairs: {flat_runs}")
    if flat_runs > 0.25 * np.sum(~np.isnan(grid)):
        print("  WARNING: High rate of identical consecutive readings detected (check if pre-filled).")

    return grid, coords_norm


def _call_saft(known_grid: np.ndarray, coords_norm: np.ndarray, target_indices: np.ndarray, seed: int) -> np.ndarray:
    """Calls saft_predict cleanly whether or not it accepts a seed keyword argument."""
    sig = inspect.signature(safe_predict)
    if "seed" in sig.parameters:
        return safe_predict(known_grid, coords_norm, target_indices, seed=seed)
    return safe_predict(known_grid, coords_norm, target_indices)


def _pick_visual_station(full_grid: np.ndarray) -> int:
    """Picks the station with the highest number of valid readings for clear visual plotting."""
    counts = np.sum(~np.isnan(full_grid), axis=1)
    return int(np.argmax(counts))


def run_benchmark(
    dataset_name: str,
    full_grid: np.ndarray,
    coords_norm: np.ndarray,
    pollutant: str = "PM2.5",
    loss_probs: tuple = (0.1, 0.4, 0.6, 0.8, 0.9),
    n_seeds: int = 10,
    plot_mode: str = PLOT_MODE,
    log_path: str = None,
):
    """Runs paired multi-seed experiments with live terminal progress, log saving, and optional headless .eps export."""
    valid_cells = np.argwhere(~np.isnan(full_grid))
    methods = ["SAFE", "KNN-ST", "KNN-T", "CS", "Interp. Only"]
    ne_records = {m: {p: [] for p in loss_probs} for m in methods}
    time_records = {m: [] for m in methods}
    qual_records = {p: [] for p in loss_probs}

    vis_station = _pick_visual_station(full_grid)
    vis_window = min(96, full_grid.shape[1])
    recon_snap = None

    for p in loss_probs:
        t_p_start = time.perf_counter()
        print(f"  Running p = {p:.1f} ({n_seeds} seeds)...", end=" ", flush=True)

        for seed in range(n_seeds):
            rng = np.random.default_rng(1000 * int(p * 10) + seed)
            mask_drop = rng.random(len(valid_cells)) < p
            target_indices = valid_cells[mask_drop]
            y_true = full_grid[target_indices[:, 0], target_indices[:, 1]]

            known_grid = full_grid.copy()
            known_grid[target_indices[:, 0], target_indices[:, 1]] = np.nan

            # 1. SAFE
            t0 = time.perf_counter()
            pred_safe = _call_saft(known_grid, coords_norm, target_indices, seed=seed)
            time_records["SAFE"].append(time.perf_counter() - t0)
            ne_records["SAFE"][p].append(compute_normalized_error(y_true, pred_safe))
            qual_records[p].append(compute_quality_distribution(y_true, pred_safe))

            # 2. KNN-ST
            t0 = time.perf_counter()
            pred_knnst = knn_st_predict(known_grid, coords_norm, target_indices, k=4, alpha=0.5)
            time_records["KNN-ST"].append(time.perf_counter() - t0)
            ne_records["KNN-ST"][p].append(compute_normalized_error(y_true, pred_knnst))

            # 3. KNN-T
            t0 = time.perf_counter()
            pred_knnt = knn_t_predict(known_grid, coords_norm, target_indices, k=4)
            time_records["KNN-T"].append(time.perf_counter() - t0)
            ne_records["KNN-T"][p].append(compute_normalized_error(y_true, pred_knnt))

            # 4. Compressive Sensing
            t0 = time.perf_counter()
            pred_cs = cs_predict(known_grid, target_indices, rank=5, seed=seed)
            time_records["CS"].append(time.perf_counter() - t0)
            ne_records["CS"][p].append(compute_normalized_error(y_true, pred_cs))

            # 5. Interpolation Only
            t0 = time.perf_counter()
            pred_interp = interp_only_predict(known_grid, coords_norm, target_indices)
            time_records["Interp. Only"].append(time.perf_counter() - t0)
            ne_records["Interp. Only"][p].append(compute_normalized_error(y_true, pred_interp))

            # Cache snapshot for optional post-run .eps figure (no GUI calls inside loop)
            if plot_mode == "save_eps" and p == 0.6 and seed == 0:
                reconstructed = known_grid[vis_station].copy()
                mask_s = target_indices[:, 0] == vis_station
                miss_times_s = target_indices[mask_s, 1]
                reconstructed[miss_times_s] = pred_safe[mask_s]
                in_win = miss_times_s[miss_times_s < vis_window]
                recon_snap = (
                    full_grid[vis_station, :vis_window].copy(),
                    known_grid[vis_station, :vis_window].copy(),
                    in_win.copy(),
                    reconstructed[in_win].copy(),
                )

        elapsed_p = time.perf_counter() - t_p_start
        print(
            f"done in {elapsed_p:.1f}s "
            f"(SAFE NE={np.mean(ne_records['SAFE'][p]):.4f}, "
            f"KNN-ST NE={np.mean(ne_records['KNN-ST'][p]):.4f})",
            flush=True,
        )

    # Build formatted output block (print to terminal AND save to log file)
    lines = []
    lines.append(f"\n=== Results: {dataset_name} ({pollutant}, Mean NE over {n_seeds} seeds) ===")
    header = f"{'Loss':<6} | " + " | ".join([f"{m:<12}" for m in methods])
    lines.append(header)
    lines.append("-" * len(header))
    for p in loss_probs:
        row_str = f"{p:<6.1f} | " + " | ".join(
            [f"{np.mean(ne_records[m][p]):<12.4f}" for m in methods]
        )
        lines.append(row_str)

    lines.append(f"\n--- SAFE Point-Wise Inference Quality Breakdown ({dataset_name} | {pollutant}) ---")
    q_hdr = f"{'Loss':<6} | {'Median Err':<11} | {'70th Pct':<10} | {'<= 5% Err':<11} | {'<= 10% Err':<11} | {'> 20% Err':<10}"
    lines.append(q_hdr)
    lines.append("-" * len(q_hdr))
    for p in loss_probs:
        recs = qual_records[p]
        lines.append(
            f"{p:<6.1f} | "
            f"{np.mean([r['med'] for r in recs]):>8.2f}%   | "
            f"{np.mean([r['p70'] for r in recs]):>7.2f}%  | "
            f"{np.mean([r['le5'] for r in recs]):>8.1f}%   | "
            f"{np.mean([r['le10'] for r in recs]):>8.1f}%   | "
            f"{np.mean([r['gt20'] for r in recs]):>7.1f}%"
        )

    lines.append("\nMean Runtime per Run (seconds):")
    for m in methods:
        lines.append(f"  {m:<14}: {np.mean(time_records[m]):.4f} s")

    report = "\n".join(lines)
    print(report, flush=True)

    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(report + "\n")

    # Optional headless IEEE .eps export AFTER all computations finish
    if plot_mode == "save_eps":
        styles = {
            "SAFE": ("#d62728", "o", "-"),
            "KNN-ST": ("#1f77b4", "x", "-"),
            "KNN-T": ("#2ca02c", "s", "-."),
            "CS": ("#9467bd", "^", "--"),
            "Interp. Only": ("#111111", "d", ":"),
        }
        plt.rcParams.update({"font.family": "serif", "font.size": 8.5})
        fig = plt.figure(figsize=(7.16, 4.8))  # Full IEEE 2-column width
        gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0])
        ax_recon = fig.add_subplot(gs[0, :])
        ax_ne = fig.add_subplot(gs[1, 0])
        ax_time = fig.add_subplot(gs[1, 1])

        if recon_snap is not None:
            gt_slice, obs_slice, in_win, pred_win = recon_snap
            hours = np.arange(vis_window)
            ax_recon.plot(hours, gt_slice, color="#4A4A4A", linewidth=1.2, label="Original Ground Truth")
            ax_recon.scatter(hours[~np.isnan(obs_slice)], obs_slice[~np.isnan(obs_slice)],
                             color="#1f77b4", s=16, zorder=3, label="Observed Readings")
            ax_recon.scatter(in_win, pred_win, color="#d62728", marker="x", s=30,
                             linewidths=1.3, zorder=4, label="SAFE Inferred Missing Points")
            ax_recon.set_xlabel("Time Step (Hours)\n(a)")
            ax_recon.set_ylabel(f"{pollutant}")
            ax_recon.grid(True, linestyle="--", alpha=0.4)
            ax_recon.legend(frameon=True, fontsize=7.5, loc="upper right")

        for m, (col, mk, ls) in styles.items():
            means = [np.mean(ne_records[m][px]) for px in loss_probs]
            stds = [np.std(ne_records[m][px]) for px in loss_probs]
            ax_ne.errorbar(loss_probs, means, yerr=stds, color=col, marker=mk, linestyle=ls,
                           linewidth=1.4, markersize=4.5, capsize=2, label=m)
        ax_ne.set_xlim(0.05, 0.95)  # Fixed so p=0.1 is visible
        ax_ne.set_xticks(loss_probs)
        ax_ne.set_xlabel("Loss Probability\n(b)")
        ax_ne.set_ylabel("Normalized Error")
        ax_ne.grid(True, linestyle="--", alpha=0.4)
        ax_ne.legend(frameon=True, fontsize=7.0, loc="upper left")

        mean_times = [np.mean(time_records[m]) for m in methods]
        ax_time.bar(methods, mean_times, color=[styles[m][0] for m in methods], width=0.55)
        ax_time.set_xlabel("Inference Method\n(c)")
        ax_time.set_ylabel("Mean Runtime (s)")
        ax_time.tick_params(axis="x", rotation=20)
        ax_time.grid(True, axis="y", linestyle="--", alpha=0.4)

        fig.tight_layout()
        out_fig = f"{dataset_name}_{pollutant.replace('.', '')}_comparison.eps"
        fig.savefig(out_fig, format="eps", dpi=600)
        plt.close(fig)
        print(f"  [Saved IEEE vector figure: {out_fig}]", flush=True)


def select_datasets_and_span():
    """Prompts user in terminal to select dataset(s) and time span in days (default: 4 days)."""
    prompt_ds = (
        "\nWhich dataset do you want to run?\n"
        "  Options: seoul | mumbai | rome | fix-station (seoul+mumbai) | fix2 (seoul+rome) | all\n"
        "Enter choice: "
    )
    while True:
        choice = input(prompt_ds).strip().lower()
        if choice == "seoul":
            selected = ["seoul"]
            break
        if choice == "mumbai":
            selected = ["mumbai"]
            break
        if choice == "rome":
            selected = ["rome"]
            break
        if choice in ("fix-station", "fixed", "fix"):
            selected = ["seoul", "mumbai"]
            break
        if choice in ("fix2", "seoul-rome", "source"):
            selected = ["seoul", "rome"]
            break
        if choice == "all":
            selected = ["seoul", "mumbai", "rome"]
            break
        print("Invalid choice. Please type: seoul, mumbai, rome, fix-station, fix2, or all.")

    prompt_days = "Enter dataset span in days (press Enter for default 1 day = 24 hours): "
    raw_days = input(prompt_days).strip()
    if raw_days == "":
        span_days = 1
    else:
        span_days = max(1, int(raw_days))
    max_hours = span_days * 24
    print(f"Selected datasets: {selected} | Span: {span_days} days ({max_hours} hours)")
    return selected, max_hours


if __name__ == "__main__":
    selected_datasets, span_hours = select_datasets_and_span()

    tasks = []
    if "seoul" in selected_datasets:
        if os.path.exists("Seoul.csv"):
            for pol in ["PM2.5", "PM10", "NO2"]:
                tasks.append(("Seoul", "Seoul.csv", pol, span_hours))
        else:
            print("Warning: Seoul.csv not found in current folder.")

    if "mumbai" in selected_datasets:
        if os.path.exists("Mumbai.csv"):
            for pol in ["PM2.5", "PM10", "NO2"]:
                tasks.append(("Mumbai", "Mumbai.csv", pol, span_hours))
        else:
            print("Warning: Mumbai.csv not found in current folder.")

    if "rome" in selected_datasets:
        if os.path.exists("Rome.csv"):
            tasks.append(("Rome_Taxi", "Rome.csv", "Temperature", span_hours))
        else:
            print("Warning: Rome.csv not found in current folder.")

    span_days = span_hours // 24
    log_file = f"results_{span_days}d.txt"

    for ds_name, csv_file, pol, hrs in tasks:
        grid, coords = load_and_audit_dataset(csv_file, pollutant=pol, max_hours=hrs)
        run_benchmark(
            dataset_name=ds_name,
            full_grid=grid,
            coords_norm=coords,
            pollutant=pol,
            n_seeds=10,
            plot_mode=PLOT_MODE,
            log_path=log_file,
        )