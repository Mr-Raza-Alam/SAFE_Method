import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from knn_st import knn_st_predict
from knn_t import knn_t_predict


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


def load_and_audit_dataset(
    csv_path: str,
    pollutant: str = "PM2.5",
    max_hours: int = 96,
):
    """Voxelizes CSV readings into discrete (station, hour) slots with normalized coordinates."""
    df = pd.read_csv(csv_path)
    target_key = pollutant.lower().replace(".", "").replace("_", "").strip()

    lower_cols = {c: c.strip().lower() for c in df.columns}
    has_combined_ts = any(("timestamp" in cl or "datetime" in cl) for cl in lower_cols.values())
    date_cols = [c for c, cl in lower_cols.items() if cl == "date" or cl.endswith("_date") or cl.endswith(" date")]
    time_cols = [c for c, cl in lower_cols.items() if cl == "time" or cl.endswith("_time") or cl.endswith(" time")]

    if not has_combined_ts and len(date_cols) == 1 and len(time_cols) == 1:
        df["timestamp"] = df[date_cols[0]].astype(str).str.strip() + " " + df[time_cols[0]].astype(str).str.strip()

    col_map = {}
    assigned = set()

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

    obs_rate = 100.0 * np.sum(~np.isnan(grid)) / grid.size
    print(f"\n[Voxelized Audit: {os.path.basename(csv_path)} | {pollutant}]")
    print(f"  Voxels (Stations x Hours): {n_stations} x {n_hours} ({n_hours / 24.0:.1f} days) | Observed: {obs_rate:.1f}%")
    return grid, coords_norm


def run_knnst_evaluation(
    dataset_name: str,
    full_grid: np.ndarray,
    coords_norm: np.ndarray,
    pollutant: str = "PM2.5",
    k: int = 4,
    loss_probs: tuple = (0.1, 0.4, 0.6, 0.8, 0.9),
    n_seeds: int = 10,
    keep_final_window: bool = True,
    inter_plot_pause: float = 5.0,
):
    """Evaluates all source-paper KNN variants (KNN-ST, KNN-ST-0.34, KNN-T, KNN-S) on identical masks."""
    valid_cells = np.argwhere(~np.isnan(full_grid))
    variants = ["KNN-ST (0.5)", "KNN-ST (0.34)", "KNN-T (a=0)", "KNN-S (a=1)"]
    ne_records = {v: {p: [] for p in loss_probs} for v in variants}
    time_records = {v: [] for v in variants}
    qual_records = {p: [] for p in loss_probs}

    styles = {
        "KNN-ST (0.5)": ("#1f77b4", "o", "-"),
        "KNN-ST (0.34)": ("#ff7f0e", "s", "--"),
        "KNN-T (a=0)": ("#2ca02c", "^", "-."),
        "KNN-S (a=1)": ("#9467bd", "x", ":"),
    }

    plt.ion()
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5})
    fig, (ax_ne, ax_time) = plt.subplots(1, 2, figsize=(8.0, 3.3))
    fig.suptitle(f"Source Paper Baseline Audit (KNN-ST Family): {dataset_name} ({pollutant}, k={k})", fontsize=9.5)

    completed_p = []

    for p in loss_probs:
        print(f"  Running loss probability p = {p:.1f} ({n_seeds} seeds)...", flush=True)
        for seed in range(n_seeds):
            # Exact same random seed generator as run.py for 1:1 paired comparison
            rng = np.random.default_rng(1000 * int(p * 10) + seed)
            mask_drop = rng.random(len(valid_cells)) < p
            target_indices = valid_cells[mask_drop]
            y_true = full_grid[target_indices[:, 0], target_indices[:, 1]]

            known_grid = full_grid.copy()
            known_grid[target_indices[:, 0], target_indices[:, 1]] = np.nan

            # 1. KNN-ST (default alpha = 0.5)
            t0 = time.perf_counter()
            pred_05 = knn_st_predict(known_grid, coords_norm, target_indices, k=k, alpha=0.5)
            time_records["KNN-ST (0.5)"].append(time.perf_counter() - t0)
            ne_records["KNN-ST (0.5)"][p].append(compute_normalized_error(y_true, pred_05))
            qual_records[p].append(compute_quality_distribution(y_true, pred_05))

            # 2. KNN-ST (paper's tuned alpha = 0.34 from Sec. IV-A.1)
            t0 = time.perf_counter()
            pred_034 = knn_st_predict(known_grid, coords_norm, target_indices, k=k, alpha=0.34)
            time_records["KNN-ST (0.34)"].append(time.perf_counter() - t0)
            ne_records["KNN-ST (0.34)"][p].append(compute_normalized_error(y_true, pred_034))

            # 3. KNN-T (alpha = 0, temporal-first)
            t0 = time.perf_counter()
            pred_t = knn_t_predict(known_grid, coords_norm, target_indices, k=k)
            time_records["KNN-T (a=0)"].append(time.perf_counter() - t0)
            ne_records["KNN-T (a=0)"][p].append(compute_normalized_error(y_true, pred_t))

            # 4. KNN-S (alpha = 1.0, spatial-only)
            t0 = time.perf_counter()
            pred_s = knn_st_predict(known_grid, coords_norm, target_indices, k=k, alpha=1.0)
            time_records["KNN-S (a=1)"].append(time.perf_counter() - t0)
            ne_records["KNN-S (a=1)"][p].append(compute_normalized_error(y_true, pred_s))

        completed_p.append(p)
        ax_ne.clear()
        for v, (col, mk, ls) in styles.items():
            means = [np.mean(ne_records[v][px]) for px in completed_p]
            stds = [np.std(ne_records[v][px]) for px in completed_p]
            ax_ne.errorbar(
                completed_p, means, yerr=stds, color=col, marker=mk, linestyle=ls,
                linewidth=1.4, markersize=4.5, capsize=2, label=v
            )
        ax_ne.set_xlim(0.35, 0.95)
        ax_ne.set_xticks(loss_probs)
        ax_ne.set_xlabel("Loss Probability\n(a)")
        ax_ne.set_ylabel("Normalized Error")
        ax_ne.grid(True, linestyle="--", alpha=0.4)
        ax_ne.legend(frameon=True, fontsize=7.0, loc="upper left")

        ax_time.clear()
        mean_times = [np.mean(time_records[v]) for v in variants]
        bar_colors = [styles[v][0] for v in variants]
        ax_time.bar(variants, mean_times, color=bar_colors, width=0.5)
        ax_time.set_xlabel("KNN Variant\n(b)")
        ax_time.set_ylabel("Mean Runtime (s)")
        ax_time.tick_params(axis="x", rotation=18)
        ax_time.grid(True, axis="y", linestyle="--", alpha=0.4)

        fig.tight_layout()
        fig.canvas.draw_idle()
        plt.pause(0.15)

    print(f"\n=== KNN-ST Family Results: {dataset_name} ({pollutant}, k={k}, Mean NE over {n_seeds} seeds) ===")
    header = f"{'Loss':<6} | " + " | ".join([f"{v:<13}" for v in variants])
    print(header)
    print("-" * len(header))
    for p in loss_probs:
        row_str = f"{p:<6.1f} | " + " | ".join(
            [f"{np.mean(ne_records[v][p]):<13.4f}" for v in variants]
        )
        print(row_str)

    print(f"\n--- KNN-ST (alpha=0.5) Point-Wise Error Breakdown ({dataset_name} | {pollutant}) ---")
    q_hdr = f"{'Loss':<6} | {'Median Err':<11} | {'70th Pct':<10} | {'<= 5% Err':<11} | {'<= 10% Err':<11} | {'> 20% Err':<10}"
    print(q_hdr)
    print("-" * len(q_hdr))
    for p in loss_probs:
        recs = qual_records[p]
        print(
            f"{p:<6.1f} | "
            f"{np.mean([r['med'] for r in recs]):>8.2f}%   | "
            f"{np.mean([r['p70'] for r in recs]):>7.2f}%  | "
            f"{np.mean([r['le5'] for r in recs]):>8.1f}%   | "
            f"{np.mean([r['le10'] for r in recs]):>8.1f}%   | "
            f"{np.mean([r['gt20'] for r in recs]):>7.1f}%"
        )

    print("\nMean Runtime per Run (seconds):")
    for v in variants:
        print(f"  {v:<15}: {np.mean(time_records[v]):.4f} s")

    # Diagram saving intentionally commented out:
    # fig.savefig(f"{dataset_name}_{pollutant}_knnst_baseline.pdf", dpi=600)

    if keep_final_window:
        plt.ioff()
        plt.show()
    else:
        print(f"\n[Holding {pollutant} plot on screen for {inter_plot_pause:.0f}s before next feature...]")
        plt.pause(inter_plot_pause)
        plt.close(fig)


def select_config():
    prompt_ds = (
        "\nWhich dataset do you want to test KNN-ST on?\n"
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

    raw_days = input("Enter dataset span in days (press Enter for default 4 days = 96 hours): ").strip()
    span_days = 4 if raw_days == "" else max(1, int(raw_days))

    raw_k = input("Enter neighbor count k (press Enter for default k = 4): ").strip()
    k_val = 4 if raw_k == "" else max(1, int(raw_k))

    max_hours = span_days * 24
    print(f"Selected: {selected} | Span: {span_days} days ({max_hours} hours) | k = {k_val}")
    return selected, max_hours, k_val


if __name__ == "__main__":
    selected_datasets, span_hours, k_neighbors = select_config()

    tasks = []
    if "seoul" in selected_datasets and os.path.exists("Seoul.csv"):
        for pol in ["PM2.5", "PM10", "NO2"]:
            tasks.append(("Seoul", "Seoul.csv", pol, span_hours))
    if "mumbai" in selected_datasets and os.path.exists("Mumbai.csv"):
        for pol in ["PM2.5", "PM10", "NO2"]:
            tasks.append(("Mumbai", "Mumbai.csv", pol, span_hours))
    if "rome" in selected_datasets and os.path.exists("Rome.csv"):
        tasks.append(("Rome_Taxi", "Rome.csv", "Temperature", span_hours))

    for idx, (ds_name, csv_file, pol, hrs) in enumerate(tasks):
        is_last = idx == len(tasks) - 1
        grid, coords = load_and_audit_dataset(csv_file, pollutant=pol, max_hours=hrs)
        run_knnst_evaluation(
            dataset_name=ds_name,
            full_grid=grid,
            coords_norm=coords,
            pollutant=pol,
            k=k_neighbors,
            n_seeds=10,
            keep_final_window=is_last,
        )