"""How slow can the force loop be? M3's sweep across sensor rate, command latency and force gain.

    python tools/experiments/hybrid/sensitivity.py --trials 10 --workers 10
    python tools/experiments/hybrid/sensitivity.py --gains 0.00025 0.0005 0.001 --rates 100 250

For each combination of sensor rate, speedL latency and k_f, runs both
primitives with both controllers at model errors -10, -5, 0, +5, +10 mm and
prints success counts and the hybrid controller's median peak force. This sets
the targets M5 has to meet on the arm (design doc risk: "force loop too slow").
Results go to <output-dir>/<date>/sensitivity_<time>.json.
"""
import argparse
import collections
import concurrent.futures
import dataclasses
import datetime
import json
import pathlib

import numpy as np

PRIMITIVE_NAMES = ("block_tilt", "lever_up")
CONTROLLER_NAMES = ("hybrid", "velocity")
ERRORS_MM = (-10.0, -5.0, 0.0, 5.0, 10.0)


def run_one(job):
    from magpie_control.control.hybrid.sim.force_scenarios import sim_controller_settings
    from magpie_control.control.hybrid.sim.primitive_trials import run_trial
    from magpie_control.control.hybrid.sim.sim_robot import SimSettings
    primitive_name, controller_name, error_mm, seed, rate_hz, delay_s, gain = job
    sim_settings = dataclasses.replace(SimSettings.from_config(), sensor_rate_hz=rate_hz, command_delay_s=delay_s)
    controller_settings = sim_controller_settings(force_gain_mps_per_n=gain)
    result = run_trial(primitive_name, controller_name, error_mm / 1000.0, seed,
                       sim_settings=sim_settings, controller_settings=controller_settings)
    return {"primitive": primitive_name, "mode": controller_name, "error_mm": error_mm, "seed": seed,
            "sensor_rate_hz": rate_hz, "command_delay_s": delay_s, "force_gain_mps_per_n": gain,
            "success": bool(result.success), "failure_label": result.failure_label,
            "peak_force_n": float(result.peak_force_n)}


def summarise(records):
    groups = collections.OrderedDict()
    for record in records:
        key = (record["sensor_rate_hz"], record["command_delay_s"], record["force_gain_mps_per_n"])
        groups.setdefault(key, []).append(record)
    print(f"{'rate Hz':>7s} {'delay ms':>8s} {'k_f':>8s} | "
          f"{'block hybrid':>12s} {'block vel':>9s} {'lever hybrid':>12s} {'lever vel':>9s} | "
          f"{'peak N (hyb)':>12s}  hybrid failures")
    for (rate_hz, delay_s, gain), rows in groups.items():
        cells = []
        for primitive_name in PRIMITIVE_NAMES:
            for controller_name in CONTROLLER_NAMES:
                subset = [row for row in rows if row["primitive"] == primitive_name and row["mode"] == controller_name]
                cells.append(f"{sum(row['success'] for row in subset)}/{len(subset)}")
        hybrid_rows = [row for row in rows if row["mode"] == "hybrid"]
        peak_n = np.median([row["peak_force_n"] for row in hybrid_rows])
        failures = collections.Counter(
            f"{row['primitive']} {row['error_mm']:+.0f}mm {row['failure_label']}"
            for row in hybrid_rows if not row["success"])
        failure_text = ", ".join(f"{label} x{count}" for label, count in failures.most_common(4))
        print(f"{rate_hz:7.0f} {1e3 * delay_s:8.0f} {gain:8.5f} | {cells[0]:>12s} {cells[1]:>9s} "
              f"{cells[2]:>12s} {cells[3]:>9s} | {peak_n:12.1f}  {failure_text}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rates", type=float, nargs="+", default=[50.0, 100.0, 250.0, 500.0])
    parser.add_argument("--delays-ms", type=float, nargs="+", default=[8.0, 16.0, 24.0, 40.0])
    parser.add_argument("--gains", type=float, nargs="+", default=[0.0005])
    parser.add_argument("--trials", type=int, default=10, help="per primitive, controller and error")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None)
    arguments = parser.parse_args()

    jobs = []
    for rate_hz in arguments.rates:
        for delay_ms in arguments.delays_ms:
            for gain in arguments.gains:
                for primitive_name in PRIMITIVE_NAMES:
                    for controller_name in CONTROLLER_NAMES:
                        for error_mm in ERRORS_MM:
                            for seed in range(arguments.trials):
                                jobs.append((primitive_name, controller_name, error_mm, seed,
                                             rate_hz, delay_ms / 1000.0, gain))
    records = []
    if arguments.workers <= 1:
        for job in jobs:
            records.append(run_one(job))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=arguments.workers) as pool:
            for record in pool.map(run_one, jobs, chunksize=4):
                records.append(record)
    summarise(records)

    output_dir = arguments.output_dir
    if output_dir is None:
        from magpie_control import config
        output_dir = pathlib.Path(config.value("paths.data")).expanduser() / "hybrid"
    now = datetime.datetime.now()
    run_dir = output_dir / now.strftime("%Y-%m-%d")
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = run_dir / f"sensitivity_{now.strftime('%H%M%S')}.json"
    output_path.write_text(json.dumps({"arguments": {key: str(value) for key, value in vars(arguments).items()},
                                       "trials": records}, indent=1), encoding="utf-8")
    print(f"wrote {len(records)} trials to {output_path}")


if __name__ == "__main__":
    main()
