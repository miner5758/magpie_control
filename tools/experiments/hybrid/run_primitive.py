"""Stage 1 M3: run a primitive, or the evaluation sweep, hybrid against velocity-only.

    # one primitive, a few trials
    python tools/experiments/hybrid/run_primitive.py --primitive block_tilt --controller hybrid --trials 5

    # the M3 evaluation: 100 trials per row, model error swept to +/-10 mm
    python tools/experiments/hybrid/run_primitive.py --sweep --trials 100 --workers 8

Model error shifts the planner's object size and pivot/wall location, never
the simulated scene. Results (one record per trial) go to
<output-dir>/<date>/m3_<time>.json, and a summary table is printed.

--backend robot runs primitives on the arm from M7/M8 and is refused until
then; it will send nothing to the arm without --live. M4's control-path checks
are in m4_control_path.py.
"""
import argparse
import collections
import concurrent.futures
import dataclasses
import datetime
import json
import pathlib
import sys

import numpy as np

PRIMITIVE_NAMES = ("block_tilt", "lever_up")
CONTROLLER_NAMES = ("hybrid", "velocity")
SWEEP_ERRORS_MM = (-10.0, -5.0, 0.0, 5.0, 10.0)


def run_one(job):
    from magpie_control.control.hybrid.sim.primitive_trials import run_trial
    primitive_name, controller_name, model_error_mm, random_seed = job
    result = run_trial(primitive_name, controller_name, model_error_mm / 1000.0, random_seed)
    return dataclasses.asdict(result)


def as_plain(value):
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def summarise(records):
    rows = collections.OrderedDict()
    for record in records:
        key = (record["primitive"], record["mode"], round(1000.0 * record["model_error_m"], 3))
        rows.setdefault(key, []).append(record)
    print(f"{'primitive':11s} {'controller':10s} {'error mm':>8s} {'success':>9s} "
          f"{'median peak N':>13s}  failures")
    for (primitive_name, controller_name, error_mm), row in rows.items():
        successes = sum(1 for record in row if record["success"])
        peak_forces_n = [record["peak_force_n"] for record in row]
        labels = collections.Counter(record["failure_label"] for record in row if not record["success"])
        label_text = ", ".join(f"{label} {count}" for label, count in labels.most_common())
        print(f"{primitive_name:11s} {controller_name:10s} {error_mm:8.1f} {successes:4d}/{len(row):<4d} "
              f"{np.median(peak_forces_n):13.1f}  {label_text}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("sim", "robot"), default="sim")
    parser.add_argument("--primitive", choices=PRIMITIVE_NAMES + ("all",), default="all")
    parser.add_argument("--controller", choices=CONTROLLER_NAMES + ("both",), default="both")
    parser.add_argument("--model-error-mm", type=float, nargs="+", default=[0.0])
    parser.add_argument("--sweep", action="store_true", help=f"model errors {SWEEP_ERRORS_MM} mm")
    parser.add_argument("--trials", type=int, default=1, help="trials per row (primitive, controller, error)")
    parser.add_argument("--seed", type=int, default=0, help="first random seed")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", type=pathlib.Path, default=None,
                        help="default: <paths.data>/hybrid from config/robot.yaml")
    parser.add_argument("--live", action="store_true", help="robot only: actually send commands")
    arguments = parser.parse_args()

    if arguments.backend == "robot":
        sys.exit("--backend robot runs primitives on the arm from M7/M8 (it needs the ATI adapter from M5); "
                 "nothing was sent. The M4 control-path checks are tools/experiments/hybrid/m4_control_path.py.")

    primitive_names = PRIMITIVE_NAMES
    if arguments.primitive != "all":
        primitive_names = (arguments.primitive,)
    controller_names = CONTROLLER_NAMES
    if arguments.controller != "both":
        controller_names = (arguments.controller,)
    errors_mm = arguments.model_error_mm
    if arguments.sweep:
        errors_mm = SWEEP_ERRORS_MM

    # The same seeds for both controllers, so each pair of trials sees the same
    # mass, contact point and sensor noise.
    jobs = []
    for primitive_name in primitive_names:
        for error_mm in errors_mm:
            for controller_name in controller_names:
                for trial in range(arguments.trials):
                    jobs.append((primitive_name, controller_name, float(error_mm), arguments.seed + trial))

    records = []
    if arguments.workers <= 1:
        for job in jobs:
            records.append(run_one(job))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=arguments.workers) as pool:
            for record in pool.map(run_one, jobs, chunksize=4):
                records.append(record)
    records = [{key: as_plain(value) for key, value in record.items()} for record in records]
    summarise(records)

    output_dir = arguments.output_dir
    if output_dir is None:
        from magpie_control import config
        output_dir = pathlib.Path(config.value("paths.data")).expanduser() / "hybrid"
    now = datetime.datetime.now()
    run_dir = output_dir / now.strftime("%Y-%m-%d")
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = run_dir / f"m3_{now.strftime('%H%M%S')}.json"
    output_path.write_text(json.dumps({"arguments": vars(arguments) | {"output_dir": str(output_dir)},
                                       "trials": records}, indent=1), encoding="utf-8")
    print(f"wrote {len(records)} trials to {output_path}")


if __name__ == "__main__":
    main()
