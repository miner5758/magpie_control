"""Stage 1 M5: the wrist ATI and the loop timing with it, on the arm.

    # 1. sensor rate and drops, 60 s each at 250 and 500 Hz (the arm does not move)
    python tools/experiments/hybrid/m5_sensor.py rate --hz 250 500
    # 2. hand-press sign check: follow the prompts (the arm does not move)
    python tools/experiments/hybrid/m5_sensor.py signs
    # 3. loop timing with the sensor read every tick; --live also sends speedL(0)
    python tools/experiments/hybrid/m5_sensor.py loop --seconds 60 [--live]

Stop ur5_node and ft_sensor_node first; the script refuses while ur5_node runs
(for signs and loop, which read or drive the arm) or ft_sensor_node runs (pass
--allow-ft-sensor-node only to test whether two clients can share the box,
an open question in the design doc). Only `loop --live` sends anything to the
arm, and only zero velocity. Results are written as JSON to
<paths.data>/hybrid/<date>/m5_<check>_<time>.json, ready for docs/reports/.
"""
import argparse
import dataclasses
import datetime
import json
import pathlib
import sys
import time

import numpy as np

from magpie_control import config
from magpie_control.control.hybrid import sensor_checks
from magpie_control.control.hybrid.ati_sensor import AtiForceSensor, AtiSettings
from magpie_control.control.hybrid.controller import ControllerSettings
from magpie_control.control.hybrid.robot_backend import (
    PeriodTimer,
    PreflightError,
    RobotBackendSettings,
    check_no_ft_sensor_node,
    check_no_ur5_node,
)

PRESS_HOLD_S = 1.0
PRESS_SAMPLES = 100
STATUS_TEXT = {True: "PASS", False: "FAIL"}
LOOP_MODE_TEXT = {True: "with speedL(0) to the arm", False: "sensor only (no --live)"}


def flange_rotation_reader(robot_ip):
    """Read-only access to the flange orientation (RTDE receive; nothing is sent)."""
    import rtde_receive
    from magpie_control.geometry.poses import pose_vec_to_mtrx

    receiver = rtde_receive.RTDEReceiveInterface(robot_ip)

    def flange_rotation():
        return np.asarray(pose_vec_to_mtrx(receiver.getActualTCPPose()))[:3, :3]

    return flange_rotation


def identity_rotation():
    return np.eye(3)


def connect_sensor(ati_settings, flange_rotation):
    from magpie_control.hardware.ft_sensor import OptoForce
    opto_force = OptoForce(ip_address=ati_settings.ip_address, port=ati_settings.port,
                           poll_rate=ati_settings.rate_hz)
    opto_force.connect()
    return AtiForceSensor(opto_force, ati_settings, flange_rotation)


def save(check_name, payload):
    output_dir = pathlib.Path(config.value("paths.data")).expanduser() / "hybrid"
    now = datetime.datetime.now()
    run_dir = output_dir / now.strftime("%Y-%m-%d")
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"m5_{check_name}_{now.strftime('%H%M%S')}.json"
    path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    print(f"wrote {path}")


def run_rate(arguments, ati_settings):
    results = []
    for rate_hz in arguments.hz:
        settings = dataclasses.replace(ati_settings, rate_hz=int(rate_hz))
        sensor = connect_sensor(settings, identity_rotation)
        print(f"{rate_hz:.0f} Hz: zeroing, then reading for {arguments.seconds:.0f} s. Do not touch the tool.")
        sensor.zero()
        result = sensor_checks.measure_rate(sensor, PeriodTimer(rate_hz), arguments.seconds, time.perf_counter)
        sensor.opto_force.close()
        print(f"[{STATUS_TEXT[result.passed]}] {rate_hz:.0f} Hz: {result.reads} reads, {result.dropped} dropped, "
              f"{result.stale_replies_discarded} late replies discarded, achieved {result.achieved_hz:.1f} Hz, "
              f"max gap {result.max_gap_ms:.1f} ms, noise std {np.round(result.noise_std_n, 3).tolist()} N")
        results.append(dataclasses.asdict(result))
    best = max(results, key=_rate_key)
    print(f"For config/robot.yaml hybrid.sim: sensor_rate_hz: {best['achieved_hz']:.0f}, "
          f"sensor_noise_std_n: {float(np.mean(best['noise_std_n'])):.3f}")
    save("rate", {"results": results})
    return all(result["dropped"] == 0 for result in results)


def _rate_key(result):
    return (result["dropped"] == 0, result["achieved_hz"])


def run_signs(arguments, ati_settings, backend_settings):
    check_no_ur5_node()
    flange_rotation = flange_rotation_reader(backend_settings.robot_ip)
    sensor = connect_sensor(ati_settings, flange_rotation)
    input("Hands off the tool, then press Enter to zero the sensor...")
    sensor.zero()
    print("Use the base frame: the arrows in PolyScope's Move tab show base +x, +y, +z.")
    presses = []
    raw_readings = []
    for direction in sensor_checks.PRESS_DIRECTIONS:
        input(f"Push the fingertip toward base {direction} with about 5 N, keep pushing, and press Enter...")
        readings = []
        raw = []
        for _ in range(PRESS_SAMPLES):
            readings.append(sensor.read_contact_force_base_n())
            raw.append(sensor.last_sensor_frame_reading_n())
            time.sleep(PRESS_HOLD_S / PRESS_SAMPLES)
        result = sensor_checks.judge_press(direction, np.mean(readings, axis=0))
        presses.append(result)
        raw_readings.append(np.mean(raw, axis=0))
        print(f"  [{STATUS_TEXT[result.passed]}] {direction}: {result.detail}")
    fit = sensor_checks.fit_mounting(list(sensor_checks.PRESS_DIRECTIONS), raw_readings, flange_rotation())
    print("Fitted from the presses (paste into config/robot.yaml hybrid.ati if any press failed):")
    print(f"  sensor_rotation_flange: {np.round(fit.sensor_rotation_flange, 3).tolist()}")
    print(f"  force_sign: {fit.force_sign:+.0f}   (worst misfit {fit.residual_n:.2f} of a unit press)")
    save("signs", {"presses": [dataclasses.asdict(press) for press in presses],
                   "fit": dataclasses.asdict(fit)})
    return all(press.passed for press in presses)


def run_loop(arguments, ati_settings, backend_settings, controller_settings):
    robot = None
    ur5 = None
    flange_rotation = identity_rotation
    if arguments.live:
        from magpie_control.control.hybrid.robot_backend import UR5FingertipRobot, preflight
        from magpie_control.hardware.ur5 import UR5_Interface
        check_no_ur5_node()      # before connecting: start() would stop ur5_node's script
        ur5 = UR5_Interface(robotIP=backend_settings.robot_ip)
        ur5.start()
        robot = UR5FingertipRobot(ur5, backend_settings, controller_settings.control_rate_hz)
        flange_rotation = robot.flange_rotation
    try:
        sensor = connect_sensor(ati_settings, flange_rotation)
        if robot is not None:
            preflight(robot, sensor, controller_settings.workspace_min_m, controller_settings.workspace_max_m)
        else:
            sensor.zero()
        timer = PeriodTimer(controller_settings.control_rate_hz)
        read_times_ms = []
        start_s = time.perf_counter()
        while time.perf_counter() - start_s < arguments.seconds:
            read_start_s = time.perf_counter()
            sensor.read_contact_force_base_n()
            read_times_ms.append(1e3 * (time.perf_counter() - read_start_s))
            if robot is not None:
                robot.command_fingertip_velocity(np.zeros(3))
            timer.wait()
    finally:
        if robot is not None:
            robot.stop()
            ur5.stop()
    summary = timer.summary()
    drops = sensor.drop_summary()
    passed = summary["overruns"] == 0 and drops["dropped"] == 0
    print(f"[{STATUS_TEXT[passed]}] loop {LOOP_MODE_TEXT[arguments.live]}: {summary['ticks']} ticks, "
          f"mean {summary['mean_rate_hz']:.1f} Hz, max period {summary['max_period_ms']:.1f} ms, "
          f"overruns {summary['overruns']}; sensor read mean {np.mean(read_times_ms):.2f} ms, "
          f"max {np.max(read_times_ms):.2f} ms; dropped {drops['dropped']} of {drops['reads']}")
    save("loop", {"live": arguments.live, "timer": summary, "drops": drops,
                  "read_ms_mean": float(np.mean(read_times_ms)), "read_ms_max": float(np.max(read_times_ms))})
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=("rate", "signs", "loop"))
    parser.add_argument("--hz", type=float, nargs="+", default=[250.0, 500.0], help="rate: sensor rates to try")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--robot-ip", default=None)
    parser.add_argument("--ati-ip", default=None, help="default: hybrid.ati.ip_address")
    parser.add_argument("--ati-port", type=int, default=None, help="default: hybrid.ati.port")
    parser.add_argument("--live", action="store_true", help="loop only: send speedL(0) every tick")
    parser.add_argument("--allow-ft-sensor-node", action="store_true",
                        help="test whether ft_sensor_node and this script can share the NetFT box")
    arguments = parser.parse_args()

    ati_settings = AtiSettings.from_config()
    if arguments.ati_ip is not None:
        ati_settings = dataclasses.replace(ati_settings, ip_address=arguments.ati_ip)
    if arguments.ati_port is not None:
        ati_settings = dataclasses.replace(ati_settings, port=arguments.ati_port)
    backend_settings = RobotBackendSettings.from_config()
    if arguments.robot_ip is not None:
        backend_settings = dataclasses.replace(backend_settings, robot_ip=arguments.robot_ip)
    try:
        if not arguments.allow_ft_sensor_node:
            check_no_ft_sensor_node()
        if arguments.check == "rate":
            passed = run_rate(arguments, ati_settings)
        elif arguments.check == "signs":
            passed = run_signs(arguments, ati_settings, backend_settings)
        else:
            passed = run_loop(arguments, ati_settings, backend_settings, ControllerSettings.from_config())
    except PreflightError as error:
        sys.exit(f"REFUSED: {error}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
