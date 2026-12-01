"""Stage 1 M2/M6 force tests: hold, slide, push-to-give-way, force-limit abort.

    python tools/experiments/hybrid/force_tests.py --backend sim --test all
    python tools/experiments/hybrid/force_tests.py --backend sim --test slide --yaw-deg 45

--backend sim runs MuJoCo (pip install -e .[sim]). --backend robot is M6: it
is refused until the ATI adapter exists (M5), and even then sends nothing to
the arm without --live (design doc, "Safety rules").
"""
import argparse
import sys

import numpy as np

TESTS = ("hold", "slide", "push", "abort", "all")


def report_hold(force_scenarios, arguments):
    log = force_scenarios.hold_force(arguments.force_n, duration_s=6.0)
    held_n = log.applied_force_task_n[int(3.0 * 125):, 0]
    print(f"hold {arguments.force_n:.1f} N: after 3 s min {held_n.min():.2f} N, "
          f"max {held_n.max():.2f} N, mean {held_n.mean():.3f} N")


def report_slide(force_scenarios, arguments):
    for side_axis_force_controlled in (False, True):
        result = force_scenarios.slide_while_holding(
            arguments.force_n, distance_m=0.10, speed_mps=0.010, yaw_rad=np.radians(arguments.yaw_deg),
            side_push_n=2.0, side_axis_force_controlled=side_axis_force_controlled)
        held_n = result.slide_log.applied_force_task_n[int(0.5 * 125):, 0]
        side_label = "velocity"
        if side_axis_force_controlled:
            side_label = "0 N force (negative control)"
        print(f"slide at {arguments.yaw_deg:.0f} deg, 2 N side push, side axis {side_label}: "
              f"{1e3 * result.distance_m:.1f} mm, max off the line {1e3 * result.max_off_line_m:.3f} mm, "
              f"force {held_n.min():.2f}-{held_n.max():.2f} N")


def report_push(force_scenarios, arguments):
    _, force_displacement_m = force_scenarios.give_way_under_push(push_n=3.0, duration_s=4.0)
    _, velocity_displacement_m = force_scenarios.give_way_under_push(
        push_n=3.0, duration_s=4.0, force_controlled=False)
    print(f"3 N push along +y for 4 s: 0 N force axis moved {1e3 * force_displacement_m[1]:.2f} mm, "
          f"velocity control moved {1e3 * velocity_displacement_m[1]:.2f} mm")


def report_abort(force_scenarios, arguments):
    abort, rig = force_scenarios.force_limit_abort(force_limit_n=3.0, force_n=arguments.force_n)
    if abort is None:
        print("abort: FAILED, the 3 N limit never tripped")
        return
    print(f"abort: {abort.reason}; last speedL {rig.robot.last_commanded_velocity_mps.tolist()}")


REPORTS = {"hold": report_hold, "slide": report_slide, "push": report_push, "abort": report_abort}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("sim", "robot"), default="sim")
    parser.add_argument("--test", choices=TESTS, default="all")
    parser.add_argument("--force-n", type=float, default=5.0)
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="task frame turn about z for --test slide")
    parser.add_argument("--live", action="store_true", help="robot only: actually send commands")
    arguments = parser.parse_args()

    if arguments.backend == "robot":
        sys.exit("--backend robot runs on the arm in M6 (it needs the ATI adapter from M5); nothing was sent.")

    from magpie_control.control.hybrid.sim import force_scenarios
    selected = list(REPORTS)
    if arguments.test != "all":
        selected = [arguments.test]
    for name in selected:
        REPORTS[name](force_scenarios, arguments)


if __name__ == "__main__":
    main()
