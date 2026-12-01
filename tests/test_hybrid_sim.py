"""Stage 1 M2: the force tests in MuJoCo (design doc, milestone M2 checks).

- holds 5 N +/- 1 N into the table;
- slides 10 cm at 10 mm/s holding 5 N +/- 1 N, on a straight path, in base
  axes and with the task frame turned 45 deg about z;
- a 0 N force axis gives way under a push (velocity control does not);
- a 3 N force limit aborts a 5 N hold and leaves speedL at zero.

Skipped where the sim extra (mujoco) is not installed.
"""
import numpy as np
import pytest

pytest.importorskip("mujoco")

from magpie_control.control.hybrid.sim import force_scenarios  # noqa: E402

FORCE_SETPOINT_N = 5.0
FORCE_TOLERANCE_N = 1.0
HOLD_SETTLE_S = 3.0
SLIDE_TRANSIENT_S = 0.5
MAX_OFF_LINE_M = 0.001
SLIDE_DISTANCE_M = 0.10
SIDE_PUSH_N = 2.0


def samples_after(log, seconds, control_rate_hz=125.0):
    return int(round(seconds * control_rate_hz))


def test_holds_five_newtons_into_the_table():
    log = force_scenarios.hold_force(FORCE_SETPOINT_N, duration_s=6.0)
    held_n = log.applied_force_task_n[samples_after(log, HOLD_SETTLE_S):, 0]
    assert np.all(np.abs(held_n - FORCE_SETPOINT_N) <= FORCE_TOLERANCE_N)
    assert abs(np.mean(held_n) - FORCE_SETPOINT_N) < 0.2


@pytest.mark.parametrize("yaw_deg", [0.0, 45.0])
def test_slides_ten_centimetres_on_a_straight_path_while_holding_force(yaw_deg):
    """A 2 N side push during the slide: the velocity-controlled side axis holds the line."""
    result = force_scenarios.slide_while_holding(
        FORCE_SETPOINT_N, distance_m=SLIDE_DISTANCE_M, speed_mps=0.010, yaw_rad=np.radians(yaw_deg),
        side_push_n=SIDE_PUSH_N)
    held_n = result.slide_log.applied_force_task_n[samples_after(result.slide_log, SLIDE_TRANSIENT_S):, 0]
    assert np.all(np.abs(held_n - FORCE_SETPOINT_N) <= FORCE_TOLERANCE_N)
    assert result.distance_m == pytest.approx(SLIDE_DISTANCE_M, rel=0.05)
    assert result.max_off_line_m < MAX_OFF_LINE_M


@pytest.mark.parametrize("yaw_deg", [0.0, 45.0])
def test_straight_path_check_catches_a_force_controlled_side_axis(yaw_deg):
    """Negative control: the same push with the side axis force controlled must fail the check."""
    result = force_scenarios.slide_while_holding(
        FORCE_SETPOINT_N, distance_m=SLIDE_DISTANCE_M, speed_mps=0.010, yaw_rad=np.radians(yaw_deg),
        side_push_n=SIDE_PUSH_N, side_axis_force_controlled=True)
    assert result.max_off_line_m > 5.0 * MAX_OFF_LINE_M


def test_zero_newton_axis_gives_way_under_a_push():
    _, force_displacement_m = force_scenarios.give_way_under_push(push_n=3.0, duration_s=4.0)
    _, velocity_displacement_m = force_scenarios.give_way_under_push(
        push_n=3.0, duration_s=4.0, force_controlled=False)
    assert force_displacement_m[1] > 0.004                  # moved with the push
    assert abs(force_displacement_m[0]) < 0.0005            # held on the velocity axes
    assert abs(force_displacement_m[2]) < 0.0005
    assert abs(velocity_displacement_m[1]) < 0.0005         # velocity control holds still


def test_force_limit_aborts_and_leaves_speedl_at_zero():
    abort, rig = force_scenarios.force_limit_abort(force_limit_n=3.0, force_n=FORCE_SETPOINT_N)
    assert abort is not None
    assert "force" in abort.reason
    np.testing.assert_allclose(rig.robot.last_commanded_velocity_mps, 0.0)
    rig.robot.settle(0.2)                                    # past the command delay
    position_before_m = rig.robot.fingertip_position_m()
    rig.robot.settle(0.5)
    np.testing.assert_allclose(rig.robot.fingertip_position_m(), position_before_m, atol=1e-5)
