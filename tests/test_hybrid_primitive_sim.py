"""Stage 1 M3: both primitives in MuJoCo.

The full evaluation (100 trials per row, model error swept to +/-10 mm) is
tools/experiments/hybrid/run_primitive.py --sweep; it takes minutes. These
tests pin the pieces it relies on, and the cases that must never regress:
both primitives succeed with no abort at zero model error; with the block
10 mm too small in the model the hybrid controller succeeds where the
velocity-only baseline slips; with it 10 mm too big both succeed but hybrid
pushes clearly less hard.

Skipped where the sim extra (mujoco) is not installed.
"""
import numpy as np
import pytest

pytest.importorskip("mujoco")

from magpie_control.control.hybrid.primitives.block_tilt import BlockTilt  # noqa: E402
from magpie_control.control.hybrid.primitives.lever_up import LeverUp  # noqa: E402
from magpie_control.control.hybrid.sim import primitive_trials, scenes  # noqa: E402
from magpie_control.control.hybrid.sim.sim_robot import SimRobot, SimSettings  # noqa: E402

SCENE_CASES = [
    (BlockTilt, scenes.block_tilt_scene_xml),
    (LeverUp, scenes.lever_up_scene_xml),
]


@pytest.mark.parametrize("primitive_class, scene_builder", SCENE_CASES)
def test_scene_places_the_object_at_the_primitive_start_pose(primitive_class, scene_builder):
    primitive = primitive_class.from_config()
    robot = SimRobot(SimSettings.from_config(), 125.0, [0.0, 0.0, 0.3], scene_builder(primitive))
    rotation, _ = robot.object_pose_base()
    assert primitive.object_angle_from_rotation(rotation) == pytest.approx(primitive.start_angle_rad, abs=1e-6)


def test_object_is_held_until_released():
    """The leaning tile would fall flat without the hold weld."""
    primitive = LeverUp.from_config()
    robot = SimRobot(SimSettings.from_config(), 125.0, [0.0, 0.0, 0.3], scenes.lever_up_scene_xml(primitive))
    robot.settle(0.5)
    held_angle_rad = primitive.object_angle_from_rotation(robot.object_pose_base()[0])
    assert held_angle_rad == pytest.approx(primitive.start_angle_rad, abs=np.radians(0.5))
    robot.release_object()
    robot.settle(1.0)
    released_angle_rad = primitive.object_angle_from_rotation(robot.object_pose_base()[0])
    assert released_angle_rad < primitive.start_angle_rad - np.radians(10.0)


@pytest.mark.parametrize("primitive_name", ["block_tilt", "lever_up"])
def test_hybrid_succeeds_with_no_abort_at_zero_model_error(primitive_name):
    result = primitive_trials.run_trial(primitive_name, "hybrid", model_error_m=0.0, random_seed=0)
    assert result.success, result
    assert result.abort_reason == ""
    assert result.peak_force_n < 15.0


def test_hybrid_survives_a_model_error_that_breaks_velocity_only():
    """M3 sweep, 2026-12-01: block 10 mm too small in the model, hybrid 100/100, velocity-only 0/100."""
    hybrid = primitive_trials.run_trial("block_tilt", "hybrid", model_error_m=-0.010, random_seed=0)
    velocity_only = primitive_trials.run_trial("block_tilt", "velocity", model_error_m=-0.010, random_seed=0)
    assert hybrid.success, hybrid
    assert not velocity_only.success
    assert velocity_only.failure_label == "fingertip slipped"


def test_hybrid_pushes_less_hard_when_the_model_is_off():
    """M3 sweep: block 10 mm too big in the model, both succeed; peak 5.4 N hybrid, 8.6 N velocity-only."""
    hybrid = primitive_trials.run_trial("block_tilt", "hybrid", model_error_m=0.010, random_seed=0)
    velocity_only = primitive_trials.run_trial("block_tilt", "velocity", model_error_m=0.010, random_seed=0)
    assert hybrid.success and velocity_only.success
    assert hybrid.peak_force_n < 0.8 * velocity_only.peak_force_n
