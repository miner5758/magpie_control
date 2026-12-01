"""Stage 1 M5: the sensor-check arithmetic (control/hybrid/sensor_checks.py), offline."""
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fake_netft import FakeNetFT
from magpie_control.control.hybrid import sensor_checks
from magpie_control.control.hybrid.ati_sensor import AtiForceSensor, AtiSettings
from magpie_control.control.hybrid.robot_backend import PeriodTimer
from magpie_control.hardware.ft_sensor import OptoForce

FLANGE_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


def simulated_readings(true_mount, true_sign, flange_rotation, press_force_n=5.0, noise_n=0.0, seed=0):
    """What the ATI would read for each hand press, given the true mounting."""
    generator = np.random.default_rng(seed)
    directions = list(sensor_checks.PRESS_DIRECTIONS)
    readings = []
    for direction in directions:
        force_base_n = press_force_n * sensor_checks.PRESS_DIRECTIONS[direction]
        # Invert the adapter: base = sign * R_flange @ M.T @ f  =>  f = sign * M @ R_flange.T @ base
        reading_n = true_sign * true_mount @ flange_rotation.T @ force_base_n
        readings.append(reading_n + generator.normal(0.0, noise_n, size=3))
    return directions, readings


@pytest.mark.parametrize("true_sign", [1.0, -1.0])
def test_fit_recovers_the_mounting_and_sign(true_sign):
    true_mount = Rotation.from_euler("xyz", [180.0, 0.0, 90.0], degrees=True).as_matrix()
    directions, readings = simulated_readings(true_mount, true_sign, FLANGE_DOWN, noise_n=0.1)
    fit = sensor_checks.fit_mounting(directions, readings, FLANGE_DOWN)
    assert fit.force_sign == true_sign
    np.testing.assert_allclose(fit.sensor_rotation_flange, true_mount, atol=0.05)
    assert fit.residual_n < 0.1


def test_fitted_mounting_makes_every_press_pass():
    true_mount = Rotation.from_euler("z", 37.0, degrees=True).as_matrix()
    directions, readings = simulated_readings(true_mount, -1.0, FLANGE_DOWN)
    fit = sensor_checks.fit_mounting(directions, readings, FLANGE_DOWN)
    for direction, reading_n in zip(directions, readings):
        force_base_n = fit.force_sign * FLANGE_DOWN @ fit.sensor_rotation_flange.T @ reading_n
        assert sensor_checks.judge_press(direction, force_base_n).passed


def test_judge_press_checks_direction_and_size():
    assert sensor_checks.judge_press("+x", np.array([4.0, 0.3, -0.2])).passed
    assert not sensor_checks.judge_press("+x", np.array([-4.0, 0.0, 0.0])).passed      # wrong sign
    assert not sensor_checks.judge_press("+x", np.array([0.0, 4.0, 0.0])).passed       # wrong axis
    weak = sensor_checks.judge_press("+z", np.array([0.0, 0.0, 0.5]))
    assert not weak.passed and "press harder" in weak.detail


def identity():
    return np.eye(3)


def test_rate_measurement_counts_reads_and_drops():
    server = FakeNetFT(force_n=(0.1, 0.2, 0.3))
    try:
        settings = AtiSettings("127.0.0.1", 0, 250, 0.004, 5, 20, tuple(map(tuple, np.eye(3))), 1.0)
        opto_force = OptoForce(ip_address=server.address[0], port=server.address[1], poll_rate=250)
        opto_force.connect()
        sensor = AtiForceSensor(opto_force, settings, identity)
        sensor.zero()
        server.drop_requests.update({server.request_count + 10, server.request_count + 20})
        result = sensor_checks.measure_rate(sensor, PeriodTimer(100.0), seconds=0.5, clock=time.perf_counter)
    finally:
        server.close()
    assert result.dropped == 2
    assert not result.passed
    assert result.reads >= 30
    np.testing.assert_allclose(result.noise_std_n, 0.0, atol=1e-6)    # the fake reads a constant
