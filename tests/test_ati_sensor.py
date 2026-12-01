"""Stage 1 M5: the ATI adapter (control/hybrid/ati_sensor.py) against a fake NetFT server.

The real OptoForce class talks to a UDP server on localhost that speaks the
NetFT reply format, so the protocol, the frame, the sign, the bias and the
handling of lost and late replies are all checked without the sensor.
"""
import sys
import time

import numpy as np
import pytest

from fake_netft import FakeNetFT
from magpie_control.control.hybrid.ati_sensor import AtiForceSensor, AtiSettings, SensorDropout
from magpie_control.hardware.ft_sensor import OptoForce

TICK_S = 0.008
# The logic tests use a generous read timeout: on a loaded Windows machine the
# fake server's thread is not always scheduled within 4 ms, which would count
# ordinary replies as lost. Latency itself is tested on Linux only (below).
LOGIC_READ_TIMEOUT_S = 0.05
FLANGE_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])   # tool pointing down
QUARTER_TURN_ABOUT_Z = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def settings(**changes):
    values = dict(ip_address="127.0.0.1", port=0, rate_hz=250, read_timeout_s=LOGIC_READ_TIMEOUT_S,
                  max_consecutive_drops=5, bias_samples=20,
                  sensor_rotation_flange=tuple(map(tuple, np.eye(3))), force_sign=1.0)
    values.update(changes)
    return AtiSettings(**values)


def identity_rotation():
    return np.eye(3)


def flange_down():
    return FLANGE_DOWN


@pytest.fixture
def netft():
    server = FakeNetFT()
    yield server
    server.close()


def connect(server, ati_settings, flange_rotation=identity_rotation):
    opto_force = OptoForce(ip_address=server.address[0], port=server.address[1], poll_rate=ati_settings.rate_hz)
    opto_force.connect()
    return AtiForceSensor(opto_force, ati_settings, flange_rotation)


def test_settings_load_from_config():
    loaded = AtiSettings.from_config()
    assert loaded.read_timeout_s < 0.008                     # fits in a 125 Hz tick
    assert np.asarray(loaded.sensor_rotation_flange).shape == (3, 3)


def test_reading_before_zero_is_refused(netft):
    sensor = connect(netft, settings())
    with pytest.raises(RuntimeError, match="zero"):
        sensor.read_contact_force_base_n()


def test_zero_removes_the_resting_reading(netft):
    netft.force_n = (0.3, -0.2, 1.5)                          # tool weight and offsets
    sensor = connect(netft, settings())
    bias_n = sensor.zero()
    np.testing.assert_allclose(bias_n, [0.3, -0.2, 1.5], atol=1e-4)
    np.testing.assert_allclose(sensor.read_contact_force_base_n(), 0.0, atol=1e-4)
    netft.force_n = (0.3, -0.2, 6.5)                          # a 5 N push along sensor z
    np.testing.assert_allclose(sensor.read_contact_force_base_n(), [0.0, 0.0, 5.0], atol=1e-4)


def test_reading_is_rotated_into_the_base_frame(netft):
    sensor = connect(netft, settings(), flange_rotation=flange_down)
    sensor.zero()
    netft.force_n = (1.0, 2.0, 3.0)
    np.testing.assert_allclose(sensor.read_contact_force_base_n(), FLANGE_DOWN @ [1.0, 2.0, 3.0], atol=1e-4)


def test_sensor_mounting_rotation_is_applied(netft):
    """sensor_rotation_flange rows are the sensor axes in the flange frame."""
    mount = settings(sensor_rotation_flange=tuple(map(tuple, QUARTER_TURN_ABOUT_Z)))
    sensor = connect(netft, mount)
    sensor.zero()
    netft.force_n = (1.0, 0.0, 0.0)                          # along the sensor's x axis
    np.testing.assert_allclose(sensor.read_contact_force_base_n(), QUARTER_TURN_ABOUT_Z.T @ [1.0, 0.0, 0.0],
                               atol=1e-4)


def test_force_sign_flips_the_reading(netft):
    sensor = connect(netft, settings(force_sign=-1.0))
    sensor.zero()
    netft.force_n = (0.0, 0.0, 4.0)
    np.testing.assert_allclose(sensor.read_contact_force_base_n(), [0.0, 0.0, -4.0], atol=1e-4)


def test_a_lost_reply_holds_the_last_reading_and_is_counted(netft):
    sensor = connect(netft, settings())
    sensor.zero()
    netft.force_n = (0.0, 0.0, 2.0)
    first_n = sensor.read_contact_force_base_n()
    netft.drop_requests.add(netft.request_count)
    netft.force_n = (0.0, 0.0, 9.0)
    held_n = sensor.read_contact_force_base_n()
    np.testing.assert_allclose(held_n, first_n)
    assert sensor.drop_summary()["dropped"] == 1


@pytest.mark.skipif(sys.platform == "win32",
                    reason="Windows timers tick every ~15.6 ms, so a 4 ms socket timeout can overrun; "
                           "the loop runs on the Linux robot PC")
def test_a_lost_reply_costs_less_than_one_tick(netft):
    sensor = connect(netft, settings(read_timeout_s=0.004))
    sensor.zero()
    netft.drop_requests.add(netft.request_count)
    start_s = time.perf_counter()
    sensor.read_contact_force_base_n()
    assert time.perf_counter() - start_s < TICK_S


def test_too_many_lost_replies_in_a_row_raise(netft):
    sensor = connect(netft, settings(max_consecutive_drops=3))
    sensor.zero()
    first = netft.request_count
    netft.drop_requests.update(range(first, first + 10))
    with pytest.raises(SensorDropout):
        for _ in range(10):
            sensor.read_contact_force_base_n()


def test_a_late_reply_does_not_leave_the_readings_behind(netft):
    """Fz carries the request index: after one late reply, readings must catch up."""
    sensor = connect(netft, settings())
    sensor.zero()
    netft.encode_request_number = True
    late_index = netft.request_count + 2
    # Arrives after its read timed out but before the next request, as a
    # reply a few ms late would on the arm (all times scaled up for Windows).
    netft.late_requests[late_index] = 1.5 * LOGIC_READ_TIMEOUT_S
    readings = []
    for _ in range(8):
        readings.append(sensor.read_contact_force_base_n()[2])
        time.sleep(2.0 * LOGIC_READ_TIMEOUT_S)
    latest_request = netft.request_count - 1
    assert readings[-1] == pytest.approx(latest_request, abs=1e-3)
    assert readings[-2] == pytest.approx(latest_request - 1, abs=1e-3)
