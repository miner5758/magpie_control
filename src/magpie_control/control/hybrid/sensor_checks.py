"""M5: checks on the wrist ATI and the loop timing with it, on the arm.

Design doc, M5: read the ATI at 250 Hz and then 500 Hz for 60 s with no
dropped readings; time speedL with the sensor in the loop; press the
fingertip by hand along +/-x, +/-y, +/-z to confirm the signs; feed the
measured rate and noise back into the MuJoCo settings.

The arithmetic lives here so it is tested offline (tests/test_sensor_checks.py,
against a fake NetFT server); tools/experiments/hybrid/m5_sensor.py runs it.
"""
import dataclasses

import numpy as np

PRESS_DIRECTIONS = {
    "+x": np.array([1.0, 0.0, 0.0]),
    "-x": np.array([-1.0, 0.0, 0.0]),
    "+y": np.array([0.0, 1.0, 0.0]),
    "-y": np.array([0.0, -1.0, 0.0]),
    "+z": np.array([0.0, 0.0, 1.0]),
    "-z": np.array([0.0, 0.0, -1.0]),
}
MIN_PRESS_FORCE_N = 2.0
MIN_ALIGNMENT = 0.9          # cosine between the reading and the pressed direction


@dataclasses.dataclass
class RateResult:
    requested_hz: float
    seconds: float
    reads: int
    dropped: int
    stale_replies_discarded: int
    achieved_hz: float
    max_gap_ms: float
    noise_std_n: tuple           # per axis, at rest after zeroing

    @property
    def passed(self):
        return self.dropped == 0

    @property
    def suggested_sim_noise_std_n(self):
        return float(np.mean(self.noise_std_n))


def measure_rate(sensor, timer, seconds, clock):
    """Read as fast as timer allows for seconds. The sensor must be zeroed and at rest."""
    readings = []
    read_times_s = []
    start_s = clock()
    while clock() - start_s < seconds:
        readings.append(sensor.read_contact_force_base_n())
        read_times_s.append(clock())
        timer.wait()
    summary = sensor.drop_summary()
    gaps_s = np.diff(read_times_s)
    elapsed_s = read_times_s[-1] - read_times_s[0]
    return RateResult(
        requested_hz=1.0 / timer.period_s,
        seconds=seconds,
        reads=summary["reads"],
        dropped=summary["dropped"],
        stale_replies_discarded=summary["stale_replies_discarded"],
        achieved_hz=float((len(read_times_s) - 1) / elapsed_s),
        max_gap_ms=float(1e3 * gaps_s.max()),
        noise_std_n=tuple(float(value) for value in np.std(readings, axis=0)),
    )


@dataclasses.dataclass
class PressResult:
    direction: str
    force_base_n: np.ndarray
    passed: bool
    detail: str


def judge_press(direction, force_base_n):
    """Pushing the tool toward +x must read as a force on the tool along +x."""
    expected = PRESS_DIRECTIONS[direction]
    magnitude_n = float(np.linalg.norm(force_base_n))
    if magnitude_n < MIN_PRESS_FORCE_N:
        return PressResult(direction, force_base_n, False,
                           f"only {magnitude_n:.1f} N read; press harder (at least {MIN_PRESS_FORCE_N} N)")
    alignment = float(expected @ force_base_n) / magnitude_n
    passed = alignment > MIN_ALIGNMENT
    return PressResult(direction, force_base_n, passed,
                       f"read {np.round(force_base_n, 2).tolist()} N ({magnitude_n:.1f} N), "
                       f"alignment with {direction} {alignment:+.2f}")


@dataclasses.dataclass
class MountingFit:
    sensor_rotation_flange: np.ndarray
    force_sign: float
    residual_n: float


def fit_mounting(pressed_directions, sensor_readings_n, flange_rotation):
    """Work out sensor_rotation_flange and force_sign from hand presses.

    The adapter computes force_base = sign * R_flange @ M.T @ f_sensor, with M
    (sensor_rotation_flange) a rotation and sign +/-1. Each press says the
    world pushed the tool along a known base direction d with some magnitude;
    the reading's direction must match. Fit A = sign * R_flange @ M.T by
    orthogonal Procrustes on unit vectors, then split it: det(A) < 0 means
    sign = -1.
    """
    targets = []
    measured = []
    for direction, reading_n in zip(pressed_directions, sensor_readings_n):
        reading_n = np.asarray(reading_n, dtype=float)
        targets.append(PRESS_DIRECTIONS[direction])
        measured.append(reading_n / np.linalg.norm(reading_n))
    targets = np.array(targets)
    measured = np.array(measured)
    left, _, right = np.linalg.svd(targets.T @ measured)
    fitted = left @ right                    # orthogonal; may be a reflection
    force_sign = 1.0
    if np.linalg.det(fitted) < 0.0:
        force_sign = -1.0
        fitted = -fitted
    sensor_rotation_flange = (np.asarray(flange_rotation, dtype=float).T @ fitted).T
    residual_n = float(np.max(np.linalg.norm(targets - force_sign * measured @ fitted.T, axis=1)))
    return MountingFit(sensor_rotation_flange, force_sign, residual_n)
