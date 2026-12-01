"""The wrist ATI Mini45 as HybridController's force sensor (stage 1, M5).

Wraps hardware/ft_sensor.py's OptoForce (NetFT over UDP, request-response:
one request per reading), without editing it, and adds what the inner loop
needs:

- a short socket timeout. OptoForce leaves 50 ms after connect(), which would
  stall a 125 Hz tick (8 ms) for six periods on a single lost reply;
- the frame. Readings come in the sensor frame. The tool orientation never
  changes during a stage 1 run, so the sensor-to-base rotation is taken once,
  at zero(), from the flange orientation and the sensor's mounting rotation;
- the sign. read_contact_force_base_n() must return the force the outside
  world applies to the tool. Whether the ATI reports that or its opposite is
  set by force_sign in config and checked by hand in M5 (press +x, read +x);
- a software bias: zero() averages readings at rest and subtracts them, which
  also removes the tool's weight (orientation is fixed, so it stays valid);
- dropped readings. A lost reply keeps the last good reading and is counted.
  Before every request, replies already queued (late answers to earlier
  requests) are discarded, so a late reply cannot shift every later reading
  by one. Too many drops in a row raises SensorDropout, which makes the
  controller stop the arm (every exception does).
"""
import dataclasses
import socket

import numpy as np

from magpie_control import config
from magpie_control.hardware.ft_sensor import RESPONS_SZ as RESPONSE_SIZE


class SensorDropout(RuntimeError):
    """The force sensor stopped answering; the loop must not run blind."""


@dataclasses.dataclass(frozen=True)
class AtiSettings:
    ip_address: str
    port: int
    rate_hz: int
    read_timeout_s: float
    max_consecutive_drops: int
    bias_samples: int
    sensor_rotation_flange: tuple       # 3x3, rows: sensor axes in the flange frame
    force_sign: float

    @classmethod
    def from_config(cls):
        section = "hybrid.ati"
        rotation = np.asarray(config.value(f"{section}.sensor_rotation_flange"), dtype=float)
        return cls(
            ip_address=str(config.value(f"{section}.ip_address")),
            port=int(config.value(f"{section}.port")),
            rate_hz=int(config.value(f"{section}.rate_hz")),
            read_timeout_s=float(config.value(f"{section}.read_timeout_s")),
            max_consecutive_drops=int(config.value(f"{section}.max_consecutive_drops")),
            bias_samples=int(config.value(f"{section}.bias_samples")),
            sensor_rotation_flange=tuple(tuple(row) for row in rotation),
            force_sign=float(config.value(f"{section}.force_sign")),
        )


class AtiForceSensor:
    """read_contact_force_base_n() and zero(), as HybridController expects.

    opto_force: a connected hardware.ft_sensor.OptoForce (or anything with
    recv_datum() and sock_r). flange_rotation: a function returning the
    current 3x3 flange rotation in the base frame (UR5FingertipRobot reads it
    from get_tcp_pose()); it is called once per zero().
    """

    def __init__(self, opto_force, settings, flange_rotation):
        self.opto_force = opto_force
        self.settings = settings
        self._flange_rotation = flange_rotation
        self._sensor_rotation_flange = np.asarray(settings.sensor_rotation_flange, dtype=float)
        opto_force.sock_r.settimeout(settings.read_timeout_s)
        self._bias_n = np.zeros(3)
        self._sensor_to_base = None
        self._last_force_sensor_n = np.zeros(3)
        self.reads = 0
        self.dropped_reads = 0
        self.discarded_stale_replies = 0
        self._consecutive_drops = 0

    def _read_sensor_frame_n(self):
        """One reading in the sensor frame, or None if the reply was lost."""
        self.discarded_stale_replies += self._discard_queued_replies()
        try:
            datum = self.opto_force.recv_datum()
        except socket.timeout:
            datum = []
        self.reads += 1
        if len(datum) < 3:
            self.dropped_reads += 1
            self._consecutive_drops += 1
            if self._consecutive_drops > self.settings.max_consecutive_drops:
                raise SensorDropout(f"{self._consecutive_drops} force readings in a row were lost")
            return None
        self._consecutive_drops = 0
        return np.asarray(datum[:3], dtype=float)

    def _discard_queued_replies(self):
        """Drop replies already waiting, without blocking, before sending a request.

        Anything queued is a reply to an earlier request that arrived after its
        read timed out. Read now, it would be taken as the answer to the next
        request and every later reading would be one behind (caught by the
        fake-NetFT test). Returns how many were dropped.
        """
        sock = self.opto_force.sock_r
        discarded = 0
        sock.settimeout(0.0)
        try:
            while True:
                sock.recv(RESPONSE_SIZE)
                discarded += 1
        except (BlockingIOError, socket.timeout, OSError):
            pass
        finally:
            sock.settimeout(self.settings.read_timeout_s)
        return discarded

    def zero(self):
        """Bias at rest and fix the sensor-to-base rotation. Call at the start pose, out of contact."""
        readings = []
        attempts = 0
        while len(readings) < self.settings.bias_samples:
            attempts += 1
            if attempts > 3 * self.settings.bias_samples:
                raise SensorDropout(f"only {len(readings)} of {self.settings.bias_samples} bias readings arrived")
            reading = self._read_sensor_frame_n()
            if reading is not None:
                readings.append(reading)
        self._bias_n = np.mean(readings, axis=0)
        self._last_force_sensor_n = np.zeros(3)
        flange_rotation = np.asarray(self._flange_rotation(), dtype=float)
        # sensor_rotation_flange rows are the sensor axes in the flange frame,
        # so a sensor-frame vector f is (sensor_rotation_flange.T @ f) in the flange frame.
        self._sensor_to_base = flange_rotation @ self._sensor_rotation_flange.T
        return self._bias_n.copy()

    def read_contact_force_base_n(self):
        if self._sensor_to_base is None:
            raise RuntimeError("zero() the force sensor at the start pose before reading it")
        reading = self._read_sensor_frame_n()
        if reading is not None:
            self._last_force_sensor_n = reading - self._bias_n
        return self.settings.force_sign * (self._sensor_to_base @ self._last_force_sensor_n)

    def last_sensor_frame_reading_n(self):
        """The last good reading in the sensor's own frame, bias removed (for the M5 mounting fit)."""
        return self._last_force_sensor_n.copy()

    def drop_summary(self):
        return {"reads": self.reads, "dropped": self.dropped_reads,
                "stale_replies_discarded": self.discarded_stale_replies}
