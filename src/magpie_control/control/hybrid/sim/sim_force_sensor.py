"""SimForceSensor: the wrist ATI, read from a MuJoCo force sensor.

MuJoCo's force sensor between the carriage and the tool reads minus the
external force on the tool, plus the tool's weight (checked 2026-12-01: a
+3 N push along y reads -3 N). zero() removes the weight like the ATI's bias,
and the sign is flipped so read_contact_force_base_n() returns the force the
outside world applies to the tool, which is what the controller expects.

New samples arrive at sensor_rate_hz with Gaussian noise; between samples the
last one is held, as a request-response sensor polled faster than its rate
would give.
"""
import numpy as np

SENSOR_NAME = "tool_force"


class SimForceSensor:
    def __init__(self, sim_robot, random_seed=0):
        self.robot = sim_robot
        settings = sim_robot.settings
        self._sample_period_s = 1.0 / settings.sensor_rate_hz
        self._noise_std_n = settings.sensor_noise_std_n
        self._random = np.random.default_rng(random_seed)
        sensor = sim_robot.model.sensor(SENSOR_NAME)
        self._address = sensor.adr[0]
        self._site = sensor.objid[0]
        self._bias_n = np.zeros(3)
        self._held_sample_n = np.zeros(3)
        self._next_sample_time_s = 0.0

    def _raw_external_force_base_n(self):
        data = self.robot.data
        reading_site_frame = data.sensordata[self._address:self._address + 3]
        site_rotation = data.site_xmat[self._site].reshape(3, 3)
        return -(site_rotation @ reading_site_frame)

    def zero(self):
        self._bias_n = self._raw_external_force_base_n()
        self._held_sample_n = np.zeros(3)
        self._next_sample_time_s = self.robot.time_s

    def read_contact_force_base_n(self):
        now_s = self.robot.time_s
        if now_s >= self._next_sample_time_s:
            noise_n = self._random.normal(0.0, self._noise_std_n, size=3)
            self._held_sample_n = self._raw_external_force_base_n() - self._bias_n + noise_n
            self._next_sample_time_s = now_s + self._sample_period_s
        return self._held_sample_n.copy()
