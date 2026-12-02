"""What one recorded VLA episode contains: the per-frame state vector and the phase/task labels.

- State (formerly recording/state_builder.py): STATE_NAMES / STATE_DIM, build_state() with a
  live wrist_fz (V1 recorded it as all zeros), wrist_fz_from_wrench(), fz_is_live(),
  WrenchCapture.
- Labels (formerly recording/episode_meta.py): PHASES, the fixed phase vocabulary, and
  EpisodeMeta, which tags each frame with a phase and the episode with its task string.
"""
from __future__ import annotations

import time

import numpy as np

STATE_NAMES = ['x', 'y', 'z', 'rx', 'ry', 'rz', 'grip_mm', 'grip_force', 'wrist_fz']
STATE_DIM = len(STATE_NAMES)
_WRIST_FZ_IDX = STATE_NAMES.index('wrist_fz')


def build_state(tcp_vec, grip_mm, grip_force, wrist_fz):
    """Assemble the 9-dim observation state as float32.

    tcp_vec    : (6,) [x,y,z,rx,ry,rz] TCP pose (rotvec), robot frame
    grip_mm    : gripper aperture in mm (node.gs.position)
    grip_force : gripper force in N (node.gs.force)
    wrist_fz   : vertical wrist force in N (wrench.force.z) — REAL, not 0.0
    """
    tcp = np.asarray(tcp_vec, dtype=np.float32).reshape(-1)
    if tcp.shape[0] != 6:
        raise ValueError(f'tcp_vec must be length 6, got {tcp.shape[0]}')
    return np.array([*tcp,
                     float(grip_mm), float(grip_force), float(wrist_fz)],
                    dtype=np.float32)


def wrist_fz_from_wrench(wrench_msg, default=0.0):
    """Extract vertical force from a geometry_msgs/WrenchStamped (or None).

    Returns `default` when no reading is available yet, so a late-arriving FT
    node degrades to V1 behavior instead of crashing — but a warning-worthy
    all-zero episode is now detectable (see fz_is_live)."""
    if wrench_msg is None:
        return float(default)
    return float(wrench_msg.wrench.force.z)


def fz_is_live(state_frames, eps=1e-3):
    """Guard against silently re-shipping the V1 all-zero bug.

    Given the stacked (T, 9) states of an episode, return True only if wrist_fz
    actually VARIES — a dead/unsubscribed FT sensor reads a constant (usually
    0), which is exactly the V1 failure. Call this at end_episode and refuse to
    keep episodes whose fz channel is flat if the sensor is meant to be on.
    """
    arr = np.asarray(state_frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != STATE_DIM or arr.shape[0] < 3:
        return False
    return float(arr[:, _WRIST_FZ_IDX].std()) > eps


class WrenchCapture:
    """Mixin/helper: subscribe to /ft_sensor/wrench and cache the latest Fz.

    Attach to the collection node. Kept import-light: the caller passes the
    already-imported message type so this file has no hard ROS dependency.

        from geometry_msgs.msg import WrenchStamped
        node.ft = WrenchCapture(node, WrenchStamped)
        ...
        fz = node.ft.fz            # latest vertical force, or 0.0 before first msg
    """

    def __init__(self, node, wrench_msg_type, topic='/ft_sensor/wrench'):
        self._msg = None
        self.node = node
        node.create_subscription(wrench_msg_type, topic, self._cb, 10)

    def _cb(self, msg):
        self._msg = msg

    @property
    def fz(self):
        return wrist_fz_from_wrench(self._msg)

    @property
    def has_reading(self):
        return self._msg is not None


# Canonical phase vocabulary — keep STABLE across V2; downstream training
# depends on these exact strings. Order documents the nominal sequence.
PHASES = (
    'idle',        # before the first manipulation move
    'approach',    # move-above + travel toward the object
    'center',      # visual centering / re-localise at grasp angle
    'descend',     # lowering to grasp height
    'squeeze',     # DeliGrasp force ramp / close
    'lift',        # incremental lift + verify
    'transport',   # carrying to the place target
    'place',       # guarded-Fz set-down
    'release',     # open + retreat
    'recover',     # any recovery/retry path
)
_PHASE_IDX = {p: i for i, p in enumerate(PHASES)}


class EpisodeMeta:
    def __init__(self, task: str, object_name: str, instance_id: str = ''):
        self.task = task
        self.object_name = object_name
        self.instance_id = instance_id      # e.g. 'strawberry_2' for E2 rotation
        self._phase = 'idle'
        self._t0 = time.time()
        self._transitions: list[tuple[float, str]] = [(0.0, 'idle')]

    @property
    def phase(self) -> str:
        return self._phase

    def set_phase(self, phase: str) -> None:
        if phase not in _PHASE_IDX:
            raise ValueError(f'unknown phase {phase!r}; add to PHASES deliberately, '
                             'not ad hoc — downstream training keys on these strings')
        if phase != self._phase:
            self._phase = phase
            self._transitions.append((round(time.time() - self._t0, 3), phase))

    def frame(self) -> dict:
        """Per-frame dict to merge into the recorder's frame metadata."""
        return {'phase': self._phase, 'phase_idx': _PHASE_IDX[self._phase]}

    def finish(self, success: bool) -> dict:
        """Episode-level record for the attempts ledger."""
        return {
            'task': self.task,
            'object': self.object_name,
            'instance_id': self.instance_id,
            'success': bool(success),
            'phase_transitions': self._transitions,
            'phases_visited': [p for _, p in self._transitions],
        }
