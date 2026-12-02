"""Grasp detector interface, the generic Unix-socket detector client, and detector factories.

A detector takes a world-frame point cloud (plus optional colours / target mask) and returns
ranked Grasp poses. The learned detectors run in their own environments and are reached
over a socket or ZMQ; their clients are in perception/server_clients.py, which the
factories (graspgen(), graspgenx(), gsnet(), contact_graspnet()) import when called.
"""
from __future__ import annotations

import abc
import json
import os
import socket
import time
from dataclasses import dataclass, field

import numpy as np

from magpie_control import config as robot_config


@dataclass
class Grasp:
    """A single 6-DOF parallel-jaw grasp in the WORLD frame."""
    pose: np.ndarray            # 4x4 homogeneous TCP target (gripper frame)
    width: float                # opening width at grasp (m)
    score: float                # detector confidence [0, 1] (higher = better)
    approach: np.ndarray = field(default_factory=lambda: np.array([0, 0, -1.]))  # unit approach dir (world)

    def angle_deg(self) -> float:
        """Top-down yaw of the closing axis (deg), for comparison with the PCA angle."""
        x = self.pose[:3, 0]
        return float(np.degrees(np.arctan2(x[1], x[0])) % 180.)


@dataclass
class DetectResult:
    grasps: list                # ranked list[Grasp], best first
    latency_s: float            # wall-clock inference time
    name: str                   # detector name

    @property
    def best(self):
        return self.grasps[0] if self.grasps else None

    @property
    def n(self):
        return len(self.grasps)


class GraspDetector(abc.ABC):
    """Implement detect(); the harness handles timing + metrics."""
    name: str = 'base'

    @abc.abstractmethod
    def _detect(self, points: np.ndarray, colors=None, mask=None,
                tcp=None, intrinsics=None) -> list:
        """Return a ranked list[Grasp] (best first). points: (N,3) world XYZ."""
        ...

    def detect(self, points, colors=None, mask=None, tcp=None,
               intrinsics=None) -> DetectResult:
        t0 = time.time()
        grasps = self._detect(points, colors=colors, mask=mask,
                              tcp=tcp, intrinsics=intrinsics)
        grasps = sorted(grasps, key=lambda g: g.score, reverse=True)
        return DetectResult(grasps=grasps, latency_s=time.time() - t0, name=self.name)

    def available(self) -> bool:
        """True if the detector's backend (model/bridge) is reachable."""
        return True


def benchmark(detectors, scene, repeats: int = 3) -> list:
    """Run each detector on one scene `repeats` times; return rows for a table.

    scene: dict with keys points (N,3), optional colors/mask/tcp/intrinsics.
    """
    rows = []
    for det in detectors:
        if not det.available():
            rows.append(dict(detector=det.name, available=False))
            continue
        lat = []
        res = None
        for _ in range(repeats):
            res = det.detect(scene['points'], colors=scene.get('colors'),
                             mask=scene.get('mask'), tcp=scene.get('tcp'),
                             intrinsics=scene.get('intrinsics'))
            lat.append(res.latency_s)
        rows.append(dict(
            detector=det.name, available=True,
            n_grasps=res.n,
            top_score=round(res.best.score, 3) if res.best else None,
            top_angle_deg=round(res.best.angle_deg(), 1) if res.best else None,
            latency_ms=round(1000 * float(np.median(lat)), 1),
        ))
    return rows


class SocketDetector(GraspDetector):
    def __init__(self, name, sock_path, timeout=30.):
        self.name = name
        self.sock_path = sock_path
        self.timeout = timeout

    def available(self) -> bool:
        return os.path.exists(self.sock_path)

    def _detect(self, points, colors=None, mask=None, tcp=None, intrinsics=None):
        req = {'points': np.asarray(points, float).tolist(),
               'colors': (np.asarray(colors).tolist() if colors is not None else None)}
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(self.timeout)
            s.connect(self.sock_path)
            s.sendall((json.dumps(req) + '\n').encode())
            raw = b''
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                raw += chunk
        d = json.loads(raw.decode().strip())
        if 'error' in d:
            raise RuntimeError(f'{self.name} bridge: {d["error"]}')
        out = []
        for g in d.get('grasps', []):
            out.append(Grasp(
                pose=np.array(g['pose'], dtype=float).reshape(4, 4),
                width=float(g.get('width', 0.05)),
                score=float(g.get('score', 0.0)),
                approach=np.array(g.get('approach', [0, 0, -1.]), dtype=float)))
        return out


# Convenience factories — point at the bridge sockets (created by the install scripts)
def contact_graspnet(sock='/tmp/contact_graspnet.sock'):
    return SocketDetector('contact_graspnet', sock)


def graspgen(host='localhost', port=5556):
    """GraspGen talks ZMQ (not a Unix socket) — its server ships a ZMQ interface."""
    from magpie_control.perception.server_clients import GraspGenZMQ
    return GraspGenZMQ(host=host, port=port)


def graspgenx(host='localhost', port=5557, gripper_name='magpie'):
    """GraspGenX (NVlabs cross-embodiment, ICRA'26) — ONE model, any gripper. Runs the
    MAGPIE gripper zero-shot via the Correll-lab swept-volume def. ZMQ server on 5557."""
    from magpie_control.perception.server_clients import GraspGenXZMQ
    return GraspGenXZMQ(host=host, port=port, gripper_name=gripper_name)


def gsnet(image='gsnet:latest', weights=robot_config.value('paths.gsnet_weights')):  # ~/GSNetModels/graspness_realsense.tar
    """GSNet/graspness (open core of AnyGrasp) runs COLD-START in docker — a one-shot
    `docker run --rm` per grasp, so it never shares VRAM with SAM3. See GSNetDocker."""
    from magpie_control.perception.server_clients import GSNetDocker
    return GSNetDocker(image=image, weights=weights)
