"""Clients for the model servers that run outside the main environment: GraspGen, GraspGenX, GSNet, SAM3.

- GraspGenZMQ: GraspGen over ZMQ (port 5556).
- GraspGenXZMQ: GraspGenX over ZMQ (port 5557), MAGPIE gripper.
- GSNetDocker: GSNet run cold-start in a one-shot docker container.
- sam3_query: SAM3 segmentation over its Unix socket (/tmp/sam3.sock).
"""
import base64
import json
import os
import socket as _sock
import subprocess
import tempfile
import time

import cv2
import numpy as np

from magpie_control import config as robot_config
from magpie_control.perception.grasp_detection import Grasp, GraspDetector

try:
    import zmq
    import msgpack
    import msgpack_numpy
    msgpack_numpy.patch()   # one-time global patch; safe to call once at import
except ImportError:
    zmq = msgpack = msgpack_numpy = None


class GraspGenZMQ(GraspDetector):
    name = 'graspgen'

    def __init__(self, host='localhost', port=5556, timeout_ms=60000,
                 num_grasps=64, topk=10, gripper_width=0.08):
        # num_grasps kept low (64 vs the 200 default) to fit GraspGen alongside SAM3
        # on an 8GB GPU — diffusion sampling is the VRAM/peak driver. Raise it on a
        # bigger GPU for denser proposals.
        self.host, self.port = host, port
        self.timeout_ms = timeout_ms
        self.num_grasps, self.topk = num_grasps, topk
        self.gripper_width = gripper_width

    def _socket(self, timeout):
        import zmq
        ctx = zmq.Context.instance()
        s = ctx.socket(zmq.REQ)
        s.setsockopt(zmq.RCVTIMEO, timeout)
        s.setsockopt(zmq.SNDTIMEO, timeout)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f'tcp://{self.host}:{self.port}')
        return s

    def _request(self, payload, timeout):
        import msgpack, msgpack_numpy
        msgpack_numpy.patch()
        s = self._socket(timeout)
        try:
            s.send(msgpack.packb(payload, use_bin_type=True))
            resp = msgpack.unpackb(s.recv(), raw=False)
        finally:
            s.close()
        if 'error' in resp:
            raise RuntimeError(resp['error'])
        return resp

    def available(self) -> bool:
        try:
            return self._request({'action': 'health'}, 1500).get('status') == 'ok'
        except Exception:
            return False

    def _detect(self, points, colors=None, mask=None, tcp=None, intrinsics=None):
        pts = np.asarray(points, dtype=np.float32)
        if len(pts) < 10:
            return []
        centroid = pts.mean(axis=0).astype(np.float32)
        pc = (pts - centroid).astype(np.float32)         # server wants a centred cloud
        resp = self._request({
            'action': 'infer', 'point_cloud': pc,
            'grasp_threshold': -1.0, 'num_grasps': self.num_grasps,
            'topk_num_grasps': self.topk, 'min_grasps': 40,
            'max_tries': 6, 'remove_outliers': True,
        }, self.timeout_ms)
        grasps = np.asarray(resp['grasps'], dtype=float)      # (M,4,4) centred frame
        confs = np.asarray(resp['confidences'], dtype=float)
        out = []
        for g, c in zip(grasps, confs):
            pose = np.array(g, dtype=float).reshape(4, 4).copy()
            pose[:3, 3] = pose[:3, 3] + centroid              # → world frame
            out.append(Grasp(pose=pose, width=self.gripper_width, score=float(c)))
        return out


class GraspGenXZMQ(GraspDetector):
    name = 'graspgenx'

    def __init__(self, host='localhost', port=5557, timeout_ms=120000,
                 gripper_name='magpie', num_grasps=64, topk=20, gripper_width=0.08,
                 top_down_deg=70.0):
        # gripper_name='magpie' → the server conditions on the MAGPIE swept volume.
        # num_grasps kept modest to fit alongside other GPU users on an 8GB card.
        # top_down_deg: the pickup executes a STRICTLY top-down grasp (it only uses the
        # returned grasp's XY + closing-axis yaw). GraspGenX is 6-DOF, so its best-scored
        # grasp can be a side grasp whose score won't hold top-down. We therefore keep only
        # grasps whose approach axis is within `top_down_deg` of vertical, so the highest
        # remaining score corresponds to a grasp the model actually likes from above.
        # 55→70: OBB augmentation adds realistic side faces, so the model now scores more
        # top-down grasps confidently; wider cone lets the best of those survive.
        # Set to None to disable. NOTE: verify the approach-axis convention on the robot —
        # if grasps come out rotated 90°, the closing/approach columns may be swapped.
        self.host, self.port = host, port
        self.timeout_ms = timeout_ms
        self.gripper_name = gripper_name
        self.num_grasps, self.topk = num_grasps, topk
        self.gripper_width = gripper_width
        self.top_down_deg = top_down_deg

    def _socket(self, timeout):
        ctx = zmq.Context.instance()
        s = ctx.socket(zmq.REQ)
        s.setsockopt(zmq.RCVTIMEO, timeout)
        s.setsockopt(zmq.SNDTIMEO, timeout)
        s.setsockopt(zmq.LINGER, 0)
        s.connect(f'tcp://{self.host}:{self.port}')
        return s

    def _request(self, payload, timeout):
        s = self._socket(timeout)
        try:
            s.send(msgpack.packb(payload, use_bin_type=True))
            resp = msgpack.unpackb(s.recv(), raw=False)
        finally:
            s.close()
        if isinstance(resp, dict) and 'error' in resp:
            raise RuntimeError(resp['error'])
        return resp

    def available(self) -> bool:
        try:
            return self._request({'action': 'health'}, 2000).get('status') == 'ok'
        except Exception:
            return False

    def _detect(self, points, colors=None, mask=None, tcp=None, intrinsics=None):
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        if len(pts) < 10:
            return []
        centroid = pts.mean(axis=0).astype(np.float32)
        pc = (pts - centroid).astype(np.float32)            # server wants a centred cloud
        resp = self._request({
            'action': 'infer', 'point_cloud': pc,
            'gripper_name': self.gripper_name,
            'num_grasps': int(self.num_grasps),
            'grasp_threshold': -1.0,
            'topk_num_grasps': int(self.topk),
        }, self.timeout_ms)
        grasps = np.asarray(resp['grasps'], dtype=float).reshape(-1, 4, 4)   # (K,4,4) centred
        confs = np.asarray(resp['confidences'], dtype=float).reshape(-1)
        out = []
        for g, c in zip(grasps, confs):
            pose = g.copy()
            pose[:3, 3] += centroid                           # → world frame
            out.append(Grasp(pose=pose, width=self.gripper_width, score=float(c)))
        # Keep only near-vertical-approach grasps so the strictly-top-down pickup executes
        # a grasp the model actually scored from above. The approach axis is the tool Z
        # (pose[:3,2]); |z-component| ~1 means vertical. Fall back to all if too few survive.
        if self.top_down_deg is not None and out:
            import math
            cos_thr = math.cos(math.radians(self.top_down_deg))
            td = [gr for gr in out if abs(gr.pose[2, 2]) >= cos_thr]
            out = td if len(td) >= 3 else out
        return out


class GSNetDocker(GraspDetector):
    name = 'gsnet'

    def __init__(self, image='gsnet:latest',
                 io_dir=robot_config.value('paths.gsnet_io'),  # ~/magpie_control/data/gsnet_io
                 weights=robot_config.value('paths.gsnet_weights'),  # ~/GSNetModels/graspness_realsense.tar
                 topk=20, num_point=15000,
                 docker_wrap='sg docker -c', timeout=300):
        # docker_wrap: the magpie process isn't in the docker group at process-tree
        # level, so we run docker through `sg docker -c "..."` (same as the build). Set
        # to '' if the launching shell already has docker group membership.
        self.image = image
        self.io_dir = os.path.expanduser(io_dir)
        self.weights = os.path.expanduser(weights)
        self.topk = topk
        self.num_point = num_point
        self.docker_wrap = docker_wrap
        self.timeout = timeout
        os.makedirs(self.io_dir, exist_ok=True)

    def _wrap(self, inner):
        return f'{self.docker_wrap} "{inner}"' if self.docker_wrap else inner

    def available(self) -> bool:
        try:
            out = subprocess.check_output(
                self._wrap(f'docker images -q {self.image}'),
                shell=True, text=True, timeout=20).strip()
            return bool(out)
        except Exception:
            return False

    def _detect(self, points, colors=None, mask=None, tcp=None, intrinsics=None):
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        if len(pts) < 100:
            return []
        stamp = str(int(time.time() * 1000))
        in_npy = os.path.join(self.io_dir, f'in_{stamp}.npy')
        out_json = os.path.join(self.io_dir, f'out_{stamp}.json')
        np.save(in_npy, pts)

        wdir = os.path.dirname(self.weights)
        wname = os.path.basename(self.weights)
        inner = (
            # legacy nvidia runtime (this host's CDI spec mounts a missing MPS binary,
            # so `--gpus all` fails; --runtime=nvidia + NVIDIA_VISIBLE_DEVICES is the path)
            f'docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all --ipc=host '
            # pointnet2_utils.py does `import pytorch_utils` (a sibling in /code/pointnet2),
            # so put that dir on PYTHONPATH (more robust than baking a sys.path line).
            f'-e PYTHONPATH=/code/pointnet2:/code/utils:/code '
            f'-v {self.io_dir}:/io -v {wdir}:/weights '
            f'{self.image} '
            f'python /code/infer_oneshot.py '
            f'--in_npy /io/{os.path.basename(in_npy)} '
            f'--out_json /io/{os.path.basename(out_json)} '
            f'--checkpoint /weights/{wname} '
            f'--topk {self.topk} --num_point {self.num_point}'
        )
        try:
            subprocess.run(self._wrap(inner), shell=True, timeout=self.timeout,
                           check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            with open(out_json) as f:
                d = json.load(f)
        except subprocess.CalledProcessError as e:
            tail = (e.output.decode()[-800:] if e.output else str(e))
            raise RuntimeError(f'gsnet docker run failed:\n{tail}')
        except FileNotFoundError:
            raise RuntimeError('gsnet produced no output (container crashed before writing JSON)')
        finally:
            for f in (in_npy, out_json):
                try:
                    os.remove(f)
                except OSError:
                    pass

        if 'error' in d:
            raise RuntimeError(f"gsnet: {d['error']}")
        out = []
        for g in d.get('grasps', []):
            pose = np.array(g['pose'], dtype=float).reshape(4, 4)
            out.append(Grasp(pose=pose, width=float(g.get('width', 0.05)),
                             score=float(g.get('score', 0.0)),
                             approach=np.array(g.get('approach', [0, 0, -1.]), dtype=float)))
        return out


SAM3_SOCK = robot_config.value("sam3.socket")  # /tmp/sam3.sock


def sam3_query(img_rgb, query, sock_path=SAM3_SOCK):
    tmp = tempfile.mktemp(suffix='.jpg')
    cv2.imwrite(tmp, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    try:
        with _sock.socket(_sock.AF_UNIX, _sock.SOCK_STREAM) as s:
            s.connect(sock_path)
            s.sendall((json.dumps({'image': tmp, 'query': query}) + '\n').encode())
            raw = b''
            while True:
                chunk = s.recv(65536)
                if not chunk: break
                raw += chunk
        d = json.loads(raw.decode().strip())
        if 'error' in d: raise RuntimeError(d['error'])
        boxes  = np.array(d['boxes'],  dtype=float)
        scores = np.array(d['scores'], dtype=float)
        mask   = None
        if d.get('mask_b64') and len(boxes) > 0:
            raw2 = base64.b64decode(d['mask_b64'])
            h, w = d['mask_shape']
            mask = np.frombuffer(raw2, dtype=np.uint8).reshape(h, w).astype(bool)
        return boxes, scores, mask
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
