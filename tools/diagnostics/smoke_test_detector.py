#!/usr/bin/env python3
"""Smoke-test a grasp detector server before any arm motion: reachable, returns grasps, latency, VRAM.

Usage (from the magpie env, after starting the detector's server):
    python3 tools/diagnostics/smoke_test_detector.py graspgen  [optional_scene.npy]
    python3 tools/diagnostics/smoke_test_detector.py graspgenx [optional_scene.npy]
    python3 tools/diagnostics/smoke_test_detector.py gsnet     [optional_scene.npy]

Without a scene file it uses the newest cloud in paths.scenes, else a synthetic block.

Starting the servers:
- graspgen (port 5556, its own venv):
    python ~/GraspGen/client-server/graspgen_server.py \
        --gripper_config ~/GraspGenModels/checkpoints/graspgen_robotiq_2f_140.yml --port 5556
- graspgenx (port 5557, MAGPIE gripper):
    cd ~/GraspGenX && uv run python client-server/graspgenx_server.py \
        --config ext/graspgenx_checkpoints/release --assets_dir assets \
        --default_gripper magpie --port 5557
- gsnet: no server; each run is a one-shot `docker run --rm` of the gsnet:latest image, so
  expect 20-40 s per run (container start + model load), and VRAM is released afterwards.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
from magpie_control.perception.server_clients import GraspGenZMQ, GraspGenXZMQ, GSNetDocker
from magpie_control import config as robot_config


def vram():
    try:
        return subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader'],
            text=True).strip()
    except Exception:
        return 'n/a'


def get_graspgen_scene():
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    npys = sorted(glob.glob(os.path.expanduser(robot_config.value('paths.scenes') + '/*.npy')))
    if arg and os.path.exists(arg):
        return np.load(arg), arg
    if npys:
        return np.load(npys[-1]), npys[-1]
    n = 2000
    pts = np.stack([
        np.random.uniform(-0.025, 0.025, n) - 0.18,
        np.random.uniform(-0.025, 0.025, n) - 0.53,
        np.random.uniform(0.0, 0.05, n) + 0.05], axis=1).astype(np.float32)
    return pts, 'synthetic 5cm cube'


def run_graspgen():
    host = os.environ.get('GRASPGEN_HOST', 'localhost')
    port = int(os.environ.get('GRASPGEN_PORT', '5556'))
    det = GraspGenZMQ(host=host, port=port)

    print(f'VRAM before infer : {vram()}')
    if not det.available():
        print(f'\n❌ GraspGen server not reachable at {host}:{port}')
        print('   Start it first:')
        print('   python ~/GraspGen/client-server/graspgen_server.py \\')
        print('       --gripper_config ~/GraspGenModels/checkpoints/graspgen_robotiq_2f_140.yml --port 5556')
        return 1
    print('✓ server reachable')

    pts, src = get_graspgen_scene()
    print(f'scene             : {src}  ({len(pts)} pts)')

    lat, res = [], None
    for i in range(3):
        res = det.detect(pts)
        lat.append(res.latency_s)
        print(f'  run {i+1}: {res.n} grasps in {1000*res.latency_s:.0f}ms')
    print(f'VRAM after infer  : {vram()}   ← compare to "before" to see GraspGen footprint')

    if res.best:
        g = res.best
        print(f'\nbest grasp: score={g.score:.3f}  angle={g.angle_deg():.1f}deg  '
              f'pos=({g.pose[0,3]:.3f},{g.pose[1,3]:.3f},{g.pose[2,3]:.3f})')
        print(f'median latency: {1000*np.median(lat):.0f}ms')
        print('\n✅ GraspGen smoke test PASSED — server + adapter working, no arm needed.')
        return 0
    print('\n⚠ server returned 0 grasps — check the input cloud / gripper config.')
    return 2


def get_graspgenx_scene():
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    npys = sorted(glob.glob(os.path.expanduser(robot_config.value('paths.scenes') + '/*.npy')))
    if arg and os.path.exists(arg):
        return np.load(arg), arg
    if npys:
        return np.load(npys[-1]), npys[-1]
    n = 4000
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-0.03, 0.03, n),
                           rng.uniform(-0.02, 0.02, n),
                           rng.uniform(-0.02, 0.02, n)]).astype(np.float32)
    pts += np.array([-0.18, -0.48, 0.06], np.float32)        # off-origin like a real scene
    return pts, 'synthetic 6x4x4cm block'


def run_graspgenx():
    host = os.environ.get('GRASPGENX_HOST', 'localhost')
    port = int(os.environ.get('GRASPGENX_PORT', '5557'))
    det = GraspGenXZMQ(host=host, port=port)

    print(f'VRAM before infer : {vram()}')
    if not det.available():
        print(f'\n❌ GraspGenX server not reachable at {host}:{port}')
        print('   Start it first:')
        print('   cd ~/GraspGenX && uv run python client-server/graspgenx_server.py \\')
        print('       --config ext/graspgenx_checkpoints/release --assets_dir assets \\')
        print('       --default_gripper magpie --port 5557')
        return 1
    print('✓ server reachable (MAGPIE gripper)')

    pts, src = get_graspgenx_scene()
    print(f'scene             : {src}  ({len(pts)} pts)')

    lat, res = [], None
    for i in range(3):
        res = det.detect(pts)
        lat.append(res.latency_s)
        print(f'  run {i+1}: {res.n} grasps in {1000*res.latency_s:.0f}ms')
    print(f'VRAM after infer  : {vram()}')

    if res.best:
        g = res.best
        print(f'\nbest grasp: score={g.score:.3f}  angle={g.angle_deg():.1f}deg  '
              f'pos=({g.pose[0,3]:.3f},{g.pose[1,3]:.3f},{g.pose[2,3]:.3f})')
        print(f'median latency: {1000*np.median(lat):.0f}ms')
        print('\n✅ GraspGenX smoke test PASSED — server + magpie bridge working, MAGPIE gripper.')
        return 0
    print('\n⚠ server returned 0 grasps — check the input cloud / gripper config.')
    return 2


def get_gsnet_scene():
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    npys = sorted(glob.glob(os.path.expanduser(robot_config.value('paths.scenes') + '/*.npy')))
    if arg and os.path.exists(arg):
        return np.load(arg), arg
    if npys:
        return np.load(npys[-1]), npys[-1]
    n = 3000
    pts = np.stack([
        np.random.uniform(-0.025, 0.025, n) - 0.21,
        np.random.uniform(-0.025, 0.025, n) - 0.56,
        np.random.uniform(0.0, 0.05, n) + 0.05], axis=1).astype(np.float32)
    return pts, 'synthetic 5cm cube'


def run_gsnet():
    det = GSNetDocker()
    print(f'image available : {det.available()}')
    if not det.available():
        print('❌ gsnet:latest image not found — build it first.')
        return 1

    pts, src = get_gsnet_scene()
    print(f'scene           : {src}  ({len(pts)} pts)')
    print(f'VRAM before     : {vram()}')

    t0 = time.time()
    res = det.detect(pts)
    dt = time.time() - t0
    print(f'cold-start run  : {res.n} grasps in {dt:.1f}s  (load+infer+exit)')
    print(f'VRAM after      : {vram()}   ← should be ~back to before (container exited)')

    if res.best:
        g = res.best
        print(f'\nbest grasp: score={g.score:.3f}  angle={g.angle_deg():.1f}deg  '
              f'pos=({g.pose[0,3]:.3f},{g.pose[1,3]:.3f},{g.pose[2,3]:.3f})  width={g.width*1000:.0f}mm')
        print('\n✅ GSNet cold-start smoke test PASSED — adapter + docker one-shot working.')
        return 0
    print('\n⚠ 0 grasps returned — check the input cloud / checkpoint.')
    return 2


RUNNERS = {
    'graspgen': run_graspgen,
    'graspgenx': run_graspgenx,
    'gsnet': run_gsnet,
}


def main():
    parser = argparse.ArgumentParser(description='Smoke-test one grasp detector server (no arm motion).')
    parser.add_argument('detector', choices=sorted(RUNNERS))
    parser.add_argument('scene', nargs='?', default=None, help='optional saved scene cloud (.npy)')
    arguments = parser.parse_args()
    # the per-detector scene loaders read the optional scene path from sys.argv[1]
    sys.argv = [sys.argv[0]]
    if arguments.scene is not None:
        sys.argv.append(arguments.scene)
    return RUNNERS[arguments.detector]()


if __name__ == '__main__':
    sys.exit(main())
