"""The pickup's shared context: the notebook namespace, and the code that sets it up.

Rollout step 9 moves notebook cell 8 (the pickup, ~1,700 lines sharing ~520 names)
into one module per stage. As a first pass the shared state is not untangled: the
"PickupContext" is the notebook's globals dict itself. Each stage keeps the cell's
code verbatim in a function `_stage()` that is run with that dict as its global
namespace (run_in_namespace), so every read, every write (declared `global` at the
top of the stage), every `'X' in globals()` check, every nested function and every
background thread behaves exactly as when the code was a notebook cell. Tight
per-stage inputs and outputs come in a later pass, as the Restructure Plan says.
"""
import builtins
import types


def run_in_namespace(stage_function, namespace):
    """Call stage_function with `namespace` (a dict, normally the notebook's globals()) as its globals.

    stage_function must take no arguments and have no closure. Functions it defines
    inherit the same globals, so helpers and background threads created by one stage
    keep seeing the live notebook namespace in later stages, exactly as before.
    """
    if "__builtins__" not in namespace:
        namespace["__builtins__"] = builtins
    bound_stage = types.FunctionType(stage_function.__code__, namespace, stage_function.__name__)
    return bound_stage()


# ─────────────────────────────────────────────────────────────────────────────
# Pickup setup: build banner, section timer, calibration load, gripper pre-flight, move speed-up, plot toggle, recording counters
# Moved verbatim from notebook cell 8 in rollout step 9.

def prepare(ns):
    """Pickup setup: build banner, section timer, calibration load, gripper pre-flight, move speed-up, plot toggle, recording counters: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_prepare_stage, ns)


def _prepare_stage():
    global ANGLE_TEST_MODE, AUTO_PLACE_RANDOM, AUTO_RECORD, BETTER_DESCRIPTION_PROMPT
    global CALIB_MODE, GRASP_ANGLE_OFFSET, GRASP_DESCRIPTOR_SYSTEM_PROMPT
    global GRIPPER_OFFSET_TCP_M, MOVE_SPEEDUP, OBJECT_NAMING_PROMPT, PLACE_HALF_M
    global R_krot, SHOW_VIZ, DATASET_ROOT, RUN_LABEL, DATASET_REPO_ID, RUN_NUMBER
    global _CAM_XY_OFFSET_M, _T0, _TCP_TO_CAM, _c, _calib_path, _ce2, _cn, _cxy, _dt
    global _fast_move, _gerr, _jj, _jn, _orig_move, _pp, _sock, _tick, _time, _timings
    global _tprev, _zoff, analyse_pcd, augment_cloud_for_graspgenx, base64
    global build_segmented_pcd, check_view_quality, denoise_pcd, gc, genai
    global grasp_descriptor_user_prompt, grasp_rotation_matrix, homog_xform, importlib
    global json, o3d, object_spec_lookup_prompt, pointcloud_utils
    global rank_grasp_angles_visual, sam3_query, smart_grasp_angle, tempfile, top_layer
    global vlm
    print('════ V2 GRASP BUILD 2026-07-28m | fingertip clearance 2.5mm ════')
    import importlib; import magpie_control.perception.pointcloud_utils as pointcloud_utils; importlib.reload(pointcloud_utils)
    from magpie_control.perception.pointcloud_utils import (build_segmented_pcd, denoise_pcd, analyse_pcd,
                                  grasp_rotation_matrix, check_view_quality, top_layer,
                                  smart_grasp_angle, augment_cloud_for_graspgenx,
                                  rank_grasp_angles_visual)
    import open3d as o3d
    from magpie_control import vlm
    from magpie_control.prompts.autograsp.object_naming import OBJECT_NAMING_PROMPT, BETTER_DESCRIPTION_PROMPT
    from magpie_control.prompts.autograsp.force_estimation import (GRASP_DESCRIPTOR_SYSTEM_PROMPT,
        grasp_descriptor_user_prompt, object_spec_lookup_prompt)

    print('=== Full Pickup ===')
    # ANGLE_TEST_MODE: set True (in an earlier cell or here) to sweep angles cleanly —
    # it bypasses the learned orientation/angle-correction memory so the angle you
    # intend is the angle that executes. Leave False for normal self-improving runs.
    if 'ANGLE_TEST_MODE' not in globals(): ANGLE_TEST_MODE = False
    if ANGLE_TEST_MODE: print('  [ANGLE_TEST_MODE] angle memory overrides BYPASSED')
    if 'CALIB_MODE' not in globals(): CALIB_MODE = False
    if CALIB_MODE: print('  [CALIB_MODE] will measure + correct the camera offset from the held block')

    # ── Section timer ────────────────────────────────────────────────────────────
    # Logs wall-clock per section so you can see what's slow (usually the Gemini/SAM3
    # calls). Summary (slowest first) prints at the end of the cell.
    import time as _time
    _T0 = _time.time(); _tprev = _T0; _timings = []
    def _tick(_label):
        global _tprev
        _now = _time.time(); _seg = _now - _tprev; _tprev = _now
        _timings.append((_label, _seg))
        print(f'  ⏱ {_label}: {_seg:.1f}s  (elapsed {_now-_T0:.1f}s)')
    # ── Setup: auto-load calibration + auto-measure TABLE_Z ──────────────────────
    import pathlib as _pp, datetime as _dt
    _calib_path = _pp.Path(robot_config.value('paths.last_calibration')).expanduser()  # ~/magpie_control/data/last_calibration.json
    # auto-load the saved gripper mechanical offset (TCP-local constant — see the
    # APPLY MEASURED GRIPPER OFFSET cell for why this must be TCP-local, not world-frame)
    if _calib_path.exists():   # ALWAYS reload — file is authoritative (stale kernel values caused the side-grasp relapse)
        try:
            import json as _jn
            _cn = _jn.load(open(_calib_path))
            if _cn.get('gripper_offset_tcp_m'):
                GRIPPER_OFFSET_TCP_M = (float(_cn['gripper_offset_tcp_m'][0]), float(_cn['gripper_offset_tcp_m'][1]))
                print(f'  [calib] loaded gripper offset ({GRIPPER_OFFSET_TCP_M[0]*1000:+.0f},'
                      f'{GRIPPER_OFFSET_TCP_M[1]*1000:+.0f})mm TCP-local')
            if _cn.get('grasp_angle_offset') is not None:
                GRASP_ANGLE_OFFSET = float(_cn['grasp_angle_offset'])
                print(f'  [calib] loaded grasp-angle bias {GRASP_ANGLE_OFFSET:+.1f}°')
        except Exception: pass
    # Load the MEASURED camera clocking if we've calibrated it (fixes position-dependent
    # localization — the reason a fixed offset can't handle left AND right). Always applied
    # when present, not gated on z_off.
    if _calib_path.exists():
        try:
            import json as _jj
            _c = _jj.load(open(_calib_path))
            if _c.get('clocking_deg') is not None:
                from magpie_control.geometry.poses import homog_xform, R_krot
                _zoff = float(_c.get('z_off', _TCP_TO_CAM[2, 3]))
                _cxy  = _c.get('cam_xy_offset', [_CAM_XY_OFFSET_M[0], _CAM_XY_OFFSET_M[1]])
                _TCP_TO_CAM = homog_xform(R_krot([0, 0, 1], np.radians(_c['clocking_deg'])),
                                          [float(_cxy[0]), float(_cxy[1]), _zoff])
                _CAM_XY_OFFSET_M = (float(_cxy[0]), float(_cxy[1]))
                print(f'  [calib] loaded measured clocking Rz({_c["clocking_deg"]}°) — localization calibrated across the table')
            else:
                print('  [calib] no clocking measured yet — using default -90° (run the CLOCKING CAL cell to fix left/right)')
        except Exception as _ce2:
            print(f'  [calib] clocking load skipped: {_ce2}')
    else:
        print('  [calib] no calibration file — default clocking -90°')


    # ── Pre-flight gripper check ─────────────────────────────────────────────────
    # AX-12 servos overload-shutdown their torque after ~1-2s holding against
    # resistance — a recurring failure mode, not an edge case. Without this, a
    # leftover shutdown state from the END of the previous pickup silently carries
    # into the very first open_g() below.
    try:
        node.clear_err()
        print('  [gripper] torque re-enabled, ready')
    except Exception as _gerr:
        print(f'  [gripper] clear_err failed ({_gerr}) — check gripper connection')


    # Ensure dependencies exist if cells 8b/8c weren't run
    if 'gc' not in globals():
        from google import genai
        gc = vlm.make_client()

    if 'sam3_query' not in globals():
        import socket as _sock, json, base64, tempfile
        from magpie_control.perception.server_clients import sam3_query  # shared copy (was defined here)

    # ── ~1.35x speedup on all UR5 moves (velocity + acceleration) ────────────────
    # Scale every moveL's speed & accel without touching each call site or re-creating the
    # node. Guarded so re-running this cell does not stack the multiplier.
    MOVE_SPEEDUP = 1.35
    if not getattr(node, '_speed_patched', False):
        _orig_move = node.move
        def _fast_move(mat, spd=0.08, acc=0.2, _o=_orig_move, _k=MOVE_SPEEDUP):
            return _o(mat, spd=spd * _k, acc=acc * _k)
        node.move = _fast_move
        node._speed_patched = True
        print(f'  [speed] UR5 moves scaled x{MOVE_SPEEDUP} (velocity + accel)')

    # ── Diagnostic plots: skip during data collection to save ~1-3s/grasp ────────
    # The pickup renders ~7 matplotlib figures per grasp (detection, clouds, GraspGenX,
    # arbiter, angle-compare, summary) — for a human watching, pure overhead in a 100-episode
    # run. Set SHOW_VIZ=False to skip RENDERING (figures are closed instead of drawn); the
    # grasp logic is IDENTICAL and the functional Gemini calls (arbiter, reward judge) still
    # run. Toggle back to True anytime — the original plt.show is restored.
    SHOW_VIZ = True
    if not hasattr(plt, '_orig_show'):
        plt._orig_show = plt.show
    plt.show = plt._orig_show if SHOW_VIZ else (lambda *a, **k: plt.close('all'))

    # ── V1 data collection: SEPARATE LeRobot dataset + run counter ───────────────
    # This V0 run is stored in its OWN dataset (rsync just V0 to NSF), separate from the main
    # magpie/grasp set. Memory (gm) is UNCHANGED — it still learns normally. Optionally set
    # RUN_LABEL (e.g. 'tile5_45deg') before a run to tag that episode in the dataset.
    DATASET_ROOT    = robot_config.value('paths.lerobot_v2')   # ~/magpie_control/data/lerobot_v2: V2 collects to its OWN dataset
    DATASET_REPO_ID = 'magpie/v1'
    RUN_LABEL       = ''
    # Automation flags — set by the AUTO-COLLECT cell at the bottom; default = normal manual run.
    if 'AUTO_RECORD' not in globals(): AUTO_RECORD = True            # False = scatter/reset pass (no save)
    if 'AUTO_PLACE_RANDOM' not in globals(): AUTO_PLACE_RANDOM = False  # True = place at a random spot
    PLACE_HALF_M = 0.04            # random-placement box = 8cm x 8cm centred on the gripper
    if AUTO_RECORD:
        RUN_NUMBER = (RUN_NUMBER + 1) if 'RUN_NUMBER' in globals() else 1
        print('=' * 55)
        print(f'  V2 RUN #{RUN_NUMBER}' + (f'   [{RUN_LABEL}]' if RUN_LABEL else '   (set RUN_LABEL to tag it)'))
        print('=' * 55)
    else:
        print('-' * 55); print('  [auto] SCATTER pass (unrecorded reset)'); print('-' * 55)
