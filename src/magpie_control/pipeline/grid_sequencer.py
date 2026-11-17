"""V1 grid sequencer: walk a 5x5 x 7-angle grid of pickups with a resumable ledger.

Moved verbatim from notebook cell 10 in rollout step 9. The code runs with
the notebook's namespace as its globals (see pipeline/context.py); the names it
assigns are declared `global` so they land in that namespace, exactly as when this
was part of the cell.

Settings: PROBE, MAX_RETRIES, GRID_N, GRID_STEP, ANGLES, JIT_POS, JIT_ANG,
N_EDGE_REPS and N_RECOVERY are assigned near the top of _run_stage() below, every
run, exactly as the cell did. To flip PROBE (or change any of them), edit those
lines here; setting them in the notebook beforehand has no effect.
"""
from magpie_control.pipeline.context import run_in_namespace


def run(ns):
    """V1 grid sequencer: walk a 5x5 x 7-angle grid of pickups with a resumable ledger: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_run_stage, ns)


def _run_stage():
    global ANGLES, AUTO_PLACE_RANDOM, AUTO_PLACE_TARGET, AUTO_RECORD, GRID_N, GRID_STEP
    global JIT_ANG, JIT_POS, MAX_RETRIES, N_EDGE_REPS, N_RECOVERY, PROBE
    global RECOVERY_OFFSET_M, SHOW_VIZ, _sjson, _spath, _sq_LED, _sq_LOG
    global _sq_build_ledger, _sq_capture, _sq_combos, _sq_cur, _sq_d, _sq_done_all
    global _sq_half, _sq_judge, _sq_k, _sq_left, _sq_line, _sq_log, _sq_nxt, _sq_pickup
    global _sq_pose_of, _sq_probe_keys, _sq_q, _sq_reward_gate, _sq_rng_rec
    global _sq_run_pickup, _sq_run_quiet, _sq_save_ledger, _sq_saved_n, _sq_show_prev
    global _sq_summary, _sq_todo, _stime, np
    # ============ V1 GRID SEQUENCER — systematic coverage collection ============
    # DATA_STANDARD.md steps 1+3: 5x5 grid @3cm (±6cm) x 7 angles (0-90° per 15°), jitter
    # ±1cm/±5°, +edge reps, +recovery episodes. The robot walks the grid itself: each episode
    # picks at combo[i] (placed there by the previous episode) and places at combo[i+1].
    # Ledger persists to data/v1_coverage.json — interrupt/crash/restart resumes exactly.
    #  ▶ PROBE=True runs a 10-episode reliability probe (corners+centre x 2 angles) FIRST.
    #    Watch it, then set PROBE=False and run again for the full grind.
    #  ▶ Requires cells 7+8 run once this session. Interrupt (■) stops between episodes.
    from IPython.utils.io import capture_output as _sq_capture
    import json as _sjson, time as _stime, pathlib as _spath
    import numpy as np

    PROBE        = False     # <-- flip to False for the full run after the probe looks good
    MAX_RETRIES  = 2        # per combo before marking it skipped
    GRID_N       = 5        # 5x5
    GRID_STEP    = 0.03     # 3cm
    ANGLES       = [0., 15., 30., 45., 60., 75., 90.]
    JIT_POS      = 0.010    # ±1cm
    JIT_ANG      = 5.0      # ±5°
    N_EDGE_REPS  = 20
    N_RECOVERY   = 30

    _sq_LED = _spath.Path(robot_config.value('paths.v1_coverage')).expanduser()  # ~/magpie_control/data/v1_coverage.json

    def _sq_build_ledger():
        rng = np.random.default_rng(7)
        half = (GRID_N - 1) / 2.
        combos = []
        # serpentine over cells; all 7 angles per cell (re-place same spot = fast)
        for r in range(GRID_N):
            cols = range(GRID_N) if r % 2 == 0 else range(GRID_N - 1, -1, -1)
            for ccol in cols:
                dx = (ccol - half) * GRID_STEP
                dy = (r - half) * GRID_STEP
                for a in ANGLES:
                    combos.append(dict(dx=dx, dy=dy, ang=a, type='grid'))
        # edge/corner reps (boundary of the support matters most)
        edges = [c for c in combos if abs(c['dx']) >= half*GRID_STEP - 1e-9 or abs(c['dy']) >= half*GRID_STEP - 1e-9]
        for c in rng.choice(len(edges), size=N_EDGE_REPS, replace=False):
            e = dict(edges[int(c)]); e['type'] = 'edge_rep'; combos.append(e)
        # recovery episodes spread across the space
        for c in rng.choice(len(combos), size=N_RECOVERY, replace=False):
            e = dict(dx=combos[int(c)]['dx'], dy=combos[int(c)]['dy'], ang=combos[int(c)]['ang'], type='recovery')
            combos.append(e)
        # pre-generate jitter (reproducible; place + pick agree on the same jittered pose)
        for i, c in enumerate(combos):
            c['id'] = i
            c['jx'] = float(rng.uniform(-JIT_POS, JIT_POS))
            c['jy'] = float(rng.uniform(-JIT_POS, JIT_POS))
            c['ja'] = float(rng.uniform(-JIT_ANG, JIT_ANG))
            c['done'] = False; c['tries'] = 0
        return combos

    if _sq_LED.exists():
        _sq_combos = _sjson.load(open(_sq_LED))
        print(f'[grid] resuming ledger: {sum(c["done"] for c in _sq_combos)}/{len(_sq_combos)} done')
    else:
        _sq_combos = _sq_build_ledger()
        _sjson.dump(_sq_combos, open(_sq_LED, 'w'))
        print(f'[grid] new ledger: {len(_sq_combos)} combos '
              f'({GRID_N}x{GRID_N} x {len(ANGLES)} angles + {N_EDGE_REPS} edge + {N_RECOVERY} recovery)')

    def _sq_save_ledger(): _sjson.dump(_sq_combos, open(_sq_LED, 'w'))
    def _sq_pose_of(c):
        _a = max(0., min(90., c['ang'] + c['ja']))
        return (c['dx'] + c['jx'], c['dy'] + c['jy'], _a)

    # PROBE subset: 4 corners + centre, angles 0 and 45 (10 episodes) — validates the scripted
    # expert across the support BEFORE burning hours (reliability probe per DATA_STANDARD)
    if PROBE:
        _sq_half = (GRID_N - 1) / 2. * GRID_STEP
        _sq_probe_keys = [(-_sq_half,-_sq_half), (-_sq_half,_sq_half), (_sq_half,-_sq_half), (_sq_half,_sq_half), (0.,0.)]
        _sq_todo = [c for c in _sq_combos if not c['done'] and c['type'] == 'grid'
                 and any(abs(c['dx']-kx) < 1e-9 and abs(c['dy']-ky) < 1e-9 for kx,ky in _sq_probe_keys)
                 and c['ang'] in (0., 45.)]
        print(f'[grid] PROBE MODE: {len(_sq_todo)} probe combos (corners+centre @ 0°/45°). '
              'Set PROBE=False after this looks good.')
    else:
        _sq_todo = [c for c in _sq_combos if not c['done'] and c['tries'] <= MAX_RETRIES]

    # The pickup and the summary (judge + reward gate) are package functions now (rollout
    # step 9). They run against this notebook's namespace, like the cells they came from.
    # (Before: this cell exec'd the pickup and summary cells' source text, read from
    # notebooks/v1_collect.ipynb, which is not on this branch.)
    from magpie_control.pipeline.run import run_pickup as _sq_run_pickup
    from magpie_control.pipeline import judge as _sq_judge
    from magpie_control.recording import reward_gate as _sq_reward_gate

    def _sq_pickup():
        _sq_run_pickup(globals())

    def _sq_summary():
        _sq_judge.run(globals())
        _sq_reward_gate.run(globals())

    def _sq_run_quiet(_step, _tag):
        """Run a step with output CAPTURED (215 full pickup logs in one cell output froze
    the notebook renderer). On failure, print the tail so it's debuggable.
    An interrupt (■) counts as a failure, as it did with run_cell, so the loop
    stops cleanly and saves the ledger."""
        import traceback as _sq_tb
        with _sq_capture() as _cap:
            try:
                _step()
                _ok = True
            except (Exception, KeyboardInterrupt):
                _sq_tb.print_exc()
                _ok = False
        if not _ok:
            _tail = _cap.stdout.splitlines()[-30:]
            print(f'──── {_tag} FAILED — last 30 output lines: ────')
            print('\n'.join(_tail))
        return _ok

    _sq_LOG = _spath.Path(robot_config.value('paths.v1_collect_log')).expanduser()  # ~/magpie_control/data/v1_collect_log.txt
    def _sq_log(line, echo=False):
        with open(_sq_LOG, 'a') as _f: _f.write(line + '\n')
        if echo: print(line)
    _sq_log(f'──── session start {_stime.strftime("%Y-%m-%d %H:%M")} ────')
    print(f'[grid] per-episode detail -> {_sq_LOG} (screen shows progress every 10 episodes)')
    _sq_show_prev = SHOW_VIZ if 'SHOW_VIZ' in globals() else True
    SHOW_VIZ = False
    _sq_rng_rec = np.random.default_rng()

    # ── bootstrap: put the block at the FIRST todo combo (unrecorded positioning pass) ──
    if _sq_todo:
        print(f'[grid] bootstrap: positioning block at combo #{_sq_todo[0]["id"]} (unrecorded)...')
        AUTO_RECORD = False; AUTO_PLACE_RANDOM = False
        AUTO_PLACE_TARGET = _sq_pose_of(_sq_todo[0]); RECOVERY_OFFSET_M = None
        if not _sq_run_quiet(_sq_pickup, 'bootstrap'):
            raise RuntimeError('bootstrap positioning failed — fix and re-run')

    _sq_saved_n = 0
    for _sq_k in range(len(_sq_todo)):
        _sq_cur = _sq_todo[_sq_k]
        _sq_nxt = _sq_todo[_sq_k + 1] if _sq_k + 1 < len(_sq_todo) else _sq_todo[0]
        _sq_left = sum(1 for c in _sq_combos if not c['done'])
        _sq_line = (f'combo {_sq_cur["id"]:3d} [{_sq_cur["type"]:8s}] cell({_sq_cur["dx"]*100:+3.0f},{_sq_cur["dy"]*100:+3.0f})cm '
                    f'@{_sq_cur["ang"]:2.0f}°  ({_sq_left} left)')
        AUTO_RECORD = True; AUTO_PLACE_RANDOM = False
        AUTO_PLACE_TARGET = _sq_pose_of(_sq_nxt)                       # place = next combo's setup
        RECOVERY_OFFSET_M = (tuple(_sq_rng_rec.uniform(-0.018, 0.018, 2))
                             if _sq_cur['type'] == 'recovery' else None)
        _sq_cur['tries'] += 1
        if not _sq_run_quiet(_sq_pickup, f'pickup combo {_sq_cur["id"]}'):
            print('[grid] pickup raised — stopping for safety'); _sq_save_ledger(); break
        if not _sq_run_quiet(_sq_summary, f'summary combo {_sq_cur["id"]}'):
            print('[grid] summary raised — stopping for safety'); _sq_save_ledger(); break
        if bool(globals().get('_vla_saved')) and bool(result.get('held')):
            _sq_cur['done'] = True; _sq_saved_n += 1
            _sq_q = globals().get('_score')
            _sq_log(_sq_line + f'  SAVED q={_sq_q if _sq_q is not None else "?"}')
            if _sq_saved_n % 10 == 0:
                _sq_d = sum(1 for c in _sq_combos if c['done'])
                print(f'[grid] progress: {_sq_d}/{len(_sq_combos)} done | +{_sq_saved_n} this session | last q={_sq_q}')
        else:
            _sq_log(_sq_line + f'  FAILED (try {_sq_cur["tries"]}/{MAX_RETRIES+1})', echo=True)
            # block is now at _sq_nxt's cell; re-position back to _sq_cur for a clean retry
            AUTO_RECORD = False; AUTO_PLACE_TARGET = _sq_pose_of(_sq_cur); RECOVERY_OFFSET_M = None
            if not _sq_run_quiet(_sq_pickup, 'reposition'):
                print('[grid] re-position failed — stopping'); _sq_save_ledger(); break
        _sq_save_ledger()
        _stime.sleep(0.3)

    AUTO_RECORD = True; AUTO_PLACE_RANDOM = False; AUTO_PLACE_TARGET = None; RECOVERY_OFFSET_M = None
    SHOW_VIZ = _sq_show_prev
    _sq_done_all = sum(c['done'] for c in _sq_combos)
    print(f'\n==> sequencer pass finished: {_sq_saved_n} saved this session | ledger {_sq_done_all}/{len(_sq_combos)} done')
    if PROBE: print('    PROBE complete — review, then set PROBE=False and run this cell again for the full grid.')
