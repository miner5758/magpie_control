"""Reward gate: commit or discard the recorded VLA episode by the judge's score, then optional Rerun replay.

Moved verbatim from notebook cell 9 in rollout step 9. The code runs with
the notebook's namespace as its globals (see pipeline/context.py); the names it
assigns are declared `global` so they land in that namespace, exactly as when this
was part of the cell.
"""
from magpie_control.pipeline.context import run_in_namespace


def run(ns):
    """Reward gate: commit or discard the recorded VLA episode by the judge's score, then optional Rerun replay: run against the notebook namespace ``ns`` (the notebook passes globals())."""
    run_in_namespace(_run_stage, ns)


def _run_stage():
    global _adev, _angle_reject, _centering_bad, _ds_root, _ep_files, _ep_idx, _pp, _q
    global _rr_cmd, _sp, _dataset_episode_count, _assess_deformation, _gentleness, _shape_method, _deformation, _deformation_error
    global _vla_saved
    # ── Commit the VLA episode through the reward gate ──────────────────────────
    # Saved to the trainable LeRobot dataset ONLY if held AND quality >= 0.6.
    # Failed/low-quality grasps are logged to attempts_log but never imitated.
    if 'vla_rec' in globals() and (AUTO_RECORD if 'AUTO_RECORD' in globals() else True):
        _q = _score if '_score' in globals() else None
        _centering_bad = result.get('centering_flag') == 'unreliable'
        # V1 ANGLE GATE — GEOMETRIC, not judge-based: the judge's angle opinion is unreliable
        # off-axis (called a visually perfect 30° grasp '20° off'). The MEASURED deviation from
        # the minAreaRect flat face is deterministic — gate on that (>10° = inconsistent).
        _adev = result.get('angle_dev_flat')
        if _adev is not None and _adev > 10.:
            _q = 0.0
            print(f'  [reward gate] measured {_adev:.0f}° off the flat face -> EXCLUDED (angle contract)')
        elif _adev is not None:
            print(f'  [angle contract] measured deviation {_adev:.0f}° ✓')
        if _centering_bad:
            # Pre-descent centering couldn't be verified/corrected — don't trust this
            # grasp even if it held. Force it below the reward-gate threshold so it
            # never enters the trainable LeRobot set; it still logs to attempts_log.
            _q = 0.0
            print('  [reward gate] centering unreliable -> forcing quality=0.0, '
                  'EXCLUDED from training set (still logged to attempts)')
        # V1.1 HARD ANGLE GATE (Finding A): the documented reject was never enforced — 86/88
        # angle-flagged episodes passed on reward alone and the 0/90 poisoning rode in with
        # them. With the prompt now scoring mod-90-equivalent grips as fine, a remaining
        # 'angle' flag means genuinely skewed supervision -> never trainable.
        _angle_reject = ('_issue' in globals() and _issue == 'angle')
        if _angle_reject:
            print('  [reward gate] HARD REJECT: quality_issue=angle (action-divergent supervision)')
        # ── V2 DECISION LAYER — deformation gate + full V2 metadata ─────────────────
        # Deformation (squish) gate. GEOMETRIC ONLY, so it works WITHOUT the FT sensor:
        # did the aperture close far past the measured object width = crushed. LENIENT
        # (max_deform_ratio 0.6) so a normal firm rigid grip never false-rejects; only
        # an egregious squish (soft object crushed well past its width) is excluded.
        # Tighten once calibrated on real produce with priors.
        _gentleness = None; _shape_method = globals().get('_shape_grasp_method')
        try:
            from magpie_control.grasping.grasp_checks import assess_deformation as _assess_deformation
            _deformation = _assess_deformation(result.get('obj_width_mm',0.) or 0.,
                              result.get('final_aperture',0.) or 0.,
                              max_deform_ratio=0.6, min_gentleness=0.4)
            _gentleness = _deformation.gentleness
            # RECORD ONLY — do NOT hard-reject. Geometric width-vs-aperture is not a
            # reliable crush gate on rigid objects: perception over-estimates the
            # graspable width, so a firm grip reads ~35% "over-closed" (the cube: 48->31mm)
            # yet is perfect. It becomes a real gate only once a per-object seated-aperture
            # PRIOR exists to compare against. For now log the signal; the VLM judge decides.
            print(f'  [V2 deform] gentle={_deformation.gentleness} method={_shape_method} '
                  f'(recorded, NOT gated — needs a per-object prior to gate reliably)')
        except Exception as _deformation_error:
            print(f'  [V2 deform gate] skipped: {_deformation_error}')
        _vla_saved = vla_rec.commit(
            success=bool(result.get('held')) and not _centering_bad and not _angle_reject,
            reward=_q, threshold=0.6,
            extra={'object': result.get('object'),
                   'grasp_angle_deg': result.get('grasp_angle_deg'),
                   'quality_issue': _issue if '_issue' in globals() else None,
                   'combo_id': globals().get('GRID_COMBO_ID'),   # grid-ledger traceability (Finding C)
                   'centering_flag': result.get('centering_flag'),
                   'sg_fires': result.get('sg_fires'),
                   'v2_gentleness': _gentleness,           # V2 squish score
                   'v2_ladder_method': _shape_method,        # V2 grasp-strategy used
                   'task': f"pick up the {result.get('object','object')}",  # V2 language label
                   'wrist_fz': result.get('final_wrist_fz'),  # V2: 0 while FT down, live when it returns
                   'v1_run': RUN_NUMBER if 'RUN_NUMBER' in globals() else None,
                   'v1_label': RUN_LABEL if 'RUN_LABEL' in globals() else None})
        _dataset_episode_count = getattr(getattr(vla_rec, '_ds', None), 'num_episodes', '?')
        print(f'  [V2] run #{RUN_NUMBER if "RUN_NUMBER" in globals() else "?"} -> '
              + ('SAVED to V2 dataset' if _vla_saved else 'NOT saved (failed reward gate)')
              + f'  |  V2 now has {_dataset_episode_count} good episodes')
        if _vla_saved:
            # Flush the episode to disk immediately so the file is valid even if kernel dies
            vla_rec.flush_episode()
            # Open Rerun to replay the saved episode
            import subprocess as _sp, pathlib as _pp
            _ds_root = _pp.Path(DATASET_ROOT if 'DATASET_ROOT' in globals() else robot_config.value('paths.lerobot_magpie')).expanduser()  # ~/magpie_control/data/lerobot_magpie
            _ep_files = sorted(_ds_root.glob('data/chunk-*/file-*.parquet'))
            _ep_idx = max(0, len(_ep_files) - 1)
            _rr_cmd = ['python3', '-m', 'lerobot.scripts.lerobot_dataset_viz',
                       '--repo-id', (DATASET_REPO_ID if 'DATASET_REPO_ID' in globals() else 'magpie/grasp'), '--root', str(_ds_root),
                       '--episode-index', str(_ep_idx)]
            _sp.Popen(_rr_cmd)
            print(f'  [VLA] Rerun viewer opening for episode {_ep_idx} ...')
