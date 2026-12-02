# Step 7b: move the prompts into magpie_prompts

Status: **done (2026-12-02).** The prompts were added to magpie_prompts (PR #1, merge
commit 68bd3a6, byte-identical to the interim files); magpie_control pins that commit
and imports `magpie_prompts.prompts...`; the interim folder is in `deleted/`.

History: step 7a (done, 2026-11-16) put every Gemini prompt in
one interim home, `src/magpie_control/prompts/`, and routed the model name and client
through `src/magpie_control/vlm.py`. Step 7b moves that folder into the lab's shared
`correlllab/magpie_prompts` repository. It needs pushes to that repository and
answers from the lab.

## Decisions needed first

1. **Layout.** Does an `autograsp/` subfolder under `src/magpie_prompts/prompts/` fit
   how the lab organises `magpie_prompts`? (Its existing prompts are flat modules such
   as `dg_command_enumerator.py`, plus an `archive/` folder.)
2. **Review.** Who reviews changes in `magpie_prompts`? A prompt edit there changes
   robot behaviour (the grasp judge is the training reward gate).
3. **Style.** The existing `magpie_prompts` modules are plain module-level strings. The
   interim modules use constants plus small functions that fill in values. Keep the
   functions (needed for prompts with numbers in them) or adapt?

## What moves (interim path → magpie_prompts path)

| Interim (`src/magpie_control/prompts/`) | In `magpie_prompts` (`src/magpie_prompts/prompts/`) | Used by |
|---|---|---|
| `autograsp/object_naming.py` | `autograsp/object_naming.py` | notebook cell 8 |
| `autograsp/force_estimation.py` | `autograsp/force_estimation.py` | notebook cell 8 |
| `autograsp/grasp_angle.py` | `autograsp/grasp_angle.py` | `perception/pointcloud_utils.py` |
| `autograsp/grasp_judge.py` | `autograsp/grasp_judge.py` | notebook cell 9 (reward judge) |
| `dg_grasp_descriptor.py` | `dg_grasp_descriptor.py` (beside the existing `dg_*`) | `nodes/deligrasp_node.py` (legacy) |
| `dg_bbox_detection.py` | `dg_bbox_detection.py` | `nodes/deligrasp_node.py` (legacy) |

None of these modules imports anything, so they can be copied as they are.

## Steps

1. In `magpie_prompts`: copy the six files (and the `autograsp/__init__.py`) to the
   paths above; review; merge; note the commit hash.
2. Here, in one commit:
   - bump the pin in `pyproject.toml` (`magpie_prompts @ git+…@<new commit>`), run
     `uv lock`. Today `magpie_prompts` is pinned to `9e130dae…` in the `vlm` extra;
     since the V2 pipeline needs these prompts, consider moving it to the core
     dependencies;
   - change every `from magpie_control.prompts…` import to `from magpie_prompts.prompts…`
     (callers: `pointcloud_utils.py`, `deligrasp_node.py`, notebook cells 8 and 9, and
     `tests/test_prompt_snapshots.py`);
   - move `src/magpie_control/prompts/` to `deleted/` (as every retired file is).
3. Prove nothing changed: `pytest tests/test_prompt_snapshots.py` must pass with the
   **unchanged** `tests/prompt_snapshots.json` (24 prompts, byte for byte). The
   `pointcloud_utils` cases call the real functions through a fake Gemini client, so
   they also prove the wiring.
4. On the lab machine: the installed `magpie_prompts` must match the pin.

## After the move

A prompt change becomes a `magpie_prompts` commit plus a pin bump here, and the pin bump
must regenerate the snapshots on purpose (`MAGPIE_WRITE_PROMPT_SNAPSHOTS=1`), so every
prompt change is visible in this repository's history.
