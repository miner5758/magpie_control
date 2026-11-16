# Retired files

Files retired during the Auto-Grasp restructure (see the Restructure Plan, rollout
step 2). Nothing here is packaged, imported, installed or tested. Each file was moved
with `git mv`, so `git log --follow deleted/<name>` shows its full history.

To restore a file: `git mv deleted/<name> <original path>` (and undo any reference
removal listed under Notes). The tag `pre-cleanup` also holds the whole tree as it
was before the restructure.

| File | Original path | Why retired | Step |
|---|---|---|---|
| `gripper_node` | `scripts/gripper_node` | 7-line wrapper duplicating the `gripper_node` console_scripts entry point in setup.py | 2.2 |
| `ft_sensor_node` | `scripts/ft_sensor_node` | 7-line wrapper duplicating the `ft_sensor_node` console_scripts entry point in setup.py | 2.2 |
| `BT.py` | `src/magpie_control/BT.py` | Behaviour-tree helpers (522 lines); imported by nothing; only user of py-trees | 2.3 |
