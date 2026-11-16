# magpie_control

Autonomous grasping stack for the UR5 + MAGPIE gripper. Detects any object by name, computes a force-controlled grasp using physics-based parameters (DeliGrasp via Gemini), and adapts in real-time using depth-based slip detection and a persistent Kalman-filtered grasp memory that improves with each attempt. Logs full VLA training data including a Gemini-based grasp quality reward signal.

Current work is **AutoGrasp V2** (collect any object, delicately) on branch `v2-dev`, driven by [notebooks/v2_collect.ipynb](notebooks/v2_collect.ipynb). V1 is frozen at tag `v1-pipeline`.

## Documentation

**Start at [docs/index.html](docs/index.html)**: it answers "where do I look?" for setting up a machine, running a pickup, collecting data, training on DeltaAI, and the design decisions.

| | |
|---|---|
| Install and common issues | [docs/guides/INSTALLATION.md](docs/guides/INSTALLATION.md) |
| Run a pickup | [docs/guides/RUNNING.md](docs/guides/RUNNING.md) |
| How it fits together | [docs/guides/ARCHITECTURE.md](docs/guides/ARCHITECTURE.md) |
| V2 plan and decisions | [docs/plans/V2_AUTOGRASP_PLAN.md](docs/plans/V2_AUTOGRASP_PLAN.md) · [docs/plans/DECISION_LEDGER.md](docs/plans/DECISION_LEDGER.md) |

## Install

```bash
git clone https://github.com/correlllab/magpie_control.git
cd magpie_control
pip install ".[perception,vlm,recording,dev]" --user

cd ~/ws_ctrl
colcon build --packages-select magpie_msgs magpie_control
source install/setup.bash
```

Dependencies are declared in `pyproject.toml` and locked in `uv.lock`. PyTorch index URLs, the separate SAM3 environment and the `.env` keys are in [docs/guides/INSTALLATION.md](docs/guides/INSTALLATION.md). After cloning, set up the notebook output filter once (see the same guide).

## Safety

This code drives a real UR5. Keep the teach-pendant e-stop within reach whenever the arm is powered; it is the only stop that does not depend on this software.
