# Stage 1 M4: the real control path in URSim

2026-12-01, branch `ochs`, run on the robot PC (`wxie-pc`, Python 3.10.12) against the `universalrobots/ursim_cb3` container on the same machine (`127.0.0.1`). The real arm at 192.168.0.4 was never addressed. Design doc: milestone M4.

## Result

Every M4 check passed.

| Check | Result |
|---|---|
| Loop holds its rate for 60 s | 7,500 ticks, mean 125.0 Hz (target 125), worst period 8.2 ms, p99 8.0 ms, **0 overruns** |
| Force abort ends with speedL at zero | Aborted at 40 N (limit 15 N); last speedL zero; measured TCP speed 0.00 mm/s after 0.5 s |
| Workspace box fires | Aborted on leaving the box; last speedL zero; 0.00 mm/s |
| Timeout fires | Outer loop timed out at 1.0 s; last speedL zero; 0.00 mm/s |
| An exception stops the arm | Simulated sensor failure; last speedL zero; 0.00 mm/s |
| Refuses to start while `ur5_node` runs | `REFUSED: ur5_node is running and would fight over the arm` |
| Refuses to start outside the workspace box | `REFUSED: fingertip [-0.1272, -0.42, -0.0849] is outside the workspace box` (URSim's folded default pose, checked against the config box) |

"Speed 0.00 mm/s" is the arm's own measured TCP speed (`getActualTCPSpeed`), read 0.5 s after the stop. It confirms the arm actually stopped, not just that a zero command was sent. URSim has no contact, so the force readings in these checks are stand-ins (`ZeroForceSensor`, and a sensor that spikes or fails on cue).

Reproduce on the robot PC with URSim running, powered on and brakes released:

    URSIM_IP=127.0.0.1 PYTHONPATH=src python3 -m pytest tests/test_robot_backend_ursim.py -m integration -v
    PYTHONPATH=src python3 tools/experiments/hybrid/m4_control_path.py --robot-ip 127.0.0.1 --live --workspace-around-start

## Bug found and fixed

The `ur5_node` refusal happened **after** connecting to the arm. `UR5_Interface.start()` first stops whatever script the controller is running (through the dashboard), then takes the RTDE control connection. On the real arm that would already knock out a running `ur5_node` before refusing.

The fix: `check_no_ur5_node()` now runs before connecting, in both the script and the URSim tests. It is repeated inside `preflight()` in case `ur5_node` started in the meantime. A test checks the order. The fix was verified offline; the URSim refusal run above predates it.

## Notes for M5 and later

- The loop held 125 Hz with a fake sensor. In M5 the NetFT request-response read joins every tick. At 250–500 Hz a read takes 2–4 ms of the 8 ms budget, so the loop's rate needs re-checking with the real sensor in the loop.
- `--workspace-around-start` builds the box ±10 cm around wherever the arm is. It is refused for any IP other than `127.0.0.1`/`localhost`, so it can't loosen the box on the real arm.
- The real-arm box in `config/robot.yaml` (`hybrid.controller.workspace_*`) is still a placeholder, to be set around the fixture before M6.
