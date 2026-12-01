# Stage 1 M3: both primitives in MuJoCo

2026-12-01, branch `ochs`. Design doc: "Stage 1 Design: Hybrid Servoing in AutoGrasp", milestone M3.

## Result

The M3 check passes, using the amended wording below. The hybrid (OCHS) controller succeeded in all 1,000 of its trials, with no aborts. The velocity-only baseline failed where model error puts its planned path in conflict with the real object.

**Check (amended 2026-12-01).** The design doc said "hybrid succeeds more often than velocity-only at every error level, with no aborts at zero error". That can't be met in rows where velocity-only also succeeds every time. The check now reads: *hybrid succeeds at least as often as velocity-only at every error level, strictly more often wherever velocity-only falls below 100 %, with no aborts at zero error.*

| Primitive | Model error | Hybrid | Velocity-only | Median peak force, hybrid / velocity-only |
|---|---|---|---|---|
| Block tilt | −10 mm | **100/100** | 0/100 (fingertip slipped) | 8.9 / 8.9 N |
| Block tilt | −5 mm | **100/100** | 39/100 (fingertip slipped 61) | 7.0 / 7.0 N |
| Block tilt | 0 | 100/100 | 100/100 | 6.0 / 5.8 N |
| Block tilt | +5 mm | 100/100 | 100/100 | 5.6 / 6.5 N |
| Block tilt | +10 mm | 100/100 | 100/100 | **5.4 / 8.6 N** |
| Lever-up | −10 mm | **100/100** | 91/100 (stopped short 9) | 13.3 / 13.3 N |
| Lever-up | −5 mm | 100/100 | 100/100 | 10.7 / 10.7 N |
| Lever-up | 0 | 100/100 | 100/100 | 8.9 / 8.9 N |
| Lever-up | +5 mm | 100/100 | 100/100 | 8.1 / 8.1 N |
| Lever-up | +10 mm | 100/100 | 100/100 | 7.5 / 8.1 N |

Reproduce with:

    python tools/experiments/hybrid/run_primitive.py --sweep --trials 100 --workers 10

(about 9 minutes on 12 cores; needs `pip install -e .[sim]`).

## How a trial runs

- **The scene is the truth.** It is built from the `config/robot.yaml` geometry. Each trial seed varies the object mass by ±10 % and where the fingertip touches by ±1 mm.
- **Model error goes into the planner only.** The planner's object size, and its pivot or wall position, are shifted by the error. The scene is never changed (design doc, "Evaluation").
- **Start-up sequence:**
  1. Zero the sensor at the start pose.
  2. Press the fingertip onto the object until the force is established.
  3. Anchor the angle estimate at the known start angle.
  4. Preload the first planned forces with the velocities held at zero, then anchor again.
  5. Release the object.

  Both controllers get the identical start, from the same seeds.
- **Main loop:** an OCHS step at 10 Hz, with the inner loop at 125 Hz. Commands take effect 16 ms after they are sent, and sensor readings arrive at 250 Hz with 0.05 N of noise.
- **Success:** the true object angle ends within 3° of the goal, with no abort.
- **Failure labels:**
  - force abort
  - fingertip slipped (more than 5 mm along the face, beyond the expected rolling)
  - lost contact
  - stopped short (the estimate said the goal was reached; the object had not got there)
  - stuck (timed out)

## What M3 changed, and why

Each of these was found by tracing failed trials. Each is a change to the plan in the design doc.

1. **Preload before moving.** At k_f = 0.0005 (m/s)/N the force loop takes about 0.35 s to settle. If the velocity axes start while the force is still building, the fingertip slips at once. This is the doc's "force loop too slow" risk, showing up in simulation.
2. **Anchor the angle estimate at the known start state.** A geometry error in the model shows up mostly as a constant offset in the estimate, and so does the fingertip pressing into the contact's compliance. Without anchoring, a 5 mm block-size error made the estimate read 30° while the block was at 26.6°.
3. **Model the ball tip's rolling exactly.** The tool never turns, so the ball rolls r·Δθ along the face as the object turns (measured: 1.7 mm over 22° with a 5 mm tip). Every point of a non-turning ball moves with its centre. So the fingertip contact row uses the face point the ball touches, not the ball's centre, and the estimate follows the rolled path.
4. **Use a closest-point angle estimate.** The tilt angle is taken as the angle whose planned fingertip position is closest to the measured one. Lever-up's earlier height-only estimate read 5° low under preload.
5. **Use a stricter fingertip friction guard for lever-up (planning μ 0.5, window 26–46°).**
   - The minimum-norm force QP (OCHS Eq. 30) always puts the fingertip force on the edge of the guard's friction cone. The guard is therefore the only slip margin.
   - At planning μ 0.8 against a true 1.0, every lever-up trial slipped; at 0.5 none did. The OCHS paper advises this (Sec. III-C: make the guards "stricter than necessary").
   - With one fixed contact, the friction the plan needs is near zero at one tilt and grows about 0.07 per degree either side. The window has to sit where that stays under the guard.
6. **Simulator settings:** MuJoCo's `noslip_iterations`, and collision through explicit contact pairs only.
   - Without `noslip_iterations`, soft-contact creep read as slip and threw the estimate off by 4°.
   - With explicit pairs, each contact gets exactly the friction the scene configures.

## What this means for the hardware milestones

- **Lever-up is a weak test of hybrid control as configured.** The tile slides freely on the table and wall, so a wrong length or wall position never puts the plan in conflict with the object, and velocity-only does as well. Model errors in tile thickness or contact location would test it properly; worth adding before M8.
- **Lever-up needs slick sliding surfaces.** The plan treats the table and wall as frictionless. Both controllers worked at μ ≤ 0.05 and both failed at μ = 0.1, so M8 needs PTFE-like surfaces, or a planner that models sliding friction.
- **Lever-up can't start from a tile lying flat.** The push has no lever arm at 0°. A single fixed contact also only covers about 20° of tilt, so a full lever-up would need the fingertip to move along the tile.
- **The block needs a high-friction pivot.** The pivot needs μ ≥ 0.5 whatever the fingertip does, which is why the paper used a rubber sheet (1.5 mm) and not cloth.
- **The fingertip's real friction must clearly exceed the planning guard.** The planning μ is 0.8 for the block and 0.5 for lever-up.
- **Placeholders to measure before M5–M8:** block mass, tile geometry, tip radius and friction, the sensor rate and noise, and the CB3's command latency. They are marked PLACEHOLDER in `config/robot.yaml`.
