# ROS2 node API

> Moved from the repository README (rollout step 3). Cell names such as `c01`, `c04`,
> `mem_manager` and `17ea9af9` refer to the original `magpie_demo.ipynb` walkthrough,
> not to the current `notebooks/v2_collect.ipynb`; this guide is updated when the
> notebook is split (rollout step 10).

## Gripper (`/gripper/*`)

| Service | Type | Description |
|---|---|---|
| `/gripper/open` | Trigger | Open fully |
| `/gripper/close` | Trigger | Close to contact (motor stall detection) |
| `/gripper/set_force` | SetGripperForce | Set max grip force (N) |
| `/gripper/set_position` | SetGripperPosition | Move to absolute position (mm) |
| `/gripper/clear_error` | Trigger | Re-enable motor after AX-12 overload shutdown |
| `/gripper/calibrate` | Trigger | Calibrate open/close limits |

Topic: `/gripper/state` (10Hz) — `position` mm, `force` N, `temperature` °C, `contact_detected` bool

**Notebook wrappers (c04):**
```python
node.open_g()            # open fully
node.close_g()           # close to contact
node.set_force(n)        # set force limit in N
node.set_pos(mm)         # move to position in mm
node.clear_err()         # clear AX-12 overload
node.gs                  # read current GripperState
```

## Arm (`/arm/*` or `/ur5/*`)

| Method | Description |
|---|---|
| `node.move(pose, spd)` | Move TCP to 4×4 pose matrix at speed (m/s) |
| `node.teach()` | Enable freedrive (teach) mode |
| `node.unteach()` | Disable freedrive mode |
| `node.tcp` | Read current TCP pose (4×4 numpy matrix) |
| `node.spin(n)` | Spin ROS executor n times (flush callbacks) |

## Camera

Topic: `/camera/gripper_camera/camera/color/image_raw` — RGB, 10Hz
Topic: `/camera/gripper_camera/camera/depth/image_rect_raw` — uint16 mm, 10Hz

```python
node.color     # latest RGB frame (numpy HxWx3 uint8)
node.depth     # latest depth frame (numpy HxW uint16, mm)
node.caminfo   # camera intrinsics (k matrix: fx, fy, cx, cy)
```

## Slip guard (`/slip_guard/*`)

| Service | Description |
|---|---|
| `/slip_guard/enable` | Start monitoring — captures reference depth on first frame |
| `/slip_guard/disable` | Stop monitoring |

Topic: `/slip_guard/config` — `Float32MultiArray [force_n, slip_thresh, obj_u, obj_v, force_step]`
Topic: `/slip_guard/events` — timestamped event log strings (REFERENCE, RECLAMP, ENABLED, DISABLED)

```python
# c04 wrapper:
node.slip_guard_enable(force_n, slip_thresh, obj_u, obj_v, force_step)
node.slip_guard_disable()
```
