# Real-vs-sim check (XLeRobot 0.4.0)

For the next hardware session, start with the [Plan C calibration guide (中文)](CALIBRATION_PLAN_C_CN.md). The [A/B calibration notes (中文)](CALIBRATION_CN.md) describe the existing tools and results.

Captures: `xle_sim_compare/` (capture_pose.py on the robot: 3 poses x {head, left_wrist, right_wrist}
640x480 + raw joint ticks, scene.json with desk / checkerboard placement).

* `compare_real.py` - render the sim in the captured pose (`XLE_HW=xle040`), real | sim | 50/50 sheets.
* `wristcal.py` - wrist intrinsics from the (partially visible) checkerboard: f = 333 px (vfov 71.6 deg),
  same module as the head camera (f = 337 px).
* `boardfit.py` - camera poses in the robot frame from partial boards: candidate grid placements scored
  against the board colour pattern (parity fixed by the full head view).
* `jointfit.py` - joint zeros (raw ticks) + directions + arm-base positions fitted to the wrist-camera poses
  with the SO-101 kinematics, anchored on the head camera; board-placement candidates chosen by kinematic
  consistency.

Result 2026-12-15 (dirs pan -1, others +1 w.r.t. so101_new_calib): zeros right/left
pan 2029/2029, lift 2378/2392, elbow 1939/1843, wrist_flex 2083/1958, wrist_roll 3070/3087; pan axes at
x ~0.08-0.09, y +-0.105 (sim stock: 0.110, +-0.133). Residuals 2-30 mm, ~1 deg. Right arm has a single
usable view: more right-arm captures + tape measurements of the pan-axis positions are needed.

## pi0.5 on the real robot (`robot_side/run_pi05.py`)

Client for an openpi websocket server running `pi05_xlerobot_kitchen_v6` (HF `wangxun1010/pi05_xlerobot_kitchen_v6`,
patch `openpi_xlerobot.patch` in that repo). Reads raw ticks and converts them exactly like `joint_map_xle040.yaml`
(degrees from the calibration mid-range, grippers 0..100), resizes the 640x480 cameras to the training sizes, drives
only the `--arm` arm. Order: `--goto-start` (training start pose), dry run (default), `--execute` [`--async`].
Needs `openpi-client` (openpi/packages/openpi-client) in the robot's Python env. Logs go to `robot_side/pi05_runs/`.
