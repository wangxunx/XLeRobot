# XLeRobot 0.4.0 真机标定：相机标定与手眼 / 关节映射标定

**下一次真机实验请从 [方案 C 执行手册](CALIBRATION_PLAN_C_CN.md) 开始。** 本文保留方案 A、B 的操作和历史结果。方案 B 的角点误差尚未经过独立的夹爪抓取中心测量验证。

本文记录 2026-12-16 在真机上做过的标定方法和完整步骤，供以后复用（换相机、重装支架、重新做 LeRobot 校准后都要重做）。

**标定目标**：让仿真（`XLE_HW=xle040`，SO-101 手臂）和真机在以下三方面一致：
1. **相机内参**：三个相机（头部、左腕、右腕）的焦距、主点、畸变。
2. **相机外参**：
   - 腕部相机相对夹爪（`Fixed_Jaw`）的安装位置和朝向；
   - 头部相机相对机器人的位置和俯仰。
3. **关节映射**：真机舵机读数和仿真 URDF 关节角之间的换算，包括零点和方向，以及夹爪开合、头部两个电机。

**产出文件**（在 `xlerobot_kitchen/` 下）：
- `assets/xle040_calibration.json`：相机内参和腕部相机安装修正，仿真渲染时读取；
- `joint_map_xle040.yaml`：关节映射，数据转换和评测时读取。

---

## 0. 前提和注意事项

| 项目 | 要求 |
|---|---|
| LeRobot 校准 | 标定建立在**当前这份** LeRobot 校准文件之上（`~/.cache/huggingface/lerobot/calibration/robots/xlerobot_2wheels/my_xlerobot_2wheels_lab.json`）。**一旦重新跑 LeRobot 校准，关节映射必须重新生成。** |
| 真机读数单位 | `joint_map_xle040.yaml` 输出的是 LeRobot `use_degrees=True` 时的值：手臂和头部为角度，夹爪为 0–100。真机录数据、运行模型时也必须用 `use_degrees=True`。 |
| 串口权限 | 真机用户要在 `dialout` 组里（`sudo usermod -aG dialout amd`，然后重新登录），否则会报 `Permission denied`。 |
| 相机 | 三个相机分辨率都是 640×480。镜头重新调焦或者相机重装后，要重做内参和外参。 |

---

## 1. 标定板

- **文件**：`xlerobot_kitchen/calib/charuco_7x5_35mm_A4.pdf`，生成脚本是 `calib/make_charuco.py`。
- **规格**：
  - 7×5 格，每格 35 mm；
  - ArUco 标记边长 26 mm，字典 `DICT_4X4_50`；
  - 共 24 个内角点。
- **为什么用 ChArUco，不用普通棋盘格**：
  - ChArUco 的每个角点都有编号。被夹爪挡住，或者被画面边缘截掉一部分，也能准确知道看到的是哪几个格子。
  - 普通棋盘格只看到局部时，可能整体错位一到两格，而且不会报错。我们第一次用普通棋盘格时就踩过这个坑。
- **打印**：
  - 选"实际大小 / 100%"打印；
  - 用尺子量一个黑格，应为 35 mm；
  - 平整地贴在硬板上，四周白边不要剪掉。

---

## 2. 真机端采集工具

- **脚本**：`realcheck/robot_side/capture_pose.py`，真机上放在 `~/project/xle_sim_compare/capture_pose.py`。
- **特点**：
  - 只读，不改舵机力矩，可以手动摆姿态；
  - 每拍一次，保存三张 640×480 PNG 和 `joints.json`。`joints.json` 里包含：
    - 全部关节的原始读数，以及 LeRobot 归一化值、角度值；
    - 每个关节的校准量程；
    - 相机参数，以及检测到的 ChArUco 角点。

```bash
# 在真机桌面上运行（会打开预览窗口，不能通过 SSH 运行）
cd ~/project/xle_sim_compare
python capture_pose.py --live --prefix <前缀>
#   空格 = 拍一组，自动命名为 <前缀>01、02…；Q / ESC = 退出
#   三路画面实时显示检测到的角点数：绿框 ≥ 6 个（可以拍）、橙框 1–5 个、红框 0 个
#   状态栏出现 "MOVED - redo" 表示拍的瞬间关节在动，需要重拍
```

**说明**：
- 头部相机离标定板约 0.5 m，画面里的 ArUco 标记只有约 17 像素宽，OpenCV 默认参数几乎解码不出来。
- 脚本里已经做了处理：调整检测参数（小标记阈值、标记补全），并把图像放大 2 倍再检测。这样头部画面能检测到 14–24 个角点，重投影误差 0.2–0.4 像素。

### `scene.json`（真机端，和 `capture_pose.py` 放在同一目录）
每次拍摄都会把它存进 `joints.json`。标定板位置的量法见示意图 `realcheck/charuco/board_placement_diagram.png`，示例见 `realcheck/robot_side/scene_example.json`。

| 字段 | 量法 |
|---|---|
| `board_near_edge_from_base_front_m` | 从**底座前表面**垂直往前量，到**图案区域**（黑白格外框，不含白纸边）靠近机器人的那条边 |
| `board_lateral_offset_m` | 图案中心相对机器人中线的左右偏移，偏向机器人左侧为正 |
| `board_surface_height_m` | 图案表面到地面的高度，垫块厚度要算进去 |
| `desk_height_m` | 桌面离地高度 |

卷尺量到 ±1 cm 就够了，这几个数只用于交叉核对。

---

## 3. 拍摄流程（约 20–30 分钟）

### 第 1 步：三个相机的内参（每个相机约 15 张，手持标定板）
```bash
python capture_pose.py --live --prefix intr_head_
python capture_pose.py --live --prefix intr_left_
python capture_pose.py --live --prefix intr_right_
```
- 只把标定板拿到要拍的那个相机前面，其他相机拍到什么都无所谓。
- **距离**有远有近：近的时候板子占画面一半以上，远的时候约占四分之一。
- **位置**要覆盖中间、四个角、上下左右边缘（畸变主要在边缘）。
- **倾角**向左、右、上、下各倾斜 20–45°。
- 画面清晰，不能有运动模糊；部分遮挡没关系。

### 第 2 步：手臂姿态（每条臂 8–12 个姿态，板子平放在桌上不动）
```bash
python capture_pose.py --live --prefix arm_
```
- 板子图案朝上，长边（7 格）沿左右方向放；量好位置写进 `scene.json`；拍完第 2、3 步之前**不要挪动**。
- 两条臂可以同时摆、一起拍。每个姿态至少要有一个腕部相机看到板子（绿框）；**头部相机最好也是绿框**。
- **不要摆到机械限位**。目标是每个关节在所有姿态之间都有 30–40° 以上的变化：

| # | 姿态 | 主要让哪个关节变化 |
|---|---|---|
| 1 | 基准：手臂自然前伸，腕部相机在板子上方约 25 cm，斜向下约 45° | — |
| 2 / 3 | 手腕再往下压 20–30° / 手腕抬起约 20° | wrist_flex |
| 4 / 5 | 整条臂水平往里转 20–30° / 往外转约 20° | shoulder_pan |
| 6 / 7 | 抬高伸远（相机离板 35–40 cm）/ 放低收近（相机离板 12–15 cm） | shoulder_lift、elbow |
| 8 / 9 | 腕部 roll 顺时针 / 逆时针拧 30–45° | wrist_roll |
| 10+ | 几个关节一起变的组合姿态 | 多个关节 |

- 断电状态下手臂会往下掉，可以用手扶住大臂，但不要挡住相机视线。

### 第 3 步：头部相机和头部电机（3–4 个姿态）
```bash
python capture_pose.py --live --prefix head_
```
- 手臂收到不挡住头部相机视线的位置，标定板保持在第 2 步的位置。
- 头部分别拍：正前方、水平左转约 20–30°、水平右转约 20–30°、俯仰换一个角度（如果俯仰电机能转动）。
- 每个姿态都要求头部画面是绿框。

### 第 4 步：夹爪全闭读数（用于夹爪换算）
把夹爪完全闭合拍一张（或者直接记下 `left/right_arm_gripper` 的原始读数）。2026-12-16 记录的值是：左 2076、右 1769。

---

## 4. 处理流程（本机）

环境说明：
- `cadvenv`（`~/project/xle_kitchen_env/cadvenv`）里有 OpenCV 5 和 aruco 模块，用于检测和内参；
- 仿真相关的步骤用 `~/project/xle_kitchen_env/venv`，并设置 `XLE_HW=xle040`。

```bash
R=~/project/XLeRobot/xle_sim_compare            # 本机数据目录
C=~/project/XLeRobot/simulation/Maniskill/xlerobot_kitchen/realcheck/charuco
CAD=~/project/xle_kitchen_env/cadvenv/bin/python
PY=~/project/xle_kitchen_env/venv/bin/python

# 4.1 从真机拷贝数据（<robot-user>@<robot-ip> 换成真机的用户名和地址；密码手动输入或用 SSH_ASKPASS）
ssh <robot-user>@<robot-ip> 'cd ~/project/xle_sim_compare/poses && tar cf - intr_* arm_* head_*' | tar xf - -C $R/poses_charuco
scp <robot-user>@<robot-ip>:project/xle_sim_compare/scene.json $R/scene_charuco.json

# 4.2 检测 ChArUco 并标定三个相机的内参
$CAD $C/detect_and_intrinsics.py $R/poses_charuco $R/calib_out
#   输出 calib_out/detections.json、intrinsics.json
#   2026-12-16 结果：RMS 0.25–0.29 px，f ≈ 341–344 px，水平视场角约 86°，k1 ≈ 0.05
#   合格标准：每个相机 RMS < 0.5 px

# 4.3 腕部相机安装位置（手指轮廓拟合）
XLE_HW=xle040 $PY $C/wristcam_mount_fit.py $R/calib_out $R/poses_charuco
#   输出 calib_out/wristcam_mount.json 和叠加图 mount_fit_*.png（绿 = 真机，红 = 仿真，黄 = 重合）

# 4.4 生成标定文件和关节映射（任取一次拍摄的 joints.json，只用里面的 LeRobot 校准量程）
$PY $C/make_calibration.py $R/calib_out $R/poses_charuco/arm_01/joints.json
#   输出 assets/xle040_calibration.json 和 joint_map_xle040.yaml
```

### 4.3 手指轮廓拟合的原理
- 手指和腕部相机刚性相连，所以**固定手指在腕部画面里的位置永远不变**，不管手臂怎么动。
- 取夹爪读数相同的约 30 张腕部照片，先去畸变，再逐像素计算灰度的标准差。变化很小（< 12）的像素就是手指和指根，背景因为一直在变会被滤掉，得到真机手指掩膜。
- 仿真按相同的夹爪开合角度、实测内参，渲染夹爪各连杆的分割图，得到仿真手指掩膜。
- 在官方 Hex-Nut 支架位置的基础上，优化 6 自由度修正（相机坐标系下 3 个旋转、3 个平移），使两个轮廓的对称倒角距离最小（Powell 方法，多个初值）。
- 2026-12-16 的结果：
  - 轮廓误差 28 → 8–12 像素，IoU 约 0.47；
  - 修正量：左腕约 2.5 cm / 11°，右腕约 2 cm / 19°。
- 局限：只靠手指轮廓约束 6 个自由度，个别方向约束偏弱，所以结果是近似值。

### 4.4 关节映射的约定（方案 A）
SO-101 官方 URDF（`so101_new_calib`）的零位，就是 LeRobot 校准时摆的"中间位置"（homing 姿态，原始读数 2048）。所以：

```
手臂（5 个关节，方向全部 +1）：q_sim = (raw - zero_raw) · 2π/4096
    zero_raw: shoulder_pan / shoulder_lift / elbow_flex / wrist_flex = 2048，wrist_roll = 3072
真机值（use_degrees=True）：value = (raw - mid) · 360/4095，mid = (range_min + range_max) / 2
  => joint_map: value = deg(q_sim) - offset_deg，offset_deg = (mid - zero_raw) · 360/4095

夹爪：q_sim（ManiSkill Jaw，全闭为 0）= (raw - closed_raw) · 2π/4096
      value = 100 · (raw - range_min) / (range_max - range_min)
  => joint_map: q0_rad = (range_min - closed_raw)·2π/4096，q100_rad = (range_max - closed_raw)·2π/4096

头部：pan  q = -(raw - 2036)·2π/4096
      tilt q = +(raw - 1714)·2π/4096    （raw 2222 对应俯仰 44.9°）
```

- **wrist_roll 零点为什么是 3072：** 每一轮拟合（3060–3210）都落在 3072 附近，相当于 LeRobot 中间位置和 URDF 零位相差 90°。
- **方向全部 +1：** 32 种方向组合全部拟合过，两条臂都是全 +1 最好。
- **精度：** 每个关节仍可能有几度偏差，取决于 LeRobot 校准时"中间位置"摆得准不准。

---

## 5. 验证

```bash
# 5.1 映射来回换算 + 仿真腕部画面和真机手指的重合度（应和 4.3 的 IoU 一致）
XLE_HW=xle040 $PY $C/verify_calibration.py $R/calib_out $R/poses_charuco

# 5.2 真机和仿真同姿态叠加比对（真机 | 仿真 | 50/50 叠加）
XLE_HW=xle040 $PY ../compare_real.py --poses-dir <含 poses/ 和 scene.json 的目录> --out /tmp/cmp_out --params <零点表.json>

# 5.3 用一小批试采数据重新转换，再跑 15 项自动检查
XLE_HW=xle040 XLE_WORK_HEIGHT=0.74 $PY ../../to_lerobot.py --raw <raw 目录> --out <输出目录>
$PY ../../scripts/validate_pilot.py --raw <raw 目录> --dataset <输出目录>
```

2026-12-16 的验证结果：
- 映射来回换算误差 < 1e-7 rad；
- 之前拍的姿态按新映射算出的值，和 LeRobot `use_degrees` 给出的角度完全一致（例如 15.69°）；
- 用新标定重新转换 90 条试采数据，15 项检查全部通过。

---

## 6. 走过的弯路（避免重复）

| 问题 | 原因 / 教训 |
|---|---|
| 仿真手臂和真机对不上 | ManiSkill 自带的 XLeRobot 资产是 **SO-100** 手臂，0.4.0 用的是 **SO-101**。现在用 `so101_arms.py` 替换成官方 SO-101 模型。**以后先按硬件文档核对仿真模型的版本。** |
| 手量的 URDF 零点不对 | 手工把关节摆到"URDF 零位"很容易摆错，wrist_roll 曾差约 90°，shoulder_lift 和 elbow 差约 100°。改用 LeRobot 约定（方案 A）。 |
| 普通棋盘格只拍到局部 | 对应到哪几个格子有歧义，可能整体错位两格。改用 ChArUco。 |
| 头部相机检测不到 ChArUco | 标记太小。检测前把图像放大 2 倍，并调整检测参数。 |
| 整体优化（`joint_calib.py`）不收敛 | 只有 12 个姿态时，关节零点、相机安装位置、手臂底座位置、标定板位置、头部相机这几组未知量会互相抵消误差。即使给了先验，也会把底座挪 10 cm 以上。**结论：要么固定好参考，要么换方案 B。** |
| 腕部相机安装和官方支架不同 | 差约 2 cm、10–19°，先用手指轮廓单独标定。 |
| 真机读数单位 | 默认是 −100–100 的归一化值，和仿真映射的角度值不同。**必须用 `use_degrees=True`。** |

---

## 7. 方案 B：以手臂底座为参考的手眼标定（2026-12-16/17 已完成）

### 7.1 结果和用法
- 生成文件：`joint_map_xle040_planb.yaml`、`assets/xle040_calibration_planb.json`。用环境变量 **`XLE_CALIB=planb`** 启用；
  不设置时默认仍是方案 A（v6 数据集是用方案 A 转换的，评测和部署 v6 训练出的策略时必须保持方案 A）。
- 相对方案 A 的零点修正（度）：

| | 肩部水平 | 肩部抬升 | 肘 | 腕俯仰 | 腕旋转 |
|---|---|---|---|---|---|
| 左臂 | −1.2 | +28.4 | −29.0 | +3.9 | 0（3072） |
| 右臂 | −7.1 | +7.3 | +9.5 | −0.5 | 0（3072） |

  两条臂的肩部抬升、左臂肘的零位正好是 LeRobot 校准量程的中点。
- 腕部相机安装位姿使用手眼标定的结果（和官方 Hex-Nut 支架相差 1.5–3°、1–2 cm）；腕部相机近裁剪面设为 3 cm，避免仿真相机看到自己的外壳。
- 端到端验证（`charuco/verify_planb.py`，真机读数 → 关节映射 → 仿真 URDF 和传感器 → 角点投影）：
  方案 A 32–55 px，方案 B 3–6 px。

### 7.2 采集流程（`robot_side/play_check.py`）
1. 标定板贴在硬平板上，放在机器人正前方，大致摆正，四角用胶带固定；两条臂都拍完之前不能动。卷尺量到厘米级即可，只用于交叉检查。
2. `python play_check.py --arm left --session <名字>`，右臂同理（会话名相同）。每个姿态：`t` 松开力矩 → 手扶着摆好 → `t` 锁住 → 手离开 →
   等 `STEADY` → `c`。按 `c` 后，工具先由舵机把每个关节往回退 3.5° 再转回原位，用来清除手摆姿态留下的隐藏间隙（0.5–4°），
   然后连续取约 0.6 s 的画面，检查合格后才保存。每条臂约 15 个姿态，窗口里会显示各关节的覆盖范围。
3. `s` 键只做复位、不拍照，用来检查复位效果是否可重复（第二次复位时相机转动应小于 0.2°）。

### 7.3 求解
```bash
C=xle_sim_compare; S=$C/handeye
XLE_HW=xle040 $PY charuco/solve_planb.py $S/planb2 --intrinsics $C/calib_out/intrinsics.json --scene $C/scene_planb1.json \
    --mount $C/calib_out/wristcam_mount.json --out $C/calib_out/planb2_result.json          # 单次采集，用作初值
XLE_HW=xle040 $PY charuco/solve_planb_multi.py $S/planb1 $S/planb2 --init $C/calib_out/planb_multi_result.json \
    --intrinsics $C/calib_out/intrinsics.json --scene $C/scene_planb1.json --mount <手指轮廓 json> \
    --official-prior 5,5 --validate 1:0 --out $C/calib_out/planb_multi_official_prior.json  # 多次采集联合求解 + 跨会话验证
$PY charuco/make_calibration.py $C/calib_out $C/poses_charuco/arm_01/joints.json \
    --handeye $C/calib_out/planb_multi_official_prior.json --near 0.03                        # 写出 *_planb 两个文件
XLE_HW=xle040 XLE_CALIB=planb $PY charuco/verify_planb.py --sessions $S/planb1 $S/planb2 \
    --intrinsics $C/calib_out/intrinsics.json --limits $C/poses_charuco/arm_01/joints.json --out $C/calib_out/verify_planb
```

### 7.4 走过的弯路
| 问题 | 原因 / 教训 |
|---|---|
| 关力矩、用手扶着拍，求解不收敛 | 每个关节在编码器和连杆之间有约 0.5–1.3° 的隐藏间隙，手的力会把它推到随机的位置并停住。必须开力矩、手离开，并先用舵机复位 |
| 只用 15 个姿态时，左臂的肘和腕俯仰有两个解 | 两个解给出的腕部相机位姿几乎一样；合并两次采集，再参考 LeRobot 量程中点来判断 |
| 用手指轮廓推腕旋转零点 | 手指轮廓有歧义（旧掩膜推出 +14°，新掩膜推出 −18°），不可靠。腕旋转零点保持 3072，安装位姿用手眼标定的结果 |
| 手指掩膜漏掉了白色鳍条 | 自动曝光使白色区域在不同图之间变化很大；改用"白色像素多数投票 + 深色区域波动小"来提取掩膜 |
| 板子观测的验收阈值设成 1.5 px | 3D 打印手臂每个姿态有约 0.5–1° 的随机误差，实际能达到 3–6 px；改用跨会话预测误差（新标定 6 px，方案 A 约 60–100 px）作为判据 |
| 仍未解决 | 左腕相机沿光轴比右腕靠后约 16 mm（板子数据坚持这个结果）；仿真里夹爪在真机闭合读数下没有完全合拢 |

---

## 8. 文件索引

| 文件 | 用途 |
|---|---|
| `calib/charuco_7x5_35mm_A4.pdf`、`calib/make_charuco.py` | 标定板 |
| `realcheck/robot_side/capture_pose.py` | 真机采集（部署到真机的 `~/project/xle_sim_compare/`） |
| `realcheck/robot_side/scene_example.json` | `scene.json` 示例 |
| `realcheck/charuco/board_placement_diagram.png`、`make_board_diagram.py` | 标定板放置的测量示意图 |
| `realcheck/charuco/detect_and_intrinsics.py` | ChArUco 检测 + 三个相机的内参 |
| `realcheck/charuco/wristcam_mount_fit.py` | 腕部相机安装位置（手指轮廓拟合） |
| `realcheck/charuco/joint_calib.py` | 整体优化（实验性，见第 6 节） |
| `realcheck/charuco/make_calibration.py` | 生成 `assets/xle040_calibration.json` 和 `joint_map_xle040.yaml`（加 `--handeye` 时生成 `*_planb`） |
| `realcheck/robot_side/play_check.py`、`torque_hold.py` | 方案 B 采集（力矩锁定、复位、稳定检测）、间隙检查 |
| `realcheck/charuco/solve_planb.py`、`solve_planb_multi.py`、`verify_planb.py` | 方案 B 求解、多次采集联合求解、端到端验证 |
| `realcheck/charuco/verify_calibration.py` | 验证：仿真和真机手指重合度、映射来回换算 |
| `realcheck/compare_real.py` | 真机和仿真同姿态的渲染比对 |
| `robot.py`（`sensor_overrides`、`calibrated_K`、`official_wrist_camera_pose`） | 仿真读取标定结果 |
| `to_lerobot.py`（`JointMap`、`default_joint_map`） | 转换时读取关节映射，`XLE_HW=xle040` 时自动选用 |
