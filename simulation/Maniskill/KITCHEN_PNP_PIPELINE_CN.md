# XLeRobot 厨房抓取摆放仿真数据流水线方案（ManiSkill + CPU）

> 目标：在 ManiSkill 的厨房场景中，让 XLeRobot 完成「抓取并摆放 面包 / 马克杯 / 水果」类任务，
> 批量生成带语言指令的示范数据，输出为 openpi 可直接训练 **π0.5** 的 LeRobot 数据集。
>
> 约束：AMD Radeon 平台，**物理仿真只用 CPU 后端**（`sim_backend="cpu"`），不依赖 PhysX GPU，也不使用 PR174 的 HIP 移植。
> 渲染仍走 Vulkan（radv），这条路径在本机 ReplicaCAD 上已验证可用（见 `artifacts/xlerobot_replicacad_cpu_physics*.png`）。

---

## 0. 已核实的现状（2026-12-07）

| 项目 | 现状 | 来源 |
|---|---|---|
| ManiSkill 环境 | `mani_skill 3.0.1`、`sapien 3.0.3`、`mplib 0.1.1`、`torch 2.9.1+rocm7.2.1`；**未装** `lerobot`、`robocasa`、`pyarrow` | `/home/xunwang2/project/repro-pr174-20261113/venv` |
| 本地资产 | 只有 `~/.maniskill/data/scene_datasets/replica_cad_dataset` 和 `robots/xlerobot`；**没有** RoboCasa、YCB | `~/.maniskill/data` |
| 磁盘 | 根分区剩 **106 GB**（使用率 99%） | `df -h` |
| 算力 | 128 核 CPU、503 GB 内存、多张 Radeon AI PRO R9700（gfx1201，32 GB） | `nproc` / `rocm-smi` |
| XLeRobot agent | `uid="xlerobot"`，17 个自由度：底盘是 3 个虚拟关节 `root_x/y/z`，控制器为 `PDBaseForwardVel`（只有前进速度和偏航角速度两维，**不能横移**）；两臂各 5 关节 + `Jaw`；头部 pan/tilt；3 个相机 `fetch_head`（256²）、`fetch_right_arm_camera`、`fetch_left_arm_camera`（128²）；`is_grasping()` 用 `get_pairwise_contact_forces` 实现，**CPU 后端可用** | `agents/xlerobot/xlerobot.py` |
| 几何（FK 实测） | 两臂基座高 ≈ **0.76 m**，夹爪可达 z ≈ **0.65–1.19 m**，零位时夹爪在基座前方约 0.25 m。**0.9 m 标准台面可达**，但需要停在离台面很近的位置 | URDF 正运动学采样 |
| RoboCasa（ManiSkill 移植） | `RoboCasaKitchen-v1`，`SUPPORTED_ROBOTS=["fetch","none"]`；机器人相关逻辑写死在 `scene_builder.py` 的 3 处（`ROBOT_FRONT_FACING_SIZE`、碰撞位、`initialize()` 里的位姿设置）；任务通过子类实现 `_get_obj_cfgs()` 钩子来生成物体；**没有奖励和成功判定** | `mani_skill/envs/tasks/mobile_manipulation/robocasa/kitchen.py`、`utils/scene_builder/robocasa/scene_builder.py` |
| RoboCasa 物体库 | 已注册类别：`bread`、`baguette`、`croissant`、`mug`、`coffee_cup`、`cup`、`milk`、`apple`、`banana`、`orange`、`lemon`、`lime`、`peach`、`pear`、`kiwi`、`mango`、`avocado`、`plate`、`bowl`、`tray` 等；网格从 `~/.maniskill/data/scene_datasets/robocasa_dataset/assets/objects/{objaverse,aigen_objs}` 加载，**不需要**安装上游 `robocasa` 包（`kitchen.py:317` 只有回放 `info` 路径才用到它，我们不走那条路径） | `utils/scene_builder/robocasa/objects/kitchen_objects.py` |
| 现有录制脚本 | `examples/demo_ctrl_ee_keyboard_record_dataset.py` 自称 `codebase_version 3.0`，实际是“逐帧 PNG + 每个 episode 一个 parquet”，**并不是**标准 LeRobot 格式；声明的图像尺寸 480×640 也和相机实际分辨率不一致；state/action 是 16 维匿名 `joint_i`。**不能直接用于训练**，只可借鉴它的遥操作逻辑 | 同上 |
| 真机数据格式 | `software/src/robots/xlerobot/xlerobot.py`：state/action 均为 17 维，顺序为 `left_arm_{shoulder_pan,shoulder_lift,elbow_flex,wrist_flex,wrist_roll,gripper}.pos`、`right_arm_*`（同上 6 个）、`head_motor_{1,2}.pos`、`x.vel`、`y.vel`、`theta.vel`；默认 `use_degrees=False`，即关节归一化到 ±100、夹爪 0–100；默认相机配置为空 | 真机 plugin |
| openpi | `pi05_bench` 中 openpi 固定在 `215abfb`，依赖的 lerobot 固定在 `0cf86487`，属于 **v3 之前的数据格式**；本地 `project/lerobot` 是 0.7.1，`CODEBASE_VERSION="v3.0"`。两者格式**不兼容** | `pi05_bench/Dockerfile.pi05`、`lerobot/src/lerobot/datasets/dataset_metadata.py` |

---

## 1. 总体流水线

```
 ┌───────── 场景 ─────────┐   ┌──── 物体 ────┐   ┌──────── 任务 ────────┐
 │ RoboCasa 厨房           │ + │ 面包/杯/水果  │ + │ 3 类 PnP + 成功判定  │
 │ (XLeRobot 适配子类)     │   │ + 容器 + 干扰物│   │ + 语言模板 + 随机化  │
 └──────────┬─────────────┘   └──────┬───────┘   └──────────┬───────────┘
            └───────────────┬────────┴──────────────────────┘
                            ▼
   【采集 A：只跑物理】 脚本/运动规划专家 × N 个 CPU 进程
        → ManiSkill RecordEpisode（h5：env_states + actions，无图像），只保留成功轨迹
   【采集 B：人工】 VR/键盘遥操作（少量、难例），同样输出 h5
                            ▼
   【渲染】 replay_trajectory --use-env-states 重放，按需渲染 3 路相机（可多进程）
                            ▼
   【格式】 h5 → LeRobot 数据集（键名和顺序对齐真机，单位为度，mp4 视频，task 存语言指令）
                            ▼
   【训练】 openpi：自定义 pi05_xlerobot 配置 → compute_norm_stats → 微调
```

**关键设计：物理和渲染分两步做。**
- 先用纯物理的方式采集（obs_mode 设为 `state_dict` 或 `none`），CPU 上很快。
- 然后只对成功轨迹做相机渲染。相机位姿、分辨率以后要改，只需重放渲染，不用重新采集。

---

## 2. 代码组织（全部放在仓库内，不改 site-packages）

```
simulation/Maniskill/xlerobot_kitchen/
├── __init__.py              # 导入即注册：agent 的 urdf 路径指向仓库 assets，并注册 env 和 scene builder
├── robot_patch.py           # XLeRobot 接入 RoboCasa 的适配（见 §3）
├── kitchen_env.py           # XLeRobotKitchenEnv(RoboCasaKitchenEnv)：相机、观测、通用成功判定工具
├── tasks/
│   ├── base_pnp.py          # 通用 PnP 任务基类：物体采样、目标容器、成功判定、语言模板
│   ├── pnp_bread.py         # XLeKitchen-PnPBread-v1
│   ├── pnp_mug.py           # XLeKitchen-PnPMug-v1
│   └── pnp_fruit.py         # XLeKitchen-PnPFruit-v1
├── experts/
│   ├── ik_5dof.py           # 5 自由度单臂 IK（位置 + 腕部俯仰，参考现有 inverse_kinematics 加 mplib）
│   └── scripted_pnp.py      # 分阶段专家：接近 → 下降 → 闭合 → 抬起 → 移到目标上方 → 下放 → 张开 → 回撤
├── collect.py               # 多进程采集（CPU 后端），只保留成功的 h5
├── teleop_collect.py        # 基于 examples/demo_ctrl_action_ee_VR.py / 键盘脚本的人工采集
├── render.py                # 调用 replay_trajectory 批量渲染
├── to_lerobot.py            # h5 → LeRobot 数据集（对齐真机键名和单位）
├── joint_map.yaml           # 仿真关节 → 真机键名、符号、零位偏置、夹爪映射
└── README_CN.md
```

**复用的现有代码：**
- `agents/xlerobot/xlerobot.py`：控制器、`is_grasping`、`tcp_pose`、`tcp_pose_2`。
- `examples/demo_ctrl_ee_keyboard_record_dataset.py` 里的 `inverse_kinematics(l1,l2)`、`get_mapped_joints()`。
- ManiSkill 自带：`RecordEpisode`、`mani_skill.trajectory.replay_trajectory`、RoboCasa 的 placement sampler 和 `sample_object()`。

---

## 3. 场景：RoboCasa 厨房 + XLeRobot 适配

1. **下载资产**：`python -m mani_skill.utils.download_asset RoboCasa`。
   - 下载前先确认压缩包大小。磁盘只剩约 106 GB，需要给后续数据留出空间。
   - 解压后检查 `assets/objects/objaverse/{bread,mug,apple,…}` 是否存在。如果物体网格不在包里，再单独补下载。
2. **接入 XLeRobot**（在 `robot_patch.py` 里用子类或注册表扩展实现，不修改已安装的包）：
   - `XLeRobotKitchenEnv.SUPPORTED_ROBOTS = ["xlerobot"]`。
   - `ROBOT_FRONT_FACING_SIZE["xlerobot"] ≈ 0.35~0.45`。这个值决定机器人停在台面前多远，需要在 M1 里调到夹爪能覆盖台面前沿约 30 cm。
   - 继承 `RoboCasaSceneBuilder`，补上 xlerobot 的两个分支：
     - 碰撞位：照搬 fetch 分支。xlerobot 的 agent 本来就使用 `FETCH_WHEELS/BASE_COLLISION_BIT`。
     - `initialize()`：设置 `keyframes["rest"].qpos` 和 `robot_poses[env_idx]`。**不补这一步，机器人会停在 `_load_agent` 设置的 z=5 m 处。**
   - 初始位姿：每个任务通过 `init_robot_base_pos` 指定参考台面，再加 ±3 cm、±5° 的随机扰动。
   - 手臂初始姿态：在 rest 关键帧基础上抬起到台面上方的“预备姿态”，避免一开局就撞到台面。
3. **场景多样性**：
   - 首批限定少量没有岛台的布局（`layout_ids=-2` 的子集）和全部风格。
   - 跑通之后再放开到全部布局。
   - 每个 episode 记录 `layout_id` 和 `style_id`，评估时按布局划分训练集和测试集。
4. **底盘策略（v1）**：
   - 每个 episode 开始时机器人已经停在台面前，**全程底盘不动**，只做桌面操作。数据中 `x/y/theta.vel` 记为 0。
   - 走到台面这一步放到 v2（见 §9）。原因是仿真底盘控制器不能横移，和真机三轮全向底盘的动作空间不一致。

---

## 4. 物体

| 角色 | 类别（RoboCasa `obj_groups`） | 说明 |
|---|---|---|
| 面包 | `bread`、`croissant`（`baguette` 只在 v2 用） | 法棍太长，5 自由度夹爪抓取成功率低 |
| 杯子 | `mug`、`coffee_cup`、`cup` | 语言指令区分“咖啡杯”“马克杯” |
| 水果 | `apple`、`orange`、`lemon`、`lime`、`peach`、`pear`、`kiwi`、`banana` | 香蕉形状细长，单独统计成功率 |
| 目标容器 | `plate`、`bowl`、`tray` | 面包 → 盘子，水果 → 碗，杯子 → 托盘或指定台面区域 |
| 干扰物 | 从以上类别和 `milk` 等中随机选 1–3 个 | 迫使模型依赖语言指令 |

**筛选规则**（实现在 `base_pnp.py` 中）：
- 只保留包围盒最短边不超过夹爪最大开口的实例，SO-101 夹爪大约 6–7 cm，在 M1 实测确认。
- 只保留质量合理、网格没有破洞的实例。`kitchen_objects.py` 已经通过 `exclude` 排除了一部分问题实例。
- 物体实例按 9:1 划分训练集和保留集，用于测试模型能否泛化到没见过的实例。

---

## 5. 任务定义

三个环境共享 `base_pnp.py`。每个环境的 `_get_obj_cfgs()` 返回：1 个目标物体、1 个目标容器、1–3 个干扰物，摆放范围都限定在参考台面上机器人可达的区域内。

| 任务 ID | 语言模板（每次随机选一个，并替换物体名） | 成功判定 |
|---|---|---|
| `XLeKitchen-PnPBread-v1` | "put the {bread} on the plate" / "place the {bread} onto the plate" | 物体质心在盘子包围盒的 xy 范围内，且 z 高于盘底；没有处于抓取状态；静止 0.5 s |
| `XLeKitchen-PnPMug-v1` | "put the {coffee mug} on the tray" / "move the mug to the {left/right} of the {target}" | 在托盘上：判定方式同上；放到某侧：相对目标的 xy 偏移落在指定方向的扇区内；杯子保持直立（倾角小于 15°） |
| `XLeKitchen-PnPFruit-v1` | "put the {apple} in the bowl" / "pick up the {orange} and place it in the bowl" | 物体质心在碗口圆内且低于碗沿；没有处于抓取状态；静止 |

**通用规则：**
- `evaluate()` 返回 `success`、`is_grasped`、`obj_to_target_dist`，供采集筛选和后续评估使用。
- 失败条件：物体掉落（z 低于台面）、碰撞力过大、超出步数上限（30 Hz 下约 20 s）。
- 用哪只手臂：目标物体在机器人左侧就用左臂，在右侧就用右臂，另一只手臂保持预备姿态。v1 只做单臂抓放。
- 域随机化：
  - 物体和容器的位姿、实例；
  - 光照强度和方向；
  - 头部相机位姿 ±1 cm / ±2°；
  - 机器人停靠位置（见 §3）；
  - 关节 PD 增益 ±10%，在 M3 中再开启。

---

## 6. 采集

### A. 脚本专家（主力，用来扩大数据量）

- **控制方式**：`control_mode="pd_joint_pos_dual_arm"`，绝对关节位置。
  - 动作维度共 16：base 2 + arm1 5 + arm2 5 + gripper 2 + head 2。其中 head 走的是 delta 控制器，专家始终输出 0。
- **专家逻辑**（`scripted_pnp.py`）：
  - 读取物体位姿，生成从上往下的抓取，抓取朝向沿物体主轴。
  - 5 自由度手臂无法控制完整姿态，所以 IK 只求解位置、腕部俯仰角（≈ −90°，竖直向下）和腕部滚转（对齐物体主轴）。
  - 先尝试解析 IK（扩展现有 `inverse_kinematics`），失败时退回 mplib 数值 IK。mplib 使用现有 `assets/xlerobot/xlerobot.srdf`，`move_group` 设为 `Fixed_Jaw` 或 `Fixed_Jaw_2`。
  - 在关节空间做插值；每个阶段检查 `is_grasping`，没抓到就重试一次，再失败则丢弃这条轨迹。
- **轨迹多样性**：给路点加噪声，随机化速度和阶段间停顿，避免数据全是同一种“机器人味”的轨迹。
- **并行**：`collect.py` 用 `multiprocessing` 启动 N 个进程，每个进程 `num_envs=1`，`sim_backend="cpu"`，`obs_mode="none"`。
  - 外层套 `RecordEpisode(save_trajectory=True, save_video=False, record_env_state=True)`。
  - 每个进程有独立的 seed 区间；只把 `success=True` 的轨迹写入 h5。
  - 起步 N=64；结合内存占用和单个 RoboCasa 场景的加载时间，调到 96–112。
- **规模目标**：
  - 先每个任务 200 条，验证训练能否收敛。
  - 再扩大到每个任务 2–5k 条。
  - 记录 episodes/hour 指标，决定最终规模。

### B. 人工遥操作（少量、补难例）

- 基于 `examples/demo_ctrl_action_ee_VR.py`（VR）和键盘脚本改写成 `teleop_collect.py`，接入同一套任务环境和 `RecordEpisode`。
- 人工采集用于覆盖脚本专家做不好的情况：法棍、侧放的杯子、拥挤的台面。
- 同时用来产生“失败后纠正”的轨迹，提升模型的鲁棒性。

### 渲染

```
python -m mani_skill.trajectory.replay_trajectory --traj-path <h5> --use-env-states \
  -o rgb --sim-backend cpu --num-procs <K> --save-traj
```

- **相机配置**（在 `kitchen_env.py` 中覆盖 agent 默认值）：
  - 头部 `head`：480×640；
  - 两个腕部相机 `left_wrist` / `right_wrist`：480×640（或 240×320）。
- 分辨率和 FOV 尽量贴近真机相机。pi0.5 输入会统一缩放到 224，**视角一致比分辨率更重要**。
- Vulkan 渲染在 GPU 上进行。按共享机器的规则，用 `/home/xunwang2/project/microduck-quest-demo/tools/gpu_pick.py` 选空闲的卡（注意 HIP 编号和 rocm-smi 编号不一致），并通过环境变量把渲染进程绑定到这张卡。

---

## 7. 数据格式（对齐真机 → LeRobot）

### 7.1 键名、顺序、单位（写在 `joint_map.yaml`）

| 真机键（顺序即索引 0–16） | 仿真来源 | 换算 |
|---|---|---|
| `left_arm_shoulder_pan.pos` … `left_arm_wrist_roll.pos` | `Rotation_2, Pitch_2, Elbow_2, Wrist_Pitch_2, Wrist_Roll_2` | 弧度 → 度，再按 `sign · (deg − zero_offset)` 换算 |
| `left_arm_gripper.pos` | `Jaw_2` | 按关节上下限线性映射到 0–100 |
| `right_arm_*`（6 个） | `Rotation … Wrist_Roll`、`Jaw`（arm1，位于 y=−0.133，即机器人右侧） | 同上 |
| `head_motor_1.pos`、`head_motor_2.pos` | `head_pan_joint`、`head_tilt_joint` | 弧度 → 度 |
| `x.vel`、`y.vel`、`theta.vel` | v1 固定为 0；v2 中分别取底盘前进速度、0、偏航角速度 | m/s、rad/s，按真机实现核对 |

- **state** 取每帧的实际 qpos，**action** 取发给控制器的绝对目标，两者都按上表换算。
- **单位约定：度**。真机侧以后采集时设 `use_degrees=True`，这样仿真和真机数据可以混合训练。
- 符号和零位偏置需要在真机上标定：让真机摆到 URDF 零位，读出各关节的读数。这一步在 M4 完成。没有标定时，仿真数据可以单独训练，但不能和真机数据混合。

### 7.2 数据集结构

- **features**：
  - `observation.state`：float32，形状 [17]，`names` 为上表的键；
  - `action`：float32，形状 [17]；
  - `observation.images.head`、`observation.images.left_wrist`、`observation.images.right_wrist`：类型 video，形状 [480, 640, 3]。
- **fps**：30。仿真控制频率设为 30 Hz（`sim_config` 中 `control_freq=30`），这样每帧刚好对应一步动作。
- **task**：保存 §5 生成的语言指令。
- **额外 episode 元数据**：`layout_id`、`style_id`、`obj_category`、`obj_instance`、`target_category`、`arm`、`source`（`scripted` 或 `teleop`）、`seed`。
- **版本选择**：用 **openpi 所固定的 lerobot 版本**（`0cf86487`，v3 之前的格式）写入，保证 openpi 能直接读取。
  - `to_lerobot.py` 在单独的 venv 中运行，安装这个固定版本的 lerobot，统一使用 `LeRobotDataset.create()`、`add_frame()`、`save_episode()`，不再手写 parquet。
  - 如果以后升级 openpi 或改用 LeRobot v3，只需要改这一个脚本。

### 7.3 质检（`to_lerobot.py --check`）

- 帧数和动作数一致，图像不是全黑或全白，state 在关节限位以内。
- 动作相邻帧的跳变小于阈值。
- 每个任务抽查 5 条，生成 mp4 拼图人工过目。

---

## 8. 对接 openpi π0.5

1. 在 openpi 中新增 `XLeRobotInputs` / `XLeRobotOutputs`（参考 `LiberoInputs`）：
   - 3 路相机分别映射到 `base_0_rgb`、`left_wrist_0_rgb`、`right_wrist_0_rgb`；
   - 17 维 state 和 action 补零到模型维度；
   - `prompt` 取 `task` 字段。
2. 新增 `pi05_xlerobot_kitchen` 训练配置：
   - 基座权重用 `pi05_base`；
   - action horizon 取 50（30 Hz 下约 1.7 s）；
   - 关节维度用 delta action 变换，夹爪和底盘维度保持绝对值。
3. 运行 `compute_norm_stats`，然后开始微调。

**待确认的训练风险：**
- 本机 openpi 只在另一台机器（gfx1151）上验证过 **推理**；在 R9700 上做 **训练** 还没验证过。
- 单卡 32 GB 做 π0.5 全参数微调大概率放不下，需要 LoRA 或多卡分片。
- 这部分单独作为 M5 立项，不阻塞前面的数据流水线。

---

## 9. 里程碑与验收

| 里程碑 | 内容 | 验收标准 |
|---|---|---|
| **M0 资产** | 下载 RoboCasa，确认物体网格存在、磁盘占用 | 能列出 bread/mug/apple 等类别的实例数；`RoboCasaKitchen-v1` 在 `robot_uids="none"` 时能用 CPU 加载并渲染一帧 |
| **M1 场景** | `xlerobot_kitchen` 包、XLeRobot 接入 RoboCasa、停靠距离调参 | 20 个随机布局里，机器人都能正确停在台面前且不发生穿透；手动 IK 测试中，台面前沿 30 cm 以内的点可达率 ≥ 90% |
| **M2 任务** | 3 个任务环境、成功判定、语言模板 | 把物体直接设置到成功或失败位姿时，`evaluate()` 判断全部正确；随机重置 100 次没有报错 |
| **M3 专家采集** | 脚本专家 + 多进程采集 + 渲染 | 每个任务专家成功率 ≥ 60%；得到每个任务 200 条成功轨迹；记录吞吐（episodes/hour） |
| **M4 格式** | `to_lerobot.py` + `joint_map.yaml` + 质检 | 用固定版本的 lerobot 能加载数据集；openpi 的 `compute_norm_stats` 能跑通；抽检视频正常 |
| **M5 训练验证** | openpi 配置，小规模微调，回到仿真里闭环评估 | 在保留的物体实例和布局上测出成功率基线（只要训练能收敛、成功率明显高于 0 即可） |
| M6 扩展（可选） | 人工遥操作补难例、底盘导航（v2：给仿真加全向底盘控制器）、PD 增益随机化、扩大数据规模 | — |

---

## 10. 风险与待确认项

1. **RoboCasa 资产体积 vs 106 GB 剩余空间**：M0 先查压缩包大小。必要时把 `MS_ASSET_DIR` 设到其他磁盘。
2. **RoboCasa 在 CPU 后端的加载耗时**：一个场景有上百个 fixture，可能需要数秒到数十秒。解决办法是每个进程只加载一次场景，之后只重置物体，而不是每个 episode 都重建场景。在 M1 中测量实际耗时。
3. **5 自由度手臂加小夹爪的抓取成功率**：这决定专家数据的产出效率。M3 不达标时，可以缩小物体尺寸范围，或者增加人工采集的比例。
4. **仿真到真机的差异**：仿真手臂 PD 刚度为 2e4，真机是 STS3215 舵机。混合真机数据之前，需要对比关节阶跃响应。
5. **仿真底盘动作空间不同于真机**：仿真底盘只有两维，真机是三轮全向。v1 底盘不动，所以不受影响。
6. **openpi 的 lerobot 版本固定**：数据写入工具必须和它保持一致（见 §7.2）。

---

## 11. 开发进展记录

### M0 资产（已完成，2026-12-07）
- **独立环境**：新建 `~/project/xle_kitchen_env/venv`，安装 PyPI 原版 `mani-skill==3.0.1`、`sapien 3.0.3` 和 CPU 版 `torch`。没有复用 PR174 的 venv，因为它的 SAPIEN 是打过 HIP 补丁后重新编译的版本。
  - 环境搭建脚本：`xlerobot_kitchen/scripts/setup_env.sh`。
- **XLeRobot 机器人**：原版 mani_skill 3.0.1 已经自带 `xlerobot` agent（资产 id 为 `xlerobot`，存放在 `~/.maniskill/data/robots/xlerobot`），和仓库里 `agents/xlerobot` 的 URDF 完全一致。因此**不需要再把文件复制进 site-packages**。
- **RoboCasa 资产**：下载包 3.7 GB，解压后 8.2 GB。物体全部来自 objaverse，没有 aigen。各类别实例数：
  - bread 20、croissant 10、baguette 6；
  - mug 18、coffee_cup 18、cup 4、milk 8；
  - apple 22、orange 12、banana 23、lemon 18、lime 4、peach 7、pear 16、kiwi 7；
  - plate 18、bowl 20、tray 11。
- **场景验证**：`RoboCasaKitchen-v1` 在 CPU 后端上构建一个场景约 4.3 s，可以正常渲染。
- **已知问题**：mani_skill 3.0.1 中 `robot_uids="none"` 无法使用，`get_state_dict` 依赖 agent。所以 M0 检查改用 fetch。
- **渲染设备**：没有 CUDA 时，ManiSkill 会提示 `sapien_cuda` 不可用，自动退回 `cpu` 渲染设备，但渲染功能正常。

### M1 场景（进行中，2026-12-08）
**已完成**（`7edd306`）：
- `XLeKitchen-Empty-v1` 环境。
- 让 XLeRobot 停在 RoboCasa 台面前：用向下的射线找到台面前沿，再把底盘推到前沿之前 1 cm 处。
  - 不能用水平射线去测柜门，因为台面下的抽屉是 articulation，水平射线会直接穿过去。
  - 找不到台面时，会尝试反转朝向，仍然失败就换一个 seed 重建场景。
- 加强底盘的速度驱动（damping 设为 1e6），避免手臂碰到台面时把底盘推走。
- 基于 Pinocchio 的单臂 IK。
- 验收脚本 `scripts/check_scene.py`：6 个厨房全部正确停到台面前，台面高度为 0.92 m。

**发现的问题：手臂几何决定了可操作区域**（对 URDF 做 FK 采样，TCP 高度约 0.95 m）：

| 模型 | 手臂基座位置 x | 台面上竖直下抓（≥60°）的可达 x | 斜抓（30–60°）的可达 x | 结论 |
|---|---|---|---|---|
| `xlerobot.urdf`（ManiSkill 默认） | −0.135 | 0.03–0.17（全部在台沿 0.20 以内，够不到台面上） | ≤ 0.22–0.28 | 台面上只剩约 8 cm 宽的一条，而且只能斜抓 |
| `xlerobot_front.urdf`（手臂前移 0.2 m） | +0.065 | 0.23–0.37（样本很少） | ≤ 0.42 | 台面上约 20 cm 宽，以斜抓为主 |

- 用户决定：**任务放在标准 0.92 m 台面上**。
- 用户确认：**真机是前装（front mount）**。

### M1 完成（2026-12-08）
- **新 agent `xlerobot_front`**（`xlerobot_kitchen/robot.py`）：
  - 运行时从原版 `xlerobot.urdf` 生成，修改了三处固定关节的原点：两臂基座都放在 x=+0.065，顶板和头部整体前移 0.2 m。
  - 同时复制 SRDF，保留自碰撞排除规则。
  - 安装偏移量集中在 `ARM_MOUNT` 中，以后真机有精确测量值可以直接改。
- **斜抓 IK**：
  - 5 自由度手臂只能在手臂所在的竖直平面内选择接近方向。新增 `grasp_rotation`、`plan_grasp`：从陡到缓依次尝试俯仰角，选出“抓取位 + 沿接近方向后退 6 cm 的预抓取位”都可行的最陡角度。
  - 修正：TCP 沿闭合轴有 1.2 cm 偏置，会被带出手臂平面，计算时需要把平面方向旋转 asin(0.012/D) 来补偿。
- **初始姿态（ready pose）**：
  - 两个 TCP 在 (0.24, ∓0.16, 1.04)，接近角 30°；左臂取右臂的镜像，即 pan 和腕部 roll 取反。
  - 替换掉会自碰撞的 `rest` 姿态；头部默认俯仰 0.6 rad。
- **验收**（`scripts/check_scene.py --n 20`）：
  - 20 个厨房全部正确停靠，初始姿态下手臂和固定设施都没有接触；
  - 台面高度 0.917–0.927 m；
  - 机器人前方 x=0.18–0.42 m、y=±0.36 m 的台面上，“抓取 + 预抓取”的可达率为 85–96%（整体约 91%），抓取俯仰角的中位数为 40–50°。
  - 可操作区域约为 **24 cm × 72 cm** 的台沿条带，只能斜抓。
- **遗留到 M2**：部分厨房里机器人正对水槽或灶台。物体采样时要检查平整台面的面积，不够时沿台面平移机器人。

### M2 任务（完成，`a7928df`）
- **三个任务**：
  - `PnPBread`：bread/croissant → plate；
  - `PnPFruit`：8 种水果 → bowl；
  - `PnPMug`：mug/coffee_cup/cup → plate 或 bowl 的左边/右边。
  - 大托盘放不进可达条带，所以马克杯任务改成了带空间关系的指令。
- **每个 episode 的物体摆放**：
  - 用射线检查物体底面整块落在参考台面上、上方没有遮挡；
  - 用 IK 检查抓取位和放置位都能到达；
  - 找不到可行摆放时，先把机器人沿台面平移 ±0.3 m / ±0.6 m 再试，仍不行才重建厨房；
  - 初始状态如果已经满足成功条件，这个摆放作废重来；
  - 摆好后用大阻尼让物体落稳（RoboCasa 网格默认朝向不稳定，圆形水果会滚走）；
  - 检查手臂没有碰到椅子、柜子等。
- **验收**（`scripts/check_tasks.py`，30 个场景）：初始即成功 0/30，放错位置被判为成功 0/30；把物体瞬移到目标位后判为成功 25/30，没通过的几例都是瞬移本身造成的几何重叠。
- **用 RoboCasa 资产时踩到的问题**：
  - `max_size` 重采样会死循环，因为所有盘子缩放后都约 24 cm；改为我们自己缩放：拿取物体最多缩小 25%，容器最多缩小 40%。
  - 所有物体密度都是 100，例如可颂只有 20 g；改为按类别设置真实密度。

### M3 专家与采集（初版完成，`690b6c1`、`0d39f09`）
- **专家流程**：observe → hover → 预抓取 → 抓取 → 闭合 → 抬起 → 经过高位中转点的笛卡尔直线搬运 → 放置 → 张开 → 后撤 → 回到 ready。
  - 每段用 min-jerk 曲线，并随机化速度、停顿和路点；
  - 抬起后检查物体高度，确认确实被抓起来了。
- **修掉的关键问题**：
  - 原版夹爪 damping=100，时间常数约 2 s，夹爪还没张开就把物体推走了 → 改为 damping=2。
  - TCP 按物体宽度和深度设置：固定指面与物体之间留出 w/2 的距离，物体要放在收回的动指前方。
  - reset 时探测碰撞要先把关节固定，否则 ready 姿态会被过期的驱动目标拉偏。
  - 关节空间插值会划过台面上的物体 → 改为笛卡尔直线路径。
- **专家成功率（各任务 10 个种子）**：面包 5、水果 5、杯子 4，约 47%。
  - 只保存成功轨迹，所以成功率只影响吞吐量。
  - 已知失败原因：杯子松开时倾倒、物体没放到目标上、没抓住。
- **采集吞吐**：8 个 worker、16 条成功 episode 用时 53 s，约 1100 条/小时（含进程启动）；每个 worker 约 140 条/小时。
  - 每条 episode 的 env states 约占 0.8 MB。

### M4 格式（完成，`8a2d751`）
- **`to_lerobot.py`**：按种子重建场景，逐步恢复 env state，渲染 3 路相机，直接写出 v2.1 格式（parquet、AV1 视频、info/episodes/tasks/episodes_stats）。
  - 不用 lerobot 的写入接口，因为它要求 gymnasium 0.29，与 ManiSkill 冲突。
- **渲染设备**：通过 rocm-smi 挑选空闲 GPU，以 `pci:<bus>` 形式传入。mani_skill 3.0.1 会按冒号拆分这个字符串，已打补丁绕过。
- **体积和速度**：每条约 3 MB（头部 360×480，腕部 240×320，GOP 10）；8 个 worker 转换 16 条用时 37 s。
- **校验**：用 openpi 固定的 lerobot `0cf8648`，搭配 openpi 锁定的 datasets 3.6.0、av 17、torchvision 0.22，加载通过；50 步动作块和 `action_is_pad` 都正常。

### 待办
1. **M5 openpi**：
   - 新增 `XLeRobotInputs/Outputs` 和 `pi05_xlerobot_kitchen` 配置，跑 `compute_norm_stats`，再做小规模微调；
   - 本机没有 openpi 源码，需要先拉取，并确认 R9700 上的训练方案。
2. **提高专家成功率**：重点是杯子的放置姿态，以及放下时物体与容器的对准。
3. **真机标定**：`joint_map.yaml` 中的 sign/offset、相机内参和安装位姿、头部俯仰角。
4. **扩大规模**：每个任务 2–5k 条；评估时按物体实例和厨房布局切分训练集和测试集。

### 专家成功率提升：42% → 68%（2026-12-08，`6629d20`、`506dece`）
评测方法：`scripts/eval_expert.py`，每个任务 40 个种子（种子从 1000 开始，避开采集用的种子）。每个 episode 记录诊断数据，包括抓取前物体在 TCP 坐标系中的位置、闭合后的夹爪角、抬起高度、松开时的位置误差和倾角、最终位置误差和倾角。

| 版本 | 面包 | 水果 | 杯子 | 合计 | 关键改动 |
|---|---|---|---|---|---|
| 基线 | 50% | 50% | 25% | 42% | — |
| v3 | 70% | 62% | 18% | 50% | 按类别设定抓取深度（面包和水果固定 8.2 cm，杯子按宽度计算），使用真实质量，宽度上限 7.5 cm |
| v5 | 72% | 52% | 45% | 57% | 容器改用代理碰撞体；放置俯仰角与抓取角一致；杯子按竖直放下重新规划放置俯仰角 |
| v6 | 78% | 57% | 42% | 59% | 搬运和下放减速到 60% |
| v8 | 78% | 57% | 70% | 68% | 杯子提高抓取点：min(0.8h, 8.5 cm)；圆形水果宽度上限 6.5 cm |

**根因及对应修复：**
1. **物体只被指尖夹住**：TCP 深度太深，物体一半伸出指尖。用“只抓取”模式扫描深度后修正。
2. **旋转式夹爪的 V 形口**：两指内侧面朝指尖张开，物体越宽越容易被挤出去。
   - 7 cm 以上的物体，抓不起来的比例达 32–47%；
   - 因此限制物体宽度，杯子则改为抓高处。
3. **RoboCasa 的碗和盘子**：碰撞体由几十个薄凸包拼成，放在里面的物体偶尔会被求解器弹飞（2 m/s、97 rad/s）。
   - 把容器设成运动学体、加大阻尼、把物理频率提到 240 Hz，都没有效果；
   - 最终改用代理碰撞体：底面圆盘加 16 块斜板，盘子和碗分别建模。
4. **物体随夹爪转动**：放置俯仰角与抓取角不同时，杯子会带着倾斜放下而倒掉。
   - 环境摆放物体时就要求放置点能以接近抓取的俯仰角到达；
   - 杯子在抬起后测量实际倾角，选择能让它最竖直的放置俯仰角。
5. **返回 ready 时夹爪同时闭合**：闭合中的动指会扫走已经放好的物体。改为全程保持张开，到位后再闭合。

**剩余失败（v8）**：抓不起来约 11%；搬运中掉落或松开后被碰走约 13%；规划不可达或场景生成失败约 8%。只保留成功轨迹，所以这些失败只影响吞吐。

### 首批数据集 xle_kitchen_pnp_v1（2026-12-08）
- **位置**：`~/project/xle_kitchen_data/lerobot/xle_kitchen_pnp_v1`，LeRobot v2.1 格式，共 5.7 GB。原始轨迹在 `~/project/xle_kitchen_data/raw`，共 321 MB。
- **规模**：1500 条 episode，三个任务各 500 条，共 572,255 帧（30 fps，约 5.3 小时），62 种指令。
  - episode 长度 210–599 帧，平均 382 帧；
  - 拿取物体模型 146 个；参考台面 14 种。
- **物体分布**：面包 272、可颂 228；苹果 102、桃 85、橙子 79、猕猴桃 74、青柠 63、柠檬 49、梨 46、香蕉 2；咖啡杯 254、杯子 222、马克杯 24。
  - 马克杯大多比宽度上限还宽，所以占比很少。
- **手臂分布**：左臂 507、右臂 993，存在偏差，后续采集需要按手臂平衡。
- **校验**：用 openpi 固定的 lerobot 加载通过（`scripts/validate_lerobot.py --n 50`）。
- **采集吞吐**：40 个 worker，每条 episode 成功后才写盘，约 4300–7300 条/小时。
  - 采集中实际成功率：面包 68%、水果 56%、杯子 51%。
- **转换**：24 个 worker 共用一块 GPU 渲染，1500 条用时 34 分钟。
- **运行方式**：长任务用 `systemd-run --user` 启动，脚本见 `~/project/xle_kitchen_data/run_collect.sh` 和 `run_convert.sh`。
  - 用 nohup、setsid、tmux 启动的任务都会在会话结束时被终止；
  - 64 个常驻 worker 曾因 OOM 被杀；
  - 现在 worker 定期换新进程，服务内存上限 150 GB。

### 扩大规模：数据集 xle_kitchen_pnp_v2（2026-12-09）
- **左右臂均衡**（`9fb2140`、`ddf4671`）：
  - v1 偏向右臂（993:507），原因是每次摆放重试都会重新抽手臂，摆放更容易的一侧胜出。
  - 现在每个 episode 只抽一次手臂，或者通过 `reset(options={"arm": ...})` 指定（重建厨房时保持不变）。
  - 采集器按种子交替指定手臂，再用 `--arm left` 补采成功率略低的左臂，最终两臂严格 50:50。
  - 手臂写入 h5 attrs 和 meta，转换时按同样的参数重放，保证重建出同一个场景。
- **数据集**：`~/project/xle_kitchen_data/lerobot/xle_kitchen_pnp_v2`，LeRobot v2.1 格式，42 GB。
  - 10,150 条 episode：面包 3356、水果 3278、杯子 3516；
  - 4,146,828 帧（30 fps 下约 38.4 小时），66 种指令，153 个拿取物体模型，左右臂各 5075 条；
  - 用 openpi 固定版本的 lerobot 校验 100 个样本，通过。
  - v1（1500 条）保留不动；环境代码改动后，v1 的原始数据不保证还能重放。
- **采集**：56 个 worker，约 1 小时。采集中实际成功率：面包 68%、水果 58%、杯子 49%。原始数据 2.0 GB。
- **转换中遇到的问题与修复**（`98b7be5`）：
  - 主进程没有关闭已结束 worker 的文件描述符，转到约 3850 条时报 "Too many open files" 退出。现在会回收 worker。
  - 每条 episode 的结果写入 `.progress/`，可以断点续转。
  - 渲染分到 3 块空闲 GPU，36 个 worker，1.9 条/秒，10k 条约 1.5 小时。
  - 每个带渲染的 worker 约占 5.4 GB 内存，48 个 worker 会超出 250 GB 的上限。

### π0.5 微调与闭环评测（2026-12-15，`2c58305`、`65246a5`）
- **训练**：`pi05_xlerobot_kitchen`，基于 v2 数据集，在 4 张 R9700 上用 DDP 训练。
  - global batch 16，30k 步，2.07 s/步，共 17.6 小时；最终 loss 0.0036。
- **第一次训练失败**：在 4350 步发散为 NaN，之后 12 月 12 日又在保存第 10000 步时因磁盘写满而崩溃。
  - 原因：头部、底盘这些维度在数据里恒定，quantile 范围≈0，归一化把物理抖动放大了 1e3–1e6 倍。
  - 修复：
    - state/action 只用 12 维手臂（含夹爪），推理输出时补 0，评测时头部保持不动；
    - 梯度非有限时跳过该步更新；
    - 重新计算 norm stats。
  - 右腕 roll（第 10 维）几乎恒定在 90°，范围 0.3°，但数值有界（约 ±3），保留。
  - 左腕抓取时从 −90° 翻转到 +90°，这是专家数据本身的行为，不是映射错误。
- **闭环评测**（`eval_policy.py`）：
  - 种子 900000+，训练时没见过；左右臂交替；每回合最多 600 步，每个动作块执行 10 步后重新规划。

  | checkpoint | 面包→盘 | 水果→碗 | 杯子 | 总计 |
  |---|---|---|---|---|
  | 10k（每任务 20 回合） | 15% | 5% | 10% | 10% |
  | 20k（每任务 20 回合） | 30% | 20% | 30% | 27% |
  | 30k（每任务 50 回合） | **66%** | **40%** | **34%** | **47%** |
  | 脚本专家（参考） | 78% | 57% | 70% | 68% |

  - 30k 分手臂：面包 左 16/25、右 17/25；水果 左 14/25、右 6/25；杯子 左 7/25、右 10/25。
  - 30k 分物体：
    - 面包 21/31，可颂 12/19，橙子 5/7，苹果 4/7；
    - 香蕉 0/4，柠檬 0/4，马克杯（mug）0/7；
    - 纸杯 cup 9/21，咖啡杯 coffee_cup 8/22。
  - 推理约 255 ms/块（单卡 R9700，bf16，不编译）。
  - 成功率在 10k → 20k → 30k 之间仍在快速上升，学习率在 30k 时已衰减到最低，说明模型还没收敛。

### 数据集 xle_kitchen_pnp_v3：修复 + XLeRobot 0.4.0 外观（2026-12-15）
- **修复**：
  - 腕部相机画面原来旋转了 90°，现在是正的（`6feee4e`）。
  - 左臂预备姿态不再镜像腕部 roll，原来左臂每次抓取前都要先翻转 180°。
  - 专家成功率在同一批种子上从 60% 提升到 67%，其中左臂从 60% 提升到 72%。
- **0.4.0 硬件配置 `XLE_HW=v040`**（`4966249`）：
  - 软 fin-ray 手指来自 `hardware/step/XLeRobot_040`，仅替换外观，碰撞仍用 SO-101 的硬手指。
  - 腕部相机按官方 Hex-Nut 32×32 支架放置（`so101_new_calib_camera.urdf`）：在夹爪上方 73 mm，向下倾斜 25°。
  - 腕部视场角暂取 57°，光学中心暂取镜头前方 18 mm，都等真机标定后替换。
- **数据集**：`~/project/xle_kitchen_data/lerobot/xle_kitchen_pnp_v3`，30 GB。
  - 9054 条 episode：面包 3012、水果 3016、杯子 3026；每个任务左右臂各占一半。
  - 3,002,541 帧，平均每条 11 秒（v2 为 13.6 秒）；66 种指令。
  - 渲染参数记录在 `meta/sim_render.json`。
  - 用 openpi 版本的 lerobot 校验 100 个样本，通过。
- **采集**：种子从 500000 开始，补采种子从 600000 开始，56 个 worker，约 55 分钟。
  - 转换途中一块共享 GPU 报 Vulkan DeviceLost，现在转换脚本会结束所有 worker 并断点续转（`4879784`）。
- **与真机仍未对齐的部分**（下一次重新转换时一起改，不用重新采集）：
  - 头部相机：仿真俯仰 45.8°、垂直视场角 91.7°。真机单张棋盘格估计为俯仰约 25°、垂直视场角约 69°。
    - 对 0.92 m 台面，合理的俯仰角是 40°–45°，真机执行任务时要把头部转到同一角度。
  - 腕部视场角和光学中心、夹爪开合的对应关系、关节标定（`joint_map.yaml`）都要等真机测量。

### 与真机对齐：SO-101 手臂 + 数据集 xle_kitchen_pnp_v5（2026-12-15）
- **发现的问题**：ManiSkill 自带的 `xlerobot` 资产，手臂是 SO-100 的几何，而 XLeRobot 0.4.0 用的是 SO-101 手臂。
  - 两者肩部偏置差约 4 cm，手腕 roll 轴偏置差约 1.8 cm。
  - 这是用真机三个姿态的棋盘格照片做仿真对比时发现的（`realcheck/`）。
  - 因此 v1–v4 数据和第一次 π0.5 训练的模型，都不能用于真机。
- **新的硬件配置 `XLE_HW=xle040`**：
  - 手臂换成官方 SO-101 的 `so101_new_calib` 模型（`so101_arms.py`，`assets/so101_official`），关节名称和顺序不变。
  - 夹爪部分沿用 0.4.0 的软 fin-ray 手指和官方腕部相机。
  - 手臂位置用实测值：转轴左右间距 27 cm、在底座前表面后 4 cm，安装面高 0.765 m。
  - 相机视场角用真机实测值：头部 70.9°、腕部 71.6°（垂直），三个相机是同一种模组。
  - 手臂从肩部到手腕渲染成黑色，对应真机的黑色袖套。
  - 头部相机的高度和俯仰与真机一致（3 mm、0.5°）。
- **专家成功率**（0.74 m 桌面，450 个种子）：总计 71%（面包 85%、水果 68%、杯子 61%）。
- **v5 数据集**：`~/project/xle_kitchen_data/lerobot/xle_kitchen_pnp_v5`，31 GB。
  - 9062 条 episode：面包 3006、水果 3030、杯子 3026；每个任务左右臂各占一半。
  - 3,101,375 帧，66 种指令。
  - 用 openpi 版本的 lerobot 校验，通过。
  - 采集时的实际成功率：面包 84%、水果 63%、杯子 60%。
- **还没完成**：关节零点（真机读数 ↔ 仿真角度）。
  - 只用 3 个姿态拟合不够可靠，按实测 27 cm 间距约束后残差有 2–3 cm。
  - 需要用 ChArUco 板（`calib/charuco_7x5_35mm_A4.pdf`）对每条臂拍 8–10 个姿态，做手眼标定。
  - 标定后只需重新映射 state/action 的数值，视频不用重新渲染。

### 验证 + 标定后的数据集 xle_kitchen_pnp_v6（2026-12-16）
- **采集前验证**（`5936e39`，详见 `scripts/validate_pilot.py`、`scripts/audit_objects.py`）：
  - 修复 RoboCasa 物体 `refquat` 朝向错误（`dbf1378`，影响 v1–v5）；
  - 采集时过滤物理异常回合：开始时还在滚动、松爪时被甩飞、接触约束发散、容器被碰歪；
  - 要求头部相机能看到待抓物体。
- **真机标定**（`6fe7332`，方法见 `realcheck/CALIBRATION_CN.md`）：
  - 三个相机用实测内参；
  - 腕部相机安装位置按手指轮廓修正；
  - 关节映射 `joint_map_xle040.yaml`：采用 LeRobot `use_degrees` 单位，零点约定按方案 A。
- **数据集**：`~/project/xle_kitchen_data/lerobot/xle_kitchen_pnp_v6`，32 GB。
  - 9216 条 episode：面包 3044、水果 3096、杯子 3076；每个任务左右臂各占一半。
  - 3,185,418 帧，66 种指令；渲染参数记录在 `meta/sim_render.json`。
  - 用 openpi 版本的 lerobot 校验，结果 OK。
  - 随机抽 300 条跑 15 项自动检查，全部通过（300/300）。
- **清理**：已删除 v1–v5 数据集及其原始数据、早期试采数据，共约 135 GB。
