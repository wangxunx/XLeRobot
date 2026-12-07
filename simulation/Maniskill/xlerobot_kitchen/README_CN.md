# xlerobot_kitchen：XLeRobot 厨房抓取摆放仿真数据流水线

基于 ManiSkill 3.0.1，**仅使用 CPU 物理后端**，渲染走 AMD GPU 上的 Vulkan。产出的 LeRobot v2.1 数据集可以直接用于 openpi 训练 π0.5。完整设计与开发记录见 `../KITCHEN_PNP_PIPELINE_CN.md`。

## 环境

```bash
bash scripts/setup_env.sh
```

脚本会创建两个虚拟环境，并下载 RoboCasa 和 xlerobot 资产：

| venv | 用途 |
|---|---|
| `~/project/xle_kitchen_env/venv` | ManiSkill 3.0.1 原版（不含 PR174）+ CPU 版 torch：仿真、采集、渲染、转换 |
| `~/project/xle_kitchen_env/lerobot_v21` | openpi 固定的 lerobot `0cf8648`（v2.1 格式），只用来校验数据集 |

## 组件

| 文件 | 内容 |
|---|---|
| `robot.py` | `xlerobot_front` agent：从原版 URDF 生成手臂前装版本，安装偏移在 `ARM_MOUNT` 中修改 |
| `kitchen_env.py` | `XLeKitchen-Empty-v1`：机器人停在 RoboCasa 台面前；30 Hz 控制；初始 ready 姿态；底盘和夹爪的驱动参数 |
| `scene_builder.py` | 适配 XLeRobot 的 RoboCasa scene builder：用射线对齐台面前沿，设置碰撞位 |
| `tasks/` | `XLeKitchen-PnPBread-v1`（面包 → 盘子）、`PnPFruit-v1`（水果 → 碗）、`PnPMug-v1`（杯子 → 盘子或碗的左边/右边） |
| `ik.py` | 单臂 IK：平面内斜抓，TCP 位置按物体宽度调整 |
| `experts/scripted_pnp.py` | 脚本专家（IK 路点 + 笛卡尔直线搬运） |
| `collect.py` | 多进程采集，只保存成功的轨迹（ManiSkill h5 + `meta.jsonl`） |
| `to_lerobot.py` | 重放并渲染 3 路相机，写出 LeRobot v2.1 数据集（parquet + AV1 视频） |
| `joint_map.yaml` | 仿真关节到真机 17 维键名的映射；单位为度，夹爪 0–100 |
| `scripts/check_*.py` | M0–M2 的验收脚本；`scripts/validate_lerobot.py` 用固定版本的 lerobot 校验数据集 |

## 使用

```bash
PY=~/project/xle_kitchen_env/venv/bin/python
cd simulation/Maniskill/xlerobot_kitchen

# 1) 采集：只跑物理，不渲染；每个 worker 占一个 CPU 进程
$PY collect.py --task XLeKitchen-PnPFruit-v1 --episodes 1000 --workers 64 --out /data/xle/raw/fruit
$PY collect.py --task XLeKitchen-PnPBread-v1 --episodes 1000 --workers 64 --out /data/xle/raw/bread
$PY collect.py --task XLeKitchen-PnPMug-v1   --episodes 1000 --workers 64 --out /data/xle/raw/mug

# 2) 渲染并转换为 LeRobot v2.1；默认自动挑选空闲的 GPU（pci:<bus>）
$PY to_lerobot.py --raw /data/xle/raw/fruit /data/xle/raw/bread /data/xle/raw/mug \
    --out /data/xle/lerobot/xle_kitchen --workers 16

# 3) 用 openpi 固定的 lerobot 校验
~/project/xle_kitchen_env/lerobot_v21/bin/python scripts/validate_lerobot.py --root /data/xle/lerobot/xle_kitchen
```

## 数据格式

- **fps**：30
- **`observation.state` / `action`**：float32，17 维，键名和顺序与真机 `software/src/robots/xlerobot` 一致：
  - 左臂 6 个，右臂 6 个；
  - `head_motor_1/2`；
  - `x.vel`、`y.vel`、`theta.vel`。
- **单位**：关节为度，夹爪为 0（闭合）–100（全开）；真机录制时需设 `use_degrees=True`。
- **`action`**：控制器的绝对关节目标。v1 中底盘全程不动，三个速度维度恒为 0。
- **相机**：
  - `observation.images.head`：360×480；
  - `observation.images.left_wrist`、`observation.images.right_wrist`：240×320。
  - 编码为 AV1，GOP 为 10。
- **`task`**：自然语言指令，例如 "put the peach in the bowl"。
- **`meta/sim_sources.jsonl`**：每个 episode 的种子、厨房、物体实例和所用手臂，可据此按物体或布局划分训练集和测试集。
