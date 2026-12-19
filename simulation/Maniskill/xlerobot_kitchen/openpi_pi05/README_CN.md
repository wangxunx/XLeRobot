# XLeRobot × openpi π0.5（PyTorch，AMD Radeon AI PRO R9700）

本目录存放 openpi 的 XLeRobot 适配和 R9700 训练脚本。openpi 源码固定在 commit `215abfb`，不提交到本仓库；改动以 patch 形式保存。

## 准备
```bash
W=~/project/xle_pi05
git clone https://github.com/Physical-Intelligence/openpi.git $W/openpi
git -C $W/openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git -C $W/openpi apply $(pwd)/openpi_215abfb_xlerobot.patch   # 新增 xlerobot_policy.py 和 pi05_xlerobot_kitchen 配置
bash setup_env.sh        # 原生 venv：ROCm 7.2.1 torch 2.9.1、openpi（可编辑安装）、lerobot 0cf8648；卸掉 torchcodec，回退到 pyav
```

## 权重与归一化统计量
```bash
python3 ~/project/pi05_bench/scripts/download_gcs_public.py --prefix checkpoints/pi05_base \
    --destination $W/cache/openpi-assets/checkpoints/pi05_base
python examples/convert_jax_model_to_pytorch.py --checkpoint_dir $W/cache/openpi-assets/checkpoints/pi05_base \
    --config_name pi05_xlerobot_kitchen --output_path $W/checkpoints/pi05_base_pytorch_bf16 --precision bfloat16
HF_LEROBOT_HOME=~/project/xle_kitchen_data/lerobot python scripts/compute_norm_stats.py \
    --config-name pi05_xlerobot_kitchen --max-frames 50000
```

## 配置 `pi05_xlerobot_kitchen`
- **输入**：
  - 头部、左腕、右腕三路相机，分别对应 π0.5 的 `base_0_rgb`、`left_wrist_0_rgb`、`right_wrist_0_rgb`；
  - state/action 只取前 12 维（两臂各 5 关节 + 夹爪）。头部 2 维、底盘 3 维在厨房数据里恒定，推理输出时补 0，评测客户端保持头部不动。
  - 原因：恒定维度的 q01..q99 范围≈0（头部俯仰 8e-5°），quantile 归一化会把物理抖动放大上千倍；
    第一次训练（14 维）在 4350 步发散为 NaN。
- **动作**：数据中是绝对关节角。关节转为相对当前状态的增量（delta），夹爪保持绝对值。
- **训练保护**：`train_pytorch.py` 在梯度范数非有限时跳过该步更新（超过 100 次则报错退出）。
  - action_horizon=30，即 30 fps 下 1 秒。
- **训练超参**：batch 32，lr 5e-5，余弦衰减，warmup 1k 步，训练 30k 步。

## 配置 `pi05_xlerobot_kitchen_v6`（v6 数据，真机标定版）
- 数据集 `wangxun1010/xle_kitchen_pnp_v6`（Hugging Face，tag `v2.1`）：9216 条、318 万帧，SO-101 臂，相机按真机标定，
  关节单位与 LeRobot `use_degrees=True` 一致（见 `joint_map_xle040.yaml`）。
- 模型、12 维输入、delta 动作、超参与 `pi05_xlerobot_kitchen` 相同；区别：
  - `min_quantile_range=2.0`：`compute_norm_stats.py` 把 q99−q01 小于 2（度/夹爪百分比）的维度放宽到 2，
    防止近似恒定的维度（如手腕旋转）在 quantile 归一化后放大噪声；
  - 基座权重路径可用环境变量 `XLE_PI05_BASE_PYTORCH` 或 `--pytorch-weight-path` 覆盖。
- 归一化统计量已随仓库提供：`norm_stats/pi05_xlerobot_kitchen_v6/wangxun1010/xle_kitchen_pnp_v6/norm_stats.json`
  （5 万帧采样），复制到 `openpi/assets/` 下同样的相对路径即可，不必重算。
- 冻结参数（`lm_head`、`embed_tokens`、第 17 层注意力之后的部分、最终 norm）在任何 GPU 上都保持冻结：
  它们本来就没有梯度，放开会让 `find_unused_parameters=False` 的 DDP 报错。

## 在数据中心 GPU 上训练 v6（NVIDIA 或 AMD Instinct）
以下 `W` 为工作目录，`R` 为本仓库 `openpi_pi05` 目录。

### 1. 代码与环境
```bash
W=/data/xle_pi05; R=<XLeRobot 仓库>/simulation/Maniskill/xlerobot_kitchen/openpi_pi05
git clone https://github.com/Physical-Intelligence/openpi.git $W/openpi
git -C $W/openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git -C $W/openpi apply $R/openpi_215abfb_xlerobot.patch
```
- **NVIDIA（CUDA）**：用 openpi 官方的 uv 环境，Python 解释器为 `$W/openpi/.venv/bin/python`，训练时 `PY=` 指向它。
  ```bash
  cd $W/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && uv pip install -e .
  cp -r src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
  ```
- **AMD Instinct（ROCm）**：`W=$W bash $R/setup_env.sh`，生成 `$W/venv`（ROCm 7.2.1 的 torch 2.9.1 wheel 同样支持 gfx942/MI300）。

### 2. 数据集
```bash
huggingface-cli login            # 数据集是私有仓库时需要
huggingface-cli download wangxun1010/xle_kitchen_pnp_v6 --repo-type dataset --revision v2.1 \
    --local-dir $W/lerobot/wangxun1010/xle_kitchen_pnp_v6
```
约 32 GB、3.7 万个文件。训练时 `HF_LEROBOT_HOME=$W/lerobot`（`run_train_dc.sh` 的默认值），并设 `HF_HUB_OFFLINE=1`，不再联网检查。

### 3. 基座权重（PyTorch bf16）
两种方式任选：
- 从本机拷贝已转换好的权重（6.8 GB）：`/home/xunwang2/project/xle_pi05/checkpoints/pi05_base_pytorch_bf16/` → `$W/checkpoints/pi05_base_pytorch_bf16/`；
- 在新机器上转换：
  ```bash
  cd $W/openpi
  OPENPI_DATA_HOME=$W/cache $PY -c "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets/checkpoints/pi05_base'))"
  $PY examples/convert_jax_model_to_pytorch.py --checkpoint_dir $W/cache/openpi-assets/checkpoints/pi05_base \
      --config_name pi05_xlerobot_kitchen_v6 --output_path $W/checkpoints/pi05_base_pytorch_bf16 --precision bfloat16
  ```

### 4. 归一化统计量
```bash
mkdir -p $W/openpi/assets && cp -r $R/norm_stats/pi05_xlerobot_kitchen_v6 $W/openpi/assets/
```
（或重算：`HF_LEROBOT_HOME=$W/lerobot $PY scripts/compute_norm_stats.py --config-name pi05_xlerobot_kitchen_v6 --max-frames 50000`）

### 5. 训练
```bash
W=$W GPUS=0,1,2,3,4,5,6,7 EXP=v6_run1 FOREACH=1 [PY=$W/openpi/.venv/bin/python] $R/run_train_dc.sh 2>&1 | tee $W/v6_run1.log
```
- `BATCH` 是全局 batch（各卡平分），默认 32；GPU 数需能整除它。
- 显存 ≥64 GB 时加 `FOREACH=1`（AdamW foreach，优化器步更快）；32 GB 卡不要加。
- 中断后用同样的命令重跑，会从最新 checkpoint 续训（`--resume`）。
- checkpoint 保存在 `$W/checkpoints/train/pi05_xlerobot_kitchen_v6/<EXP>/<step>/`，每 2000 步保存一次，并永久保留每 10000 步的 checkpoint。
- 会话退出时作业不能被杀：用 `tmux`/`nohup`，或集群的作业调度器（Slurm 等）提交。
- 训练 30k 步 × batch 32 ≈ 96 万个样本，约为 v6 帧数的 0.3 遍；要训更久可设 `STEPS=`（学习率余弦衰减固定在 30k 步结束）。

### 6. 训练完成后
把 `$W/checkpoints/train/pi05_xlerobot_kitchen_v6/<EXP>/<step>/` 拷回本机，用 `serve.sh` 和 `eval_ckpt.sh` 在仿真中评测，再上真机。

> 已验证（2026-12-16，本机 R9700 单卡，batch 4，20 步）：权重加载、数据读取、loss 有限（0.08–0.28）、grad_norm≈2、
> checkpoint 保存（含 `assets/wangxun1010/xle_kitchen_pnp_v6/norm_stats.json`）均正常；单卡显存峰值约 26 GB。

## 配置 `pi05_xlerobot_office_marker_v4`（办公室：白板笔双臂交接）
- 数据集 `wangxun1010/xle_office_marker_handover_v4`（Hugging Face，**私有**，tag `v2.1`）：1000 条、71.7 万帧、30 fps、约 5 GB。
  - 任务：右手拿起白板笔并让它竖直下垂，左手从侧面接住，再放进笔筒（500 条）或收纳盒（500 条）；语言指令有 6 种说法。
  - 来源：`simulation/Maniskill/xlerobot_office`（3DGS 办公室背景、fin-ray 夹爪），关节单位为 LeRobot `use_degrees=True`，用 **1 号机**的关节映射（`joint_map_office_robot1.yaml`）。
  - 仿真的关节限位取自 1 号机的标定范围（`xlerobot_office/real_joint_limits.yaml`），全部帧都在 1 号机可执行范围内
    （`xlerobot_office/scripts/check_real_feasibility.py` 检查过）。
- 模型、输入（三路相机、12 维关节）、增量动作、超参、冻结参数都和 `pi05_xlerobot_kitchen_v6` 相同；30k 步 × batch 32 约为数据的 1.3 遍。
- 归一化统计量随仓库提供：`norm_stats/pi05_xlerobot_office_marker_v4/wangxun1010/xle_office_marker_handover_v4/norm_stats.json`
  （5 万帧采样；两只手腕的旋转在数据里几乎不变，按 `min_quantile_range=2.0` 放宽）。

### 在另一台机器上训练（步骤同上面 v6 的 1–5 步，只替换数据集和配置名）
```bash
W=/data/xle_pi05; R=<XLeRobot 仓库>/simulation/Maniskill/xlerobot_kitchen/openpi_pi05
# 1. 代码与环境：同 v6 第 1 步（openpi@215abfb + 本目录补丁；补丁里已含本配置）
# 2. 数据集（私有仓库，先登录有权限的账户）
huggingface-cli login
huggingface-cli download wangxun1010/xle_office_marker_handover_v4 --repo-type dataset --revision v2.1     --local-dir $W/lerobot/wangxun1010/xle_office_marker_handover_v4
# 3. 基座权重：同 v6 第 3 步（pi05_base 的 PyTorch bf16 权重，两个配置通用）
# 4. 归一化统计量
mkdir -p $W/openpi/assets && cp -r $R/norm_stats/pi05_xlerobot_office_marker_v4 $W/openpi/assets/
# 5. 训练
W=$W GPUS=0,1,2,3,4,5,6,7 EXP=office_v4_run1 CONFIG=pi05_xlerobot_office_marker_v4 [FOREACH=1] [PY=$W/openpi/.venv/bin/python]     $R/run_train_dc.sh 2>&1 | tee $W/office_v4_run1.log
```
- checkpoint 在 `$W/checkpoints/train/pi05_xlerobot_office_marker_v4/<EXP>/<step>/`。
- 读视频用 pyav（`setup_env.sh` 已卸掉 torchcodec；uv 环境若报 `libnvrtc` 之类的 torchcodec 错误，同样卸掉 torchcodec 即可）。
- 真机部署：`deploy_real.py` 目前按厨房 v6 的起始姿态和腕部设置写，办公室模型上真机前需要单独适配
  （起始姿态、头部角度、1 号机关节映射），2 号机还需按它的标定范围复核。

## 真机部署（策略服务和客户端都在真机电脑上）
完整步骤、原理和踩过的坑见 **[DEPLOY_REAL_CN.md](DEPLOY_REAL_CN.md)**（给新电脑 / 新机器人配置时按它做）。
- 环境：`setup_robot_server.sh`（在 `~/project/xle_openpi` 下装 openpi@215abfb + 补丁 + 与训练机相同的 torch ROCm 7.2.1；
  分词器 `cache/big_vision/paligemma_tokenizer.model` 需从已有的机器拷贝）。
- 服务：`serve_real.sh`（默认加载 HF 缓存里的 `wangxun1010/pi05_xlerobot_kitchen_v6`），客户端：`deploy_real.py`（`lerobot` 环境）。
- 客户端要点（`deploy_real.py` 开头的说明）：直接读写舵机原始读数；按 v6 所用机器人的校准量程换算单位；夹爪以完全闭合读数对齐；
  腕旋转固定在 v6 的值；先慢慢移到 v6 起始姿态；按 30 fps 执行，每组执行 `--exec-steps` 步；每步变化量有限幅。
- 不要用 LeRobot 的 PI05Policy 加手写前后处理去跑 openpi 训练的模型：动作反归一化公式、增量动作的基准、图像缩放方式都和训练不一致。
