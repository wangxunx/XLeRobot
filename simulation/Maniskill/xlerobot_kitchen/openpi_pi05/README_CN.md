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
