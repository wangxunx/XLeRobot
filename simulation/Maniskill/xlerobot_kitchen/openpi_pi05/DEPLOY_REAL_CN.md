# XLeRobot 真机部署 π0.5 厨房抓放策略（openpi 策略服务 + 真机客户端）

本文写给负责在**一台新电脑 + 一台 XLeRobot 0.4.0 真机**上完成部署的人或 agent。按顺序做完第 1–7 节即可上机；第 8–9 节是必须了解的原理和坑。
所有文件都在本仓库 `simulation/Maniskill/xlerobot_kitchen/openpi_pi05/`（分支 `feat/kitchen-pnp-sim`）。

---

## 0. 一页总结

- 模型：`wangxun1010/pi05_xlerobot_kitchen_v6`（Hugging Face），用 **openpi@215abfb + 本仓库补丁** 的 PyTorch 版训练，配置名 `pi05_xlerobot_kitchen_v6`。
- 部署结构：同一台电脑上跑两个进程：
  1. **策略服务**（openpi 自己的 `serve_policy.py`，独立 venv，用 GPU）——保证归一化、增量动作、图像缩放和训练完全一致；
  2. **真机客户端** `deploy_real.py`（`lerobot` 环境）——只负责读写电机和相机，通过 websocket（端口 8000）向服务要动作。
- **不要**用 LeRobot 的 `PI05Policy` + 手写前后处理跑这个模型（见第 9 节，已经踩过）。
- 新机器人必须先用 `probe_robot.py` 找到串口、相机、夹爪闭合读数，在 `deploy_real.py` 的 `ROBOTS` 里加一项，运行时用 `--robot <名字>`。
- 上机顺序：`--dry-run`（不动）→ 移到起始姿态并**对照参考图** → 运行 → `park.py` 回位。

---

## 1. 需要的东西

| 项目 | 说明 |
|---|---|
| 真机 | XLeRobot 0.4.0（两条 SO-101 臂、头部 2 个电机、3 个 USB 相机：头部、左腕、右腕），两条 Feetech 总线（USB 串口） |
| 电脑 | Linux；GPU 显存 ≥ 10 GB 更好（模型 bf16 约 7 GB）。已验证：AMD Radeon 8060S（gfx1151，ROCm 7.2.1）推理约 0.6 s/次 |
| 仓库文件 | `openpi_pi05/` 下：`setup_env.sh`、`setup_robot_server.sh`、`setup_client_env.sh`、`openpi_215abfb_xlerobot.patch`、`serve_real.sh`、`deploy_real.py`、`park.py`、`probe_robot.py`、本文档 |
| 安装目录 | 下文的 `$W`，默认 `~/project/xle_openpi`；可放到任意目录（例如 `W=~/xunwang2/xle_openpi`），所有脚本都按 `W` 或脚本所在目录找文件 |
| 模型 | HF `wangxun1010/pi05_xlerobot_kitchen_v6`（含 `model.safetensors` 7,473,091,464 字节、md5 `b264ff4a0baa70249c3db7e04ae2835d`，以及 `assets/wangxun1010/xle_kitchen_pnp_v6/norm_stats.json`）。**私有仓库**：没有登录时 API 返回 401，需要 `huggingface-cli login`，或从已有机器拷贝（见 3.4） |
| 分词器 | `paligemma_tokenizer.model`（4,264,023 字节，md5 `1420adc9856720a559e8a87284b195e2`）。openpi 默认从 `gs://big_vision/` 下载，**匿名访问会 401 失败**，必须从已有机器拷贝（见 3.3） |
| 客户端 Python 环境 | 有 `lerobot.motors.feetech`、`opencv`、`msgpack`、`websockets`≥12 的环境：已有的 `lerobot` conda 环境，或用 `setup_client_env.sh` 新建 `$W/client_venv`（见第 4 节） |
| 串口权限 | 当前用户要能读写 `/dev/ttyACM*`：加入 `dialout` 组（`sudo usermod -aG dialout $USER`，重新登录生效），或临时 `sudo chmod 666 /dev/ttyACM*`（拔插后失效） |

---

## 2. 原理（先读，后面的步骤才看得懂）

### 2.1 训练数据（v6）的约定
- 状态/动作 17 维，**模型只用前 12 维**：左臂 5 关节 + 左夹爪，右臂 5 关节 + 右夹爪（顺序：shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper）。
- 单位：关节 = LeRobot `use_degrees=True` 的角度，**按参考机器人（下称 xle1）的 LeRobot 校准量程**计算：
  `value = (raw − (range_min + range_max)/2) × 360/4095`；夹爪 0–100：`100 × (raw − range_min)/(range_max − range_min)`。
  xle1 的量程写在 `deploy_real.py` 的 `REF_RANGES`，夹爪全闭读数 `REF_CLOSED_RAW = {left: 2076, right: 1769}`。
- 30 fps；模型一次输出 30 步（1 秒）；关节是"相对发请求时状态"的增量，夹爪是绝对值（openpi 服务内部已换算回绝对目标）。
- **每条轨迹都从同一个起始姿态开始**（`V6_START`），两个腕旋转全程几乎不变（左 −47.42°，右 −50.11°）。
- 图像：头部 480×360、腕部 320×240（RGB）；服务端再保持比例补边缩放到 224×224。
- 任务描述（prompt）是固定的 66 句，部署时**用原句**，例如：
  `put the bread on the plate`、`pick up the bread and put it on the plate`、`place the bread onto the plate`、
  `put the croissant on the plate`、`pick up the apple and drop it in the bowl`、`move the mug to the left side of the plate`。

### 2.2 客户端做的换算（`deploy_real.py`）
- **直接读写舵机原始读数（raw ticks）**，不用 LeRobot 的 `XLerobot2Wheels` 类、不用它的单位模式、不写校准。
- 关节：`v6值 = (raw − xle1量程中点) × 360/4095`，反向同理。
  **前提**：这台机器人在同一个物理姿态下，原始读数和 xle1 一样。LeRobot 校准时会把"中间姿态"设成 2047，所以只要两台机器人校准时摆的中间姿态差不多，这个前提就近似成立；第 6.3 节的图像对比就是在检验它。
- 夹爪：以"完全闭合"对齐：`raw（xle1 等效）= raw − 本机闭合读数 + xle1 闭合读数`。
- 腕旋转：送给模型的状态固定填 v6 的值，真机腕旋转固定在起始姿态不动（训练数据里从来不转，而且它的归一化宽度只有 2°，任何偏差都会被放大几十倍）。
- 执行：每组 30 步里执行前 `--exec-steps`（默认 15）步，按 30 fps；每步关节变化 ≤ `--max-step-deg`（默认 1.5°），夹爪 ≤ 4；目标再按本机关节量程截断。
- 关节目标 = **发请求时"上一次发出的目标"** + 模型给的增量（`--anchor cmd`，默认）。舵机在重力下有稳态误差（实际位置比目标偏一点）；如果以实际读数为基准，每组都会把这点偏差"认下来"，空闲的手臂会越漂越远（2 号机实测右肘 45 秒漂了 18°）。夹爪仍是绝对目标。
- 起始：先用 6 秒慢慢移到 v6 起始姿态（含头部俯仰），等人确认后才开始跑策略。

---

## 3. 安装策略服务（openpi）

### 3.1 AMD GPU（ROCm 7.2.1，已在 gfx1151 验证）
```bash
export W=$HOME/project/xle_openpi; mkdir -p $W     # 或其他目录
cp <仓库>/simulation/Maniskill/xlerobot_kitchen/openpi_pi05/{setup_env.sh,setup_robot_server.sh,setup_client_env.sh,openpi_215abfb_xlerobot.patch,serve_real.sh,deploy_real.py,park.py,probe_robot.py} $W/
cd $W && bash setup_robot_server.sh 2>&1 | tee bootstrap.log     # 约 10–20 分钟
```
`setup_robot_server.sh` 会：装 uv（`~/.local/bin`）→ clone openpi 并切到 `215abfb217dbac7d5f1273282331b9b1866c0479` → 应用补丁 → 用 `setup_env.sh` 建 `$W/venv`（torch 2.9.1+rocm7.2.1、jax[cpu] 0.5.3、transformers 4.53.2、lerobot 0cf8648 等固定版本，并把 openpi 的 `transformers_replace` 拷进 transformers）→ 做一次 GPU 矩阵乘测试。最后一行应为 `BOOTSTRAP_DONE`，前面有 `GPU OK <显卡名>`。
其他 ROCm 版本 / 显卡：改 `setup_env.sh` 里三个 torch/triton/torchvision wheel 的地址为对应 ROCm 版本。

### 3.2 NVIDIA GPU
```bash
cd $W && git clone https://github.com/Physical-Intelligence/openpi.git && cd openpi
git checkout 215abfb217dbac7d5f1273282331b9b1866c0479 && git apply $W/openpi_215abfb_xlerobot.patch
GIT_LFS_SKIP_SMUDGE=1 uv sync && uv pip install -e .
cp -r src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
```
此时 venv 在 `$W/openpi/.venv`：把 `serve_real.sh` 最后一行的 `$W/venv/bin/python` 改成 `$W/openpi/.venv/bin/python`。

### 3.3 分词器（必须手动放）
```bash
mkdir -p $W/cache/big_vision
cp <从已有机器拷来的>/paligemma_tokenizer.model $W/cache/big_vision/
md5sum $W/cache/big_vision/paligemma_tokenizer.model   # 1420adc9856720a559e8a87284b195e2
```
已有的位置：训练工作站 `~/project/xle_pi05/cache/big_vision/`，之前的真机电脑 `~/project/xle_openpi/cache/big_vision/`。

### 3.4 模型
```bash
$W/venv/bin/huggingface-cli login             # 私有仓库：先登录
$W/venv/bin/huggingface-cli download wangxun1010/pi05_xlerobot_kitchen_v6
```
`serve_real.sh` 默认从 `~/.cache/huggingface/hub/models--wangxun1010--pi05_xlerobot_kitchen_v6/snapshots/*/` 加载；别的位置用 `CKPT=<目录>`（目录里要有 `model.safetensors` 和 `assets/wangxun1010/xle_kitchen_pnp_v6/norm_stats.json`）。
不登录时，从已下载过的机器拷贝（snapshot 里是指向 blobs 的软链接，用 `tar -h` 解引用），拷完核对 md5：
```bash
ssh <已有机器> 'cd ~/.cache/huggingface/hub/models--wangxun1010--pi05_xlerobot_kitchen_v6/snapshots/*/ && tar -chf - model.safetensors assets README.md' \
  | (mkdir -p $W/ckpt_v6 && cd $W/ckpt_v6 && tar -xf -)
md5sum $W/ckpt_v6/model.safetensors        # b264ff4a0baa70249c3db7e04ae2835d
# 启动服务时：CKPT=$W/ckpt_v6 ./serve_real.sh
```

### 3.5 启动并检查
```bash
cd $W && (W=$W CKPT=<模型目录，默认 HF 缓存> setsid nohup ./serve_real.sh > serve.log 2>&1 &)
grep -E "Loaded norm stats|server listening|Traceback" serve.log
```
必须看到：`Loaded norm stats from .../assets/wangxun1010/xle_kitchen_pnp_v6` 和 `server listening on 0.0.0.0:8000`。
（`Norm stats not found in .../openpi/assets/... skipping` 是正常的，随后会从模型目录加载。）停止：`pkill -f serve_policy.py`。

---

## 4. 客户端环境
`deploy_real.py`、`park.py`、`probe_robot.py` 放在 `$W`（和 `openpi/` 同一目录）；`deploy_real.py` 从 `$W/openpi/packages/openpi-client/src` 导入 `openpi_client`（不需要 pip 安装）。
客户端 Python（下文记作 `$PY`）二选一：
- 已有 `lerobot` conda 环境：`PY="conda run -n lerobot --no-capture-output python"`；
- 没有：`W=$W bash setup_client_env.sh`（在 `$W/client_venv` 装 LeRobot[feetech]、OpenCV、msgpack、websockets；不改动其他环境），然后 `PY=$W/client_venv/bin/python`。
检查：
```bash
$PY -c "import cv2, msgpack, websockets; from lerobot.motors.feetech import FeetechMotorsBus; print('ok')"
```
下文的 `python deploy_real.py ...` 都指 `$PY deploy_real.py ...`。

---

## 5. 为新机器人建立配置（每台机器人一次）

### 5.1 探测（只读，不动电机）
```bash
cd $W && conda activate lerobot
python probe_robot.py --identify-cams --grippers
```
- **串口**：逐个扫描 `/dev/serial/by-id/*` 上的电机编号。左总线有 7、8（头部），右总线有 9、10（轮子）。
- **相机**：列出 `/dev/v4l/by-path/*-usb-*-video-index0`，每个存一张 `probe_out/cam_*.jpg`。`--identify-cams` 会让你依次遮住左腕、右腕相机，画面变暗最多的就是它，剩下的是头部。
- **夹爪**：`--grippers` 会提示把两个夹爪合到**指尖刚好碰上、不要用力捏**（力矩是关的，用手合即可），读出此时的原始读数，作为 `closed_raw`。
  这对应仿真里的"闭合"（夹爪角度为 0）。鳍条手指是软的，用力捏会被压缩 30–45 个读数（约 3–4°）；
  力矩关闭时，夹爪自然停的位置也可能差 20 左右，所以要以"指尖刚好碰上"为准，可以对照腕部相机画面确认。
- 最后打印一段 `ROBOTS` 配置，核对后粘进 `deploy_real.py`。

### 5.2 写入 `deploy_real.py` 的 `ROBOTS`
```python
"xle3": dict(ports={"left": "/dev/serial/by-id/usb-1a86_..._XXXX-if00", "right": "/dev/serial/by-id/usb-1a86_..._YYYY-if00"},
             cams={"head": "/dev/v4l/by-path/...-usb-0:A:1.0-video-index0",
                   "left_wrist": "/dev/v4l/by-path/...", "right_wrist": "/dev/v4l/by-path/..."},
             closed_raw={"left": 20xx, "right": 20xx},
             limits="ref"),   # 或这台机器人 LeRobot 校准 json 的路径（用其中的 range_min/max 截断目标）
```
- 相机一定用 `/dev/v4l/by-path/...`，不要用 `/dev/videoN`（重启或换插口后编号会变）。路径里含 PCI 地址，**换电脑后必须重新探测**。
- 已有的两项：`xle1`（做过仿真标定的那台，`limits="ref"`，闭合 2076/1769）和 `xle2`（第二台，闭合 2050/2075）。它们的串口和相机路径只对 2026-12 那台真机电脑有效。

---

## 6. 上机步骤

### 6.1 场景布置（尽量接近仿真）
- 机器人紧贴桌边；桌面比手臂底座安装面低约 2–3 cm（仿真：台面 0.74 m，手臂底座 0.765 m）。
- 物体（面包、盘子……）放在两臂正前方 20–40 cm、两夹爪之间的范围；尽量移走无关的杂物。
- 参考图：`v6_start_pose_side.jpg`（仿真起始姿态的侧面 / 正面图）：**夹爪朝前下方倾斜、与竖直线约 40°（不是垂直）**，指尖离桌面约 12 cm、手腕约 19 cm，大臂大致水平朝前、小臂向下折；
  以及仿真 v6 起始帧的相机画面（头部俯视台面，腕部相机看夹爪前方的台面、手指在画面底部），可以从数据集第一帧导出：
  `videos/chunk-000/observation.images.{head,left_wrist,right_wrist}/episode_000000.mp4` 的第 0 帧。

### 6.2 只看不动（必须先做）
```bash
python deploy_real.py --robot xle3 --task "put the bread on the plate" --dry-run
```
检查输出：
- `robot xle3: ports ...`、`present raw: {...}`：电机都读到了；夹爪闭合时读数接近 `closed_raw`。
- `server metadata`、`[dry] inference ... ms; chunk (30, 17)`：服务正常（第一次 1–2 s 预热，之后约 0.6 s）。
- 每组第一步 `target - state`：关节应在约 ±2° 以内、夹爪几个单位以内（不会一启动就冲）。若手臂当前姿态离起始姿态很远，整组后面的步数变化大是正常的。
- `deploy_logs/<时间>/sent_{head,left_wrist,right_wrist}.png`：送给模型的三张图——颜色正常、左右没接反。

### 6.3 移到起始姿态并对照
```bash
python deploy_real.py --robot xle3 --task "put the bread on the plate"
```
1. 打印每个关节离起始姿态的距离 → 必要时扶住手臂 → 输入 `go` → 6 秒移动到位（头部俯仰也会转到训练时的角度）。
2. 保存 `deploy_logs/<时间>/start_*.png`。**和 6.1 的参考图对比**：两个夹爪朝前下方、与竖直线约 40°，指尖离桌面约 12 cm，头部画面主要是台面和物体。
   - 明显不像（夹爪接近水平、指尖快碰到桌面、夹爪朝后等）：说明这台机器人的 LeRobot 中间姿态和 xle1 差别大，第 2.2 节的前提不成立——**不要继续**，需要做这台机器人的标定（见第 10 节）。
3. 确认无误后按回车开始；Ctrl-C 停止并保持位置；最后会问是否松开力矩（先扶住手臂再回车；输入 `k`，或者在这个提问处按 Ctrl-C，都表示保持锁住）。

### 6.4 回位 / 松开
```bash
python park.py --robot xle3 --only-start   # 回到起始姿态
python park.py --robot xle3 --release      # 只松开力矩（先扶住手臂）
```
（`park.py` 默认的"收起姿态"是在 xle2 上记录的，其它机器人只回起始姿态，或用 `--rest '{"left_arm_shoulder_lift": ...}'` 指定。）

### 6.5 常用参数
| 参数 | 默认 | 说明 |
|---|---|---|
| `--exec-steps` | 15 | 每组 30 步里执行多少步（30 fps）；执行完会停下等下一次推理（约 0.6 s） |
| `--max-step-deg` | 1.5 | 每步关节最大变化（°），1.5 ≈ 45°/s；日志里大量被截断时可放宽到 2–3 |
| `--max-step-grip` | 4 | 每步夹爪最大变化（0–100 单位） |
| `--max-chunks` | 40 | 最多推理几组 |
| `--start-seconds` | 6 | 移到起始姿态用的时间 |
| `--no-head` | — | 不动头部 |
| `--anchor` | `cmd` | 关节增量的基准：`cmd` = 上一次发出的目标（防漂移），`state` = 实际读数（旧行为） |
| `--no-frames` | — | 不保存每次推理的相机画面 |
| `--closed-raw L,R`、`--left-port`、`--cam-head` 等 | 取自 `ROBOTS` | 临时覆盖 |

日志：`deploy_logs/<时间>/log.jsonl`，每组一行：`state`（送给模型的 12 维，v6 单位）、`chunk`（30×12 目标）、`infer_s`、`raw`（实际原始读数）、`cmd`（发请求时的已发目标）；
`deploy_logs/<时间>/frames/NNN_{head,left_wrist,right_wrist}.jpg`：每次推理送给模型的画面（没抓到时用来看夹爪偏向哪边）。

---

## 7. 验收清单
- [ ] `serve.log` 有 `Loaded norm stats` 和 `server listening`
- [ ] `probe_robot.py` 找到左右两条总线（左有 7/8，右有 9/10）、三个相机，左右腕已用遮挡法确认
- [ ] `ROBOTS` 里加了这台机器人，`closed_raw` 是指尖刚好碰上时测的（不要用力捏）
- [ ] `--dry-run`：推理 < 1 s，第一步关节增量 ±2° 内，`sent_*.png` 正常
- [ ] 起始姿态的 `start_*.png` 和仿真参考图大体一致
- [ ] 场景按 6.1 布置，prompt 用训练集原句

---

## 8. 安全
- 第一次上机时人站在旁边，手放在急停/电源附近；`--max-step-deg` 保持默认。
- 客户端退出（含报错）都会先停相机、再问是否松开力矩；**松开前要扶住手臂**，否则会掉下来。
- 只有 `deploy_real.py`（非 dry-run）和 `park.py` 会开力矩、发目标；`probe_robot.py`、`--dry-run` 都是只读。

---

## 9. 踩过的坑（不要重复）
| 坑 | 后果 / 正确做法 |
|---|---|
| 用 LeRobot `PI05Policy` + 手写处理跑 openpi 训练的模型（旧 `deploy_pi05.py`） | ① 动作反归一化写成 `a·(q99−q01)+q01`（正确是 `(a+1)/2·(q99−q01)+q01`），"不动"会变成每个关节 −30～−44°，被限幅后每步都往同一方向转——两条臂一起朝一个方向伸；② 每步把增量加到**当前**状态（应加到发请求时的状态），夹爪也被当增量；③ 图像直接拉伸成 224×224（训练是保持比例补边）；④ 10 fps 执行 30 fps 的动作。**只用 openpi 策略服务。** |
| `XLerobot2WheelsConfig` 默认 `use_degrees=False` | 读数是 −100～100 的归一化值，不是 v6 的角度。客户端改为直接读原始读数 |
| LeRobot 连接时"恢复校准"会把校准文件写进舵机 | 校准文件按 id 命名，同一台电脑换机器人后，可能把另一台的零点写进这台，原始读数就全变了，标定作废。**换机器人后不要运行会恢复校准的 LeRobot 程序**，或者给每台机器人用不同的 id |
| 不同机器人的 LeRobot 校准量程不同 | 同一姿态读出的角度差可达 50°（腕旋转）。v6 单位必须按 xle1 的量程换算（`REF_RANGES`），而不是本机的校准文件 |
| 腕旋转归一化宽度只有 2° | 偏 10° 就是训练范围的 10 倍，模型输出失控 → 固定在 v6 值 |
| 分词器从 GCS 下载 401 | 手动拷贝 `paligemma_tokenizer.model`（3.3） |
| `/dev/videoN` 会变 | 用 `/dev/v4l/by-path` |
| 每次推理重新打开相机 | 自动曝光没稳定、很慢 → 相机线程常开，取最新帧 |
| 程序退出时相机线程还在读 → core dump | 退出前停线程、释放相机（已修） |
| 用 `pgrep -f deploy_real.py` 判断是否在跑 | 会匹配到自己的 shell 命令行，误判；用 `ps -eo args \| grep "[d]eploy_real.py"` |
| 关节增量以实际读数为基准 | 舵机稳态误差每组被"认下"一次，空闲手臂持续漂移（右肘 45 s 漂 18°）→ 以已发目标为基准（`--anchor cmd`） |
| 场景和仿真差别大（桌子太远、物体太远、头部俯仰不同） | 模型看到的是训练中没见过的画面；按 6.1 布置，起始姿态会把头部转到训练角度 |

---

## 10. 已知局限和后续
- v6 只有一个固定的起始姿态，手腕从来不转，夹爪在仿真里合不拢（真机闭合读数下仿真两指间有缝）。
- v6 的关节映射是"方案 A"，在 xle1 上后来测得有系统误差（左臂肩部抬升约 +28°、肘约 −29°，右臂 6–10°）。改进版标定（方案 B，`XLE_CALIB=planb`，见 `realcheck/CALIBRATION_CN.md` 第 7 节）只用于**重新生成数据**；用 v6 训练的模型部署时**不要**换成方案 B 的换算。
- 换了另一台机器人且第 6.3 节对比不通过时：需要给这台机器人做标定（`realcheck/CALIBRATION_CN.md`），再按它的结果更新 `deploy_real.py` 的换算（目前换算只支持"原始读数与 xle1 等效"这一种情况）。
