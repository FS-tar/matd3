# MATD3_7_18

## MAPPO / SPO shared training

MAPPO and Simple Policy Optimization (SPO) share the actor, critic, rollout
workers, trainer, and AAAI constraint-transfer pipeline. SPO only replaces the
policy surrogate loss and uses `--spo_epsilon` (default `0.2`) plus the
independent `spo.pth` checkpoint.

Run a complete positive-transfer baseline curriculum (base, angle, range, CBF).
Each constraint stage trains from scratch:

```bash
python train_on_policy_main.py --algorithm MAPPO
python train_on_policy_main.py --algorithm SPO
```

Run a complete AAAI curriculum (base first, then angle, range, and CBF). Each
constraint stage loads that same base checkpoint independently, rather than a
checkpoint from a preceding constraint stage:

```bash
python train_on_policy_aaai.py --algorithm MAPPO_aaai
python train_on_policy_aaai.py --algorithm SPO_aaai
```

The coverage profiles supplied to an angle/range correction are always
`[r_cover, angle_cover]`:

- pure angle: `--r_cover 0.30 --angle_cover 60`
- pure range: `--r_cover 0.25 --angle_cover 120`
- CBF: `--obstacle_num 3`
- speed: a joint linear/angular soft negative constraint; it remains available
  as a standalone run but is intentionally excluded from the positive-transfer
  curriculum.

Train or evaluate individual SPO variants:

```bash
python train_on_policy.py --algorithm SPO
python train_on_policy.py --algorithm SPO_angle --r_cover 0.30 --angle_cover 60
python train_on_policy.py --algorithm SPO_range --r_cover 0.25 --angle_cover 120
python train_on_policy.py --algorithm SPO_cbf --obstacle_num 3
python train_on_policy.py --algorithm SPO_speed --speed_limit_ratio 0.3 --angular_speed_limit_ratio 0.3 --rew_out_speed -10
python train_on_policy.py --algorithm SPO_aaai_range --r_cover 0.25 --angle_cover 120 --load_old_model true --load_path <checkpoint-dir>
python evaluate_on_policy_zero_shot.py --algorithm SPO_aaai --load_path <checkpoint-dir>
```

The helper script defaults to the three positive constraints, while preserving
speed as an explicit optional run:

```bash
bash scripts/train_mappo_aaai_constraints.sh
CONSTRAINTS="speed" bash scripts/train_mappo_aaai_constraints.sh
```

## 项目简介

这是一个基于多智能体深度强化学习的覆盖控制实验项目。项目主要对自定义 `coverage` 环境中的多智能体展开训练与评估，支持以下算法：

- `MADDPG`
- `MATD3`
- `MATD3_aaai`
- `MATD3_cbf`
- `MATD3_speed`
- `MATD3_angle`

项目使用的环境为自定义覆盖场景，智能体需要最大化覆盖率并避免碰撞与越界。

## 主要目录

- `algorithms/`
  - `maddpg.py`
  - `matd3.py`
  - `matd3_aaai.py`
  - `matd3_aaai_cbf.py`
  - `replay_buffer.py`
  - `replay_buffer_aaai.py`
  - `networks.py`
- `envs/`
  - `make_env.py`
  - `coverage/` 自定义覆盖环境实现
- `train_main.py` 基线训练入口脚本
- `train_main_aaai.py` AAAI 版本训练入口脚本
- `configs.py` 参数配置入口
- `requestment.txt` Python 依赖列表
- `results/` 训练生成的模型、日志和 TensorBoard 数据

## 依赖安装

推荐使用 Python 3.8+ 环境。

```bash
pip install -r requestment.txt
```

如果环境中未安装 `torch`，请根据本机 CUDA 版本单独安装。

## 运行方式

### 1. 基线训练

使用 `train_main.py` 启动训练：

```bash
python train_main.py --algorithm MATD3 --env_name coverage --scenario_name coverage_0
```

### 2. AAAI 版本训练

使用 `train_main_aaai.py` 启动训练：

```bash
python train_main_aaai.py --algorithm MATD3_cbf --env_name coverage --scenario_name coverage_0
```

> `train_main_aaai.py` 当前实现中会在 `Runner` 类中加载已有模型路径，如需重新训练或测试，请根据需求修改对应路径或注释加载逻辑。

### 3. 常用参数说明

所有参数均在 `configs.py` 中定义，可通过命令行覆盖：

- `--max_train_episodes` 训练最大回合数
- `--episode_limit` 每个回合最大步数
- `--evaluate_freq` 评估频率
- `--save_model_freq` 模型保存频率
- `--env_name` 环境名称（当前仅支持 `coverage`）
- `--scenario_name` 场景名称，例如 `coverage_0`
- `--agent_num` 智能体数量
- `--algorithm` 算法名称
- `--batch_size` 训练批次大小
- `--lr_a`、`--lr_c` 学习率
- `--noise_std_init` 噪声标准差初始值
- `--gamma` 折扣因子

### 4. One-hot 约束参数库

`MAPPO_aaai_bank` 和 `SPO_aaai_bank` 使用一个公共冻结基础策略，并为每种约束保存独立的 embedding、correction 和训练状态。任务与 one-hot 的固定映射为：

```text
[1, 0, 0, 0] -> angle
[0, 1, 0, 0] -> range
[0, 0, 1, 0] -> speed
[0, 0, 0, 1] -> cbf
```

首次训练会从已有无约束主策略创建参数库：

```bash
python train_on_policy.py --algorithm MAPPO_aaai_bank --constraint_task angle --constraint_bank_path constraint_bank.pth --load_old_model true --load_path <main_checkpoint_dir>
```

后续约束从参数库保存的同一份 correction 初始参数开始训练，不继承前一个约束：

```bash
python train_on_policy.py --algorithm MAPPO_aaai_bank --constraint_task speed --constraint_bank_path constraint_bank.pth
```

评估已有槽位时使用：

```bash
python train_on_policy.py --algorithm MAPPO_aaai_bank --constraint_task angle --constraint_bank_path constraint_bank.pth --constraint_bank_mode eval
```

默认禁止覆盖已有槽；只有明确传入 `--overwrite_constraint_slot true` 才会重新训练并替换该槽。当前版本只接受恰好一个位置为 1 的 one-hot，并只允许在 episode 边界切换任务。

`--constraint_bank_mode resume` 会恢复该槽的网络、归一化统计和优化器状态，但训练步数、随机数生成器状态不会恢复，因此不是逐比特复现的断点续训。

完整 SPO 正迁移课程（base → angle → range → CBF）可直接运行：

```bash
python train_on_policy_aaai.py --algorithm SPO_aaai_bank
```

参数库会保存在本次 `SPO_aaai_bank_curriculum_*` 结果目录下的 `constraint_bank.pth`。对应 baseline 仍使用：

```bash
python train_on_policy_main.py --algorithm SPO
```

## 结果与输出

训练结果保存在 `results/<env_name>/<algorithm>_<timestamp>/` 目录下，典型结构：

- `model/` 保存训练模型
- `data_train/` 保存统计数据：`reward.csv`、`coverage.csv`、`collision.csv`、`outRange.csv`、`done_steps.csv`
- `runs/` TensorBoard 日志文件

## TensorBoard 可视化

训练完成后，可使用以下命令查看训练曲线：

```bash
tensorboard --logdir results/coverage/<algorithm>_<timestamp>/runs
```

## 环境说明

`envs/make_env.py` 负责构建 `coverage` 环境；环境定义位于 `envs/coverage/` 目录下。智能体使用局部观测和动作空间交互，奖励包括覆盖奖励、完成奖励、碰撞惩罚和越界惩罚。

## 说明与建议

- 若想使用其他算法，请修改 `--algorithm` 参数。
- 若需添加新场景或环境，请在 `envs/coverage/scenarios/` 目录中编写场景脚本，并在 `--scenario_name` 中指定。
- 若出现依赖冲突，请优先检查 `torch` 和 `gym` 版本。

