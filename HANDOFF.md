# 项目交接文档（新对话先读这里）

> 最后更新：2026-07-21  
> 仓库：`https://github.com/FS-tar/matd3.git`  
> 工作分支：`codex/spo-algorithm`  
> 当前实现基准：`f83a491 Persist MAPPO experiment configuration defaults` 的 direct-middle，叠加共享 SPO 管线与后续课程配置

## 1. 当前目标

项目在现有 MAPPO 上增加 SPO（Simple Policy Optimization），并让 MAPPO/SPO 共用同一套：

- Actor、Critic、GAE、PopArt；
- 连续动作和观测归一化；
- 并行 rollout、Trainer、保存、评估和 TensorBoard；
- AAAI 主网络、约束 middle/head 和课程训练框架。

MAPPO 与 SPO 的核心差异只在策略代理损失：

- MAPPO：PPO clip loss，参数 `--clip_coef`，检查点 `mappo.pth`；
- SPO：二次惩罚代理目标，参数 `--spo_epsilon`，检查点 `spo.pth`。

用户的核心研究思想是 **policy expansion / 模块化策略拼装**：无约束主网络保持稳定，不为每个任务累加整套主网络；每种约束使用结构相同、参数独立的约束模块，需要哪种约束就加载哪一套模块。

## 2. 当前 ours 约束网络结构（非常重要）

当前已经恢复为 `f83a491` 的 **四输入 direct-middle**，不是 additive residual：

```text
actor_input       = 原始观测 obs + agent one-hot ID
constraint_input  = 约束观测 obs_new
main_features     = LayerNorm(无约束主网络特征)
main_action       = tanh(无约束主网络动作均值)

final_mean = middle(
    actor_input,
    constraint_input,
    main_features,
    main_action
)

final_action = tanh(从 final_mean 对应分布采样的 raw action)
```

初始化语义：

- `middle` 输出层按 `actor_output_gain` 正交初始化，不置零；
- 提供显式 seed 时，middle 的 baseline 输入子网络与同 seed baseline 约束 Actor 对齐；
- 主特征、主动作对应的 guidance 输入连接初始化为 0；
- 因而初始约束策略与同 seed baseline 约束策略一致，而不是与 frozen main 一致；
- guidance 列仍可训练，并从第一次 PPO 更新开始获得梯度。

普通 `MAPPO_aaai_angle/speed/cbf` 和 `SPO_aaai_angle/speed/cbf` 会冻结主网络 `base + head`，只训练独立的 `middle` 和约束阶段的 `log_std`。`*_head` 消融变体例外，会按设计训练 head。

主要实现位置：

- `algorithms/mappo.py`：共享 Actor、Critic、训练更新、四输入 direct-middle；
- `algorithms/spo.py`：继承 MAPPO，只覆盖 SPO 策略损失；
- `train_mappo_common.py`：共享 Trainer、课程训练和策略工厂；
- `train_on_policy.py`：MAPPO/SPO 所有单阶段算法通用入口；
- `scripts/train_on_policy_aaai_constraints.sh`：从同一个 AAAI main 连续训练指定约束。

## 3. 已完成的重要提交

当前分支历史中的关键提交：

```text
bffeb54 Add shared SPO and MAPPO training pipeline
5f762d0 Reorder constraint curriculum and extend training
52ba203 Restore residual constraint policy expansion（该 v7 residual 行为后来已恢复为 f83a491 的 v6 direct-middle）
```

`52ba203` 已经推送到 GitHub 的 `codex/spo-algorithm`，且没有修改其他分支。

最后一次完整本地测试：

```text
python -m unittest discover -s tests -p "test_*.py"
Ran 25 tests
OK
```

测试覆盖 MAPPO/SPO 损失、策略工厂、四输入 direct-middle、同 seed baseline 初始化对齐、guidance 梯度、主干冻结、检查点版本、课程顺序和共享 main 路径。

## 4. 课程训练约定

两个完整课程命令都按下列顺序连续运行：

```text
无约束 base → angle → speed → cbf
```

默认：

- base：`--max_train_steps`，当前默认 10M；
- 每个约束：`--constraint_train_steps`，当前默认 10M；
- baseline 三个约束相互独立、随机初始化，不继承 baseline base；
- ours 三个约束都加载同一个无约束 AAAI main，不互相串联。

完整 baseline：

```bash
python train_on_policy_main.py --algorithm MAPPO
python train_on_policy_main.py --algorithm SPO
```

完整 ours（会重新训练无约束 main）：

```bash
python train_on_policy_aaai.py --algorithm MAPPO_aaai
python train_on_policy_aaai.py --algorithm SPO_aaai
```

## 5. 检查点兼容性

约束适配器版本现在是 `CONSTRAINT_ADAPTER_VERSION = 6`。

- 旧的无约束 `MAPPO_aaai` / `SPO_aaai` main 检查点可以继续使用，因为无约束 main 没有 middle；
- 旧 baseline 检查点和结果不受 direct-middle 恢复影响；
- v6 direct-middle ours 约束检查点与当前结构一致；
- v7 additive-residual ours 约束检查点不能续训；
- 加载路径必须是 **直接包含** `mappo.pth` 或 `spo.pth` 的 `steps_xxx` 目录，不能只填上一级 `model` 目录。

术语注意：

- baseline 无约束模型：`MAPPO` 或 `SPO`；
- ours 无约束主模型：`MAPPO_aaai` 或 `SPO_aaai`；
- ours 约束训练必须加载对应的 `*_aaai` main，不能加载 baseline 的 `MAPPO`/`SPO` 模型。

## 6. 当前最近任务：复用旧 MAPPO_aaai main，只训练 ours CBF

不需要重新跑 baseline，也不需要重新跑无约束 `MAPPO_aaai` main。只需要使用新代码重新训练 CBF middle。

魔搭上的旧 main 课程目录预计是：

```text
results/coverage/MAPPO_aaai_curriculum_FS-tar_0720_220716/
```

寻找最终无约束 main 检查点：

```bash
cd /mnt/workspace/matd3-spo
source /mnt/workspace/matd3_env/bin/activate

BASE_STAGE="results/coverage/MAPPO_aaai_curriculum_FS-tar_0720_220716/stages/01_base_MAPPO_aaai/model"

export AAAI_BASE_PATH="$(
  find "$BASE_STAGE" -type f -name mappo.pth -printf '%T@ %h\n' \
  | sort -nr \
  | head -n 1 \
  | cut -d' ' -f2-
)"

echo "$AAAI_BASE_PATH"
ls -lh "$AAAI_BASE_PATH/mappo.pth"
```

只训练 10M CBF：

```bash
ALGORITHM_FAMILY=MAPPO \
TRAIN_BASE=false \
AAAI_BASE_PATH="$AAAI_BASE_PATH" \
CONSTRAINTS="cbf" \
bash scripts/train_on_policy_aaai_constraints.sh
```

这条命令不会训练 base、angle、speed 或 baseline，只会加载旧 `MAPPO_aaai` main，创建 v6 direct-middle CBF 模块并训练 10M。

等价的单阶段入口是 `train_on_policy.py --algorithm MAPPO_aaai_cbf ...`，但优先使用上述脚本，因为脚本已经统一了 obstacle、训练步数和常用超参数。

## 7. GitHub / 魔搭更新状态

魔搭当前仓库路径：

```text
/mnt/workspace/matd3-spo
```

拉取目标：

```bash
git fetch origin
git switch codex/spo-algorithm
git merge --ff-only origin/codex/spo-algorithm
git log -5 --oneline
```

期望提交历史中至少包含：

```text
52ba203 Restore residual constraint policy expansion
```

当前魔搭换过 DSW 容器，原 GitHub 凭据缓存可能丢失。仓库不是匿名可读，HTTPS fetch 需要 PAT。`git fetch` 只需要读权限；GitHub 返回的 `Write access to repository not granted` 是认证失败时的误导性通用 403，并不表示 fetch 真要写权限。

Fine-grained PAT 应设置：

```text
Resource owner: FS-tar
Repository: matd3
Contents: Read-only
```

PAT 页面：`https://github.com/settings/personal-access-tokens`

如果 HTTPS 仍失败，先验证 PAT：

```bash
read -s -p "Paste GitHub PAT: " GH_PAT
echo
HTTP_CODE=$(
  curl -sS -o /tmp/github_repo_check.json -w '%{http_code}' \
    -H "Authorization: Bearer $GH_PAT" \
    -H "Accept: application/vnd.github+json" \
    https://api.github.com/repos/FS-tar/matd3
)
echo "GitHub API HTTP: $HTTP_CODE"
unset GH_PAT
```

`200` 表示可读；`401` 表示 Token 无效/过期；`404` 通常表示 Token 未获准访问私有仓库。

## 8. 输出与 TensorBoard

课程目录形式：

```text
results/coverage/<算法>_curriculum_FS-tar_<时间>/
├── stages/    # 四阶段模型、配置和评估 CSV
├── runs/      # TensorBoard event
├── curriculum_curve.csv
└── manifest.csv
```

单阶段脚本输出形式：

```text
results/coverage/MAPPO_aaai_cbf_FS-tar_<时间>/
├── model/steps_<步数>_<时间>/mappo.pth
├── data_train/evaluation_summary.csv
└── runs/
```

查看 TensorBoard 时，曲线别名可以使用 `ours`：

```bash
tensorboard --logdir_spec \
"main:<main课程目录>/runs/baseline,ours:<aaai课程目录>/runs/ours" \
--port 6006 --bind_all
```

如果浏览器无法直接打开 DSW 容器主机名，需要使用魔搭提供的端口代理/公网访问地址，而不是直接访问日志中显示的容器 hostname。

## 9. 给下一位助手的工作规则

1. 先读本文件，再检查 `git status --short --branch` 和最新提交。
2. 不要修改其他分支；默认只在 `codex/spo-algorithm` 工作。
3. 当前是四输入 direct-middle；正确公式是 `final_mean = middle(...)`，没有 `main_mean + correction` 旁路。
4. 提供 seed 时，当前初始化对齐 baseline 约束 Actor，并只将 main 特征/主动作的 guidance 输入列置零；middle 输出层不置零。
5. 用户现阶段不需要重跑 baseline；需要重跑的是旧 ours 约束模块。
6. 三种 ours 约束必须分别保存参数，并始终从同一个无约束 AAAI main 加载，不能 angle → speed → cbf 串联继承。
7. 修改代码后至少运行 `tests.test_mappo_transfer`、`tests.test_spo`，最好运行完整 `tests/`。
8. 未经用户明确要求，不要启动长时间训练。
