# Baselines

本目录包含四种对照方法的实现，均使用与 DiAM 相同的 expert adapters、数据划分和评估脚本。

---

## 方法一览

| 方法 | 脚本 | 是否需要训练 | 随机性 | 输出路径 |
|------|------|:----------:|:------:|---------|
| Simple Average | `simple_avg.py` | 否 | 无 | `outputs/merged/simple_avg/` |
| TIES | `ties.py` | 否 | 无 | `outputs/merged/ties/` |
| DARE | `dare.py` | 否 | 有（drop mask） | `outputs/merged/dare/` |
| MTL | `mtl.py` | 是 | 有（训练） | `outputs/mtl/` |

Simple Average 和 TIES 为确定性方法，无需多 seed。DARE 和 MTL 含随机性，主实验使用 seed=42/3407/100 三个种子。

---

## Simple Average

元素级算术平均，无任何训练或剪枝。

```bash
uv run python baselines/simple_avg.py \
    --exp-id seed42 \
    --expert-seed 42
```

输出：`outputs/merged/simple_avg/<exp-id>/adapter`

---

## TIES

Trim, Elect Sign & Merge。按幅值保留 top-density 参数，通过多数投票选出符号后平均。

```bash
uv run python baselines/ties.py \
    --exp-id seed42_density0.2 \
    --density 0.2
```

关键参数：

| 参数 | 默认值 | 说明 |
|------|:------:|------|
| `--density` | 0.2 | 每个 adapter 保留的参数比例 |

输出：`outputs/merged/ties/<exp-id>/adapter`

---

## DARE

Drop And REscale，随机丢弃参数后均匀平均。

```bash
uv run python baselines/dare.py \
    --exp-id seed42_drop0.9 \
    --drop-rate 0.9 \
    --seed 42
```

关键参数：

| 参数 | 默认值 | 说明 |
|------|:------:|------|
| `--drop-rate` | 0.9 | 每个参数被丢弃的概率 |
| `--seed` | 42 | drop mask 的随机种子 |

输出：`outputs/merged/dare/<exp-id>/adapter`

---

## MTL（Multi-Task Learning）

随机初始化 student adapter，在所有任务的 few-shot 数据上联合训练，使用 expert 分类头（frozen）。按 val macro 选择最优 checkpoint。

```bash
uv run python baselines/mtl.py \
    --exp-id seed42_k50 \
    --seed 42 \
    --bf16
```

Smoke test（5 步，跳过 epoch-end eval）：

```bash
uv run python baselines/mtl.py --exp-id smoke --max-steps 5
```

关键参数：

| 参数 | 默认值 | 说明 |
|------|:------:|------|
| `--k` | 50 | 每任务 few-shot 样本数 |
| `--seed` | 42 | 训练随机种子 |
| `--num-train-epochs` | 20 | 最大训练轮数 |
| `--learning-rate` | 1e-4 | 学习率 |
| `--bf16` | false | 启用 BF16 混合精度（推荐） |
| `--max-steps` | -1 | 调试用，覆盖 epoch 数 |

输出：`outputs/mtl/<exp-id>/adapter`

---

## 统一评估

所有方法训练完成后，使用 `scripts/evaluate_all_tasks.py` 评估全部 7 个任务：

```bash
# TIES / DARE / Simple Average（outputs/merged/ 下）
uv run python scripts/evaluate_all_tasks.py \
    --adapter-path outputs/merged/<method>/<exp-id>/adapter \
    --method <method> --exp-id <exp-id>

# MTL（outputs/mtl/ 下）
uv run python scripts/evaluate_all_tasks.py \
    --adapter-path outputs/mtl/<exp-id>/adapter \
    --method mtl --exp-id <exp-id>
```

评估结果保存至 `outputs/eval/<method>/<task>/<exp-id>/metrics.json`。
