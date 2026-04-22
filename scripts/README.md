# scripts/

核心流程脚本，按编号顺序对应完整实验 pipeline。

## 脚本列表

| 脚本 | 阶段 | 功能 |
|------|------|------|
| `download_dataset__01.py` | 01 数据下载 | 从 HuggingFace 下载 GLUE 原始数据到 `data/raw/` |
| `preprocess_dataset__02.py` | 02 数据预处理 | 构造 few-shot train/val/test 划分，输出到 `data/processed/` |
| `analyze_dataset__03.py` | 03 数据分析 | 统计各任务 train/val/test 的样本数与 label 分布 |
| `train_expert__04.py` | 04 Expert 训练 | 单任务训练 expert adapter，输出到 `outputs/experts/<task>/` |
| `run_train_experts__04.sh` | 04 Expert 训练（批量） | 并发训练全部 7 个 expert adapter 的 shell 脚本 |
| `evaluate__05.py` | 05 评估（单任务） | 对指定 adapter 在单个任务上评估，输出指标与预测文件 |
| `evaluate_all_tasks.py` | 05 评估（全任务） | 调用 `evaluate__05.py` 批量评估全部 7 个任务，汇总 macro_avg |
| `train_diam.py` | 主方法训练 | 训练 DiAM student adapter（多教师蒸馏），输出到 `outputs/diam/` |

## 常用命令

**预处理数据（K=50，seed=42）：**
```bash
uv run python scripts/preprocess_dataset__02.py \
  --dataset nyu-mll/glue --subset <task> --seeds 42 --ks 50
```

**训练 DiAM 主方法：**
```bash
uv run python scripts/train_diam.py \
  --exp-id seed42_k50 --seed 42 --data-seed 42 --k 50 \
  --init-method mdre --mdre-base-drop-rate 0.3 --mdre-epsilon 0.15 \
  --teacher-weight-mode confidence --bf16
```

**评估全部任务：**
```bash
uv run python scripts/evaluate_all_tasks.py \
  --adapter-path outputs/diam/<exp_id>/adapter \
  --method diam --exp-id <exp_id> \
  --data-seed 42 --k 50
```

## 说明

- baseline 脚本（`simple_avg.py`、`ties.py`、`dare.py`、`mtl.py`）在 `baselines/` 目录，与核心 pipeline 分开
- `evaluate__05.py` 为底层单任务评估，日常推荐使用 `evaluate_all_tasks.py`
