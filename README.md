# DiAM

DiAM 是一个面向数据稀缺场景的适配器合并研究代码仓库，目标是在 merge / distill 阶段只能访问少量标注样本时，将多个 expert adapter 的知识迁移到单一 student adapter 中。

- Backbone: `bert-base-uncased`
- PEFT: Adapter Tuning (`seq_bn`)
- Tasks: GLUE 7 任务 `cola / mnli / mrpc / qnli / qqp / rte / sst2`
- Baselines: `simple_avg`、`ties`、`dare`、`mtl`、`AdapterDistillation`

## 仓库结构

```text
src/            DiAM 主实现与共享模块
scripts/        数据下载、预处理、expert 训练、DiAM 训练、评估脚本
baselines/      基线方法实现
docs/           方法说明、数学记号
data/           数据目录说明与空目录占位
```

未包含在公开仓库中的内容：

- 原始数据与处理后数据
- 训练输出、日志、checkpoint
- 本地实验记录与论文写作文件
- baseline 相关论文 PDF

## 环境

建议使用 Python `3.12` 和 `uv`：

```bash
uv sync
```

## 最小使用流程

1. 下载原始数据

```bash
uv run python scripts/download_dataset__01.py \
  --dataset nyu-mll/glue \
  --subset sst2
```

2. 生成 few-shot 数据

```bash
uv run python scripts/preprocess_dataset__02.py \
  --dataset nyu-mll/glue \
  --subset sst2 \
  --seeds 42 \
  --ks 50
```

3. 训练单任务 expert adapter

```bash
uv run python scripts/train_expert__04.py \
  --task sst2 \
  --seed 42 \
  --bf16
```

4. 训练 DiAM

```bash
uv run python scripts/train_diam.py \
  --exp-id mdre_main \
  --bf16
```

5. 评估全部任务

```bash
uv run python scripts/evaluate_all_tasks.py \
  --adapter-path outputs/diam/mdre_main/adapter \
  --method diam \
  --exp-id mdre_main
```

## 文档

- [scripts/README.md](scripts/README.md): 脚本说明与常用命令
- [baselines/README.md](baselines/README.md): baseline 说明
- [data/README.md](data/README.md): 数据目录与预处理约定
- [docs/method.md](docs/method.md): DiAM 方法说明
- [docs/notations.md](docs/notations.md): 数学记号约定

## 说明

- 仓库默认不包含任何数据和模型产物，请先自行下载数据并训练 expert adapters。
- 当前代码主要围绕 BERT + Adapter Tuning 主线整理；文档中提到的其他 backbone 设定属于扩展讨论，不构成当前公开版本的主复现路径。
