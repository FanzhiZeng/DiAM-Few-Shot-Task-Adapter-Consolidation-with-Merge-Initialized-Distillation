# Data

本目录用于存放实验所需的数据集文件，分为两层：

- `raw/`: 原始下载数据
- `processed/`: 预处理后的实验数据

当前数据流程服务于第一阶段主实验，即 GLUE 上的 few-shot 数据构造。

## 目录结构

```text
data/
  raw/
    nyu-mll__glue/
      sst2/
      mnli/
      ...
  processed/
    sst2_seed42_k10/
    sst2_seed42_k50/
    mnli_seed42_k10/
    ...
```

说明：

- Hugging Face 数据集名中的 `/` 会在本地目录中替换为 `__`
- 例如 `nyu-mll/glue` 会保存为 `nyu-mll__glue`
- `processed/` 下每个目录对应一个具体实验配置

命名规则：

```text
<subset>_seed<seed>_k<k>
```

例如：

- `sst2_seed42_k10`
- `sst2_seed3407_k50`

## 脚本

### 1. 下载原始数据

使用：

```bash
uv run python scripts/download_dataset__01.py \
  --dataset nyu-mll/glue \
  --subset sst2
```

该脚本会把数据保存到：

```text
data/raw/nyu-mll__glue/sst2
```

### 2. 生成 few-shot 数据

使用：

```bash
uv run python scripts/preprocess_dataset__02.py \
  --dataset nyu-mll/glue \
  --subset sst2 \
  --seeds 42 3407 \
  --ks 10 50 100
```

该脚本会从本地 raw 数据读取，并生成：

```text
data/processed/sst2_seed42_k10
data/processed/sst2_seed42_k50
data/processed/sst2_seed42_k100
data/processed/sst2_seed3407_k10
...
```

每个目录内部保存为 Hugging Face `DatasetDict`，可直接用 `load_from_disk()` 读取。

### 3. 分析数据结构

使用：

```bash
uv run python scripts/analyze_dataset__03.py \
  --path data/raw/nyu-mll__glue/sst2
```

或者：

```bash
uv run python scripts/analyze_dataset__03.py \
  --path data/processed/sst2_seed42_k10
```

该脚本会输出：

- split 列表
- 每个 split 的样本数
- 字段名
- feature 结构
- 每个 split 的一个样例

## 当前预处理约定

对于当前 GLUE 主实验，预处理脚本采用以下规则：

- `train`: 从原始 `train` 中采样得到的 few-shot 训练集
- `val`: 从原始 `train` 中切出的验证集，默认大小为 `200`
- `test`: 默认使用原始 `validation`

对于 `mnli`：

- `test = validation_matched`
- 额外保留 `test_mismatched`

## 已验证链路

当前已经实际验证通过以下最小链路：

1. 下载 `nyu-mll/glue` 的 `sst2`
2. 分析 raw 数据结构
3. 生成 `sst2_seed42_k10`
4. 分析 processed 数据结构

对应产物：

- `data/raw/nyu-mll__glue/sst2`
- `data/processed/sst2_seed42_k10`

## 注意事项

- `download_dataset__01.py` 只负责下载，不负责划分
- `preprocess_dataset__02.py` 只负责从本地 raw 数据生成实验数据
- 当前预处理脚本首先面向 GLUE 主实验设计，不追求对所有 Hugging Face 数据集完全通用

## 当前已知问题

- `preprocess_dataset__02.py` 当前是 **GLUE-first** 设计，适合当前主实验，但并不是严格通用的数据预处理器
- `processed/` 目录当前采用 `<subset>_seed<seed>_k<k>` 命名；如果后续扩展到更多数据集，可能存在命名冲突
- 当前生成的 `meta.json` 已能支持实验追踪，但还没有记录最完整的重建审计信息
- `analyze_dataset__03.py` 在分析某些原始测试集时，输出的 `label_distribution` 可能对应的是占位标签，而不是真实标签

这些问题当前已经知晓并记录，但不会阻止 GLUE 主实验继续推进
