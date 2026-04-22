# MTL Baseline 实现方案

## 1. 目标与定位

Multi-Task Learning baseline：将 7 个任务的 few-shot 数据拼在一起、从头训练单个 adapter，作为"有数据训练"的对比方法。

与参数合并 baseline 的核心区别：MTL 直接利用 few-shot 数据训练，而 Simple Average / TIES / DARE 完全不用数据。因此 MTL 是 DiAM 最直接的竞争对手（同等数据预算）。

---

## 2. 设定

### 2.1 训练对象

- **Adapter**：`seq_bn`，随机初始化，名称为 `"mtl"`，是唯一可训练的参数
- **Task head**：从各 expert 路径加载，训练期间**完全冻结**，不参与梯度更新
- **Backbone**：`bert-base-uncased`，冻结（与 expert 训练保持一致）

**不复用 expert adapter 权重**：MTL 的 adapter 从随机初始化出发，体现其作为独立训练方法的本来定位；若复用 expert 权重则与 DiAM 的初始化方案产生混淆。

**复用 expert head 而非重训**：评估时所有方法（合并 / MTL / DiAM）统一使用相同的 expert head，消除 head 质量差异对结果的干扰，保证对比公平。

### 2.2 数据

- 来源：`data/processed/<task>_seed<data_seed>_k<k>/train`（7 个任务各 50 条）
- 拼接：7 个任务 train 数据 concat 后整体随机打乱（每 epoch 均重新 shuffle）
- 各任务样本数相同（均为 K=50），concat + shuffle 天然等价于均等采样，无需显式采样策略
- Val 集：`data/processed/<task>_seed<data_seed>_k<k>/val`，各任务独立保留（用于 epoch-end checkpoint 选择）

### 2.3 输出路径

```
outputs/mtl/<exp_id>/
  adapter/          # 训练后的 adapter（不含 head）
  config.json       # 超参记录
  metrics.json      # 每个 epoch 各任务 val 主指标 + 宏平均
```

---

## 3. 技术设计

### 3.1 多任务 Dataset

tokenize 阶段为每个任务单独处理（各任务的 `text_a / text_b` 字段不同），然后给每个样本追加 `task_id`（整数 0–6）字段，最后 concat + shuffle。

```
cola  → task_id=0
mnli  → task_id=1
mrpc  → task_id=2
qnli  → task_id=3
qqp   → task_id=4
rte   → task_id=5
sst2  → task_id=6
```

### 3.2 自定义 Trainer：MTLTrainer

继承 `AdapterTrainer`，**只覆写 `compute_loss`**，其余训练逻辑（优化器、调度器、保存等）完全复用 HF Trainer。

`TrainingArguments` 必须设置 `remove_unused_columns=False`（见 `train_expert__04.py:266` 中的相同处理）。`task_id` 不在 BERT forward 签名内，若不设此项，Trainer 会在进 DataLoader 前按签名裁列，`task_id` 在到达 `compute_loss` 前即被删除，导致主逻辑失效。

**compute_loss 逻辑**：

1. 从 `inputs` 中弹出 `task_id` 和 `labels`
2. 按 `task_id` 将 batch 拆分为若干子组
3. 对每个子组：
   - 设 `model.active_head = task_name`
   - 以子组 inputs 前向传播，取 `outputs.logits`
   - 用 `reduction='sum'` 计算该子组的 CE 损失之和
4. 将所有子组的损失之和除以 batch 总样本数，即**按样本数加权平均**

此聚合方式与 concat+shuffle 训练等价：对 batch 内每个样本单独计算 CE、求均值，而不是对任务取均值。"按任务取均值"会导致 cola=20 条与 rte=1 条各占 0.5 权重，与均等采样的声称矛盾。

```python
class MTLTrainer(AdapterTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        task_ids = inputs.pop("task_id")
        labels = inputs.pop("labels")

        total_loss = torch.tensor(0.0, device=labels.device)
        total_samples = 0

        for task_idx, task_name in enumerate(TASKS):
            mask = task_ids == task_idx
            if not mask.any():
                continue
            task_inputs = {k: v[mask] for k, v in inputs.items()}
            model.active_head = task_name
            outputs = model(**task_inputs)
            # reduction='sum' 后除以总样本数，等价于 per-sample CE 均值
            loss = F.cross_entropy(outputs.logits, labels[mask], reduction="sum")
            total_loss = total_loss + loss
            total_samples += mask.sum().item()

        return total_loss / total_samples
```

### 3.3 Checkpoint 选择

HF Trainer 的 `load_best_model_at_end` 依赖单一 eval metric，不直接支持多任务宏平均。采用自定义 `EpochEndCallback`：

- `on_epoch_end` 时：对 7 个任务各自在 val 集上推理，计算主指标，取宏平均
- 记录每个 epoch 的宏平均分和 adapter state_dict（深拷贝）
- `on_train_end` 时：加载记录中宏平均最高的 epoch 对应的 adapter 权重

这样避免依赖磁盘 checkpoint 机制，节省存储，且逻辑清晰。

### 3.4 DataCollator

`remove_unused_columns=False` 已确保 `task_id` 不被 Trainer 提前裁掉，但 `DataCollatorWithPadding` 本身只处理 padding，不会主动丢弃字段。因此自定义 collator 的职责是：将 `task_id`（非张量的整数列表）单独取出并转换为 tensor，其余字段交给 `DataCollatorWithPadding` 处理后，再将 `task_id` tensor 拼回 batch dict。

---

## 4. 命令行接口

```bash
uv run python baselines/mtl.py \
  --tasks            cola mnli mrpc qnli qqp rte sst2 \
  --expert-root      outputs/experts \
  --expert-seed      42 \
  --processed-root   data/processed \
  --data-seed        42 \
  --k                50 \
  --exp-id           seed42_k50 \
  --output-root      outputs/mtl \
  --model-name       bert-base-uncased \
  --adapter-config   seq_bn \
  --per-device-train-batch-size  32 \
  --per-device-eval-batch-size   64 \
  --learning-rate    1e-4 \
  --num-train-epochs 20 \
  --warmup-ratio     0.06 \
  --seed             42 \
  --bf16
```

### 关键超参说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--num-train-epochs` | 20 | few-shot 数据量小（350 条），有意高于 expert 训练的默认值 6（那是全量数据下的设置）；checkpoint 选择机制兜底，不会因 epoch 偏多而过拟合 |
| `--learning-rate` | 1e-4 | 与 expert 训练一致 |
| `--per-device-train-batch-size` | 32 | 覆盖全量数据约 11 步/epoch；保证每 batch 大概率含多个任务 |
| `--warmup-ratio` | 0.06 | 与 expert 训练一致 |

---

## 5. 评估

训练完成后，使用统一评估脚本逐任务评估：

```bash
for TASK in cola mnli mrpc qnli qqp rte sst2; do
  uv run python scripts/evaluate__05.py \
    --adapter-path outputs/mtl/seed42_k50/adapter \
    --head-path    outputs/experts/${TASK}/seed42/adapter \
    --task         ${TASK} \
    --method       mtl \
    --exp-id       seed42_k50
done
```

---

## 6. 实现步骤

1. **数据加载与多任务 Dataset 构建**
   - 加载 7 个任务的 processed train / val
   - 各任务单独 tokenize（字段路由），追加 `task_id`
   - concat + shuffle train；val 保持按任务分开

2. **模型初始化**
   - `AutoAdapterModel.from_pretrained`
   - 加载 7 个 expert head（`model.load_head`），全部冻结
   - `model.add_adapter("mtl", config=adapter_config)`
   - `model.train_adapter("mtl")`：只解冻 adapter

3. **DataCollator 包装**
   - 自定义 collator，处理 `task_id` 字段透传

4. **MTLTrainer 实现**
   - 继承 `AdapterTrainer`，覆写 `compute_loss`

5. **EpochEndCallback 实现**
   - epoch 结束时推理 7 个 val 集，记录宏平均

6. **训练与 checkpoint 选择**
   - `trainer.train()` 跑完后，callback 自动加载最优 epoch

7. **保存与 config 输出**
   - `model.save_adapter(adapter_dir, "mtl", with_head=False)`
   - 写 `config.json`（超参）和 `metrics.json`（各 epoch 指标）

---

## 7. 验收标准

- [ ] 脚本可正常运行，adapter 保存至 `outputs/mtl/<exp_id>/adapter/`
- [ ] `metrics.json` 包含各任务 val 主指标（每个 epoch）及各 epoch 宏平均
- [ ] `evaluate__05.py` 对 7 个任务评估全部通过，无报错
- [ ] 选出的 checkpoint 确实是 val 宏平均最高的 epoch（可从 metrics.json 核查）
