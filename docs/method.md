# DiAM: 方法详述

本文档遵循 `docs/notations.md` 中的记号约定。

---

## 1. 方法概述

**DiAM（Distillation for Adapter Merge）** 是一种面向数据资源稀缺场景的适配器合并方法。其核心目标是在 merge / distill 阶段每个任务仅有少量标注样本时，将多个 expert adapter 的知识有效迁移到单一 student adapter 中。

相较于 v1 版本中采用的 `DARE-TIES` 初始化，v2 将学生初始化更新为 **MDRE-Merging（Magnitude-based Drop, Rescale, Elect Sign & Merge）**。这一改动的动机是：在当前 BERT + Adapter Tuning 设定下，随机丢弃（DARE）与幅值修剪（TIES Trim）叠加时可能存在功能重叠甚至冲突，因此改用**幅值感知的随机丢弃**替代"随机 Drop + 硬阈值 Trim"的组合，同时保留 TIES 中最关键的 **Elect Sign + Merge** 机制。

### 1.1 整体流程

$$
\underbrace{\{A^{(1)}, A^{(2)}, \ldots, A^{(M)}\}}_{\text{专家 Adapters}}
\xrightarrow{\text{MDRE-Merging 初始化}}
A_S^{(0)}
\xrightarrow{\text{基于置信度的多教师蒸馏}}
\underbrace{A_S}_{\text{学生 Adapter}}
$$

---

## 2. 学生 Adapter 的初始化

### 2.1 动机

在数据资源稀缺场景下，高质量的参数初始化对于知识迁移至关重要。随机初始化的学生 Adapter 在 few-shot 条件下容易陷入冷启动问题，导致：

- **训练早期不稳定**：学生与教师表征差距大，蒸馏目标难以有效对齐
- **收敛缓慢**：有限样本不足以支撑从头学习多任务共享表示
- **参数冲突难以直接缓解**：多个 expert adapter 的更新方向可能彼此冲突，简单平均通常会带来明显性能退化

v1 中采用 `DARE-TIES` 初始化，但实验表明：在小参数量 adapter 场景中，强随机丢弃与后续幅值修剪可能存在冗余甚至冲突。因此，v2 改用 **MDRE-Merging**，通过"幅值越大越不容易被丢弃"的概率设计，在保留重要参数的同时引入随机性与稀疏化效果。归一化粒度采用 row-wise（每行独立归一化），使 adapter 内所有浮点参数（包括 bias）统一走同一套 MDRE 流程。

### 2.2 MDRE-Merging

给定 $M$ 个 expert adapter，第 $m$ 个 adapter 的某个浮点参数张量按 row-wise 结构写作 $\Delta^{(m)} = [\Delta_{r,c}^{(m)}]$，其中 $r$ 为行索引，$c$ 为行内位置索引。对于 1D 参数（如 bias），每个元素视为单元素行。

MDRE-Merging 包含四步：

1. **Magnitude-based Drop**
2. **Rescale**
3. **Elect Sign**
4. **Merge**

---

### 2.3 Step 1: Magnitude-based Drop

核心思想：**变化幅度越大的参数位置，应具有越低的丢弃概率；变化幅度越小的参数位置，应具有越高的丢弃概率。**

#### 2.3.1 Row-wise 幅值归一化

我们对 adapter 中所有浮点参数执行幅值归一化，归一化的基本单位为**行**：对二维权重矩阵，每行独立计算其幅值范围；对一维参数，每个元素视为单元素行。

**为什么选择 row-wise 而非 matrix-wise？**
若以整个矩阵为单位计算最大最小值，则不同行之间的绝对幅值差异会主导归一化结果——幅值整体偏大的行中所有元素都被映射到 $\rho \approx +1$，幅值整体偏小的行中所有元素都被映射到 $\rho \approx -1$，行内各元素之间的相对大小信息反而被淹没。Row-wise 归一化将各行的幅值分布独立对齐到 $[-1, 1]$，在每行内部保留相对重要性排序，使幅值感知机制更加精细。此外，1D 参数的单元素行必然满足 $a_{\max}^{(m,r)} = a_{\min}^{(m,r)}$，对应 $\rho_{r,c}^{(m)} = 0$，丢弃概率退化为基础值 $p_0$（均匀随机丢弃），无需特殊处理。

具体地，对第 $m$ 个专家第 $r$ 行，记其最大和最小幅值为：

$$
a_{\max}^{(m,r)} = \max_c\, \text{abs}\!\left(\Delta_{r,c}^{(m)}\right), \qquad
a_{\min}^{(m,r)} = \min_c\, \text{abs}\!\left(\Delta_{r,c}^{(m)}\right)
$$

若 $a_{\max}^{(m,r)} = a_{\min}^{(m,r)}$（行内所有元素幅值相同），则令：

$$
\rho_{r,c}^{(m)} = 0
$$

否则，将行内幅值线性映射到 $[-1, 1]$：

$$
\rho_{r,c}^{(m)} = 2 \cdot \frac{\text{abs}(\Delta_{r,c}^{(m)}) - a_{\min}^{(m,r)}}{a_{\max}^{(m,r)} - a_{\min}^{(m,r)}} - 1
$$

其中：
- $\rho_{r,c}^{(m)} = -1$ 表示该行内幅值最小的位置
- $\rho_{r,c}^{(m)} = +1$ 表示该行内幅值最大的位置

#### 2.3.2 幅值相关的丢弃概率

基于归一化后的幅值得分 $\rho_{r,c}^{(m)}$，定义位置相关的丢弃概率：

$$
p_{r,c}^{(m)} = \mathrm{clamp}\!\left(p_0 - \varepsilon\,\rho_{r,c}^{(m)},\ 0,\ 1 - 10^{-6}\right)
$$

其中：
- $p_0$ 是基础丢弃概率
- $\varepsilon$ 控制高/低幅值位置之间的丢弃概率差异
- 超参数约束：$p_0 - \varepsilon \geq 0$，$p_0 + \varepsilon < 1$
- 上限取 $1 - 10^{-6}$ 而非 $1$，避免 Rescale 步骤除零

于是：
- 当 $\rho_{r,c}^{(m)} = +1$（行内高幅值）时，$p_{r,c}^{(m)} \approx p_0 - \varepsilon$，丢弃概率最低
- 当 $\rho_{r,c}^{(m)} = -1$（行内低幅值）时，$p_{r,c}^{(m)} \approx p_0 + \varepsilon$，丢弃概率最高

#### 2.3.3 随机丢弃

在得到位置相关概率后，对每个参数位置独立采样：

$$
z_{r,c}^{(m)} \sim \mathrm{Bernoulli}\!\left(1 - p_{r,c}^{(m)}\right)
$$

其中 $z_{r,c}^{(m)} = 1$ 表示保留，$z_{r,c}^{(m)} = 0$ 表示丢弃。于是得到丢弃后的参数：

$$
\bar{\Delta}_{r,c}^{(m)} = z_{r,c}^{(m)} \cdot \Delta_{r,c}^{(m)}
$$

---

### 2.4 Step 2: Rescale

为了补偿丢弃操作带来的期望幅度变化，对保留下来的参数进行位置相关重缩放：

$$
\tilde{\Delta}_{r,c}^{(m)} = \frac{\bar{\Delta}_{r,c}^{(m)}}{1 - p_{r,c}^{(m)}}
$$

由于不同位置的丢弃概率不同，这里的重缩放因子也是位置相关的。当 $z_{r,c}^{(m)} = 0$（参数被丢弃）时，$\bar{\Delta}_{r,c}^{(m)} = 0$，因此 $\tilde{\Delta}_{r,c}^{(m)} = 0$，被丢弃的参数与被保留的参数自然区分。

---

### 2.5 Step 3: Elect Sign

在对各 expert adapter 完成 MDRE 预处理后，保留 TIES 中的 **Elect Sign** 步骤来解决参数冲突问题。

对参数位置 $(r, c)$，计算所有 expert 在该位置上经过预处理后的参数和的符号：

$$
s_{r,c} = \mathrm{sign}\!\left(\sum_{m=1}^{M} \tilde{\Delta}_{r,c}^{(m)}\right)
$$

**平局处理**：当上式中的和恰好为零时，约定 $s_{r,c} = +1$。

随后，仅保留符号与选举结果一致的参数：

$$
\hat{\Delta}_{r,c}^{(m)} =
\begin{cases}
\tilde{\Delta}_{r,c}^{(m)}, & \mathrm{sign}\!\left(\tilde{\Delta}_{r,c}^{(m)}\right) = s_{r,c} \\
0, & \text{otherwise}
\end{cases}
$$

Elect Sign 的作用是：当多个 expert 对同一参数位置的更新方向存在分歧时，优先保留获得多数支持的方向，从而缓解参数干扰。

---

### 2.6 Step 4: Merge

在完成幅值感知丢弃、重缩放与符号选举后，对所有保留下来的参数做平均聚合：

$$
\mathcal{C}_{r,c} = \left\{m \mid \hat{\Delta}_{r,c}^{(m)} \neq 0\right\}
$$

$$
\Delta_{\mathrm{merge},r,c} =
\begin{cases}
\dfrac{1}{|\mathcal{C}_{r,c}|} \displaystyle\sum_{m \in \mathcal{C}_{r,c}} \hat{\Delta}_{r,c}^{(m)}, & |\mathcal{C}_{r,c}| > 0 \\[8pt]
0, & |\mathcal{C}_{r,c}| = 0
\end{cases}
$$

最终，学生 adapter 的初始化参数为：

$$
A_S^{(0)} = \Delta_{\mathrm{merge}}
$$

---

### 2.7 MDRE-Merging 的直觉总结

MDRE-Merging 可以看作：

- 用 **Magnitude-based Drop + Rescale**（row-wise 幅值感知）替代随机 DARE 与硬阈值 Trim
- 保留 TIES 中最关键的 **Elect Sign + Merge**

其设计目标是：

- 避免强随机丢弃误删重要更新
- 避免硬阈值修剪与随机丢弃叠加时的冗余或冲突
- 在引入稀疏化与随机性的同时，更平滑地保留高价值参数
- 通过 row-wise 归一化，使 adapter 内所有浮点参数（权重矩阵与 bias）走统一的 MDRE 流程

相较于 v1 中的 DARE-TIES，v2 的初始化假设更弱：我们不再假设"强随机丢弃"必然有益，而是让不同位置的保留概率由参数幅值自适应决定。

---

## 3. 样本级动态多教师表征融合策略

### 3.1 多教师融合机制

为了整合多个 expert adapter 的知识，并在 few-shot 合并训练中为 student adapter 提供稳定的教师监督信号，我们设计了一种基于置信度的样本级动态表征融合机制。该策略对每个训练样本分别评估各教师适配器对真实目标输出的置信度，并据此动态调整该样本上的教师权重，再对教师表征进行加权融合。换言之，置信度仅用于教师加权，而真正被蒸馏到学生中的信号是融合后的 hidden representations。

**教师置信度计算**

对来自任务 $\mathcal{T}^{(t)}$ 的样本 $(x, y)$，第 $m$ 个教师适配器的置信度分数定义如下：

分类设定（BERT + Adapter Tuning）：所有教师共享任务头 $C^{(t)}$，

$$
s_m^{(t)}(x, y) = \log p_{\theta + A^{(m)},\, C^{(t)}}(y \mid x)
$$

生成设定（Qwen3 0.6B + LoRA）：使用长度归一化的序列级对数似然，

$$
s_m^{(t)}(x, y) = \frac{1}{|y|} \sum_{\ell=1}^{|y|} \log p_{\theta + A^{(m)}}(y_\ell \mid x, y_{<\ell})
$$

两种定义本质相同，都是对"教师对真实输出有多自信"的刻画。

**自适应权重计算**

$$
w_m^{(t)}(x, y) = \frac{\exp\bigl(s_m^{(t)}(x, y) / \tau\bigr)}{\sum_{m'=1}^{M} \exp\bigl(s_{m'}^{(t)}(x, y) / \tau\bigr)}
$$

其中 $\tau$ 为温度参数：$\tau$ 越小，权重越尖锐；$\tau$ 越大，权重越均匀。

**教师表征融合**

$$
H_{\mathrm{teacher}}^{(t)}(x, y) = \sum_{m=1}^{M} w_m^{(t)}(x, y) \cdot H^{(m)}(x, y)
$$

其中 $H^{(m)}(x, y)$ 表示第 $m$ 个教师在样本 $(x, y)$ 上的 hidden representation：
- 对 BERT + Adapter Tuning，为最后一层包含 `[CLS]` 在内的全部输入 token hidden states
- 对 Qwen3 0.6B + LoRA，为目标输出 token 对应位置、送入 LM head 之前的最后一层 hidden states

### 3.2 离线置信度预计算

为了提升训练效率，我们采用离线置信度预计算策略。在训练开始前，预先计算所有教师对所有训练样本的置信度分数并存储；训练时直接加载每个样本对应的预计算权重，无需实时重新评估所有教师。由于训练数据规模较小（每任务约 $K = 50$ 条样本），这种做法的计算和存储开销都是可接受的，并能显著加速训练过程。

---

## 4. 蒸馏训练

### 4.1 蒸馏损失

对来自任务 $\mathcal{T}^{(t)}$ 的样本 $(x, y)$，蒸馏目标是最小化学生表征与融合教师表征之间的差异：

$$
\mathcal{L}_{\mathrm{KD}}^{(t)}(x, y) =
\frac{1}{|\Omega^{(t)}(x, y)| \cdot d}
\sum_{u \in \Omega^{(t)}(x, y)}
\left\| H_{\mathrm{teacher},u}^{(t)}(x, y) - H_{S,u}(x, y) \right\|_2^2
$$

其中 $\Omega^{(t)}(x, y)$ 为蒸馏位置集合，$u$ 为其中一个位置，$d$ 为 hidden 维度。对 BERT，$\Omega^{(t)}(x, y)$ 对应包含 `[CLS]` 在内的全部输入 token 位置；对 Qwen3，$\Omega^{(t)}(x, y)$ 对应目标输出 token 的全部位置。

除以 $d$ 使 $\mathcal{L}_{\mathrm{KD}}$ 成为无量纲的逐元素均方误差，与 $\mathcal{L}_{\mathrm{SFT}}$（交叉熵，典型量级为 $O(1)$）保持自然的尺度平衡，避免平衡系数 $\lambda$ 主要用于补偿数量级差异。

### 4.2 复合损失函数

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{KD}} + \lambda \cdot \mathcal{L}_{\mathrm{SFT}}
$$

其中：
- $\mathcal{L}_{\mathrm{KD}}$ 为表征蒸馏损失
- $\mathcal{L}_{\mathrm{SFT}}$ 为任务对应的监督损失；对 BERT + Adapter Tuning 为标准分类交叉熵；对 Qwen3 + LoRA 为目标序列上的 SFT 损失
- $\lambda$ 为平衡系数

### 4.3 两阶段训练流程

**阶段一：MDRE-Merging 初始化**

对所有 expert adapter $\{A^{(1)}, \ldots, A^{(M)}\}$ 执行 MDRE-Merging，得到合并后的初始化参数 $\Delta_{\mathrm{merge}}$，用于构造学生适配器 $A_S^{(0)}$。

**阶段二：基于置信度的多教师蒸馏**

以 $A_S^{(0)}$ 为起点，在 few-shot 数据 $\{\mathcal{D}_{\mathrm{few}}^{(t)}\}_{t=1}^{M}$ 上联合优化 $\mathcal{L}_{\mathrm{total}}$，训练学生适配器 $A_S$。
