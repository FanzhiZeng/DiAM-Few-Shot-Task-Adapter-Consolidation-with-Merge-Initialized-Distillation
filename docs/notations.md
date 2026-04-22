# DiAM 数学记号表

本文档统一 DiAM 相关文档中的数学记号。后续 `docs/method.md` 与代码注释应遵循本文件。

---

## 1. 记号设计原则

1. 任务与专家适配器一一对应，统一使用单一索引 $m$，不再引入独立的任务索引 $t$。
2. 参数张量内部的坐标只使用局部索引（行 $r$、行内位置 $c$），不与专家编号混用。
3. 标量绝对值统一写 $\text{abs}(\cdot)$，集合元素个数写 $|\cdot|$，两者不再共用同一符号。
4. 超参数、规模参数、对象索引、张量坐标分层定义，可在本文中直接查到。
5. 若某个设计选择尚未最终确定，本文先给出可复用的抽象记号，方法文档中再明确实例化方式。

---

## 2. 核心索引约定

| 记号 | 含义 | 备注 |
|------|------|------|
| $m \in \{1,\ldots,M\}$ | 专家/教师适配器索引 | `expert / teacher index` |
| $t \in \{1,\ldots,M\}$ | 样本所属任务索引 | 仅在蒸馏阶段需要区分"当前样本的任务"与"某个教师"时使用；在 MDRE 初始化部分不出现 |
| $n \in \{1,\ldots,N_t\}$ | 任务 $\mathcal{T}^{(t)}$ 内的样本索引 | 与 `sample_idx` 对应 |
| $r$ | 参数张量中的行索引 | `row index` |
| $c$ | 参数张量中的列索引或行内位置索引 | `column / within-row index` |
| $u$ | 蒸馏位置索引 | 用于 token 位置集合 $\Omega$ |
| $d$ | hidden dimension | 表征维度 |

---

## 3. 规模参数与超参数

| 记号 | 含义 | 备注 |
|------|------|------|
| $M$ | 专家适配器总数，同时也是任务总数 | 当前实验设定下两者相等，即 $m$ 与 $t$ 共享同一范围 $\{1,\ldots,M\}$ |
| $N_t$ | 任务 $\mathcal{T}^{(t)}$ 的样本数 | 讨论 few-shot 训练集时常有 $N_t = K$ |
| $K$ | 每个任务用于 merge/distill 的 few-shot 样本数 | 如 $K = 50$ |
| $p_0$ | MDRE 的基础丢弃概率 | 需满足 $p_0 - \varepsilon \geq 0$，$p_0 + \varepsilon < 1$ |
| $\varepsilon$ | MDRE 的幅值敏感系数 | 控制高/低幅值位置之间的丢弃概率差异 |
| $\tau$ | 教师权重 softmax 温度 | 控制权重尖锐程度 |
| $\lambda$ | 监督损失权重 | 用于平衡 KD 与 SFT |

说明：

- 不使用 $\Delta P$ 表示基础丢弃率，因为 $\Delta$ 在本文中已用于表示参数增量。
- $p_0$ 与 $\varepsilon$ 的约束保证所有位置的丢弃概率严格落在 $[0, 1)$ 内（实现中通过 clamp 处理浮点误差，见第 6.3 节）。

---

## 4. 基本对象记号

| 记号 | 含义 |
|------|------|
| $\mathcal{T}^{(t)}$ | 第 $t$ 个任务 |
| $\mathcal{D}^{(t)}$ | 任务 $\mathcal{T}^{(t)}$ 的完整数据集 |
| $\mathcal{D}_{\mathrm{few}}^{(t)}$ | 任务 $\mathcal{T}^{(t)}$ 在 merge/distill 阶段使用的 few-shot 训练集 |
| $(x_n^{(t)}, y_n^{(t)})$ | 任务 $\mathcal{T}^{(t)}$ 的第 $n$ 个样本 |
| $f_{\theta}$ | 共享 backbone |
| $A^{(m)}$ | 第 $m$ 个专家适配器 |
| $A_S$ | 学生适配器 |
| $A_S^{(0)}$ | 学生适配器的初始化参数 |
| $C^{(t)}$ | 任务 $\mathcal{T}^{(t)}$ 的任务头 |
| $f_{\theta + A^{(m)}}$ | 加载专家适配器 $A^{(m)}$ 后的模型 |
| $f_{\theta + A_S}$ | 加载学生适配器 $A_S$ 后的模型 |

---

## 5. 参数与 MDRE 记号

### 5.1 参数更新的统一写法

设第 $m$ 个专家适配器的某个浮点参数张量为 $\Delta^{(m)}$。若讨论其 row-wise 结构，则把该张量写作

$$
\Delta^{(m)} = \bigl[\Delta_{r,c}^{(m)}\bigr]
$$

其中 $r$ 为行索引，$c$ 为行内位置索引。对于并非天然二维的张量，通过以下"行化"规则映射到 $(r, c)$ 结构：

- 2D 权重矩阵：采用其天然行结构；
- 1D 参数（如 bias）：每个元素视为单元素行，即 $c$ 只取一个值。此时必然有 $a_{\max}^{(m,r)} = a_{\min}^{(m,r)}$，由归一化公式得 $\rho_{r,c}^{(m)} = 0$，丢弃概率退化为基础值 $p_0$（均匀随机丢弃）。

### 5.2 幅值、归一化与丢弃概率

| 记号 | 含义 |
|------|------|
| $a_{r,c}^{(m)} = \text{abs}(\Delta_{r,c}^{(m)})$ | 参数幅值 |
| $a_{\max}^{(m,r)} = \max_c\, a_{r,c}^{(m)}$ | 第 $m$ 个专家第 $r$ 行的最大幅值 |
| $a_{\min}^{(m,r)} = \min_c\, a_{r,c}^{(m)}$ | 第 $m$ 个专家第 $r$ 行的最小幅值 |
| $\rho_{r,c}^{(m)}$ | 行内归一化后的幅值得分，取值 $\in [-1, 1]$ |
| $p_{r,c}^{(m)}$ | 位置相关的丢弃概率 |
| $z_{r,c}^{(m)} \sim \mathrm{Bernoulli}(1 - p_{r,c}^{(m)})$ | 保留掩码，1 表示保留，0 表示丢弃 |
| $\bar{\Delta}_{r,c}^{(m)}$ | Drop 后的参数 |
| $\tilde{\Delta}_{r,c}^{(m)}$ | Rescale 后的参数 |

完整公式：

$$
a_{r,c}^{(m)} = \text{abs}\!\left(\Delta_{r,c}^{(m)}\right)
$$

$$
\rho_{r,c}^{(m)} =
\begin{cases}
2 \cdot \dfrac{a_{r,c}^{(m)} - a_{\min}^{(m,r)}}{a_{\max}^{(m,r)} - a_{\min}^{(m,r)}} - 1, & a_{\max}^{(m,r)} > a_{\min}^{(m,r)},\\[6pt]
0, & a_{\max}^{(m,r)} = a_{\min}^{(m,r)}
\end{cases}
$$

### 5.3 丢弃概率约束与 clamp

$$
p_{r,c}^{(m)} = \mathrm{clamp}\!\left(p_0 - \varepsilon\,\rho_{r,c}^{(m)},\ 0,\ 1 - 10^{-6}\right)
$$

其中超参数需满足：

$$
p_0 - \varepsilon \geq 0, \qquad p_0 + \varepsilon < 1
$$

上限取 $1 - 10^{-6}$ 而非 $1$，是为了避免 $p_{r,c}^{(m)} = 1$ 时 Rescale 步骤出现除零错误。

### 5.4 Drop 与 Rescale

$$
\bar{\Delta}_{r,c}^{(m)} = z_{r,c}^{(m)} \cdot \Delta_{r,c}^{(m)}
$$

$$
\tilde{\Delta}_{r,c}^{(m)} = \frac{\bar{\Delta}_{r,c}^{(m)}}{1 - p_{r,c}^{(m)}}
$$

说明：当 $z_{r,c}^{(m)} = 0$（参数被丢弃）时，$\bar{\Delta}_{r,c}^{(m)} = 0$，因此 $\tilde{\Delta}_{r,c}^{(m)} = 0$，与被保留的参数自然区分。

### 5.5 Elect Sign 与 Merge

| 记号 | 含义 |
|------|------|
| $s_{r,c}$ | 位置 $(r,c)$ 的 elected sign，取值 $\in \{+1, -1\}$ |
| $\hat{\Delta}_{r,c}^{(m)}$ | 经过 sign 过滤后第 $m$ 个专家在位置 $(r,c)$ 上的参数 |
| $\mathcal{C}_{r,c}$ | 位置 $(r,c)$ 上参与最终合并的专家集合 |
| $\Delta_{\mathrm{merge},r,c}$ | 合并后学生初始化在位置 $(r,c)$ 的值 |

完整公式：

$$
s_{r,c} = \mathrm{sign}\!\left(\sum_{m=1}^{M} \tilde{\Delta}_{r,c}^{(m)}\right)
$$

平局处理：当上式中的和为零时，约定 $s_{r,c} = +1$。这是 Elect Sign 步骤的局部规定，不改变 $\mathrm{sign}$ 在其他地方的标准含义（$\mathrm{sign}(0) = 0$）。

$$
\hat{\Delta}_{r,c}^{(m)} =
\begin{cases}
\tilde{\Delta}_{r,c}^{(m)}, & \mathrm{sign}(\tilde{\Delta}_{r,c}^{(m)}) = s_{r,c},\\
0, & \text{otherwise}
\end{cases}
$$

$$
\mathcal{C}_{r,c} = \left\{m \mid \hat{\Delta}_{r,c}^{(m)} \neq 0\right\}
$$

$$
\Delta_{\mathrm{merge},r,c} =
\begin{cases}
\dfrac{1}{|\mathcal{C}_{r,c}|}
\displaystyle\sum_{m \in \mathcal{C}_{r,c}} \hat{\Delta}_{r,c}^{(m)}, & |\mathcal{C}_{r,c}| > 0,\\[8pt]
0, & |\mathcal{C}_{r,c}| = 0
\end{cases}
$$

---

## 6. 蒸馏阶段记号

### 6.1 教师置信度与权重

| 记号 | 含义 |
|------|------|
| $s_m^{(t)}(x,y)$ | 教师 $A^{(m)}$ 对来自任务 $\mathcal{T}^{(t)}$ 的样本 $(x,y)$ 的置信度分数 |
| $w_m^{(t)}(x,y)$ | 样本级教师权重 |

说明：$t$ 表示样本所属任务（决定使用哪个头 $C^{(t)}$），$m$ 表示教师（决定使用哪个 adapter $A^{(m)}$）。两者在当前设定下共享同一范围 $\{1,\ldots,M\}$，但语义不同，不可互换。若上下文已明确当前任务，可省略上标 $(t)$。

分类设定：

$$
s_m^{(t)}(x,y) = \log p_{\theta + A^{(m)},\, C^{(t)}}(y \mid x)
$$

生成设定：

$$
s_m^{(t)}(x,y) = \frac{1}{|y|} \sum_{\ell=1}^{|y|} \log p_{\theta + A^{(m)}}(y_\ell \mid x, y_{<\ell})
$$

权重：

$$
w_m^{(t)}(x,y) =
\frac{\exp\bigl(s_m^{(t)}(x,y)/\tau\bigr)}{\sum_{m'=1}^{M} \exp\bigl(s_{m'}^{(t)}(x,y)/\tau\bigr)}
$$

### 6.2 隐藏表征与蒸馏目标

| 记号 | 含义 |
|------|------|
| $H^{(m)}(x,y)$ | 第 $m$ 个教师在样本 $(x,y)$ 上的 hidden representation |
| $H_{\mathrm{teacher}}^{(t)}(x,y)$ | 来自任务 $\mathcal{T}^{(t)}$ 的样本对应的融合教师表征 |
| $H_S(x,y)$ | 学生表征 |
| $\Omega^{(t)}(x,y)$ | 任务 $\mathcal{T}^{(t)}$ 下的蒸馏位置集合 |

$$
H_{\mathrm{teacher}}^{(t)}(x,y) = \sum_{m=1}^{M} w_m^{(t)}(x,y)\, H^{(m)}(x,y)
$$

需要显式索引 token 位置时，写 $H_{\mathrm{teacher},u}^{(t)}(x,y)$ 和 $H_{S,u}(x,y)$。

---

## 7. 损失函数记号

| 记号 | 含义 |
|------|------|
| $\mathcal{L}_{\mathrm{KD}}$ | 表征蒸馏损失 |
| $\mathcal{L}_{\mathrm{SFT}}$ | 监督损失 |
| $\mathcal{L}_{\mathrm{total}}$ | 总损失 |

$$
\mathcal{L}_{\mathrm{KD}}^{(t)}(x,y) =
\frac{1}{|\Omega^{(t)}(x,y)| \cdot d}
\sum_{u \in \Omega^{(t)}(x,y)}
\left\|
H_{\mathrm{teacher},u}^{(t)}(x,y) - H_{S,u}(x,y)
\right\|_2^2
$$

$$
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{KD}} + \lambda \, \mathcal{L}_{\mathrm{SFT}}
$$

---

## 8. 推荐统一写法

| 用途 | 推荐写法 |
|------|---------|
| 专家/教师索引 | $m$，上标圆括号 $^{(m)}$ |
| 样本所属任务索引 | $t$，上标圆括号 $^{(t)}$；仅在蒸馏阶段需要区分时使用 |
| 样本索引 | $n$ |
| 参数行索引 | $r$ |
| 行内位置 | $c$ |
| 归一化幅值得分 | $\rho$ |
| token / 蒸馏位置 | $u$ |
| 基础丢弃概率 | $p_0$ |
| 标量绝对值 | $\text{abs}(\cdot)$ |
| 集合元素个数 | $|\cdot|$ |

---

## 9. 从旧写法到新写法的映射

| 旧写法 | 问题 | 推荐新写法 |
|--------|------|-----------|
| $A_i$ | 与局部参数索引混淆 | $A^{(m)}$ |
| $\Delta_{i,j}$ | $i$ 不清楚是 expert 还是 row | $\Delta_{r,c}^{(m)}$ |
| $a_{i,j}$ | 同上 | $a_{r,c}^{(m)}$ |
| $r_{i,j}$ | `r` 既像 row 又被用作 score | $\rho_{r,c}^{(m)}$ |
| $\|\Delta\|$ 表示绝对值 | 与向量范数混淆 | $\text{abs}(\Delta)$ |
| $\Delta P$ | 易与参数增量 $\Delta^{(m)}$ 混淆 | $p_0$ |
| $s_i(x,y)$，$w_i(x,y)$，$H_i(x,y)$ | 索引含义不明 | $s_m(x,y)$，$w_m(x,y)$，$H^{(m)}(x,y)$ |

---

## 10. 后续修改文档时的最小要求

在修改 `docs/method.md` 和论文方法部分时，至少满足以下五点：

1. MDRE 初始化部分只使用专家索引 $m$；蒸馏部分同时使用任务索引 $t$（样本所属任务）和 $m$（教师），不可互换。
2. 标量绝对值统一写 $\text{abs}(\cdot)$，集合元素个数写 $|\cdot|$。
3. $\mathrm{sign}$ 保持标准定义（$\mathrm{sign}(0) = 0$）；Elect Sign 步骤中和为零时的平局处理以文字形式单独说明（约定为 $+1$）。
4. 所有核心超参数（$p_0$、$\varepsilon$、$\tau$、$\lambda$）在首次出现前可在第 4 节查到。
5. 若采用 row-wise MDRE，明确说明 1D 参数按"单元素行"处理，并注明其退化为均匀丢弃（$\rho = 0$，$p = p_0$）。
