# 阶段总结：JoinABLe 的 Masked Self-Supervised Pretraining

## 1. 本阶段目标

本阶段完成了 JoinABLe 的第一个创新点：

- `基于 B-Rep 图的 masked self-supervised pretraining`

这个创新点的目标不是直接改写装配搜索算法，而是先把 JoinABLe 的编码器训练得更强，再进入下游 joint-axis 监督训练。  
换句话说，本阶段重点是提升模型的 `几何表征能力`，从而提高后续的 joint candidate 排序质量。

可以把前后流程理解成：

- 原始 JoinABLe：直接从 joint supervision 开始训练
- 本阶段版本：先做 encoder 预训练，再做 joint-axis finetuning

---

## 2. 代码层面的核心改动

### 2.1 新增预训练入口

文件：

- `pretrain.py`

改动内容：

- 新增一个独立的自监督训练脚本。
- 该脚本专门负责 masked node reconstruction，不与原始监督训练流程混在一起。

改动意义：

- 让“预训练”成为一个可单独运行、可单独做实验和 ablation 的阶段。
- 方便后续 few-shot、adapter、prototype head 直接复用。

### 2.2 新增 masked pretraining 模型

文件：

- `models/joinable_pretrain.py`

改动内容：

- 新增 `MaskedPretrainJoinABLe`。
- 分别对 face 节点和 edge 节点独立采样 mask。
- 将被 mask 的节点输入置零，然后要求模型恢复以下属性：
  - `entity_types`
  - `convexity`
  - `face_reversed`
  - `edge_reversed`
  - `area`
  - `length`
  - `dihedral_angle`
  - `radius`
  - `position`

改动意义：

- 这是本阶段的核心创新实现。
- 模型在没有装配标签的情况下，先学习 CAD 几何和拓扑结构。
- 实现方式尽量贴近原始 JoinABLe，便于后面做公平对比。

### 2.3 抽出可复用的 encoder 路径

文件：

- `models/joinable.py`

改动内容：

- 新增显式的 `encode(g1, g2)` 路径。

改动意义：

- 让预训练阶段和监督阶段共用同一套 encoder。
- 减少“预训练模型”和“下游模型”之间的结构不一致。

### 2.4 支持预训练权重初始化下游模型

文件：

- `train.py`
- `args/args_train.py`

改动内容：

- 新增 `--pretrained_encoder_checkpoint`
- 新增 encoder-only 权重加载逻辑

改动意义：

- 使预训练结果可以真正注入到下游 joint prediction 训练中。
- 让这个创新点不仅是“额外实验”，而是完整训练流程的一部分。

---

## 3. 为正式实验补充的工程改动

下面这些不属于“创新点本身”，但它们是跑通正式实验所必须的。

### 3.1 缓存与 `limit` 绑定

文件：

- `datasets/joint_base_dataset.py`

改动内容：

- 缓存文件名改为和 `limit` 绑定，例如 `train.limit_2048.pickle`

改动意义：

- 避免 smoke test 的缓存污染正式实验。
- 让小规模验证和正式对照实验可以稳定共存。

### 3.2 测试阶段强制走 CPU

文件：

- `train.py`

改动内容：

- evaluation 模式显式指定 `accelerator="cpu"`

改动意义：

- 解决测试阶段大图在 GPU 上 OOM 的问题。
- 保证正式 test 可以完整跑完。

### 3.3 搜索阶段鲁棒性修复

文件：

- `search.py`
- `joint/joint_prediction_set.py`
- `joint/joint_environment.py`

改动内容：

- 为 `pysdf` 不可用时增加 fallback
- 为 `igl.fast_winding_number_for_meshes` 不可用时增加 fallback
- 为“某些样本没有有效 axis 候选”增加兜底分支

改动意义：

- 让正式搜索评估不再中途崩掉。
- 保证完整测试集都能参与最终统计。

---

## 4. 本阶段正式实验设置

数据集路径：

- `D:\JoinABLeData\j1.0.0\j1.0.0\joint`

硬件：

- `NVIDIA GeForce RTX 4070 Ti`

本阶段实际使用的数据规模：

- `train = 2048`
- `val = 1916`
- `test = 1926`

训练设置：

- pretraining epoch：`2`
- finetuning epoch：`2`
- batch size：`2`

对照方式：

- baseline：原始 JoinABLe，从零训练
- proposed：先 masked pretraining，再进行 finetuning

搜索设置：

- search method：`identity`
- 使用完整 `1926` 个 test 样本做评估

说明：

- 这是一组 `2k` 级别的正式对照实验，还不是全数据论文终版实验。

---

## 5. 定量结果

### 5.1 Joint-axis prediction 结果

| 指标 | 原始 JoinABLe | + 预训练 | 提升 |
| --- | ---: | ---: | ---: |
| Test Top-1 | 61.02% | 63.86% | +2.84 pp |
| Test Top-1（holes） | 57.52% | 60.03% | +2.51 pp |
| Test Top-1（no holes） | 74.95% | 79.13% | +4.18 pp |

结果解读：

- 第一个创新点显著提升了 joint-axis candidate 的排序质量。
- `no-hole` 子集增益更大，但 `hole` 子集同样有稳定提升。
- 这和预训练的目标一致：先提升表征，再提升候选配对排序。

### 5.2 预训练收敛情况

关键现象：

- `val_loss: 3.3178 -> 3.0217`

结果解读：

- 编码器在逐步学会恢复被 mask 的 CAD 属性。
- 说明预训练阶段本身是有效收敛的，不是“空转”。

### 5.3 搜索阶段结果

预训练版在 `identity search` 下的结果：

- `Top-1 with Search: 1244 / 1926 = 64.59%`
- `Top-1 without Search: 1244 / 1926 = 64.59%`
- `Average CD = 0.0762`
- `Median CD = 0.0433`
- `Average Hit CD = 0.0653`

结果解读：

- 因为这里用的是 `identity search`，不会重新选择 axis，所以 `with Search` 和 `without Search` 一致是正常的。
- `Average Hit CD < Average CD` 说明一旦 axis 选对，最终装配位姿会明显更接近 GT。
- 这说明当前系统的主要瓶颈仍然是 `axis prediction`，而不是 identity pose 本身。

---

## 6. 可视化结果

### 6.1 与原始 JoinABLe 的下游效果对比

![Stage 1 top-1 improvement](images/stage1_top1_improvement.png)

这张图说明：

- 预训练版在所有 Top-1 视角上都优于 scratch baseline。
- 提升不是只出现在某一个子集上。

### 6.2 预训练阶段的收敛情况

![Stage 1 pretraining convergence](images/stage1_pretrain_convergence.png)

这张图说明：

- 总的 validation reconstruction loss 在下降。
- `entity_types` 和 `radius` 等代表性子任务也在变好。

---

## 7. 当前这些指标应该怎么解读

对于这个项目，不是所有指标都同等重要。

### 最重要的指标

- `eval_test_top_1`
- `search axis hit`
- `CD`

它们直接回答两个问题：

- 模型能不能把正确的 joint-defining entity pair 排到前面
- 在选定 axis 后，最终装配位姿是否接近 GT

### 次重要指标

- `train_loss`
- `val_loss`
- `eval_test_loss`

这些指标对训练过程监控很有用，但它们不一定和最终 Top-1 完全同步。

### 参考价值较弱的指标

- `eval_test_accuracy`
- `eval_test_iou`

原因是：

- JoinABLe 的本质任务是 `候选实体对排序`
- 不是对整张稠密配对矩阵做阈值分割

所以这些二值化指标可能看起来很低，但不代表模型真的“不准”。

---

## 8. 这个创新点目前起到的作用

从实验结果来看，这个创新点的作用主要有三点：

- 提前提升 encoder 的 CAD 几何与拓扑理解能力
- 提高 joint-axis 候选排序质量
- 为后续 few-shot 阶段提供更强的 backbone

它已经证明有效的地方：

- 在正式 `2k` 对照实验里提升了 Top-1
- 对 hole 和 no-hole 两类样本都有帮助
- 可以无缝接回原始 JoinABLe 训练流程

它目前还没有做的事情：

- 还没有改写搜索算法
- 还没有引入真正的 few-shot adaptation
- 还没有验证 full-data 最终规模结果

---

## 9. 下一阶段建议

1. 将同样协议扩展到更大规模或全数据实验。
2. 在预训练 backbone 之上引入 few-shot protocol。
3. 在下游 joint scoring 端加入 prototype-based few-shot head。
4. 在 improved axis prediction 基础上加入更强的 pose refinement。

---

## 10. 结果与代码产物路径

核心代码：

- `pretrain.py`
- `models/joinable_pretrain.py`
- `models/joinable.py`
- `train.py`

关键日志：

- `results_pretrain/formal_masked_pretrain_gpu_2k/log/version_0/metrics.csv`
- `results/formal_finetune_from_pretrain_gpu_2k/log/version_1/metrics.csv`
- `results/formal_finetune_scratch_gpu_2k/log/version_1/metrics.csv`
- `formal_identity_search.log`

