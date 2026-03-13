# Stage 1 / Stage 2 方法说明与代码工作流

本文档总结当前两个演进项目的具体方法、代码级工作流、实验执行顺序、关键输入输出，以及当前已经确认并修复的问题。

- Stage 1 项目目录：`JoinABLePretrain`
- Stage 2 项目目录：`JoinABLeStage2FewShotProto`
- 原始基线目录：`JoinABLe`

## 1. 整体任务定义

两个阶段都建立在 JoinABLe 的核心任务之上：

1. 输入两个 CAD 零件的 B-Rep 表达。
2. 将每个零件转成图结构，节点为 `face / edge`，边为拓扑邻接。
3. 枚举两个零件之间的所有候选实体对。
4. 预测哪一个跨零件实体对定义了正确的 `joint axis`。
5. 如果需要最终装配位姿，再把预测到的 axis 输入搜索模块，继续求解 `offset / rotation / flip`。

因此，主任务本质上是：

`candidate pair ranking`

而不是直接回归最终 6D pose。

## 2. Stage 1：B-Rep Masked Self-Supervised Pretraining

### 2.1 目标

Stage 1 的目标是增强 JoinABLe 编码器的底层几何和拓扑表征能力，再把这个更强的编码器迁移到原始 joint ranking 任务中。

### 2.2 核心方法

Stage 1 引入了 `masked self-supervised pretraining`：

1. 对每个 part graph 的节点随机采样 mask。
2. 将被 mask 的节点输入特征清零。
3. 复用原始 JoinABLe 的编码器提取隐向量。
4. 在被 mask 的节点上重建几何与语义属性。

重建目标包括：

- `entity_types`
- `convexity`
- `face_reversed`
- `edge_reversed`
- `area`
- `length`
- `dihedral_angle`
- `radius`
- `position`

### 2.3 关键代码路径

#### 数据加载

- `datasets/joint_base_dataset.py`
  - 负责数据集 split、缓存、`limit` 限制。
  - 如果存在官方 `train_test.json`，优先使用官方划分。
  - 如果设置 `limit`，缓存文件写成 `split.limit_xxx.pickle`，避免小样本缓存污染全量 split。

- `datasets/joint_graph_dataset.py`
  - 将 `joint_set_xxxxx.json` 和对应的 body graph 文件解析成：
    - `graph1`
    - `graph2`
    - `joint_graph`
  - `joint_graph` 是一个跨零件的稠密候选 pair 图。
  - `label_matrix` 会先构造多类标签，再按 `label_scheme` 重映射。

#### 预训练模型

- `models/joinable_pretrain.py`
  - `_build_node_mask()`
    - 独立对 face 和 edge 采样 mask。
  - `_apply_node_mask()`
    - 对被 mask 节点的输入字段置零。
  - `MaskedPretrainJoinABLe`
    - 内部复用了 `models/joinable.py` 中的 `JoinABLe.encode()`。
    - 通过 decoder 仅在 mask 节点上重建属性。

#### 预训练入口

- `pretrain.py`
  - `JointSelfSupervisedPretraining`
    - `training_step / validation_step / test_step` 都走统一 `_shared_step()`。
    - 日志记录 `loss` 和各子任务重建损失。

#### 监督微调入口

- `train.py`
  - `load_pretrained_encoder()`
    - 从 Stage 1 checkpoint 中抽取 encoder 权重。
  - `JointPrediction`
    - 仍然使用原始 `JoinABLe` 排序模型。
  - 默认损失：
    - `mle_loss`
    - `symmetric_loss`

### 2.4 Stage 1 代码工作流

#### 预训练工作流

1. `pretrain.py` 调用 `JointGraphDataset(split=train/val)`。
2. `JointGraphDataset` 构造 `g1 / g2 / jg`，但预训练阶段实际只使用 `g1 / g2`。
3. `MaskedPretrainJoinABLe.forward(g1, g2)`：
   - 采样 `node_mask1 / node_mask2`
   - 生成 `g1_masked / g2_masked`
   - 通过 `JoinABLe.encode()` 得到 `x1 / x2`
   - 用 decoder 输出重建预测
   - 计算各子任务 loss，并加权求和
4. 训练结束后保存 `best.ckpt / last.ckpt`

#### 微调工作流

1. `train.py --pretrained_encoder_checkpoint ...`
2. `JointPrediction.__init__()`
   - 初始化原始 `JoinABLe`
   - 调用 `load_pretrained_encoder()`
3. `training_step()`
   - 输入 `g1 / g2 / jg`
   - `JoinABLe.forward()` 计算所有候选 pair 的 logits
   - `compute_loss()` 计算 ranking loss
4. `validation_step()`
   - 记录 `val_loss`
   - 记录 `val_top_1`
5. `test_step()`
   - 记录 `eval_test_top_1`
   - 记录 `eval_test_top_1_holes`
   - 记录 `eval_test_top_1_no_holes`

### 2.5 Stage 1 主指标解释

- `eval_test_top_1`
  - 分数最高的候选实体对是否命中真值。
  - 这是最重要的主指标。

- `eval_test_top_1_holes`
  - 仅在带孔样本上计算 top-1。

- `eval_test_top_1_no_holes`
  - 仅在不带孔样本上计算 top-1。

- `eval_test_accuracy / eval_test_iou`
  - 这是对整个稠密候选矩阵阈值化后的辅助指标。
  - 不能替代 `top_1` 作为主结论。

### 2.6 Stage 1 搜索工作流

如果继续运行 `search.py`，则流程为：

1. 加载测试集样本与监督模型 checkpoint。
2. 对单个样本得到 top-k axis 候选。
3. 根据候选实体恢复几何轴线。
4. 执行 `identity / random / simplex` 搜索。
5. 输出 `axis_hit / IoU / CD / overlap / contact`。

### 2.7 Stage 1 当前结果口径

当前正式对照实验不是 full-data reproduction，而是统一 `2k` 配置下的方向筛选实验：

- `train = 2048`
- `val = 1916`
- `test = 1926`

在这一口径下：

- 原始 scratch JoinABLe：`top_1 = 61.02%`
- Stage 1 预训练版：`top_1 = 63.86%`

## 3. Stage 2：Prototype-Conditioned Few-Shot Joint Scoring

### 3.1 目标

Stage 2 试图把 support 样本中的几何先验显式引入 query 的 joint pair 排序任务中。

### 3.2 核心方法

Stage 2 不是改数据标签，而是在 Stage 1 backbone 上叠加一个 few-shot 头：

1. 为 query 构建 support 集。
2. 从 support 中提取正样本 pair embedding。
3. 聚合成 prototype。
4. 用 prototype 相似度修正 query 原始 logits。

最终分数是：

`fused_logits = base_logits + prototype_weight * prototype_logits`

### 3.3 关键代码路径

#### Episode 数据集

- `datasets/fewshot_joint_dataset.py`
  - 把原始 joint 样本包装成 episode：
    - `query`
    - `supports`
    - `joint_type`
    - `has_holes`
  - support 默认按 `joint_type` 匹配。
  - 支持：
    - `local_pool`
    - `global_topk`

#### 原型模型

- `models/proto_joinable.py`
  - `ProtoJoinABLe`
    - 内部包含原始 `JoinABLe`
    - 新增 `PairProjectionHead`
    - 新增 `graph_projection`
    - 新增 `query_gate`
    - 新增 `prototype_scale`
  - `query_interface_summary_from_encoded()`
    - 从 query 的 top-k 高分 pair 中提局部 interface 摘要。
  - `build_support_prototype()`
    - 为每个 support 样本计算 prototype
    - 再做 support 选择和加权融合
  - `forward_episode()`
    - 输出 query 的 `base_logits`
    - 输出 support-conditioned 的 `fused logits`

#### Stage 2 训练入口

- `train_fewshot.py`
  - `build_episode_dataset()`
    - 构建 train / val / test episode 数据集
  - `compute_support_summary_cache()`
    - 在 `global_topk` 模式下提前缓存 support summary
  - `select_global_support_indices()`
    - 基于 query interface summary 从全局 support 候选中选出最相似的 top-k
  - `compute_episode_losses()`
    - 计算 Stage 2 的总 loss

### 3.4 Stage 2 代码工作流

1. `train_fewshot.py` 读取 Stage 1 checkpoint，初始化 `ProtoJoinABLe`。
2. 构造 episode 数据集：
   - query 样本来自目标 split
   - support 样本来自 `support_split_train / support_split_eval`
3. 对每个 episode：
   - query 先走 JoinABLe backbone，得到 `base_logits`
   - query 的高分 pair 聚合成 `query_interface_summary`
   - support 提取各自的局部 prototype
   - 根据 query-support 相似度选择 top-k supports
   - 加权融合 support 原型，得到最终 prototype
   - 计算 `prototype_logits`
   - 得到 `fused_logits`
4. 训练时计算：
   - `query_loss`
   - `base_query_loss`
   - `support_loss`
   - `metric_loss`
5. 每个 epoch 记录：
   - `top_1`
   - `base_top_1`
   - `top_1_holes`
   - `top_1_no_holes`
   - `query_gate`
   - `selected_support_count`
   - `selected_support_similarity`
   - `prototype_scale`

### 3.5 Stage 2 损失构成

总损失：

`total_loss = query_loss + aux_loss_weight * (base_query_loss + support_loss) + metric_loss_weight * metric_loss`

其中：

- `query_loss`
  - 对融合后的 logits 应用原始 JoinABLe 排序损失。

- `base_query_loss`
  - 约束 backbone 本身的 query 排序能力。

- `support_loss`
  - 约束 support 样本上的基础排序能力。

- `metric_loss`
  - 拉近 query 正样本 pair 与 prototype 的相似度，并压制难负样本。

### 3.6 Stage 2 指标解释

- `top_1`
  - 使用 support-conditioned 融合分数后的 top-1。

- `base_top_1`
  - 不使用 prototype，仅使用原始 backbone 分数时的 top-1。

- `selected_support_count`
  - 实际被选中参与 prototype 聚合的 support 数量。

- `selected_support_similarity`
  - 选中的 support 与 query 的平均相似度。

### 3.7 Stage 2 当前结果口径

当前最好的正式实验结果来自 `1-shot`：

- `top_1 = 67.08%`
- `base_top_1 = 66.87%`

这说明 support 先验是有帮助的，但当前 `5-shot` 仍然没有稳定超过 `1-shot`，意味着 prototype 构造与融合仍有噪声平均问题。

## 4. Stage 1 与 Stage 2 的关系

两者关系可以概括为：

- Stage 1 解决的是：
  - `how to build a stronger CAD encoder`

- Stage 2 解决的是：
  - `how to inject support-conditioned priors into candidate ranking`

因此，推荐的实际实验顺序是：

1. 先跑 Stage 1 预训练。
2. 再跑 Stage 1 监督微调，得到稳定 backbone。
3. 再用该 backbone 初始化 Stage 2。
4. 最后在 Stage 2 上尝试不同 support 协议。

## 5. 已确认并修复的问题

### 5.1 Stage 2 self-support 泄漏

问题：

- 旧版本在 `same_source_dataset` 下，会先把 query 自己从 support 候选中排除。
- 但如果该 joint type 没有其他 support，又会把整个 joint type 候选重新放回。
- 这会导致 query 可能重新成为自己的 support。

修复：

- 现已去掉这个回退逻辑。
- 当前如果某个 joint type 在 same-source 条件下没有其他 support，该 episode 会被跳过。

### 5.2 Stage 1 搜索汇总计数写错

问题：

- 搜索结果汇总里 `no_search_hit_count` 被错误写成了 `search_hit_count`。

修复：

- 已改为正确写入 `self.no_search_hit_count`。

## 6. 推荐的标准实验执行顺序

### Stage 1

1. 预训练
   - `python pretrain.py --dataset ... --exp_name ...`
2. 微调
   - `python train.py --traintest traintest --pretrained_encoder_checkpoint ...`
3. 可选搜索
   - `python search.py --checkpoint ...`

### Stage 2

1. 加载 Stage 1 checkpoint
   - `python train_fewshot.py --joinable_checkpoint ...`
2. 配置 support 协议
   - `--support_shot`
   - `--support_retrieval_mode`
   - `--support_split_eval`
3. 训练并评估
4. 统一报告：
   - `top_1`
   - `base_top_1`
   - `top_1_holes`
   - `top_1_no_holes`

## 7. 当前最重要的实验解释原则

1. 报告主结论时，以 `top_1` 为主，不用 `accuracy` 代替。
2. 横向比较 Stage 1 与 Stage 2 时，要明确说明：
   - 训练数据规模
   - `max_node_count`
   - support split
   - support shot
3. Stage 2 的 few-shot 结果必须同时报告 `base_top_1`，否则无法判断 prototype 分支到底是在帮忙还是拖后腿。
