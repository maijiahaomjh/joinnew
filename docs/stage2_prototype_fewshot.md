# Stage 2: Prototype-Conditioned Few-Shot Joint Scoring

## Overview

Stage 2 builds on the Stage 1 masked-pretraining version and adds a
support-conditioned scoring head for the original joint-axis ranking task.

The current Stage 2 design is query-aware. The main idea is:

1. keep the original JoinABLe backbone
2. retrieve support candidates from all same-`joint_type` samples
3. summarize the query with a local joint-interface descriptor built from top base-model candidate pairs
4. retrieve the most similar support interfaces instead of comparing whole-graph summaries
5. build a similarity-weighted prototype from support positive pair embeddings
6. use a query-conditioned gate to decide how much prototype evidence to trust
7. fuse prototype similarity with the original JoinABLe logit

This keeps the task aligned with JoinABLe, but makes the scorer few-shot aware.

## New Files

- `datasets/fewshot_joint_dataset.py`
  - wraps `JointGraphDataset` into support/query episodes
  - can either sample a local candidate pool or expose all same-`joint_type` supports for global retrieval

- `models/proto_joinable.py`
  - keeps the original `JoinABLe` backbone
  - adds a learned pair projection head
  - builds local query-interface summaries from top query candidate pairs
  - builds a similarity-weighted prototype from the retrieved support positives
  - learns a query-conditioned gate for adaptive prototype fusion
  - fuses `base_logit + prototype_similarity`

- `args/args_fewshot.py`
  - Stage 2 training arguments

- `train_fewshot.py`
  - Stage 2 training / validation / test entrypoint
  - builds an epoch-wise support interface cache for global top-k retrieval
  - saves `best.ckpt`, `last.ckpt`, CSV metrics, and JSON summaries

## Main Training Signal

The Stage 2 objective combines:

- query fused ranking loss
- auxiliary base-model ranking losses on query + support samples
- prototype metric regularization on the query pair embeddings

This makes the support prototype useful without discarding the original
JoinABLe scoring behavior.

## Initialization Strategy

Recommended initialization:

- `--joinable_checkpoint results/formal_finetune_from_pretrain_gpu_2k/best.ckpt`

Fallback:

- `--pretrained_encoder_checkpoint <stage1_encoder_checkpoint>`

The first option initializes the full JoinABLe scorer from Stage 1.
The second option initializes only the encoder.

## Smoke Test Command

The following command was run successfully in the local environment:

```powershell
python train_fewshot.py `
  --dataset D:\JoinABLeData\j1.0.0\j1.0.0\joint `
  --exp_name smoke_proto_fewshot `
  --epochs 1 `
  --batch_size 1 `
  --threads 1 `
  --num_workers 0 `
  --limit 8 `
  --support_limit 64 `
  --support_shot 1 `
  --max_node_count 300 `
  --traintest traintest `
  --test_split test `
  --support_split_train same `
  --support_split_eval train `
  --joint_types RigidJointType,RevoluteJointType `
  --joinable_checkpoint results/formal_finetune_from_pretrain_gpu_2k/best.ckpt `
  --gpus 0 `
  --accelerator None `
  --input_features points,normals,tangents,trimming_mask,entity_types,area,length,face_reversed,edge_reversed,convexity,dihedral_angle,radius
```

Generated artifacts:

- `results_fewshot/smoke_proto_fewshot/best.ckpt`
- `results_fewshot/smoke_proto_fewshot/last.ckpt`
- `results_fewshot/smoke_proto_fewshot/log/metrics.csv`
- `results_fewshot/smoke_proto_fewshot/test_metrics.json`

## Notes for Formal Experiments

- keep `batch_size=1`
- use `support_split_eval=train` for stable evaluation
- start from the Stage 1 best checkpoint
- use `--support_retrieval_mode global_topk` to retrieve from all same-type supports
- in `local_pool` mode, set `support_candidate_pool_size > support_shot` to enable actual retrieval
- use a larger `limit` or full split for real comparison
- for later papers, add explicit `base / novel` class splits on `joint_type`
