# Masked B-Rep Pretraining

This project copy adds a first innovation point before few-shot work:

- masked self-supervised pretraining over JoinABLe's B-Rep graphs
- encoder transfer into the original joint-axis prediction task

## Why this direction

The design follows a conservative combination of recent ideas:

- graph masking and reconstruction from `GraphMAE`
- CAD/B-Rep-specific pretraining motivation from `GC-CAD`, `BRepMAE`, and `Brep2Shape`

Relevant papers:

- GraphMAE: [https://arxiv.org/abs/2205.10803](https://arxiv.org/abs/2205.10803)
- GC-CAD: [https://arxiv.org/abs/2406.08863](https://arxiv.org/abs/2406.08863)
- BRepMAE: [https://arxiv.org/abs/2602.22701](https://arxiv.org/abs/2602.22701)
- Brep2Shape: [https://arxiv.org/abs/2602.07429](https://arxiv.org/abs/2602.07429)

## What is masked

For each body graph, face and edge nodes are masked independently.

Masked nodes have their input features zeroed before entering the original
JoinABLe encoder. The decoder then reconstructs only the masked nodes:

- entity type
- convexity
- face/edge reversed flags
- area / length
- dihedral angle
- radius when available
- per-node point centroid derived from the stored UV/grid samples

## Why this is a good first step

- It strengthens the encoder without redefining the downstream task.
- It keeps the original JoinABLe supervision and search pipeline intact.
- It gives a natural initialization for later few-shot adapters/prototypes.

## Workflow

1. Pretrain the encoder:

```bash
python pretrain.py --dataset path/to/dataset --exp_name masked_pretrain
```

2. Fine-tune JoinABLe using the same `input_features` configuration:

```bash
python train.py --dataset path/to/dataset --exp_name finetune_from_pretrain --pretrained_encoder_checkpoint results_pretrain/masked_pretrain/last.ckpt --input_features points,normals,tangents,trimming_mask,entity_types,area,length,face_reversed,edge_reversed,convexity,dihedral_angle,radius
```

## Expected impact

- faster supervised convergence
- stronger top-k axis prediction under limited labels
- better transfer to later few-shot joint prediction experiments
