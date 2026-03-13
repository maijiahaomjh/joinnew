"""

JoinABLe Joint Axis Prediction Network

"""


import os
import sys
import json
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torchmetrics
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

try:
    from pytorch_lightning.strategies import DDPStrategy
except ImportError:
    DDPStrategy = None

from utils import metrics
from utils import util
from datasets.joint_graph_dataset import JointGraphDataset
from args import args_train
from models.joinable import JoinABLe


def load_pretrained_encoder(model, checkpoint_file):
    """Load encoder weights from either a masked-pretraining or supervised checkpoint."""
    checkpoint = torch.load(checkpoint_file, map_location=torch.device("cpu"))
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    encoder_prefixes = ("pre_face.", "pre_edge.", "mpn.")
    filtered_state_dict = {}
    for key, value in state_dict.items():
        candidate_key = key
        while candidate_key.startswith("model."):
            candidate_key = candidate_key[len("model."):]
        if candidate_key.startswith(encoder_prefixes):
            filtered_state_dict[candidate_key] = value
    if len(filtered_state_dict) == 0:
        raise ValueError(f"No JoinABLe encoder weights found in checkpoint: {checkpoint_file}")
    missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)
    print(f"Loaded pretrained encoder from: {checkpoint_file}")
    if len(missing_keys) > 0:
        print("Missing keys after encoder init:", missing_keys)
    if len(unexpected_keys) > 0:
        print("Unexpected keys after encoder init:", unexpected_keys)


class JointPrediction(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        self.model = JoinABLe(
            args.hidden,
            args.input_features,
            dropout=args.dropout,
            mpn=args.mpn,
            batch_norm=args.batch_norm,
            reduction=args.reduction,
            post_net=args.post_net,
            pre_net=args.pre_net
        )
        if args.pretrained_encoder_checkpoint:
            load_pretrained_encoder(self.model, args.pretrained_encoder_checkpoint)
        self.save_hyperparameters()
        self.args = args
        self.eval_split = "test"
        self.test_outputs = []
        self.test_iou = torchmetrics.classification.BinaryJaccardIndex(
            threshold=args.threshold,
        )
        self.test_accuracy = torchmetrics.classification.BinaryAccuracy(
            threshold=args.threshold,
        )

    def on_test_epoch_start(self):
        self.test_outputs = []

    def _get_test_dataset(self):
        dataloaders = getattr(self.trainer, "test_dataloaders", None)
        if dataloaders is None:
            return None
        if isinstance(dataloaders, (list, tuple)):
            if len(dataloaders) == 0:
                return None
            return dataloaders[0].dataset
        return dataloaders.dataset

    def training_step(self, batch, batch_idx):
        g1, g2, jg = batch
        jg.edge_attr = jg.edge_attr.long()
        x = self.model(g1, g2, jg)
        loss = self.model.compute_loss(self.args, x, jg)
        # Log the run at every epoch, although this gets reduced via mean to a float
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=False, logger=True)
        return loss

    def validation_step(self, batch, batch_idx):
        g1, g2, jg = batch
        jg.edge_attr = jg.edge_attr.long()
        x = self.model(g1, g2, jg)
        loss = self.model.compute_loss(self.args, x, jg)
        top_1 = self.model.precision_at_top_k(x, jg.edge_attr, g1.num_nodes, g2.num_nodes, k=1)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log("val_top_1", top_1, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return {"loss": loss, "top_1": top_1}

    def test_step(self, batch, batch_idx):
        # Get the split we are using from the dataset
        split = self.eval_split
        test_dataset = self._get_test_dataset()
        # Inference
        g1, g2, jg = batch
        jg.edge_attr = jg.edge_attr.long()
        x = self.model(g1, g2, jg)
        loss = self.model.compute_loss(self.args, x, jg)
        # Get the probabilities and calculate metrics
        prob = torch.sigmoid(x).flatten()
        target = jg.edge_attr.long().flatten()
        self.test_iou.update(prob, target)
        self.test_accuracy.update(prob, target)
        # Calculate the precision at k with a default sequence of k
        top_k = self.model.precision_at_top_k(x, jg.edge_attr, g1.num_nodes, g2.num_nodes)
        top_1 = top_k[0]
        self.log(f"eval_{split}_loss", loss, on_step=False, on_epoch=True, logger=True)
        self.log(f"eval_{split}_top_1", top_1, on_step=False, on_epoch=True, logger=True)
        # Log evaluation based on if there are holes or not
        # Batch size 1 and no shuffle lets us use the batch index
        has_holes = test_dataset.has_holes[batch_idx] if test_dataset is not None else False
        top_1_holes = None
        top_1_no_holes = None
        if has_holes:
            self.log(f"eval_{split}_top_1_holes", top_1, on_step=False, on_epoch=True, logger=True)
            top_1_holes = top_1
        else:
            self.log(f"eval_{split}_top_1_no_holes", top_1, on_step=False, on_epoch=True, logger=True)
            top_1_no_holes = top_1
        output = {
            "loss": loss,
            "top_k": top_k,
            "top_1_holes": top_1_holes,
            "top_1_no_holes": top_1_no_holes
        }
        self.test_outputs.append(output)
        return output

    def on_test_epoch_end(self):
        # Get the split we are using from the dataset
        split = self.eval_split
        test_iou = self.test_iou.compute()
        test_accuracy = self.test_accuracy.compute()
        self.log(f"eval_{split}_iou", test_iou)
        self.log(f"eval_{split}_accuracy", test_accuracy)
        outs = self.test_outputs
        all_top_k = np.stack([x["top_k"] for x in outs])
        all_top_1_holes = np.array([x["top_1_holes"] for x in outs if x["top_1_holes"] is not None])
        all_top_1_no_holes = np.array([x["top_1_no_holes"] for x in outs if x["top_1_no_holes"] is not None])
        # All samples should be either holes or no holes, so check the counts add up to the total
        assert len(all_top_1_holes) + len(all_top_1_no_holes) == all_top_k.shape[0]
        if len(all_top_1_holes) > 0:
            top_1_holes = all_top_1_holes.mean()
        else:
            top_1_holes = "--"
        if len(all_top_1_no_holes) > 0:
            top_1_no_holes = all_top_1_no_holes.mean()
        else:
            top_1_no_holes = "--"

        k_seq = metrics.get_k_sequence()
        top_k = metrics.calculate_precision_at_k_from_sequence(all_top_k, use_percent=False)
        top_k_results = ""
        for k, result in zip(k_seq, top_k):
            top_k_results += f"{k} {result:.4f}%\n"
        self.print(f"Eval top-k results on {split} set:\n{top_k_results[:-2]}")
        for logger in getattr(self, "loggers", []):
            if isinstance(logger, pl.loggers.CometLogger):
                logger.experiment.log_curve(
                    f"eval_{split}_top_k",
                    x=k_seq,
                    y=top_k.tolist(),
                    overwrite=True
                )
        return {
            "iou": test_iou,
            "accuracy": test_accuracy,
            "top_1": top_k[0],
            "top_1_holes": top_1_holes,
            "top_1_no_holes": top_1_no_holes
        }

    def forward(self, batch):
        # Used for inference
        g1, g2, jg = batch
        jg.edge_attr = jg.edge_attr.long()
        return self.model(g1, g2, jg)

    def configure_optimizers(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.args.lr)
        scheduler = ReduceLROnPlateau(optimizer, "min")
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }


def load_dataset(args, split="train", random_rotate=False, label_scheme="Joint", max_node_count=0):
    return JointGraphDataset(
        root_dir=args.dataset,
        split=split,
        center_and_scale=True,
        random_rotate=random_rotate,
        delete_cache=args.delete_cache,
        limit=args.limit,
        threads=args.threads,
        label_scheme=label_scheme,
        max_node_count=max_node_count,
        input_features=args.input_features
    )


def get_trainer(args, loggers, callbacks=None, resume_checkpoint=None, mode="train"):
    """Get the PyTorch Lightning Trainer"""
    log_every_n_steps = 100
    if mode == "train":
        # Distributed training
        if torch.cuda.device_count() > 1 and args.accelerator != "None":
            if args.accelerator == "ddp":
                strategy = DDPStrategy(find_unused_parameters=False) if DDPStrategy is not None else "ddp"
            else:
                strategy = args.accelerator
            trainer = Trainer(
                callbacks=callbacks,
                devices=args.gpus,
                accelerator="gpu",
                logger=loggers,
                max_epochs=args.epochs,
                sync_batchnorm=args.batch_norm,
                strategy=strategy,
                log_every_n_steps=log_every_n_steps,
                enable_progress_bar=True,
            )
        # Single GPU training
        else:
            trainer_kwargs = {
                "callbacks": callbacks,
                "logger": loggers,
                "max_epochs": args.epochs,
                "log_every_n_steps": log_every_n_steps,
                "enable_progress_bar": True,
            }
            if torch.cuda.is_available() and args.gpus is not None and args.gpus > 0:
                trainer_kwargs["accelerator"] = "gpu"
                trainer_kwargs["devices"] = min(args.gpus, torch.cuda.device_count())
            trainer = Trainer(
                **trainer_kwargs
            )
        if resume_checkpoint is not None and trainer.global_rank == 0:
            print("Resuming existing checkpoint from:", resume_checkpoint)
    elif mode == "evaluation":
        trainer = Trainer(
            logger=loggers,
            log_every_n_steps=log_every_n_steps,
            enable_progress_bar=True,
            accelerator="cpu",
            devices=1,
        )
    return trainer


def train_once(args, exp_name_dir, loggers, train_dataset, val_dataset, resume_checkpoint=None):
    """Train once for multiple run training"""
    pl.seed_everything(args.seed)
    model = JointPrediction(args)
    # Save in the main experiment directory
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        dirpath=exp_name_dir,
        filename="best",
        save_last=True,
    )
    checkpoint_callback.CHECKPOINT_NAME_LAST = "last"
    callbacks = [checkpoint_callback]

    trainer = get_trainer(
        args,
        loggers,
        callbacks=callbacks,
        resume_checkpoint=resume_checkpoint,
        mode="train"
    )
    train_loader = train_dataset.get_train_dataloader(
        max_nodes_per_batch=args.max_nodes_per_batch,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )
    val_loader = val_dataset.get_test_dataloader(batch_size=1, num_workers=args.num_workers)
    trainer.fit(model, train_loader, val_loader, ckpt_path=resume_checkpoint)
    if trainer.global_rank == 0:
        print("--------------------------------------------------------------------------------")
        print("TRAINING RESULTS")
        for key, val in trainer.logged_metrics.items():
            print(f"{key}: {val}")
        print("--------------------------------------------------------------------------------")
    return trainer.global_rank


def evaluate_once(args, exp_name_dir, loggers, split):
    """Evaluate once after a multiple run training"""
    pl.seed_everything(args.seed)
    # Load the model again as if sync_batchnorm is on it gets modified
    checkpoint_file = exp_name_dir / f"{args.checkpoint}.ckpt"
    model = JointPrediction.load_from_checkpoint(
        checkpoint_file,
        map_location=torch.device("cpu")
    )
    model.eval_split = split
    print(f"Evaluating checkpoint {checkpoint_file} on {split} split")
    trainer = get_trainer(args, loggers, mode="evaluation")
    test_dataset = load_dataset(args, split=split, label_scheme=args.test_label_scheme, max_node_count=0)
    test_loader = test_dataset.get_test_dataloader(batch_size=1, num_workers=args.num_workers)
    trainer.test(model, test_loader)


def main(args):
    """Main entry point for our training script"""
    exp_dir = Path(args.exp_dir)
    exp_name_dir = exp_dir / args.exp_name
    if not exp_name_dir.exists():
        exp_name_dir.mkdir(parents=True)
    if not exp_name_dir.exists():
        exp_name_dir.mkdir(parents=True)

    # We save the logs to the experiment directory
    loggers = util.get_loggers(exp_name_dir)

    # TRAINING
    trainer_global_rank = None
    if args.traintest == "train" or args.traintest == "traintest":
        train_dataset = load_dataset(
            args, split="train",
            random_rotate=args.random_rotate,
            label_scheme=args.train_label_scheme,
            max_node_count=args.max_node_count
        )
        val_dataset = load_dataset(
            args,
            split="val",
            label_scheme=args.test_label_scheme,
            max_node_count=args.max_node_count
        )
        trainer_global_rank = train_once(
            args,
            exp_name_dir,
            loggers,
            train_dataset,
            val_dataset
        )

    # EVALUATION
    # Evaluate on a single CPU to handle very large graphs
    if args.traintest == "test" or args.traintest == "traintest":
        if trainer_global_rank is not None:
            # If we are doing distributed training
            # we need to destroy the process group and intialize a cpu based trainer
            # https://github.com/PyTorchLightning/pytorch-lightning/issues/8375#issuecomment-878739663
            if torch.cuda.device_count() > 1 and args.accelerator == "ddp":
                torch.distributed.destroy_process_group()

        if trainer_global_rank is None or trainer_global_rank == 0:
            evaluate_once(args, exp_name_dir, loggers, args.test_split)


if __name__ == "__main__":
    args = args_train.get_args()
    main(args)
