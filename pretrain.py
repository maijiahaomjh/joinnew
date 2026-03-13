"""

JoinABLe masked self-supervised pretraining entry point.

This script learns a stronger B-Rep encoder before supervised joint prediction.

"""

from pathlib import Path

import pytorch_lightning as pl
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pytorch_lightning.callbacks import ModelCheckpoint

from args import args_pretrain
from datasets.joint_graph_dataset import JointGraphDataset
from models.joinable_pretrain import MaskedPretrainJoinABLe
from train import get_trainer
from utils import util


class JointSelfSupervisedPretraining(pl.LightningModule):
    def __init__(self, args):
        super().__init__()
        self.model = MaskedPretrainJoinABLe(
            args.hidden,
            args.input_features,
            dropout=args.dropout,
            mpn=args.mpn,
            batch_norm=args.batch_norm,
            reduction=args.reduction,
            post_net=args.post_net,
            pre_net=args.pre_net,
            mask_ratio=args.mask_ratio,
            decoder_hidden_dim=args.decoder_hidden,
        )
        self.args = args
        self.save_hyperparameters()

    def _shared_step(self, batch, split):
        g1, g2, _ = batch
        outputs = self.model(g1, g2)
        log_payload = {}
        for key, value in outputs.items():
            if not torch.is_tensor(value):
                continue
            if value.ndim > 0:
                value = value.mean()
            log_payload[f"{split}_{key}"] = value
        self.log_dict(log_payload, on_step=False, on_epoch=True, prog_bar=(split != "train"), logger=True)
        return outputs["loss"]

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")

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


def load_dataset(args, split="train", random_rotate=False):
    return JointGraphDataset(
        root_dir=args.dataset,
        split=split,
        center_and_scale=True,
        random_rotate=random_rotate,
        delete_cache=args.delete_cache,
        limit=args.limit,
        threads=args.threads,
        label_scheme=None,
        max_node_count=args.max_node_count,
        input_features=args.input_features
    )


def train_once(args, exp_name_dir, loggers, train_dataset, val_dataset):
    pl.seed_everything(args.seed)
    model = JointSelfSupervisedPretraining(args)
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        dirpath=exp_name_dir,
        filename="best",
        save_last=True,
    )
    checkpoint_callback.CHECKPOINT_NAME_LAST = "last"
    callbacks = [checkpoint_callback]
    trainer = get_trainer(args, loggers, callbacks=callbacks, mode="train")
    train_loader = train_dataset.get_train_dataloader(
        max_nodes_per_batch=args.max_nodes_per_batch,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )
    val_loader = val_dataset.get_test_dataloader(batch_size=1, num_workers=args.num_workers)
    trainer.fit(model, train_loader, val_loader)
    return trainer.global_rank


def evaluate_once(args, exp_name_dir, loggers, split):
    pl.seed_everything(args.seed)
    checkpoint_file = exp_name_dir / f"{args.checkpoint}.ckpt"
    model = JointSelfSupervisedPretraining.load_from_checkpoint(
        checkpoint_file,
        map_location=torch.device("cpu")
    )
    trainer = get_trainer(args, loggers, mode="evaluation")
    dataset = load_dataset(args, split=split, random_rotate=False)
    loader = dataset.get_test_dataloader(batch_size=1, num_workers=args.num_workers)
    trainer.test(model, loader)


def main(args):
    exp_dir = Path(args.exp_dir)
    exp_name_dir = exp_dir / args.exp_name
    exp_name_dir.mkdir(parents=True, exist_ok=True)
    loggers = util.get_loggers(exp_name_dir)

    trainer_global_rank = None
    if args.traintest in {"train", "traintest"}:
        train_dataset = load_dataset(args, split="train", random_rotate=args.random_rotate)
        val_dataset = load_dataset(args, split="val", random_rotate=False)
        trainer_global_rank = train_once(args, exp_name_dir, loggers, train_dataset, val_dataset)

    if args.traintest in {"test", "traintest"}:
        if trainer_global_rank is None or trainer_global_rank == 0:
            evaluate_once(args, exp_name_dir, loggers, args.test_split)


if __name__ == "__main__":
    main(args_pretrain.get_args())
