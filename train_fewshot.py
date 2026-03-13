"""

Train a prototype-conditioned few-shot joint scorer on top of JoinABLe.

Stage 2 keeps the original joint-axis ranking task, but conditions the query
pair scoring on a small support set of samples with the same joint type.

"""

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from args import args_fewshot
from datasets.fewshot_joint_dataset import FewShotJointDataset
from datasets.joint_graph_dataset import JointGraphDataset
from models.proto_joinable import ProtoJoinABLe, load_joinable_weights


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(args):
    if not torch.cuda.is_available() or args.gpus is None:
        return torch.device("cpu")
    if isinstance(args.gpus, list) and len(args.gpus) > 0:
        return torch.device(f"cuda:{args.gpus[0]}")
    if isinstance(args.gpus, int) and args.gpus > 0:
        return torch.device("cuda:0")
    return torch.device("cpu")


def parse_joint_types(joint_types_arg):
    if joint_types_arg is None or len(joint_types_arg.strip()) == 0:
        return None
    return [joint_type.strip() for joint_type in joint_types_arg.split(",") if len(joint_type.strip()) > 0]


def get_support_split(split_arg, query_split):
    if split_arg == "same":
        return query_split
    return split_arg


def load_joint_dataset(args, split, label_scheme, limit, random_rotate=False):
    return JointGraphDataset(
        root_dir=args.dataset,
        split=split,
        random_rotate=random_rotate,
        delete_cache=args.delete_cache,
        limit=limit,
        threads=args.threads,
        label_scheme=label_scheme,
        max_node_count=args.max_node_count,
        input_features=args.input_features,
    )


def build_episode_dataset(
    args,
    query_split,
    support_split_arg,
    label_scheme,
    support_label_scheme,
    query_limit,
    support_limit,
    random_rotate=False,
    deterministic_support=False,
):
    query_dataset = load_joint_dataset(
        args,
        split=query_split,
        label_scheme=label_scheme,
        limit=query_limit,
        random_rotate=random_rotate,
    )

    support_split = get_support_split(support_split_arg, query_split)
    if support_split == query_split and support_limit == query_limit and support_label_scheme == label_scheme:
        support_dataset = query_dataset
    else:
        support_dataset = load_joint_dataset(
            args,
            split=support_split,
            label_scheme=support_label_scheme,
            limit=support_limit,
            random_rotate=False,
        )

    episode_dataset = FewShotJointDataset(
        query_dataset,
        support_dataset=support_dataset,
        shot=args.support_shot,
        support_candidate_pool_size=args.support_candidate_pool_size,
        support_retrieval_mode=args.support_retrieval_mode,
        seed=args.seed,
        deterministic_support=deterministic_support,
        allowed_joint_types=parse_joint_types(args.joint_types),
    )
    return episode_dataset


def move_graph_triplet_to_device(graph_triplet, device):
    return tuple(graph.to(device) for graph in graph_triplet)


def move_episode_to_device(episode, device):
    moved = dict(episode)
    moved["query"] = move_graph_triplet_to_device(episode["query"], device)
    moved["supports"] = [move_graph_triplet_to_device(support_graphs, device) for support_graphs in episode["supports"]]
    return moved


def _restore_model_mode(model, args, is_train):
    if is_train:
        model.train()
    else:
        model.eval()
    configure_backbone_mode(model, args, is_train)


def compute_support_summary_cache(model, episode_dataset, device, args, split_name):
    support_indices = episode_dataset.get_unique_support_indices()
    summary_cache = {}
    if len(support_indices) == 0:
        return summary_cache

    was_training = model.training
    model.eval()
    progress = tqdm(support_indices, desc=f"{split_name} support-cache", leave=False)
    with torch.no_grad():
        for support_index in progress:
            support_graphs = episode_dataset.get_support_graphs_for_indices([support_index])[0]
            support_graphs = move_graph_triplet_to_device(support_graphs, device)
            support_x1, support_x2, graph_summary = model.encode_graph(support_graphs[0], support_graphs[1])
            interface_summary = model.support_interface_summary_from_encoded(
                support_x1,
                support_x2,
                support_graphs[2],
                edge_chunk_size=args.eval_edge_chunk_size,
            )
            summary_cache[support_index] = {
                "graph_summary": graph_summary.detach(),
                "interface_summary": interface_summary.detach(),
            }
    _restore_model_mode(model, args, was_training)
    return summary_cache


def select_global_support_indices(model, episode, support_summary_cache, device, args, is_train):
    candidate_indices = episode.get("support_candidate_indices", episode.get("support_indices", []))
    if len(candidate_indices) == 0:
        raise RuntimeError("Global support retrieval requires non-empty support candidates.")

    was_training = model.training
    model.eval()
    with torch.no_grad():
        query_x1, query_x2, _ = model.encode_graph(episode["query"][0], episode["query"][1])
        query_base_logits = model.joinable.post(
            query_x1,
            query_x2,
            episode["query"][2],
            edge_chunk_size=args.eval_edge_chunk_size,
        )
        query_interface_summary = model.query_interface_summary_from_encoded(
            query_x1,
            query_x2,
            episode["query"][2],
            base_logits=query_base_logits,
            edge_chunk_size=args.eval_edge_chunk_size,
            topk=args.query_interface_topk,
        )
        support_summaries = torch.stack(
            [support_summary_cache[int(index)]["interface_summary"] for index in candidate_indices],
            dim=0,
        )
        similarities = support_summaries @ query_interface_summary
        selected_count = min(max(int(args.support_shot), 1), similarities.size(0))
        selected_positions = torch.topk(similarities, k=selected_count).indices
    _restore_model_mode(model, args, is_train)

    selected_support_indices = [int(candidate_indices[int(position.item())]) for position in selected_positions]
    episode["support_indices"] = selected_support_indices
    episode["support_files"] = episode["dataset"].get_support_files_for_indices(selected_support_indices)
    episode["supports"] = [
        move_graph_triplet_to_device(support_graphs, device)
        for support_graphs in episode["dataset"].get_support_graphs_for_indices(selected_support_indices)
    ]
    return episode


def write_metrics_row(metrics_file, fieldnames, row):
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    write_header = not metrics_file.exists()
    with open(metrics_file, "a", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(exp_dir, checkpoint_name, model, optimizer, epoch, best_metric, args):
    checkpoint_file = exp_dir / f"{checkpoint_name}.ckpt"
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "best_val_top_1": best_metric,
        "args": vars(args),
    }
    torch.save(checkpoint, checkpoint_file)
    return checkpoint_file


def load_proto_checkpoint(model, checkpoint_file, optimizer=None):
    checkpoint = torch.load(checkpoint_file, map_location=torch.device("cpu"))
    model_state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(model_state, strict=False)
    if optimizer is not None and isinstance(checkpoint, dict) and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint


def compute_episode_losses(model, args, episode_outputs, episode, include_metric_loss=True):
    query_graphs = episode["query"]
    query_output = episode_outputs["query_output"]

    query_loss = model.joinable.compute_loss(args, query_output["logits"], query_graphs[2])
    base_query_loss = model.joinable.compute_loss(args, query_output["base_logits"], query_graphs[2])

    support_losses = []
    for support_graphs, support_output in zip(episode["supports"], episode_outputs["support_outputs"]):
        support_losses.append(model.joinable.compute_loss(args, support_output["base_logits"], support_graphs[2]))
    if len(support_losses) > 0:
        support_loss = torch.stack(support_losses).mean()
    else:
        support_loss = query_loss.new_tensor(0.0)

    if include_metric_loss and query_output["pair_embeddings"] is not None:
        metric_loss = model.compute_metric_loss(
            query_output["pair_embeddings"],
            query_graphs[2],
            episode_outputs["prototype"],
            margin=args.prototype_margin,
            hard_negative_count=args.hard_negative_count,
        )
    else:
        metric_loss = query_loss.new_tensor(0.0)

    total_loss = query_loss
    total_loss = total_loss + args.aux_loss_weight * (base_query_loss + support_loss)
    total_loss = total_loss + args.metric_loss_weight * metric_loss

    return {
        "loss": total_loss,
        "query_loss": query_loss,
        "base_query_loss": base_query_loss,
        "support_loss": support_loss,
        "metric_loss": metric_loss,
    }


def compute_top_1(model, logits, graph_triplet):
    g1, g2, jg = graph_triplet
    return float(
        model.joinable.precision_at_top_k(
            logits,
            jg.edge_attr,
            g1.num_nodes,
            g2.num_nodes,
            k=1,
        )
    )


def configure_backbone_mode(model, args, is_train):
    if not getattr(args, "freeze_joinable_backbone", False):
        return
    model.joinable.eval()
    if is_train:
        model.pair_projection.train()
        return


def run_epoch(model, loader, optimizer, device, args, split_name="train", edge_chunk_size=None):
    is_train = optimizer is not None
    if is_train:
        model.train()
    else:
        model.eval()
    configure_backbone_mode(model, args, is_train)
    episode_dataset = loader.dataset
    support_summary_cache = None
    if args.support_retrieval_mode == "global_topk":
        support_summary_cache = compute_support_summary_cache(
            model,
            episode_dataset,
            device,
            args,
            split_name=split_name,
        )

    totals = {
        "loss": 0.0,
        "query_loss": 0.0,
        "base_query_loss": 0.0,
        "support_loss": 0.0,
        "metric_loss": 0.0,
        "top_1": 0.0,
        "base_top_1": 0.0,
        "query_gate_sum": 0.0,
        "count": 0,
        "holes_top_1_sum": 0.0,
        "holes_count": 0,
        "no_holes_top_1_sum": 0.0,
        "no_holes_count": 0,
        "support_count_sum": 0.0,
        "selected_support_count_sum": 0.0,
        "selected_support_similarity_sum": 0.0,
    }

    progress = tqdm(loader, desc=split_name, leave=False)
    for episode in progress:
        episode = dict(episode)
        episode["dataset"] = episode_dataset
        episode["query"] = move_graph_triplet_to_device(episode["query"], device)
        if args.support_retrieval_mode == "global_topk":
            episode = select_global_support_indices(
                model,
                episode,
                support_summary_cache,
                device,
                args,
                is_train=is_train,
            )
        else:
            episode["supports"] = [
                move_graph_triplet_to_device(support_graphs, device)
                for support_graphs in episode["supports"]
            ]
        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            episode_outputs = model.forward_episode(
                episode["query"],
                episode["supports"],
                edge_chunk_size=edge_chunk_size,
                return_query_pair_embeddings=is_train,
                support_topk=args.support_shot,
                support_weight_temperature=args.support_weight_temperature,
                query_interface_topk=args.query_interface_topk,
            )
            losses = compute_episode_losses(
                model,
                args,
                episode_outputs,
                episode,
                include_metric_loss=is_train,
            )
            if is_train:
                losses["loss"].backward()
                optimizer.step()

        query_top_1 = compute_top_1(model, episode_outputs["query_output"]["logits"], episode["query"])
        base_top_1 = compute_top_1(model, episode_outputs["query_output"]["base_logits"], episode["query"])

        totals["loss"] += float(losses["loss"].detach().cpu())
        totals["query_loss"] += float(losses["query_loss"].detach().cpu())
        totals["base_query_loss"] += float(losses["base_query_loss"].detach().cpu())
        totals["support_loss"] += float(losses["support_loss"].detach().cpu())
        totals["metric_loss"] += float(losses["metric_loss"].detach().cpu())
        totals["top_1"] += query_top_1
        totals["base_top_1"] += base_top_1
        totals["query_gate_sum"] += float(episode_outputs["query_gate"].detach().cpu())
        totals["count"] += 1
        totals["support_count_sum"] += float(episode.get("support_candidate_count", len(episode["supports"])))
        support_selection = episode_outputs["support_selection"]
        totals["selected_support_count_sum"] += float(support_selection["selected_indices"].numel())
        totals["selected_support_similarity_sum"] += float(support_selection["selected_similarities"].mean().detach().cpu())

        if episode["has_holes"]:
            totals["holes_top_1_sum"] += query_top_1
            totals["holes_count"] += 1
        else:
            totals["no_holes_top_1_sum"] += query_top_1
            totals["no_holes_count"] += 1

        progress.set_postfix(
            loss=f"{totals['loss'] / max(totals['count'], 1):.4f}",
            top1=f"{totals['top_1'] / max(totals['count'], 1):.4f}",
            base_top1=f"{totals['base_top_1'] / max(totals['count'], 1):.4f}",
        )

    if totals["count"] == 0:
        raise RuntimeError(f"No episodes were available for split: {split_name}")

    metrics = {
        "loss": totals["loss"] / totals["count"],
        "query_loss": totals["query_loss"] / totals["count"],
        "base_query_loss": totals["base_query_loss"] / totals["count"],
        "support_loss": totals["support_loss"] / totals["count"],
        "metric_loss": totals["metric_loss"] / totals["count"],
        "top_1": totals["top_1"] / totals["count"],
        "base_top_1": totals["base_top_1"] / totals["count"],
        "query_gate": totals["query_gate_sum"] / totals["count"],
        "top_1_holes": totals["holes_top_1_sum"] / totals["holes_count"] if totals["holes_count"] > 0 else 0.0,
        "top_1_no_holes": totals["no_holes_top_1_sum"] / totals["no_holes_count"] if totals["no_holes_count"] > 0 else 0.0,
        "episode_count": totals["count"],
        "support_count": totals["support_count_sum"] / totals["count"],
        "selected_support_count": totals["selected_support_count_sum"] / totals["count"],
        "selected_support_similarity": totals["selected_support_similarity_sum"] / totals["count"],
        "prototype_scale": model.prototype_scale_value(),
    }
    return metrics


def print_metrics(prefix, metrics):
    print(
        f"{prefix} | loss={metrics['loss']:.4f} "
        f"query_loss={metrics['query_loss']:.4f} "
        f"top_1={metrics['top_1']:.4f} "
        f"base_top_1={metrics['base_top_1']:.4f} "
        f"gate={metrics['query_gate']:.4f} "
        f"holes={metrics['top_1_holes']:.4f} "
        f"no_holes={metrics['top_1_no_holes']:.4f} "
        f"selected_supports={metrics['selected_support_count']:.2f} "
        f"selected_sim={metrics['selected_support_similarity']:.4f} "
        f"proto_scale={metrics['prototype_scale']:.4f}"
    )


def run_eval_with_device_switch(model, loader, device, args, split_name):
    eval_device = device
    if device.type == "cuda":
        eval_device = torch.device("cpu")
        torch.cuda.empty_cache()
        model.to(eval_device)
    metrics = run_epoch(
        model,
        loader,
        None,
        eval_device,
        args,
        split_name=split_name,
        edge_chunk_size=args.eval_edge_chunk_size,
    )
    if eval_device != device:
        model.to(device)
        torch.cuda.empty_cache()
    return metrics


def train_model(args, exp_dir, device, model):
    train_dataset = build_episode_dataset(
        args,
        query_split="train",
        support_split_arg=args.support_split_train,
        label_scheme=args.train_label_scheme,
        support_label_scheme=args.train_label_scheme,
        query_limit=args.limit,
        support_limit=args.support_limit,
        random_rotate=args.random_rotate,
        deterministic_support=False,
    )
    val_dataset = build_episode_dataset(
        args,
        query_split="val",
        support_split_arg=args.support_split_eval,
        label_scheme=args.test_label_scheme,
        support_label_scheme=args.test_label_scheme,
        query_limit=args.limit,
        support_limit=args.support_limit,
        random_rotate=False,
        deterministic_support=True,
    )

    print(f"Train episodes: {len(train_dataset)}")
    print(f"Val episodes: {len(val_dataset)}")

    train_loader = train_dataset.get_dataloader(batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = val_dataset.get_dataloader(batch_size=1, shuffle=False, num_workers=args.num_workers)

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.lr)
    best_val_top_1 = -1.0
    metrics_file = exp_dir / "log" / "metrics.csv"
    fieldnames = [
        "epoch",
        "train_loss",
        "train_query_loss",
        "train_base_query_loss",
        "train_support_loss",
        "train_metric_loss",
        "train_top_1",
        "train_base_top_1",
        "val_loss",
        "val_query_loss",
        "val_base_query_loss",
        "val_support_loss",
        "val_metric_loss",
        "val_top_1",
        "val_base_top_1",
        "val_query_gate",
        "val_top_1_holes",
        "val_top_1_no_holes",
        "val_selected_support_count",
        "val_selected_support_similarity",
        "prototype_scale",
    ]

    for epoch in range(args.epochs):
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args,
            split_name=f"train {epoch + 1}/{args.epochs}",
            edge_chunk_size=None,
        )
        val_metrics = run_eval_with_device_switch(model, val_loader, device, args, split_name=f"val {epoch + 1}/{args.epochs}")

        print_metrics(f"Epoch {epoch + 1} train", train_metrics)
        print_metrics(f"Epoch {epoch + 1} val", val_metrics)

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_query_loss": train_metrics["query_loss"],
            "train_base_query_loss": train_metrics["base_query_loss"],
            "train_support_loss": train_metrics["support_loss"],
            "train_metric_loss": train_metrics["metric_loss"],
            "train_top_1": train_metrics["top_1"],
            "train_base_top_1": train_metrics["base_top_1"],
            "val_loss": val_metrics["loss"],
            "val_query_loss": val_metrics["query_loss"],
            "val_base_query_loss": val_metrics["base_query_loss"],
            "val_support_loss": val_metrics["support_loss"],
            "val_metric_loss": val_metrics["metric_loss"],
            "val_top_1": val_metrics["top_1"],
            "val_base_top_1": val_metrics["base_top_1"],
            "val_query_gate": val_metrics["query_gate"],
            "val_top_1_holes": val_metrics["top_1_holes"],
            "val_top_1_no_holes": val_metrics["top_1_no_holes"],
            "val_selected_support_count": val_metrics["selected_support_count"],
            "val_selected_support_similarity": val_metrics["selected_support_similarity"],
            "prototype_scale": val_metrics["prototype_scale"],
        }
        write_metrics_row(metrics_file, fieldnames, row)

        save_checkpoint(exp_dir, "last", model, optimizer, epoch, best_val_top_1, args)
        if args.save_every_epoch:
            save_checkpoint(exp_dir, f"epoch_{epoch:03d}", model, optimizer, epoch, best_val_top_1, args)
        if val_metrics["top_1"] >= best_val_top_1:
            best_val_top_1 = val_metrics["top_1"]
            save_checkpoint(exp_dir, "best", model, optimizer, epoch, best_val_top_1, args)

    summary = {
        "best_val_top_1": best_val_top_1,
        "epochs": args.epochs,
        "support_shot": args.support_shot,
        "support_candidate_pool_size": args.support_candidate_pool_size,
        "support_retrieval_mode": args.support_retrieval_mode,
    }
    with open(exp_dir / "summary.json", "w", encoding="utf8") as f:
        json.dump(summary, f, indent=2)


def evaluate_model(args, exp_dir, device, model, split):
    support_split_arg = args.support_split_eval
    episode_dataset = build_episode_dataset(
        args,
        query_split=split,
        support_split_arg=support_split_arg,
        label_scheme=args.test_label_scheme,
        support_label_scheme=args.test_label_scheme,
        query_limit=args.limit,
        support_limit=args.support_limit,
        random_rotate=False,
        deterministic_support=True,
    )
    print(f"{split} episodes: {len(episode_dataset)}")
    loader = episode_dataset.get_dataloader(batch_size=1, shuffle=False, num_workers=args.num_workers)
    metrics = run_eval_with_device_switch(model, loader, device, args, split_name=split)
    print_metrics(f"Eval {split}", metrics)

    output_file = exp_dir / f"{split}_metrics.json"
    with open(output_file, "w", encoding="utf8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def initialize_model(args, device):
    model = ProtoJoinABLe(
        args.hidden,
        args.input_features,
        dropout=args.dropout,
        mpn=args.mpn,
        batch_norm=args.batch_norm,
        reduction=args.reduction,
        post_net=args.post_net,
        pre_net=args.pre_net,
        prototype_scale=args.prototype_scale,
    ).to(device)

    if args.joinable_checkpoint:
        load_joinable_weights(model.joinable, args.joinable_checkpoint, encoder_only=False)
    elif args.pretrained_encoder_checkpoint:
        load_joinable_weights(model.joinable, args.pretrained_encoder_checkpoint, encoder_only=True)

    if args.freeze_joinable_backbone:
        for parameter in model.joinable.parameters():
            parameter.requires_grad = False
        model.joinable.eval()
        print("JoinABLe backbone frozen for Stage 2 training")
    return model


def main(args):
    if args.batch_size != 1:
        raise ValueError("Stage 2 few-shot training currently supports batch_size=1 episodes only.")

    seed_everything(args.seed)
    device = resolve_device(args)
    print(f"Using device: {device}")

    exp_dir = Path(args.exp_dir) / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "log").mkdir(parents=True, exist_ok=True)

    model = initialize_model(args, device)

    if args.traintest in ("train", "traintest"):
        train_model(args, exp_dir, device, model)

    if args.traintest in ("test", "traintest"):
        checkpoint_file = exp_dir / f"{args.checkpoint}.ckpt"
        if not checkpoint_file.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_file}")
        load_proto_checkpoint(model, checkpoint_file)
        evaluate_model(args, exp_dir, device, model, args.test_split)


if __name__ == "__main__":
    main(args_fewshot.get_args())
