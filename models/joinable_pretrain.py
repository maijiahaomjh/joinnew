"""

Masked self-supervised pretraining for JoinABLe.

Inspired by masked autoencoding for graph/CAD representations, but designed to
reuse the existing JoinABLe encoder with minimal architectural disruption.

"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.joinable import JoinABLe


def _mean_node_positions(g):
    """Compute a per-node point centroid from the stored UV/grid samples."""
    if getattr(g, "x", None) is None:
        return None
    points = g.x[:, :, :, :3]
    weights = g.x[:, :, :, 6].clamp(min=0.0)
    weight_sum = weights.sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)
    weighted_points = (points * weights.unsqueeze(-1)).sum(dim=(1, 2))
    return weighted_points / weight_sum


def _sample_mask_indices(mask_candidates, mask_ratio):
    """Sample at least one node when candidates are available."""
    node_indices = torch.where(mask_candidates)[0]
    node_count = node_indices.numel()
    if node_count == 0:
        return node_indices
    mask_count = max(1, int(round(node_count * mask_ratio)))
    mask_count = min(mask_count, node_count)
    perm = torch.randperm(node_count, device=node_indices.device)
    return node_indices[perm[:mask_count]]


def _build_node_mask(g, mask_ratio):
    """Sample masks independently for face and edge nodes."""
    is_face = g.is_face > 0.5
    is_edge = ~is_face
    mask = torch.zeros(g.num_nodes, dtype=torch.bool, device=g.is_face.device)
    face_mask_indices = _sample_mask_indices(is_face, mask_ratio)
    edge_mask_indices = _sample_mask_indices(is_edge, mask_ratio)
    if face_mask_indices.numel() > 0:
        mask[face_mask_indices] = True
    if edge_mask_indices.numel() > 0:
        mask[edge_mask_indices] = True
    if not mask.any() and g.num_nodes > 0:
        rand_index = torch.randint(g.num_nodes, (1,), device=g.is_face.device)
        mask[rand_index] = True
    return mask


def _apply_node_mask(g, node_mask):
    """Zero out masked node inputs so the encoder must infer them from context."""
    masked_graph = copy.deepcopy(g)
    if getattr(masked_graph, "x", None) is not None:
        masked_graph.x[node_mask] = 0
    for field_name in (
        "entity_types",
        "area",
        "length",
        "face_reversed",
        "edge_reversed",
        "reversed",
        "convexity",
        "dihedral_angle",
    ):
        field_value = getattr(masked_graph, field_name, None)
        if field_value is not None:
            field_value[node_mask] = 0
    radius_value = getattr(masked_graph, "radius", None)
    if radius_value is not None:
        radius_value[node_mask] = 0
    return masked_graph


class NodeAttributeDecoder(nn.Module):
    def __init__(self, hidden_dim, decoder_hidden_dim=None, dropout=0.0):
        super().__init__()
        if decoder_hidden_dim is None or decoder_hidden_dim <= 0:
            decoder_hidden_dim = hidden_dim
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim, decoder_hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.entity_type_head = nn.Linear(decoder_hidden_dim, 16)
        self.convexity_head = nn.Linear(decoder_hidden_dim, 6)
        self.face_reversed_head = nn.Linear(decoder_hidden_dim, 1)
        self.edge_reversed_head = nn.Linear(decoder_hidden_dim, 1)
        self.area_head = nn.Linear(decoder_hidden_dim, 1)
        self.length_head = nn.Linear(decoder_hidden_dim, 1)
        self.dihedral_head = nn.Linear(decoder_hidden_dim, 1)
        self.radius_head = nn.Linear(decoder_hidden_dim, 1)
        self.position_head = nn.Linear(decoder_hidden_dim, 3)

    def forward(self, x):
        h = self.shared(x)
        return {
            "entity_types": self.entity_type_head(h),
            "convexity": self.convexity_head(h),
            "face_reversed": self.face_reversed_head(h).squeeze(-1),
            "edge_reversed": self.edge_reversed_head(h).squeeze(-1),
            "area": self.area_head(h).squeeze(-1),
            "length": self.length_head(h).squeeze(-1),
            "dihedral_angle": self.dihedral_head(h).squeeze(-1),
            "radius": self.radius_head(h).squeeze(-1),
            "position": self.position_head(h),
        }


class MaskedPretrainJoinABLe(nn.Module):
    """
    Self-supervised masked node reconstruction on top of the JoinABLe encoder.

    The model masks a subset of face/edge nodes, encodes the corrupted graph
    pair, and reconstructs semantic + geometric attributes of only the masked
    nodes. This follows the spirit of GraphMAE / BRepMAE while staying close to
    JoinABLe's original encoder.
    """

    def __init__(
        self,
        hidden_dim,
        input_features,
        dropout=0.0,
        mpn="gatv2",
        batch_norm=False,
        reduction="mean",
        post_net="mlp",
        pre_net="mlp",
        mask_ratio=0.35,
        decoder_hidden_dim=0,
    ):
        super().__init__()
        self.model = JoinABLe(
            hidden_dim,
            input_features,
            dropout=dropout,
            mpn=mpn,
            batch_norm=batch_norm,
            reduction=reduction,
            post_net=post_net,
            pre_net=pre_net,
        )
        self.decoder = NodeAttributeDecoder(
            hidden_dim,
            decoder_hidden_dim=decoder_hidden_dim,
            dropout=dropout,
        )
        self.mask_ratio = mask_ratio
        self.loss_weights = {
            "entity_types": 1.0,
            "convexity": 0.5,
            "face_reversed": 0.25,
            "edge_reversed": 0.25,
            "area": 0.5,
            "length": 0.5,
            "dihedral_angle": 0.25,
            "radius": 0.25,
            "position": 1.0,
        }

    def _compute_graph_losses(self, preds, g, node_mask):
        device = g.is_face.device
        zero = torch.tensor(0.0, device=device)
        losses = {key: zero.clone() for key in self.loss_weights}

        is_face = g.is_face > 0.5
        is_edge = ~is_face
        masked_faces = node_mask & is_face
        masked_edges = node_mask & is_edge

        if node_mask.any():
            target_entity_types = torch.argmax(g.entity_types.long(), dim=1)
            losses["entity_types"] = F.cross_entropy(
                preds["entity_types"][node_mask],
                target_entity_types[node_mask]
            )

        if masked_edges.any():
            target_convexity = torch.argmax(g.convexity.long(), dim=1)
            losses["convexity"] = F.cross_entropy(
                preds["convexity"][masked_edges],
                target_convexity[masked_edges]
            )
            losses["edge_reversed"] = F.binary_cross_entropy_with_logits(
                preds["edge_reversed"][masked_edges],
                g.edge_reversed.float()[masked_edges]
            )
            losses["length"] = F.smooth_l1_loss(
                preds["length"][masked_edges],
                g.length.float()[masked_edges]
            )
            losses["dihedral_angle"] = F.smooth_l1_loss(
                preds["dihedral_angle"][masked_edges],
                g.dihedral_angle.float()[masked_edges]
            )

        if masked_faces.any():
            losses["face_reversed"] = F.binary_cross_entropy_with_logits(
                preds["face_reversed"][masked_faces],
                g.face_reversed.float()[masked_faces]
            )
            losses["area"] = F.smooth_l1_loss(
                preds["area"][masked_faces],
                g.area.float()[masked_faces]
            )

        radius_mask = node_mask & (g.radius.float() >= 0.0)
        if radius_mask.any():
            losses["radius"] = F.smooth_l1_loss(
                preds["radius"][radius_mask],
                g.radius.float()[radius_mask]
            )

        target_positions = _mean_node_positions(g)
        if target_positions is not None and node_mask.any():
            losses["position"] = F.smooth_l1_loss(
                preds["position"][node_mask],
                target_positions[node_mask]
            )

        total_loss = zero.clone()
        for key, weight in self.loss_weights.items():
            total_loss = total_loss + weight * losses[key]
        losses["loss"] = total_loss
        losses["masked_nodes"] = node_mask.float().sum()
        losses["mask_ratio"] = node_mask.float().mean()
        return losses

    def _merge_loss_dicts(self, loss_dicts):
        merged = {}
        keys = loss_dicts[0].keys()
        for key in keys:
            merged[key] = torch.stack([loss_dict[key] for loss_dict in loss_dicts]).mean()
        return merged

    def forward(self, g1, g2):
        node_mask1 = _build_node_mask(g1, self.mask_ratio)
        node_mask2 = _build_node_mask(g2, self.mask_ratio)
        g1_masked = _apply_node_mask(g1, node_mask1)
        g2_masked = _apply_node_mask(g2, node_mask2)
        x1, x2 = self.model.encode(g1_masked, g2_masked)
        preds1 = self.decoder(x1)
        preds2 = self.decoder(x2)
        loss_dict1 = self._compute_graph_losses(preds1, g1, node_mask1)
        loss_dict2 = self._compute_graph_losses(preds2, g2, node_mask2)
        return self._merge_loss_dicts([loss_dict1, loss_dict2])
