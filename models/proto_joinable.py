"""

Prototype-conditioned few-shot scorer for JoinABLe.

The model keeps the original JoinABLe backbone and augments it with a learned
pair embedding head. Positive joint pair embeddings from the support set are
averaged into a prototype, and the prototype similarity is fused with the
original JoinABLe joint-pair logit.

"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.joinable import JoinABLe, prepare_features_for_joint_graph


def _normalize_checkpoint_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    normalized = {}
    for key, value in state_dict.items():
        candidate_key = key
        while candidate_key.startswith("model."):
            candidate_key = candidate_key[len("model."):]
        normalized[candidate_key] = value
    return normalized


def load_joinable_weights(joinable_model, checkpoint_file, encoder_only=False):
    checkpoint_path = Path(checkpoint_file)
    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))
    state_dict = _normalize_checkpoint_state_dict(checkpoint)

    valid_prefixes = ("pre_face.", "pre_edge.", "mpn.")
    if not encoder_only:
        valid_prefixes = valid_prefixes + ("post.",)

    filtered_state_dict = {
        key: value
        for key, value in state_dict.items()
        if key.startswith(valid_prefixes)
    }
    if len(filtered_state_dict) == 0:
        raise ValueError(f"No JoinABLe weights found in checkpoint: {checkpoint_path}")
    missing_keys, unexpected_keys = joinable_model.load_state_dict(filtered_state_dict, strict=False)
    print(f"Loaded JoinABLe weights from: {checkpoint_path}")
    if len(missing_keys) > 0:
        print("Missing keys after JoinABLe init:", missing_keys)
    if len(unexpected_keys) > 0:
        print("Unexpected keys after JoinABLe init:", unexpected_keys)


class PairProjectionHead(nn.Module):
    def __init__(self, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, pair_features):
        return self.net(pair_features)


class QueryGateHead(nn.Module):
    def __init__(self, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 4 + 2, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, gate_features):
        return self.net(gate_features)


class ProtoJoinABLe(nn.Module):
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
        prototype_scale=1.0,
    ):
        super().__init__()
        self.joinable = JoinABLe(
            hidden_dim,
            input_features,
            dropout=dropout,
            mpn=mpn,
            batch_norm=batch_norm,
            reduction=reduction,
            post_net=post_net,
            pre_net=pre_net,
        )
        self.pair_projection = PairProjectionHead(hidden_dim, dropout=dropout)
        self.graph_projection = PairProjectionHead(hidden_dim, dropout=dropout)
        self.query_gate = QueryGateHead(hidden_dim, dropout=dropout)
        self.prototype_scale = nn.Parameter(torch.tensor(float(prototype_scale)))

    def _graph_summary(self, x1, x2):
        pooled_x1 = x1.mean(dim=0, keepdim=True)
        pooled_x2 = x2.mean(dim=0, keepdim=True)
        graph_features = torch.cat(
            [
                pooled_x1,
                pooled_x2,
                torch.abs(pooled_x1 - pooled_x2),
                pooled_x1 * pooled_x2,
            ],
            dim=1,
        )
        graph_summary = self.graph_projection(graph_features).squeeze(0)
        return F.normalize(graph_summary, dim=0)

    def encode_graph(self, g1, g2):
        x1, x2 = self.joinable.encode(g1, g2)
        graph_summary = self._graph_summary(x1, x2)
        return x1, x2, graph_summary

    def _pair_embedding_chunks(self, joint_features, edge_index, edge_chunk_size=None):
        if edge_chunk_size is None or edge_chunk_size <= 0 or edge_index.size(1) <= edge_chunk_size:
            yield edge_index
            return

        for start in range(0, edge_index.size(1), edge_chunk_size):
            end = min(start + edge_chunk_size, edge_index.size(1))
            yield edge_index[:, start:end]

    def _project_pair_embeddings(self, joint_features, edge_index):
        src = edge_index[0]
        dst = edge_index[1]
        x_src = joint_features[src, :]
        x_dst = joint_features[dst, :]
        pair_features = torch.cat(
            [x_src, x_dst, torch.abs(x_src - x_dst), x_src * x_dst],
            dim=1,
        )
        return F.normalize(self.pair_projection(pair_features), dim=1)

    def pair_outputs_from_encoded(self, x1, x2, jg, prototype=None, edge_chunk_size=None, return_pair_embeddings=True):
        joint_features = prepare_features_for_joint_graph(x1, x2, jg)
        normalized_prototype = None
        if prototype is not None:
            normalized_prototype = F.normalize(prototype, dim=0)

        pair_embedding_chunks = [] if return_pair_embeddings else None
        prototype_logit_chunks = [] if normalized_prototype is not None else None
        for edge_index_chunk in self._pair_embedding_chunks(joint_features, jg.edge_index, edge_chunk_size=edge_chunk_size):
            pair_embeddings_chunk = self._project_pair_embeddings(joint_features, edge_index_chunk)
            if return_pair_embeddings:
                pair_embedding_chunks.append(pair_embeddings_chunk)
            if normalized_prototype is not None:
                prototype_logit_chunks.append(pair_embeddings_chunk @ normalized_prototype)

        pair_embeddings = None
        if return_pair_embeddings:
            pair_embeddings = torch.cat(pair_embedding_chunks, dim=0)

        prototype_logits = None
        if prototype_logit_chunks is not None:
            prototype_logits = torch.cat(prototype_logit_chunks, dim=0)

        return pair_embeddings, prototype_logits

    def pair_embedding_statistics_from_encoded(self, x1, x2, jg, edge_chunk_size=None):
        joint_features = prepare_features_for_joint_graph(x1, x2, jg)
        positive_mask = jg.edge_attr.view(-1) > 0
        positive_sum = None
        positive_count = 0
        all_sum = None
        all_count = 0
        offset = 0

        for edge_index_chunk in self._pair_embedding_chunks(joint_features, jg.edge_index, edge_chunk_size=edge_chunk_size):
            pair_embeddings_chunk = self._project_pair_embeddings(joint_features, edge_index_chunk)
            chunk_size = pair_embeddings_chunk.size(0)
            mask_chunk = positive_mask[offset:offset + chunk_size]
            offset += chunk_size

            chunk_sum = pair_embeddings_chunk.sum(dim=0)
            all_sum = chunk_sum if all_sum is None else all_sum + chunk_sum
            all_count += chunk_size

            if mask_chunk.any():
                positive_chunk = pair_embeddings_chunk[mask_chunk]
                positive_chunk_sum = positive_chunk.sum(dim=0)
                positive_sum = positive_chunk_sum if positive_sum is None else positive_sum + positive_chunk_sum
                positive_count += positive_chunk.size(0)

        return positive_sum, positive_count, all_sum, all_count

    def support_interface_summary_from_encoded(self, x1, x2, jg, edge_chunk_size=None):
        positive_sum, positive_count, all_sum, all_count = self.pair_embedding_statistics_from_encoded(
            x1,
            x2,
            jg,
            edge_chunk_size=edge_chunk_size,
        )
        if positive_sum is not None and positive_count > 0:
            summary = positive_sum / float(positive_count)
        else:
            summary = all_sum / float(all_count)
        return F.normalize(summary, dim=0)

    def query_interface_summary_from_encoded(self, x1, x2, jg, base_logits=None, edge_chunk_size=None, topk=8):
        if base_logits is None:
            base_logits = self.joinable.post(x1, x2, jg, edge_chunk_size=edge_chunk_size)
        pair_embeddings, _ = self.pair_outputs_from_encoded(
            x1,
            x2,
            jg,
            prototype=None,
            edge_chunk_size=edge_chunk_size,
            return_pair_embeddings=True,
        )
        logits = base_logits.view(-1)
        selected_count = min(max(int(topk), 1), logits.numel())
        selected_indices = torch.topk(logits, k=selected_count).indices
        selected_logits = logits[selected_indices]
        selected_embeddings = pair_embeddings[selected_indices]
        selected_weights = F.softmax(selected_logits, dim=0)
        query_interface_summary = torch.sum(selected_embeddings * selected_weights.unsqueeze(1), dim=0)
        return F.normalize(query_interface_summary, dim=0)

    def compute_query_gate(self, query_summary, prototype, support_selection):
        selected_similarities = support_selection["selected_similarities"]
        mean_similarity = selected_similarities.mean().view(1)
        if selected_similarities.numel() > 1:
            std_similarity = selected_similarities.std(unbiased=False).view(1)
        else:
            std_similarity = selected_similarities.new_zeros(1)
        gate_features = torch.cat(
            [
                query_summary,
                prototype,
                torch.abs(query_summary - prototype),
                query_summary * prototype,
                mean_similarity,
                std_similarity,
            ],
            dim=0,
        ).unsqueeze(0)
        gate = torch.sigmoid(self.query_gate(gate_features)).squeeze()
        return gate

    def forward_graph_from_encoded(
        self,
        x1,
        x2,
        jg,
        graph_summary=None,
        prototype=None,
        gate=None,
        base_logits=None,
        edge_chunk_size=None,
        return_pair_embeddings=True,
    ):
        if graph_summary is None:
            graph_summary = self._graph_summary(x1, x2)
        if base_logits is None:
            base_logits = self.joinable.post(x1, x2, jg, edge_chunk_size=edge_chunk_size)
        pair_embeddings = None
        prototype_logits = None
        if return_pair_embeddings or prototype is not None:
            pair_embeddings, prototype_logits = self.pair_outputs_from_encoded(
                x1,
                x2,
                jg,
                prototype=prototype,
                edge_chunk_size=edge_chunk_size,
                return_pair_embeddings=return_pair_embeddings,
            )

        fused_logits = base_logits
        prototype_weight = None
        if prototype is not None:
            prototype_weight = F.softplus(self.prototype_scale)
            if gate is not None:
                prototype_weight = prototype_weight * gate
            fused_logits = base_logits + prototype_weight * prototype_logits

        return {
            "x1": x1,
            "x2": x2,
            "graph_summary": graph_summary,
            "pair_embeddings": pair_embeddings,
            "base_logits": base_logits,
            "prototype_logits": prototype_logits,
            "gate": gate,
            "prototype_weight": prototype_weight,
            "logits": fused_logits,
        }

    def forward_graph(self, g1, g2, jg, prototype=None, edge_chunk_size=None, return_pair_embeddings=True):
        x1, x2, graph_summary = self.encode_graph(g1, g2)
        return self.forward_graph_from_encoded(
            x1,
            x2,
            jg,
            graph_summary=graph_summary,
            prototype=prototype,
            edge_chunk_size=edge_chunk_size,
            return_pair_embeddings=return_pair_embeddings,
        )

    def _select_support_candidates(self, query_interface_summary, support_interface_summaries, support_topk, support_weight_temperature):
        support_summaries = torch.stack(support_interface_summaries, dim=0)
        similarities = support_summaries @ query_interface_summary
        selected_count = min(max(int(support_topk), 1), support_summaries.size(0))
        if selected_count >= support_summaries.size(0):
            selected_indices = torch.arange(support_summaries.size(0), device=similarities.device)
        else:
            selected_indices = torch.topk(similarities, k=selected_count).indices

        selected_similarities = similarities[selected_indices]
        if support_weight_temperature <= 0:
            weights = selected_similarities.new_full(
                (selected_similarities.size(0),),
                1.0 / float(selected_similarities.size(0)),
            )
        else:
            weights = F.softmax(selected_similarities / float(support_weight_temperature), dim=0)

        return {
            "candidate_similarities": similarities,
            "selected_indices": selected_indices,
            "selected_similarities": selected_similarities,
            "selected_weights": weights,
        }

    def build_support_prototype(
        self,
        query_interface_summary,
        support_batches,
        edge_chunk_size=None,
        support_topk=1,
        support_weight_temperature=0.25,
    ):
        support_prototypes = []
        support_outputs = []
        for g1, g2, jg in support_batches:
            output = self.forward_graph(
                g1,
                g2,
                jg,
                prototype=None,
                edge_chunk_size=edge_chunk_size,
                return_pair_embeddings=False,
            )
            support_outputs.append(output)
            support_positive_sum, support_positive_count, support_all_sum, support_all_count = self.pair_embedding_statistics_from_encoded(
                output["x1"],
                output["x2"],
                jg,
                edge_chunk_size=edge_chunk_size,
            )
            if support_positive_sum is not None and support_positive_count > 0:
                support_prototype = support_positive_sum / float(support_positive_count)
            else:
                support_prototype = support_all_sum / float(support_all_count)
            support_prototypes.append(F.normalize(support_prototype, dim=0))

        support_selection = self._select_support_candidates(
            query_interface_summary,
            support_prototypes,
            support_topk=support_topk,
            support_weight_temperature=support_weight_temperature,
        )
        selected_prototypes = torch.stack(
            [support_prototypes[int(index.item())] for index in support_selection["selected_indices"]],
            dim=0,
        )
        prototype = torch.sum(selected_prototypes * support_selection["selected_weights"].unsqueeze(1), dim=0)
        prototype = F.normalize(prototype, dim=0)
        return prototype, support_outputs, support_selection

    def forward_episode(
        self,
        query_batch,
        support_batches,
        edge_chunk_size=None,
        return_query_pair_embeddings=True,
        support_topk=1,
        support_weight_temperature=0.25,
        query_interface_topk=8,
    ):
        query_x1, query_x2, query_summary = self.encode_graph(query_batch[0], query_batch[1])
        query_base_logits = self.joinable.post(query_x1, query_x2, query_batch[2], edge_chunk_size=edge_chunk_size)
        query_interface_summary = self.query_interface_summary_from_encoded(
            query_x1,
            query_x2,
            query_batch[2],
            base_logits=query_base_logits,
            edge_chunk_size=edge_chunk_size,
            topk=query_interface_topk,
        )
        prototype, support_outputs, support_selection = self.build_support_prototype(
            query_interface_summary,
            support_batches,
            edge_chunk_size=edge_chunk_size,
            support_topk=support_topk,
            support_weight_temperature=support_weight_temperature,
        )
        query_gate = self.compute_query_gate(query_summary, prototype, support_selection)
        query_output = self.forward_graph_from_encoded(
            query_x1,
            query_x2,
            query_batch[2],
            graph_summary=query_summary,
            prototype=prototype,
            gate=query_gate,
            base_logits=query_base_logits,
            edge_chunk_size=edge_chunk_size,
            return_pair_embeddings=return_query_pair_embeddings,
        )
        return {
            "prototype": prototype,
            "query_gate": query_gate,
            "query_interface_summary": query_interface_summary,
            "support_outputs": support_outputs,
            "support_selection": support_selection,
            "query_output": query_output,
        }

    def compute_metric_loss(self, pair_embeddings, joint_graph, prototype, margin=0.2, hard_negative_count=64):
        labels = joint_graph.edge_attr.view(-1) > 0
        if not labels.any():
            return pair_embeddings.new_tensor(0.0)

        prototype = F.normalize(prototype, dim=0)
        similarities = pair_embeddings @ prototype
        positive_similarities = similarities[labels]
        negative_similarities = similarities[~labels]
        if negative_similarities.numel() > 0 and hard_negative_count > 0:
            hard_negative_count = min(hard_negative_count, negative_similarities.numel())
            negative_similarities = torch.topk(negative_similarities, k=hard_negative_count).values

        positive_term = 1.0 - positive_similarities.mean()
        if negative_similarities.numel() == 0:
            return positive_term
        negative_term = F.relu(margin + negative_similarities.mean() - positive_similarities.mean())
        return positive_term + negative_term

    def prototype_scale_value(self):
        return float(F.softplus(self.prototype_scale).detach().cpu())
