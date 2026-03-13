"""

Few-shot episodic dataset wrappers for JoinABLe joint graphs.

The support set is built from samples that share the same joint type as the
query. This keeps the task aligned with the original joint-axis ranking problem
while making the scorer support-conditioned.

"""

import copy
import json
import random
from collections import defaultdict
from pathlib import Path

from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch


class FewShotJointDataset(Dataset):
    def __init__(
        self,
        query_dataset,
        support_dataset=None,
        shot=1,
        support_candidate_pool_size=0,
        support_retrieval_mode="local_pool",
        seed=42,
        deterministic_support=False,
        allowed_joint_types=None,
    ):
        super().__init__()
        self.query_dataset = query_dataset
        self.support_dataset = support_dataset if support_dataset is not None else query_dataset
        self.shot = shot
        self.support_candidate_pool_size = max(int(support_candidate_pool_size), int(shot))
        self.support_retrieval_mode = support_retrieval_mode
        self.seed = seed
        self.deterministic_support = deterministic_support
        self.allowed_joint_types = set(allowed_joint_types) if allowed_joint_types is not None else None
        self.same_source_dataset = self.query_dataset is self.support_dataset

        self.query_joint_types = self._load_joint_types(self.query_dataset.root_dir, self.query_dataset.files)
        self.support_joint_types = self._load_joint_types(self.support_dataset.root_dir, self.support_dataset.files)

        self.type_to_support_indices = defaultdict(list)
        for support_index, joint_type in enumerate(self.support_joint_types):
            self.type_to_support_indices[joint_type].append(support_index)

        self.indices = []
        self.index_joint_types = []
        for query_index, joint_type in enumerate(self.query_joint_types):
            if self.allowed_joint_types is not None and joint_type not in self.allowed_joint_types:
                continue
            candidate_indices = self._get_support_candidates(query_index, joint_type)
            if len(candidate_indices) == 0:
                continue
            self.indices.append(query_index)
            self.index_joint_types.append(joint_type)

    @staticmethod
    def _load_joint_types(root_dir, files):
        joint_types = []
        root_dir = Path(root_dir)
        for file_name in files:
            joint_path = root_dir / file_name
            with open(joint_path, encoding="utf8") as f:
                joint_data = json.load(f)
            joint_motion = joint_data["joints"][0].get("joint_motion", {})
            joint_type = joint_motion.get("joint_type", "UnknownJointType")
            joint_types.append(joint_type)
        return joint_types

    def __len__(self):
        return len(self.indices)

    def _get_support_candidates(self, query_index, joint_type):
        candidate_indices = list(self.type_to_support_indices.get(joint_type, []))
        if self.same_source_dataset:
            candidate_indices = [idx for idx in candidate_indices if idx != query_index]
        return candidate_indices

    def _sample_support_indices(self, query_index, joint_type):
        candidate_indices = self._get_support_candidates(query_index, joint_type)
        if len(candidate_indices) == 0:
            raise RuntimeError(f"No support candidates available for joint type: {joint_type}")

        if self.support_retrieval_mode == "global_topk":
            return candidate_indices

        rng = random.Random(self.seed + query_index) if self.deterministic_support else random
        if len(candidate_indices) >= self.support_candidate_pool_size:
            return rng.sample(candidate_indices, self.support_candidate_pool_size)

        sampled_indices = list(candidate_indices)
        while len(sampled_indices) < self.support_candidate_pool_size:
            sampled_indices.append(rng.choice(candidate_indices))
        return sampled_indices

    @staticmethod
    def _batchify_graph_triplet(graph_triplet):
        g1, g2, jg = graph_triplet
        return (
            Batch.from_data_list([g1]),
            Batch.from_data_list([g2]),
            Batch.from_data_list([jg]),
        )

    def get_support_graphs_for_indices(self, support_indices):
        return [
            self._batchify_graph_triplet(copy.deepcopy(self.support_dataset[support_index]))
            for support_index in support_indices
        ]

    def get_support_files_for_indices(self, support_indices):
        return [self.support_dataset.files[support_index] for support_index in support_indices]

    def get_unique_support_indices(self):
        support_indices = set()
        valid_joint_types = set(self.index_joint_types)
        for joint_type, type_indices in self.type_to_support_indices.items():
            if self.allowed_joint_types is not None and joint_type not in self.allowed_joint_types:
                continue
            if joint_type not in valid_joint_types:
                continue
            support_indices.update(type_indices)
        return sorted(support_indices)

    def __getitem__(self, idx):
        query_index = self.indices[idx]
        joint_type = self.index_joint_types[idx]
        support_indices = self._sample_support_indices(query_index, joint_type)

        query_graphs = self._batchify_graph_triplet(copy.deepcopy(self.query_dataset[query_index]))
        support_graphs = []
        if self.support_retrieval_mode == "local_pool":
            support_graphs = self.get_support_graphs_for_indices(support_indices)

        has_holes = False
        if hasattr(self.query_dataset, "has_holes"):
            has_holes = bool(self.query_dataset.has_holes[query_index])

        return {
            "query": query_graphs,
            "supports": support_graphs,
            "joint_type": joint_type,
            "query_index": query_index,
            "query_file": self.query_dataset.files[query_index],
            "support_candidate_indices": support_indices,
            "support_indices": support_indices,
            "support_files": self.get_support_files_for_indices(support_indices),
            "has_holes": has_holes,
            "support_candidate_count": len(support_indices),
        }

    @staticmethod
    def collate_fn(batch):
        if len(batch) == 1:
            return batch[0]
        return batch

    def get_dataloader(self, batch_size=1, shuffle=False, num_workers=0, drop_last=False):
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self.collate_fn,
            num_workers=num_workers,
            drop_last=drop_last,
        )
