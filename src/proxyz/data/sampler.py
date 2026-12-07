from array import array
from collections import defaultdict
from collections.abc import Iterator
import math
import pickle
from typing import Literal, Sequence
from urllib.parse import urlparse

from datasets import Dataset
import numpy as np
import torch
from torch.utils.data import Sampler, WeightedRandomSampler
from tqdm import tqdm

from proxyz.data.utils import lines, opener
from proxyz.utils import env


# FIX: number of categories cannot exceed 2^24
class HierarchicalWeightedRandomSampler(WeightedRandomSampler):
    def __iter__(self) -> Iterator[int]:
        chunk_size = env("proxyz_dataset_sampler_chunk_size", 1 << 23)
        if len(self.weights) <= chunk_size:
            yield from super().__iter__()
        else:
            # Split to chunks
            rows = self.weights.split(chunk_size)

            # Sample which chunks to draw from
            cnt = torch.bincount(
                torch.multinomial(
                    torch.stack([row.sum() for row in rows]),
                    self.num_samples,
                    replacement=True,
                    generator=self.generator
                ),
                minlength=len(rows),
            )

            rand_indices = []

            # Sample within each chunk
            for idx, row in enumerate(rows):
                # torch.multinomial rejects n_sample=0; unselected chunks
                # contribute no draws.
                if cnt[idx] == 0:
                    continue
                replacement = self.replacement if cnt[idx] <= row.size(0) else True
                col_indices = torch.multinomial(
                    row + 1e-8, cnt[idx].item(), replacement, generator=self.generator
                )
                rand_indices.append(idx * chunk_size + col_indices)

            # FIX: Global Shuffle to restore IID assumption
            rand_indices = torch.cat(rand_indices)
            perm = torch.randperm(len(rand_indices), generator=self.generator)
            rand_indices = array("I", rand_indices[perm].contiguous())

            yield from iter(rand_indices)


def from_cluster_files(
    dataset: Dataset, file_paths: Sequence[str], generator: torch.Generator = None
) -> Sampler:
    def reweighting(
        data_row_ids: Sequence[str],
        method: Literal["inverse_log", "log"],
        power: float = 1.0,
    ) -> float:
        assert len(data_row_ids) > 0
        if method == "inverse_log":
            # Compute sampling weights: n / (1 + log(n)) for each cluster
            w = len(data_row_ids) / (1 + math.log(len(data_row_ids)))
        elif method == "log":
            # Compute sampling weights: (1 + log(n)) for each cluster
            w = (1 + math.log(len(data_row_ids)))
        else:
            assert False, "Only `inverse_log` and `log` reweighting is supported."
        return math.pow(w, power)

    # Incredibly fast: Extracts the column directly as a PyArrow ChunkedArray
    seq_to_idx = {seq: idx for idx, seq in enumerate(dataset.data["id"].to_pylist())}

    num_samples = 0

    # Assign weights to each sample
    sample_weights = np.zeros(len(dataset), dtype=np.float32)  # disabled by default
    for _, data_row_ids, cluster_w in iter_cluster_map(file_paths):
        # Filtering
        data_row_ids = [
            data_row_id for data_row_id in data_row_ids if data_row_id in seq_to_idx
        ]
        if data_row_ids:
            weight = reweighting(
                data_row_ids=data_row_ids,
                method=env("proxyz_dataset_sampler_reweighting_method", "log"),
                power=env("proxyz_dataset_sampler_reweighting_power", 1.0),
            )
            indices = [seq_to_idx[data_row_id] for data_row_id in data_row_ids]
            sample_weights[indices] = weight * cluster_w / len(data_row_ids)
            num_samples += 1

    # Create WeightedRandomSampler
    sampler = HierarchicalWeightedRandomSampler(
        weights=sample_weights,
        num_samples=num_samples,  # FIX: use #cluster_size instead of #samples
        replacement=False,
        generator=generator,
    )
    return sampler


def iter_cluster_map(file_paths: Sequence[str]):
    def cluster_map_parse_filename(file_path: str):
        o = urlparse(file_path)
        if o.fragment:
            return o.path, float(o.fragment)
        return o.path, 1.0

    def cluster_map_from_file(file_path: str, weight: float = 1.0):
        # Load the cluster file and build mapping: data_row_id -> cluster_id
        cluster_map = defaultdict(list)  # cluster_id -> [data_row_id]

        with opener(file_path) as f:  # pylint: disable=contextmanager-generator-missing-cleanup
            for line in lines(f):
                cluster_id, *data_row_ids = line.split("\t")
                cluster_map[cluster_id] += data_row_ids

        # yield from cluster_map.items()
        for key, values in cluster_map.items():
            yield key, values, weight

    def cluster_map_from_db(file_path: str, weight: float = 1.0):
        import lmdb  # pylint: disable=import-outside-toplevel

        with lmdb.open(file_path, readonly=True, lock=False, max_dbs=1) as ctx:
            db = ctx.open_db(b"cluster_map", dupsort=True)
            with ctx.begin() as txn:
                cursor = txn.cursor(db=db)
                if cursor.first():
                    while True:
                        key = pickle.loads(cursor.key())
                        values = [
                            pickle.loads(value) for value in cursor.iternext_dup()
                        ]
                        yield key, values, weight

                        if not cursor.next_nodup():
                            break

    for file_path in tqdm(file_paths, desc="iter_cluster_map"):
        file_path, weight = cluster_map_parse_filename(file_path)
        if file_path.endswith(".db"):
            yield from cluster_map_from_db(file_path, weight=weight)
        else:
            yield from cluster_map_from_file(file_path, weight=weight)
