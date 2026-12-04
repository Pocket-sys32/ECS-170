'''
Concrete IO class for a citation graph dataset
'''

# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# License: TBD

from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from local_code.base_class.dataset import dataset


class Dataset_Loader(dataset):
    test_per_class = {'cora': 150, 'citeseer': 200, 'pubmed': 200}

    def __init__(self, dName, dDescription='', seed=42, validation_size=500):
        super().__init__(dName.lower(), dDescription)
        if self.dataset_name not in self.test_per_class:
            raise ValueError('Choose cora, citeseer, or pubmed.')
        if seed < 0 or validation_size < 1:
            raise ValueError('Use a nonnegative seed and a positive validation size.')
        self.seed = seed
        self.validation_size = validation_size

    def make_split(self, labels, seed=None):
        labels = np.asarray(labels)
        random = np.random.default_rng(self.seed if seed is None else seed)
        train_indices, test_indices = [], []
        test_count = self.test_per_class[self.dataset_name]
        for label in np.unique(labels):
            members = random.permutation(np.flatnonzero(labels == label))
            if len(members) < 20 + test_count:
                raise ValueError(f'Class {label} has too few nodes for the assignment split.')
            train_indices.extend(members[:20])
            test_indices.extend(members[20:20 + test_count])
        used = np.concatenate((train_indices, test_indices))
        remaining = np.setdiff1d(np.arange(len(labels)), used)
        if len(remaining) < self.validation_size:
            raise ValueError('Not enough remaining nodes for the validation set.')
        validation_indices = random.permutation(remaining)[:self.validation_size]
        return {
            'idx_train': torch.tensor(train_indices, dtype=torch.long),
            'idx_val': torch.tensor(validation_indices, dtype=torch.long),
            'idx_test': torch.tensor(test_indices, dtype=torch.long),
        }

    def load(self):
        folder = Path(self.dataset_source_folder_path)
        node_ids, feature_rows, raw_labels = [], [], []
        with (folder / 'node').open(encoding='utf-8') as stream:
            for line in stream:
                parts = line.split()
                if not parts:
                    continue
                node_ids.append(parts[0])
                feature_rows.append(np.asarray(parts[1:-1], dtype=np.float32))
                raw_labels.append(parts[-1])
        if len(set(node_ids)) != len(node_ids):
            raise ValueError('Node IDs must be unique.')
        features = np.stack(feature_rows)
        if not np.isfinite(features).all():
            raise ValueError('Node features must contain finite numbers.')
        totals = features.sum(axis=1, keepdims=True)
        features = np.divide(features, totals, out=np.zeros_like(features), where=totals != 0)
        classes = sorted(set(raw_labels))
        label_to_id = {label: index for index, label in enumerate(classes)}
        labels = np.asarray([label_to_id[label] for label in raw_labels], dtype=np.int64)
        node_to_row = {node_id: row for row, node_id in enumerate(node_ids)}

        rows, columns = [], []
        with (folder / 'link').open(encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                source, target = line.split()
                rows.append(node_to_row[source])
                columns.append(node_to_row[target])
        adjacency = sp.coo_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, columns)),
            shape=(len(node_ids), len(node_ids)),
        ).tocsr()
        adjacency.data[:] = 1.0
        adjacency = adjacency.maximum(adjacency.T)
        adjacency = adjacency + sp.eye(len(node_ids), dtype=np.float32, format='csr')
        degrees = np.asarray(adjacency.sum(axis=1)).ravel()
        inverse_sqrt = sp.diags(degrees ** -0.5)
        normalized = (inverse_sqrt @ adjacency @ inverse_sqrt).tocoo()
        indices = torch.from_numpy(np.vstack((normalized.row, normalized.col)).astype(np.int64))
        values = torch.from_numpy(normalized.data.astype(np.float32))
        with torch.sparse.check_sparse_tensor_invariants():
            adjacency_tensor = torch.sparse_coo_tensor(
                indices, values, normalized.shape, check_invariants=True).coalesce()
        split = self.make_split(labels)
        print(f'{self.dataset_name}: {len(node_ids)} nodes, {features.shape[1]} features, '
              f'{len(classes)} classes', flush=True)
        print('Split sizes:', {key: len(value) for key, value in split.items()}, flush=True)
        return {
            'graph': {
                'X': torch.from_numpy(features), 'y': torch.from_numpy(labels),
                'utility': {'A': adjacency_tensor}, 'node_ids': node_ids,
                'classes': classes, 'directed_link_count': len(rows),
            },
            'train_test_val': split,
        }
