'''
Concrete IO class for the Stage 5 graph datasets (cora, citeseer, pubmed)
'''

# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# License: TBD

from local_code.base_class.dataset import dataset
import torch
import numpy as np
import scipy.sparse as sp


# (train nodes per class, test nodes per class), from the project README
SPLIT_SIZES = {
    'cora': (20, 150),      # 7 classes -> 140 train, 1050 test
    'citeseer': (20, 200),  # 6 classes -> 120 train, 1200 test
    'pubmed': (20, 200),    # 3 classes -> 60 train, 600 test
}


class Dataset_Loader(dataset):
    data = None
    dataset_name = None
    dataset_source_folder_path = None
    seed = 2

    def __init__(self, seed=None, dName=None, dDescription=None):
        super(Dataset_Loader, self).__init__(dName, dDescription)
        if seed is not None:
            self.seed = seed

    def adj_normalize(self, mx):
        """normalize sparse matrix"""
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -0.5).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        mx = r_mat_inv.dot(mx).dot(r_mat_inv)
        return mx

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse_coo_tensor(indices, values, shape)

    def encode_onehot(self, labels):
        classes = sorted(set(labels))
        classes_dict = {c: np.identity(len(classes))[i, :] for i, c in enumerate(classes)}
        onehot_labels = np.array(list(map(classes_dict.get, labels)), dtype=np.int32)
        return onehot_labels

    def sample_split(self, labels, n_train, n_test, n_val=500):
        """Randomly sample n_train and n_test nodes PER CLASS (no overlap), plus a small val set."""
        rng = np.random.RandomState(self.seed)
        labels_np = labels.numpy()
        train_idx, test_idx = [], []
        for c in np.unique(labels_np):
            nodes = np.where(labels_np == c)[0]
            nodes = rng.permutation(nodes)
            train_idx.extend(nodes[:n_train])
            test_idx.extend(nodes[n_train:n_train + n_test])
        used = set(train_idx) | set(test_idx)
        rest = rng.permutation([i for i in range(len(labels_np)) if i not in used])
        val_idx = rest[:n_val]
        return (torch.LongTensor(train_idx), torch.LongTensor(test_idx), torch.LongTensor(val_idx))

    def load(self):
        """Load citation network dataset"""
        print('Loading {} dataset...'.format(self.dataset_name))

        # load node data from file
        idx_features_labels = np.genfromtxt("{}/node".format(self.dataset_source_folder_path), dtype=np.dtype(str))
        features = sp.csr_matrix(idx_features_labels[:, 1:-1], dtype=np.float32)
        onehot_labels = self.encode_onehot(idx_features_labels[:, -1])

        # load link data from file and build graph
        idx = np.array(idx_features_labels[:, 0], dtype=np.int32)
        idx_map = {j: i for i, j in enumerate(idx)}
        reverse_idx_map = {i: j for i, j in enumerate(idx)}
        edges_unordered = np.genfromtxt("{}/link".format(self.dataset_source_folder_path), dtype=np.int32)
        edges = np.array(list(map(idx_map.get, edges_unordered.flatten())), dtype=np.int32).reshape(edges_unordered.shape)
        adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])), shape=(onehot_labels.shape[0], onehot_labels.shape[0]), dtype=np.float32)
        adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
        norm_adj = self.adj_normalize(adj + sp.eye(adj.shape[0]))

        # convert to pytorch tensors
        features = torch.FloatTensor(np.array(features.todense()))
        features = features / features.sum(1, keepdim=True).clamp(min=1)
        labels = torch.LongTensor(np.where(onehot_labels)[1])
        adj = self.sparse_mx_to_torch_sparse_tensor(norm_adj)

        # random per-class sampling, as the README requires
        n_train, n_test = SPLIT_SIZES[self.dataset_name]
        idx_train, idx_test, idx_val = self.sample_split(labels, n_train, n_test)
        print('train nodes:', len(idx_train), 'test nodes:', len(idx_test), 'val nodes:', len(idx_val))

        train_test_val = {'idx_train': idx_train, 'idx_test': idx_test, 'idx_val': idx_val}
        graph = {'node': idx_map, 'edge': edges, 'X': features, 'y': labels, 'utility': {'A': adj, 'reverse_idx': reverse_idx_map}}
        return {'graph': graph, 'train_test_val': train_test_val}