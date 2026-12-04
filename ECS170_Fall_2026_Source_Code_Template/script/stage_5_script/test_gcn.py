from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN


def toy_data():
    generator = torch.Generator().manual_seed(7)
    features = torch.rand(10, 4, generator=generator)
    adjacency = torch.eye(10)
    adjacency[0, 1] = adjacency[1, 0] = 0.5
    return {
        'graph': {
            'X': features, 'y': torch.arange(10) % 2,
            'utility': {'A': adjacency.to_sparse().coalesce()},
            'classes': ['negative', 'positive'],
            'node_ids': [str(index) for index in range(10)],
        },
        'train_test_val': {
            'idx_train': torch.tensor([0, 1, 2, 3]),
            'idx_val': torch.tensor([4, 5]),
            'idx_test': torch.tensor([6, 7, 8, 9]),
        },
    }


class TestGraphData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.loaded = {}
        root = Path(__file__).resolve().parents[2] / 'data' / 'stage_5_data'
        for name in ('cora', 'citeseer', 'pubmed'):
            loader = Dataset_Loader(name)
            loader.dataset_source_folder_path = root / name
            cls.loaded[name] = (loader, loader.load())

    def test_required_balanced_splits(self):
        for name, (loader, data) in self.loaded.items():
            with self.subTest(dataset=name):
                labels = data['graph']['y']
                split = data['train_test_val']
                self.assertTrue(torch.all(torch.bincount(labels[split['idx_train']]) == 20))
                self.assertTrue(torch.all(
                    torch.bincount(labels[split['idx_test']]) == loader.test_per_class[name]))
                self.assertEqual(len(split['idx_val']), 500)

    def test_splits_disjoint_and_reproducible(self):
        for name, (loader, data) in self.loaded.items():
            with self.subTest(dataset=name):
                first = data['train_test_val']
                repeated = loader.make_split(data['graph']['y'], seed=42)
                changed = loader.make_split(data['graph']['y'], seed=43)
                members = [set(indices.tolist()) for indices in first.values()]
                self.assertEqual(len(set.union(*members)), sum(map(len, members)))
                for key in first:
                    self.assertTrue(torch.equal(first[key], repeated[key]))
                self.assertFalse(torch.equal(first['idx_train'], changed['idx_train']))

    def test_graph_shapes_normalization_and_symmetry(self):
        expected = {'cora': (2708, 1433, 7), 'citeseer': (3312, 3703, 6),
                    'pubmed': (19717, 500, 3)}
        for name, (_, data) in self.loaded.items():
            with self.subTest(dataset=name):
                graph = data['graph']
                nodes, features, classes = expected[name]
                self.assertEqual(tuple(graph['X'].shape), (nodes, features))
                self.assertEqual(len(graph['classes']), classes)
                adjacency = graph['utility']['A']
                self.assertTrue(adjacency.is_sparse and adjacency.is_coalesced())
                self.assertEqual(tuple(adjacency.shape), (nodes, nodes))
                self.assertTrue(torch.isfinite(adjacency.values()).all())
                difference = (adjacency - adjacency.transpose(0, 1)).coalesce().values()
                self.assertTrue(torch.all(difference.abs() < 1e-6))
                totals = graph['X'].sum(dim=1)
                self.assertTrue(torch.all((totals.abs() < 1e-6) | ((totals - 1).abs() < 1e-5)))


class TestGCN(unittest.TestCase):
    def make_model(self, **kwargs):
        torch.manual_seed(42)
        return Method_GCN('test', '', input_size=4, num_classes=2,
                          hidden_size=3, dropout=0, **kwargs)

    def test_message_passing_matches_dense_formula(self):
        data = toy_data()
        model = self.make_model()
        model.eval()
        features = data['graph']['X']
        adjacency = data['graph']['utility']['A']
        logits, embeddings = model(features, adjacency)
        expected_hidden = torch.relu(adjacency.to_dense() @ features @ model.layer1.weight.T)
        expected_logits = adjacency.to_dense() @ expected_hidden @ model.layer2.weight.T
        torch.testing.assert_close(embeddings, expected_hidden)
        torch.testing.assert_close(logits, expected_logits)

    def test_regularization_applies_only_to_first_layer(self):
        model = self.make_model()
        gradients = torch.autograd.grad(
            model.regularization_loss(), [model.layer1.weight, model.layer2.weight],
            allow_unused=True)
        torch.testing.assert_close(gradients[0], model.weight_decay * model.layer1.weight)
        self.assertIsNone(gradients[1])

    def test_test_labels_do_not_change_training(self):
        original = toy_data()
        changed = deepcopy(original)
        test_indices = changed['train_test_val']['idx_test']
        changed['graph']['y'][test_indices] = 1 - changed['graph']['y'][test_indices]
        models = []
        for data in (original, changed):
            model = self.make_model(max_epoch=3)
            model.data = data
            result = model.run(validation_only=True)
            self.assertNotIn('pred_y', result)
            models.append(model)
        for first, second in zip(models[0].parameters(), models[1].parameters()):
            torch.testing.assert_close(first, second)

    def test_best_validation_checkpoint_is_restored(self):
        model = self.make_model(max_epoch=5)
        model.data = toy_data()
        result = model.run()
        self.assertEqual(result['selected_epoch'], int(np.argmin(result['history']['validation_loss'])) + 1)
        self.assertEqual(result['embeddings'].shape, (10, 3))
        self.assertEqual(result['pred_y'].shape, (4,))
        with torch.no_grad():
            logits, _ = model(model.data['graph']['X'], model.data['graph']['utility']['A'])
            indices = model.data['train_test_val']['idx_val']
            restored_loss = (torch.nn.functional.cross_entropy(
                logits[indices], model.data['graph']['y'][indices]) + model.regularization_loss()).item()
        self.assertAlmostEqual(restored_loss, min(result['history']['validation_loss']), places=6)

    def test_early_stopping_uses_validation_patience(self):
        model = self.make_model(max_epoch=20, patience=2)
        model.data = toy_data()
        with patch.object(torch.optim.Adam, 'step', return_value=None):
            result = model.run(validation_only=True)
        self.assertEqual(result['selected_epoch'], 1)
        self.assertEqual(result['stopped_epoch'], 3)


if __name__ == '__main__':
    unittest.main()
