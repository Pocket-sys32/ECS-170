from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as functional
from local_code.base_class.method import method


class Method_GCN(method, nn.Module):
    def __init__(self, mName, mDescription, input_size, num_classes,
                 hidden_size=16, max_epoch=200, learning_rate=0.01,
                 dropout=0.5, weight_decay=5e-4, device='cpu', patience=10):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        self.layer1 = nn.Linear(input_size, hidden_size, bias=False)
        self.layer2 = nn.Linear(hidden_size, num_classes, bias=False)
        nn.init.xavier_uniform_(self.layer1.weight)
        nn.init.xavier_uniform_(self.layer2.weight)
        self.dropout = dropout
        self.max_epoch = max_epoch
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.patience = patience
        if max_epoch < 1 or patience < 0:
            raise ValueError('Use positive epochs and nonnegative patience.')
        self.device = torch.device(device)
        self.to(self.device)

    def forward(self, features, adjacency):
        features = functional.dropout(features, p=self.dropout, training=self.training)
        embeddings = functional.relu(torch.sparse.mm(adjacency, self.layer1(features)))
        hidden = functional.dropout(embeddings, p=self.dropout, training=self.training)
        logits = torch.sparse.mm(adjacency, self.layer2(hidden))
        return logits, embeddings

    def regularization_loss(self):
        return 0.5 * self.weight_decay * self.layer1.weight.square().sum()

    def run(self, validation_only=False):
        graph = self.data['graph']
        features = graph['X'].to(self.device)
        labels = graph['y'].to(self.device)
        adjacency = graph['utility']['A'].to(self.device)
        indices = {name: values.to(self.device)
                   for name, values in self.data['train_test_val'].items()}
        train_indices = indices['idx_train']
        validation_indices = indices['idx_val']
        test_indices = indices['idx_test']
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        loss_function = nn.CrossEntropyLoss()
        history = {'train_loss': [], 'validation_loss': [], 'validation_accuracy': [],
                   'train_cross_entropy': [], 'validation_cross_entropy': []}
        best_loss = float('inf')
        best_weights = None
        best_epoch = 0
        stale_epochs = 0

        for epoch in range(self.max_epoch):
            self.train()
            optimizer.zero_grad()
            logits, _ = self(features, adjacency)
            train_cross_entropy = loss_function(logits[train_indices], labels[train_indices])
            train_loss = train_cross_entropy + self.regularization_loss()
            if not torch.isfinite(train_loss):
                raise RuntimeError('Training loss is non-finite.')
            train_loss.backward()
            optimizer.step()

            self.eval()
            with torch.no_grad():
                logits, _ = self(features, adjacency)
                validation_cross_entropy = loss_function(
                    logits[validation_indices], labels[validation_indices])
                validation_loss = (validation_cross_entropy + self.regularization_loss()).item()
                validation_accuracy = (
                    logits[validation_indices].argmax(dim=1) == labels[validation_indices]
                ).float().mean().item()
            history['train_loss'].append(train_loss.item())
            history['validation_loss'].append(validation_loss)
            history['validation_accuracy'].append(validation_accuracy)
            history['train_cross_entropy'].append(train_cross_entropy.item())
            history['validation_cross_entropy'].append(validation_cross_entropy.item())
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_weights = deepcopy(self.state_dict())
                best_epoch = epoch + 1
                stale_epochs = 0
            else:
                stale_epochs += 1
            if epoch == 0 or (epoch + 1) % 20 == 0:
                print(f'Epoch {epoch + 1}/{self.max_epoch}: loss={train_loss.item():.4f}, '
                      f'val_loss={validation_loss:.4f}, val_accuracy={validation_accuracy:.4f}', flush=True)
            if self.patience and stale_epochs >= self.patience:
                print(f'Early stopping at epoch {epoch + 1}.', flush=True)
                break

        self.load_state_dict(best_weights)
        self.eval()
        result = {
            'classes': graph['classes'], 'node_ids': graph['node_ids'],
            'split_indices': {name: values.cpu().numpy() for name, values in indices.items()},
            'history': history, 'selected_epoch': best_epoch,
            'stopped_epoch': len(history['train_loss']),
            'validation_loss': best_loss,
            'validation_accuracy': history['validation_accuracy'][best_epoch - 1],
        }
        if validation_only:
            return result
        with torch.no_grad():
            logits, embeddings = self(features, adjacency)
        result.update({
            'true_y': labels[test_indices].cpu().numpy(),
            'pred_y': logits[test_indices].argmax(dim=1).cpu().numpy(),
            'embeddings': embeddings.cpu().numpy(),
        })
        return result
