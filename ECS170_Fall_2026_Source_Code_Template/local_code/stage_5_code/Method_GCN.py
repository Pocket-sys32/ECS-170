'''
GCN method class for node classification (Cora / Citeseer / Pubmed)
'''

from local_code.base_class.method import method
import torch
from torch import nn
import torch.nn.functional as F


class Graph_Conv(nn.Module):
    """One graph convolution layer: A_norm @ (X @ W) + b"""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):
        return torch.sparse.mm(adj, x @ self.weight) + self.bias


class Method_GCN(method, nn.Module):
    data = None
    max_epoch = 200
    learning_rate = 0.01
    weight_decay = 5e-4
    hidden_dim = 16
    dropout = 0.5

    def __init__(self, mName, mDescription, in_dim, n_classes):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        self.conv_1 = Graph_Conv(in_dim, self.hidden_dim)   # features -> hidden
        self.conv_2 = Graph_Conv(self.hidden_dim, n_classes)  # hidden -> class scores
        self.loss_history = []

    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, training=self.training)
        h = F.relu(self.conv_1(x, adj))
        h = F.dropout(h, self.dropout, training=self.training)
        return self.conv_2(h, adj)   # raw scores, no softmax (CrossEntropyLoss handles it)

    def fit(self, X, adj, y, idx_train):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        loss_function = nn.CrossEntropyLoss()
        self.loss_history = []
        for epoch in range(self.max_epoch):
            self.train()
            out = self.forward(X, adj)
            loss = loss_function(out[idx_train], y[idx_train])   # loss only on the training nodes
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            self.loss_history.append(loss.item())
            if epoch % 20 == 0 or epoch == self.max_epoch - 1:
                print('Epoch:', epoch, 'Loss:', loss.item())

    def run(self):
        graph = self.data['graph']
        split = self.data['train_test_val']
        X, adj, y = graph['X'], graph['utility']['A'], graph['y']
        print('--start training...')
        self.fit(X, adj, y, split['idx_train'])
        print('--start testing...')
        self.eval()
        with torch.no_grad():
            out = self.forward(X, adj)
        pred_y = out[split['idx_test']].max(1)[1]
        true_y = y[split['idx_test']]
        return {'pred_y': pred_y, 'true_y': true_y}
