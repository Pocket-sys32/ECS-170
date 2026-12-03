import numpy as np
import torch
from sklearn.metrics import accuracy_score
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN

# Run each dataset with 5 different random splits/seeds, like the GCN paper's "random splits" row
summary = {}
for name in ['cora', 'citeseer', 'pubmed']:
    accs = []
    for seed in range(5):
        torch.manual_seed(seed)
        loader = Dataset_Loader(seed=seed, dName=name, dDescription='')
        loader.dataset_name = name
        loader.dataset_source_folder_path = '../../data/stage_5_data/' + name
        data = loader.load()
        in_dim = data['graph']['X'].shape[1]
        n_classes = int(data['graph']['y'].max()) + 1
        model = Method_GCN('gcn', '', in_dim, n_classes)
        model.data = data
        res = model.run()
        acc = accuracy_score(res['true_y'].numpy(), res['pred_y'].numpy())
        accs.append(acc)
        print('>>>', name, 'seed', seed, 'accuracy', round(acc, 4))
    summary[name] = (np.mean(accs) * 100, np.std(accs) * 100)

print('\n===== Mean +/- std over 5 random splits (accuracy %) =====')
for name, (m, s) in summary.items():
    print(f'{name}: {m:.1f} +/- {s:.1f}')
