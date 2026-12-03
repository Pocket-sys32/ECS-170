import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
import os
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN

np.random.seed(2)

RESULT_DIR = '../../result/stage_5_result/'
LOG_PATH = RESULT_DIR + 'metrics_log.csv'
RUN_LABEL = 'gcn_hidden16_lr0.01_200epochs'

os.makedirs(RESULT_DIR, exist_ok=True)

for name in ['cora', 'citeseer', 'pubmed']:
    print('\n************', name, '************')
    torch.manual_seed(2)

    loader = Dataset_Loader(seed=2, dName=name, dDescription='')
    loader.dataset_name = name
    loader.dataset_source_folder_path = '../../data/stage_5_data/' + name
    data = loader.load()

    in_dim = data['graph']['X'].shape[1]
    n_classes = int(data['graph']['y'].max()) + 1

    method_obj = Method_GCN('gcn', '', in_dim, n_classes)
    method_obj.max_epoch = 200
    method_obj.data = data
    result = method_obj.run()

    true_y = result['true_y'].numpy()
    pred_y = result['pred_y'].numpy()
    acc = accuracy_score(true_y, pred_y)
    prec = precision_score(true_y, pred_y, average='weighted', zero_division=0)
    rec = recall_score(true_y, pred_y, average='weighted', zero_division=0)
    f1 = f1_score(true_y, pred_y, average='weighted', zero_division=0)
    print(f'Accuracy:  {acc:.4f}')
    print(f'Precision: {prec:.4f}')
    print(f'Recall:    {rec:.4f}')
    print(f'F1 Score:  {f1:.4f}')

    # loss curve
    plt.figure()
    plt.plot(method_obj.loss_history)
    plt.xlabel('Epoch')
    plt.ylabel('Training loss')
    plt.title('GCN training loss (' + name + ')')
    plt.savefig(RESULT_DIR + name + '_loss_curve.png')
    plt.close()

    # one row per run in the metrics log
    new_file = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, 'a', newline='') as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(['dataset', 'run_label', 'accuracy', 'precision', 'recall', 'f1'])
        writer.writerow([name, RUN_LABEL, acc, prec, rec, f1])
