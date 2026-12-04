import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import Method_GCN


def save_run(output, name, result, model, config, input_size):
    result['config'] = config
    with (output / f'{name}_results.pkl').open('wb') as stream:
        pickle.dump(result, stream)
    (output / f'{name}_metrics.json').write_text(json.dumps({
        'config': config, 'metrics': result['metrics'],
        'selected_epoch': result['selected_epoch'], 'stopped_epoch': result['stopped_epoch'],
        'validation_loss': result['validation_loss'],
        'validation_accuracy': result['validation_accuracy'],
        'validation_balanced_accuracy': result['validation_balanced_accuracy'],
        'validation_balanced_loss': result['validation_balanced_loss'],
        'validation_class_counts': result['validation_class_counts'],
    }, indent=2))
    torch.save({
        'state_dict': {key: value.cpu() for key, value in model.state_dict().items()},
        'config': config, 'classes': result['classes'], 'input_size': input_size,
        'split_indices': {key: torch.as_tensor(value) for key, value in result['split_indices'].items()},
        'selected_epoch': result['selected_epoch'],
    }, output / f'{name}_model.pt')
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(result['history']['train_loss']) + 1)
    axes[0].plot(epochs, result['history']['train_loss'], label='Training')
    axes[0].plot(epochs, result['history']['validation_loss'], label='Validation')
    axes[0].set(xlabel='Epoch', ylabel='Cross-entropy + first-layer L2')
    axes[0].legend()
    axes[1].plot(epochs, result['history']['validation_accuracy'])
    axes[1].plot(epochs, result['history']['validation_balanced_accuracy'], label='Class-balanced')
    axes[1].legend(['Overall', 'Class-balanced'])
    axes[1].set(xlabel='Epoch', ylabel='Validation accuracy')
    figure.tight_layout()
    figure.savefig(output / f'{name}_curves.png')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['cora', 'citeseer', 'pubmed', 'all'])
    parser.add_argument('--hidden-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--learning-rate', type=float, default=0.01)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--selection-metric', choices=['loss', 'balanced_loss', 'balanced_accuracy'], default='loss')
    parser.add_argument('--validation-size', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--split-seed', type=int)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--check-data', action='store_true')
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--data-dir')
    parser.add_argument('--output-dir')
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else [args.seed]
    if any(seed < 0 for seed in seeds) or (args.split_seed is not None and args.split_seed < 0):
        parser.error('Seeds must be nonnegative.')
    if len(set(seeds)) != len(seeds):
        parser.error('Use distinct run seeds.')
    if min(args.epochs, args.hidden_size, args.validation_size, args.threads) < 1 or args.patience < 0:
        parser.error('Sizes, epochs, and thread count must be positive; patience must be nonnegative.')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Learning rate must be finite and positive.')
    if not 0 <= args.dropout < 1 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('Use dropout in [0, 1) and finite, nonnegative weight decay.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this Python environment.')
    torch.set_num_threads(args.threads)
    project_root = Path(__file__).resolve().parents[2]
    data_root = Path(args.data_dir) if args.data_dir else project_root / 'data' / 'stage_5_data'
    datasets = ['cora', 'citeseer', 'pubmed'] if args.dataset == 'all' else [args.dataset]
    output = None
    if not args.check_data:
        output_root = Path(args.output_dir) if args.output_dir else project_root / 'result' / 'stage_5_result'
        output = output_root / datetime.now().strftime('gcn_v3_%Y%m%d_%H%M%S_%f')
        output.mkdir(parents=True)
    summary = {
        'torch_version': torch.__version__, 'config': vars(args),
        'comparison': 'fixed split, varying initializations' if args.split_seed is not None
                      else 'varying splits and initializations',
        'datasets': {},
    }
    for dataset_name in datasets:
        first_split_seed = args.split_seed if args.split_seed is not None else seeds[0]
        loader = Dataset_Loader(dataset_name, seed=first_split_seed, validation_size=args.validation_size)
        loader.dataset_source_folder_path = data_root / dataset_name
        data = loader.load()
        graph = data['graph']
        if args.check_data:
            print(f'{dataset_name}: data loaded successfully; run the unit checks to verify invariants.')
            continue
        runs = []
        for seed in seeds:
            split_seed = args.split_seed if args.split_seed is not None else seed
            data['train_test_val'] = loader.make_split(graph['y'].numpy(), seed=split_seed)
            torch.manual_seed(seed)
            model = Method_GCN(
                'GCN', dataset_name, input_size=graph['X'].shape[1],
                num_classes=len(graph['classes']), hidden_size=args.hidden_size,
                max_epoch=args.epochs, learning_rate=args.learning_rate,
                dropout=args.dropout, weight_decay=args.weight_decay,
                device=args.device, patience=args.patience, selection_metric=args.selection_metric)
            model.data = data
            print(f'Running {dataset_name}, model seed {seed}, split seed {split_seed} on {args.device}', flush=True)
            result = model.run(validation_only=args.validation_only)
            metrics = {'validation_accuracy': result['validation_accuracy'],
                       'validation_balanced_accuracy': result['validation_balanced_accuracy']}
            if not args.validation_only:
                true, pred = result['true_y'], result['pred_y']
                metrics.update({
                    'accuracy': accuracy_score(true, pred),
                    'precision_weighted': precision_score(true, pred, average='weighted', zero_division=0),
                    'recall_weighted': recall_score(true, pred, average='weighted', zero_division=0),
                    'f1_weighted': f1_score(true, pred, average='weighted', zero_division=0),
                })
            result['metrics'] = metrics
            config = dict(vars(args), dataset=dataset_name, seed=seed, split_seed=split_seed)
            name = f'{dataset_name}_seed{seed}_split{split_seed}'
            save_run(output, name, result, model, config, graph['X'].shape[1])
            runs.append({'seed': seed, 'split_seed': split_seed, 'metrics': metrics,
                         'selected_epoch': result['selected_epoch'], 'stopped_epoch': result['stopped_epoch']})
            print(json.dumps(runs[-1], indent=2), flush=True)
        score_key = ('validation_balanced_accuracy' if args.selection_metric != 'loss'
                     else 'validation_accuracy') if args.validation_only else 'accuracy'
        scores = np.asarray([run['metrics'][score_key] for run in runs])
        standard_error = float(scores.std(ddof=1) / np.sqrt(len(scores))) if len(scores) > 1 else None
        summary['datasets'][dataset_name] = {
            'runs': runs, 'score': score_key, 'mean': float(scores.mean()),
            'standard_error': standard_error,
        }
        (output / 'summary.json').write_text(json.dumps(summary, indent=2))
        suffix = f' +/- {100 * standard_error:.2f}% SE' if standard_error is not None else ''
        print(f'{dataset_name}: mean {score_key} = {100 * scores.mean():.2f}%{suffix}', flush=True)
    if output is not None:
        print(f'Saved outputs to {output}', flush=True)


if __name__ == '__main__':
    main()
