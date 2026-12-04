import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_history(path):
    text = Path(path).read_text(encoding='utf-8-sig', errors='replace')
    pattern = (r'Epoch (\d+)/\d+ train_loss=([\d.eE+-]+) '
               r'val_loss=([\d.eE+-]+) val_next_word_accuracy=([\d.eE+-]+)%')
    history = [
        {'epoch': int(epoch), 'train_loss': float(train),
         'validation_loss': float(validation), 'validation_accuracy': float(accuracy) / 100}
        for epoch, train, validation, accuracy in re.findall(pattern, text)
    ]
    if not history:
        raise ValueError('No generation training epochs were found in this log.')
    epochs = [row['epoch'] for row in history]
    if len(set(epochs)) != len(epochs):
        raise ValueError('The log contains repeated epochs from more than one run.')
    restored = re.search(r'Restored epoch (\d+) with validation loss', text)
    return history, int(restored.group(1)) if restored else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('log', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    history, restored_epoch = read_history(args.log)
    output = args.output or args.log.with_name(args.log.stem + '_learning_curve.png')
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [row['epoch'] for row in history]
    axes[0].plot(epochs, [row['train_loss'] for row in history], label='Training')
    axes[0].plot(epochs, [row['validation_loss'] for row in history], label='Validation')
    if restored_epoch is not None:
        axes[0].axvline(restored_epoch, linestyle=':', color='gray', label='Restored epoch')
    axes[0].set(xlabel='Epoch', ylabel='Cross-entropy per non-padding target token')
    axes[0].legend()
    axes[1].plot(epochs, [row['validation_accuracy'] for row in history])
    axes[1].set(xlabel='Epoch', ylabel='Validation next-token accuracy')
    figure.tight_layout()
    figure.savefig(output)
    plt.close(figure)
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
