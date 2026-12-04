# Stage 5 GCN setup and experiments

Stage 5 uses one graph per dataset. We use the paper features and citation links to learn node embeddings, then predict the paper class. Training uses only the training-node labels, while message passing uses the features and links of the full graph. This is transductive node classification.

## Setup

Use the Python 3.12 environment from the Stage 4 setup, or create a new one. Run all commands from `ECS170_Fall_2026_Source_Code_Template`.

```powershell
python -m pip install -r requirements-stage5.txt
```

For an NVIDIA GPU, install the CUDA build before the requirements:

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-stage5.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Do not carry over a `PYTHONPATH` pointing at an older experimental PyTorch folder. The [PyTorch installation guide](https://pytorch.org/get-started/locally/) lists platform and driver requirements.

Extract the supplied zip so these files exist:

```text
data/stage_5_data/cora/node
data/stage_5_data/cora/link
data/stage_5_data/citeseer/node
data/stage_5_data/citeseer/link
data/stage_5_data/pubmed/node
data/stage_5_data/pubmed/link
```

No GloVe file or graph extension library is needed. The loader uses NumPy and SciPy for preprocessing, then PyTorch sparse tensors for graph propagation.

## Check the data and code

```powershell
python -m script.stage_5_script.script_gcn all --check-data
python -m unittest script.stage_5_script.test_gcn -v
```

The tests check the graph shapes, feature normalization, symmetric adjacency, class-balanced splits, repeatable sampling, first-layer regularization, validation checkpoint restoration, early stopping, and that changing test labels cannot change training.

For a short training and output-saving check:

```powershell
python -u -m script.stage_5_script.script_gcn all --epochs 3 --patience 0
```

Add `--device cuda` to check GPU training too. Three epochs are only a smoke test, not the scores to use in the report.

## Required splits

The instructor's loader originally contained example index ranges. This version follows the dataset README instead:

| Dataset | Nodes | Features | Classes | Training | Testing | Validation |
|---|---:|---:|---:|---:|---:|---:|
| Cora | 2708 | 1433 | 7 | 140 | 1050 | 500 |
| Citeseer | 3312 | 3703 | 6 | 120 | 1200 | 500 |
| Pubmed | 19717 | 500 | 3 | 60 | 600 | 500 |

Training has 20 nodes per class. Testing has 150 per class for Cora and 200 per class for Citeseer and Pubmed. Validation is our choice of 500 nodes sampled from the remaining nodes. The three sets never overlap. The remaining nodes still participate in graph propagation, but their labels are not used for weight updates.

The supplied Citeseer graph differs slightly in size from the paper's graph, and our test counts follow the assignment rather than the paper's 1000-node test set. The paper is a performance reference rather than an identical-data experiment.

## Model settings

The baseline has two GCN layers with 16 hidden units, ReLU, Xavier/Glorot initialization, and dropout of 0.5 on both input features and hidden activations. Features are row-normalized, citation links are made undirected, self-connections are added, and the adjacency is normalized as `D^(-1/2) (A + I) D^(-1/2)` using degrees after adding self-connections.

Training uses Adam with learning rate 0.01. L2 regularization is `0.5 * 0.0005 * sum(first_layer_weights ** 2)`, with no L2 penalty on the second layer. The maximum is 200 epochs, with early stopping after 10 epochs without improvement in validation loss. Validation loss includes the same first-layer L2 term as training loss. The best validation-loss checkpoint is restored before test evaluation. The history also records cross-entropy separately.

These settings follow the main choices in the [GCN paper](https://arxiv.org/pdf/1609.02907), with the assignment's required splits and a conventional patience-based stopping rule. They are not a promise of identical scores.

## Run the experiments

One baseline run on each dataset:

```powershell
python -u -m script.stage_5_script.script_gcn all --seed 42
```

Ten random splits and initializations, reporting mean test accuracy and standard error:

```powershell
python -u -m script.stage_5_script.script_gcn all --seeds 0 1 2 3 4 5 6 7 8 9
```

Each seed controls its model initialization and its train/validation/test split. This is the closest comparison here to the paper's random-split row, subject to the dataset and test-size differences above. The reference accuracies are Citeseer 67.9%, Cora 80.1%, and Pubmed 78.9%; the paper's plus/minus values are standard errors, not pass/fail limits for a single run.

To study initialization changes on one fixed split instead:

```powershell
python -u -m script.stage_5_script.script_gcn all --seeds 0 1 2 3 4 --split-seed 42
```

All commands default to CPU. Add `--device cuda` to use a CUDA-enabled environment. CPU is sufficient for these graphs.

## Configuration comparisons

Use validation results when choosing configurations. For example, compare 16 and 32 hidden units on the same split without calculating test metrics:

```powershell
python -u -m script.stage_5_script.script_gcn cora --seed 42 --split-seed 42 --validation-only
python -u -m script.stage_5_script.script_gcn cora --hidden-size 32 --seed 42 --split-seed 42 --validation-only
```

After choosing the settings, run the selected configuration without `--validation-only` for final test evaluation. Keep the same seeds and splits across configuration comparisons. Do not keep changing splits or settings just to improve the observed test score.

## Saved outputs

Each training command creates a new timestamped folder under `result/stage_5_result`. It contains per-run predictions, node embeddings, split indices, configuration, selected epoch, four weighted classification metrics, model checkpoints, and learning curves. Validation-only runs omit test predictions and metrics. `summary.json` records the individual runs and mean/standard error across seeds. Standard error is omitted for a single run.

Use `--output-dir` to change the output root or `--data-dir` to point to another directory containing the three dataset folders. Use `--patience 0` to disable early stopping. The saved curves use the actual number of epochs completed.

The report should include the model architecture, split policy, hyperparameters, loss curves, test metrics, and configuration comparisons. Document dataset differences and repeated-run settings when comparing against the paper. Keep the report within the five-page limit.

## Verified baseline

The eight unit checks passed, the full seed-42 CPU runs completed on all datasets, and the ten-split GPU command above completed all 30 runs with exit code 0. Verification used Windows, Python 3.12.14, PyTorch 2.11.0+cu128, and an RTX 3070. Saved checkpoints were loaded again and saved predictions were checked against the summary metrics.

| Dataset | Ten-split mean accuracy | Standard error | Paper reference mean |
|---|---:|---:|---:|
| Cora | 81.45% | 0.56 percentage points | 80.1% |
| Citeseer | 66.53% | 0.51 percentage points | 67.9% |
| Pubmed | 79.50% | 0.94 percentage points | 78.9% |

These are the observed runs, not guaranteed scores for another runtime. Citeseer is still 1.37 percentage points below the reference mean. The full per-run metrics and configurations are in `result/stage_5_result/gcn_v2_20261203_212404_913574/summary.json` for this verification run.
