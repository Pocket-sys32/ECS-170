'''
Concrete MethodRNN class for a specific learning of text
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import argparse
from pathlib import Path

import torch
from local_code.stage_4_code.Dataset_Loader import Dataset_Loader
from local_code.stage_4_code.Method_LSTM import Method_LSTM
from local_code.stage_4_code.Setting_PreSplit import Setting_PreSplit
from local_code.stage_4_code.Evaluate_Metrics import Evaluate_Metrics
from local_code.stage_1_code.Result_Saver import Result_Saver

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--mean-max", action="store_true")
    parser.add_argument("--best-validation", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--interlayer-dropout", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.require_cuda and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    if args.num_layers < 1:
        parser.error("--num-layers must be at least 1")
    if args.max_length < 1:
        parser.error("--max-length must be at least 1")
    if not 0 < args.learning_rate < float("inf"):
        parser.error("--learning-rate must be finite and positive")
    if not 0 <= args.interlayer_dropout < 1:
        parser.error("--interlayer-dropout must be in [0, 1)")
    if args.interlayer_dropout and args.num_layers < 2:
        parser.error("--interlayer-dropout requires at least two layers")
    if not 0 <= args.weight_decay < float("inf"):
        parser.error("--weight-decay must be finite and nonnegative")

    project_root = Path(__file__).resolve().parents[2]
    result_folder = project_root / "result" / "stage_4_result"
    result_folder.mkdir(parents=True, exist_ok=True)
    result_name = "lstm"
    if args.num_layers != 1 or args.mean_max or args.best_validation:
        result_name = f"lstm_{args.num_layers}layer"
    if args.mean_max:
        result_name += "_meanmax"
    if args.best_validation:
        result_name += "_bestval"
    if args.require_cuda:
        result_name += "_cuda"
    if args.seed is not None:
        result_name += f"_seed{args.seed}"
    if args.interlayer_dropout:
        result_name += f"_drop{args.interlayer_dropout:g}"
    if args.weight_decay:
        result_name += f"_wd{args.weight_decay:g}"
    if args.max_length != 300:
        result_name += f"_len{args.max_length}"
    if args.learning_rate != 0.001:
        result_name += f"_lr{args.learning_rate:g}"
    if result_name != "lstm":
        index = 1
        base_name = result_name
        while (
            (result_folder / f"{result_name}_learning_curve.png").exists()
            or (result_folder / f"{result_name}_predictions_None").exists()
        ):
            index += 1
            result_name = f"{base_name}_run{index}"

    dataset_obj = Dataset_Loader(
        "IMDb",
        "Movie review sentiment classification",
        max_vocab_size=30000,
        max_length=args.max_length,
    )
    dataset_obj.dataset_source_folder_path = str(
        project_root / "data" / "stage_4_data"
        / "stage_4_data" / "text_classification"
    )

    method_obj = Method_LSTM(
        "RNN",
        "Movie review classifier",
        vocab_size=30000,
        embedding_dim=50,
        hidden_size=128,
        max_epoch=5,
        learning_rate=args.learning_rate,
        batch_size=64,
        learning_curve_path=str(result_folder / f"{result_name}_learning_curve.png"),
        num_layers=args.num_layers,
        mean_max_pooling=args.mean_max,
        select_best_epoch=args.best_validation,
        interlayer_dropout=args.interlayer_dropout,
        weight_decay=args.weight_decay,
    )

    method_obj.glove_path = (
            project_root / "data" / "stage_4_data" / "wiki_giga_2024_50_MFT20_vectors_seed_123_alpha_0.75_eta_0.075_combined.txt"
    )

    result_obj = Result_Saver("RNN results", "")
    result_obj.result_destination_folder_path = str(result_folder) + "/"
    result_obj.result_destination_file_name = f"{result_name}_predictions"

    evaluate_obj = Evaluate_Metrics("Classification metrics", "")

    setting_obj = Setting_PreSplit("Pre-split text classification", "")
    setting_obj.prepare(
        dataset_obj, method_obj, result_obj, evaluate_obj
    )

    print(f"Starting {args.num_layers}-layer LSTM training on {method_obj.device}...", flush=True)
    if args.validation_only:
        method_obj.data = dataset_obj.load()
        result = method_obj.run(validation_only=True)
        epoch = result["selected_epoch"]
        accuracy = result["history"]["validation_accuracy"][epoch - 1]
        print(f"Selected validation accuracy: {accuracy:.4f} (epoch {epoch})", flush=True)
    else:
        setting_obj.load_run_save_evaluate()


if __name__ == "__main__":
    main()