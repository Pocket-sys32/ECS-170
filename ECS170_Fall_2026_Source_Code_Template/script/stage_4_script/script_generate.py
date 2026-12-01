'''
Generate
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import argparse
from pathlib import Path
import torch
from local_code.stage_4_code.Dataset_Generation import load_generation_data
from local_code.stage_4_code.Method_Generation import (
    JokeGenerator,
    generate,
    train_model,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["rnn", "gru", "lstm"], default="rnn")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    seed = 42
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    project_root = Path(__file__).resolve().parents[2]
    dataset_path = project_root / "data" / "stage_4_data" / "text_generation" / "data"

    train_loader, validation_loader, word_to_id, train_jokes = (
        load_generation_data(dataset_path, seed=seed)
    )

    model = JokeGenerator(len(word_to_id), cell_type=args.model).to(device)
    print(
        f"Training {args.model.upper()} on {device} with "
        f"{len(train_loader.dataset)} training jokes, "
        f"{len(validation_loader.dataset)} validation jokes, "
        f"and {len(word_to_id)} vocabulary entries.",
        flush=True,
    )
    train_model(model, train_loader, validation_loader, epochs=args.epochs)
    for prompt in ("what did the", "why did the", "i told my"):
        for seed in (42, 43, 44):
            torch.manual_seed(seed)
            output = generate(model, word_to_id, prompt, temperature=0.6)
            print(f"{prompt!r} | seed {seed} | {output}")

    original, words = next(
        (text, tokens)
        for text, tokens in train_jokes
        if len(tokens) >= 6 and all(token[0].isalnum() for token in tokens[:3])
    )
    prompt = " ".join(words[:3])


    # Use the same sampling seed for each model comparison.
    torch.manual_seed(seed)
    generated = generate(model, word_to_id, prompt)

    print(f"\nPrompt:    {prompt}")
    print(f"Original:  {original}")
    print(f"Generated: {generated}")


if __name__ == "__main__":
    main()