
'''
Dataset Gen reads in Joke Column
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD


import csv
import random
import re
from collections import Counter
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

PAD_ID = 0
UNK_ID = 1
EOS_ID = 2


def tokenize(text):
    text = re.sub(r"(?:https?://|www\.)\S+", "", text, flags=re.IGNORECASE)
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*|[.!?,]", text.lower())

def collate_jokes(batch):
    inputs, targets = zip(*batch)
    return (
        pad_sequence(inputs, batch_first=True, padding_value=PAD_ID),
        pad_sequence(targets, batch_first=True, padding_value=PAD_ID),
    )


def load_generation_data(path, batch_size=64, seed=42):
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        jokes = [
            (row["Joke"], tokenize(row["Joke"]))
            for row in rows
            if row.get("Joke")
        ]

    jokes = [(text, words) for text, words in jokes if len(words) >= 2]
    if len(jokes) < 2:
        raise ValueError("The dataset needs at least two usable jokes.")

    random.Random(seed).shuffle(jokes)
    validation_size = max(1, len(jokes) // 10)
    validation_jokes = jokes[:validation_size]
    train_jokes = jokes[validation_size:]

    word_counts = Counter(word for _, words in train_jokes for word in words)
    word_to_id = {"<PAD>": PAD_ID, "<UNK>": UNK_ID, "<EOS>": EOS_ID}
    for word, _ in word_counts.most_common():
        word_to_id[word] = len(word_to_id)

    def encode(joke_list):
        examples = []
        for _, words in joke_list:
            ids = [word_to_id.get(word, UNK_ID) for word in words] + [EOS_ID]
            inputs = torch.tensor(ids[:-1], dtype=torch.long)
            targets = torch.tensor(ids[1:], dtype=torch.long)
            examples.append((inputs, targets))
        return examples

    train_loader = DataLoader(
        encode(train_jokes),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_jokes,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        encode(validation_jokes),
        batch_size=batch_size,
        collate_fn=collate_jokes,
    )

    return train_loader, validation_loader, word_to_id, train_jokes