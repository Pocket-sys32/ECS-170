'''
Trains gen model
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import re
from copy import deepcopy
import torch
from torch import nn
from local_code.stage_4_code.Dataset_Generation import (
    EOS_ID,
    PAD_ID,
    UNK_ID,
    tokenize,
)


class JokeGenerator(nn.Module):
    def __init__(self, vocab_size, cell_type="rnn", embedding_dim=50,
                 hidden_size=128):
        super().__init__()
        recurrent_layers = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}
        recurrent_layer = recurrent_layers[cell_type]

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.recurrent = recurrent_layer(
            embedding_dim, hidden_size, num_layers=1, batch_first=True
        )
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, token_ids, hidden=None):
        states, hidden = self.recurrent(self.embedding(token_ids), hidden)
        return self.output(states), hidden


def train_model(model, train_loader, validation_loader, epochs=20):
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_loss = float("inf")
    best_epoch = 0
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_tokens = 0

        for inputs, targets in train_loader:
            token_count = targets.ne(PAD_ID).sum().item()
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            logits, _ = model(inputs)
            loss = criterion(logits.transpose(1, 2), targets)
            (loss / token_count).backward()
            optimizer.step()

            train_loss += loss.item()
            train_tokens += token_count

        model.eval()
        validation_loss = 0.0
        validation_tokens = 0
        validation_correct = 0

        with torch.no_grad():
            for inputs, targets in validation_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                logits, _ = model(inputs)
                mask = targets.ne(PAD_ID)

                validation_loss += criterion(logits.transpose(1, 2), targets).item()
                validation_tokens += mask.sum().item()
                validation_correct += ((logits.argmax(dim=-1) == targets) & mask).sum().item()

        average_loss = validation_loss / validation_tokens
        accuracy = validation_correct / validation_tokens
        print(
            f"Epoch {epoch}/{epochs} "
            f"train_loss={train_loss / train_tokens:.4f} "
            f"val_loss={average_loss:.4f} "
            f"val_next_word_accuracy={accuracy:.2%}",
            flush=True,
        )

        if average_loss < best_loss:
            best_loss = average_loss
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    print(f"Restored epoch {best_epoch} with validation loss {best_loss:.4f}.")


@torch.no_grad()
def generate(model, word_to_id, prompt, max_new_words=30, temperature=0.6,
             candidate_count=16):
    model.eval()
    prompt_words = tokenize(prompt)
    if len(prompt_words) != 3 or not all(word[0].isalnum() for word in prompt_words):
        raise ValueError("The prompt must tokenize to exactly three words.")
    if temperature <= 0 or candidate_count < 1 or max_new_words < 1:
        raise ValueError("Temperature, candidate count, and word limit must be positive.")

    device = next(model.parameters()).device
    id_to_word = {index: word for word, index in word_to_id.items()}
    prompt_ids = [word_to_id.get(word, UNK_ID) for word in prompt_words]
    prompt_logits, prompt_hidden = model(torch.tensor([prompt_ids], device=device))
    punctuation = {".", "!", "?", ","}
    question_prompt = prompt_words[0] in {"what", "why", "how", "who", "where", "when"}
    best_score = float("-inf")
    best_words = prompt_words

    for _ in range(candidate_count):
        words = prompt_words.copy()
        logits, hidden = prompt_logits, prompt_hidden
        log_probs = []
        ended = False

        for step in range(max_new_words):
            scores = logits[0, -1] / temperature
            scores[[PAD_ID, UNK_ID]] = float("-inf")
            if step < 5:
                scores[EOS_ID] = float("-inf")
            if words[-1] in punctuation:
                for mark in punctuation:
                    if mark in word_to_id:
                        scores[word_to_id[mark]] = float("-inf")

            top_scores, top_ids = scores.topk(min(20, scores.numel()))
            sample = torch.multinomial(top_scores.softmax(dim=-1), 1).item()
            next_id = top_ids[sample].item()
            log_probs.append(scores.log_softmax(dim=-1)[next_id].item())

            if next_id == EOS_ID:
                ended = True
                break

            words.append(id_to_word[next_id])
            logits, hidden = model(
                torch.tensor([[next_id]], device=device), hidden
            )

        continuation = words[len(prompt_words):]
        lexical_words = [word for word in words if word[0].isalnum()]
        pairs = list(zip(lexical_words, lexical_words[1:]))
        repeated_pairs = len(pairs) - len(set(pairs))
        consecutive_repeats = sum(first == second for first, second in pairs)
        score = sum(log_probs) / len(log_probs)
        score -= 0.5 * repeated_pairs + 0.5 * consecutive_repeats
        if not ended:
            score -= 0.5
        if words[-1] not in {".", "!", "?"}:
            score -= 0.5
        if question_prompt:
            answer = continuation[continuation.index("?") + 1:] if "?" in continuation else []
            answer_words = sum(word[0].isalnum() for word in answer)
            if answer_words < 3 or words[-1] not in {".", "!"}:
                score -= 0.75

        if score > best_score:
            best_score = score
            best_words = words

    return re.sub(r"\s+([.!?,])", r"\1", " ".join(best_words))
