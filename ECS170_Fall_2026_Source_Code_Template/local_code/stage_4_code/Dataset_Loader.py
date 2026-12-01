'''
Dataset loader for Text Data
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

import re
from collections import Counter
from pathlib import Path
import numpy as np
from local_code.base_class.dataset import dataset


class Dataset_Loader(dataset):
    def __init__(self, dName=None, dDescription=None,
                 max_vocab_size=30000, max_length=300):
        super().__init__(dName, dDescription)
        self.max_vocab_size = max_vocab_size
        self.max_length = max_length
        self.word_to_id = {'<PAD>': 0, '<UNK>': 1}

    @staticmethod
    def _tokenize(text):
        return re.findall(r"[a-z0-9']+", text.lower())

    def _read_split(self, split_name):
        split_folder = Path(self.dataset_source_folder_path) / split_name
        texts = []
        labels = []

        for sentiment, label in (('neg', 0), ('pos', 1)):
            sentiment_folder = split_folder / sentiment
            for file_path in sorted(sentiment_folder.glob('*.txt')):
                text = file_path.read_text(encoding='utf-8', errors='replace')
                texts.append(self._tokenize(text))
                labels.append(label)

        return texts, np.asarray(labels, dtype=np.int64)

    def _build_vocabulary(self, training_texts):
        word_counts = Counter(word for review in training_texts for word in review)
        vocabulary = word_counts.most_common(self.max_vocab_size - 2)
        self.word_to_id.update({word: index + 2 for index, (word, _) in enumerate(vocabulary)})

    def _encode(self, texts):
        encoded = np.zeros((len(texts), self.max_length), dtype=np.int64)
        for row, review in enumerate(texts):
            word_ids = [self.word_to_id.get(word, 1) for word in review[:self.max_length]]
            encoded[row, :len(word_ids)] = word_ids
        return encoded

    def load(self):
        train_texts, train_y = self._read_split('train')
        test_texts, test_y = self._read_split('test')

        if not train_texts or not test_texts:
            raise ValueError(
                'No reviews found.'
                'classification dataset is extracted under train/pos, train/neg, '
                'test/pos, and test/neg.'
            )

        self._build_vocabulary(train_texts)
        train_x = self._encode(train_texts)
        test_x = self._encode(test_texts)

        print(f'Loaded {len(train_y)} training and {len(test_y)} test reviews.')
        print(f'Vocabulary size: {len(self.word_to_id)}; sequence length: {self.max_length}.')

        return {
            'train': {'X': train_x, 'y': train_y},
            'test': {'X': test_x, 'y': test_y},
            'word_to_id': self.word_to_id,
        }
