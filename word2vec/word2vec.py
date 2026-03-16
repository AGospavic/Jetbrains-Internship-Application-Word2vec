import numpy as np
import pandas as pd

import constants

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

class Word2vec:
    def __init__(self):
        self.data = self.read_data(constants.datafile)
        self.words_splitted = self.split_data()
        self.vocabulary = self.create_vocabulary()
        self.word_idx = {w : i for i, w in enumerate(self.vocabulary)}
        self.d = constants.d
        self.V = len(self.vocabulary)
        self.rng = np.random.default_rng()
        self.W_in = self.rng.standard_normal((self.V, self.d))
        self.W_out = self.rng.standard_normal((self.V, self.d))
        self.epochs = constants.epochs
        self.c = constants.c
        self.lr = constants.lr
        self.negative_samples = constants.negative_samples
        self.train_model()

    def read_data(self, datafile : str) -> list[str]:
        with open(datafile, "r", encoding='utf-8') as file:
            data = file.read()
        data = data.lower()
        for old, new in constants.special_characters_adjustment.items():
            data = data.replace(old, new)
        text_lines = data.splitlines()
        return text_lines
    
    def split_data(self):
        words_splitted = [text.split() for text in self.data]
        return words_splitted

    def create_vocabulary(self) -> set[str]:
        vocabulary = set()
        for text in self.words_splitted:
            vocabulary.update(text)
        return sorted(vocabulary)

    def train_model(self):
        for epoch in range(self.epochs):
            for text in self.words_splitted:
                for i in range(len(text)):
                    for j in range(max(0, i - self.c), min(len(text), i + self.c + 1)):
                        if i != j:
                            input = self.word_idx[text[i]]
                            output = self.word_idx[text[j]]

                            score = sigmoid(self.W_in[input] @ self.W_out[output])
                            gradient = score - 1
                            v_in = self.W_in[input].copy()
                            v_out = self.W_out[output].copy()
                            self.W_in[input] -= self.lr * gradient * v_out
                            self.W_out[output] -= self.lr * gradient * v_in

                            negatives = self.rng.integers(0, self.V, size=self.negative_samples)
                            scores = sigmoid(self.W_in[input] @ self.W_out[negatives].T)
                            gradients = scores
                            v_in = self.W_in[input].copy()
                            v_out_neg = self.W_out[negatives].copy()
                            self.W_out[negatives] -= self.lr * gradients[:, None] * v_in
                            self.W_in[input] -= self.lr * np.sum(gradients[:, None] * v_out_neg, axis=0)

model = Word2vec()