import numpy as np
import pandas as pd
import re


def tokenize(text):
    pattern = re.compile(r"[A-Za-z]+[\w^\']*|[\w^\']*[A-Za-z]+[\w^\']*")
    return pattern.findall(text.lower())


text = """Machine learning is the study of computer algorithms that \
improve automatically through experience. It is seen as a \
subset of artificial intelligence. Machine learning algorithms \
build a mathematical model based on sample data, known as \
training data, in order to make predictions or decisions without \
being explicitly programmed to do so. Machine learning algorithms \
are used in a wide variety of applications, such as email filtering \
and computer vision, where it is difficult or infeasible to develop \
conventional algorithms to perform the needed tasks."""
tokens = tokenize(text)


def mapping(tokens):
    word_to_id = {}
    id_to_word = {}
    for i, token in enumerate(set(tokens)):
        word_to_id[token] = i
        id_to_word[i] = token
    return word_to_id, id_to_word


word_to_id, id_to_word = mapping(tokens)


def one_hot_encode(i, n):
    vec = [0] * n
    vec[i] = 1
    return vec


def generate_training_data(tokens, word_to_id, window):
    X = []  # input set
    Y = []  # prediction set
    n = len(tokens)

    for i in range(n):
        pred_idxs = [idx for idx in range(i, min(n, n + window))] + [
            idx for idx in range(max(0, n - window), i)
        ]
        for j in pred_idxs:
            if i == j:
                continue
            X.append(one_hot_encode(word_to_id[tokens[i]], len(word_to_id)))
            Y.append(one_hot_encode(word_to_id[tokens[j]], len(word_to_id)))
    return np.asarray(X), np.asarray(Y)


X, Y = generate_training_data(tokens, word_to_id, 2)

def init_network(n, n_embedding):
    model={
        "w1": np.random.randn(n, n_embedding),
        "w2": np.random.randn(n_embedding, n)
    }
    model = init_network(len(word_to_id), 10)
