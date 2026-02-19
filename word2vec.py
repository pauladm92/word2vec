import numpy as np
import pandas as pd
import re

np.random.seed(42)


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

print(tokens)


def mapping(tokens):
    word_to_id = {}
    id_to_word = {}
    for i, token in enumerate(set(tokens)):
        word_to_id[token] = i
        id_to_word[i] = token
    return word_to_id, id_to_word


word_to_id, id_to_word = mapping(tokens)
print(word_to_id)


def one_hot_encode(i, n):
    vec = [0] * n
    vec[i] = 1
    return vec


def generate_training_data(tokens, word_to_id, window):
    X = []  # input set
    Y = []  # prediction set
    n = len(tokens)

    for i in range(n):
        start = max(0, i - window)
        end = min(n, i + window + 1)
        for j in range(start, end):
            if i == j:  # Skip the word itself
                continue
            X.append(one_hot_encode(word_to_id[tokens[i]], len(word_to_id)))
            Y.append(one_hot_encode(word_to_id[tokens[j]], len(word_to_id)))
    return np.asarray(X), np.asarray(Y)


X, Y = generate_training_data(tokens, word_to_id, 2)


def init_network(n, n_embedding):
    model = {
        "w1": np.random.randn(n, n_embedding),
        "w2": np.random.randn(n_embedding, n),
    }
    return model


model = init_network(len(word_to_id), 10)

## FORWARD PROPAGATION


def softmax(X):
    vec = []
    for x in X:
        exp = np.exp(x)
        vec.append(exp / exp.sum())
    return vec


def forward(model, X, return_cache=True):
    matrices = {}
    matrices["a1"] = X @ model["w1"]
    matrices["a2"] = matrices["a1"] @ model["w2"]
    matrices["z"] = softmax(matrices["a2"])
    if not return_cache:
        return matrices["z"]
    return matrices


def cross_entropy(z, y):
    return -np.sum(np.log(z) * y)


def backward(model, X, Y, alpha):
    cache = forward(model, X)
    da2 = cache["z"] - Y  # Calculate the error in prediction
    dw2 = cache["a1"].T @ da2  # Shift the weights in the direction of true vector
    da1 = da2 @ model["w2"].T
    dw1 = X.T @ da1
    model["w1"] -= alpha * dw1
    model["w2"] -= alpha * dw2
    return cross_entropy(cache["z"], Y)


def get_embedding(model, word):
    try:
        idx = word_to_id[word]
    except KeyError:
        print("`word` not in corpus")
    one_hot = one_hot_encode(idx, len(word_to_id))
    return forward(model, one_hot)["a1"]


print(get_embedding(model, "machine"))
