import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

OUT = Path(__file__).resolve().parent
STEPS, LR, BATCH = 1000, 0.2, 32
SEEDS = [11, 22, 33, 44, 55]
NAMES = ["Constant", "Linear", "Cosine"]


def rate(name, completed):
    progress = completed / STEPS
    if name == "Constant":
        return LR
    if name == "Linear":
        return LR * (1 - progress)
    return LR * (1 + np.cos(np.pi * progress)) / 2


def forward(x, weights):
    w, b, v, c = weights
    hidden = np.tanh(x @ w + b)
    logits = hidden @ v + c
    logits -= logits.max(axis=1, keepdims=True)
    log_prob = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))

    return hidden, log_prob


def metrics(x, y, weights):
    _, log_prob = forward(x, weights)
    loss = -log_prob[np.arange(len(y)), y].mean()
    accuracy = (log_prob.argmax(axis=1) == y).mean()

    return loss, accuracy


def train():
    x, y = load_digits(return_X_y=True)
    x /= 16
    pool, test = train_test_split(np.arange(len(y)), test_size=360, stratify=y, random_state=2026)
    train_idx, val = train_test_split(pool, test_size=270, stratify=y[pool], random_state=2026)

    with (OUT / "history.csv").open("w", newline="") as hist, (OUT / "final.csv").open("w", newline="") as final:
        history, summary = csv.writer(hist), csv.writer(final)
        history.writerow(["seed", "schedule", "completed", "validation_loss"])
        summary.writerow(["seed", "schedule", "validation_loss", "test_loss", "test_accuracy"])

        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            initial = [rng.normal(0, 1 / 8, (64, 32)), np.zeros(32), rng.normal(0, 1 / np.sqrt(32), (32, 10)),
                       np.zeros(10)]
            batches = rng.choice(train_idx, (STEPS, BATCH), replace=True)

            for name in NAMES:
                weights = [part.copy() for part in initial]
                w, b, v, c = weights
                history.writerow([seed, name, 0, metrics(x[val], y[val], weights)[0]])

                for t, idx in enumerate(batches):
                    hidden, log_prob = forward(x[idx], weights)
                    delta = np.exp(log_prob)
                    delta[np.arange(BATCH), y[idx]] -= 1
                    delta /= BATCH
                    back = (delta @ v.T) * (1 - hidden ** 2)
                    step = rate(name, t)
                    w -= step * (x[idx].T @ back)
                    b -= step * back.sum(axis=0)
                    v -= step * (hidden.T @ delta)
                    c -= step * delta.sum(axis=0)

                    if (t + 1) % 10 == 0:
                        val_loss = metrics(x[val], y[val], weights)[0]
                        history.writerow([seed, name, t + 1, val_loss])

                summary.writerow([seed, name, val_loss, *metrics(x[test], y[test], weights)])


if __name__ == "__main__":
    train()