"""Minimal example containing intentional scientific silent bugs for demo auditing."""

import numpy as np


def log_prob_metric(probs):
    # Unguarded log(0) -> -inf / NaN
    return np.log(probs)


def mse_loss(pred, target):
    # Potential implicit (B, 1) - (B,) -> (B, B) broadcasting
    diff = pred - target
    return diff ** 2


def leaky_pipeline(X, y, scaler, train_test_split):
    # Pre-split fit leaks validation/test statistics into training
    X_scaled = scaler.fit_transform(X)
    return train_test_split(X_scaled, y, test_size=0.2)


def sample_noise():
    # Unseeded global NumPy RNG call
    return np.random.randn(4, 4)
