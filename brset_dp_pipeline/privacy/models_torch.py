"""PyTorch model architectures for Track 1 (formal DP-SGD).

Deliberately simple and Opacus-compatible: no BatchNorm (per-sample
gradient computation is incompatible with batch statistics -- see
opacus.validators.ModuleValidator), no other stateful/cross-sample
layers.
"""

import torch.nn as nn


def build_logistic_model(n_features: int) -> nn.Module:
    """A linear model: one nn.Linear layer producing 2 class logits --
    structurally equivalent to multinomial logistic regression."""
    return nn.Linear(n_features, 2)


def build_mlp_model(n_features: int, hidden_size: int = 16) -> nn.Module:
    """A non-linear multilayer perceptron: one hidden layer, ReLU."""
    return nn.Sequential(
        nn.Linear(n_features, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, 2),
    )
