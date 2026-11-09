"""Readout heads: map molecule embeddings [batch, in_dim] to predictions [batch, n_targets].

To add a head, write a class taking (in_dim, n_targets, **options), register it in
READOUTS and add conf/readout/<name>.yaml. Use it with e.g. readout=<name>."""
from torch import nn
import torch

class LinearReadout(nn.Module):
    def __init__(self, in_dim, n_targets):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_targets)

    def forward(self, x):
        return self.linear(x)


class MLPReadout(nn.Module):
    """num_layers Linear layers (including the output layer) with ReLU and dropout."""

    def __init__(self, in_dim, n_targets, hidden_dim=512, num_layers=3, dropout=0.1):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*layers, nn.Linear(dims[-1], n_targets))

    def forward(self, x):
        return self.mlp(x)


class ResidualLayer(nn.Module):

    def __init__(self, dim: int, expansion: int = 2, dropout: float = 0.1):
        super().__init__()

        in_dim = expansion * dim

        self.layers = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, in_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(in_dim, dim),
            nn.Dropout(p=dropout),
        )

    def forward(self, x):
        return x + 0.1 * self.layers(x)
    

class ResidualMLPReadout(nn.Module):
    def __init__(
        self,
        in_dim,
        n_targets,
        hidden_dim=512,
        num_layers=3,
        dropout=0.1,
        expansion=2,
    ):
        super().__init__()

        self.input = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
        )

        self.layers = nn.Sequential(*[
            ResidualLayer(
                hidden_dim,
                dropout=dropout,
                expansion=expansion
            )
            for _ in range(num_layers-1)
        ])

        self.output = nn.Sequential(
            nn.Linear(hidden_dim, n_targets),
        )

    def forward(self, x):
        x = self.input(x)
        x = self.layers(x)
        return self.output(x)


# class ResidualLayer(nn.Module):
#     def __init__(
#         self,
#         dim: int,
#         expansion: int = 2,
#         dropout: float = 0.1,
#         initial_scale: float = 0.1,
#     ):
#         super().__init__()

#         hidden_dim = dim * expansion

#         self.layers = nn.Sequential(
#             nn.LayerNorm(dim),
#             nn.Linear(dim, hidden_dim),
#             nn.GELU(),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_dim, dim),
#             nn.Dropout(dropout),
#         )

#         self.scale = nn.Parameter(
#             torch.full((dim,), initial_scale)
#         )

#     def forward(self, x):
#         return x + self.scale * self.layers(x)


# class ResidualMLPReadout(nn.Module):
#     def __init__(
#         self,
#         in_dim,
#         n_targets,
#         hidden_dim=512,
#         num_layers=3,
#         expansion=2,
#         dropout=0.1,
#         input_dropout=0.05,
#         initial_scale=0.1,
#     ):
#         super().__init__()

#         if num_layers < 1:
#             raise ValueError("num_layers must be at least 1")

#         self.input = nn.Sequential(
#             nn.Dropout(input_dropout),
#             nn.Linear(in_dim, hidden_dim),
#             nn.GELU(),
#         )

#         self.layers = nn.Sequential(*[
#             ResidualLayer(
#                 hidden_dim,
#                 expansion=expansion,
#                 dropout=dropout,
#                 initial_scale=initial_scale,
#             )
#             for _ in range(num_layers - 1)
#         ])

#         self.output = nn.Sequential(
#             nn.Linear(hidden_dim, n_targets),
#         )

#     def forward(self, x):
#         x = self.input(x)
#         x = self.layers(x)
#         return self.output(x)

READOUTS = {'linear': LinearReadout, 'mlp': MLPReadout, "mlp_residual": ResidualMLPReadout}


def build_readout(cfg, in_dim, n_targets):
    options = {k: v for k, v in cfg.items() if k != 'type'}
    return READOUTS[cfg.type](in_dim, n_targets, **options)
