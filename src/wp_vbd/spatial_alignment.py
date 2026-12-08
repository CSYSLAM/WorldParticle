"""A scene readout for a frozen shared spatial hierarchy."""

from torch import nn
from torch.nn import functional as F


class SpatialAlignment(nn.Linear):
    def __init__(self, width, rank):
        if not 1 <= rank <= min(128, width):
            raise ValueError('Use a positive spatial adapter rank no greater than 128 or the hierarchy width')
        super().__init__(width, width)
        self.reduce = nn.Linear(width, rank)
        self.expand = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.expand.weight)

    def forward(self, latent):
        return F.linear(latent, self.weight, self.bias) + self.expand(F.silu(self.reduce(latent)))
