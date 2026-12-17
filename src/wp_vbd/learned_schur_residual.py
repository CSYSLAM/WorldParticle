import math, os, torch
import torch.nn as nn

FEAT_DIM = 8
MAX_LOG_SCALE = math.log(4.0)
_CACHE = {}

class LearnedSchurResidual(nn.Module):
    """Bounded, scale-invariant off-diagonal Schur residual in [1/4, 4]."""
    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, phi: torch.Tensor, coupled_mask: torch.Tensor | None = None) -> torch.Tensor:
        raw = self.net(phi.to(dtype=torch.float32)).squeeze(-1)
        log_f = MAX_LOG_SCALE * torch.tanh(raw)
        if coupled_mask is not None:
            log_f = torch.where(coupled_mask, log_f, torch.zeros_like(log_f))
        return torch.exp(log_f).to(dtype=phi.dtype)

def load_residual_model(device: torch.device) -> LearnedSchurResidual | None:
    path = os.environ.get("WP_VBD_SCHUR_RESIDUAL_CKPT", "").strip()
    if not path or not os.path.exists(path):
        return None
    key = (path, str(device))
    if key not in _CACHE:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        m = LearnedSchurResidual(ckpt.get("in_dim", FEAT_DIM), ckpt.get("hidden", 48)).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        _CACHE[key] = m
    return _CACHE[key]
