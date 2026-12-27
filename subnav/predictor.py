"""Optional obstacle-prediction network from Phase 10. Needs PyTorch and trained weights."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mapping import L_CROP


class SE(nn.Module):
    def __init__(self, c):
        super().__init__(); self.a, self.b = nn.Conv2d(c, max(8, c // 4), 1), nn.Conv2d(max(8, c // 4), c, 1)
    def forward(self, x):
        return x * F.hardsigmoid(self.b(F.relu(self.a(x.mean((2, 3), keepdim=True)))))

def bneck(cin, exp, cout, stride, se):
    layers = [nn.Conv2d(cin, exp, 1, bias=False), nn.GroupNorm(4, exp), nn.ReLU(),
              nn.Conv2d(exp, exp, 3, stride, 1, groups=exp, bias=False), nn.GroupNorm(4, exp), nn.ReLU()]
    if se: layers.append(SE(exp))
    return nn.Sequential(*layers, nn.Conv2d(exp, cout, 1, bias=False), nn.GroupNorm(4, cout))

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(4, 16, 3, 2, 1, bias=False), nn.GroupNorm(4, 16), nn.Hardswish(),
                                 bneck(16, 16, 16, 2, True), bneck(16, 72, 24, 1, False))
        self.squeeze = nn.Conv2d(24, 8, 1)
        self.gru = nn.GRU(8 * 36 + 9, 96, batch_first=True)
        self.ctx = nn.Linear(96, 16)
        self.dec = nn.Sequential(nn.Conv2d(40, 24, 3, padding=1), nn.Hardswish(),
                                 nn.Upsample(scale_factor=2), nn.Conv2d(24, 12, 3, padding=1), nn.Hardswish(),
                                 nn.Upsample(scale_factor=2), nn.Conv2d(12, 1, 3, padding=1))
    def forward(self, grid, vec, state=None):
        B, T = vec.shape[:2]
        f = self.enc(grid.flatten(0, 1))
        z = torch.cat([F.hardswish(self.squeeze(f)).flatten(1).view(B, T, -1), vec], -1)
        m, state = self.gru(z, state)
        c = self.ctx(m).flatten(0, 1)[:, :, None, None].expand(-1, -1, 6, 6)
        known = torch.maximum(grid[:, :, 0], grid[:, :, 1]).flatten(0, 1)[:, None]
        out = self.dec(torch.cat([f, c], 1)) + 6 * known - 3
        return out.view(B, T, L_CROP, L_CROP), state


def load_predictor(path, device=None):
    """Return predict(grid, vec, state) -> (probability, state) for use with simulate()."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = Predictor().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()

    def predict(grid, vec, state):
        with torch.no_grad():
            logit, state = model(torch.from_numpy(grid)[:, None].to(device),
                                 torch.from_numpy(vec)[:, None].to(device), state)
        return torch.sigmoid(logit[:, 0]).cpu().numpy(), state

    return predict
