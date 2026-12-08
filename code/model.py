"""Small spatial JEPA world model.

Encoder: conv net mapping a 64x64 frame to a latent map of C_LAT x 16 x 16 (patch-level
embeddings, in the spirit of DINO-WM's patch features). Target encoder: EMA copy.
Predictor: fully convolutional; trunk maps the CTX stacked context latents to hidden
features, head is a 1x1 convolution to the next latent map. Only the head is adapted at
test time.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

C_LAT = 8
GRID = 16
CTX = 3
C_HID = 64


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.GELU(),     # 32x32
            nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),    # 16x16
            nn.Conv2d(64, 64, 3, 1, 1), nn.GELU(),
            nn.Conv2d(64, C_LAT, 1),
        )

    def forward(self, x):  # [N,1,64,64] -> [N,C_LAT,16,16]
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(CTX * C_LAT, C_HID, 3, 1, 1), nn.GELU(),
            nn.Conv2d(C_HID, C_HID, 3, 1, 2, dilation=2), nn.GELU(),
            nn.Conv2d(C_HID, C_HID, 3, 1, 1), nn.GELU(),
        )
        self.head = nn.Conv2d(C_HID, C_LAT, 1)

    def features(self, ctx):  # ctx [N,CTX,C_LAT,16,16]
        return self.trunk(ctx.flatten(1, 2))

    def forward(self, ctx):
        return self.head(self.features(ctx))


class JEPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.tgt = copy.deepcopy(self.enc)
        for p in self.tgt.parameters():
            p.requires_grad_(False)
        self.pred = Predictor()

    @torch.no_grad()
    def ema_update(self, m=0.99):
        for p, q in zip(self.enc.parameters(), self.tgt.parameters()):
            q.mul_(m).add_(p.detach(), alpha=1 - m)


def vicreg_reg(z, eps=1e-4):
    """Variance and covariance terms of VICReg (Bardes et al., ICLR 2022), applied to the
    channel vectors of all patches (rows = patches, columns = channels)."""
    zc = z - z.mean(0)
    std = torch.sqrt(zc.var(0) + eps)
    var_loss = F.relu(1.0 - std).mean()
    n, d = zc.shape
    cov = (zc.T @ zc) / (n - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = off.pow(2).sum() / d
    return var_loss, cov_loss, std.mean()


def jepa_loss(model, clips):
    """clips: [B,L,64,64] uint8. Predict latent of frame t+1 from frames t-2..t."""
    B, L = clips.shape[:2]
    x = clips.float().div(255.0).unsqueeze(2).flatten(0, 1)
    z = model.enc(x).view(B, L, C_LAT, GRID, GRID)
    with torch.no_grad():
        zt = model.tgt(x).view(B, L, C_LAT, GRID, GRID)
    ctx = torch.stack([z[:, t - CTX + 1:t + 1] for t in range(CTX - 1, L - 1)], 1).flatten(0, 1)
    targ = zt[:, CTX:].flatten(0, 1)
    pred = model.pred(ctx)
    pred_loss = F.mse_loss(pred, targ)
    flat = z.flatten(0, 1)                                   # [B*L,C,16,16]
    var_loss, cov_loss, std = vicreg_reg(flat.permute(0, 2, 3, 1).reshape(-1, C_LAT))  # patch-level
    loss = 25.0 * pred_loss + 25.0 * var_loss + 1.0 * cov_loss
    return loss, dict(rel=(pred_loss / targ.var(0).mean()).item(), pred=pred_loss.item(), var=var_loss.item(), cov=cov_loss.item(), std=std.item())
