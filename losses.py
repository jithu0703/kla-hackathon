"""
Combined restoration loss.

Plain L1/MSE alone pushes the model toward blurry, "safe average" outputs,
which directly conflicts with the problem statement's requirement to NOT
blur away noise. We combine three terms:

1. Charbonnier loss   - smooth, robust pixel-level loss (better than L2 on
                         outlier pixels caused by speckle noise, less prone
                         to blur than plain L1 in practice).
2. SSIM loss          - directly optimizes structural similarity, which is
                         also your reported scoring metric (Slide 6).
3. Edge/gradient loss - Sobel-based, penalizes loss of edge sharpness and
                         discourages ringing artifacts around edges.

No VGG/perceptual loss: VGG is trained on natural RGB images, not grayscale
semiconductor structures, and can hallucinate texture that looks plausible
but isn't real signal -- risky for a defect-inspection use case.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps * self.eps))


def _gaussian_window(window_size, sigma, device, dtype):
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return g


def _create_ssim_window(window_size, device, dtype):
    g1d = _gaussian_window(window_size, sigma=1.5, device=device, dtype=dtype)
    g2d = g1d[:, None] @ g1d[None, :]
    return g2d.expand(1, 1, window_size, window_size).contiguous()


def ssim(pred, target, window_size=11, data_range=1.0):
    """
    Single-channel SSIM. pred/target: (B,1,H,W), values in [0, data_range].

    Always computed in float32 regardless of the caller's autocast context.
    sigma^2 = E[x^2] - E[x]^2 is a subtraction of two close numbers -- under
    fp16 this can round to slightly negative, and since it sits in this
    function's denominator, that alone is enough to produce inf/NaN within
    a step or two. Forcing float32 here, plus clamping variances to >=0 as
    a second line of defense, closes that off.
    """
    pred = pred.float()
    target = target.float()
    device, dtype = pred.device, pred.dtype
    window = _create_ssim_window(window_size, device, dtype)
    pad = window_size // 2

    mu_p = F.conv2d(pred, window, padding=pad)
    mu_t = F.conv2d(target, window, padding=pad)

    mu_p_sq, mu_t_sq, mu_pt = mu_p * mu_p, mu_t * mu_t, mu_p * mu_t

    sigma_p_sq = (F.conv2d(pred * pred, window, padding=pad) - mu_p_sq).clamp(min=0)
    sigma_t_sq = (F.conv2d(target * target, window, padding=pad) - mu_t_sq).clamp(min=0)
    sigma_pt = F.conv2d(pred * target, window, padding=pad) - mu_pt

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu_pt + C1) * (2 * sigma_pt + C2)) / (
        (mu_p_sq + mu_t_sq + C1) * (sigma_p_sq + sigma_t_sq + C2)
    )
    return ssim_map.mean()


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, data_range=1.0):
        super().__init__()
        self.window_size = window_size
        self.data_range = data_range

    def forward(self, pred, target):
        return 1.0 - ssim(pred, target, self.window_size, self.data_range)


class EdgeLoss(nn.Module):
    """Sobel-gradient L1 loss -- pushes the model to preserve edge sharpness."""

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def forward(self, pred, target):
        gx_p = F.conv2d(pred, self.sobel_x, padding=1)
        gy_p = F.conv2d(pred, self.sobel_y, padding=1)
        gx_t = F.conv2d(target, self.sobel_x, padding=1)
        gy_t = F.conv2d(target, self.sobel_y, padding=1)
        return F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)


class RestorationLoss(nn.Module):
    def __init__(self, w_charbonnier=1.0, w_ssim=0.3, w_edge=0.2, data_range=1.0):
        super().__init__()
        self.charbonnier = CharbonnierLoss()
        self.ssim_loss = SSIMLoss(data_range=data_range)
        self.edge_loss = EdgeLoss()
        self.w_charbonnier = w_charbonnier
        self.w_ssim = w_ssim
        self.w_edge = w_edge

    def forward(self, pred, target):
        # Note: this .float() alone is NOT sufficient protection if this
        # function is called from inside an active autocast() region --
        # autocast will still downcast eligible ops (conv2d, used inside
        # ssim_loss and edge_loss below) back to fp16 regardless of the
        # tensor's declared dtype. The actual fix is at the call site
        # (train.py), which now wraps this call in autocast(enabled=False).
        # This float() is kept as defense-in-depth for any other caller.
        pred = pred.float()
        target = target.float()
        l_char = self.charbonnier(pred, target)
        l_ssim = self.ssim_loss(pred, target)
        l_edge = self.edge_loss(pred, target)
        total = self.w_charbonnier * l_char + self.w_ssim * l_ssim + self.w_edge * l_edge
        return total, {
            "charbonnier": l_char.item(),
            "ssim_loss": l_ssim.item(),
            "edge": l_edge.item(),
            "total": total.item(),
        }


if __name__ == "__main__":
    pred = torch.rand(2, 1, 64, 64)
    target = torch.rand(2, 1, 64, 64)
    loss_fn = RestorationLoss()
    total, parts = loss_fn(pred, target)
    print("Loss sanity check:", parts)