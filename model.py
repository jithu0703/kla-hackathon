"""
Residual U-Net for joint denoising + super-resolution.

Design choice: the network predicts a RESIDUAL correction on top of a
bicubic-upsampled input, rather than reconstructing the image from scratch.
This keeps encoder/decoder spatial dims aligned (simple skip connections)
and converges faster since the network only needs to learn "what to fix"
rather than the entire image.
"""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),  # GroupNorm: stable at small batch sizes (important on 4GB GPUs)
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class RestorationUNet(nn.Module):
    """
    in_ch=1 for grayscale (as specified in the problem statement).
    base=64 is the "full" config for cloud training (T4/P100/A100).
    base=32 is the recommended config for local training on a 4GB GPU.
    """

    def __init__(self, in_ch=1, base=64):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = ConvBlock(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)

        self.out = nn.Conv2d(base, in_ch, 1)
        # Zero-init the residual head: at initialization, the network should
        # output residual ~= 0, i.e. output ~= x_upsampled (the bicubic
        # image), which is already a reasonable starting point. Without
        # this, the randomly-initialized head adds essentially random noise
        # on top of the bicubic input on epoch 1, which can score *worse*
        # than doing nothing -- exactly the "very bad output early on"
        # symptom this fixes.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_upsampled):
        """
        x_upsampled: the degraded input, ALREADY bicubic-upsampled to the
        target (ground-truth) resolution before being passed in. This
        happens in the dataset/inference code, not inside the model.
        """
        e1 = self.enc1(x_upsampled)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        residual = self.out(d1)
        return x_upsampled + residual


if __name__ == "__main__":
    # Quick shape/sanity check — run this first on any machine before training.
    for base in (32, 64):
        m = RestorationUNet(in_ch=1, base=base)
        x = torch.randn(1, 1, 256, 256)
        y = m(x)
        n_params = sum(p.numel() for p in m.parameters())
        print(f"base={base}: input {x.shape} -> output {y.shape}, params={n_params:,}")