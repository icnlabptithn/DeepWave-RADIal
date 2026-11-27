import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_ch, out_ch, dropout_p: float = 0.0):
    layers = [
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if dropout_p > 0.0:
        layers.append(nn.Dropout2d(p=dropout_p))
    layers += [
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if dropout_p > 0.0:
        layers.append(nn.Dropout2d(p=dropout_p))
    return nn.Sequential(*layers)


class UNetSmall(nn.Module):
    """Simple U-Net for free-space segmentation with optional dropout for MC inference."""

    def __init__(self, in_ch: int, base: int = 32, dropout_p: float = 0.0):
        super().__init__()
        self.base = int(base)
        self.dropout_p = float(dropout_p)

        self.enc1 = conv_block(in_ch, base, dropout_p=0.0)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = conv_block(base, base * 2, dropout_p=0.0)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = conv_block(base * 2, base * 4, dropout_p=dropout_p)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = conv_block(base * 4, base * 8, dropout_p=dropout_p)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = conv_block(base * 8, base * 4, dropout_p=dropout_p)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = conv_block(base * 4, base * 2, dropout_p=dropout_p)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = conv_block(base * 2, base, dropout_p=0.0)

        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
        d3 = torch.cat([d3, self._center_crop(e3, d3)], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, self._center_crop(e2, d2)], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, self._center_crop(e1, d1)], dim=1)
        d1 = self.dec1(d1)

        logits = self.head(d1)
        logits = F.interpolate(logits, size=(256, 224), mode="bilinear", align_corners=False)
        return logits

    @staticmethod
    def _center_crop(src, ref):
        _, _, h, w = ref.shape
        _, _, H, W = src.shape
        y0 = max((H - h) // 2, 0)
        x0 = max((W - w) // 2, 0)
        return src[:, :, y0:y0 + h, x0:x0 + w]
