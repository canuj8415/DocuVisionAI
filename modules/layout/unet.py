"""U-Net for semantic segmentation of document layout regions (implemented from scratch).

Encoder: 4 down blocks (Conv3x3-BN-ReLU x2, MaxPool) -> bottleneck -> 4 up blocks
(ConvTranspose2x2, concat skip connection, Conv3x3-BN-ReLU x2) -> 1x1 conv to C classes.
Skip connections give the decoder precise spatial detail lost by pooling, which matters
for thin text regions. Loss: cross-entropy + soft Dice (Dice counters class imbalance:
most pixels are background).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1, n_classes=5, base=16):
        super().__init__()
        chs = [base, base * 2, base * 4, base * 8]
        self.downs = nn.ModuleList()
        c = in_ch
        for ch in chs:
            self.downs.append(DoubleConv(c, ch)); c = ch
        self.bottleneck = DoubleConv(chs[-1], chs[-1] * 2)
        self.ups = nn.ModuleList()
        self.upconvs = nn.ModuleList()
        c = chs[-1] * 2
        for ch in reversed(chs):
            self.upconvs.append(nn.ConvTranspose2d(c, ch, 2, stride=2))
            self.ups.append(DoubleConv(ch * 2, ch)); c = ch
        self.head = nn.Conv2d(chs[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x); skips.append(x); x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, conv, s in zip(self.upconvs, self.ups, reversed(skips)):
            x = up(x)
            x = conv(torch.cat([x, s], 1))
        return self.head(x)


def dice_loss(logits, target, n_classes, eps=1.0):
    probs = logits.softmax(1)
    onehot = F.one_hot(target, n_classes).permute(0, 3, 1, 2).float()
    inter = (probs * onehot).sum((0, 2, 3))
    union = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (union + eps)).mean()
