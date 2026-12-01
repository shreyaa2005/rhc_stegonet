import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dilation=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DenseASPP(nn.Module):
    """Compact densely connected ASPP block with same-resolution output."""
    def __init__(self, in_ch, growth=16, rates=(3, 6, 12, 18)):
        super().__init__()
        self.layers = nn.ModuleList()
        channels = in_ch
        for rate in rates:
            self.layers.append(ConvBlock(channels, growth, dilation=rate))
            channels += growth
        self.project = nn.Conv2d(channels, in_ch, 1)

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            features.append(layer(torch.cat(features, dim=1)))
        return F.leaky_relu(self.project(torch.cat(features, dim=1)), 0.1) + x


class Encoder(nn.Module):
    def __init__(self, payload_depth=2, width=32, max_residual=0.08):
        super().__init__()
        self.payload_depth = payload_depth
        self.max_residual = max_residual
        self.stem = ConvBlock(1 + payload_depth, width)
        self.dense = nn.ModuleList([ConvBlock(width * (i + 1), width) for i in range(3)])
        self.aspp = DenseASPP(width, growth=max(8, width // 2))
        self.head = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.LeakyReLU(0.1, True), nn.Conv2d(width, 1, 1), nn.Tanh())

    def forward(self, y, message):
        x = self.stem(torch.cat([y, message], dim=1))
        feats = [x]
        for layer in self.dense:
            feats.append(layer(torch.cat(feats, dim=1)))
        x = self.aspp(feats[-1])
        return y + self.head(x) * self.max_residual


class Decoder(nn.Module):
    def __init__(self, payload_depth=2, width=32):
        super().__init__()
        self.stem = ConvBlock(1, width)
        self.dense = nn.ModuleList([ConvBlock(width * (i + 1), width) for i in range(3)])
        self.aspp = DenseASPP(width, growth=max(8, width // 2))
        self.head = nn.Conv2d(width, payload_depth, 1)

    def forward(self, y):
        x = self.stem(y)
        feats = [x]
        for layer in self.dense:
            feats.append(layer(torch.cat(feats, dim=1)))
        return self.head(self.aspp(feats[-1]))


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, stride=2)

    def forward(self, x):
        h = F.leaky_relu(self.conv1(x), 0.1, inplace=True)
        h = self.conv2(h)
        return F.leaky_relu(h + self.skip(x), 0.1, inplace=True)


class Critic(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1), nn.LeakyReLU(0.1, True),
            ResidualBlock(width, width), ResidualBlock(width, width * 2), ResidualBlock(width * 2, width * 4),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width * 4, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(1)
