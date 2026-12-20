"""MiniFASNet network definition.

Adapted from Silent-Face-Anti-Spoofing by Minivision (https://github.com/minivision-ai/Silent-Face-Anti-Spoofing),
Apache License 2.0. Only the two variants with published weights are kept; layer names are unchanged
so the weights load as they are.
"""

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel=(1, 1), stride=(1, 1), padding=(0, 0), groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.prelu = nn.PReLU(out_c)

    def forward(self, x):
        return self.prelu(self.bn(self.conv(x)))


class LinearBlock(nn.Module):
    def __init__(self, in_c, out_c, kernel=(1, 1), stride=(1, 1), padding=(0, 0), groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x):
        return self.bn(self.conv(x))


class SEModule(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels // reduction)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        weights = self.relu(self.bn1(self.fc1(self.avg_pool(x))))
        return x * self.sigmoid(self.bn2(self.fc2(weights)))


class DepthWise(nn.Module):
    def __init__(self, channels, stride=(1, 1), residual=False, se=False):
        super().__init__()
        (c1_in, c1_out), (c2_in, c2_out), (c3_in, c3_out) = channels
        self.conv = ConvBlock(c1_in, c1_out)
        self.conv_dw = ConvBlock(c2_in, c2_out, (3, 3), stride, (1, 1), groups=c2_in)
        self.project = LinearBlock(c3_in, c3_out)
        self.residual = residual
        if se:
            self.se_module = SEModule(c3_out)
        self.se = se

    def forward(self, x):
        out = self.project(self.conv_dw(self.conv(x)))
        if self.se:
            out = self.se_module(out)
        return x + out if self.residual else out


class Residual(nn.Module):
    def __init__(self, blocks, se=False):
        super().__init__()
        # With squeeze-and-excitation, only the last block of a group has it.
        self.model = nn.Sequential(
            *[DepthWise(c, residual=True, se=se and i == len(blocks) - 1) for i, c in enumerate(blocks)]
        )

    def forward(self, x):
        return self.model(x)


class MiniFASNet(nn.Module):
    def __init__(self, keep, se=False, conv6_kernel=(5, 5), embedding_size=128, num_classes=3):
        super().__init__()

        def block(i):
            """Channel pairs of the depth-wise block that starts at keep[i]."""
            return [(keep[i], keep[i + 1]), (keep[i + 1], keep[i + 2]), (keep[i + 2], keep[i + 3])]

        self.conv1 = ConvBlock(3, keep[0], (3, 3), (2, 2), (1, 1))
        self.conv2_dw = ConvBlock(keep[0], keep[1], (3, 3), (1, 1), (1, 1), groups=keep[1])
        self.conv_23 = DepthWise(block(1), stride=(2, 2))
        self.conv_3 = Residual([block(i) for i in range(4, 16, 3)], se)
        self.conv_34 = DepthWise(block(16), stride=(2, 2))
        self.conv_4 = Residual([block(i) for i in range(19, 37, 3)], se)
        self.conv_45 = DepthWise(block(37), stride=(2, 2))
        self.conv_5 = Residual([block(i) for i in range(40, 46, 3)], se)
        self.conv_6_sep = ConvBlock(keep[46], keep[47])
        self.conv_6_dw = LinearBlock(keep[47], keep[48], conv6_kernel, groups=keep[48])
        self.linear = nn.Linear(512, embedding_size, bias=False)
        self.bn = nn.BatchNorm1d(embedding_size)
        self.prob = nn.Linear(embedding_size, num_classes, bias=False)

    def forward(self, x):
        for layer in (
            self.conv1, self.conv2_dw, self.conv_23, self.conv_3, self.conv_34,
            self.conv_4, self.conv_45, self.conv_5, self.conv_6_sep, self.conv_6_dw,
        ):
            x = layer(x)
        return self.prob(self.bn(self.linear(torch.flatten(x, 1))))


_KEEP_V1 = [
    32, 32, 103, 103, 64, 13, 13, 64, 26, 26, 64, 13, 13, 64, 52, 52, 64, 231, 231, 128,
    154, 154, 128, 52, 52, 128, 26, 26, 128, 52, 52, 128, 26, 26, 128, 26, 26, 128, 308, 308,
    128, 26, 26, 128, 26, 26, 128, 512, 512,
]
_KEEP_V2 = [
    32, 32, 103, 103, 64, 13, 13, 64, 13, 13, 64, 13, 13, 64, 13, 13, 64, 231, 231, 128,
    231, 231, 128, 52, 52, 128, 26, 26, 128, 77, 77, 128, 26, 26, 128, 26, 26, 128, 308, 308,
    128, 26, 26, 128, 26, 26, 128, 512, 512,
]


def mini_fas_net_v2() -> MiniFASNet:
    return MiniFASNet(_KEEP_V2)


def mini_fas_net_v1_se() -> MiniFASNet:
    return MiniFASNet(_KEEP_V1, se=True)
