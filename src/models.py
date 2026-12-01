import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ResNetUNet(nn.Module):
    def __init__(self, dropout, pretrained):
        super().__init__()
        self.adapter = nn.Conv2d(4, 3, 1, bias=False)
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        del self.encoder.fc, self.encoder.avgpool
        self.decoder = nn.ModuleList(
            nn.Sequential(nn.Conv2d(low + skip, out, 3, padding=1), nn.GroupNorm(8, out), nn.ReLU(),
                          nn.Dropout2d(dropout), nn.Conv2d(out, out, 3, padding=1), nn.ReLU())
            for low, skip, out in [(512, 256, 128), (128, 128, 64), (64, 64, 32), (32, 64, 32)]
        )
        self.head = nn.Conv2d(32, 4, 1)

    def forward(self, image):
        enc = self.encoder
        stem = enc.relu(enc.bn1(enc.conv1(self.adapter(image))))
        one = enc.layer1(enc.maxpool(stem))
        two = enc.layer2(one)
        three = enc.layer3(two)
        x = enc.layer4(three)
        for block, skip in zip(self.decoder, (three, two, one, stem)):
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        return self.head(F.interpolate(x, size=image.shape[2:], mode="bilinear", align_corners=False))


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True), nn.LeakyReLU(.1),
            nn.Dropout3d(dropout), nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True))
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, 1)

    def forward(self, x):
        return F.leaky_relu(self.branch(x) + self.skip(x), .1)


class ResidualUNet(nn.Module):
    def __init__(self, channels, dropout):
        super().__init__()
        self.encoder = nn.ModuleList(
            ResidualBlock(i, o, dropout) for i, o in zip([4, *channels[:-1]], channels))
        pairs = list(zip(channels[1:], channels[:-1]))[::-1]
        self.up = nn.ModuleList(nn.ConvTranspose3d(i, o, 2, stride=2) for i, o in pairs)
        self.decoder = nn.ModuleList(ResidualBlock(2 * o, o, dropout) for _, o in pairs)
        self.head = nn.Conv3d(channels[0], 4, 1)

    def forward(self, x):
        skips = []
        for block in self.encoder[:-1]:
            x = block(x)
            skips.append(x)
            x = F.max_pool3d(x, 2)
        x = self.encoder[-1](x)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            x = block(torch.cat((up(x), skip), dim=1))
        return self.head(x)


def build(cfg, initialize=False):
    if cfg["model"] == "resnet2d":
        return ResNetUNet(cfg["dropout"], initialize and cfg["pretrained"])
    if cfg["model"] == "residual3d":
        if cfg["patch"] < 16 or cfg["patch"] % 8 or len(cfg["channels"]) != 4:
            raise ValueError("Residual U-Net requires four channel stages and patch size divisible by 8, at least 16")
        return ResidualUNet(cfg["channels"], cfg["dropout"])
    raise ValueError(f"Unsupported model: {cfg['model']}")


def loss(logits, target, cfg):
    probabilities = logits.float().softmax(dim=1)[:, 1:]
    truth = F.one_hot(target, 4).movedim(-1, 1)[:, 1:]
    axes = (0, *range(2, logits.ndim))
    intersection = (probabilities * truth).sum(axes)
    denominator = probabilities.sum(axes) + truth.sum(axes)
    dice = 1 - ((2 * intersection + 1e-5) / (denominator + 1e-5)).mean()
    return cfg["dice_weight"] * dice + cfg["ce_weight"] * F.cross_entropy(logits, target)

