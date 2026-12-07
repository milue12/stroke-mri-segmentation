import torch
from torch import nn

WIDTHS = {"small": (16, 32, 64, 128), "medium": (36, 72, 144, 288)}


def conv_block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs),
                         nn.ReLU(inplace=True), nn.Conv2d(outputs, outputs, 3, padding=1),
                         nn.GroupNorm(4, outputs), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Three-resolution skip connections with a single binary logit output."""

    def __init__(self, size="small"):
        super().__init__()
        widths = WIDTHS[size]
        self.down = nn.ModuleList(conv_block(a, b) for a, b in zip((1, *widths), widths))
        self.up = nn.ModuleList(nn.ConvTranspose2d(a, b, 2, stride=2)
                                for a, b in zip(widths[:0:-1], widths[-2::-1]))
        self.merge = nn.ModuleList(conv_block(2 * width, width) for width in widths[-2::-1])
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, image):
        skips = []
        for block in self.down[:-1]:
            image = block(image)
            skips.append(image)
            image = self.pool(image)
        image = self.down[-1](image)
        for up, merge, skip in zip(self.up, self.merge, reversed(skips)):
            image = merge(torch.cat((up(image), skip), dim=1))
        return self.head(image)
