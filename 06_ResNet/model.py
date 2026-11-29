import torch
from torch import nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.use_option_a = stride != 1 or in_channels != out_channels
        self.pad_channels = (out_channels - in_channels) // 2

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        shortcut = x
        if self.use_option_a:
            shortcut = shortcut[:, :, ::2, ::2]
            shortcut = F.pad(shortcut, (0,0,0,0, self.pad_channels, self.pad_channels))
        out = out + shortcut
        out = self.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size= 3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        self.relu = nn.ReLU()
        self.block1 = BasicBlock(16, 16, 1)
        self.block2 = BasicBlock(16, 16, 1)
        self.block3 = BasicBlock(16, 16, 1)
        self.block4 = BasicBlock(16, 32, 2)
        self.block5 = BasicBlock(32, 32, 1)
        self.block6 = BasicBlock(32, 32, 1)
        self.block7 = BasicBlock(32, 64, 2)
        self.block8 = BasicBlock(64, 64, 1)
        self.block9 = BasicBlock(64, 64, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = self.relu(self.bn(self.conv1(x)))
        x = self.block3(self.block2(self.block1(x)))
        x = self.block6(self.block5(self.block4(x)))
        x = self.block9(self.block8(self.block7(x)))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x