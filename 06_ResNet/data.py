import torch
import torchvision
from torch.utils.data import random_split
from pathlib import Path
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def data(batch_size = 128):
    DATA_DIR = Path(__file__).parent/"data"
    train_transform = transforms.Compose([transforms.RandomCrop(32, padding = 4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    train = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=train_transform)
    val = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=test_transform)
    x = torch.randperm(50000, generator=torch.Generator().manual_seed(42))
    train_set = Subset(train, x[:45000])
    val_set = Subset(val, x[45000:])
    test = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=test_transform)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    train_loader, val_loader, test_loader = data()
    print(len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
