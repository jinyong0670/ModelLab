import torch
import torchvision
from torch.utils.data import random_split
from pathlib import Path
from torchvision import transforms
from torch.utils.data import DataLoader

def data(batch_size = 64):
    DATA_DIR = Path(__file__).parent/"data"
    transform = transforms.Compose([transforms.ToTensor(), transforms.Pad(2),])
    dataset = torchvision.datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)
    train, val = random_split(dataset, [0.9, 0.1], generator=torch.Generator().manual_seed(42))
    test = torchvision.datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
