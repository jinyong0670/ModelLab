import torch
from torch import nn

class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5)
        self.tanh = nn.Tanh()
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.fc1 = nn.Linear(400, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(self.tanh(self.conv1(x)))
        x = self.pool(self.tanh(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = self.fc3(self.tanh(self.fc2(self.tanh(self.fc1(x)))))
        return x

if __name__ == "__main__":
    model = LeNet5()                       
    x = torch.zeros(64, 1, 32, 32)         
    out = model(x)                         
    print(out.shape)                      
    print(sum(p.numel() for p in model.parameters())) 