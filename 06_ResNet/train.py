import torch
import time
from torch import nn
import copy
from data import data
from model import ResNet
from pathlib import Path
#Hyperparameters
BATCH_SIZE = 128
LEARNING_RATE = 0.1
EPOCHS = 182
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
train_loader, val_loader, test_loader = data(batch_size=BATCH_SIZE)
model = ResNet().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr = LEARNING_RATE, momentum=0.9, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[91,136], gamma=0.1)

def train():
    model.train()
    sum_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss = criterion(outputs, labels)
        sum_loss += loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return sum_loss / len(train_loader)

def evaluate(data_loader):
    model.eval()
    sum_loss = 0
    correct = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            sum_loss += loss.item()
            correct += (outputs.argmax(dim=1) == labels).sum().item()

    return sum_loss / len(data_loader), correct / len(data_loader.dataset)

def main():
    best_val_loss = -1
    best_epoch = 0
    for epoch in range(EPOCHS):
        start = time.time()
        train_loss = train()
        scheduler.step()
        val_loss, val_acc = evaluate(val_loader)
        if best_val_loss == -1 or val_loss < best_val_loss:
            best_state = copy.deepcopy(model.state_dict())
            best_val_loss = val_loss
            best_epoch = epoch

        print(f"{epoch + 1}: time:{time.time() - start:.4f}, train loss: {train_loss:.4f}, val loss: {val_loss:.4f}, val accuracy: {val_acc * 100:.2f}%")

    model.load_state_dict(best_state)
    torch.save(best_state, Path(__file__).parent/"resnet_best.pt")
    test_loss, test_acc = evaluate(test_loader)
    print(f"test loss: {test_loss:.4f}, test_accuracy: {test_acc * 100:.2f}%, best_epoch: {best_epoch + 1}")


if __name__ == "__main__":
    main()