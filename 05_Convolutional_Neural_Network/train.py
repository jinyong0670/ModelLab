import torch
from torch import nn
import copy
from data import data
from model import LeNet5

#Hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 20
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
train_loader, val_loader, test_loader = data(batch_size=BATCH_SIZE)
model = LeNet5().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)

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
        train_loss = train()
        val_loss, val_acc = evaluate(val_loader)
        if best_val_loss == -1 or val_loss < best_val_loss:
            best_state = copy.deepcopy(model.state_dict())
            best_val_loss = val_loss
            best_epoch = epoch

        print(f"{epoch + 1}: train loss: {train_loss}, val loss: {val_loss}, val accuracy: {val_acc}")

    model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(test_loader)
    print(f"test loss: {test_loss}, test_accuracy: {test_acc}, best_epoch: {best_epoch + 1}")


if __name__ == "__main__":
    main()