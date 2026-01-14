import torch
import torch.nn as nn
import torch.optim as optim
from model import UNET
# NOTE: In a real project, you would import a Dataset class from dataset.py here

# Hyperparameters
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1 # Paper uses batch size of 1 to maximize GPU usage for large tiles [cite: 92]
NUM_EPOCHS = 3

def train_fn(loader, model, optimizer, loss_fn, scaler):
    # This is a dummy loop loop structure
    for batch_idx, (data, targets) in enumerate(loader):
        data = data.to(DEVICE)
        targets = targets.float().unsqueeze(1).to(DEVICE)

        # forward
        with torch.cuda.amp.autocast():
            predictions = model(data)
            loss = loss_fn(predictions, targets)

        # backward
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

def main():
    model = UNET(in_channels=3, out_channels=1).to(DEVICE)
    
    # Paper uses SGD with Momentum 0.99 [cite: 93]
    # Ideally: optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.99)
    # However, Adam is often preferred in modern tasks for stability:
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Binary Cross Entropy with Logits (for 2 classes: Cell vs Background)
    #Original code
    #loss_fn = nn.BCEWithLogitsLoss()

    loss_fn = nn.CrossEntropyLoss()

    print(f"Training on device: {DEVICE}")
    # Here you would call train_fn() with a real DataLoader
    # train_fn(train_loader, model, optimizer, loss_fn, scaler)

if __name__ == "__main__":
    main()