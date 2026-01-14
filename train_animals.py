import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF
from model import UNET
import numpy as np
from PIL import Image

# --- CONFIGURATION ---
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16 # Adjust down to 8 or 4 if your laptop runs out of memory
NUM_EPOCHS = 5
IMAGE_SIZE = 160 # We resize images to 160x160 for speed

class PetDataset(datasets.OxfordIIITPet):
    def __getitem__(self, index):
        # 1. Get the image and the mask from the default dataset
        img, mask = super().__getitem__(index)

        # 2. Resize both to be the same size
        # We use 'nearest' for mask to keep the class values (1, 2, 3) sharp
        img = TF.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=transforms.InterpolationMode.BILINEAR)
        mask = TF.resize(mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=transforms.InterpolationMode.NEAREST)

        # 3. Convert to Tensor
        img = TF.to_tensor(img)
        mask = torch.as_tensor(np.array(mask), dtype=torch.long)

        # 4. Fix Mask Values
        # The dataset uses: 1=Pet, 2=Background, 3=Border
        # We want: 0=Background, 1=Pet
        # So we create a binary mask: If pixel is 1 (Pet), keep it 1. Else 0.
        target_mask = torch.where(mask == 1, 1.0, 0.0)
        
        return img, target_mask.unsqueeze(0) # Add channel dim: [1, 160, 160]

def train():
    print(f"Setting up training on: {DEVICE}")

    # 1. Download and Load Data
    # This will automatically download ~800MB of images to a folder named 'data'
    print("Downloading data... (this may take a while the first time)")
    dataset = PetDataset(
        root="data", 
        split="trainval", 
        target_types="segmentation", 
        download=True
    )
    
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # 2. Initialize Model
    # in_channels=3 (RGB Color), out_channels=1 (Binary: Pet vs Background)
    model = UNET(in_channels=3, out_channels=1).to(DEVICE)
    
    # Optimizer (The "Teacher" that corrects the model)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Loss Function (Measures how wrong the model is)
    # BCEWithLogitsLoss is best for binary classification (Pet or Not Pet)
    loss_fn = nn.BCEWithLogitsLoss()

    # 3. Training Loop
    print("Starting Training...")
    for epoch in range(NUM_EPOCHS):
        loop_loss = 0
        for batch_idx, (data, targets) in enumerate(loader):
            data = data.to(DEVICE)
            targets = targets.to(DEVICE)

            # Forward Pass (The model guesses)
            predictions = model(data)
            loss = loss_fn(predictions, targets)

            # Backward Pass (The model learns)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loop_loss += loss.item()

            # Print progress every 10 batches
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] Batch {batch_idx}/{len(loader)} Loss: {loss.item():.4f}")

        print(f"--- Epoch {epoch+1} Complete. Average Loss: {loop_loss/len(loader):.4f} ---")
        
        # Save the model after every epoch
        torch.save(model.state_dict(), "my_pet_model.pth")
        print("Model saved to 'my_pet_model.pth'")

if __name__ == "__main__":
    train()