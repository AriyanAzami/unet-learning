import torch
import torchvision.transforms as transforms
from PIL import Image
from model import UNET
import numpy as np

def predict_single_image(image_path, model_path, device="cuda"):
    # 1. Setup the model
    # We must match the same settings used during training
    model = UNET(in_channels=3, out_channels=1) 
    
    # Load the trained weights (if you have them)
    # If you just want to test the code flow without training, comment this line out.
    model.load_state_dict(torch.load("my_pet_model.pth", map_location=device))    
    model.to(device)
    model.eval() # Switch to evaluation mode (turns off BatchNorm training/Dropout)

    # 2. Prepare the Image (Preprocessing)
    # We need to resize it to be divisible by 16 (because of 4 downsampling layers)
    # and convert it to a PyTorch Tensor.
    transform = transforms.Compose([
        transforms.Resize((160, 160)), # Resizing to a manageable size
        transforms.ToTensor(),         # Converts 0-255 pixels to 0.0-1.0 numbers
    ])

    img = Image.open(image_path).convert("RGB") # Open image
    img_tensor = transform(img).unsqueeze(0).to(device) # Add batch dimension: [1, 3, 160, 160]

    # 3. Run Inference
    print(f"Processing image: {image_path}...")
    with torch.no_grad(): # Tell PyTorch we don't need gradients (saves memory)
        prediction = model(img_tensor)
        
        # The output is "logits" (raw scores). 
        # For binary segmentation, we use Sigmoid to get probability (0 to 1)
        probs = torch.sigmoid(prediction)
        
        # Threshold at 0.5 to get binary mask (0 or 1)
        mask = (probs > 0.5).float()

    # 4. Save/Show Result
    # Convert tensor back to a standard image format
    mask_np = mask.squeeze().cpu().numpy() # Remove batch dim -> [160, 160]
    
    # Scale back up to 0-255 for saving as an image
    result_image = Image.fromarray((mask_np * 255).astype(np.uint8))
    result_image.save("prediction_result.png")
    print("Success! Saved result to 'prediction_result.png'")

if __name__ == "__main__":
    # --- DELETE OR COMMENT OUT THESE TWO LINES ---
    # dummy_img = Image.new('RGB', (500, 500), color = 'red')
    # dummy_img.save("test_input.jpg")
    # ---------------------------------------------

    # Now make sure your own 'test_input.jpg' is in the folder before running!
    # Also, update the filename here if your image is named differently (e.g., "cat.jpg")
    predict_single_image("test_input.jpg", "my_pet_model.pth", device="cpu")