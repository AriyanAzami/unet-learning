import torch
import torch.nn as nn
import torchvision.transforms.functional as TF

class DoubleConv(nn.Module):
    """
    The basic block of U-Net.
    Paper: "consists of the repeated application of two 3x3 convolutions... 
    each followed by a rectified linear unit (ReLU)"[cite: 82].
    """
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            # First 3x3 convolution
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), # Added BatchNorm (modern standard, helps training)
            nn.ReLU(inplace=True),
            
            # Second 3x3 convolution
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)

class UNET(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super(UNET, self).__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) # "2x2 max pooling operation with stride 2" [cite: 82]

        # --- Contracting Path (Encoder) ---
        # Going down the U: 64 -> 128 -> 256 -> 512
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # --- Expansive Path (Decoder) ---
        # Going up the U: 1024 -> 512 -> 256 -> 128 -> 64
        for feature in reversed(features):
            # "upsampling of the feature map followed by a 2x2 convolution" [cite: 84]
            self.ups.append(
                nn.ConvTranspose2d(
                    feature*2, feature, kernel_size=2, stride=2
                )
            )
            self.ups.append(DoubleConv(feature*2, feature))

        # The bottom of the U (The Bottleneck)
        self.bottleneck = DoubleConv(features[-1], features[-1]*2) # 512 -> 1024
        
        # Final 1x1 convolution to map to number of classes [cite: 86]
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        # 1. Run Downsampling (Contracting Path)
        for down in self.downs:
            x = down(x)
            skip_connections.append(x) # Save output for the skip connection later
            x = self.pool(x)

        # 2. Run Bottleneck
        x = self.bottleneck(x)

        # Reverse the list of skip connections so we can use them from bottom to top
        skip_connections = skip_connections[::-1]

        # 3. Run Upsampling (Expansive Path)
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x) # Up-conv
            skip_connection = skip_connections[idx//2] # Get the stored feature map

            # If input shape is not perfectly divisible by 2, sizes might not match.
            # This resize step fixes the "cropping" issue mentioned in the paper 
            # by simply resizing instead of cropping.
            if x.shape != skip_connection.shape:
                x = TF.resize(x, size=skip_connection.shape[2:])

            # "concatenation with the correspondingly cropped feature map" [cite: 84]
            concat_skip = torch.cat((skip_connection, x), dim=1)
            
            x = self.ups[idx+1](concat_skip) # Double Conv

        return self.final_conv(x)

def test():
    x = torch.randn((3, 1, 161, 161)) # Example random input
    #Original Code
    #model = UNET(in_channels=1, out_channels=1)

    # Change out_channels to 3 (0=Background, 1=Cat, 2=Dog)
    model = UNET(in_channels=3, out_channels=3)

    preds = model(x)
    print(f"Input Shape: {x.shape}")
    print(f"Output Shape: {preds.shape}")
    # If padding=1, shapes should be identical.
    assert preds.shape == x.shape

if __name__ == "__main__":
    test()