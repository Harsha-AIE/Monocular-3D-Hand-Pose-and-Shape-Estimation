# File header comment explaining the model architecture
# model.py

# Import PyTorch core library for tensor operations
import torch
# Import PyTorch neural network modules
import torch.nn as nn
# Import timm (PyTorch Image Models) library for pre-trained vision models
import timm


# Define the main MANO parameter regressor model class
class MANORegressor(nn.Module):
    # Class docstring explaining what the model does
    """
    ViT-L/16 Backbone + Transformer Decoder
    Returns 61D Θ:
        48 pose + 10 shape + 3 translation
    Compatible with original train.py and realtime_hand.py
    """

    # Initialize the model architecture and components
    def __init__(self):
        # Call parent class constructor
        super().__init__()

        # ========== DEVICE SETUP ==========
        # Determine whether to use GPU or CPU for computation
        self.device = torch.device(
            # Check if CUDA (GPU) is available, use CPU otherwise
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # ========== VISION TRANSFORMER BACKBONE ==========
        # Create Vision Transformer Large model with 16x16 patch size
        self.backbone = timm.create_model(
            # Use ViT Large model with 16x16 patch embeddings
            "vit_large_patch16_224",
            # Load weights pre-trained on ImageNet
            pretrained=True,
            # Don't add classification head (we want features only)
            num_classes=0
        )

        # Store embedding dimension size from ViT (1024 for ViT-L/16)
        self.embed_dim = 1024

        # Freeze early transformer blocks to reduce GPU memory usage (4GB safety)
        for name, param in self.backbone.named_parameters():
            # Check if parameter is from first or second transformer block
            if "blocks.0" in name or "blocks.1" in name:
                # Disable gradient computation for frozen layers
                param.requires_grad = False

        # ========== LEARNED QUERY TOKEN ==========
        # Create a learnable query token for transformer decoder
        self.query_token = nn.Parameter(
            # Initialize with random values from standard normal distribution
            torch.randn(1, 1, self.embed_dim)
        )

        # ========== TRANSFORMER DECODER ==========
        # Create a single transformer decoder layer
        decoder_layer = nn.TransformerDecoderLayer(
            # Feature dimension matches ViT output dimension
            d_model=self.embed_dim,
            # Number of attention heads in multi-head self-attention
            nhead=8,
            # Dimension of feed-forward network in the decoder
            dim_feedforward=2048,
            # Process sequences in batch-first format (batch, seq, features)
            batch_first=True
        )

        # Stack multiple decoder layers to form complete decoder
        self.decoder = nn.TransformerDecoder(
            # The decoder layer to repeat
            decoder_layer,
            # Number of decoder layers to stack
            num_layers=2
        )

        # ========== REGRESSION HEAD ==========
        # Create MLP head to output 61D MANO parameters
        self.mlp_head = nn.Sequential(
            # First linear layer reduces from embedding dimension to 512
            nn.Linear(self.embed_dim, 512),
            # GELU activation for non-linearity
            nn.GELU(),
            # Final layer outputs 61 dimensions (48 pose + 10 shape + 3 trans)
            nn.Linear(512, 61)
        )

        # Move entire model to specified device (CPU or GPU)
        self.to(self.device)

    # ========== FORWARD PASS ==========
    # Define the forward computation of the model
    def forward(self, x):
        # Forward pass docstring
        """
        x: (B,3,224,224) - batch of images with 3 color channels
        returns: (B,61) - batch of MANO parameters
        """

        # Move input tensor to the correct device
        x = x.to(self.device)
        # Get batch size from input tensor
        B = x.shape[0]

        # Use automatic mixed precision for faster inference
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):

            # Extract ViT features from input images → (B,197,1024)
            # 197 = 1 class token + 196 patch tokens (14x14 patches)
            tokens = self.backbone.forward_features(x)

            # ========== CROSS-ATTENTION ==========
            # Expand learned query token to match batch size
            query = self.query_token.expand(B, -1, -1)

            # Pass query through transformer decoder with ViT features as context
            decoded = self.decoder(
                # Target is the learned query token
                tgt=query,
                # Memory contains the ViT feature tokens
                memory=tokens
            )

            # Extract the attended feature vector → (B,1024)
            hand_feat = decoded[:, 0, :]  # (B,1024)

            # Apply MLP head to predict MANO parameters → (B,61)
            theta = self.mlp_head(hand_feat)  # (B,61)

        # Return predicted MANO parameters
        return theta


# ========== TEST CODE ==========
# Run test if this file is executed directly (uses FreiHAND dataset)
if __name__ == "__main__":

    # Import custom dataset class
    from dataset import FreiHANDDataset

    # Determine device for computation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create dataset instance with specified configuration
    dataset = FreiHANDDataset(
        # Path to FreiHAND training data
        data_root="data/FreiHAND/training",
        # Limit to 1 sample for quick testing
        max_samples=1
    )

    # Load first sample from dataset
    img, pose, shape = dataset[0]
    # Add batch dimension to image
    img = img.unsqueeze(0).to(device)

    # Create model instance and move to device
    model = MANORegressor().to(device)
    # Set model to evaluation mode (disables dropout, batch norm)
    model.eval()

    # Run forward pass without computing gradients
    with torch.no_grad():
        # Get model predictions
        pred = model(img)

    # Print output shape for verification
    print("Output shape:", pred.shape)
    # Expected: torch.Size([1, 61])
