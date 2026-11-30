"""Classification initialization retained from the supplied newer config."""
from pathlib import Path
import torch
import torch.nn as nn
INIT_STD = 0.02
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_CACHE_DIR = str(Path(__file__).resolve().parents[1] / "dataset_cache")

def initialize_weights(model, num_classes=None):
    for m in model.modules():
        # 1. Convolutional Layers (CNNs like VGG/ResNet)
        if isinstance(m, nn.Conv2d):
            # CHANGED: 'fan_in' to 'fan_out' to match the ResNet code
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
                
        # 2. Normalization Layers (1D for Tabular, 2D for CNNs, LayerNorm for Transformers)
        # CHANGED: Added nn.GroupNorm to strictly match resnet.py
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            if hasattr(m, 'weight') and m.weight is not None:
                nn.init.constant_(m.weight, 1)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias, 0)
                
        # 3. Linear Layers (MLP, FT-Transformer, and CNN Classification Heads)
        elif isinstance(m, nn.Linear):
            if num_classes is not None and m.out_features == num_classes:
                # Classification head
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
            else:
                # Hidden linear layers (Kaiming works well for ReLU MLPs and generic projections)
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
                
        # 4. Embeddings (Categorical Features in FT-Transformers)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.01)

    # 5. ResNet-specific Zero-initialization (Safely ignored by MLPs/Transformers)
    for m in model.modules():
        if type(m).__name__ == 'Bottleneck' and hasattr(m, 'bn3'):
            nn.init.constant_(m.bn3.weight, 0)
        elif type(m).__name__ == 'BasicBlock' and hasattr(m, 'bn2'):
            nn.init.constant_(m.bn2.weight, 0)
