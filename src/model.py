import torch.nn as nn
import timm

def build_classifier(num_classes=9, pretrained=True):
    """
    Builds a DenseNet-161 model with a rich 2-layer classification head.
    Upgraded from DenseNet-121 → DenseNet-161 for improved feature extraction.
    Head: Dropout → BN → FC(512) → GELU → Dropout → FC(num_classes)
    """
    # Upgrade backbone: DenseNet-161 has 2208 output features vs 1024 in DenseNet-121
    model = timm.create_model('densenet161', pretrained=pretrained, num_classes=num_classes)

    in_features = model.classifier.in_features  # 2208

    # Richer 2-layer head with BatchNorm and GELU for better convergence
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.BatchNorm1d(in_features),
        nn.Linear(in_features, 512),
        nn.GELU(),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes)
    )

    return model
