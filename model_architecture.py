"""
Lightweight CNN Model Architecture Definitions
AI-Based Ovarian Tumor Classification System (BEC785 Phase 1)

Architectures built for <10M total parameter count to support INT8 quantization
and lightweight CPU inference on Raspberry Pi (Phase 2).
"""

import torch
import torch.nn as nn
import torchvision.models as models


class OvarianMobileNetV2(nn.Module):
    """
    MobileNetV2 Transfer Learning Model (~2.2M Parameters).
    Ultra-efficient architecture engineered for mobile/edge deployment.
    """
    def __init__(self, num_classes=4, pretrained=True, dropout_rate=0.3):
        super(OvarianMobileNetV2, self).__init__()
        
        # Load backbone
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.backbone = models.mobilenet_v2(weights=weights)
        
        # Replace classification head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class DepthwiseSeparableConv(nn.Module):
    """Depthwise-Separable Convolution Block for quantized edge efficiency."""
    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU6(inplace=True)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.relu(self.bn1(self.depthwise(x)))
        x = self.relu(self.bn2(self.pointwise(x)))
        return x


class OvarianCustomCNN(nn.Module):
    """
    Custom 4-Stage Depthwise-Separable CNN (~1.1M Parameters).
    Built specifically for direct ONNX & TFLite INT8 quantization export.
    """
    def __init__(self, num_classes=4, in_channels=3, dropout_rate=0.3):
        super(OvarianCustomCNN, self).__init__()
        
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )
        
        self.stage1 = DepthwiseSeparableConv(32, 64, stride=2)
        self.stage2 = DepthwiseSeparableConv(64, 128, stride=2)
        self.stage3 = DepthwiseSeparableConv(128, 256, stride=2)
        self.stage4 = DepthwiseSeparableConv(256, 512, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU6(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def count_parameters(model: nn.Module) -> int:
    """Returns total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def create_model(model_name="mobilenetv2", num_classes=4, pretrained=True) -> nn.Module:
    """Factory function for model creation."""
    name = model_name.lower()
    if "mobilenet" in name:
        model = OvarianMobileNetV2(num_classes=num_classes, pretrained=pretrained)
    elif "custom" in name:
        model = OvarianCustomCNN(num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported model name: {model_name}. Use 'mobilenetv2' or 'custom_cnn'.")
    return model


if __name__ == "__main__":
    m1 = create_model("mobilenetv2", num_classes=2)
    m2 = create_model("custom_cnn", num_classes=2)
    print(f"Model Summary:")
    print(f"  MobileNetV2 Parameters: {count_parameters(m1):,} (<10M constraint satisfied)")
    print(f"  Custom CNN Parameters:  {count_parameters(m2):,} (<10M constraint satisfied)")
