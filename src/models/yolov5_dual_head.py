# === FILE: src/models/yolov5_dual_head.py ===
"""
YOLOv5 Dual-Head Architecture for Few-Shot Object Detection.

This module implements a modified YOLOv5m architecture with:
1. Standard YOLO head for localization (bbox + objectness)
2. Prototype-based classification head for few-shot learning
3. Feature projection layer for embedding extraction
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms


class ConvBlock(nn.Module):
    """Standard convolution block with BatchNorm and SiLU activation."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Standard bottleneck block for YOLOv5."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        groups: int = 1,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        
        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1)
        self.cv2 = ConvBlock(hidden_channels, out_channels, kernel_size=3)
        self.shortcut = shortcut and in_channels == out_channels
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cv2(self.cv1(x))
        if self.shortcut:
            return x + out
        return out


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions - YOLOv5 building block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_bottlenecks: int = 1,
        shortcut: bool = True,
        groups: int = 1,
        expansion: float = 0.5,
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        
        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1)
        self.cv2 = ConvBlock(in_channels, hidden_channels, kernel_size=1)
        self.m = nn.Sequential(*[
            Bottleneck(hidden_channels, hidden_channels, shortcut, groups, expansion=1.0)
            for _ in range(n_bottlenecks)
        ])
        self.cv3 = ConvBlock(2 * hidden_channels, out_channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.m(self.cv1(x))
        y2 = self.cv2(x)
        return self.cv3(torch.cat([y1, y2], dim=1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast version."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        hidden_channels = in_channels // 2
        self.cv1 = ConvBlock(in_channels, hidden_channels, kernel_size=1)
        self.cv2 = ConvBlock(hidden_channels * 4, out_channels, kernel_size=1)
        self.m = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))


class YOLOv5Backbone(nn.Module):
    """
    YOLOv5 backbone architecture.
    
    Implements the standard YOLOv5m backbone with CSPDarknet structure.
    """
    
    def __init__(
        self,
        input_channels: int = 3,
        depths: List[int] = None,
        channels: List[int] = None,
    ) -> None:
        super().__init__()
        
        if depths is None:
            depths = [3, 6, 9, 3]  # YOLOv5m depths
        if channels is None:
            channels = [64, 128, 256, 512, 1024]  # YOLOv5m channels
        
        self.channels = channels
        
        # Stem
        self.stem = ConvBlock(input_channels, channels[0], kernel_size=6, stride=2, padding=2)
        
        # Stage 1
        self.stage1 = nn.Sequential(
            ConvBlock(channels[0], channels[1], kernel_size=3, stride=2),
            C3(channels[1], channels[1], n_bottlenecks=depths[0]),
        )
        
        # Stage 2
        self.stage2 = nn.Sequential(
            ConvBlock(channels[1], channels[2], kernel_size=3, stride=2),
            C3(channels[2], channels[2], n_bottlenecks=depths[1]),
        )
        
        # Stage 3
        self.stage3 = nn.Sequential(
            ConvBlock(channels[2], channels[3], kernel_size=3, stride=2),
            C3(channels[3], channels[3], n_bottlenecks=depths[2]),
        )
        
        # Stage 4 with SPPF
        self.stage4 = nn.Sequential(
            ConvBlock(channels[3], channels[4], kernel_size=3, stride=2),
            SPPF(channels[4], channels[4], kernel_size=5),
            C3(channels[4], channels[4], n_bottlenecks=depths[3], shortcut=False),
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass returning multi-scale features.
        
        Returns:
            Dictionary with feature maps at different scales:
            - p3: Features from stage2 (for small objects)
            - p4: Features from stage3 (for medium objects)
            - p5: Features from stage4 (for large objects)
        """
        x = self.stem(x)
        p3 = self.stage1(x)
        p3 = self.stage2(p3)
        p4 = self.stage3(p3)
        p5 = self.stage4(p4)
        
        return {"p3": p3, "p4": p4, "p5": p5}


class YOLOv5Neck(nn.Module):
    """
    YOLOv5 PANet neck for feature fusion.
    
    Combines top-down and bottom-up pathways for multi-scale feature fusion.
    """
    
    def __init__(self, channels: List[int] = None) -> None:
        super().__init__()
        
        if channels is None:
            channels = [256, 512, 1024]  # P3, P4, P5 channels
        
        self.channels = channels
        
        # Top-down pathway
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        
        # Lateral connections
        self.lateral_p4 = ConvBlock(channels[2], channels[1], kernel_size=1)
        self.lateral_p3 = ConvBlock(channels[1], channels[0], kernel_size=1)
        
        # Fusion blocks
        self.fusion_p4 = C3(channels[1] * 2, channels[1], n_bottlenecks=3, shortcut=False)
        self.fusion_p3 = C3(channels[0] * 2, channels[0], n_bottlenecks=3, shortcut=False)
        
        # Bottom-up pathway
        self.downsample_p3 = ConvBlock(channels[0], channels[0], kernel_size=3, stride=2)
        self.downsample_p4 = ConvBlock(channels[1], channels[1], kernel_size=3, stride=2)
        
        # Final fusion
        self.fusion_p4_out = C3(channels[0] * 2, channels[1], n_bottlenecks=3, shortcut=False)
        self.fusion_p5_out = C3(channels[1] * 2, channels[2], n_bottlenecks=3, shortcut=False)
    
    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass with PANet feature fusion.
        
        Args:
            features: Dictionary with p3, p4, p5 feature maps
            
        Returns:
            Dictionary with fused feature maps n3, n4, n5
        """
        p3, p4, p5 = features["p3"], features["p4"], features["p5"]
        
        # Top-down
        p5_lateral = self.lateral_p4(p5)
        p4_up = self.upsample(p5_lateral)
        p4_fused = torch.cat([p4_up, p4], dim=1)
        p4_fused = self.fusion_p4(p4_fused)
        
        p4_lateral = self.lateral_p3(p4_fused)
        p3_up = self.upsample(p4_lateral)
        p3_fused = torch.cat([p3_up, p3], dim=1)
        n3 = self.fusion_p3(p3_fused)
        
        # Bottom-up
        n3_down = self.downsample_p3(n3)
        n4_fused = torch.cat([n3_down, p4_fused], dim=1)
        n4 = self.fusion_p4_out(n4_fused)
        
        n4_down = self.downsample_p4(n4)
        n5_fused = torch.cat([n4_down, p5_lateral], dim=1)
        n5 = self.fusion_p5_out(n5_fused)
        
        return {"n3": n3, "n4": n4, "n5": n5}


class YOLOHead(nn.Module):
    """
    Standard YOLO detection head for localization and objectness.
    
    Predicts bounding boxes, objectness scores, and class probabilities
    at three different scales.
    """
    
    def __init__(
        self,
        in_channels: List[int],
        num_classes: int,
        num_anchors: int = 3,
    ) -> None:
        super().__init__()
        
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.in_channels = in_channels
        
        # Detection heads for each scale
        self.heads = nn.ModuleList()
        for ch in in_channels:
            self.heads.append(
                nn.Conv2d(
                    ch,
                    num_anchors * (5 + num_classes),  # x, y, w, h, obj + classes
                    kernel_size=1,
                )
            )
    
    def forward(self, features: Dict[str, torch.Tensor]) -> List[torch.Tensor]:
        """
        Forward pass producing detections at multiple scales.
        
        Args:
            features: Dictionary with n3, n4, n5 feature maps
            
        Returns:
            List of tensors [B, num_anchors*(5+num_classes), H, W] for each scale
        """
        outputs = []
        for i, (name, feat) in enumerate(features.items()):
            if name.startswith("n"):
                out = self.heads[i](feat)
                outputs.append(out)
        return outputs


class FeatureProjection(nn.Module):
    """
    Feature projection layer for embedding extraction.
    
    Projects neck features to a fixed-dimensional embedding space
    using 1x1 convolution followed by global average pooling.
    """
    
    def __init__(
        self,
        in_channels: int,
        feature_dim: int = 256,
    ) -> None:
        super().__init__()
        
        self.feature_dim = feature_dim
        
        # 1x1 convolution for channel reduction
        self.project = nn.Sequential(
            nn.Conv2d(in_channels, feature_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(feature_dim),
            nn.SiLU(inplace=True),
        )
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool2d(1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract embeddings from feature maps.
        
        Args:
            x: Input feature tensor [B, C, H, W]
            
        Returns:
            Embedding tensor [B, feature_dim]
        """
        x = self.project(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        return x


class YOLOv5DualHead(nn.Module):
    """
    YOLOv5 with dual heads for few-shot object detection.
    
    Architecture:
    1. Backbone: YOLOv5m CSPDarknet
    2. Neck: PANet feature fusion
    3. YOLO Head: Standard detection head for localization
    4. Projection: Feature embedding extraction
    5. Proto Head: Prototype-based classification (external)
    
    The model outputs both localization predictions and feature embeddings
    for prototype-based few-shot classification.
    """
    
    def __init__(
        self,
        num_classes: int = 4,
        feature_dim: int = 256,
        pretrained: bool = False,
        pretrained_weights: Optional[str] = None,
    ) -> None:
        """
        Initialize the dual-head YOLOv5 model.
        
        Args:
            num_classes: Number of object classes
            feature_dim: Dimension of feature embeddings
            pretrained: Whether to use pretrained weights
            pretrained_weights: Path to pretrained weights file
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        
        # Backbone
        self.backbone = YOLOv5Backbone()
        
        # Neck
        self.neck = YOLOv5Neck(channels=[256, 512, 1024])
        
        # YOLO Head for localization
        self.yolo_head = YOLOHead(
            in_channels=[256, 512, 1024],
            num_classes=num_classes,
        )
        
        # Feature projection (using P4/neck output)
        self.projection = FeatureProjection(
            in_channels=512,  # P4 channel size
            feature_dim=feature_dim,
        )
        
        # Initialize weights
        self._initialize_weights()
        
        # Load pretrained weights if specified
        if pretrained and pretrained_weights is not None:
            self.load_pretrained(pretrained_weights)
    
    def _initialize_weights(self) -> None:
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
    
    def load_pretrained(self, weights_path: str) -> None:
        """Load pretrained weights."""
        try:
            state_dict = torch.load(weights_path, map_location="cpu")
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            
            # Filter matching keys
            model_dict = self.state_dict()
            filtered_dict = {k: v for k, v in state_dict.items() 
                           if k in model_dict and v.shape == model_dict[k].shape}
            
            self.load_state_dict(filtered_dict, strict=False)
            print(f"Loaded {len(filtered_dict)} pretrained weights from {weights_path}")
        except Exception as e:
            print(f"Warning: Failed to load pretrained weights: {e}")
    
    def extract_features(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Extract multi-scale features and embeddings.
        
        Args:
            x: Input images [B, 3, H, W]
            
        Returns:
            Tuple of (neck_features, embeddings)
        """
        # Backbone
        backbone_feats = self.backbone(x)
        
        # Neck
        neck_feats = self.neck(backbone_feats)
        
        # Extract embeddings from P4
        embeddings = self.projection(neck_feats["n4"])
        
        return neck_feats, embeddings
    
    def forward(
        self,
        x: torch.Tensor,
        return_embeddings: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input images [B, 3, H, W]
            return_embeddings: Whether to return feature embeddings
            
        Returns:
            Dictionary containing:
                - detections: List of detection tensors at each scale
                - embeddings: Feature embeddings [B, feature_dim] (if return_embeddings)
        """
        # Extract features
        neck_feats, embeddings = self.extract_features(x)
        
        # YOLO head predictions
        detections = self.yolo_head(neck_feats)
        
        result = {"detections": detections}
        if return_embeddings:
            result["embeddings"] = embeddings
        
        return result
    
    def decode_detections(
        self,
        detections: List[torch.Tensor],
        img_size: Tuple[int, int] = (640, 640),
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.45,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Decode raw detections to bounding boxes.
        
        Args:
            detections: Raw detection tensors from forward pass
            img_size: Original image size (H, W)
            conf_threshold: Confidence threshold
            nms_threshold: NMS IoU threshold
            
        Returns:
            List of dictionaries per image containing:
                - bboxes: Tensor[N, 4] in (x_min, y_min, x_max, y_max) format
                - scores: Tensor[N] confidence scores
                - labels: Tensor[N] class labels
        """
        results = []
        batch_size = detections[0].size(0)
        
        for i in range(batch_size):
            all_bboxes = []
            all_scores = []
            all_labels = []
            
            for scale_idx, det in enumerate(detections):
                # Get predictions for this image and scale
                pred = det[i]  # [num_anchors*(5+num_classes), H, W]
                
                # Reshape to [num_anchors, 5+num_classes, H, W]
                num_anchors = self.yolo_head.num_anchors
                pred = pred.view(num_anchors, 5 + self.num_classes, -1)
                pred = pred.permute(2, 0, 1).contiguous()  # [H*W, num_anchors, 5+num_classes]
                pred = pred.view(-1, 5 + self.num_classes)
                
                # Decode box predictions
                grid_size = pred.size(0)
                anchors = self._get_anchors(scale_idx, grid_size, img_size)
                
                boxes = self._decode_boxes(pred[:, :4], anchors)
                obj_scores = torch.sigmoid(pred[:, 4])
                class_scores = torch.sigmoid(pred[:, 5:])
                
                # Combine scores
                conf_scores = obj_scores * class_scores.max(dim=1)[0]
                labels = class_scores.argmax(dim=1)
                
                # Filter by confidence
                mask = conf_scores > conf_threshold
                if mask.sum() == 0:
                    continue
                
                boxes = boxes[mask]
                scores = conf_scores[mask]
                lbls = labels[mask]
                
                all_bboxes.append(boxes)
                all_scores.append(scores)
                all_labels.append(lbls)
            
            if len(all_bboxes) == 0:
                results.append({
                    "bboxes": torch.zeros(0, 4),
                    "scores": torch.zeros(0),
                    "labels": torch.zeros(0, dtype=torch.long),
                })
                continue
            
            # Concatenate all scales
            boxes = torch.cat(all_bboxes)
            scores = torch.cat(all_scores)
            labels = torch.cat(all_labels)
            
            # Apply NMS per class
            keep_indices = []
            for cls in range(self.num_classes):
                cls_mask = labels == cls
                if cls_mask.sum() == 0:
                    continue
                
                cls_boxes = boxes[cls_mask]
                cls_scores = scores[cls_mask]
                cls_indices = torch.arange(len(boxes))[cls_mask]
                
                keep = nms(cls_boxes, cls_scores, nms_threshold)
                keep_indices.extend(cls_indices[keep].tolist())
            
            if len(keep_indices) == 0:
                results.append({
                    "bboxes": torch.zeros(0, 4),
                    "scores": torch.zeros(0),
                    "labels": torch.zeros(0, dtype=torch.long),
                })
            else:
                keep_indices = torch.tensor(keep_indices, dtype=torch.long)
                results.append({
                    "bboxes": boxes[keep_indices],
                    "scores": scores[keep_indices],
                    "labels": labels[keep_indices],
                })
        
        return results
    
    def _get_anchors(
        self,
        scale_idx: int,
        grid_size: int,
        img_size: Tuple[int, int],
    ) -> torch.Tensor:
        """Get anchor boxes for a given scale."""
        # YOLOv5 default anchors
        anchors = [
            [(10, 13), (16, 30), (33, 23)],  # P3
            [(30, 61), (62, 45), (59, 119)],  # P4
            [(116, 90), (156, 198), (373, 326)],  # P5
        ]
        
        h, w = img_size
        stride = h // (grid_size ** 0.5)
        
        anchor_tensor = torch.tensor(anchors[scale_idx], dtype=torch.float32)
        return anchor_tensor / stride
    
    def _decode_boxes(
        self,
        pred: torch.Tensor,
        anchors: torch.Tensor,
    ) -> torch.Tensor:
        """Decode predicted box offsets to absolute coordinates."""
        # pred: [N, 4] (tx, ty, tw, th)
        # anchors: [num_anchors, 2]
        
        num_anchors = anchors.size(0)
        grid_size = pred.size(0) // num_anchors
        
        # Reshape
        pred = pred.view(grid_size, num_anchors, 4)
        anchors = anchors.view(1, num_anchors, 2)
        
        # Generate grid
        device = pred.device
        grid_y = torch.arange(grid_size ** 0.5, device=device).view(-1, 1)
        grid_x = torch.arange(grid_size ** 0.5, device=device).view(1, -1)
        grid = torch.cat([
            grid_x.expand(int(grid_size ** 0.5), -1).reshape(-1, 1),
            grid_y.expand(-1, int(grid_size ** 0.5)).reshape(-1, 1),
        ], dim=-1).float()
        grid = grid.repeat(1, num_anchors).view(-1, 2)
        
        # Decode
        tx, ty, tw, th = pred.unbind(dim=-1)
        cx = torch.sigmoid(tx) + grid[:, 0]
        cy = torch.sigmoid(ty) + grid[:, 1]
        w = torch.exp(tw) * anchors[:, 0]
        h = torch.exp(th) * anchors[:, 1]
        
        # Normalize to [0, 1]
        grid_dim = int(grid_size ** 0.5)
        cx = cx / grid_dim
        cy = cy / grid_dim
        w = w / grid_dim
        h = h / grid_dim
        
        return torch.stack([cx, cy, w, h], dim=-1).view(-1, 4)
