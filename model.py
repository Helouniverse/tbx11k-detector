import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class AttentionGuidedDeiT(nn.Module):
    def __init__(self, make_hybrid=True, num_classes=1):
        """
        DeiT Model with Attention Extraction for Weakly Supervised Object Detection.
        
        Args:
            make_hybrid (bool): If True, incorporates a small CNN (ResNet-style) 
                                processing line alongside the Transformer.
            num_classes (int): Number of output classes (1 for TB vs Normal Binary Classification).
        """
        super().__init__()
        # Load a pretrained Data-efficient Image Transformer (DeiT)
        # Using tiny/small for fast training and inference
        self.deit = timm.create_model('deit_tiny_patch16_224', pretrained=True)
        
        # We need to capture the attention from the last block
        self.last_attn = None
        self._register_attention_hook()
        
        # Original DeiT hidden size
        embed_dim = self.deit.embed_dim
        
        self.make_hybrid = make_hybrid
        if self.make_hybrid:
            # A tiny CNN (ResNet-like) that processes the image parallel to DeiT
            # Or processes the 14x14 token outputs. The paper used DeiT + ResNet-16.
            # Let's process the embedded patches (14x14) through a mini-CNN.
            self.cnn_hybrid = nn.Sequential(
                nn.Conv2d(embed_dim, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=2), # downsamples to 7x7
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1))
            )
            # Final classifier taking both DeiT CLS token and CNN features
            self.classifier = nn.Linear(embed_dim + 128, num_classes)
        else:
            self.classifier = nn.Linear(embed_dim, num_classes)

    def _register_attention_hook(self):
        """ Register a forward hook on the last attention layer of DeiT. """
        def hook(module, input, output):
            # The output of the Attention layer is usually (x, attn_weights) if configured, 
            # but timm's vision transformer Attention outputs just x.
            # However, we can hack it or use a specific timm feature.
            # But the actual attention weights are calculated internally: q @ k.T
            # A cleaner way in pure PyTorch is catching the Softmax output. 
            pass # We will handle hook logic dynamically below.
            
        # Actually, timm provides an easy way to get attention in some forks, 
        # but the most reliable way without breaking encapsulation is to wrap the forward block.
        # We'll hook into the Softmax of the last block's attention.
        last_block = self.deit.blocks[-1]
        
        # Disable fused attention in PyTorch 2.0+ which skips materializing the NxN attention map
        if hasattr(last_block.attn, 'fused_attn'):
            last_block.attn.fused_attn = False
            
        def attn_hook(module, input, output):
            # Output of softmax in attention is the attention map
            # shape: (B, num_heads, seq_len, seq_len)
            self.last_attn = output
            
        # The Softmax is usually last_block.attn.q_drop (it's actually just after q@k)
        # We'll hook the dropout that immediately follows the softmax in timm's Attention
        last_block.attn.attn_drop.register_forward_hook(attn_hook)

    def forward(self, x):
        # 1. Standard forward pass up to features
        # The hook will automatically catch self.last_attn
        
        # Instead of the raw deit(x) which just gives logits, we do a manual route:
        B = x.shape[0]
        x_patch = self.deit.patch_embed(x)
        cls_token = self.deit.cls_token.expand(B, -1, -1) 
        
        # DeiT might have distillation token too if it's distilled version, but standard tiny doesn't
        if hasattr(self.deit, 'dist_token') and self.deit.dist_token is not None:
            dist_token = self.deit.dist_token.expand(B, -1, -1)
            x_patch = torch.cat((cls_token, dist_token, x_patch), dim=1)
        else:
            x_patch = torch.cat((cls_token, x_patch), dim=1)
            
        x_patch = self.deit.pos_drop(x_patch + self.deit.pos_embed)
        
        # Pass through transformer blocks
        for blk in self.deit.blocks:
            x_patch = blk(x_patch)
            
        x_patch = self.deit.norm(x_patch)
        
        cls_feature = x_patch[:, 0] # CLS token output
        
        # 2. Extract Attention Map for the CLS token
        # self.last_attn is shape (B, num_heads, seq_len, seq_len)
        # We want how much the CLS token (index 0) attends to the spatial patches (index 1 to end)
        # Average across all heads
        attn_weights = self.last_attn.mean(dim=1).contiguous() # (B, seq_len, seq_len)
        cls_attn = attn_weights[:, 0, 1:].contiguous() # (B, num_patches)
        
        # Reshape to 2D grid (14x14 for 224x224 image with 16x16 patches)
        grid_size = int(cls_attn.shape[1] ** 0.5)
        cls_attn_map = cls_attn.view(B, grid_size, grid_size)
        
        # Scale to max=1 for IoU/MSE loss matching
        cls_max = cls_attn_map.max(dim=1, keepdim=True)[0].max(dim=2, keepdim=True)[0]
        cls_attn_map = cls_attn_map / (cls_max + 1e-8)
        
        # 3. Hybrid CNN path (optional)
        if self.make_hybrid:
            # Reshape tokens (excluding CLS) back to spatial grid
            spatial_features = x_patch[:, 1:].transpose(1, 2).contiguous().view(B, self.deit.embed_dim, grid_size, grid_size)
            cnn_features = self.cnn_hybrid(spatial_features) # (B, 128, 1, 1)
            cnn_features = cnn_features.flatten(1) # (B, 128)
            
            # Concat CLS and CNN
            combined = torch.cat([cls_feature, cnn_features], dim=1)
            logits = self.classifier(combined)
        else:
            logits = self.classifier(cls_feature)
            
        return logits, cls_attn_map

class AttentionGuidedLoss(nn.Module):
    def __init__(self, lambda_attn=0.5):
        super().__init__()
        self.lambda_attn = lambda_attn
        self.cls_criterion = nn.BCEWithLogitsLoss()
        
    def forward(self, logits, targets, attn_maps, gt_masks):
        """
        logits: (B, 1)
        targets: (B,)
        attn_maps: (B, 14, 14) from DeiT
        gt_masks: (B, 1, H, W) Ground truth bounding box masks (e.g. 512x512)
        """
        # 1. Classification Loss
        # Remove extra dim if targets is 1D
        targets_bce = targets.unsqueeze(1) if targets.dim() == 1 else targets
        loss_cls = self.cls_criterion(logits, targets_bce)
        
        # 2. Attention/Spatial Mask Loss
        # We only penalize attention on positive (TB) cases, because healthy has no region.
        # Mask targets: 1 if TB, 0 if healthy
        tb_indices = (targets == 1).nonzero(as_tuple=True)[0]
        
        loss_attn = torch.tensor(0.0, device=logits.device)
        if len(tb_indices) > 0:
            # Upsample the 14x14 attention map to match the gt_mask size (e.g., 512x512)
            attn_maps_tb = attn_maps[tb_indices].unsqueeze(1) # (N, 1, 14, 14)
            gt_masks_tb = gt_masks[tb_indices] # (N, 1, H, W)
            
            # Interpolate Attention to match ground truth mask dimensions
            attn_upsampled = F.interpolate(attn_maps_tb, size=(gt_masks.shape[2], gt_masks.shape[3]), 
                                           mode='bilinear', align_corners=False)
            
            # Use Mean Squared Error between the Softmax Attention distribution and binary GT Mask
            # L1 Loss or Dice/IoU loss also works well here
            loss_attn = F.l1_loss(attn_upsampled, gt_masks_tb)
            
        total_loss = loss_cls + (self.lambda_attn * loss_attn)
        return total_loss, loss_cls, loss_attn

# --- Quick Test Block ---
if __name__ == '__main__':
    model = AttentionGuidedDeiT(make_hybrid=True)
    # Dummy image (Batch=2, C=3, H=224, W=224)
    dummy_img = torch.randn(2, 3, 224, 224)
    logits, attn_map = model(dummy_img)
    
    print(f"Logits shape: {logits.shape}") # Should be (2, 1)
    print(f"Attention Map shape: {attn_map.shape}") # Should be (2, 14, 14)
    
    # Test loss
    criterion = AttentionGuidedLoss(lambda_attn=1.0)
    dummy_targets = torch.tensor([1.0, 0.0]) # 1 is TB, 0 is Healthy
    dummy_masks = torch.zeros(2, 1, 512, 512)
    dummy_masks[0, 0, 100:200, 100:200] = 1.0 # Add a bounding box for the TB sample
    
    total, lcls, lattn = criterion(logits, dummy_targets, attn_map, dummy_masks)
    print(f"Total Loss: {total.item():.4f} | Cls: {lcls.item():.4f} | Attn: {lattn.item():.4f}")
    print("Model architecture built successfully!")
