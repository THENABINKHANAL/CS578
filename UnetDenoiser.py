import torch
import torch.nn as nn
import math

class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal time embeddings as used in Transformer"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class ResidualBlock(nn.Module):
    """Residual block with group normalization and time embedding"""
    def __init__(self, in_channels, out_channels, time_emb_dim, dropout=0.1):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        
        self.block1 = nn.Sequential(
            nn.GroupNorm(32, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1)
        )
        
        self.block2 = nn.Sequential(
            nn.GroupNorm(32, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x, t):
        h = self.block1(x)
        h = h + self.time_mlp(t)[:, :, None, None]
        h = self.block2(h)
        return h + self.shortcut(x)


class AttentionBlock(nn.Module):
    """Self-attention block with group normalization"""
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
    
    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        
        # Reshape for multi-head attention
        q = q.view(B, self.num_heads, C // self.num_heads, H * W).transpose(-2, -1)
        k = k.view(B, self.num_heads, C // self.num_heads, H * W).transpose(-2, -1)
        v = v.view(B, self.num_heads, C // self.num_heads, H * W).transpose(-2, -1)
        
        # Attention
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(C // self.num_heads), dim=-1)
        h = torch.matmul(attn, v)
        
        # Reshape back
        h = h.transpose(-2, -1).contiguous().view(B, C, H, W)
        h = self.proj(h)
        
        return x + h


class Downsample(nn.Module):
    """Downsampling layer"""
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
    
    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """Upsampling layer"""
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
    
    def forward(self, x):
        x = nn.functional.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


class UnetDenoiser(nn.Module):
    """
    Label-conditioned UNet architecture from DDPM paper for 32x32 images
    
    Architecture:
    - Input: 32x32
    - Level 0: 32x32, 128 channels
    - Level 1: 16x16, 256 channels (with attention)
    - Level 2: 8x8, 256 channels
    - Level 3: 4x4, 256 channels
    """
    def __init__(self, image_channels=3, num_classes=10, model_channels=128, dropout=0.1):
        super().__init__()
        
        # Time embedding
        time_emb_dim = model_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(model_channels),
            nn.Linear(model_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        # Label embedding
        self.label_emb = nn.Embedding(num_classes, time_emb_dim)
        
        # Initial convolution
        self.conv_in = nn.Conv2d(image_channels, model_channels, 3, padding=1)
        
        # Encoder
        # Level 0: 32x32, 128 -> 128
        self.down0_block1 = ResidualBlock(128, 128, time_emb_dim, dropout)
        self.down0_block2 = ResidualBlock(128, 128, time_emb_dim, dropout)
        self.down0_sample = Downsample(128)
        
        # Level 1: 16x16, 128 -> 256 (with attention)
        self.down1_block1 = ResidualBlock(128, 256, time_emb_dim, dropout)
        self.down1_attn1 = AttentionBlock(256)
        self.down1_block2 = ResidualBlock(256, 256, time_emb_dim, dropout)
        self.down1_attn2 = AttentionBlock(256)
        self.down1_sample = Downsample(256)
        
        # Level 2: 8x8, 256 -> 256
        self.down2_block1 = ResidualBlock(256, 256, time_emb_dim, dropout)
        self.down2_block2 = ResidualBlock(256, 256, time_emb_dim, dropout)
        self.down2_sample = Downsample(256)
        
        # Level 3: 4x4, 256 -> 256
        self.down3_block1 = ResidualBlock(256, 256, time_emb_dim, dropout)
        self.down3_block2 = ResidualBlock(256, 256, time_emb_dim, dropout)
        
        # Middle: 4x4, 256
        self.mid_block1 = ResidualBlock(256, 256, time_emb_dim, dropout)
        self.mid_attn = AttentionBlock(256)
        self.mid_block2 = ResidualBlock(256, 256, time_emb_dim, dropout)
        
        # Decoder
        # Level 3: 4x4, 512 -> 256
        self.up3_block1 = ResidualBlock(512, 256, time_emb_dim, dropout)
        self.up3_block2 = ResidualBlock(512, 256, time_emb_dim, dropout)
        self.up3_block3 = ResidualBlock(512, 256, time_emb_dim, dropout)
        self.up3_sample = Upsample(256)
        
        # Level 2: 8x8, 512 -> 256
        self.up2_block1 = ResidualBlock(512, 256, time_emb_dim, dropout)
        self.up2_block2 = ResidualBlock(512, 256, time_emb_dim, dropout)
        self.up2_block3 = ResidualBlock(512, 256, time_emb_dim, dropout)
        self.up2_sample = Upsample(256)
        
        # Level 1: 16x16, 512 -> 256 (with attention)
        self.up1_block1 = ResidualBlock(512, 256, time_emb_dim, dropout)
        self.up1_attn1 = AttentionBlock(256)
        self.up1_block2 = ResidualBlock(512, 256, time_emb_dim, dropout)
        self.up1_attn2 = AttentionBlock(256)
        self.up1_block3 = ResidualBlock(384, 256, time_emb_dim, dropout)
        self.up1_attn3 = AttentionBlock(256)
        self.up1_sample = Upsample(256)
        
        # Level 0: 32x32, 384 -> 128
        self.up0_block1 = ResidualBlock(384, 128, time_emb_dim, dropout)
        self.up0_block2 = ResidualBlock(256, 128, time_emb_dim, dropout)
        self.up0_block3 = ResidualBlock(128, 128, time_emb_dim, dropout)
        
        # Output
        self.conv_out = nn.Sequential(
            nn.GroupNorm(32, 128),
            nn.SiLU(),
            nn.Conv2d(128, image_channels, 3, padding=1)
        )
    
    def forward(self, x, timesteps, labels):
        """
        Args:
            x: Input tensor of shape (B, C, 32, 32)
            timesteps: Timestep tensor of shape (B,)
            labels: Label tensor of shape (B,) with integer class labels
        """
        # Time embedding
        t = self.time_mlp(timesteps)
        
        # Label embedding and combine with time
        label_emb = self.label_emb(labels)
        t = t + label_emb
        
        # Initial convolution
        x = self.conv_in(x)
        
        # Encoder with skip connections
        # Level 0
        s0_1 = self.down0_block1(x, t)
        s0_2 = self.down0_block2(s0_1, t)
        x = self.down0_sample(s0_2)
        
        # Level 1 (with attention)
        s1_1 = self.down1_block1(x, t)
        s1_1 = self.down1_attn1(s1_1)
        s1_2 = self.down1_block2(s1_1, t)
        s1_2 = self.down1_attn2(s1_2)
        x = self.down1_sample(s1_2)
        
        # Level 2
        s2_1 = self.down2_block1(x, t)
        s2_2 = self.down2_block2(s2_1, t)
        x = self.down2_sample(s2_2)
        
        # Level 3
        s3_1 = self.down3_block1(x, t)
        s3_2 = self.down3_block2(s3_1, t)
        
        # Middle
        x = self.mid_block1(s3_2, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)
        
        # Decoder with skip connections
        # Level 3
        x = self.up3_block1(torch.cat([x, s3_2], dim=1), t)
        x = self.up3_block2(torch.cat([x, s3_1], dim=1), t)
        x = self.up3_block3(torch.cat([x, self.down2_sample(s2_2)], dim=1), t)
        x = self.up3_sample(x)
        
        # Level 2
        x = self.up2_block1(torch.cat([x, s2_2], dim=1), t)
        x = self.up2_block2(torch.cat([x, s2_1], dim=1), t)
        x = self.up2_block3(torch.cat([x, self.down1_sample(s1_2)], dim=1), t)
        x = self.up2_sample(x)
        
        # Level 1 (with attention)
        x = self.up1_block1(torch.cat([x, s1_2], dim=1), t)
        x = self.up1_attn1(x)
        x = self.up1_block2(torch.cat([x, s1_1], dim=1), t)
        x = self.up1_attn2(x)
        x = self.up1_block3(torch.cat([x, self.down0_sample(s0_2)], dim=1), t)
        x = self.up1_attn3(x)
        x = self.up1_sample(x)
        
        # Level 0
        x = self.up0_block1(torch.cat([x, s0_2], dim=1), t)
        x = self.up0_block2(torch.cat([x, s0_1], dim=1), t)
        x = self.up0_block3(x, t)
        
        # Output
        x = self.conv_out(x)
        
        return x