"""Clip encoders return [batch, tokens, 256]; decoders reconstruct 30 frames."""

import torch
from torch import nn
from torch.nn import functional as F


class TemporalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.conv = nn.Conv1d(512, 512, 3, padding=dilation, dilation=dilation)
        self.norm = nn.GroupNorm(32, 512)

    def forward(self, x):
        return x + F.gelu(self.norm(self.conv(x)))


def temporal_stack():
    return nn.Sequential(*(TemporalBlock(d) for d in (1, 2, 4)))


class AngleEncoder(nn.Module):
    def __init__(self, channels, tokens):
        super().__init__()
        self.tokens = tokens
        self.in_proj = nn.Conv1d(channels, 512, 1)
        self.blocks = temporal_stack()
        self.to_code = nn.Conv1d(512, 256, 1)

    def forward(self, x):
        x = x.reshape(len(x), 30, -1).transpose(1, 2).contiguous()
        features = self.to_code(self.blocks(self.in_proj(x)))
        return F.adaptive_avg_pool1d(features, self.tokens).transpose(1, 2).contiguous()


class PoseEncoder(nn.Module):
    def __init__(self, tokens):
        super().__init__()
        self.tokens = tokens
        self.conv = nn.Sequential(
            nn.Conv2d(3, 512, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(512, 512, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(512, 512, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self.to_code = nn.Linear(512, 256)

    def forward(self, x):
        x = x.reshape(len(x), 30, 25, 3).permute(0, 3, 1, 2).contiguous()
        features = F.adaptive_avg_pool2d(self.conv(x), (self.tokens, 1))
        return self.to_code(features.squeeze(-1).transpose(1, 2).contiguous())


class EMGEncoder(nn.Module):
    def __init__(self, channels, tokens):
        super().__init__()
        self.channels, self.tokens = channels, tokens
        self.conv = nn.Conv1d(channels, channels * 512, 3, padding=1, groups=channels)
        self.cls = nn.Parameter(torch.zeros(1, 1, 512))
        self.pos = nn.Parameter(torch.zeros(1, 1 + 10 * channels, 512))
        # Retain the layer indices used by the original checkpoints.
        self.blocks = nn.ModuleList()
        for _ in range(2):
            self.blocks.extend(
                [
                    nn.MultiheadAttention(512, 8, batch_first=True),
                    nn.LayerNorm(512),
                    nn.Sequential(
                        nn.Linear(512, 1536), nn.GELU(), nn.Identity(), nn.Linear(1536, 512)
                    ),
                    nn.LayerNorm(512),
                    nn.Identity(),
                ]
            )
        self.out_norm = nn.LayerNorm(512)
        self.to_code = nn.Linear(512, 256)

    def forward(self, x):
        n = len(x)
        x = x.reshape(n, 30, self.channels).transpose(1, 2).contiguous()
        features = F.adaptive_avg_pool1d(F.gelu(self.conv(x)), 10)
        features = features.view(n, self.channels, 512, 10).transpose(2, 3).reshape(n, -1, 512)
        z = torch.cat((self.cls.expand(n, -1, -1), features), 1) + self.pos
        for i in range(0, len(self.blocks), 5):
            attn, norm1, ffn, norm2, drop = (self.blocks[i + j] for j in range(5))
            z = norm1(z + drop(attn(z, z, z, need_weights=False)[0]))
            z = norm2(z + drop(ffn(z)))
        if self.tokens == 1:
            return self.to_code(self.out_norm(z[:, 0])).unsqueeze(1)
        z = self.out_norm(z[:, 1:]).transpose(1, 2).contiguous()
        return self.to_code(F.adaptive_avg_pool1d(z, self.tokens).transpose(1, 2).contiguous())


class ClipDecoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, 256, 30))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.in_proj = nn.Conv1d(256, 512, 1)
        self.blocks = temporal_stack()
        self.to_frame = nn.Conv1d(512, channels, 1)

    def forward(self, codes):
        x = codes.transpose(1, 2).contiguous()
        if x.shape[2] == 1:
            x = x.repeat(1, 1, 30)
        else:
            x = F.interpolate(x, size=30, mode="linear", align_corners=False)
        x = self.blocks(self.in_proj(x + self.pos_embed))
        return self.to_frame(x).transpose(1, 2).flatten(1)
