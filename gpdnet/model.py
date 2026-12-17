"""Stage 2. One observed stream, one input-side prior, one shared temporal stack."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .prior import DIMENSIONS, Prior


class ConvTrans(nn.Module):
    """MIA-style convolution and transformer, without subject-specific conditioning."""

    def __init__(self, inputs, outputs, *, paper_init=False):
        super().__init__()
        # The original ConvTrans initialized a spare linear head before the convolution.
        # Reproduce its random draws without registering unused inference parameters.
        gait_adapter = paper_init and inputs in (6, 12)
        if paper_init:
            nn.Linear(128 if inputs == 75 else 126, 8)
        self.conv1 = nn.Conv2d(1, 126, (8 if gait_adapter else inputs, 9), padding=(0, 4))
        phase = torch.arange(30)[:, None] * torch.exp(
            torch.arange(0, 126, 2) * -math.log(10000.0) / 126
        )
        self.register_buffer("positions", torch.stack((phase.sin(), phase.cos()), -1).flatten(1))
        self.dropout = nn.Dropout(0.1)
        layer = nn.TransformerEncoderLayer(128, 16)
        self.transformer0 = nn.TransformerEncoder(layer, 8, enable_nested_tensor=False)
        self.out0 = nn.Linear(128, 75 if gait_adapter else outputs)
        if gait_adapter:
            self.conv1 = nn.Conv2d(1, 126, (inputs, 9), padding=(0, 4))
            self.out0 = nn.Linear(128, outputs)

    def stem(self, x):
        x = x.transpose(1, 2).unsqueeze(1) * math.sqrt(128)
        return self.conv1(x).squeeze(2).transpose(1, 2)

    def encode(self, x):
        x = self.dropout(x + self.positions)
        # The unconditioned protocol still has two constant input channels.
        x = F.pad(x, (0, 2), value=0.1)
        return self.transformer0(x.transpose(0, 1)).transpose(0, 1)


class GLUResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(512)
        self.conv = nn.Conv1d(512, 1024, 5, padding=2)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        y = self.conv(self.norm(x).transpose(1, 2).contiguous())
        return x + self.dropout(F.glu(y, dim=1).transpose(1, 2).contiguous())


class Temporal(nn.Module):
    """Map each backbone's stem into the common 256-dimensional DPFD space."""

    def __init__(self, backbone, inputs, outputs, tokens, fusion, *, paper_init=False):
        super().__init__()
        self.fusion, self.backbone = fusion, backbone
        if fusion == "bare" and backbone == "convtrans" and inputs in (6, 12):
            # Gait120 built the full module even for the control. Preserve RNG order
            # through the two positional draws, but retain only the active network.
            self.net = Temporal(backbone, inputs, outputs, 8, "dpfd", paper_init=True).net
            torch.empty(1, 1, 8, 256).normal_(std=0.02)
            torch.empty(1, 30, 1, 256).normal_(std=0.02)
            return
        width, hidden = (126, 128) if backbone == "convtrans" else (512, 512)
        if fusion != "bare":
            self.to_dcsa = nn.Linear(width, 256)
            self.from_dcsa = nn.Linear(256, width)
            self.vq_align = nn.Linear(256, 256)
            self.cont_norm = nn.LayerNorm(256)
            self.disc_norm = nn.LayerNorm(256)
            self.highpass_norm = nn.LayerNorm(256)
            self.temporal_fusion_proj = nn.Linear(tokens * 256, 256)
            self.temporal_fusion_out_norm = nn.LayerNorm(256)
            if backbone == "convtrans":
                nn.init.eye_(self.vq_align.weight)
                nn.init.zeros_(self.vq_align.bias)
            if fusion == "dpfd":
                self.alpha_logit = nn.Parameter(torch.zeros(()))
                self.lowpass_gain = nn.Parameter(torch.zeros(()))
                self.lowpass_src_norm = nn.LayerNorm(width)
                self.lowpass_hidden_norm = nn.LayerNorm(hidden)

        if backbone == "convtrans":
            self.net = ConvTrans(inputs, outputs, paper_init=paper_init)
        else:
            d = 256 if backbone == "bilstm" else 512
            self.input_proj = nn.Sequential(nn.Linear(inputs, d), nn.LayerNorm(d))
            if backbone == "fconv":
                self.stem = nn.Sequential(*(GLUResidualBlock() for _ in range(2)))
                self.shared = nn.Sequential(*(GLUResidualBlock() for _ in range(6)))
            elif backbone == "bilstm":
                self.stem = nn.LSTM(256, 256, batch_first=True, bidirectional=True)
                self.shared = nn.LSTM(512, 256, batch_first=True, bidirectional=True)
                self.inter_layer = nn.Dropout(0.1) if fusion == "bare" else nn.Identity()
            else:
                raise ValueError(f"Unknown backbone: {backbone}")
            self.head = nn.Sequential(
                nn.LayerNorm(512),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, outputs),
            )

    def encode(self, x):
        if self.backbone == "convtrans":
            return self.net.encode(x)
        if self.backbone == "bilstm":
            return self.shared(self.inter_layer(x))[0]
        return self.shared(x)

    def forward(self, x, tokens):
        if self.backbone == "convtrans":
            stem = self.net.stem(x)
            head = self.net.out0
        else:
            stem = self.stem(self.input_proj(x))
            if self.backbone == "bilstm":
                stem = stem[0]
            head = self.head
        if self.fusion == "bare":
            return head(self.encode(stem))

        # Align each ordered token before concatenating the token and feature axes.
        continuous = self.cont_norm(self.to_dcsa(stem))
        codes = self.disc_norm(self.vq_align(tokens))
        reference = self.temporal_fusion_out_norm(self.temporal_fusion_proj(codes.flatten(2)))
        if self.fusion == "add":
            combined = self.highpass_norm(continuous + reference)
            return head(self.encode(self.from_dcsa(combined)))

        # DPFD: both branches reuse the same projection and temporal weights.
        alpha = self.alpha_logit.sigmoid()
        residual = self.highpass_norm(continuous - alpha * reference)
        dynamics = self.encode(self.from_dcsa(residual))
        correction = self.encode(self.lowpass_src_norm(self.from_dcsa(reference)))
        return head(dynamics + self.lowpass_gain * self.lowpass_hidden_norm(correction))


class GPDNet(nn.Module):
    """Predict in training units. Inputs are time-major after the batch dimension."""

    def __init__(
        self,
        task,
        prior: Prior | None,
        *,
        dataset="mia",
        backbone="convtrans",
        fusion="dpfd",
        freeze_ema=False,
        paper_init=False,
    ):
        super().__init__()
        if task not in ("pose2emg", "emg2pose") or fusion not in ("bare", "add", "dpfd"):
            raise ValueError((task, fusion))
        if (prior is None) != (fusion == "bare"):
            raise ValueError("Supply a trained prior for DPFD/add, and None for bare")
        self.task, self.dataset = task, dataset
        motion, emg, _ = DIMENSIONS[dataset]
        self.inputs, outputs = (motion, emg) if task == "pose2emg" else (emg, motion)
        self.update_ema = dataset == "mia" and backbone == "convtrans" and not freeze_ema
        self.tokens = 0
        if prior is not None:
            if dataset != prior.dataset:
                raise ValueError("Prior and predictor must use the same dataset")
            self.tokens = prior.tokens
            # Only the active encoder, its statistics and the shared lookup are needed.
            mod = prior.joints3d if task == "pose2emg" else prior.emg
            self.encoder = mod.encoder.requires_grad_(False)
            self.standardizer = mod.standardizer
            self.vq = prior.vq
            self.disc_spatial_pe = nn.Parameter(torch.empty(1, 1, prior.tokens, 256))
            self.disc_temporal_pe = nn.Parameter(
                torch.empty(1, 256 if dataset == "mia" else 30, 1, 256)
            )
            if dataset == "mia":
                if paper_init and backbone == "convtrans":
                    # The paper implementation also initialized an inactive spatial branch.
                    nn.Linear(3 if task == "pose2emg" else 1, 128)
                    nn.Linear(128, 256)
                    torch.empty(1, 1, 25 if task == "pose2emg" else 8, 256).normal_(std=0.02)
                    torch.empty(1, 256, 1, 256).normal_(std=0.02)
                self._init_positions()
                if paper_init and backbone == "convtrans":
                    nn.MultiheadAttention(256, 8, batch_first=True)
        self.temporal = Temporal(
            backbone, self.inputs, outputs, self.tokens, fusion, paper_init=paper_init
        )
        if self.tokens and dataset == "gait120":
            self._init_positions()
        self.train()

    def _init_positions(self):
        nn.init.normal_(self.disc_spatial_pe, std=0.02)
        nn.init.normal_(self.disc_temporal_pe, std=0.02)

    def train(self, mode=True):
        super().train(mode)
        if self.tokens:
            self.encoder.eval()
            self.vq.train(mode and self.update_ema)
        return self

    @torch.no_grad()
    def lookup(self, x):
        """Return clip-level codes [batch, 1, tokens, 256] for broadcast over frames."""
        x = x.flatten(1)
        if self.standardizer is not None:
            x = self.standardizer(x, update=False)
        z = self.encoder(x).reshape(-1, 256)
        codes = self.vq(z, skip_dead_code_reset=True)[0]
        return codes.reshape(len(x), 1, self.tokens, 256)

    def forward(self, x):
        if self.dataset == "mia" and self.task == "pose2emg" and x.ndim == 4:
            x = x.flatten(2)
        if x.shape[1:] != (30, self.inputs):
            raise ValueError(f"Expected [batch, 30, {self.inputs}], got {tuple(x.shape)}")
        tokens = None
        if self.tokens:
            tokens = self.lookup(x) + self.disc_spatial_pe + self.disc_temporal_pe[:, :30]
        y = self.temporal(x, tokens)
        if self.dataset == "mia" and self.task == "emg2pose":
            return y.reshape(len(x), 30, 25, 3)
        return y
