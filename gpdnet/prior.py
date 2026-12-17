"""Stage 1: paired clip autoencoders sharing one EMA codebook."""

from torch import nn
from torch.nn import functional as F

from .quantizer import VectorQuantizerEMA, VQEMAConfig
from .standardize import OnlineStandardizer
from .temporal import AngleEncoder, ClipDecoder, EMGEncoder, PoseEncoder

# Motion channels, EMG channels, number of action classes.
DIMENSIONS = {"mia": (75, 8, 15), "gait120": (6, 12, 7)}


class Modality(nn.Module):
    def __init__(self, dataset, channels, tokens, is_emg):
        super().__init__()
        size = 30 * channels
        if is_emg:
            self.encoder = EMGEncoder(channels, tokens)
        elif dataset == "mia":
            self.encoder = PoseEncoder(tokens)
        else:
            self.encoder = AngleEncoder(channels, tokens)
        self.decoder = ClipDecoder(channels)
        self.standardizer = OnlineStandardizer(size) if dataset == "mia" else None

    def encode(self, x):
        x = x.flatten(1)
        if self.standardizer is not None:
            x = self.standardizer(x, update=self.training)
        return x, self.encoder(x)


class Prior(nn.Module):
    """Train the shared vocabulary on paired motion and EMG clips.

    The two encoders have separate parameters. Both the VQ table and the
    action classifier are shared across modalities and token positions.
    """

    def __init__(self, dataset="mia", tokens=8):
        super().__init__()
        if tokens not in (1, 2, 4, 8):
            raise ValueError("Expected 1, 2, 4 or 8 ordered tokens")
        self.dataset, self.tokens = dataset, tokens
        motion, emg, classes = DIMENSIONS[dataset]
        self.vq = VectorQuantizerEMA(
            VQEMAConfig(
                num_codes=256,
                code_dim=256,
                dead_code_threshold=5e-5,
                reset_samples=8192,
            )
        )
        self.joints3d = Modality(dataset, motion, tokens, False)
        self.emg = Modality(dataset, emg, tokens, True)
        self.semantic_classifier_e = nn.Linear(256, classes)
        self.semantic_classifier_q = self.semantic_classifier_e

    def forward(self, motion, emg, labels, *, warmup=False, beta=None, noise=0.0, skip_reset=False):
        """Return the scalar Stage 1 objective, bypassing VQ and cross-decoding in warmup."""

        def branch(mod, x):
            target, z = mod.encode(x)
            if warmup:
                q, commitment = z, z.new_zeros(())
            else:
                q, _, commitment, _, _ = self.vq(
                    z.flatten(0, 1),
                    commitment_beta=beta,
                    explore_noise_std_frac=noise,
                    skip_dead_code_reset=skip_reset,
                )
                q = q.reshape_as(z)
            ce = F.cross_entropy(self.semantic_classifier_e(z.mean(1)), labels)
            ce = ce + F.cross_entropy(self.semantic_classifier_q(q.mean(1)), labels)
            loss = 10 * F.smooth_l1_loss(mod.decoder(q), target) + commitment
            return target, q, loss, ce

        # Order matters: each modality updates the same EMA table during training.
        motion_target, motion_codes, motion_loss, motion_ce = branch(self.joints3d, motion)
        emg_target, emg_codes, emg_loss, emg_ce = branch(self.emg, emg)
        loss = motion_loss + emg_loss + 0.1 * (motion_ce + emg_ce)
        if not warmup:
            loss = loss + 5 * F.smooth_l1_loss(self.joints3d.decoder(emg_codes), motion_target)
            loss = loss + 5 * F.smooth_l1_loss(self.emg.decoder(motion_codes), emg_target)
        return loss
