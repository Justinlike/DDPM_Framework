"""Diffusion Transformer for JCT volumes (B, C, H, W, D) or images (B, C, H, W).

Patch axes follow the input order. For a latent of shape (8, 128, 128, 32),
patch_size=(8, 8, 4) gives 2048 tokens. Global attention costs O(tokens**2).
JCT supplies continuous time in [0, 1] and handles the loss and ODE solver.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Attention
from torch.utils.checkpoint import checkpoint


def _sincos(x, dim):
    """Encode scalar coordinates in float32, including under autocast."""
    half = dim // 2
    frequencies = torch.arange(half, device=x.device, dtype=torch.float32)
    frequencies = torch.exp(-math.log(10000.0) * frequencies / max(half, 1))
    phase = x.float().unsqueeze(-1) * frequencies
    embedding = torch.cat((phase.cos(), phase.sin()), dim=-1)
    return F.pad(embedding, (0, dim % 2))


class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return _sincos(x, self.dim)


def _spatial_embedding(grid, dim, device):
    """Allocate sin/cos pairs across axes in the same order as flatten(2)."""
    pairs, extra = divmod(dim // 2, len(grid))
    axes = []
    for axis, length in enumerate(grid):
        width = 2 * (pairs + int(axis < extra))
        values = _sincos(torch.arange(length, device=device), width)
        shape = [1] * len(grid)
        shape[axis] = length
        axes.append(values.reshape(*shape, width).expand(*grid, width))
    positions = torch.cat(axes, dim=-1).reshape(1, math.prod(grid), -1)
    return F.pad(positions, (0, dim % 2))


class PatchEmbedding(nn.Module):
    """Project non-overlapping patches, padding only the high end of each axis."""

    def __init__(self, in_channels, patch_size, dim, dims):
        super().__init__()
        if isinstance(patch_size, int):
            patch_size = (patch_size,) * dims
        self.patch_size = tuple(patch_size)
        if len(self.patch_size) != dims or any(
            not isinstance(p, int) or p < 1 for p in self.patch_size
        ):
            raise ValueError(f"patch_size must contain {dims} positive integers")
        conv = nn.Conv3d if dims == 3 else nn.Conv2d
        self.proj = conv(in_channels, dim, kernel_size=self.patch_size, stride=self.patch_size)

    def forward(self, x):
        pad = []
        for size, patch in zip(reversed(x.shape[2:]), reversed(self.patch_size)):
            pad.extend((0, -size % patch))
        if any(pad):
            x = F.pad(x, pad)
        features = self.proj(x)
        return features.flatten(2).transpose(1, 2), features.shape[2:]


def _modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    """Time-conditioned attention and MLP with adaLN-Zero residual gates."""

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, skip=False, **kwargs):
        super().__init__()
        self.skip_linear = nn.Linear(2 * hidden_size, hidden_size) if skip else None
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        width = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, width),
            nn.GELU(approximate="tanh"),
            nn.Linear(width, hidden_size),
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, c, skip=None):
        if self.skip_linear is not None:
            x = self.skip_linear(torch.cat((x, skip), dim=-1))
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaLN_modulation(c).chunk(6, -1)
        x = x + gate_a[:, None] * self.attn(_modulate(self.norm1(x), shift_a, scale_a))
        return x + gate_m[:, None] * self.mlp(_modulate(self.norm2(x), shift_m, scale_m))


class FinalLayer(nn.Module):
    def __init__(self, dim, patch_size, out_channels):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.linear = nn.Linear(dim, math.prod(patch_size) * out_channels)
        for layer in (self.adaLN_modulation[-1], self.linear):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, -1)
        return self.linear(_modulate(self.norm(x), shift, scale))


class DiT(nn.Module):
    """Predict a dense velocity field. No class labels are needed for paired JCT.

    An integer patch_size defaults to 3D. Pass dims=2 for square image patches,
    or specify a tuple to infer dimensionality. Optional long skip connections
    pair the first and last blocks symmetrically around the middle.
    """

    def __init__(
        self,
        in_channels,
        patch_size,
        num_classes=None,
        dim=384,
        num_heads=6,
        num_layers=12,
        *,
        dims=None,
        out_channels=None,
        mlp_ratio=4.0,
        time_scale=1000.0,
        use_checkpoint=False,
        skip=False,
    ):
        super().__init__()
        if dims is None:
            dims = 3 if isinstance(patch_size, int) else len(patch_size)
        if dims not in (2, 3):
            raise ValueError("dims must be 2 or 3")
        if dim < 2 * dims or num_heads < 1 or dim % num_heads:
            raise ValueError("dim must be divisible by num_heads and provide a sin/cos pair per axis")
        if num_layers < 1 or int(dim * mlp_ratio) < 1:
            raise ValueError("num_layers and MLP width must be positive")
        if num_classes is not None and num_classes < 0:
            raise ValueError("num_classes must be non-negative or None")

        self.dims = dims
        self.in_channels = in_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.num_classes = num_classes
        self.dim = dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.time_scale = time_scale
        self.use_checkpoint = use_checkpoint
        self.skip_count = num_layers // 2 if skip else 0

        self.x_embedder = PatchEmbedding(in_channels, patch_size, dim, dims)
        self.patch_size = self.x_embedder.patch_size
        self.time_embedding = SinusoidalPositionalEmbedding(256)
        self.time_mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.label_embedding = nn.Embedding(num_classes, dim) if num_classes else None
        self.blocks = nn.ModuleList(
            DiTBlock(dim, num_heads, mlp_ratio, skip=i >= num_layers - self.skip_count)
            for i in range(num_layers)
        )
        self.final_layer = FinalLayer(dim, self.patch_size, self.out_channels)

        # Treat patch projection as a linear map. Keep the zero gates and head.
        proj = self.x_embedder.proj
        nn.init.xavier_uniform_(proj.weight.flatten(1))
        nn.init.zeros_(proj.bias)
        for layer in (self.time_mlp[0], self.time_mlp[-1]):
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)
        if self.label_embedding is not None:
            nn.init.normal_(self.label_embedding.weight, std=0.02)

    def unpatchify(self, tokens, grid):
        """Interleave grid and patch axes, preserving channels as axis 1."""
        batch = tokens.shape[0]
        x = tokens.reshape(batch, *grid, *self.patch_size, self.out_channels)
        axes = [0, x.ndim - 1]
        for i in range(1, self.dims + 1):
            axes.extend((i, i + self.dims))
        spatial = [g * p for g, p in zip(grid, self.patch_size)]
        return x.permute(*axes).reshape(batch, self.out_channels, *spatial)

    def forward(self, x, t, y=None):
        """t is scalar or one continuous time per sample. y holds optional class IDs."""
        if x.ndim != self.dims + 2 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.dims}D inputs with {self.in_channels} channels, got {x.shape}")
        t = torch.as_tensor(t, device=x.device).reshape(-1)
        if t.numel() not in (1, x.shape[0]):
            raise ValueError("Expected a scalar time or one timestep per sample")
        if (y is None) != (self.label_embedding is None):
            raise ValueError("Supply class IDs exactly when num_classes is positive")

        tokens, grid = self.x_embedder(x)
        positions = _spatial_embedding(grid, self.dim, x.device)
        tokens = tokens + positions.to(tokens.dtype)
        times = self.time_embedding(t.expand(x.shape[0]).float() * self.time_scale)
        c = self.time_mlp(times.to(self.time_mlp[0].weight.dtype))
        if y is not None:
            if y.numel() != x.shape[0]:
                raise ValueError("Expected one class ID per sample")
            c = c + self.label_embedding(y.reshape(-1).to(x.device)).to(c.dtype)

        skips = []
        for i, block in enumerate(self.blocks):
            residual = skips.pop() if block.skip_linear is not None else None
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, c, residual, use_reentrant=False)
            else:
                tokens = block(tokens, c, residual)
            if i < self.skip_count:
                skips.append(tokens)

        output = self.unpatchify(self.final_layer(tokens, c), grid)
        crop = tuple(slice(0, size) for size in x.shape[2:])
        return output[(..., *crop)].contiguous()

if __name__ == "__main__":
    from torchprofile import profile_macs

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    x = torch.randn(1, 1, 128, 128, 32).to(device)
    timesteps = torch.tensor([1], device=device)
    # x = torch.randn(1, 1, 8, 64, 64, device=device)
    print(f"input shape {x.shape}")

    model = DiT(
        in_channels = 1,
        patch_size = (8, 8, 4),
        num_classes=None,
        dim=384,
        num_heads=6,
        num_layers=12,
        dims=None,
        out_channels=None,
        mlp_ratio=4.0,
        time_scale=1000.0,
        use_checkpoint=False,
        skip=False,
    ).to(device)

    # print("================================")
    # print(model)
    # print("================================")

    model.eval()

    with torch.no_grad():
        out = model(x, t=timesteps, y=None)

    print("Output shape:", out.shape)
    # 有个地方不动了

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    with torch.no_grad():
        macs = profile_macs(model, args=(x, timesteps))
    
    # 采用一次乘法 + 一次加法 = 2 FLOPs 的统计口径
    estimated_flops = 2 * macs

    with torch.no_grad():
        out = model(x, t=timesteps)
    
    print("Output shape:", out.shape)
    
    print(f"Total parameters:     {total_params / 1e6:.3f} M")
    print(f"Trainable parameters: {trainable_params / 1e6:.3f} M")
    print(f"MACs:                 {macs / 1e9:.3f} GMACs")
    print(f"Estimated FLOPs:      {estimated_flops / 1e9:.3f} GFLOPs")