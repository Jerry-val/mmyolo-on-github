# Copyright (c) OpenMMLab. All rights reserved.
# Based on: https://github.com/jameslahm/lsnet
# Paper: "LSNet: See Large, Focus Small"
"""LSNet backbone for MMYOLO.

LSNet integrates a Large-Kernel Perception (LKP) module with a Small-Kernel
Aggregation (SKA) module into an LS Convolution block. The LKP uses 7×7
depthwise convolutions to capture large-range context and generate dynamic
3×3 convolution weights. The SKA then applies these per-pixel dynamic weights
for fine-grained feature aggregation.

This implementation modifies the original LSNet stem from 8× downsampling to
4× downsampling, making it compatible with standard YOLO multi-scale feature
pyramid networks (outputting features at 8×, 16×, 32× strides).
"""

import itertools

import torch
import torch.nn as nn
from mmengine.model import BaseModule
from torch.nn.modules.batchnorm import _BatchNorm

from mmyolo.registry import MODELS
from .ska import SKA


# ============================================================
# Building blocks
# ============================================================

class Conv2d_BN(nn.Sequential):
    """Conv2d + BatchNorm2d with fuse support."""

    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1,
                 groups=1, bn_weight_init=1):
        super().__init__()
        self.add_module('c', nn.Conv2d(
            a, b, ks, stride, pad, dilation, groups, bias=False))
        self.add_module('bn', nn.BatchNorm2d(b))
        nn.init.constant_(self.bn.weight, bn_weight_init)
        nn.init.constant_(self.bn.bias, 0)

    @torch.no_grad()
    def fuse(self):
        c, bn = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps) ** 0.5
        w = c.weight * w[:, None, None, None]
        b = bn.bias - bn.running_mean * bn.weight / \
            (bn.running_var + bn.eps) ** 0.5
        m = nn.Conv2d(
            w.size(1) * self.c.groups, w.size(0), w.shape[2:],
            stride=self.c.stride, padding=self.c.padding,
            dilation=self.c.dilation, groups=self.c.groups,
            device=c.weight.device)
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m


class SqueezeExcite(nn.Module):
    """Squeeze-and-Excitation block.

    Avoids external dependency on timm.
    """

    def __init__(self, channels, rd_ratio=0.25):
        super().__init__()
        rd_channels = int(channels * rd_ratio)
        self.conv_reduce = nn.Conv2d(channels, rd_channels, 1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.conv_expand = nn.Conv2d(rd_channels, channels, 1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        x_se = x.mean((2, 3), keepdim=True)
        x_se = self.act(self.conv_reduce(x_se))
        x_se = self.gate(self.conv_expand(x_se))
        return x * x_se


class Residual(nn.Module):
    """Residual wrapper with optional stochastic depth."""

    def __init__(self, m, drop=0.):
        super().__init__()
        self.m = m
        self.drop = drop

    def forward(self, x):
        if self.training and self.drop > 0:
            return x + self.m(x) * torch.rand(
                x.size(0), 1, 1, 1,
                device=x.device).ge_(self.drop).div(
                    1 - self.drop).detach()
        else:
            return x + self.m(x)


class FFN(nn.Module):
    """Feed-forward network used in each LSNet block."""

    def __init__(self, ed, h):
        super().__init__()
        self.pw1 = Conv2d_BN(ed, h)
        self.act = nn.ReLU()
        self.pw2 = Conv2d_BN(h, ed, bn_weight_init=0)

    def forward(self, x):
        return self.pw2(self.act(self.pw1(x)))


class Attention(nn.Module):
    """Multi-head attention with learned relative position bias.

    Used in the last stage of LSNet. Supports variable input resolution
    via bicubic interpolation of the position bias table.
    """

    def __init__(self, dim, key_dim, num_heads=8, attn_ratio=4,
                 resolution=14):
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim ** -0.5
        self.key_dim = key_dim
        self.nh_kd = nh_kd = key_dim * num_heads
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads
        self.attn_ratio = attn_ratio
        h = self.dh + nh_kd * 2

        self.qkv = Conv2d_BN(dim, h, ks=1)
        self.proj = nn.Sequential(
            nn.ReLU(), Conv2d_BN(self.dh, dim, bn_weight_init=0))
        self.dw = Conv2d_BN(nh_kd, nh_kd, 3, 1, 1, groups=nh_kd)

        points = list(
            itertools.product(range(resolution), range(resolution)))
        N = len(points)
        attention_offsets = {}
        idxs = []
        for p1 in points:
            for p2 in points:
                offset = (abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
                if offset not in attention_offsets:
                    attention_offsets[offset] = len(attention_offsets)
                idxs.append(attention_offsets[offset])
        self.attention_biases = nn.Parameter(
            torch.zeros(num_heads, len(attention_offsets)))
        self.register_buffer(
            'attention_bias_idxs', torch.LongTensor(idxs).view(N, N))

    @torch.no_grad()
    def train(self, mode=True):
        super().train(mode)
        if mode and hasattr(self, 'ab'):
            del self.ab
        else:
            self.ab = self.attention_biases[:, self.attention_bias_idxs]

    def forward(self, x):
        B, _, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, -1, H, W).split(
            [self.nh_kd, self.nh_kd, self.dh], dim=1)
        q = self.dw(q)
        q = q.view(B, self.num_heads, -1, N)
        k = k.view(B, self.num_heads, -1, N)
        v = v.view(B, self.num_heads, -1, N)

        attn = (q.transpose(-2, -1) @ k) * self.scale

        # Handle variable resolution via interpolation
        bias = (self.attention_biases[:, self.attention_bias_idxs]
                if self.training else self.ab)
        bias = nn.functional.interpolate(
            bias.unsqueeze(0),
            size=(attn.size(-2), attn.size(-1)),
            mode='bicubic')
        attn = attn + bias
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).reshape(B, -1, H, W)
        x = self.proj(x)
        return x


class RepVGGDW(nn.Module):
    """RepVGG-style depthwise block with fuse support."""

    def __init__(self, ed):
        super().__init__()
        self.conv = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed)
        self.conv1 = Conv2d_BN(ed, ed, 1, 1, 0, groups=ed)
        self.dim = ed

    def forward(self, x):
        return self.conv(x) + self.conv1(x) + x

    @torch.no_grad()
    def fuse(self):
        conv = self.conv.fuse()
        conv1 = self.conv1.fuse()

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = nn.functional.pad(conv1_w, [1, 1, 1, 1])
        identity = nn.functional.pad(
            torch.ones(conv1_w.shape[0], conv1_w.shape[1], 1, 1,
                       device=conv1_w.device),
            [1, 1, 1, 1])

        final_conv_w = conv_w + conv1_w + identity
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)
        return conv


class LKP(nn.Module):
    """Large-Kernel Perception module.

    Uses a 7×7 depthwise convolution to capture large-range context,
    then generates per-pixel dynamic 3×3 convolution weights.

    Args:
        dim (int): Input/output channels.
        lks (int): Large kernel size. Default: 7.
        sks (int): Small kernel size (for generated weights). Default: 3.
        groups (int): Number of weight-sharing groups. Default: 8.
    """

    def __init__(self, dim, lks=7, sks=3, groups=8):
        super().__init__()
        if dim % groups != 0:
            raise ValueError(
                f'dim ({dim}) must be divisible by groups ({groups}).')
        self.cv1 = Conv2d_BN(dim, dim // 2)
        self.act = nn.ReLU()
        self.cv2 = Conv2d_BN(
            dim // 2, dim // 2,
            ks=lks, pad=(lks - 1) // 2, groups=dim // 2)
        self.cv3 = Conv2d_BN(dim // 2, dim // 2)
        self.cv4 = nn.Conv2d(
            dim // 2, sks ** 2 * dim // groups, kernel_size=1)
        self.norm = nn.GroupNorm(
            num_groups=dim // groups,
            num_channels=sks ** 2 * dim // groups)

        self.sks = sks
        self.groups = groups
        self.dim = dim

    def forward(self, x):
        x = self.act(self.cv3(self.cv2(self.act(self.cv1(x)))))
        w = self.norm(self.cv4(x))
        b, _, h, width = w.size()
        w = w.view(b, self.dim // self.groups, self.sks ** 2, h, width)
        return w


class LSConv(nn.Module):
    """LS Convolution: Large-kernel perception → Small-kernel aggregation.

    The core building block of LSNet. Combines LKP (7×7 large-kernel
    perception) with SKA (dynamic 3×3 aggregation) plus BatchNorm and
    residual connection.
    """

    def __init__(self, dim):
        super(LSConv, self).__init__()
        self.lkp = LKP(dim, lks=7, sks=3, groups=8)
        self.ska = SKA()
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x):
        return self.bn(self.ska(x, self.lkp(x))) + x


class Block(nn.Module):
    """LSNet block.

    Even-indexed blocks use RepVGGDW + SE.
    Odd-indexed blocks use:
      - LSConv (stages 0-2)
      - Attention (stage 3, the last stage)
    All blocks include an FFN with residual.
    """

    def __init__(self, ed, kd, nh=8, ar=4, resolution=14,
                 stage=-1, depth=-1):
        super().__init__()

        if depth % 2 == 0:
            self.mixer = RepVGGDW(ed)
            self.se = SqueezeExcite(ed, 0.25)
        else:
            self.se = nn.Identity()
            if stage == 3:
                self.mixer = Residual(
                    Attention(ed, kd, nh, ar, resolution=resolution))
            else:
                self.mixer = LSConv(ed)

        self.ffn = Residual(FFN(ed, int(ed * 2)))

    def forward(self, x):
        return self.ffn(self.se(self.mixer(x)))


# ============================================================
# Main backbone
# ============================================================

@MODELS.register_module()
class LSNetBackbone(BaseModule):
    """LSNet backbone adapted for MMYOLO.

    Based on "LSNet: See Large, Focus Small" (https://arxiv.org/abs/2503.23135).

    The stem uses 4× downsampling (2 stride-2 convolutions) so that the
    4 stages produce features at 4×, 8×, 16×, 32× downsampling respectively.
    With ``out_indices=(1, 2, 3)``, the backbone outputs 3 feature maps at
    strides 8, 16, 32 — matching the standard YOLO FPN/PAFPN input format.

    Architecture overview::

        Input (3, H, W)
            ↓ stem (4× downsamp)
        Stage 0: (embed_dim[0], H/4,  W/4)    # index 0
            ↓ downsample
        Stage 1: (embed_dim[1], H/8,  W/8)    # index 1
            ↓ downsample
        Stage 2: (embed_dim[2], H/16, W/16)   # index 2
            ↓ downsample
        Stage 3: (embed_dim[3], H/32, W/32)   # index 3

    Args:
        arch (str): Architecture variant. Options: ``'lsnet_t'``,
            ``'lsnet_s'``, ``'lsnet_b'``. Default: ``'lsnet_t'``.
        in_channels (int): Number of input image channels. Default: 3.
        out_indices (tuple[int]): Indices of stages whose outputs are
            returned. Default: ``(1, 2, 3)`` → strides 8, 16, 32.
        frozen_stages (int): Number of stages to freeze (including stem).
            ``-1`` means no freezing. Default: -1.
        norm_eval (bool): If True, BN layers are set to eval mode during
            training (freeze running stats). Default: True.
        init_cfg (dict or list[dict], optional): Initialization config.
            Use ``dict(type='Pretrained', checkpoint='path/to/ckpt.pth')``
            to load pretrained weights. Default: None.

    Example:
        >>> import torch
        >>> model = LSNetBackbone(arch='lsnet_t')
        >>> model.eval()
        >>> x = torch.randn(1, 3, 640, 640)
        >>> outs = model(x)
        >>> for o in outs:
        ...     print(o.shape)
        torch.Size([1, 128, 80, 80])
        torch.Size([1, 256, 40, 40])
        torch.Size([1, 384, 20, 20])
    """

    arch_settings = {
        'lsnet_t': dict(
            embed_dim=[64, 128, 256, 384],
            depth=[0, 2, 8, 10],
            num_heads=[3, 3, 3, 4],
            key_dim=[16, 16, 16, 16],
        ),
        'lsnet_s': dict(
            embed_dim=[96, 192, 320, 448],
            depth=[1, 2, 8, 10],
            num_heads=[3, 3, 3, 4],
            key_dim=[16, 16, 16, 16],
        ),
        'lsnet_b': dict(
            embed_dim=[128, 256, 384, 512],
            depth=[4, 6, 8, 10],
            num_heads=[3, 3, 3, 4],
            key_dim=[16, 16, 16, 16],
        ),
    }

    def __init__(
        self,
        arch='lsnet_t',
        in_channels=3,
        out_indices=(1, 2, 3),
        frozen_stages=-1,
        norm_eval=True,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.num_stages = 4

        assert arch in self.arch_settings, \
            f'Unsupported arch: {arch}. Choose from {list(self.arch_settings)}'
        if frozen_stages not in range(-1, self.num_stages + 1):
            raise ValueError(
                f'frozen_stages must be in [-1, {self.num_stages}], '
                f'but got {frozen_stages}.')
        if any(i < 0 or i >= self.num_stages for i in out_indices):
            raise ValueError(
                f'out_indices must be within [0, {self.num_stages - 1}], '
                f'but got {out_indices}.')
        setting = self.arch_settings[arch]

        self.embed_dim = setting['embed_dim']
        self.depth = setting['depth']
        self.num_heads = setting['num_heads']
        self.key_dim = setting['key_dim']
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages
        self.norm_eval = norm_eval

        # ---- Stem: 4× downsampling ----
        # Two stride-2 convolutions: 3→embed_dim[0]//2→embed_dim[0]
        self.stem = nn.Sequential(
            Conv2d_BN(in_channels, self.embed_dim[0] // 2, 3, 2, 1),
            nn.ReLU(),
            Conv2d_BN(self.embed_dim[0] // 2, self.embed_dim[0], 3, 2, 1),
        )

        # ---- Build 4 stages ----
        attn_ratio = [
            self.embed_dim[i] / (self.key_dim[i] * self.num_heads[i])
            for i in range(4)
        ]

        # Construct stages as ModuleList of Sequentials
        # Each stage (except stage 0) starts with a downsample layer
        stages = [nn.Sequential() for _ in range(4)]

        for i in range(4):
            ed = self.embed_dim[i]
            kd = self.key_dim[i]
            nh = self.num_heads[i]
            ar = attn_ratio[i]
            dpth = self.depth[i]

            # Add computation blocks for this stage
            for d in range(dpth):
                stages[i].append(
                    Block(ed, kd, nh, ar, resolution=4,
                          stage=i, depth=d))

            # Add downsample to the NEXT stage (except after the last stage)
            if i < 3:
                # Depthwise 3×3 stride-2 conv for spatial downsampling
                stages[i + 1].append(
                    Conv2d_BN(self.embed_dim[i], self.embed_dim[i],
                              ks=3, stride=2, pad=1,
                              groups=self.embed_dim[i]))
                # Pointwise 1×1 conv for channel expansion
                stages[i + 1].append(
                    Conv2d_BN(self.embed_dim[i], self.embed_dim[i + 1],
                              ks=1, stride=1, pad=0))

        self.stages = nn.ModuleList(stages)

        # Freeze stages if requested
        self._freeze_stages()

    def _freeze_stages(self):
        """Freeze the parameters of the specified stages."""
        if self.frozen_stages >= 0:
            # Freeze stem
            self.stem.eval()
            for param in self.stem.parameters():
                param.requires_grad = False

        for i in range(self.frozen_stages):
            stage = self.stages[i]
            stage.eval()
            for param in stage.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        """Set training mode, keeping frozen stages and optionally BN in eval.
        """
        super().train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()

    def forward(self, x):
        """Forward pass.

        Args:
            x (torch.Tensor): Input image tensor, shape (B, 3, H, W).

        Returns:
            tuple[torch.Tensor]: Multi-scale feature maps as specified
                by ``out_indices``.
        """
        x = self.stem(x)
        outs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)
