"""ACT-style policy for task 01 (bc_single): image + proprio -> (B, H, 7) actions.

Work in progress. The forward currently slices the sequence before the transformer
and uses an integer index for the last-H slice; that part is still to be fixed.
"""

import torch
from torch import nn
import torch.nn.functional as F


def sinusoid_pe(H: int = 50, d_model: int = 128):
    p = torch.zeros(H, d_model)
    pos = torch.arange(H).unsqueeze(1)
    i = torch.arange(d_model // 2)
    pe_even = torch.sin(pos / 10000 ** ((2 * i) / d_model))
    pe_odd = torch.cos(pos / 10000 ** ((2 * i) / d_model))
    p[..., 2 * i] = pe_even
    p[..., 2 * i + 1] = pe_odd
    return p


class ImageEncoder(nn.Module):
    def __init__(self, channel: int = 3, feature_maps: int = 32):
        super().__init__()

        self.channel = channel
        self.feature_maps = feature_maps

        self.conv1 = nn.Conv2d(self.channel, self.feature_maps, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(self.feature_maps, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.adapavgpool = nn.AdaptiveAvgPool2d(7)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)

        x = self.conv2(x)
        x = F.relu(x)

        x = self.conv3(x)
        x = F.relu(x)

        x = self.adapavgpool(x)
        x = torch.flatten(x, start_dim=2)
        x = torch.permute(x, (0, 2, 1))
        return x


class Proprio(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(16, 128)

    def forward(self, x):
        return self.linear(x)


class Queries(nn.Module):
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_model)
        self.linear2 = nn.Linear(d_model, d_model)

    def forward(self, x):
        x = self.linear1(x)
        x = F.relu(x)
        x = self.linear2(x)
        return x


class SwiGLU(nn.Module):
    def __init__(self, d_model: int = 128, d_ff: int = 512):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.silu = nn.SiLU()
        self.linear2 = nn.Linear(d_model, d_ff)
        self.linear3 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        w1 = self.linear1(x)
        v = self.linear2(x)
        gate = self.silu(w1) * v
        return self.linear3(gate)


class AttentionBlock(nn.Module):
    def __init__(self, d_model: int = 128, nhead: int = 4, head_dim: int = 32):
        super().__init__()

        assert d_model == nhead * head_dim, "d_model must equal nhead * head_dim"

        self.dim = d_model
        self.head = nhead
        self.head_dim = head_dim

        self.Query = nn.Linear(d_model, d_model)
        self.Key = nn.Linear(d_model, d_model)
        self.Value = nn.Linear(d_model, d_model)
        self.w0 = nn.Linear(d_model, d_model)

    def forward(self, x):
        q = self.Query(x)
        k = self.Key(x)
        v = self.Value(x)

        B, H, E = x.shape

        q = q.view(B, H, self.head, self.head_dim).transpose(1, 2)
        k = k.view(B, H, self.head, self.head_dim).transpose(1, 2)
        v = v.view(B, H, self.head, self.head_dim).transpose(1, 2)

        attention = F.scaled_dot_product_attention(q, k, v)

        att = attention.transpose(1, 2).reshape(B, H, E)
        return self.w0(att)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int = 128):
        super().__init__()

        self.layernorm1 = nn.LayerNorm(d_model)
        self.attention = AttentionBlock()
        self.mlp = SwiGLU()
        self.layernorm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        residual = x
        x = self.layernorm1(x)
        atten_out = self.attention(x)

        x = residual + atten_out
        residual = x

        y = self.layernorm2(x)
        mlp_out = self.mlp(y)

        return mlp_out + residual


class Head(nn.Module):
    def __init__(self, d_model: int = 128):
        super().__init__()
        self.linear = nn.Linear(d_model, 7)

    def forward(self, x):
        return self.linear(x)


class ActModel(nn.Module):
    def __init__(self, nblocks, H=1, dim=128):
        super().__init__()

        self.H = H
        self.dim = dim

        self.cnn = ImageEncoder()
        self.proprio = Proprio()
        self.q = Queries()
        self.t = nn.Sequential(*[TransformerBlock() for _ in range(nblocks)])
        self.head = Head()

    def forward(self, image, proprio):
        B = image.shape[0]

        q_data = sinusoid_pe(self.H)
        image_out = self.cnn(image)
        propio_out = self.proprio(proprio)
        q_out = self.q(q_data)

        image_propio_q = torch.concat(
            (image_out, propio_out.unsqueeze(1), q_out.unsqueeze(0).expand(B, -1, -1)),
            1,
        )

        image_propio_q = image_propio_q[:, -self.H, :]

        out = self.t(image_propio_q)
        out = self.head(out)
        return out
