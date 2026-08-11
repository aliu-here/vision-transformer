import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Attention(nn.Module):
    def __init__(self, in_dim, head_dim):
        super(Attention, self).__init__()
        self.query = nn.Linear(in_dim, head_dim)
        self.key = nn.Linear(in_dim, head_dim)
        self.value = nn.Linear(in_dim, head_dim)
        self.head_dim = head_dim
    def forward(self, q, k, v):
        q = self.query(q)
        k = self.key(k)
        v = self.value(v)
        attn = torch.mm(q, torch.transpose(k, 0, 1))
        attn /= math.sqrt(self.head_dim)
        attn = nn.functional.softmax(attn, dim=0)
        return torch.mm(attn, v)

class MultiHeadAttention(nn.Module):
    def __init__(self, in_dim, head_num, out_dim, dropout = False):
        self.dropout = dropout
        if (in_dim % head_num != 0):
            raise ValueError("in_dim must be divisible by head_num")
        self.head_num = head_num
        self.head_dim = in_dim // head_num
        super(MultiHeadAttention, self).__init__()
        self.attention = torch.nn.ModuleList()
        for i in range(head_num):
            self.attention.append(Attention(in_dim, self.head_dim))
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, in_dim * 4),
            nn.GELU(),
            nn.Linear(in_dim * 4, out_dim),
            nn.GELU()
        )
        self.drop = nn.Dropout(0.1)
    def forward(self, x, y):
        out = []
        for i in range(self.head_num):
            out.append(self.attention[i](x, y, y))
        out = torch.cat(out, 1)
        if (self.dropout):
            out = self.drop(out)
        x = out + x
        mlp_out = self.mlp(x)
        if (self.dropout):
            mlp_out = self.drop(mlp_out)
        x = mlp_out + x
        return x

class AttentionBlock(nn.Module):
    def __init__(self, latent_dim, head_num, dropout = False):
        super(AttentionBlock, self).__init__()
        self.mha = MultiHeadAttention(latent_dim, head_num, latent_dim)
        self.ff = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 4),
            nn.GELU(),
            nn.Linear(latent_dim * 4, latent_dim),
            nn.GELU()
        )
        self.norm1 = nn.LayerNorm([latent_dim])
        self.norm2 = nn.LayerNorm([latent_dim])
    def forward(self, x):
        residual = x
        x = self.mha(x, x)
        x = self.norm1(x + residual)
        residual = x
        x = self.ff(x)
        x = self.norm2(x + residual)
        return x

class VisionTransformer(nn.Module):
    @functools.cache
    def pos_embed(self, total_num, dim):
        out = torch.empty((total_num, dim))
        for i in range(total_num):
            embedding = []
            for j in range(dim//2):
                embedding.append(math.sin((i + 1)/math.pow(10000, 2*j/dim)))
                embedding.append(math.cos((i + 1)/math.pow(10000, 2*j/dim)))
            out[i] = torch.as_tensor(embedding)
        return out
    def __init__(self, device, head_count=6, square_size=4, latent_dim=108):
        self.debug = False
        self.device = device
        self.square_size = square_size
        self.latent_dim = latent_dim
        super(VisionTransformer, self).__init__()
        self.embedding = nn.Conv2d(1, latent_dim, (square_size, square_size), stride=square_size)
        self.attention = AttentionBlock(latent_dim, head_count)
        self.attention2 = AttentionBlock(latent_dim, head_count)
        self.pool = nn.AvgPool1d((28 // square_size) ** 2)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 10)
        )
    def forward(self, imgs):
        out = torch.empty((imgs.shape[0], 10))
        for i, x in enumerate(imgs):
            x = self.embedding(x)
            x = torch.flatten(x, 1)
            x = torch.transpose(x, 0, 1)
            if self.debug:
                print("after embedding conv")
                print(x)
            x = self.pos_embed(x.shape[0], self.latent_dim).to(self.device) + x
            x = self.attention(x)
            if self.debug:
                print("after attention 1")
                print(x)
            x = self.attention2(x)
            if self.debug:
                print("after attention 2")
                print(x)
            x = torch.transpose(x, 0, 1)
            x = self.pool(x)
            x = torch.transpose(x, 0, 1)
            if self.debug:
                print("after avg pool")
                print(x)
            x = self.mlp(x)
            if self.debug:
                print("after final MLP")
                print(x)
            x = F.softmax(x, dim=1)
            if self.debug:
                print(x)
            out[i] = x
        return out
    def toggle_debug(self):
        self.debug = not self.debug
    def is_debug(self):
        return self.debug
