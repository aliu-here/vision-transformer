import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, in_dim, head_num, out_dim, dropout = False):
        self.use_dropout = dropout
        if (in_dim % head_num != 0):
            raise ValueError("in_dim must be divisible by head_num")
        self.head_num = head_num
        self.head_dim = in_dim // head_num
        self.sqrt_dim = math.sqrt(self.head_dim)
        super(MultiHeadAttention, self).__init__()

        self.out_layer = nn.Linear(in_dim, out_dim)
        self.drop = nn.Dropout(0.1)
        self.q_mat = nn.Linear(in_dim, in_dim)
        self.k_mat = nn.Linear(in_dim, in_dim)
        self.v_mat = nn.Linear(in_dim, in_dim)
    def forward(self, q, k, v):
        q = self.q_mat(q)
        k = self.k_mat(k)
        v = self.v_mat(v)
        q = q.view(q.shape[0], q.shape[1], self.head_num, self.head_dim).transpose(1,2)
        k = k.view(k.shape[0], k.shape[1], self.head_num, self.head_dim).transpose(1,2)
        v = v.view(v.shape[0], v.shape[1], self.head_num, self.head_dim).transpose(1,2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / self.sqrt_dim
        attn = nn.functional.softmax(attn, dim=-1)
        x = torch.matmul(attn, v)

        x = x.transpose(1,2)
        x = x.flatten(2)

        if (self.use_dropout):
            x = self.drop(x)
        x = self.out_layer(x)
        if (self.use_dropout):
            x = self.drop(x)
        return x

class AttentionBlock_2Input(nn.Module):
    def __init__(self, latent_dim, head_num, dropout = False):
        super(AttentionBlock_2Input, self).__init__()
        self.mha = MultiHeadAttention(latent_dim, head_num, latent_dim)
        self.ff = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 4),
            nn.GELU(),
            nn.Linear(latent_dim * 4, latent_dim),
            nn.GELU()
        )
        self.norm1 = nn.LayerNorm([latent_dim])
        self.norm2 = nn.LayerNorm([latent_dim])
    def forward(self, x, y):
        residual = x
        x = self.mha(x, y, y)
        x = self.norm1(x + residual)
        residual = x
        x = self.ff(x)
        x = self.norm2(x + residual)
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
        x = self.mha(x, x, x)
        x = self.norm1(x + residual)
        residual = x
        x = self.ff(x)
        x = self.norm2(x + residual)
        return x
