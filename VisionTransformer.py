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
        self.sqrt_head_dim = math.sqrt(head_dim)
    def forward(self, q, k, v):
        q = self.query(q)
        k = self.key(k)
        v = self.value(v)
        attn = torch.mm(q, torch.transpose(k, 0, 1))
        attn /= self.sqrt_head_dim
        attn = nn.functional.softmax(attn, dim=0)
        return torch.mm(attn, v)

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

class VisionTransformer(nn.Module):
    @functools.cache
    def pos_embed(self, total_num, dim, batch_size):
        out = torch.empty((total_num, dim))
        for i in range(total_num):
            embedding = []
            for j in range(dim//2):
                embedding.append(math.sin((i + 1)/math.pow(10000, 2*j/dim)))
                embedding.append(math.cos((i + 1)/math.pow(10000, 2*j/dim)))
            out[i] = torch.as_tensor(embedding)
        return torch.tile(out, (batch_size, 1, 1))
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
        imgs = self.embedding(imgs)
        imgs = torch.flatten(imgs, 2)
        imgs = torch.transpose(imgs, -2, -1)
        if self.debug:
            print("after embedding conv")
            print(imgs)
        imgs = self.pos_embed(imgs.shape[1], self.latent_dim, imgs.shape[0]).to(self.device) + imgs
        imgs = self.attention(imgs)
        if self.debug:
            print("after attention 1")
            print(imgs)
        imgs = self.attention2(imgs)
        if self.debug:
            print("after attention 2")
            print(imgs)
        imgs = torch.transpose(imgs, -2, -1)
        imgs = self.pool(imgs)
        imgs = torch.flatten(imgs, 1)
        if self.debug:
            print("after avg pool")
            print(imgs)
        imgs = self.mlp(imgs)
        if self.debug:
            print("after final MLP")
            print(imgs)
        imgs = F.softmax(imgs, dim=1)
        if self.debug:
            print(imgs)
        return imgs
    def toggle_debug(self):
        self.debug = not self.debug
    def is_debug(self):
        return self.debug
