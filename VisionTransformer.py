import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from Attention import *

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
    def __init__(self, device, head_count=18, square_size=7, latent_dim=108, attn_blocks = 2):
        self.debug = False
        self.device = device
        self.square_size = square_size
        self.latent_dim = latent_dim
        super(VisionTransformer, self).__init__()
        self.embedding = nn.Conv2d(1, latent_dim, (square_size, square_size), stride=square_size)
        self.attention_blocks = nn.Sequential()
        for i in range(attn_blocks):
            self.attention_blocks += nn.Sequential(AttentionBlock(latent_dim, head_count))
#        self.attention = AttentionBlock(latent_dim, head_count) # needed for some of the other models
#        self.attention2 = AttentionBlock(latent_dim, head_count)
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
        imgs = self.attention_blocks(imgs)
#        imgs = self.attention(imgs)
#        imgs = self.attention2(imgs)
        if self.debug:
            print("after attention")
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

class CLSVisionTransformer(nn.Module):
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
    def __init__(self, device, head_count=18, square_size=7, latent_dim=108, attn_blocks = 2):
        self.debug = False
        self.device = device
        self.square_size = square_size
        self.latent_dim = latent_dim
        super(CLSVisionTransformer, self).__init__()
        self.embedding = nn.Conv2d(1, latent_dim, (square_size, square_size), stride=square_size)
        self.attention_blocks = nn.Sequential()
        for i in range(attn_blocks):
            self.attention_blocks += nn.Sequential(AttentionBlock(latent_dim, head_count))
#        self.attention = AttentionBlock(latent_dim, head_count) # needed for some of the other models
#        self.attention2 = AttentionBlock(latent_dim, head_count)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 10)
        )

        self.cls_tok = nn.Parameter(torch.rand(latent_dim))
    def forward(self, imgs):
        imgs = self.embedding(imgs)
        imgs = torch.flatten(imgs, 2)
        imgs = torch.transpose(imgs, -2, -1)
        imgs = torch.cat((self.cls_tok.tile((imgs.shape[0],1,1)), imgs), -2)
        if self.debug:
            print("after embedding conv")
            print(imgs)
        imgs = self.pos_embed(imgs.shape[1], self.latent_dim, imgs.shape[0]).to(self.device) + imgs
        imgs = self.attention_blocks(imgs)
        if self.debug:
            print("after attention")
            print(imgs)
        imgs = torch.narrow(imgs, -2, 0, 1)
        imgs = torch.squeeze(imgs, -2)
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

class FlattenPoolingViT(nn.Module):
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
    def __init__(self, device, head_count=18, square_size=7, latent_dim=108, attn_blocks = 2):
        self.debug = False
        self.device = device
        self.square_size = square_size
        self.latent_dim = latent_dim
        super(FlattenPoolingViT, self).__init__()
        self.embedding = nn.Conv2d(1, latent_dim, (square_size, square_size), stride=square_size)
        self.attention_blocks = nn.Sequential()
        for i in range(attn_blocks):
            self.attention_blocks += nn.Sequential(AttentionBlock(latent_dim, head_count))
#        self.attention = AttentionBlock(latent_dim, head_count) # needed for some of the other models
#        self.attention2 = AttentionBlock(latent_dim, head_count)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim * (28 // square_size) ** 2, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, 10)
        )
    def forward(self, imgs):
        imgs = self.embedding(imgs)
        imgs = torch.flatten(imgs, 2)
        imgs = torch.transpose(imgs, -2, -1)
        if self.debug:
            print("after embedding conv")
            print(imgs)
        imgs = self.pos_embed(imgs.shape[1], self.latent_dim, imgs.shape[0]).to(self.device) + imgs
        imgs = self.attention_blocks(imgs)
#        imgs = self.attention(imgs)
#        imgs = self.attention2(imgs)
        if self.debug:
            print("after attention")
            print(imgs)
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

from AttentionPooling import *

class AttentionPoolingViT(nn.Module):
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
    def __init__(self, device, head_count=18, square_size=7, latent_dim=108, attn_blocks = 2):
        self.debug = False
        self.device = device
        self.square_size = square_size
        self.latent_dim = latent_dim
        super(AttentionPoolingViT, self).__init__()
        self.embedding = nn.Conv2d(1, latent_dim, (square_size, square_size), stride=square_size)
        self.attention_blocks = nn.Sequential()
        for i in range(attn_blocks):
            self.attention_blocks += nn.Sequential(AttentionBlock(latent_dim, head_count))
        self.pooling = SetTransformerDecoder(latent_dim, head_count)
    def forward(self, imgs):
        imgs = self.embedding(imgs)
        imgs = torch.flatten(imgs, 2)
        imgs = torch.transpose(imgs, -2, -1)
        if self.debug:
            print("after embedding conv")
            print(imgs)
        imgs = self.pos_embed(imgs.shape[1], self.latent_dim, imgs.shape[0]).to(self.device) + imgs
        imgs = self.attention_blocks(imgs)
#        imgs = self.attention(imgs)
#        imgs = self.attention2(imgs)
        if self.debug:
            print("after attention")
            print(imgs)
        imgs = self.pooling(imgs)
        imgs = torch.squeeze(imgs, 1)
        imgs = F.softmax(imgs, dim=1)
        if self.debug:
            print(imgs)
        return imgs
    def toggle_debug(self):
        self.debug = not self.debug
    def is_debug(self):
        return self.debug


class MaxPoolViT(VisionTransformer):
    def __init__(self, device, head_count=18, square_size=7, latent_dim=108, attn_blocks=2):
        super().__init__(device, head_count, square_size, latent_dim, attn_blocks)
        self.pooling = nn.MaxPool1d((28 // square_size) ** 2)
