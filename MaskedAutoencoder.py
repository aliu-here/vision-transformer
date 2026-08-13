import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from VisionTransformer import *

class MAEEncoder(VisionTransformer):
    def __init__(self, device, head_count=18, square_size=7, latent_dim=216, attn_blocks = 3):
        super().__init__(device, head_count, square_size, latent_dim, attn_blocks)
    def forward(self, imgs, mask_indices):
        imgs = self.embedding(imgs)
        imgs = torch.flatten(imgs, 2)
        imgs = torch.transpose(imgs, -2, -1)
        if self.debug:
            print("after embedding conv")
            print(imgs)
        imgs = self.pos_embed(imgs.shape[1], self.latent_dim, imgs.shape[0]).to(self.device) + imgs
        imgs = torch.index_select(imgs, -2, mask_indices)
        imgs = self.attention_blocks(imgs)
        return imgs

class MAEDecoder(VisionTransformer):
    def __init__(self, device, head_count=18, square_size=7, latent_dim=108, attn_blocks = 2):
        super().__init__(device, head_count, square_size, latent_dim, attn_blocks)
        self.masked_tok = nn.Parameter(torch.rand(latent_dim))
        self.mlp = nn.Linear(latent_dim, (square_size * square_size))

    def forward(self, x, mask_indices):
        imgs = self.masked_tok.tile((x.shape[0], (28 // self.square_size) ** 2, 1))
        imgs.index_copy_(1, mask_indices, x)
        imgs = self.pos_embed(imgs.shape[1], self.latent_dim, imgs.shape[0]).to(self.device) + imgs
        imgs = self.attention_blocks(imgs)
        imgs = self.mlp(imgs)
        return imgs

class MAETrain(nn.Module):
    def mask(self, mask_rate, tok_count):
        mask = (torch.rand(tok_count, device=self.device) > mask_rate).nonzero()
        return mask.flatten()
    def __init__(self, device, head_count=18, square_size=7, latent_dim=216, mask_prob=0.5):
        super(MAETrain, self).__init__()
        self.encoder = MAEEncoder(device)
        self.proj = nn.Linear(216, 108)
        self.decoder = MAEDecoder(device)
        self.mask_prob = mask_prob
        self.square_size = square_size
        self.device = device
    def cut_block(self, img, size):
        return F.unfold(img, size, stride=size).transpose(-1, -2)

    def join_blocks(self, imgs):
        return F.fold(imgs.transpose(-1, -2), 28, self.square_size, stride=self.square_size)

    def forward(self, imgs):
        index_mask = self.mask(self.mask_prob, (28 // self.square_size) ** 2)
        imgs = self.encoder(imgs, index_mask)
        imgs = self.proj(imgs)
        imgs = self.decoder(imgs, index_mask)
        return self.join_blocks(imgs)
