from Attention import *
import torch
import torch.nn as nn

class SetTransformerDecoder(nn.Module):
    def __init__(self, hidden_dim, head_num, output_count=10, num_seed=1):
        super(SetTransformerDecoder, self).__init__()
        self.seed_vecs = nn.Parameter(torch.rand((num_seed, hidden_dim)))
        self.attention1 = AttentionBlock_2Input(hidden_dim, head_num)
        self.attention2 = None 
        if (num_seed > 1):
            self.attention2 = AttentionBlock(hidden_dim, head_num)
        self.rFF1 = nn.Linear(hidden_dim, hidden_dim)
        self.rFF2 = nn.Linear(hidden_dim, output_count)
    def forward(self, Z):
        Z = self.attention1(self.seed_vecs.tile(Z.shape[0], 1, 1), self.rFF1(Z))
        if (self.attention2):
            Z = self.attention2(Z)
        Z = self.rFF2(Z)
        return Z
