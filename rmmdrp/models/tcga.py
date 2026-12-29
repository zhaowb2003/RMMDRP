"""RMMDRP classifier used by the five archived TCGA checkpoints."""

import torch
from torch import nn
from torch.nn.utils.weight_norm import weight_norm

from .ban import BANLayer
from .model import CellEmbedding, CellFeatureFusion, MLP


class ClassifierBAN(BANLayer):
    """The classification checkpoints use a single attention-weighted pooling head."""

    def forward(self, v, q):
        v, q = self.v_net(v.unsqueeze(1)), self.q_net(q.unsqueeze(1))
        att = torch.einsum("xhyk,bvk,bqk->bhvq", (self.h_mat, v, q)) + self.h_bias
        fused = torch.einsum("bvk,bvq,bqk->bk", (v, att[:, 0], q))
        return self.bn(self.p_net(fused.unsqueeze(1)).squeeze(1) * self.k)


class TCGAClassifier(nn.Module):
    """Two-class model with the original Morgan input and state-dict keys."""

    def __init__(self):
        super().__init__()
        self.drug_embedding = nn.Module()
        self.drug_embedding.fp = nn.Sequential(
            nn.Linear(2048, 1024), nn.ReLU(), nn.Linear(1024, 256)
        )
        self.cell_embedding = CellEmbedding(714, 715, 603, 512)
        self.cell_fusion_module = CellFeatureFusion(512, 256)
        self.ban = weight_norm(ClassifierBAN(256, 256, 256, 1, dropout=0.3), name="h_mat", dim=None)
        self.mlp = MLP(256, [256], out_dim=2)

    def forward(self, fingerprint, expression, mutation, methylation):
        drug = self.drug_embedding.fp(fingerprint)
        # The legacy evaluator passes zero methylation values with mask="None".
        omics = self.cell_embedding(expression, mutation, methylation)
        cell, _, _ = self.cell_fusion_module(*omics)
        return self.mlp(self.ban(drug, cell))
