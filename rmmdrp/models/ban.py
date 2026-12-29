import torch
import torch.nn as nn
from torch.nn.utils.weight_norm import weight_norm


class BANLayer(nn.Module):
    def __init__(self, v_dim, q_dim, h_dim, h_out, act="ReLU", dropout=0.5, k=3):
        super(BANLayer, self).__init__()

        self.c = 32
        self.k = k
        self.v_dim = v_dim
        self.q_dim = q_dim
        self.h_dim = h_dim
        self.h_out = h_out

        self.v_net = FCNet([v_dim, h_dim * self.k], act=act, dropout=dropout)
        self.q_net = FCNet([q_dim, h_dim * self.k], act=act, dropout=dropout)

        if 1 < k:
            self.p_net = nn.AvgPool1d(self.k, stride=self.k)

        if h_out <= self.c:
            self.h_mat = nn.Parameter(torch.Tensor(1, h_out, 1, h_dim * self.k).normal_())
            self.h_bias = nn.Parameter(torch.Tensor(1, h_out, 1, 1).normal_())
        else:
            self.h_net = weight_norm(nn.Linear(h_dim * self.k, h_out), dim=None)

        self.bn = nn.BatchNorm1d(h_dim)

    def attention_pooling(self, v, q, att_map):
        # Match the author implementation. att_map is returned by forward but does not weight this product.
        fusion_logits = torch.einsum("bk,bk->bk", v, q)
        if 1 < self.k:
            fusion_logits = fusion_logits.unsqueeze(1)  # b x 1 x d
            fusion_logits = self.p_net(fusion_logits).squeeze(1) * self.k
        return fusion_logits

    def forward(self, v, q, softmax=False):
        # Inputs have shape (batch_size, feature_dim).

        # Project both modalities for pooling.
        v_ = self.v_net(v)  # (batch_size, h_dim*k)
        q_ = self.q_net(q)  # (batch_size, h_dim*k)

        # Add a sequence dimension for the attention maps.
        v_seq = v.unsqueeze(1)  # (batch_size, 1, v_dim)
        q_seq = q.unsqueeze(1)  # (batch_size, 1, q_dim)

        if self.h_out <= self.c:
            v_seq_ = self.v_net(v_seq)  # (batch_size, 1, h_dim*k)
            q_seq_ = self.q_net(q_seq)  # (batch_size, 1, h_dim*k)
            att_maps = (
                torch.einsum("xhyk,bvk,bqk->bhvq", (self.h_mat, v_seq_, q_seq_)) + self.h_bias
            )
        else:
            v_seq_ = self.v_net(v_seq).transpose(1, 2).unsqueeze(3)  # (batch_size, h_dim*k, 1, 1)
            q_seq_ = self.q_net(q_seq).transpose(1, 2).unsqueeze(2)  # (batch_size, h_dim*k, 1, 1)
            d_ = torch.matmul(v_seq_, q_seq_)  # (batch_size, h_dim*k, 1, 1)
            att_maps = self.h_net(d_.transpose(1, 2).transpose(2, 3))  # (batch_size, 1, 1, h_out)
            att_maps = att_maps.transpose(2, 3).transpose(1, 2)  # (batch_size, h_out, 1, 1)

        if softmax:
            p = nn.functional.softmax(att_maps.view(-1, self.h_out, 1), 2)
            att_maps = p.view(-1, self.h_out, 1, 1)

        # Pool the first head.
        logits = self.attention_pooling(v_, q_, att_maps[:, 0, :, :])

        # Sum the remaining heads.
        for i in range(1, self.h_out):
            logits_i = self.attention_pooling(v_, q_, att_maps[:, i, :, :])
            logits += logits_i

        logits = self.bn(logits)

        return logits, att_maps


class FCNet(nn.Module):
    def __init__(self, dims, act="ReLU", dropout=0):
        super(FCNet, self).__init__()

        layers = []
        for i in range(len(dims) - 2):
            in_dim = dims[i]
            out_dim = dims[i + 1]
            if 0 < dropout:
                layers.append(nn.Dropout(dropout))
            layers.append(weight_norm(nn.Linear(in_dim, out_dim), dim=None))
            if "" != act:
                layers.append(getattr(nn, act)())
        if 0 < dropout:
            layers.append(nn.Dropout(dropout))
        layers.append(weight_norm(nn.Linear(dims[-2], dims[-1]), dim=None))
        if "" != act:
            layers.append(getattr(nn, act)())

        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)
