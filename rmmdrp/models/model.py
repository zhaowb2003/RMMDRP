import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.weight_norm import weight_norm
from .ban import BANLayer
import numpy as np


def modality_drop(x_rgb, x_ir, x_depth, mask):
    modality_combination = [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ]
    if mask in ("Random", "Fixed"):
        if mask == "Fixed":
            np.random.seed(42)
        # Same sequence of uniform draws as the author's per-sample np.random.choice.
        indices = np.random.choice(7, size=x_rgb.shape[0], replace=True, p=[1 / 7] * 7)
        p = torch.from_numpy(np.asarray(modality_combination)[indices])
    elif mask == "None":
        p = torch.ones(x_rgb.shape[0], 3)
    else:
        names = ("Exp", "Mut", "Meth", "ExpMut", "ExpMeth", "MutMeth", "None")
        p = torch.tensor(modality_combination[names.index(mask)]).repeat(x_rgb.shape[0], 1)
    p = torch.unsqueeze(p, 2)  # Add a dimension for broadcasting
    p = p.float().to(x_rgb.device)

    x_rgb = x_rgb * p[:, 0]
    x_ir = x_ir * p[:, 1]
    x_depth = x_depth * p[:, 2]

    return x_rgb, x_ir, x_depth, p


class CellFeatureFusion(nn.Module):
    def __init__(self, cell_out_dim, cell_fused_dim=100, deterministic=False):
        hidden_dim = cell_out_dim * 3
        super(CellFeatureFusion, self).__init__()
        self.mu_dul_backbone = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )
        self.logvar_dul_backbone = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )
        self.fc_out = nn.Linear(hidden_dim, cell_fused_dim)
        self.deterministic = deterministic

    def forward(self, x, y, z):
        output = torch.cat((x, y, z), dim=1)
        mu_dul = self.mu_dul_backbone(output)
        logvar_dul = self.logvar_dul_backbone(output)
        std_dul = (logvar_dul * 0.5).exp()
        # Keep the original RNG draw in evaluation, too.
        epsilon = torch.randn_like(std_dul)
        if self.training and not self.deterministic:
            output = mu_dul + epsilon * std_dul
        else:
            output = mu_dul

        out = self.fc_out(output)
        return out, mu_dul, std_dul


class RMMDRP(nn.Module):
    def __init__(self, cell_exp_dim, cell_mut_dim, cell_meth_dim, **config):
        super(RMMDRP, self).__init__()
        drug_out_dim = config["drug"]["drug_out_dim"]
        cell_out_dim = config["cell"]["cell_out_dim"]
        ban_heads = config["ban"]["ban_heads"]
        mlp_in_dim = config["mlp"]["mlp_in_dim"]
        mlp_hidden_dim = config["mlp"]["mlp_hidden_dim"]
        self.drug_embedding = DrugEmbedding(drug_out_dim, config["drug"].get("drug_in_dim", 512))
        self.cell_embedding = CellEmbedding(
            cell_exp_dim,
            cell_mut_dim,
            cell_meth_dim,
            cell_out_dim,
            use_exp=True,
            use_mut=True,
            use_meth=True,
        )
        # 细胞系多模态整合
        self.cell_fused_dim = config["cell"]["cell_fused_dim"]
        self.cell_fusion_module = CellFeatureFusion(
            cell_out_dim, self.cell_fused_dim, config["cell"].get("deterministic", False)
        )
        # 细胞药物模态融合
        self.concat = config["ban"].get("concat", False)
        if self.concat:
            # Projection from the author's CellDrugFusion for Table 6.
            self.fusion = nn.Sequential(
                nn.Linear(drug_out_dim + self.cell_fused_dim, mlp_in_dim),
                nn.BatchNorm1d(mlp_in_dim),
            )
        else:
            self.ban = weight_norm(
                BANLayer(
                    v_dim=drug_out_dim,
                    q_dim=self.cell_fused_dim,
                    h_dim=mlp_in_dim,
                    h_out=ban_heads,
                    dropout=config["ban"]["dropout_rate"],
                ),
                name="h_mat",
                dim=None,
            )
        self.mlp = MLP(mlp_in_dim, mlp_hidden_dim, out_dim=1)

    def forward(self, drug_data, cell_data, mask):
        v_morgan = self.drug_embedding(drug_data)
        v_exp, v_mut, v_meth = self.cell_embedding(cell_data[0], cell_data[1], cell_data[2])
        exp, mut, meth, p = modality_drop(v_exp, v_mut, v_meth, mask=mask)
        cell_out, mul, std = self.cell_fusion_module(exp, mut, meth)
        if self.concat:
            f = self.fusion(torch.cat((v_morgan, cell_out), dim=1))
        else:
            f, _ = self.ban(v_morgan, cell_out)
        predict = self.mlp(f)
        predict = torch.squeeze(predict)
        return predict, mul, std, p


class DrugEmbedding(nn.Module):
    def __init__(self, out_dim, in_dim=512):
        super(DrugEmbedding, self).__init__()
        # Preserve the original morgan_fp checkpoint keys for the 512-d Uni-Mol input.
        morgan_fp_layers = [nn.Linear(in_dim, 1024), nn.ReLU(), nn.Linear(1024, out_dim)]
        self.morgan_fp = nn.Sequential(*morgan_fp_layers)

    def forward(self, finger_print):
        morgan_f = self.morgan_fp(finger_print)
        return morgan_f


class CellEmbedding(nn.Module):
    def __init__(
        self,
        exp_in_dim,
        mut_in_dim,
        meth_in_dim,
        out_dim,
        use_exp=True,
        use_mut=True,
        use_meth=True,
    ):
        super(CellEmbedding, self).__init__()
        self.use_exp = use_exp
        self.use_mut = use_mut
        self.use_meth = use_meth

        # exp_layer
        self.gexp_fc1 = nn.Linear(exp_in_dim, 256)
        self.gexp_bn = nn.BatchNorm1d(256)
        self.gexp_fc2 = nn.Linear(256, out_dim)

        # mut_layer
        self.mut_fc1 = nn.Linear(mut_in_dim, 256)
        self.mut_bn = nn.BatchNorm1d(256)
        self.mut_fc2 = nn.Linear(256, out_dim)

        # methy_layer
        self.methylation_fc1 = nn.Linear(meth_in_dim, 256)
        self.methylation_bn = nn.BatchNorm1d(256)
        self.methylation_fc2 = nn.Linear(256, out_dim)

    def forward(self, expression_data, mutation_data, methylation_data):
        #  expression representation
        if self.use_exp:
            x_exp = self.gexp_fc1(expression_data)
            x_exp = F.relu(self.gexp_bn(x_exp))
            x_exp = F.relu(self.gexp_fc2(x_exp))

        # mutation representation
        if self.use_mut:
            x_mut = self.mut_fc1(mutation_data)
            x_mut = F.relu(self.mut_bn(x_mut))
            x_mut = F.relu(self.mut_fc2(x_mut))

        # methylation representation
        if self.use_meth:
            x_meth = self.methylation_fc1(methylation_data)
            x_meth = F.relu(self.methylation_bn(x_meth))
            x_meth = F.relu(self.methylation_fc2(x_meth))

        return x_exp, x_mut, x_meth


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(MLP, self).__init__()
        layers = []
        for i in range(len(hidden_dim)):
            if i == len(hidden_dim) - 1:
                break
            layers.append(nn.Linear(hidden_dim[i], hidden_dim[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim[i + 1]))
        self.fc1 = nn.Linear(in_dim, hidden_dim[0])
        self.bn1 = nn.BatchNorm1d(hidden_dim[0])
        self.hidden = nn.Sequential(*layers)
        self.fc2 = nn.Linear(hidden_dim[-1], out_dim)

    def forward(self, x):
        x = self.bn1(F.relu(self.fc1(x)))
        x = self.hidden(x)
        x = self.fc2(x)
        return x
