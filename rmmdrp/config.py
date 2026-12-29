"""Configuration for RMMDRP training and evaluation."""

from pathlib import Path

from yacs.config import CfgNode as CN

ROOT = Path(__file__).resolve().parents[1]


def get_cfg_defaults():
    cfg = CN()
    cfg.experiment = "GDSC"
    cfg.path = CN(dict(data="data/gdsc_preprocessed", savedir="output_dir", log="log"))
    cfg.data = CN(
        dict(
            dataset="GDSC",
            omics=cfg.path.data,
            test_masks=["all"],
            response="gdsc2_matrix.csv",
            expression="exp_scfoudation.csv",
            mutation="geo_mutation_cosmic.csv",
            methylation="geo_methylation_cosmic.csv",
            drug="gdsc_drug_unimol.pkl",
            split="warmstart",
            mask="None",
        )
    )
    cfg.train = CN(
        dict(
            seeds=[2020, 42, 1234, 5678, 9999],
            epochs=150,
            batch_size=128,
            lr=0.0005,
            lr_decay_step=90,
            lr_decay_ratio=0.64,
            momentum=0.9,
            weight_decay=0.0005,
            alpha=0.0005,
            beta=0.5,
        )
    )
    cfg.drug = CN(dict(drug_out_dim=256, drug_in_dim=512))
    cfg.cell = CN(dict(cell_out_dim=512, cell_fused_dim=256, deterministic=False))
    cfg.ban = CN(dict(ban_heads=1, dropout_rate=0.3, concat=False))
    cfg.mlp = CN(dict(mlp_in_dim=256, mlp_hidden_dim=[256]))
    return cfg


SPLITS = ("warmstart", "cellcoldstart", "drugcoldstart", "drugcellcoldstart")
MASKS = {
    "all": "None",
    "ge": "Exp",
    "mut": "Mut",
    "meth": "Meth",
    "ge_mut": "ExpMut",
    "ge_meth": "ExpMeth",
    "mut_meth": "MutMeth",
}
ABLATIONS = ("pubchem", "raw_expression", "concat", "ge_only", "ge_deterministic")
FACTORIAL = ("gaussian_all", "missing_omics", "deterministic_all", "deterministic_random")


def experiment_config(name, seeds):
    cfg = get_cfg_defaults()
    cfg.experiment = name
    cfg.train.seeds = seeds
    cfg.cell.deterministic = name in (
        "ge_deterministic",
        "deterministic_random",
        "deterministic_all",
    )
    cfg.ban.concat = name == "concat"
    if name == "PRISM":
        cfg.data.dataset = "PRISM"
        cfg.path.data = "data/prism_preprocessed"
        cfg.data.response = "prism_matrix.csv"
        cfg.data.drug = "prism_morgan_encoding.pkl"
        cfg.drug.drug_in_dim = 2048
    elif name == "GDSC_for_CCLE":
        # Use the same all-hydrogen Uni-Mol space as the independent set.
        cfg.data.drug = "../independent/gdsc_all_h.pkl"
    elif name == "CCLE":
        cfg.data.dataset = "CCLE"
        cfg.path.data = "data/independent"
        cfg.data.response = "independent_ic50_filter.csv"
        cfg.data.drug = "ccle_all_h.pkl"
        cfg.data.split = "independent"
    elif name in SPLITS[1:]:
        cfg.data.split = name
    elif name == "pubchem":
        cfg.data.drug = "pubchem_encoding.pkl"
        cfg.drug.drug_in_dim = 881
    elif name == "raw_expression":
        cfg.data.expression = "geo_expression_cosmic.csv"
    elif name in ("ge_only", "ge_deterministic"):
        cfg.data.mask = "Exp"
        cfg.data.test_masks = ["ge"]
    elif name in FACTORIAL:
        if name in ("missing_omics", "deterministic_random"):
            cfg.data.mask = "Random"
        cfg.data.test_masks = list(MASKS)
    elif name == "breast_holdout":
        cfg.data.mask = "Random"
        cfg.data.split = name
        cfg.data.test_masks = ["all", "ge"]
    elif name not in ("GDSC", "concat"):
        raise ValueError(name)
    return cfg
