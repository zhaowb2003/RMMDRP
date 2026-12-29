# RMMDRP

**Robust Multimodal Drug Response Prediction via Missing Modality Learning**

RMMDRP predicts how a cancer cell line responds to a drug by combining a molecular representation with gene expression, mutation and DNA methylation profiles. The model can also learn from incomplete combinations of these profiles.

This repository includes the preprocessed **GDSC** and **PRISM** datasets, training code and [per-seed test results](results). Both training examples use all three omics modalities and predict a continuous response.

## Model Architecture

![RMMDRP Framework](data/assets/RMMDRP.png)

The framework consists of three core components:

1. **Drug Representation Module**: Encodes Morgan fingerprints (2,048-dimensional) into dense embedding vectors.
2. **Cell Line Representation Module**: Fuses the three omics features (expression, mutation, methylation) through a VAE-based fusion mechanism.
3. **Cross-Modal Attention Module**: Employs a Bidirectional Attention Network (BAN) to capture drug–cell line interactions and produce binary classification logits.

Both datasets read the shared omics matrices from `data/gdsc_preprocessed/`. The loader selects cell lines by DepMap ID and matches drug features by PubChem CID. Keep both data directories when training on PRISM.

## Installation

The reference runs used Linux, Python 3.9 and PyTorch 1.11.0 with CUDA 11.5. An NVIDIA GPU is recommended. The repository includes the training inputs, so no separate data download or feature extraction is required.

```bash
git clone https://github.com/zhaowb2003/RMMDRP.git
cd RMMDRP
conda create -n rmmdrp python=3.9 -y
conda activate rmmdrp
python -m pip install -r requirements.txt
```

## Quick Start

You can train the model on GDSC or PRISM dataset.

### GDSC

```bash
python main.py
```

### PRISM

```bash
python main.py --dataset PRISM
```

### Evaluation protocol

Each command runs five independent 80/10/10 random splits of observed pairs using seeds `2020`, `42`, `1234`, `5678` and `9999`. Test sets can overlap across seeds. To run a subset, append `--seeds 2020 42` to either command. Use `--jobs 1` to train one seed at a time.

The [default configuration](rmmdrp/config.py) trains for 150 epochs with a batch size of 128. Starting with the second epoch, the trainer saves the checkpoint with the lowest validation MSE. It evaluates that checkpoint on the held-out test set once. The [metrics implementation](rmmdrp/utils/metrics.py) computes R² using the measured responses as the reference.

### Outputs

Each invocation writes to a new directory under `output_dir/<dataset>/<timestamp>/`. Training logs are stored in `log/<dataset>/<timestamp>/`.

| File | Contents |
| --- | --- |
| `full_modality_per_seed.csv` | Test metrics and selected epoch for each seed |
| `full_modality_summary.csv` | Mean and population standard deviation across seeds |
| `seed_<seed>/split_manifest.csv` | Sample IDs, cell lines, drugs, responses and split assignments |
| `seed_<seed>/predictions_all.csv` | Test predictions paired with measured responses |
| `seed_<seed>/history.csv` | Per-epoch training and validation metrics |
| `seed_<seed>/best_model_seed_<seed>` | Checkpoint selected on the validation set |

## Additional analyses

Only GDSC and PRISM training data are included. The breast cancer case study and external evaluations require additional data.

### GDSC experiments

```bash
python main.py --experiment missing_omics   # Missing-modality evaluation
python main.py --split cellcoldstart        # Unseen cell lines
python main.py --split drugcoldstart        # Unseen drugs
python main.py --split drugcellcoldstart    # Unseen cell lines and drugs
python main.py --experiment ablation        # Ablation studies after GDSC training
python main.py --experiment breast_holdout  # Breast cancer case study
```

### CCLE external evaluation

Test a GDSC-trained model on the independent CCLE dataset.

```bash
python main.py --dataset CCLE --external_test GDSC
```

### TCGA external evaluation

Evaluate pretrained classifiers on TCGA clinical data. The classifier checkpoints are not included.

```bash
python evaluate_tcga.py
```

The script saves metrics, ROC curves and precision–recall curves under `output_dir/TCGA/`.

## Citation

If you use this work in your research, please cite:

```
@article{RMMDRP,
  title  = {RMMDRP: Robust Multimodal Drug Response Prediction via Missing Modality Learning},
  author = {Yang, Jun and Xu, Huiyan and Zhao, Wenbo and Yu, Yingying and Li, Jingyang and Zhong, Kejun and Kong, Bo and Bo, Xiaochen and He, Song and Zan, Peng and Xia, Zanxian},
  year = {2027}
}
```

Jun Yang, Huiyan Xu and Wenbo Zhao contributed equally.

## License

The RMMDRP source code is available under the [MIT License](LICENSE). The GDSC and PRISM datasets remain subject to their respective providers' terms of use.
