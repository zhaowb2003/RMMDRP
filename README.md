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

The Morgan input and two-class output above describe the [classification model](rmmdrp/models/tcga.py). The [regression model](rmmdrp/models/model.py) used below predicts one value per drug–cell line pair. Its drug representation depends on the dataset.

| Dataset | Cell lines | Drugs | Observed pairs | Drug representation | Prediction target |
| --- | ---: | ---: | ---: | --- | --- |
| [GDSC](data/gdsc_preprocessed) | 544 | 228 | 108,879 | 512-dimensional Uni-Mol embedding | ln(IC50) |
| [PRISM](data/prism_preprocessed) | 614 | 1,610 | 763,902 | 2,048-dimensional Morgan fingerprint | Standardized drug activity |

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

## Training

### GDSC

```bash
python main.py
```

Each run uses 87,103 pairs for training, 10,888 for validation and 10,888 for testing.

### PRISM

```bash
python main.py --dataset PRISM
```

Each run uses 611,121 pairs for training, 76,390 for validation and 76,391 for testing.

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

## Reference results

These are the mean ± population standard deviation of five runs of this implementation. Select a dataset to inspect the individual runs.

| Dataset | RMSE ↓ | MAE ↓ | R² ↑ | PCC ↑ |
| --- | ---: | ---: | ---: | ---: |
| [GDSC](results/GDSC.csv) | 0.9100 ± 0.0109 | 0.6742 ± 0.0038 | 0.8927 ± 0.0020 | 0.9453 ± 0.0011 |
| [PRISM](results/PRISM.csv) | 0.5233 ± 0.0049 | 0.3631 ± 0.0023 | 0.7209 ± 0.0045 | 0.8494 ± 0.0026 |

## Additional analyses

The code also supports missing-modality evaluation, cold-start splits, ablation studies, external evaluation, a breast cancer case study and TCGA classification. Only GDSC and PRISM training data are included. Some analyses require additional study-specific inputs or pretrained checkpoints.

## Citation

If you use RMMDRP, please cite the accompanying manuscript. Citation metadata are available in [CITATION.cff](CITATION.cff).

> Jun Yang, Huiyan Xu, Wenbo Zhao, Yingying Yu, Jingyang Li, Kejun Zhong, Bo Kong, Xiaochen Bo, Song He, Peng Zan and Zanxian Xia. *RMMDRP: Robust Multimodal Drug Response Prediction via Missing Modality Learning*.

Jun Yang, Huiyan Xu and Wenbo Zhao contributed equally.

## License

The RMMDRP source code is available under the [MIT License](LICENSE). The GDSC and PRISM datasets remain subject to their respective providers' terms of use.
