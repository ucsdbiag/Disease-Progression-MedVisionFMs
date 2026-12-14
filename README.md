# How Useful Are Vision Foundation Model Features for Out-of-the-Box Disease Progression Prediction?

**CVPR 2026 · CV4Clinic Workshop** · [Paper](https://openaccess.thecvf.com/content/CVPR2026W/CV4Clinic2026/papers/Demir_How_Useful_Are_Vision_Foundation_Model_Features_for_Out-of-the-Box_Disease_CVPRW_2026_paper.pdf)

Basar Demir, Soumitri Chattopadhyay, Thomas Hastings Greer, Boqi Chen, Marc Niethammer

We use a linear probe to evaluate how well features from frozen registration and segmentation models predict disease progression from longitudinal MRI.

![Feature extraction and linear probing for disease progression prediction](assets/main_figure.png)

## Installation

Install `medvisionfm` using the following command. Include only the extras for the models you plan to use, along with `nifti` to read NIfTI scans and `probe` to run the linear probe.

```bash
git clone https://github.com/ucsdbiag/Disease-Progression-MedVisionFMs.git
cd Disease-Progression-MedVisionFMs
pip install -e '.[registration,sam,monai,nifti,probe]'
```

## Pretrained weights

Download the checkpoint for your chosen model and pass its local path to `--checkpoint`.

| Model | CLI name | Extra | Checkpoint |
| --- | --- | --- | --- |
| uniGradICON | `unigradicon` | `registration` | [Step_2_final.trch](https://github.com/uncbiag/uniGradICON/releases/download/unigradicon_weights/Step_2_final.trch) |
| GradICON | `gradicon` | `registration` | [GradICON stage 2](https://github.com/uncbiag/ICON/releases/download/pretrained_models_v1.0.0/knee_model_weights_step_2.trch) |
| SAM-Med3D | `sam-med3d` | `sam` | [sam_med3d_turbo.pth](https://huggingface.co/blueyo0/SAM-Med3D/resolve/main/sam_med3d_turbo.pth) |
| SwinUNETR | `swinunetr` | `monai` | [ssl_pretrained_weights.pth](https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/ssl_pretrained_weights.pth) |

## Quick start

### 1. Extract features from one pair

To test feature extraction on one scan pair, use either example below. For a full dataset, [skip to step 2](#2-prepare-the-training-validation-and-test-splits).

**Registration.** uniGradICON and GradICON take the follow-up scan as the moving image and the baseline as the fixed image. With `--feature-format flatten`, each pair yields one feature vector.

```bash
medvisionfm unigradicon followup.nii.gz --fixed baseline.nii.gz \
    --checkpoint Step_2_final.trch --feature-format flatten --output pair.npz
```

**Segmentation.** SAM-Med3D and SwinUNETR encode one scan at a time. To match the paper's pairwise setup, extract a vector for each visit and concatenate the vectors in chronological order, starting with the baseline.

```bash
for visit in baseline followup; do
    medvisionfm sam-med3d "${visit}.nii.gz" --checkpoint sam_med3d_turbo.pth \
        --feature-format flatten --output "${visit}.npz"
done
```

### 2. Prepare the training, validation, and test splits

The [batch script](examples/batch_extract.py) reads scans directly, loads the model once per split, and automatically concatenates baseline and follow-up vectors for segmentation models.

Prepare `train.csv`, `val.csv`, and `test.csv` with one row per scan pair. To prevent data leakage, keep all visits from the same patient in one split. Paths can be absolute or relative to the CSV file. Number the classes consecutively starting at 0.

```csv
baseline,followup,label
a/baseline.nii.gz,a/followup.nii.gz,0
b/baseline.nii.gz,b/followup.nii.gz,1
```

From the repository root, run the batch script once for each split.

```bash
for split in train val test; do
    python -m examples.batch_extract unigradicon "${split}.csv" \
        --checkpoint Step_2_final.trch --output "${split}.npz"
done
```

Each `.npz` file contains only `features` of shape `[N, F]` and integer `labels` of shape `[N]`. The rows follow the CSV order, with `F` features for each of the `N` scan pairs.

#### Using features saved in step 1

Each file from step 1 contains one row of shape `[1, F]`. For segmentation models, concatenate the baseline and follow-up vectors along the feature axis, then combine the pairs along the row axis.

```python
import numpy as np


def load(path):
    with np.load(path) as data:
        return data["features"]


pairs = [("a/baseline.npz", "a/followup.npz"), ("b/baseline.npz", "b/followup.npz")]
rows = [np.concatenate([load(base), load(follow)], axis=1) for base, follow in pairs]
np.savez("train.npz", features=np.concatenate(rows, axis=0), labels=np.array([0, 1]))
```

For registration models, use `rows = [load("a/pair.npz"), load("b/pair.npz")]`. Repeat for the validation and test splits.

### 3. Train a linear probe

```bash
python -m examples.linear_probe --train train.npz --val val.npz --test test.npz
```

The script trains a linear classifier for 10,000 full-batch AdamW steps with a learning rate of `0.001` and class-weighted cross-entropy. It checks validation accuracy every 1,000 steps and evaluates the checkpoint with the highest validation accuracy on the test set.

The script prints accuracy, balanced accuracy, macro F1, and ROC AUC (`roc_auc`), plus average precision for binary tasks when both classes are present. This example uses a synthetic binary dataset.

```json
{
  "accuracy": 0.7, "balanced_accuracy": 0.7, "macro_f1": 0.7,
  "roc_auc": 0.79, "average_precision": 0.8013235294117647
}
```

## Options

### Feature extraction

| Argument | Description | Default |
| --- | --- | --- |
| `model` | CLI name from [Pretrained weights](#pretrained-weights) | required |
| `scan` | 3D input scan (`.nii`, `.nii.gz`, or `.npy`). For registration, this is the moving image. | required |
| `--fixed` | Fixed image for registration | required for registration only |
| `--checkpoint` | Path to the pretrained weights | required |
| `--output` | Path to a new `.npz` file | required |
| `--feature-format` | `spatial` preserves feature maps, `flatten` collapses them into one vector, and `mean` averages each channel spatially | `spatial` |
| `--normalization` | Clip at the 99th percentile and rescale to [0, 1] (`percentile`), standardize (`zscore`), apply both (`percentile-zscore`), or skip (`none`) | `percentile-zscore` for SAM-Med3D and SwinUNETR, `percentile` otherwise |
| `--device` | Device for feature extraction | `cuda` if available, otherwise `cpu` |

For batch extraction, pass the path to your scan pairs (`pairs_csv`) in place of `scan` and `--fixed`. Set `--feature-format` to `flatten` (default) or `mean`.

### Linear probe

| Argument | Description | Default |
| --- | --- | --- |
| `--train` | Training split `.npz` file | required |
| `--val` | Validation split `.npz` file (used to select the best of 10 checkpoints by accuracy) | required |
| `--test` | Held-out test split `.npz` file | required |
| `--seed` | Random seed for classifier initialization | `42` |
| `--device` | Device for training and evaluation | `cpu` |

## Acknowledgments

We thank the authors of [GradICON](https://github.com/uncbiag/ICON), [uniGradICON](https://github.com/uncbiag/uniGradICON), [SAM-Med3D](https://github.com/uni-medical/SAM-Med3D), and [SwinUNETR](https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR) for sharing their code and pretrained weights. We also thank the developers of [MedIM](https://github.com/uni-medical/MedIM) and [MONAI](https://github.com/Project-MONAI/MONAI) for the libraries we use to extract features.

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). Third-party libraries and pretrained model weights are subject to their respective licenses.

## Citation

If you use this code, please cite [our paper](https://openaccess.thecvf.com/content/CVPR2026W/CV4Clinic2026/html/Demir_How_Useful_Are_Vision_Foundation_Model_Features_for_Out-of-the-Box_Disease_CVPRW_2026_paper.html) and the original papers for the models you use.

```bibtex
@inproceedings{demir2026useful,
  title={How Useful Are Vision Foundation Model Features for Out-of-the-Box Disease Progression Prediction?},
  author={Demir, Basar and Chattopadhyay, Soumitri and Greer, Thomas Hastings and Chen, Boqi and Niethammer, Marc},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  month={June},
  pages={6602--6611},
  year={2026}
}
```
