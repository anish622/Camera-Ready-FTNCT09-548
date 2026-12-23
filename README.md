# Arecanut Disease Classification Using Transfer Learning

Code and results for the paper:

> A. Gowda, A. Dhuri, A. M. Shetty and Vidyavathi K, "Arecanut Disease Classification Using Transfer Learning: A Comparative Study of Six Pretrained CNN Models", 9th International Conference on Futuristic Trends in Networks and Computing Technologies (FTNCT-09), 2027. To appear in *Procedia Computer Science*.

The project compares six ImageNet-pretrained CNN backbones (ResNet50, Xception, InceptionV3, DenseNet121, MobileNetV2 and EfficientNetB0) for nine-class arecanut disease classification. Because the public dataset contains augmented copies of the same photographs, every split is made at the level of **source groups**, so that copies of one photograph never appear in both training and test data.

## Main results

| Backbone | Grouped 5-fold CV accuracy (%) | Held-out accuracy (%) | Held-out macro-F1 (%) |
|---|---|---|---|
| DenseNet121 | 87.52 ± 5.23 | 88.62 | 87.93 |
| EfficientNetB0 | 87.52 ± 4.50 | 86.83 | 87.70 |
| MobileNetV2 | 87.51 ± 5.72 | 89.82 | 90.43 |
| ResNet50 | 85.74 ± 6.94 | 89.22 | 89.61 |
| Xception | 84.49 ± 4.84 | 86.83 | 86.63 |
| InceptionV3 | 84.44 ± 5.91 | 85.63 | 85.91 |

Held-out set: 167 images from 47 source groups. Exact McNemar's tests with Holm correction show no statistically significant difference between any pair of models.

## Datasets

The images are not included in this repository. Please download them from the original sources:

- **Main dataset** (training, cross-validation and held-out test): [Arecanut Plant Disease Dataset (Kaggle)](https://www.kaggle.com/datasets/sumanthsadiga/arecanut-plant-disease-dataset)
- **Supplementary collection** (preliminary check in Section 6 of the paper): [arecanut (Kaggle)](https://www.kaggle.com/datasets/tejpaviraj/arecanut)

Before running the scripts, update the dataset paths at the top of each script to point to your local copy.

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

All experiments were run on Windows 11 with Python 3.12.10 and TensorFlow 2.21.0 on an Intel Core i5-12500H CPU with 16 GB RAM. Training ran on the CPU, because TensorFlow releases after 2.10 do not support GPU acceleration on native Windows.

## How to reproduce the paper

| Step | Script | Output | Paper |
|---|---|---|---|
| 1. Check exact duplicates and source groups | `check_duplicates.py`, `check_groups.py`, `check_group_ids.py`, `verify_dataset.py` | console output | Section 3 |
| 2. Perceptual-hash check of related photographs | `check_perceptual_hash.py`, `verify_similar_images.py` | `revision_results/` | Section 3, Table 1 |
| 3. Grouped cross-validation, final models and statistics | `run_revised_experiments.py` (all six backbones), or one backbone at a time with `model_densenet121.py`, `model_efficientnetb0.py`, `model_inceptionv3.py`, `model_mobilenetv2.py`, `model_resnet50_final.py`, `model_xception.py` | `grouped_results_revised/` | Section 5, Tables 3–5, Figs. 2–4 |
| 4. Bootstrap confidence intervals of held-out accuracy | `accuracy_ci.py` | `grouped_results_revised/accuracy_confidence_intervals.csv` | Section 5.2, Fig. 2 |
| 5. Supplementary check on the second collection | `evaluate_screened_dataset.py` | `screened_test_results/` | Section 6 |

## Repository structure

```
grouped_results_revised/       Final results used in the paper
  results_summary.csv          Cross-validation mean ± s.d. per backbone (Table 3)
  results_per_fold.csv         Fold-level accuracy, macro-F1 and training time
  final_models_test.csv        Held-out accuracy and macro-F1 (Table 4)
  paired_tests.csv             McNemar's and group-level sign-flip tests with Holm correction
  class_uncertainty.csv        Class-wise recall with source-group bootstrap CIs (Table 5)
  accuracy_confidence_intervals.csv
  revised_split.csv            Image-to-group and partition assignment
  <Backbone>/                  Classification report, confusion matrix, predictions, Grad-CAM
revision_results/              Perceptual-hash matches and cross-partition check
screened_test_results/         Supplementary check on the second collection (Section 6)
supplementary/                 Earlier four-class trial (not reported in the paper)
archive/                       Earlier experiments kept for reference (not used in the paper)
```

## Trained models

The trained `.keras` models are too large for the repository and are available from the Releases page of this repository.

## Notes

- Results in `archive/` come from earlier experiments with a different grouping and do not match the paper. Use `grouped_results_revised/` for all reported numbers.
- The supplementary collection is not a verified independent field dataset; see Section 6 of the paper.

## Contact

Vidyavathi K (corresponding author), Department of Computer Applications, NIPE, Nitte (Deemed to be University), Mangalore, India. vidyavathi.k@nitte.edu.in