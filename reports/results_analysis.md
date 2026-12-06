# Results & Chart Summary

All charts below are generated from the saved predictions and metric CSVs on the 10,000-report Eclipse JDT subset (8,000 training / 2,000 test, seed `42`).

## Figure 1 — Model performance comparison (test set)

Accuracy, Macro-F1, and Weighted-F1 for the tuned text-only and quality-aware Logistic Regression / Linear SVM models and the two ensembles.

Quality-aware Linear SVM achieved the highest Macro-F1 (`0.3090`), while Voting achieved the highest overall accuracy (`0.6765`) but slightly lower Macro-F1 (`0.3028`) due to class imbalance. Stacking dropped to `0.1980` Macro-F1 from over-predicting rare classes on uncalibrated decision scores.

![Figure 1: Model performance comparison](figures/figure_01_model_performance.png)

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| Text LR | 0.5050 | 0.2903 | 0.5423 |
| Text SVM | 0.6480 | 0.3065 | 0.6398 |
| Quality LR | 0.5030 | 0.2805 | 0.5405 |
| Quality SVM | 0.6485 | 0.3090 | 0.6405 |
| Voting | 0.6765 | 0.3028 | 0.6499 |
| Stacking | 0.2675 | 0.1980 | 0.2895 |

## Figure 2 — Feature ablation on test set

Test Macro-F1 across the five feature configurations using Linear SVM (`C=0.5`, `class_weight="balanced"`). `Text + OB` scored highest (`0.3108`), slightly above `All structural` (`0.3090`) and `Text only` (`0.3065`).

![Figure 2: Feature ablation on test set](figures/figure_02_feature_ablation.png)

| Configuration | Macro-F1 | Accuracy | Weighted-F1 |
|---|---:|---:|---:|
| Text only | 0.3065 | 0.6480 | 0.6398 |
| Text + S2R | 0.3059 | 0.6470 | 0.6389 |
| Text + OB | 0.3108 | 0.6495 | 0.6411 |
| Text + EB | 0.3047 | 0.6460 | 0.6384 |
| All structural | 0.3090 | 0.6485 | 0.6405 |

## Figure 3 — Cross-validation performance (training set)

Mean 3-fold stratified CV Macro-F1 on the 8,000 training reports, with standard deviation error bars. `Text + EB` scored `0.2672 ± 0.0004`, while all five configurations stayed within ~0.002 of each other.

![Figure 3: Cross-validation feature ablation](figures/figure_03_cross_validation.png)

| Configuration | Mean CV Macro-F1 | Fold SD |
|---|---:|---:|
| Text only | 0.2661 | 0.0021 |
| Text + S2R | 0.2658 | 0.0011 |
| Text + OB | 0.2662 | 0.0016 |
| Text + EB | 0.2672 | 0.0004 |
| All structural | 0.2651 | 0.0017 |

## Figure 4 — Per-class F1 comparison

Per-severity F1-score for the tuned text-only Linear SVM vs. quality-aware Linear SVM.

![Figure 4: Per-class F1 comparison](figures/figure_04_per_class_f1.png)

## Figure 5 — Confusion matrices

Confusion matrices on the 2,000 test reports for the tuned text-only and quality-aware Linear SVM models (rows = true class, columns = predicted class). Both models handle the majority `normal` class well while struggling on low-support classes.

![Figure 5: Confusion matrices](figures/figure_05_confusion_matrices.png)

## Figure 6 — Severity class distribution

Class counts across the 10,000-report subset and the 2,000-report stratified test split (`normal`: 6,718 of 10,000; `blocker`: 78 of 10,000).

![Figure 6: Class distribution](figures/figure_06_class_distribution.png)

## Figure 7 — Individual feature contribution

Difference in test Macro-F1 relative to `Text only` when adding S2R (`-0.0006`), OB (`+0.0043`), or EB (`-0.0017`) individually.

![Figure 7: Individual structural feature differences](figures/figure_07_feature_contribution.png)
