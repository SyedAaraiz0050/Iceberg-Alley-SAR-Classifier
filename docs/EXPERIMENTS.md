# Experiments

## Baseline CNN

Command:

```bash
python scripts/train_baseline.py --epochs 25 --batch-size 32 --lr 0.001
python scripts/evaluate_model.py --model models/baseline_cnn.pt --model-name baseline_cnn
```

Metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.890966 |
| Log-loss | 0.258087 |
| ROC-AUC | 0.960265 |

Conclusion: strong baseline after retraining to 25 epochs. Best epoch was 24.

## Improved CNN Image Only

Command:

```bash
python scripts/train_improved.py --epochs 50 --batch-size 32 --lr 0.001 --patience 10
python scripts/evaluate_model.py --model models/improved_cnn.pt --model-name improved_cnn
```

Metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.900312 |
| Log-loss | 0.240620 |
| ROC-AUC | 0.964511 |

Conclusion: improved over baseline on accuracy, log-loss, and ROC-AUC. Best epoch was 22.

## Improved CNN With Incidence Angle

Command:

```bash
python scripts/train_improved.py --mode image_plus_angle --epochs 50 --batch-size 32 --lr 0.001 --patience 10
python scripts/evaluate_model.py --model models/image_plus_angle.pt --model-name image_plus_angle
```

Metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.906542 |
| Log-loss | 0.231296 |
| ROC-AUC | 0.966225 |

Conclusion: best single-split result. Treat as an explicit experiment because incidence angle is leakage-sensitive in this dataset. Best epoch was 46.

## Cross-Validation

Command:

```bash
python scripts/cross_validate.py --model improved_cnn --folds 5 --epochs 40 --batch-size 32
```

Metrics:

| Metric | Mean | Std |
|---|---:|---:|
| Accuracy | 0.901499 | 0.019881 |
| Log-loss | 0.239842 | 0.032448 |
| ROC-AUC | 0.966664 | 0.010022 |

Protocol: random shuffled `StratifiedKFold`.

Conclusion: the improved image-only CNN appears meaningfully better than the fresh single-split baseline, but fold-to-fold variance is not negligible. The result is credible for a portfolio project, not an operational guarantee.

## Cross-Validation With Incidence Angle

Command:

```bash
python scripts/cross_validate.py --model image_plus_angle --folds 5 --epochs 40 --batch-size 32
```

Metrics:

| Metric | Mean | Std |
|---|---:|---:|
| Accuracy | 0.912722 | 0.010528 |
| Log-loss | 0.223383 | 0.010936 |
| ROC-AUC | 0.971715 | 0.003168 |

Protocol: random shuffled `StratifiedKFold`.

Conclusion: the incidence-angle branch improved all 5-fold mean metrics compared with the image-only improved CNN. This confirms the feature is useful under random stratified validation, but it does not remove the historical leakage concern. The project should present this as a separate experiment rather than hiding it inside the default classifier.

## Grouped Cross-Validation By Incidence Angle

Commands:

```bash
python scripts/cross_validate.py --model improved_cnn --folds 5 --epochs 40 --batch-size 32 --splitter group_inc_angle
python scripts/cross_validate.py --model image_plus_angle --folds 5 --epochs 40 --batch-size 32 --splitter group_inc_angle
```

Protocol: `GroupKFold` grouped by raw `inc_angle`. Records with the same raw angle cannot appear in both train and validation for a fold. Missing or invalid angles are assigned to a raw `__missing__` group for splitting. Angle imputation still happens after splitting, using only each fold's training median.

Grouped-CV metrics:

| Model | Accuracy mean | Accuracy std | Log-loss mean | Log-loss std | ROC-AUC mean | ROC-AUC std |
|---|---:|---:|---:|---:|---:|---:|
| Improved CNN, image only | 0.890919 | 0.029486 | 0.261073 | 0.061243 | 0.956422 | 0.024566 |
| Improved CNN + angle | 0.899651 | 0.032719 | 0.249160 | 0.061798 | 0.958936 | 0.023477 |

Conclusion: the angle branch still improves the grouped means, but the improvement is much smaller than under random StratifiedKFold and variance is high. This suggests random CV was partly benefiting from shared incidence-angle structure. The honest claim is: incidence angle helps under this validation setup, but the large random-CV gain is not fully leakage-robust.

## Paired GroupKFold Delta

Source files:

```text
docs/results/improved_cnn/cv_group_inc_angle_summary.json
docs/results/image_plus_angle/cv_group_inc_angle_summary.json
```

Precondition: pairing is valid because both runs used deterministic `GroupKFold` grouped by raw `inc_angle`, with the same record order, `folds=5`, `seed=42`, and grouping rule. Per-record fold IDs were not persisted, but per-fold metrics were persisted and the protocol fields match.

Positive deltas mean the angle branch helped. For log-loss, the sign is flipped as `image_only - image_plus_angle`, because lower loss is better.

| Metric | Per-fold deltas | Mean delta | Std | 95% CI, t=2.776 |
|---|---:|---:|---:|---:|
| Accuracy | 0.009346, 0.018692, 0.003115, -0.003115, 0.015625 | 0.008732 | 0.008930 | [-0.002354, 0.019819] |
| Log-loss | 0.012582, 0.018466, 0.025938, -0.004543, 0.007122 | 0.011913 | 0.011552 | [-0.002429, 0.026255] |
| ROC-AUC | 0.002885, 0.002932, 0.010537, -0.001864, -0.001918 | 0.002514 | 0.005087 | [-0.003800, 0.008829] |

Verdicts:

- Accuracy: angle benefit is not distinguishable from fold noise under grouped CV.
- Log-loss: angle benefit is not distinguishable from fold noise under grouped CV.
- ROC-AUC: angle benefit is not distinguishable from fold noise under grouped CV.

Interpretation: the paired means are positive, but all 95% confidence intervals cross zero. With only 5 folds, statistical power is low, so the confidence intervals matter more than a p-value. The honest conclusion is that the angle branch looked useful under random CV, but under leakage-aware grouped CV its benefit is too noisy to claim confidently.

## Previous Transfer-Learning Attempt

Before this pass, the repo contained an EfficientNet-B0 based `improved_cnn.pt`. Its saved TTA metrics were:

| Metric | Value |
|---|---:|
| Accuracy | 0.866044 |
| Log-loss | 0.311583 |
| ROC-AUC | 0.954499 |

Conclusion: it did not beat the baseline on accuracy or log-loss and added confusion by bundling transfer learning, incidence angle, and TTA into one "improved" model. The checkpoint was archived before the new custom CNN checkpoint was written.
