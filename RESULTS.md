# Reduced CPU evaluation

From the repository root with the checkpoint layout in the README:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m ocgec --benign assets/clean \
  --backdoored assets/badnet --output results/badnet --train 12 --validation 12 \
  --test 16 --pretrain 2 --epochs 3 --seed 42
```

This CIFAR-10 ResNet-18 run uses twelve benign training graphs, twelve other
benign graphs for reconstruction selection and threshold calibration, and
sixteen benign plus sixteen BadNets-labeled test graphs. Higher squared
distances indicate anomalies. The cutoff is the validation 95th percentile
with linear interpolation. Chance AUROC is 0.5. Each test false positive
changes observed FPR by 6.25 percentage points.

**Weak separation; poor detection at the calibrated threshold.** The second
pretraining epoch had the lower validation loss (0.9535 versus 0.9684).
Held-out AUROC was 0.6055. At a cutoff of 58,203,680.8 the detector flagged
one of 16 positives and zero of 16 negatives (TPR 0.0625, FPR 0, F1 0.1176).
It missed 15 positives. This small result does not establish reliable detection.

The two reconstruction and three one-class epochs are a reduced schedule.
Only one seed and one attack family were evaluated. Ordered checkpoint IDs
may share training history. Labels indicate training provenance; trigger
success was not measured. The exact numbers require private weights.

## Follow-up: benign training budget

On an identical held-out set of 80 benign and 80 BadNets checkpoints, compare the
same graph features and objectives with frozen training budgets. All three arms
use the same 80 benign models to compare their 95th-percentile cutoffs; the larger
training arms use those models also for reconstruction selection. No test tuning.

| Benign train / validation | Reconstruction / SVDD epochs | Model AUROC | TP / 80 | FP / 80 |
|---|---|---:|---:|---:|
| 12 / 12 | 2 / 3 | .4467 | 2 | 6 |
| 240 / 80 | 2 / 3 | .7909 | 14 | 4 |
| 240 / 80 | 50 / 10 | .7330 | 22 | 4 |

Expanding the benign pool improved ranking substantially. The longer schedule
increased recall at comparable observed FPR, but ranking declined relative to the
short expanded-pool schedule. Even the longer schedule missed 58 positives.
The real-graph comparison against the GBD adaptation agreed in relative distance
within 5.50e-7. The author model and its pretrained 128-feature input were unavailable.
The CLI exposes `--train`, `--validation`, `--test`, `--pretrain` and `--epochs`.
For example, `--train 240 --validation 80 --test 80 --pretrain 2 --epochs 3`
uses the expanded schedule with numbered, nonoverlapping blocks as documented.
The follow-up used private fixed partitions and streamed graphs from host memory;
the standard CLI holds graph arrays in memory, so a large pool requires sufficient
RAM. Exact results require the private checkpoints and partitioned harness.
Validation rows also informed reconstruction selection; ancestry is unknown and
33 positive IDs overlap numeric benign IDs. Numeric equality does not prove shared
ancestry. This is a partial effect for the GBD adaptation, not author-model parity.
