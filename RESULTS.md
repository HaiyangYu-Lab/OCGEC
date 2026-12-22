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
