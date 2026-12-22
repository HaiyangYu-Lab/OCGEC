OCGEC usage
===========

From the repository root with the assets described in README.md::

   python -m ocgec --benign assets/clean --backdoored assets/positive --output results/example --seed 42 --train 12 --validation 12 --test 16 --pretrain 2 --epochs 3

Number files from zero. The first training block and next validation block
are benign only. Both directories supply the subsequent test block. Check
for related checkpoints across splits; identical graph inputs are rejected.
Each training or validation graph stays in memory (roughly 90 MB in float32).
Allow additional memory for the decoder, gradients, optimizer and activations.
CPU is the default. Use ``--device cuda`` only with sufficient free memory.

Mask 75 percent of nodes in expectation and keep the encoder with the lowest
benign validation reconstruction loss using fixed validation masks. Concatenate
layer means. For each soft-boundary epoch update the center and squared radius
from training embeddings using their mean and the 90th percentile of squared
distances. Flag distances at or above the benign validation 95th percentile.

``detector.pt`` holds the network, center and threshold. ``report.json``
lists validation losses, radii, calibration distances, graph fingerprints,
and test scores (benign first). Keep both files private.
