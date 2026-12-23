# OCGEC for ResNet-18

This implementation learns from benign checkpoints and flags unusual graph
embeddings. It adapts the objectives of Jiang, Yu, Li and Yi,
[OCGEC: One-class Graph Embedding Classification for DNN Backdoor Detection](https://arxiv.org/abs/2312.01585v2).
See the [authors' repository](https://github.com/jhy549/OCGEC). This standalone
rewrite follows the GBD adaptation. The maintainer authorized publication of this standalone adaptation. The cited upstream repository did not provide an explicit license when checked; no upstream license or additional licensing grant is asserted.

## Installation and example

Use Python 3.11 on Linux. Poetry installs into the active environment.

```bash
conda create -n ocgec python=3.11 -y
conda activate ocgec
python -m pip install -r requirements.list.txt
# Alternative: poetry install --no-root
python -m ocgec --help
python -m unittest discover -s tests
python -m sphinx -W -b html docs docs/_build
OMP_NUM_THREADS=4 python -m ocgec --benign assets/clean --backdoored assets/positive --output results/run
```

Supply trusted, raw `torchvision.models.resnet18(num_classes=10)` state
dictionaries with the default stem. The example uses `assets/clean/0.pth`
through `39.pth` and `assets/positive/24.pth` through `39.pth`. Use a new
output directory. No image data or graph cache is needed. The default CPU
schedule is a small validation exercise. See [results](RESULTS.md) and
`docs/index.rst` for the split rules and training settings.

## Adaptation choices

Every convolutional filter, including shortcut filters, becomes a node.
Flatten and right-pad filters with zeros to 4,608 values. Each layer feeds
every filter of the next layer in registration order. This sequential graph
omits the original residual routing. Summing each preceding layer once gives
the directed GIN neighbor term without materializing dense edge lists.
We use bias-free MLPs, fixed epsilon zero and dropout 0.2. The encoder has
widths 128 and 64; the decoder uses 128 and 4,608. The final node-wise decoder
only evaluates masked rows. The squared cosine-error exponent and SVDD nu
of 0.1 are adaptation choices. No exact paper reproduction is claimed.
