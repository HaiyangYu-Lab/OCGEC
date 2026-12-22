"""One-class graph embedding classification for ResNet-18 checkpoints."""
import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


def aggregate(x, widths):
    """GIN self term plus all incoming filters from the preceding layer."""
    layers = x.split(widths)
    return torch.cat([layers[0]] + [b + a.sum(0) for a, b in zip(layers, layers[1:])])


def mlp(a, b):
    return nn.Sequential(nn.Linear(a, b, bias=False), nn.ReLU(), nn.Linear(b, b, bias=False))


class GraphModel(nn.Module):
    def __init__(self, dim, widths):
        super().__init__()
        self.widths = widths
        self.encoder = nn.ModuleList([mlp(dim, 128), mlp(128, 64)])
        self.decoder = nn.ModuleList([mlp(64, 128), mlp(128, dim)])

    def hidden(self, layer, x):
        return F.dropout(layer(aggregate(x, self.widths)).relu(), .2, self.training)

    def encode(self, x):
        for layer in self.encoder:
            x = self.hidden(layer, x)
        return x

    def forward(self, x):
        return torch.cat([part.mean(0) for part in self.encode(x).split(self.widths)])

    def reconstruct(self, x, mask):
        z = self.encode(x.masked_fill(mask[:, None], 0))
        z = self.hidden(self.decoder[0], z)
        # Final node-wise MLP need only run on scored nodes.
        pred = self.decoder[1](aggregate(z, self.widths)[mask])
        similarity = (F.normalize(pred) * F.normalize(x[mask])).sum(1)
        return (1 - similarity).clamp_min(0).square().mean()


def features(path, schema, seen):
    state = torch.load(path, weights_only=True, map_location='cpu')
    if state.keys() != schema.keys() or any(state[k].shape != v.shape for k, v in schema.items()):
        raise ValueError('Expected a raw torchvision ResNet-18 CIFAR-10 state dictionary')
    filters = [state[k].float().flatten(1) for k, v in schema.items() if v.ndim == 4]
    dim = max(w.size(1) for w in filters)
    x = torch.cat([F.pad(w, (0, dim-w.size(1))) for w in filters])
    if not torch.isfinite(x).all():
        raise ValueError('Non-finite graph')
    digest = hashlib.sha256(x.numpy()).hexdigest()
    if digest in seen:
        raise ValueError('Duplicate graph')
    seen.append(digest)
    return x


@torch.no_grad()
def embed(model, graphs):
    model.eval()
    return torch.stack([model(x) for x in graphs])


def update(opt, loss):
    if not torch.isfinite(loss):
        raise ValueError('Non-finite objective')
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def fit(model, train, val, args):
    rng = torch.Generator().manual_seed(args.seed)
    masks = [torch.rand(len(x), generator=rng).to(args.device) < .75 for x in val]
    opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0005)
    history = []
    for step in range(args.pretrain):
        model.train()
        for x in random.sample(train, len(train)):
            update(opt, model.reconstruct(x, torch.rand(len(x), device=args.device) < .75))
        model.eval()
        with torch.no_grad():
            error = float(np.mean([model.reconstruct(x, m).item() for x, m in zip(val, masks)]))
        if not np.isfinite(error):
            raise ValueError('Non-finite validation loss')
        if not history or error < min(history):
            best = copy.deepcopy(model.state_dict())
        history.append(error)
        print('pretraining', step+1, error, flush=True)
    model.load_state_dict(best)
    del opt, best
    center = embed(model, train).mean(0)
    radii = [0.]
    opt = torch.optim.Adam(model.encoder.parameters(), lr=.001, weight_decay=.0005)
    for step in range(args.epochs):
        model.train()
        for x in random.sample(train, len(train)):
            distance = (model(x) - center).square().sum()
            update(opt, radii[-1] + (distance-radii[-1]).clamp_min(0)/.1)
        z = embed(model, train)
        center = z.mean(0)
        radii.append(float(torch.quantile((z-center).square().sum(1), .9)))
        print('one-class', step+1, radii[-1], flush=True)
    return center, history, radii


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('benign', 'backdoored', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    for key, default in [('train',12),('validation',12),('test',16),('pretrain',2),('epochs',3),('seed',42)]:
        p.add_argument('--'+key, type=int, default=default)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args = p.parse_args(argv)
    if min(args.train, args.validation, args.test, args.pretrain, args.epochs) < 1:
        p.error('Positive counts required')
    return args


def main():
    args = parse()
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.device('meta'):
        schema = resnet18(num_classes=10).state_dict()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    seen = []

    def load(folder, start, count):
        for i in range(start, start+count):
            yield features(folder/f'{i}.pth', schema, seen).to(args.device)

    train = list(load(args.benign, 0, args.train))
    val = list(load(args.benign, args.train, args.validation))
    widths = [v.size(0) for v in schema.values() if v.ndim == 4]
    model = GraphModel(train[0].size(1), widths).to(args.device)
    center, losses, radii = fit(model, train, val, args)
    calibration = (embed(model,val)-center).square().sum(1).tolist()
    threshold = float(np.quantile(calibration, .95))
    torch.save(dict(model=model.state_dict(), center=center, threshold=threshold), args.output/'detector.pt')
    del train, val
    scores = []
    for folder in (args.benign, args.backdoored):
        graphs = load(folder, args.train+args.validation, args.test)
        scores.extend((embed(model,graphs)-center).square().sum(1).tolist())
    labels = [0]*args.test + [1]*args.test
    flags = np.asarray(scores) >= threshold
    metrics = dict(auc=float(roc_auc_score(labels,scores)), f1=float(f1_score(labels,flags)),
                   tpr=float(flags[args.test:].mean()), fpr=float(flags[:args.test].mean()))
    report = dict(seed=args.seed, train=args.train, validation=calibration, losses=losses,
                  radii_squared=radii, threshold=threshold, scores=scores, metrics=metrics, hashes=seen)
    (args.output/'report.json').write_text(json.dumps(report, allow_nan=False))
    print(metrics)


if __name__ == '__main__':
    main()
