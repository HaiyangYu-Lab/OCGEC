import unittest

import torch
from ocgec import GraphModel, aggregate, parse


class TestGraph(unittest.TestCase):
    def test_directed_sum_and_gradient(self):
        adj = torch.eye(6)
        adj[2:5,:2] = 1
        adj[5:,2:5] = 1
        x = torch.randn(6,4,requires_grad=True)
        expected = adj @ x
        actual = aggregate(x, [2,3,1])
        torch.testing.assert_close(actual, expected)
        grad = lambda y: torch.autograd.grad(y.square().sum(), x)[0]
        torch.testing.assert_close(grad(actual), grad(expected))

    def test_masked_decoder(self):
        torch.manual_seed(42)
        x = torch.randn(6, 8)
        mask = torch.tensor([True,False]*3)
        net = GraphModel(8,[2,3,1]).eval()
        self.assertEqual(net(x).shape, (192,))
        loss = net.reconstruct(x,mask)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(net.encoder[0][0].weight.grad.abs().sum().item(),0)

    def test_config(self):
        args = parse('--benign a --backdoored b --output c --epochs 7'.split())
        self.assertEqual((args.seed,args.epochs), (42,7))
