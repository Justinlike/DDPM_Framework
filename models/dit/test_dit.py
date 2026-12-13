"""From DDPM_Framework run python -m unittest models.dit.test_dit."""

import unittest

import torch

from models.dit import DiT
from models.jct import JCT


class TestDiT(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_patch_order(self):
        # Use distinct values on every axis so a swapped H/W/D or channel fails.
        model = DiT(2, (2, 3, 2), dim=24, num_heads=4, num_layers=1)
        x = torch.arange(2 * 4 * 9 * 8).reshape(1, 2, 4, 9, 8).float()
        with torch.no_grad():
            proj = model.x_embedder.proj
            # Conv kernels index [channel, h, w, d], output patches put channel last.
            weights = torch.eye(24).reshape(24, 2, 3, 2, 2).movedim(-1, 1)
            proj.weight.copy_(weights)
            tokens, grid = model.x_embedder(x)
            self.assertEqual(tuple(grid), (2, 3, 4))
            torch.testing.assert_close(model.unpatchify(tokens, grid), x)

    def test_jct_training_and_sampling(self):
        net = DiT(2, (3, 2, 2), dim=32, num_heads=4, num_layers=3,
                  skip=True, use_checkpoint=True)
        model = JCT(None, net, num_timesteps=2, clip_out=False)
        x = torch.randn(2, 2, 7, 6, 5)
        target = torch.randn_like(x)
        torch.testing.assert_close(net(x, 0.5), torch.zeros_like(x))

        # The head, adaLN gates and attention receive gradients in successive steps.
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            loss = model(x, target)["loss"]
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            optimizer.step()
        for param in (net.x_embedder.proj.weight, net.time_mlp[0].weight,
                      net.blocks[0].attn.qkv.weight, net.blocks[-1].skip_linear.weight):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.norm().item(), 0)

        model.eval()
        with torch.no_grad():
            self.assertFalse(torch.equal(net(x, 0.1), net(x, 0.9)))
            for method in ("heun", "euler"):
                model.method = method
                pred = model(x)["predicted"]
                self.assertEqual(pred.shape, x.shape)
                self.assertTrue(torch.isfinite(pred).all())
                self.assertFalse(torch.equal(pred, x))

    def test_image_conditioning_and_padding(self):
        model = DiT(1, (3, 4), num_classes=3, dim=24, num_heads=3,
                    num_layers=2, out_channels=2)
        x = torch.randn(1, 1, 8, 9).expand(2, -1, -1, -1)
        with torch.no_grad():
            # Open the zero-initialized readout to expose the class signal.
            model.final_layer.linear.weight.normal_()
            model.final_layer.adaLN_modulation[-1].weight.normal_()
            out = model(x, torch.tensor([0.2, 0.2]), torch.tensor([0, 2]))
        self.assertEqual(tuple(out.shape), (2, 2, 8, 9))
        self.assertFalse(torch.equal(out[0], out[1]))

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "num_heads"):
            DiT(2, 2, dim=32, num_heads=3)
        with self.assertRaisesRegex(ValueError, "patch_size"):
            DiT(2, (2, 0, 2))
        model = DiT(2, 2, dim=16, num_heads=2, num_layers=1)
        with self.assertRaisesRegex(ValueError, "channels"):
            model(torch.randn(2, 1, 4, 4, 4), 0.5)
        with self.assertRaisesRegex(ValueError, "timestep"):
            model(torch.randn(2, 2, 4, 4, 4), torch.rand(3))
