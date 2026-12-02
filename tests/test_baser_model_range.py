import unittest

import torch
from omegaconf import OmegaConf

from baser import Baser


def _make_baser(data_range):
    cfg = OmegaConf.create({} if data_range is None else {"data_range": data_range})
    return Baser(cfg, torch.nn.Identity(), None)


class TestBaserModelRange(unittest.TestCase):
    def test_model_range_comes_from_data_range(self):
        for data_range in ("m11", "01", "latent"):
            with self.subTest(data_range=data_range):
                self.assertEqual(_make_baser(data_range).model_range, data_range)

    def test_model_range_defaults_to_m11(self):
        self.assertEqual(_make_baser(None).model_range, "m11")

    def test_explicit_model_range_overrides_config(self):
        cfg = OmegaConf.create({"data_range": "m11"})
        baser = Baser(cfg, torch.nn.Identity(), None, model_range="latent")
        self.assertEqual(baser.model_range, "latent")

    def test_invalid_model_range_is_rejected(self):
        cfg = OmegaConf.create({"data_range": "bad"})
        with self.assertRaisesRegex(ValueError, "Unsupported model_range"):
            Baser(cfg, torch.nn.Identity(), None)


if __name__ == "__main__":
    unittest.main()
