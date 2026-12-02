import unittest

import torch

from models.unet.wunet import WavUNetModel


@unittest.skipUnless(
    torch.cuda.is_available(),
    "DWT_IDWT matrix buffers are created on CUDA when CUDA is available",
)
class TestWUNetLayout(unittest.TestCase):
    def test_wunet_accepts_hwd_and_returns_hwd(self):
        device = torch.device("cuda")
        model = WavUNetModel(
            image_size=32,
            in_channels=1,
            model_channels=8,
            out_channels=1,
            num_res_blocks=1,
            attention_resolutions=[],
            dropout=0.0,
            channel_mult=[1, 2],
            dims=3,
            num_groups=4,
            bottleneck_attention=False,
            resample_2d=True,
            resblock_updown=True,
            use_freq=True,
            use_conv=False,
        ).to(device).eval()

        # JCT/CT3D layout: [B, C, H, W, D].
        x = torch.randn(1, 1, 32, 32, 8, device=device)
        timesteps = torch.tensor([0.5], device=device)

        with torch.no_grad():
            out = model(x, timesteps)

        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
