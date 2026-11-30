from infer_vqgan import load_vqgan

vqgan = load_vqgan(
    checkpoint_path=cfg.latent_eval.vqgan_checkpoint,
    config_path=cfg.latent_eval.vqgan_config,
    device=device,
)

vqgan.eval()
vqgan.requires_grad_(False)


@torch.inference_mode()
def evaluate_one(model, vqgan, batch, reference, device):
    # Dataset 已经把轴顺序转换成 BCHWD
    inputs = batch["imgs"].to(device)

    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        predicted = model(inputs)["predicted"]

    # BCHWD → BCDHW，匹配 VQGAN
    predicted = predicted.float().permute(0, 1, 4, 2, 3).contiguous()

    # batch_size=1
    latent_min = float(batch["latent_min"][0])
    latent_max = float(batch["latent_max"][0])

    latent_raw = (
        (predicted + 1.0) / 2.0
    ) * (latent_max - latent_min) + latent_min

    # 不对 predicted 或 latent_raw 做 clamp
    parameter = next(vqgan.post_vq_conv.parameters())
    latent_raw = latent_raw.to(
        device=parameter.device,
        dtype=parameter.dtype,
    )

    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    ):
        reconstruction = vqgan.decode(latent_raw, quantize=True)

    pred = reconstruction[0, 0].float().cpu().numpy()
    gt = reference[0, 0].float().cpu().numpy()

    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {gt.shape}")

    return {
        "psnr": peak_signal_noise_ratio(gt, pred, data_range=2.0),
        "ssim": structural_similarity(gt, pred, data_range=2.0),
    }

@torch.inference_mode()
def evaluate_one(model, vqgan, batch, reference, device):
    # Dataset 已经把轴顺序转换成 BCHWD
    inputs = batch["imgs"].to(device)

    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda",
    ):
        predicted = model(inputs)["predicted"]

    # BCHWD → BCDHW，匹配 VQGAN
    predicted = predicted.float().permute(0, 1, 4, 2, 3).contiguous()

    # batch_size=1
    latent_min = float(batch["latent_min"][0])
    latent_max = float(batch["latent_max"][0])

    latent_raw = (
        (predicted + 1.0) / 2.0
    ) * (latent_max - latent_min) + latent_min

    # 不对 predicted 或 latent_raw 做 clamp
    parameter = next(vqgan.post_vq_conv.parameters())
    latent_raw = latent_raw.to(
        device=parameter.device,
        dtype=parameter.dtype,
    )

    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    ):
        reconstruction = vqgan.decode(latent_raw, quantize=True)

    pred = reconstruction[0, 0].float().cpu().numpy()
    gt = reference[0, 0].float().cpu().numpy()

    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {gt.shape}")

    return {
        "psnr": peak_signal_noise_ratio(gt, pred, data_range=2.0),
        "ssim": structural_similarity(gt, pred, data_range=2.0),
    }