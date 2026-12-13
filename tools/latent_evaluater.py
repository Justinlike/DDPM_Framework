"""Whole-volume latent evaluation against ID-matched, preprocessed real CCTA.

No latent clipping; image metrics convert [-1, 1] to [0, 1] (data_range=1).
The dataset must contain whole-volume latents, not unlocated random patches.
"""
import csv
from pathlib import Path

import numpy as np
import torch
import torchio as tio
from torch.utils.data import DataLoader, Subset

from tools.metric import AllMetrics

from data.vqgan_dataset import data_transform_3d_m11

_VQGAN_CACHE = {}

def _load_vqgan_for_eval(options, device):
    """Load a decode-only VQGAN, optionally reusing a cached core model."""
    from infer_vqgan import load_vqgan

    build_aux = bool(options.get("vqgan_build_aux", False))
    part = str(options.get("vqgan_part", "decode"))
    if part not in {"decode", "both"}:
        raise ValueError(
            f"latent_eval.vqgan_part={part!r} is invalid; "
            "latent evaluation needs decode or both"
        )
    cache = bool(options.get("cache_vqgan", True))
    key = (
        str(options.vqgan_checkpoint),
        str(device),
        str(options.get("vqgan_config")),
        build_aux,
        part,
    )
    if cache and key in _VQGAN_CACHE:
        return _VQGAN_CACHE[key], True

    vqgan = load_vqgan(
        options.vqgan_checkpoint,
        device=device,
        config_path=options.get("vqgan_config"),
        build_aux=build_aux,
        part=part,
    )
    if cache:
        _VQGAN_CACHE[key] = vqgan
    return vqgan, cache


@torch.inference_mode()
def evaluate_one(
    model,
    vqgan,
    batch,
    reference,
    device,
    mixed_precision="bf16",
    decode_precision="fp16",
):
    """Evaluate one BCHWD latent; return metrics and decoded BCDHW CPU image."""
    device = torch.device(device)
    parameter = next(model.parameters())
    
    inputs = batch["imgs"].to(device=device, dtype=parameter.dtype)
    dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
    # 这个model指什么？
    with torch.autocast(device.type, dtype=dtype,
                        enabled=device.type == "cuda" and mixed_precision in {"fp16", "bf16"}):
        predicted = model(inputs)["predicted"]

    # latent metrics
    latent_metric = AllMetrics(["mse"], "latent", torch.device("cpu"))
    latent_metric.update(predicted.detach().float().cpu(), batch["labels"].float().cpu())

    # latent 反归一化
    predicted = predicted.float().permute(0, 1, 4, 2, 3).contiguous()
    latent_min = float(batch["latent_min"][0])
    latent_max = float(batch["latent_max"][0])
    if latent_max <= latent_min:
        raise ValueError("Invalid latent normalization range")
    latent = (predicted + 1.0) / 2.0 * (latent_max - latent_min) + latent_min

    parameter = next(vqgan.post_vq_conv.parameters())
    latent = latent.to(device=parameter.device, dtype=parameter.dtype)

    decode_precision = str(decode_precision).lower()
    if decode_precision not in {"fp16", "bf16", "fp32", "no"}:
        raise ValueError(
            f"Unsupported decode_precision={decode_precision!r}; "
            "expected fp16, bf16, fp32, or no"
        )
    decode_dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }.get(decode_precision)

    # decode latent to image; VQGAN expects BCHWD, returns BCDHW
    with torch.autocast(
        parameter.device.type,
        dtype=decode_dtype or torch.float16,
        enabled=parameter.device.type == "cuda" and decode_dtype is not None,
    ):
        reconstruction = vqgan.decode(latent, quantize=True)
    reconstruction = reconstruction.cpu().float()
    if reconstruction.shape != reference.shape:
        raise ValueError(
            f"Decoded/reference shape mismatch: {reconstruction.shape} vs {reference.shape}. "
            "Use whole-volume latents and the same preprocessing as latent export."
        )

    # image metrics
    image_metric = AllMetrics(["mse", "psnr", "ssim"], "m11", torch.device("cpu"))
    image_metric.update(reconstruction, reference)
    latent_metrics = latent_metric.compute()
    image_metrics = image_metric.compute()
    return {
        "latent_mse": float(latent_metrics["mse"]),
        "image_mse": float(image_metrics["mse"]),
        "image_psnr": float(image_metrics["psnr"]),
        "image_ssim": float(image_metrics["ssim"]),
        # 可以尝试添加标准差
        # "image_psnr_std": float(image_metrics["psnr_std"]),
    }, reconstruction


@torch.inference_mode()
def evaluate_latent_images(model, dataset, cfg, save_images=False, epoch=None):
    """Load VQGAN once per evaluation; preserve the caller's model mode.

    Appends one row per (epoch, subject) to a single
    output_dir/job_name/latent_eval/per_subject.csv.
    max_subjects=null evaluates the full dataset; otherwise uses sorted IDs.
    """
    options = cfg.latent_eval
    device = next(model.parameters()).device
    vqgan_device = torch.device(options.get("vqgan_device") or device)
    indices = sorted(range(len(dataset)), key=lambda i: str(dataset.base_filenames[i]))
    limit = options.get("max_subjects")
    if limit is not None:
        if int(limit) <= 0:
            raise ValueError("latent_eval.max_subjects must be positive or null")
        indices = indices[:int(limit)]
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=0)
    vqgan, cached = _load_vqgan_for_eval(options, vqgan_device)
    transform = data_transform_3d_m11()["test"]
    image_dir = Path(options.image_root) / options.get("split", "test") / "ccta"
    output_dir = Path(cfg.output_dir) / cfg.job_name / "latent_eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    was_training = model.training
    model.eval()
    try:
        for batch in loader:
            subject_id = str(batch["ID"][0])
            image = transform(tio.ScalarImage(image_dir / f"{subject_id}.nii.gz"))
            # A random crop can have the same shape but a different physical grid.
            if not np.allclose(image.affine, batch["target_affine"][0].numpy(),
                               rtol=1e-5, atol=1e-4):
                raise ValueError(f"{subject_id}: CCTA grid differs from exported latent metadata; "
                                 "check cropping, flips and preprocessing")
            reference = image.data.permute(0, 3, 1, 2).unsqueeze(0).float()
            metrics, reconstruction = evaluate_one(
                model, vqgan, batch, reference, device,
                cfg.get("mixed_precision", "no"),
                options.get("decode_precision", "fp16"),
            )
            records.append({
                "epoch": epoch if epoch is not None else "unknown",
                "subject_id": subject_id,
                **metrics,
            })
            print(f"{subject_id}: {metrics}", flush=True)
            if save_images:
                tio.ScalarImage(tensor=reconstruction[0].permute(0, 2, 3, 1).contiguous(),
                                affine=image.affine).save(output_dir / f"{subject_id}.nii.gz")
    finally:
        model.train(was_training)
        if not cached:
            del vqgan
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if not records:
        raise ValueError("No latent evaluation subjects")
    # W&B/epoch_trainer only needs one value per metric.
    # Per-subject dispersion stays in per_subject.csv if needed.
    summary = {}
    for name in ("latent_mse", "image_mse", "image_psnr", "image_ssim"):
        values = [record[name] for record in records]
        summary[name] = float(np.mean(values))

    # One append-only file for the whole run: epoch, subject_id, metrics.
    csv_path = output_dir / "per_subject.csv"
    fieldnames = [
        "epoch", "subject_id",
        "latent_mse", "image_mse", "image_psnr", "image_ssim",
    ]
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    if not write_header:
        with csv_path.open("r", newline="") as handle:
            existing_header = next(csv.reader(handle), None)
        if existing_header != fieldnames:
            legacy_path = output_dir / "per_subject_legacy.csv"
            if legacy_path.exists():
                legacy_path = output_dir / f"per_subject_legacy_{epoch}.csv"
            csv_path.replace(legacy_path)
            write_header = True

    with csv_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(records)

    print("Latent evaluation results (subject mean):", summary)
    return summary
