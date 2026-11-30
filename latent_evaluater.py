"""Whole-volume latent evaluation against ID-matched, preprocessed real CCTA.

No latent clipping; image metrics use [-1, 1] (data_range=2).
The dataset must contain whole-volume latents, not unlocated random patches.
"""
import csv
from pathlib import Path

import numpy as np
import torch
import torchio as tio
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader, Subset

from data.vqgan_dataset import data_transform_3d_m11


@torch.inference_mode()
def evaluate_one(model, vqgan, batch, reference, device, mixed_precision="bf16"):
    """Evaluate one BCHWD latent; return metrics and decoded BCDHW CPU image."""
    device = torch.device(device)
    parameter = next(model.parameters())
    inputs = batch["imgs"].to(device=device, dtype=parameter.dtype)
    dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
    with torch.autocast(device.type, dtype=dtype,
                        enabled=device.type == "cuda" and mixed_precision in {"fp16", "bf16"}):
        predicted = model(inputs)["predicted"]
    predicted = predicted.float().permute(0, 1, 4, 2, 3).contiguous()
    latent_min = float(batch["latent_min"][0])
    latent_max = float(batch["latent_max"][0])
    if latent_max <= latent_min:
        raise ValueError("Invalid latent normalization range")
    latent = (predicted + 1.0) / 2.0 * (latent_max - latent_min) + latent_min
    parameter = next(vqgan.post_vq_conv.parameters())
    latent = latent.to(device=parameter.device, dtype=parameter.dtype)
    with torch.autocast(parameter.device.type, dtype=torch.float16,
                        enabled=parameter.device.type == "cuda"):
        reconstruction = vqgan.decode(latent, quantize=True)
    reconstruction = reconstruction.cpu().float()
    if reconstruction.shape != reference.shape:
        raise ValueError(
            f"Decoded/reference shape mismatch: {reconstruction.shape} vs {reference.shape}. "
            "Use whole-volume latents and the same preprocessing as latent export."
        )
    pred = reconstruction[0, 0].numpy()
    gt = reference[0, 0].cpu().float().numpy()
    return {
        "psnr": float(peak_signal_noise_ratio(gt, pred, data_range=2.0)),
        "ssim": float(structural_similarity(gt, pred, data_range=2.0)),
    }, reconstruction


@torch.inference_mode()
def evaluate_latent_images(model, dataset, cfg, save_images=False):
    """Load VQGAN once per evaluation; preserve the caller's model mode.

    Writes per_subject.csv and summary.csv under output_dir/job_name/latent_eval.
    max_subjects=null evaluates the full dataset; otherwise uses sorted IDs.
    """
    from infer_vqgan import load_vqgan

    options = cfg.latent_eval
    device = next(model.parameters()).device
    indices = sorted(range(len(dataset)), key=lambda i: str(dataset.base_filenames[i]))
    limit = options.get("max_subjects")
    if limit is not None:
        if int(limit) <= 0:
            raise ValueError("latent_eval.max_subjects must be positive or null")
        indices = indices[:int(limit)]
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, num_workers=0)
    vqgan = load_vqgan(options.vqgan_checkpoint, device=device,
                       config_path=options.get("vqgan_config"))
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
                model, vqgan, batch, reference, device, cfg.get("mixed_precision", "no")
            )
            records.append({"ID": subject_id, **metrics})
            print(f"{subject_id}: {metrics}", flush=True)
            if save_images:
                tio.ScalarImage(tensor=reconstruction[0].permute(0, 2, 3, 1).contiguous(),
                                affine=image.affine).save(output_dir / f"{subject_id}.nii.gz")
    finally:
        model.train(was_training)
    if not records:
        raise ValueError("No latent evaluation subjects")
    summary = {"num_subjects": len(records), "data_range": 2.0}
    for name in ("psnr", "ssim"):
        values = [record[name] for record in records]
        summary[name] = float(np.mean(values))
        summary[f"{name}_std"] = float(np.std(values))
    for filename, rows in (("per_subject.csv", records), ("summary.csv", [summary])):
        with (output_dir / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Latent image test results (subject mean, population std):", summary)
    return summary
