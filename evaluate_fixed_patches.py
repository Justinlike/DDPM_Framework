"""Read-only checkpoint evaluation of explicitly selected CT patch groups.
Run from repository root; see conf/evaluate_fixed_patches.example.yaml.
No optimizer, training loader, random augmentation, or W&B run is created.
"""
import argparse
import json
from pathlib import Path

import torch
import torchio as tio
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

from data.ct import data_transform_3d
from models import build_model
from tools.metric import build_metric
from tools.seeding import seed_all


def save_images(folder, source, target, prediction):
    folder.mkdir(parents=True, exist_ok=True)
    raw_prediction = prediction.cpu().float()
    prediction = raw_prediction.clamp(0, 1)
    error = (prediction - target).abs()
    torch.save(dict(ncct=source, ccta=target, predicted_ccta=prediction,
                    unclipped_prediction=raw_prediction, absolute_error=error,
                    layout="CHWD", intensity_range="normalized [0,1], not HU"),
               folder / "volumes.pt")
    for z in range(source.shape[-1]):
        planes = [source[0, :, :, z], target[0, :, :, z],
                  prediction[0, :, :, z], error[0, :, :, z] / 0.2]
        height, width = planes[0].shape
        canvas = Image.new("RGB", (4 * width, height + 35), "white")
        draw = ImageDraw.Draw(canvas)
        for column, (plane, title) in enumerate(zip(planes, [
            "NCCT [0,1]", "True CCTA [0,1]", "Pred CCTA [0,1]", "Abs error [0,0.2]"
        ])):
            pixels = (plane.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
            canvas.paste(Image.fromarray(pixels).convert("RGB"), (column * width, 35))
            draw.text((column * width + 4, 8), title, fill="black")
        canvas.save(folder / f"slice-{z:03d}.png")


@torch.inference_mode()
def run(args):
    cfg = OmegaConf.load(args.config)
    plan = OmegaConf.load(args.groups)
    if cfg.dataset_name != "ct3d" or cfg.data_range not in {"m11", "01"}:
        raise ValueError("This evaluator supports ct3d with data_range m11 or 01")
    if cfg.seed is not None:
        seed_all(cfg.seed)
    device = torch.device(args.device)
    model = build_model(cfg).to(device)
    # Only load your own trusted checkpoint files.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.eval()
    output = Path(args.output)
    # Protect earlier comparison results from accidental overwrites.
    output.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, output / "config.yaml")
    OmegaConf.save(plan, output / "groups.yaml")
    summary = {"checkpoint": str(Path(args.checkpoint).resolve()),
               "sample_steps": cfg.sample_steps, "sample_method": cfg.sample_method,
               "aggregation": "patch metrics; not reconstructed-volume or subject-average metrics",
               "groups": {}}
    for group_name, entries in plan.groups.items():
        metric = build_metric(cfg, torch.device("cpu"))
        records = []
        seen = set()
        for entry in entries:
            subject_id = str(entry.subject_id)
            base = Path(cfg.base_data_dir) / str(entry.split)
            subject = tio.Subject(
                imgs=tio.ScalarImage(base / "ncct" / f"{subject_id}.nii.gz"),
                labels=tio.ScalarImage(base / "ccta" / f"{subject_id}.nii.gz"),
            )
            subject = data_transform_3d()["test"](subject)
            grid = tio.GridSampler(subject, patch_size=tuple(cfg.resolution), patch_overlap=0)
            indices = list(range(len(grid))) if entry.indices == "all" else [int(i) for i in entry.indices]
            for index in indices:
                if not 0 <= index < len(grid):
                    raise ValueError(f"{subject_id}: index {index} outside 0..{len(grid)-1}")
                key = (str(entry.split), subject_id, index)
                if key in seen:
                    raise ValueError(f"Duplicate evaluation patch: {key}")
                seen.add(key)
                patch = grid[index]
                source = patch["imgs"].data.float()
                target = patch["labels"].data.float()
                inputs = source.unsqueeze(0).to(device)
                if cfg.data_range == "m11":
                    inputs = inputs * 2 - 1
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    predicted = model(inputs, generator=None)["predicted"].float().cpu()
                # Metric implementation expects predictions and targets in cfg.data_range.
                metric_target = target.unsqueeze(0)
                if cfg.data_range == "m11":
                    metric_target = metric_target * 2 - 1
                individual = build_metric(cfg, torch.device("cpu"))
                individual.update(predicted, metric_target)
                metric.update(predicted, metric_target)
                record = dict(split=str(entry.split), subject_id=subject_id, patch_index=index,
                              location=patch[tio.LOCATION].tolist(), **individual.compute())
                records.append(record)
                print(group_name, record, flush=True)
                image_prediction = (predicted[0] + 1) / 2 if cfg.data_range == "m11" else predicted[0]
                folder = output / group_name / str(entry.split) / subject_id / f"patch-{index:03d}"
                save_images(folder, source, target, image_prediction)
                (folder / "metrics.json").write_text(json.dumps(record, indent=2))
        if not records:
            raise ValueError(f"Empty evaluation group: {group_name}")
        summary["groups"][group_name] = dict(metrics=metric.compute(), patches=records)
        print(group_name, summary["groups"][group_name]["metrics"], flush=True)
        (output / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--groups", required=True)
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
