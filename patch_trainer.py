"""Epoch-based patch training for single-process CT3D runs.

Integration: replace ``from trainer import Trainer`` in main.py with
``from patch_trainer import Trainer``. The constructor is unchanged.

Optional config:
    num_train_epochs: 100
    train_patches_per_subject: 16
    validation_start_epoch: 1
    validation_every_epochs: 1

Each epoch consumes every subject's sampled training patches (resampled next
 epoch). Random-patch CT3D training uses resize and normalization WITHOUT flips.
 With resolution [256,256,8], resized volumes have the same H/W as the patch,
 so UniformSampler varies only the depth start and takes 8 consecutive slices.
 Validation visits every subject with a deterministic spatial grid.
Reported metrics aggregate PATCH predictions, not reconstructed whole volumes;
edge patches may overlap when the volume size is not divisible by patch size.
validation_steps/validation_start_steps/save_step_freq are replaced by epoch-end
epoch-based validation and saving. If num_train_epochs is omitted, max_train_steps is rounded
UP to complete epochs, so the final update count can exceed max_train_steps.
Latent datasets consume every paired volume once per epoch. Validation starts
after validation_start_epoch and repeats every validation_every_epochs, for both
latent and decoded image metrics. latent_eval.every_n_epochs is ignored.
The last checkpoint is saved every epoch, including epochs without validation.
"""
import math
import json
import random
from copy import deepcopy
from pathlib import Path

import torch
import torchio as tio
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from tqdm.auto import tqdm

from data.build import collate_fn
from data.ct import data_transform_3d
from tools.metric import build_metric
from tools.save_model import save_model
from trainer import Trainer as BaseTrainer


def select_subjects(subjects, ids, label):
    if ids is None:
        return list(subjects)
    wanted = [str(value) for value in ids]
    if not wanted or len(set(wanted)) != len(wanted):
        raise ValueError(f"{label} must be nonempty and have no duplicate IDs")
    by_id = {str(subject["ID"]): subject for subject in subjects}
    missing = set(wanted) - by_id.keys()
    if missing:
        raise ValueError(f"{label}: missing subject IDs {sorted(missing)}")
    return [by_id[value] for value in wanted]


class FixedPatchDataset(Dataset):
    """Cache immutable CHWD pairs; sample paired spatial flips on each access."""

    def __init__(self, pairs, repeats, flip_probability=0.0, flip_axes=(0,), seed=None):
        self.pairs = pairs
        self.repeats = repeats
        self.flip_probability = float(flip_probability)
        self.flip_axes = tuple(int(axis) for axis in flip_axes)
        if not 0 <= self.flip_probability <= 1:
            raise ValueError("fixed_patch_flip_probability must be between 0 and 1")
        if (not self.flip_axes or len(set(self.flip_axes)) != len(self.flip_axes)
                or any(axis not in (0, 1, 2) for axis in self.flip_axes)):
            raise ValueError("fixed_patch_flip_axes must contain unique spatial axes from [0,1,2]")
        # Separate random stream from model time sampling and validation.
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.pairs) * self.repeats

    def __getitem__(self, index):
        pair = self.pairs[index % len(self.pairs)]
        # Spatial H,W,D axes map to tensor dimensions 1,2,3 (never channel).
        dims = [axis + 1 for axis in self.flip_axes
                if self.rng.random() < self.flip_probability]
        # Never mutate cached originals: evaluation always uses unflipped data.
        return {key: torch.flip(value, dims) if dims else value.clone()
                for key, value in pair.items()}


class Trainer(BaseTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_latent = self.cfg.data_range == "latent"
        if self.is_latent:
            self.model_range = "latent"
        if self.accelerator.num_processes != 1:
            raise ValueError("patch_trainer currently requires --num_processes 1")
        if self.cfg.dataset_name not in {"ct3d", "ct3d_latent"}:
            raise ValueError("patch_trainer supports ct3d and ct3d_latent")
        if self.cfg.use_ema:
            raise NotImplementedError("EMA is not implemented; use use_ema: false")

        train_dataset = self.train_loader.dataset
        self.valid_subjects = self.valid_loader.dataset.dataset
        self.overfit_one_patch = bool(self.cfg.get("overfit_one_patch", False))
        self.train_sampling = self.cfg.get("train_sampling", "random")
        if self.train_sampling not in {"random", "grid"}:
            raise ValueError("train_sampling must be random or grid")
        self.train_eval_patches = []
        training_subjects = train_dataset.dataset
        if not self.overfit_one_patch and not self.is_latent:
            selected_train = select_subjects(
                train_dataset.subjects, self.cfg.get("train_subject_ids"), "train_subject_ids"
            )
            selected_valid = select_subjects(
                self.valid_loader.dataset.subjects,
                self.cfg.get("valid_subject_ids"), "valid_subject_ids"
            )
            overlap = {str(x["ID"]) for x in selected_train} & {str(x["ID"]) for x in selected_valid}
            if overlap:
                raise ValueError(f"Training/validation subject IDs overlap: {sorted(overlap)}")
            transforms = data_transform_3d()
            # Rebuild from raw subjects, bypassing the original loader's RandomFlip.
            # "test" selects deterministic preprocessing, NOT the test data split.
            # Paired random crop locations are still supplied by UniformSampler.
            training_subjects = tio.SubjectsDataset(selected_train, transform=transforms["test"])
            self.valid_subjects = tio.SubjectsDataset(selected_valid, transform=transforms["test"])
            indices = [int(i) for i in self.cfg.get("train_eval_patch_indices", [])]
            if len(set(indices)) != len(indices):
                raise ValueError("train_eval_patch_indices contains duplicates")
            if indices:
                for subject in tio.SubjectsDataset(selected_train, transform=transforms["test"]):
                    grid = tio.GridSampler(subject, patch_size=tuple(self.cfg.resolution), patch_overlap=0)
                    for index in indices:
                        if not 0 <= index < len(grid):
                            raise ValueError(f"Subject {subject['ID']}: patch {index} outside 0..{len(grid)-1}")
                        self.train_eval_patches.append(grid[index])
            self.logger.info(
                f"Train IDs: {[str(x['ID']) for x in selected_train]}; "
                f"validation IDs: {[str(x['ID']) for x in selected_valid]}; "
                f"fixed train-eval patches: {len(self.train_eval_patches)}; "
                f"{self.train_sampling} crop training with resize/normalization only, no RandomFlip"
            )
        if self.overfit_one_patch:
            if self.is_latent:
                raise ValueError("overfit_one_patch currently supports image-space ct3d only")
            selections = self.cfg.get("fixed_subject_patches")
            self.multi_fixed_subjects = selections is not None
            if selections is None:
                selections = [{"subject_id": str(self.cfg.fixed_subject_id),
                               "indices": self.cfg.get("fixed_patch_indices", [self.cfg.get("fixed_patch_index", 0)])}]
            ids = [str(entry["subject_id"]) for entry in selections]
            subjects = select_subjects(train_dataset.subjects, ids, "fixed_subject_patches")
            repeats = int(self.cfg.get("fixed_patch_repeats", 100))
            if repeats < 1:
                raise ValueError("fixed_patch_repeats must be positive")
            self.valid_subjects = []
            self.fixed_patch_indices = []
            self.fixed_patch_metadata = []
            pairs = []
            debug_dir = Path(self.cfg.output_dir) / self.cfg.job_name
            debug_dir.mkdir(parents=True, exist_ok=True)
            deterministic = tio.SubjectsDataset(subjects, transform=data_transform_3d()["test"])
            for entry, subject in zip(selections, deterministic):
                subject_id = str(entry["subject_id"])
                grid = tio.GridSampler(subject, patch_size=tuple(self.cfg.resolution), patch_overlap=0)
                indices = [int(i) for i in entry["indices"]]
                if not indices or len(set(indices)) != len(indices):
                    raise ValueError(f"{subject_id}: indices must be nonempty and unique")
                if any(i < 0 or i >= len(grid) for i in indices):
                    raise ValueError(f"{subject_id}: indices must be in [0, {len(grid)-1}]")
                for patch_index in indices:
                    fixed_patch = grid[patch_index]
                    pair = {key: fixed_patch[key].data.clone() for key in ("imgs", "labels")}
                    pairs.append(pair)
                    self.valid_subjects.append(fixed_patch)
                    self.fixed_patch_indices.append(patch_index)
                    metadata = dict(subject_id=subject_id, patch_index=patch_index,
                                    location=fixed_patch[tio.LOCATION].tolist())
                    self.fixed_patch_metadata.append(metadata)
                    if self.multi_fixed_subjects:
                        folder = debug_dir / "fixed_patches" / subject_id
                        filename = f"patch-{patch_index:03d}.pt"
                    else:
                        folder = debug_dir
                        filename = "fixed_patch.pt" if len(indices) == 1 else f"fixed_patch-{patch_index:03d}.pt"
                    folder.mkdir(parents=True, exist_ok=True)
                    torch.save({**pair, **metadata}, folder / filename)
                    self.logger.info(f"Fixed training patch: {metadata}")
            (debug_dir / "fixed_patch_manifest.json").write_text(
                json.dumps(self.fixed_patch_metadata, indent=2)
            )
            patch_dataset = FixedPatchDataset(
                pairs, repeats,
                flip_probability=self.cfg.get("fixed_patch_flip_probability", 0.0),
                flip_axes=self.cfg.get("fixed_patch_flip_axes", [0]),
                seed=self.cfg.seed,
            )
            self.logger.info(
                f"Fixed-patch fitting: {len(pairs)} patches, {repeats} repeats EACH. "
                f"Paired flip probability per axis={patch_dataset.flip_probability}, "
                f"spatial axes={patch_dataset.flip_axes}. "
                "Evaluation uses the ORIGINAL unflipped training patches, not held-out data."
            )
        elif self.is_latent:
            patch_dataset = train_dataset
        elif self.train_sampling == "grid":
            # Cache preprocessed subjects, not copies of every overlapping patch.
            # This small-cohort experiment keeps the selected volumes in CPU RAM.
            overlap = tuple(self.cfg.get("train_patch_overlap", [0, 0, 4]))
            grids = []
            manifest = []
            for subject in training_subjects:
                grid = tio.GridSampler(
                    subject, patch_size=tuple(self.cfg.resolution), patch_overlap=overlap
                )
                grids.append(grid)
                manifest.append({"subject_id": str(subject["ID"]),
                                 "patch_count": len(grid),
                                 "locations": grid.locations.tolist()})
                self.logger.info(f"Training grid: subject={subject['ID']}, patches={len(grid)}")
            if not grids:
                raise ValueError("Grid training requires at least one subject")
            patch_dataset = ConcatDataset(grids)
            folder = Path(self.cfg.output_dir) / self.cfg.job_name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "train_grid_manifest.json").write_text(json.dumps(manifest, indent=2))
        else:
            samples = int(self.cfg.get("train_patches_per_subject", 16))
            if samples < 1:
                raise ValueError("train_patches_per_subject must be positive")
            patch_dataset = tio.Queue(
                training_subjects,
                max_length=16,
                samples_per_volume=samples,
                sampler=tio.UniformSampler(tuple(self.cfg.resolution)),
                num_workers=0,
                shuffle_subjects=True,
                shuffle_patches=True,
            )
        # Queue length is subjects * samples_per_volume, unlike CT3D.__len__.
        # A TorchIO Queue must be consumed by a DataLoader with zero workers.
        loader = DataLoader(
            patch_dataset,
            batch_size=self.cfg.train_batch_size,
            shuffle=self.is_latent or self.overfit_one_patch or self.train_sampling == "grid",
            num_workers=0,
            drop_last=False,
            collate_fn=collate_fn,
            pin_memory=True,
        )
        self.train_loader = self.accelerator.prepare_data_loader(loader)
        if len(self.train_loader) == 0:
            raise ValueError("Training dataset is empty")

    def train(self):
        updates_per_epoch = math.ceil(
            len(self.train_loader) / self.accelerator.gradient_accumulation_steps
        )
        epochs = self.cfg.get("num_train_epochs")
        if epochs is None:
            epochs = math.ceil(self.cfg.max_train_steps / updates_per_epoch)
        epochs = int(epochs)
        if epochs < 1:
            raise ValueError("num_train_epochs must be positive")
        validation_start = int(self.cfg.get("validation_start_epoch", 1))
        validation_every = int(self.cfg.get("validation_every_epochs", 1))
        if validation_start < 1 or validation_every < 1:
            raise ValueError("validation_start_epoch and validation_every_epochs must be >= 1")
        self.logger.info(
            f"Patch training: {len(self.train_loader.dataset)} samples/epoch, "
            f"{updates_per_epoch} updates/epoch, {epochs} epochs; "
            f"validation starts after epoch {validation_start}, every {validation_every} epochs; "
            "last checkpoint saved after every full epoch"
        )
        seed_rng = random.Random(self.cfg.seed)
        best_score = -math.inf if self.cfg.compare == "max" else math.inf
        global_step = 0
        evaluated = False
        self.optimizer.zero_grad()
        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            sample_count = 0
            progress = tqdm(self.train_loader, desc=f"Train epoch {epoch + 1}/{epochs}")
            for batch_index, batch in enumerate(progress):
                with self.accelerator.accumulate(self.model):
                    generator = None
                    if self.cfg.seed is not None:
                        generator = torch.Generator(device=self.accelerator.device)
                        generator.manual_seed(seed_rng.randrange(2**63))
                    output = self.forward(batch, generator=generator)
                    loss = self.compute_loss(output, batch["labels"])
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError(f"Non-finite training loss: {loss.item()}")
                    count = batch["imgs"].shape[0]
                    epoch_loss += loss.detach().item() * count
                    sample_count += count
                    # Accelerate divides by accumulation_steps. Correct the last
                    # incomplete accumulation group so its gradients are averaged.
                    accumulation = self.accelerator.gradient_accumulation_steps
                    remainder = len(self.train_loader) % accumulation
                    scale = (
                        accumulation / remainder
                        if remainder and batch_index >= len(self.train_loader) - remainder
                        else 1.0
                    )
                    self.accelerator.backward(loss * scale)
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                if self.accelerator.sync_gradients:
                    global_step += 1
                    logs = {
                        "step_loss": loss.item(),
                        "train_loss": epoch_loss / sample_count,
                        "lr": self.lr_scheduler.get_last_lr()[0],
                        "epoch": epoch + 1,
                    }
                    self.accelerator.log(logs, step=global_step)
                    progress.set_postfix(loss=logs["train_loss"], step=global_step)

            self._save(epoch, "last")
            current_epoch = epoch + 1
            should_evaluate = (
                current_epoch >= validation_start
                and (current_epoch - validation_start) % validation_every == 0
            )
            metrics = None
            if should_evaluate:
                metrics = self.evaluate(global_step)
                evaluated = True
                score = metrics[self.cfg.monitor]
                if self.compare(best_score, score):
                    best_score = score
                    self._save(epoch, "best")
                if self.is_latent:
                    self._evaluate_latent_images(global_step, current_epoch)
            self.logger.info(
                f"Epoch {current_epoch}: samples={sample_count}, "
                f"global_step={global_step}, validation={metrics if should_evaluate else 'skipped'}"
            )
        if evaluated:
            self.logger.info(f"Best {self.cfg.monitor}: {best_score}")
        else:
            self.logger.info("Training finished without scheduled validation; only last checkpoint saved")

    def _save(self, epoch, name):
        save_model(
            self.cfg, epoch, self.model, self.accelerator, self.optimizer,
            loss_scaler=self.lr_scheduler, epoch_name=name,
        )

    def evaluate(self, step):
        if self.train_eval_patches:
            self._evaluate_subset(step, self.train_eval_patches, "train_eval", cached=True)
        return self._evaluate_subset(step, self.valid_subjects,
                                     "overfit_patch" if self.overfit_one_patch else "val")

    def _evaluate_latent_images(self, step, epoch):
        from latent_evaluater import evaluate_latent_images

        # Give the existing evaluator an epoch-specific destination without
        # mutating training/checkpoint paths or changing its public interface.
        eval_cfg = deepcopy(self.cfg)
        eval_cfg.job_name = str(Path(self.cfg.job_name) / f"epoch-{epoch:04d}")
        results = evaluate_latent_images(
            self.accelerator.unwrap_model(self.model),
            self.valid_loader.dataset,  # CT_Latent retains IDs and normalization metadata.
            eval_cfg,
            save_images=bool(self.cfg.latent_eval.get("save_images", False)),
        )
        self.accelerator.log(
            {"epoch": epoch, **{f"val_image/{key}": value
                                for key, value in results.items()}},
            step=step,
        )
        self.logger.info(f"Epoch {epoch}: decoded CCTA metrics={results}")
        return results

    @torch.no_grad()
    def _evaluate_subset(self, step, subjects, prefix, cached=False):
        self.model.eval()
        # postprocess returns CPU tensors, so metric states must also be on CPU.
        metrics = build_metric(self.cfg, torch.device("cpu"))
        patches = 0
        patch_logs = {}
        subject_metrics = {}
        for subject_index, subject in enumerate(tqdm(
            subjects, desc=f"Evaluate {prefix}",
        )):
            if cached or self.is_latent or self.overfit_one_patch:
                subject_patches = [subject]
            else:
                subject_patches = tio.GridSampler(
                    subject,
                    patch_size=tuple(self.cfg.resolution),
                    patch_overlap=0,
                )
            loader = DataLoader(
                subject_patches,
                batch_size=self.cfg.test_batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_fn,
            )
            for batch in loader:
                output = self.forward(batch, require_grad=False, generator=None)
                prediction, target = self.postprocess(batch, output)
                metrics.update(prediction, target)
                if self.overfit_one_patch:
                    metadata = self.fixed_patch_metadata[subject_index]
                    patch_index = metadata["patch_index"]
                    subject_id = metadata["subject_id"]
                    if subject_id not in subject_metrics:
                        subject_metrics[subject_id] = build_metric(self.cfg, torch.device("cpu"))
                    subject_metrics[subject_id].update(prediction, target)
                    patch_prefix = (f"overfit_patch/{subject_id}/patch_{patch_index:03d}"
                                    if self.multi_fixed_subjects else f"overfit_patch/patch_{patch_index:03d}")
                    patch_metrics = build_metric(self.cfg, torch.device("cpu"))
                    patch_metrics.update(prediction, target)
                    scores = patch_metrics.compute()
                    patch_logs.update({f"{patch_prefix}/{key}": value
                                       for key, value in scores.items()})
                    self.logger.info(f"Fixed patch {subject_id}/{patch_index}: {scores}")
                    self._save_fixed_patch_images(batch, prediction, target, step, patch_index, subject_id)
                    destination = self._fixed_patch_image_dir(step, patch_index, subject_id)
                    (destination / "metrics.json").write_text(json.dumps({**metadata, **scores}, indent=2))
                patches += batch["imgs"].shape[0]
        for subject_id, accumulator in subject_metrics.items():
            patch_logs.update({f"overfit_subject/{subject_id}/{key}": value
                               for key, value in accumulator.compute().items()})
        results = metrics.compute()
        logged = {f"{prefix}/{key}": value for key, value in results.items()}
        if prefix == "val":
            logged.update(results)  # Preserve existing dashboard metric names.
        destination = Path(self.cfg.output_dir) / self.cfg.job_name / "evaluation_metrics"
        destination.mkdir(parents=True, exist_ok=True)
        (destination / f"{prefix}-step-{step:06d}.json").write_text(
            json.dumps({"step": step, "patch_count": patches, "metrics": results, "details": patch_logs}, indent=2)
        )
        logged.update(patch_logs)
        self.accelerator.log(logged, step=step)
        self.logger.info(f"{prefix}: {patches} patches, metrics={results}")
        self.model.train()
        return results

    def _fixed_patch_image_dir(self, step, patch_index, subject_id=None):
        destination = (Path(self.cfg.output_dir) / self.cfg.job_name
                       / "fixed_patch_visuals" / f"step-{step:06d}")
        if self.multi_fixed_subjects:
            return destination / subject_id / f"patch-{patch_index:03d}"
        if len(self.fixed_patch_indices) > 1:
            destination = destination / f"patch-{patch_index:03d}"
        return destination

    def _save_fixed_patch_images(self, batch, prediction, target, step, patch_index, subject_id=None):
        """Save every depth slice with fixed intensity/error scales across epochs."""
        from PIL import Image, ImageDraw

        destination = self._fixed_patch_image_dir(step, patch_index, subject_id)
        destination.mkdir(parents=True, exist_ok=True)
        # Dataset inputs are [0,1]; postprocess outputs follow model_range.
        ncct = batch["imgs"][0].detach().cpu().float()
        predicted = prediction[0].detach().cpu().float()
        truth = target[0].detach().cpu().float()
        if self.model_range == "m11":
            predicted = (predicted + 1) / 2
            truth = (truth + 1) / 2
        # Match image metric clipping; retain unclipped prediction for diagnosis.
        unclipped_prediction = predicted.clone()
        predicted = predicted.clamp(0, 1)
        truth = truth.clamp(0, 1)
        error = (predicted - truth).abs()
        torch.save({
            "ncct": ncct, "ccta": truth, "predicted_ccta": predicted,
            "unclipped_prediction": unclipped_prediction, "absolute_error": error,
            "layout": "CHWD", "intensity_range": "normalized [0,1], not HU",
        }, destination / "volumes.pt")
        # Fixed 0..0.2 error scale: brighter means larger normalized error.
        # Never independently min/max-normalize the four images.
        for z in range(ncct.shape[-1]):
            planes = [ncct[0, :, :, z], truth[0, :, :, z],
                      predicted[0, :, :, z], error[0, :, :, z] / 0.2]
            height, width = planes[0].shape
            canvas = Image.new("RGB", (4 * width, height + 60), "white")
            draw = ImageDraw.Draw(canvas)
            labels = ["NCCT [0,1]", "True CCTA [0,1]",
                      "Pred CCTA [0,1]", "Abs error [0,0.2]"]
            for column, (plane, label) in enumerate(zip(planes, labels)):
                pixels = (plane.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
                canvas.paste(Image.fromarray(pixels).convert("RGB"), (column * width, 40))
                draw.text((column * width + 4, 22), label, fill="black")
            draw.text((4, 4), f"Step {step}, patch {patch_index}, slice {z}; error white >= 0.2", fill="black")
            canvas.save(destination / f"slice-{z:03d}.png")
        self.logger.info(f"Fixed patch comparison images saved to {destination}")
