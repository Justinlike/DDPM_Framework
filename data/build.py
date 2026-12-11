from torch.nn.modules import ConvTranspose2d
# from .brain import Brain
from .ct import CT2D, CT3D
from .latent import CT_Latent
from .base_dataset import BaseDataset
from torch.utils.data import DataLoader
import torch
import numpy as np
from torch.utils.data import default_collate

dataset_type_dict: dict[str, type[BaseDataset]] = {
    "ct": CT2D,
    "ct3d": CT3D,
    "ct3d_latent": CT_Latent,
}

def build_loader(cfg):
    use_queue = cfg.dataset_name in {"ct3d", "ct"}
    dataset_kwargs = {}
    if use_queue:
        dataset_kwargs = {
            "train_patches_per_subject": int(
                cfg.get("train_patches_per_subject", cfg.get("samples_per_volume", 16))
            ),
            "train_queue_length": int(cfg.get("train_queue_length", 64)),
        }

    train_dataset, valid_dataset, test_dataset = build_dataset(
        base_data_dir=cfg.base_data_dir,
        dataset_type=cfg.dataset_name,
        resolution=cfg.resolution,
        seed=cfg.seed,
        **dataset_kwargs,
    )

    def make_loader(dataset, batch_size, training, pin_memory):
        # CT2D/CT3D 从 Queue 取 patch；Latent 按 index 读取完整病例。
        is_queue = hasattr(dataset, "queue_set")
        workers = 0 if is_queue else int(cfg.get("num_workers", 0))
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=training and not is_queue,
            num_workers=workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            drop_last=False,
            persistent_workers=workers > 0,
        )

    train_loader = make_loader(train_dataset, cfg.train_batch_size, True, True)
    valid_loader = make_loader(valid_dataset, cfg.test_batch_size, False, True)
    test_loader = make_loader(test_dataset, cfg.test_batch_size, False, False)
    return (
        train_dataset, train_loader,
        valid_dataset, valid_loader,
        test_dataset, test_loader,
    )

def build_dataset(
    base_data_dir,
    dataset_type,
    resolution,
    seed=42,
    train_patches_per_subject=16,
    train_queue_length=64,
):
    data_type = dataset_type_dict[dataset_type]
    common = dict(
        dataset_dir=base_data_dir,
        resolution=resolution,
        seed=seed,
        num_workers=0,  # CT Queue 内部 worker；Latent 接受但不使用此参数
    )
    train_kwargs = {}
    if dataset_type in {"ct", "ct3d"}:
        if train_patches_per_subject < 1 or train_queue_length < 1:
            raise ValueError("patch 数和 Queue 长度必须为正数")
        train_kwargs = {
            "samples_per_volume": train_patches_per_subject,
            "queue_length": train_queue_length,
        }

    train_dataset = data_type(**common, split="train", **train_kwargs)
    # 保留原有 split：训练期间评估与最终测试均读取 test。
    valid_dataset = data_type(**common, split="test")
    test_dataset = data_type(**common, split="test")
    return train_dataset, valid_dataset, test_dataset

def collate_fn(examples):
    imgs = torch.stack(
        [_to_tensor(example["imgs"]) for example in examples], dim=0
    ).to(memory_format=torch.contiguous_format).float()
    labels = torch.stack(
        [_to_tensor(example["labels"]) for example in examples], dim=0
    ).to(memory_format=torch.contiguous_format).float()
    batch = {"imgs": imgs, "labels": labels}

    if all("ID" in example for example in examples):
        batch["ID"] = [str(example["ID"]) for example in examples]

    for key in ("affine", "target_affine", "latent_min", "latent_max"):
        if all(key in example for example in examples):
            batch[key] = default_collate([example[key] for example in examples])
    return batch

# def build_loader(cfg):
#     train_dataset, vaild_dataset, test_dataset = build_dataset(
#         base_data_dir=cfg.base_data_dir, 
#         dataset_type=cfg.dataset_name,
#         resolution=cfg.resolution,
#         seed=cfg.seed,
#     )

#     train_dataloader = DataLoader(
#         train_dataset,
#         cfg.train_batch_size,
#         shuffle=True, 
#         num_workers=cfg.num_workers,
#         collate_fn=collate_fn,
#         pin_memory=True,
#         drop_last=True,
#         persistent_workers=True
#     )
#     valid_dataloader = DataLoader(
#         vaild_dataset,
#         cfg.test_batch_size,
#         shuffle=False,
#         num_workers=cfg.num_workers,
#         collate_fn=collate_fn,
#         pin_memory=True,
#         persistent_workers=True
#     )
#     test_dataloader = DataLoader(
#         test_dataset,
#         cfg.test_batch_size,
#         shuffle=False,
#         num_workers=cfg.num_workers,
#         collate_fn=collate_fn,
#         pin_memory=False,
#         persistent_workers=True
#     )
#     return train_dataset, train_dataloader, vaild_dataset, valid_dataloader, test_dataset, test_dataloader

# def collate_fn(examples):
#     pixel_values = torch.stack([_to_tensor(example["imgs"]) for example in examples], dim=0)
#     pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()

#     mask_values = torch.stack([_to_tensor(example["labels"]) for example in examples], dim=0)
#     mask_values = mask_values.to(memory_format=torch.contiguous_format).float()

#     return {"imgs": pixel_values, "labels": mask_values}

def _to_tensor(x):
    # TorchIO 的 ScalarImage / LabelMap 转底层 torch.Tensor，其他类型原样返回
    if hasattr(x, "data") and not isinstance(x, torch.Tensor):
        return x.data
    return x

# def build_dataset(
#         base_data_dir: str,
#         dataset_type: str,
#         resolution: int = 256,
#         seed: int = 42,
#         **kwargs
# ):
#     data_type = dataset_type_dict[dataset_type]
#     dataset_dir = base_data_dir
#     return (
#         data_type(dataset_dir=dataset_dir, split="train", resolution=resolution, seed=seed, num_workers=0, **kwargs),
#         data_type(dataset_dir=dataset_dir, split="test", resolution=resolution, seed=seed, num_workers=0, **kwargs),
#         data_type(dataset_dir=dataset_dir, split="test", resolution=resolution, seed=seed, num_workers=0, **kwargs)
#     )