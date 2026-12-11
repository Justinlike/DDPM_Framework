import json
from pathlib import Path

import torch
import torchio as tio
from torch.utils.data import DataLoader
from tqdm import tqdm

from tools import build_metric

@torch.no_grad()
def evaluate_full_volumes(evaluator, subjects, cfg, report_name):
    if cfg.dataset_name != "ct3d" or cfg.task != "all":
        raise ValueError("整图评估要求 dataset_name=ct3d, task=all")
    if cfg.data_range != "m11" or evaluator.model_range != "m11":
        raise ValueError("本实现要求模型输入输出范围为 m11")
    if not set(cfg.metrics).issubset({"mse", "psnr", "ssim"}):
        raise ValueError("本整图报告仅支持 mse、psnr、ssim")
    if not cfg.metrics:
        raise ValueError("metrics 不能为空")

    patch_size = tuple(int(x) for x in cfg.resolution)
    overlap = tuple(int(x) for x in cfg.eval_patch_overlap)
    if len(patch_size) != 3 or len(overlap) != 3:
        raise ValueError("patch_size 和 overlap 必须包含三个维度")
    if any(p <= 0 or o < 0 or o > p or o % 2 for p, o in zip(patch_size, overlap)):
        raise ValueError("重叠量须为非负偶数且小于对应 patch 尺寸")

    was_training = evaluator.model.training
    evaluator.model.eval()
    records = []
    try:
        for index in tqdm(range(len(subjects)), desc=report_name):
            subject = subjects[index]
            subject_id = str(subject["ID"])
            shape = tuple(subject["imgs"].spatial_shape)
            if tuple(subject["labels"].spatial_shape) != shape:
                raise ValueError(f"{subject_id}: 输入与标签空间尺寸不一致")

            # 整幅标签保留在原始预处理尺寸，评估不包含补齐区域。
            target = subject["labels"].data.detach().float().cpu().unsqueeze(0)
            target = target * 2.0 - 1.0

            # 个别病例小于 patch 时，只在每个维度右侧补齐。
            padding = tuple(
                value
                for size, patch in zip(shape, patch_size)
                for value in (0, max(0, patch - size))
            )
            grid_subject = (
                tio.Pad(padding, padding_mode=0)(subject)
                if any(padding) else subject
            )
            sampler = tio.GridSampler(
                grid_subject,
                patch_size=patch_size,
                patch_overlap=overlap,
            )
            aggregator = tio.GridAggregator(sampler, overlap_mode="average")
            loader = DataLoader(
                sampler,
                batch_size=int(cfg.eval_patch_batch_size),
                shuffle=False,
                num_workers=0,
            )

            for patches in loader:
                batch = {
                    "imgs": patches["imgs"][tio.DATA],
                    "labels": patches["labels"][tio.DATA],
                }
                output = evaluator.forward(
                    batch, require_grad=False, generator=None
                )
                prediction = output["predicted"].detach().float().cpu()
                aggregator.add_batch(prediction, patches[tio.LOCATION])

            # 在这里才得到完整预测；裁去为短体积补齐的部分。
            prediction = aggregator.get_output_tensor()
            prediction = prediction[:, :shape[0], :shape[1], :shape[2]]
            prediction = prediction.unsqueeze(0)
            if prediction.shape != target.shape:
                raise ValueError(f"{subject_id}: 完整预测与标签尺寸不一致")

            metric = build_metric(cfg, torch.device("cpu"))
            metric.update(prediction, target)
            scores = metric.compute()
            records.append({
                "subject_id": subject_id,
                "shape": list(shape),
                "patch_count": len(sampler),
                "metrics": scores,
            })

        if not records:
            raise RuntimeError("测试集为空")
        summary = {
            name: sum(row["metrics"][name] for row in records) / len(records)
            for name in cfg.metrics
        }
        report_dir = Path(cfg.output_dir) / cfg.job_name / "evaluation_metrics"
        report_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "split": "test",
            "evaluation": "full_preprocessed_volume",
            "aggregation": "mean_of_per_subject_metrics",
            "subject_count": len(records),
            "summary": summary,
            "subjects": records,
        }
        (report_dir / f"{report_name}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary
    finally:
        evaluator.model.train(was_training)
