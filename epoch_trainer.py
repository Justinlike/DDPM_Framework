import datetime
from tqdm import tqdm
from tools import *
import sys
from timm.utils import AverageMeter
from baser import Baser
import math
import torch
import time
import os
import numpy as np
from PIL import Image
import torchio as tio
import random
from tools.full_volume_eval import evaluate_full_volumes
from tools.latent_evaluater import evaluate_latent_images

class Trainer(Baser):
    def __init__(self, args, accelerator, model, ema_model, train_loader, valid_loader, 
                 loss_fn, optimizer, lr_scheduler, logger, **kwargs):
        super().__init__(args, model, loss_fn, model_range = args.data_range, **kwargs)
        self.model = model
        self.ema_model = ema_model
        self.loss_fn = loss_fn # 好像没有用上过
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.logger = logger
        self.cfg = args
        self.accelerator = accelerator
        # 修改为EPOCH
        self.max_epoch = args.num_train_epochs
        self.dataset_name = args.dataset_name

    def train(self, ):
        start_time = time.time()
        self.logger.info("Start Training")

        metrics = {}
        # PSNR: MAX, MSE: MIN
        # 设置一个moniter，只通过moniter判断模型好坏。
        if self.cfg.compare == 'max':
            best_score = 0
        else:
            best_score = 1e8

        for epoch in range(self.max_epoch):
            self.model.train()
            epoch_num = epoch + 1
            epoch_lr = self.optimizer.param_groups[0]["lr"]

            seed_rng = (
                random.Random(self.cfg.seed + epoch_num)
                if self.cfg.seed is not None
                else None
            )
            # initialize the loss counter
            epoch_train_loss_sum = 0.0
            epoch_sample_count = 0
            
            batch_bar = tqdm(
                self.train_loader,
                desc = f"Epoch {epoch_num}/{self.max_epoch}",
                leave=False,
                disable=not self.accelerator.is_local_main_process,
            
            )
            for step, batch in enumerate(batch_bar):
                # globally consistent random generators 
                # 随机数生成器，用来控制后续的随机过程
                with self.accelerator.accumulate(self.model):
                    # JCT_UNET 下，rand_num_generator传入forward不起作用
                    # semi_ct.py 的 CTCo/CTCo_diff才需要
                    # 可以用来控制采样的t
                    if seed_rng is not None:
                        rand_num_generator = torch.Generator(
                            device=self.accelerator.device
                        )
                        rand_num_generator.manual_seed(seed_rng.randrange(0, 2**63))
                    else:
                        rand_num_generator = None

                    # 传入的 rand_num_generator 没有作用
                    output = self.forward(batch, **{'generator': rand_num_generator})
                    if self.args.criterion == "in":
                        loss = output["loss"]
                    else:
                        loss = self.compute_loss(output, batch['labels'])

                    if not math.isfinite(loss.item()):
                        print(f"Loss is {loss}, stopping training")
                        sys.exit(1)
    
                    # Gather the losses across all processes for logging (if we use distributed training).
                    # 多卡求平均
                    batch_size = batch["imgs"].shape[0]
                    # 用来统计每个batch的平均loss，batch_size是每个batch的样本数
                    # batch_stats: [loss, batch_size]
                    batch_stats = torch.tensor(
                        [loss.detach().item() * batch_size, batch_size],
                        device=self.accelerator.device,
                        dtype=torch.float64,
                    )
                    batch_stats = self.accelerator.reduce(batch_stats, reduction="sum")

                    epoch_train_loss_sum += batch_stats[0].item()
                    epoch_sample_count += batch_stats[1].item()

                    # === Backpropagation ===
                    self.accelerator.backward(loss)
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(list(self.model.parameters()), 1.0)

                        self.optimizer.step()
                        self.optimizer.zero_grad()

                batch_bar.set_postfix(
                    loss=loss.item(),
                    mean_loss=epoch_train_loss_sum / max(1, epoch_sample_count),
                )

            self.lr_scheduler.step()

            # ============= 评估模型 =============
            epoch_logs = {
                "epoch": epoch_num,
                "train/loss": epoch_train_loss_sum / max(1, epoch_sample_count),
                "train/lr": epoch_lr,
            }
            should_eval = (
                epoch_num >= self.cfg.validation_start_epoch and epoch_num % self.cfg.validation_freq_epoch == 0
            )
            if should_eval:
                metrics = self.evaluate(epoch_num)

                if self.accelerator.is_main_process:
                    epoch_logs.update({
                        f"val/{name}": value
                        for name, value in metrics.items()
                    })

                    score = metrics[self.cfg.monitor]
                    if self.compare(best_score, score):
                        best_score = score

                        save_model(
                            self.cfg,
                            epoch,  # checkpoint 中保留从 0 开始的索引
                            self.model,
                            self.accelerator,
                            self.optimizer,
                            loss_scaler=self.lr_scheduler,
                            epoch_name="best",
                        )

                        self.logger.info(
                            f"Best {self.cfg.monitor} at epoch "
                            f"{epoch_num}: {best_score:.4f}"
                        )
            # ============= 保存模型 =============
            if self.accelerator.is_main_process:
                should_save = (
                    epoch_num >= self.cfg.save_start_epoch
                    and epoch_num % self.cfg.save_freq_epoch == 0
                )
                if should_save:
                    save_model(
                        self.cfg,
                        epoch,  # checkpoint 中保留从 0 开始的索引
                        self.model,
                        self.accelerator,
                        self.optimizer,
                        loss_scaler=self.lr_scheduler,
                        epoch_name="last",
                    )
                
                self.accelerator.log(epoch_logs, step=epoch_num)
                self.logger.info(
                    f"Epoch {epoch_num}/{self.max_epoch}, "
                    f"loss={epoch_logs['train/loss']:.6f}"
                )

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        self.logger.info(f"Training time {total_time_str}")
        self.logger.info(f"Best Moniter(PSNR) Score: {best_score:.4f}")

    def compare(self, best_score, cur_score):
        if self.cfg.compare == "min":
            return cur_score < best_score
        elif self.cfg.compare == "max":
            return cur_score > best_score
        # 相等的情况怎么办？
        else:
            raise("error compare !!! ")

    # def evaluate(self, epoch_num):
    #     if self.accelerator.num_processes != 1:
    #         raise NotImplementedError("此评估接入限定单 GPU")
    #     return evaluate_full_volumes(
    #         evaluator=self,
    #         subjects=self.valid_loader.dataset.dataset,
    #         cfg=self.cfg,
    #         report_name=f"epoch-{epoch_num:04d}",
    #     )
    
    def evaluate(self, epoch_num):
        # 只在主进程下跑
        
        # 多卡问题待解决
        if not self.accelerator.is_main_process:
            return {}
        
        if self.dataset_name == "ct3d_latent":

            metrics = evaluate_latent_images(
                self.accelerator.unwrap_model(self.model), 
                self.valid_loader.dataset,  # subjects dataset
                self.cfg,
                epoch=epoch_num,
            )
            if self.cfg.monitor not in metrics:
                raise KeyError(f"Configured monitor {self.cfg.monitor!r} missing from latent evaluation metrics")
            return metrics
            
        elif self.dataset_name == "ct3d":

            return evaluate_full_volumes(
                evaluator=self,
                subjects=self.valid_loader.dataset.dataset, # subjects dataset
                cfg=self.cfg,
                epoch=f"epoch-{epoch_num:04d}",
            )
        else:
            raise NotImplementedError(f"evaluate not implemented for dataset {self.dataset_name}")

        # # eval中如何添加val/loss？ 目前没有添加val/loss，只有val/psnr, val/ssim
        # val_seed_ls = generate_seed_sequence(self.cfg.seed, len(self.valid_loader))
        # self.model.eval()
        
        # # val_loss_sum = 0.0
        # # val_sample_count = 0
        
        # # 多卡问题待解决
        # if not self.accelerator.is_main_process:
        #     return {}

        # metrics = build_metric(self.cfg, self.accelerator.device)
        # visual = Visualization() if self.cfg.visual else None

        # with torch.autocast(self.accelerator.device.type):
        #     val_bar = tqdm(self.valid_loader, 
        #                    desc="Validation", 
        #                    leave=False,
        #                    disable=not self.accelerator.is_main_process)

        #     # 对valid_loader的每个batch，使用不同的随机种子进行推理，保证每次推理的随机性一致。
        #     for batch in val_bar:
        #         seed = val_seed_ls. pop()
        #         if seed is None:
        #             generator = None
        #         else:
        #             generator = torch.Generator(device=self.accelerator.device)
        #             generator.manual_seed(seed)
        #         output = self.forward(batch, require_grad=False, **{"generator": generator})
        #         pred, gt = self.postprocess(batch, output)

        #         metrics.update(pred, gt)
        #         if visual is not None:
        #             visual.update(batch["imgs"].cpu(), pred.cpu(), gt.cpu())

        # if self.cfg.visual:
        #     grid = visual.sample(nrow=self.cfg.nrow)
        #     grid = np.clip(grid, 0.0, 1.0)
        #     images = Image.fromarray((grid * 255).astype(np.uint8))
        #     images.save(os.path.join(self.cfg.output_dir, self.cfg.job_name, "visualization", f"epoch-{epoch_num:06d}.jpg"))

        # if self.cfg.visual:
        #     imgs_vis = batch["imgs"].detach().cpu()
        #     pred_vis = pred.detach().cpu()
        #     gt_vis = gt.detach().cpu()

        #     # 本项目的 3D 数据布局为 [B, C, H, W, Z]
        #     if imgs_vis.ndim == 5:
        #         z = imgs_vis.shape[-1] // 2
        #         imgs_vis = imgs_vis[..., z]
        #         pred_vis = pred_vis[..., z]
        #         gt_vis = gt_vis[..., z]

        #     # 输入图像已经是 [0, 1]；
        #     # 当前 postprocess 返回的预测和标签为 [-1, 1]
        #     pred_vis = ((pred_vis + 1.0) / 2.0).clamp(0, 1)
        #     gt_vis = ((gt_vis + 1.0) / 2.0).clamp(0, 1)

        #     visual.update(imgs_vis, pred_vis, gt_vis)

        # results = metrics.compute()
        
        # self.model.train()
        # return results

        
    