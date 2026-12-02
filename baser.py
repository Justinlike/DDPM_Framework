import torch
import torchio as tio
from tools import *
from einops import rearrange

class Baser():
    def __init__(self, args, model, loss_fn, **kwaegs):
        self.args = args
        self.model = model
        self.criterion = loss_fn
        # Derive the input/output range from data_range unless explicitly
        # overridden. "latent" means no [0,1] -> [-1,1] conversion.
        configured_range = None
        if hasattr(args, "get"):
            configured_range = args.get("data_range", None)
        if configured_range is None:
            configured_range = getattr(args, "data_range", None)
        self.model_range = kwaegs.get("model_range", configured_range or "m11")
        if self.model_range not in {"m11", "01", "latent"}:
            raise ValueError(
                f"Unsupported model_range={self.model_range!r}; "
                "expected 'm11', '01', or 'latent'."
            )

    def forward(self, samples, require_grad=True, **kwargs):
        # 传入rand_num_generator有什么用？
        # 将这里对数据集预处理的功能全都移到dataset中。
        # imgs = samples['imgs'][tio.DATA].cuda(non_blocking=True)
        # #imgs = imgs * 2.0 - 1.0
        # labels=samples['labels'][tio.DATA].cuda(non_blocking=True)
        #labels = labels * 2.0 - 1.0
        try:
            imgs = samples['imgs'].cuda(non_blocking=True) # 遇到 TorchIO Image 对象报错，进入except
            labels=samples['labels'].cuda(non_blocking=True)

            if self.model_range == "m11":
                imgs = imgs * 2.0 - 1.0
                labels = labels * 2.0 - 1.0
            #print(imgs.shape, imgs.max(), imgs.min())
            #print(imgs.max(), imgs.min(), labels.max(), labels.min())
        except:
            imgs = samples['imgs'][tio.DATA].unsqueeze(0).cuda(non_blocking=True)
            #print(imgs.shape, '/?????????', imgs.max(), imgs.min())
            # 去掉 rearange 因为导致了维度问题
            # imgs = rearrange(imgs, 'b c h w z -> (b z) c h w') 
            labels=samples['labels'][tio.DATA].unsqueeze(0).cuda(non_blocking=True)
            labels = rearrange(labels, 'b c h w z -> (b z) c h w')
            if self.model_range == "m11":
                imgs = imgs * 2.0 - 1.0
                labels = labels * 2.0 - 1.0

            #return {'predicted': imgs.clamp(-10,10)}

        with torch.autocast(imgs.device.type):
            if require_grad:
                output = self.model(imgs, labels, **kwargs)
            else:
                with torch.no_grad():
                    #output = self.model(imgs, len_list=samples['imgs_len'])
                    output = self.model(imgs, **kwargs)

        return output
    
    def compute_loss(self, output, labels):
        if self.args.criterion == "in":
            return output["loss"]
        
        return self.criterion(output["predicted"], labels.to(output["predicted"].dtype))

    def postprocess(self, batch, output):
        """
        后处理: 将target限定为[-1, 1]
        output已经在模型中(generate)被限制在[-1, 1]，所以不需要再处理。
        """
        # predicteds = F.softmax(predicteds, dim=-1)
        # predicteds = torch.argmax(predicteds, dim=-1).detach().cpu()
        #predicteds = F.logsigmoid(predicteds).exp().detach().cpu()
        predicteds = output['predicted'].detach().cpu()
        #predicteds = 255 * ((predicteds + 1) / 2)   # [0,255]
        #targets = batch['labels'][tio.DATA].detach().cpu()
        try:
            targets = batch['labels'].detach().cpu()
        except:
            targets = batch['labels'][tio.DATA].unsqueeze(0).detach().cpu()
            # 修复维度问题
            # predicteds = rearrange(predicteds, '(b z) c h w -> b c h w z', b=1)
            #targets = rearrange(targets, '(b z) c h w -> b c h w z', b=1)
            #print(predicteds.shape, targets.shape, targets.max(), targets.min())
        #targets = 255 * targets   # [0,255]
        if self.model_range == "m11":
            targets = (2 * targets) - 1
        # predicteds = torch.where(torch.mean(predicteds, dim=1, keepdim=True) > 0.5, 1, 0).long()
        # targets = torch.mean(targets, dim=1, keepdim=True).long()
        # predicteds = torch.where(torch.mean(predicteds, dim=1, keepdim=True) > 0.5, 1, 0).long()
        # targets = torch.mean(targets, dim=1, keepdim=True).long()

        return predicteds, targets