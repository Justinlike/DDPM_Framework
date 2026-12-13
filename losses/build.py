import torch.nn as nn
import torch
import torch.nn.functional as F

def build_criterion(args):
    criterion = args.criterion.lower()

    if criterion == "ce":
        criterion = nn.CrossEntropyLoss()
    elif criterion == "bce":
        criterion = nn.BCEWithLogitsLoss()
    elif criterion == "mse":
        criterion = nn.MSELoss()
    elif criterion == "in":
        return None
    else:
        raise NotImplementedError(f"criterion {criterion} is not implemented")

    return criterion

class InfoNCE(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, pred, positive, negative):
        pred = pred.flatten(1)
        positive = positive.flatten(1)
        negative = negative.flatten(1)
        
        sim_pos = F.cosine_similarity(pred, positive, dim=1)
        sim_neg = F.cosine_similarity(pred.unsqueeze(1), negative, dim=1)

        logits = torch.stack(
            [sim_pos, sim_neg], dim=1
        ) / self.temperature

        labels = torch.stack(
            pred.shape[0],
            dtype = torch.long,
            device = pred.device,
        )

        return F.cross_entropy(logits, labels)


