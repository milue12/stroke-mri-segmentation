import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from src.data.aihub import require
from src.evaluation import metrics as evaluation


def balanced_loss(logits, masks, positive_only=False):
    """Combine BCE with per-slice Dice, optionally restricted to positive slices."""
    logits = logits.float()
    require(logits.shape == masks.shape and masks.dtype == torch.float32,
            "Expected aligned float32 Bx1xHxW masks")
    probabilities = logits.sigmoid()
    intersection = (probabilities * masks).sum((1, 2, 3))
    denominator = probabilities.sum((1, 2, 3)) + masks.sum((1, 2, 3))
    per_slice = 1 - (2 * intersection + 1) / (denominator + 1)
    if positive_only:
        positive = masks.sum((1, 2, 3)) > 0
        dice = (per_slice * positive).sum() / positive.sum().clamp_min(1)
    else:
        dice = per_slice.mean()
    return F.binary_cross_entropy_with_logits(logits, masks) + dice


def preprocess(images, masks, device):
    """Shared training/inference scaling of grayscale uint8 images."""
    return images.to(device).float().div(255), masks.to(device).float()


def train_step(model, optimizer, scaler, images, masks, positive_only=False):
    """Check finite loss and gradient before allowing each optimizer update."""
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = balanced_loss(model(images), masks, positive_only=positive_only)
    require(bool(torch.isfinite(loss)), "Non-finite loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    require(bool(torch.isfinite(norm)), "Non-finite gradient")
    scaler.step(optimizer)
    scaler.update()
    return loss.item(), float(norm)


@torch.inference_mode()
def validate(model,dataset,expected):
    """Compute original-mask full-development loss and frozen volume metrics in one pass."""
    model.eval(); counts=np.zeros((len(dataset.volumes),3),dtype=np.int64)
    total_loss=0.; slices=0
    for images,masks,cases in DataLoader(dataset,batch_size=32):
        x,y=preprocess(images,masks,torch.device('cuda'))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(x); loss=balanced_loss(logits,y)
        if not torch.isfinite(loss): raise ValueError('Nonfinite development loss.')
        prediction=logits>=0; target=y.bool()
        c=torch.stack([a.sum((1,2,3)) for a in (prediction&target,prediction,target)],dim=1)
        np.add.at(counts,cases.numpy(),c.cpu().numpy())
        total_loss+=loss.item()*len(images); slices+=len(images)
    rows=[dict(case=v['patient'],cohort=v['group'],tp=c[0],pred=c[1],target=c[2])
          for v,c in zip(dataset.volumes,counts.tolist())]
    result=evaluation.aggregate(rows,expected)
    return rows,result,total_loss/slices
