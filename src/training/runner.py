"""Notebook entry point adapted from the saved H1 and continuation loops."""
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.protocol import RATIOS, archives, expected_cases, training_labels
from src.data.slices import Slices, training_batches
from src.evaluation.metrics import aggregate
from src.models.unet import UNet
from .core import preprocess, train_step, validate

INTERVAL = 1000
INITIAL_LR, FINAL_LR = 9e-5, 9e-6


def make_config(model_size, ratio, label, seed, batch, max_steps, signatures):
    if model_size not in ("small", "medium") or ratio not in RATIOS or label not in ("polygon", "r3", "r5"):
        raise ValueError("모델 크기, 데이터 비율, 라벨 설정을 확인하세요.")
    if label != "polygon" and ratio != 0.25:
        raise ValueError("기존 H3 프로토콜은 25%의 R3·R5만 지원합니다.")
    if not 0 < max_steps <= 48000 or max_steps % INTERVAL or batch < 4 or batch % 4:
        raise ValueError("스텝은 1,000의 배수(최대 48,000), 배치는 4의 배수여야 합니다.")
    return dict(model_size=model_size, ratio=ratio, label=label, seed=seed, batch=batch, max_steps=max_steps,
                interval=INTERVAL, amp="bfloat16", optimizer="AdamW", loss="BCE + mean per-slice Dice",
                threshold=0.5, postprocessing="none", augmentation="none",
                initial_lr=INITIAL_LR, lr_after_18000=FINAL_LR,
                train_signature=signatures[RATIOS[ratio]], dev_signature=signatures["development"])


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def initialize(seed):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("이 실험에는 BF16을 지원하는 CUDA GPU가 필요합니다.")
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def restore(path, model, optimizer, scaler, cfg, coverage, parents):
    state = torch.load(path, map_location="cpu", weights_only=True)
    previous = state["config"]
    if previous.get("model_size") is None:
        key = f'{cfg["model_size"]}:{cfg["ratio"]}'
        sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if (parents.get(key) != sha or state["step"] != 24000 or cfg["max_steps"] != 48000
                or cfg["seed"] != 42 or cfg["label"] != "polygon" or cfg["batch"] != 16):
            raise ValueError("공개 기록에 등록된 원본 24k 연장 체크포인트와 설정이 필요합니다.")
    elif {k: v for k, v in previous.items() if k != "max_steps"} != {
        k: v for k, v in cfg.items() if k != "max_steps"
    }:
        raise ValueError("체크포인트의 학습 설정이 현재 실행과 다릅니다.")
    step = state["step"]
    if not 0 < step <= cfg["max_steps"] or step % INTERVAL:
        raise ValueError("평가 경계의 체크포인트만 복원할 수 있습니다.")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    if len(optimizer.state) != len(list(model.parameters())) or {
        int(slot["step"].item()) for slot in optimizer.state.values()
    } != {step} or not all({"exp_avg", "exp_avg_sq"} <= slot.keys() for slot in optimizer.state.values()):
        raise ValueError("AdamW 상태가 체크포인트 스텝과 일치하지 않습니다.")
    torch.set_rng_state(state["rng_cpu"])
    torch.cuda.set_rng_state_all(state["rng_cuda"])
    if (len(state["rng_cuda"]) != torch.cuda.device_count() or state["seen"].shape != coverage.shape
            or state["seen"].dtype != torch.bool
            or any(g["lr"] != (FINAL_LR if step >= 18000 else INITIAL_LR) for g in optimizer.param_groups)):
        raise ValueError("체크포인트의 RNG·표집·학습률 상태가 일치하지 않습니다.")
    return step, state["history"], state["seen"]


def train(cfg, splits, data_root, output, resume_from=None, parents=None):
    """Train only on explicit invocation. Pass a different output for a new run."""
    initialize(cfg["seed"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train_volumes = training_labels(splits[RATIOS[cfg["ratio"]]], cfg["label"])
    dev = splits["development"]
    expected = expected_cases(dev)
    model = UNet(cfg["model_size"]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=INITIAL_LR)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    seen = torch.zeros(len(train_volumes)*64, dtype=torch.bool)
    history, start = [], 0
    source = max(output.glob("checkpoint_step_*.pt"), default=resume_from)
    if source is not None:
        start, history, seen = restore(source, model, optimizer, scaler, cfg, seen, parents or {})
    device = torch.device("cuda")
    with archives(data_root, train_volumes + dev) as handles:
        dataset, validation = Slices(train_volumes, handles), Slices(dev, handles)
        for first in range(start, cfg["max_steps"], INTERVAL):
            model.train()
            indices = list(training_batches(dataset, INTERVAL, cfg["batch"], cfg["seed"]+first))
            seen[indices] = True
            losses = []
            for images, masks, _ in DataLoader(dataset, batch_sampler=indices):
                x, y = preprocess(images, masks, device)
                loss, _ = train_step(model, optimizer, scaler, x, y)
                losses.append(loss)
            step = first + INTERVAL
            if {int(slot["step"].item()) for slot in optimizer.state.values()} != {step}:
                raise RuntimeError("AdamW 업데이트 수가 일치하지 않습니다.")
            cases, metrics, dev_loss = validate(model, validation, expected)
            history.append(dict(step=step, train_loss=float(np.mean(losses)), development_loss=dev_loss,
                                metrics=metrics, learning_rate=optimizer.param_groups[0]["lr"],
                                unique_slices_seen=int(seen.sum()), epoch_equivalent=step*cfg["batch"]/len(dataset)))
            if step == 18000:
                for group in optimizer.param_groups:
                    group["lr"] = FINAL_LR
            path = output / f"checkpoint_step_{step:06d}.pt"
            tmp = path.with_suffix(".pending")
            torch.save(dict(config=cfg, step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            scaler=scaler.state_dict(), history=history, cases=cases, seen=seen,
                            rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all()), tmp)
            tmp.replace(path)
            print(f'{step:,} | loss {history[-1]["train_loss"]:.5f} | Dice {metrics["positive"]["dice"]:.5f}',
                  flush=True)
    write_csv(output/"history.csv", [
        dict(step=r["step"], train_loss=r["train_loss"], development_loss=r["development_loss"],
             learning_rate=r["learning_rate"], dice=r["metrics"]["positive"]["dice"],
             iou=r["metrics"]["positive"]["iou"], missed_rate=r["metrics"]["positive"]["missed_volume_rate"],
             control_fp_rate=r["metrics"]["control"]["false_positive_rate"]) for r in history])
    return max(history, key=lambda row: row["metrics"]["positive"]["dice"])


def load_inference_model(path, model_size):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"모델 체크포인트가 없습니다: {path}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("동결 프로토콜의 추론에는 BF16 CUDA GPU가 필요합니다.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = UNet(model_size).cuda()
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


@torch.inference_mode()
def predict_volume(model, images):
    x = torch.as_tensor(images).unsqueeze(1).to("cuda").float().div(255)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.cat([model(batch)[:, 0] >= 0 for batch in x.split(32)]).cpu().numpy()


def evaluate(model, dev, data_root, destination):
    expected = expected_cases(dev)
    with archives(data_root, dev) as handles:
        counts, metrics, loss = validate(model, Slices(dev, handles), expected)
    assert metrics == aggregate(counts, expected)
    write_csv(destination, counts)
    return metrics, loss
