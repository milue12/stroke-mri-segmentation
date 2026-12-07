"""Recreate and verify the published split from authorized local DWI archives."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np

from .aihub import index_archives
from .slices import Slices
from .point_labels import components, disk_union, representative

RATIOS = {0.25: "train_025", 0.50: "train_050", 1.00: "train_100"}
EXPECTED_COUNTS = {"train_025": 1496, "train_050": 2992, "train_100": 5986, "development": 400}


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def volume_id(volume):
    return f'{volume["patient"]}_{volume["group"]}'


def mask_digest(points):
    return digest(sorted({(int(z), int(x), int(y)) for z, xy in points.items() for x, y in xy}))


def signature(rows):
    return digest([(volume_id(v), v["image_group"], mask_digest(v["points"])) for v in rows])


@contextmanager
def archives(root, volumes):
    with ExitStack() as stack:
        paths = sorted({volume["archive"] for volume in volumes})
        handles = {path: stack.enter_context(ZipFile(Path(root) / path)) for path in paths}
        yield handles


def rebuild(data_root):
    """Index PNG/JSON pairs and apply the original duplicate and subset rules."""
    data_root = Path(data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"AI Hub DWI ZIP 폴더가 없습니다: {data_root}")
    volumes = index_archives(data_root)
    groups = defaultdict(list)
    with archives(data_root, volumes) as handles:
        for volume in volumes:
            info = [handles[volume["archive"]].getinfo(name) for name in volume["slices"]]
            payload = repr([(m.CRC, m.file_size) for m in info]).encode()
            volume["image_group"] = hashlib.sha256(payload).hexdigest()
            volume["points"] = {str(z): xy for z, xy in volume["points"].items()}
            groups[volume["image_group"]].append(volume)
    ids = sorted({v["patient"] for v in volumes if v["split"] == "Training"})
    random.Random(2026).shuffle(ids)
    dev_ids = set(ids[:200])
    duplicates = [group for group in groups.values() if len(group) > 1]
    excluded = set()
    for group in duplicates:
        dev_members = [v for v in group if v["patient"] in dev_ids]
        keeper = dev_members[0] if dev_members else min(group, key=volume_id)
        excluded.update(v["patient"] for v in group if v is not keeper)
    remaining = sorted(set(ids[200:]) - excluded)
    random.Random(2026).shuffle(remaining)
    rank = {case: idx for idx, case in enumerate(remaining)}
    pool = sorted((v for v in volumes if v["split"] == "Training" and v["patient"] in rank),
                  key=lambda v: (rank[v["patient"]], v["group"]))
    splits = {name: pool[:n] for name, n in EXPECTED_COUNTS.items() if name != "development"}
    splits["development"] = [v for v in volumes if v["split"] == "Training" and v["patient"] in dev_ids]
    return splits


def verify_splits(splits, signatures):
    if set(splits) != set(EXPECTED_COUNTS):
        raise ValueError("동결 split 목록이 다릅니다.")
    def unique(rows, field):
        return {row[field] for row in rows}
    for name, count in EXPECTED_COUNTS.items():
        rows = splits[name]
        if (len(rows) != count or len({volume_id(v) for v in rows}) != count
                or len(unique(rows, "image_group")) != count
                or sum(v["group"] == "IS" for v in rows) != count//2
                or signature(rows) != signatures[name]):
            raise ValueError(f"{name}의 볼륨·라벨·정렬이 기존 동결 분할과 다릅니다. 데이터 버전을 확인하세요.")
    train, dev = splits["train_100"], splits["development"]
    for field in ("patient", "image_group"):
        if unique(train, field) & unique(dev, field):
            raise ValueError(f"학습과 개발 분할이 겹칩니다: {field}")


def prepare(data_root, dest, signatures):
    splits = rebuild(data_root)
    verify_splits(splits, signatures)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".tmp")
    pending.write_text(json.dumps(splits, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    pending.replace(dest)
    return splits


def load_splits(path, signatures):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"동결 manifest가 없습니다: {path}. 승인받은 데이터로 Notebook 01을 실행하세요.")
    splits = json.loads(path.read_text(encoding="utf-8"))
    verify_splits(splits, signatures)
    return splits


def expected_cases(dev):
    return [{"volume_id": volume_id(v),
             "target_voxels": sum(len(set(map(tuple, pixels))) for pixels in v["points"].values())}
            for v in dev]


def comparison_masks(pixels):
    pixels = sorted(set(map(tuple, pixels)))
    centers = [representative(part)[0] for part in components(pixels)]
    return {"polygon": pixels, "r3": disk_union(centers, 3), "r5": disk_union(centers, 5)}


def training_labels(volumes, label):
    if label == "polygon":
        return volumes
    radius = {"r3": 3, "r5": 5}[label]
    def disk(pixels):
        return disk_union([representative(part)[0] for part in components(pixels)], radius)
    return [dict(v, original_points=v["points"], points={z: disk(p) for z, p in v["points"].items()})
            for v in volumes]


def aligned_volume(root, volume):
    """Read a 64-slice volume and verify its masks against the corresponding JSON."""
    from .aihub import parse_label

    with archives(root, [volume]) as handles, ZipFile(Path(root) / volume["label_archive"]) as labels:
        original = parse_label(labels.read(volume["label_member"]), volume["patient"], volume["group"])
        if mask_digest(original) != mask_digest(volume["points"]):
            raise ValueError("원본 JSON과 동결 manifest의 마스크가 다릅니다.")
        parts = [Slices([volume], handles)[z] for z in range(64)]
    return np.stack([x[0] for x, _, _ in parts]), np.stack([y[0] for _, y, _ in parts])
