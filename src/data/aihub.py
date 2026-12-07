import json
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZipFile
import numpy as np
from PIL import Image

NAME = re.compile(r"(ANO_\d+)_(IS|NC)_MRI_DWI(?:_(\d{3}))?")
PREFIXES = {"Training": ("TS", "TL"), "Validation": ("VS", "VL")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def archive(root, prefix, group):
    cohort = "1.허혈성" if group == "IS" else "3.대조군"
    matches = list(root.rglob(f"{prefix}_{cohort}_01.MRI(DWI).zip"))
    require(len(matches) == 1, f"Expected one archive for {prefix}/{group}: {matches}")
    return matches[0]


def image_array(zipped, member):
    """Decode a single 8-bit grayscale PNG."""
    with Image.open(BytesIO(zipped.read(member))) as image:
        require(image.mode == "L", f"Unexpected PNG mode {image.mode}: {member}")
        return np.asarray(image)


def parse_label(raw, patient, group):
    """Validate observed JSON structure and retain the listed pixels by slice."""
    label = json.loads(raw)
    expected_group = {"IS": "Ischemic Stroke", "NC": "Stroke Control Group"}
    require(label["Patient Number"] == patient and label["Group"] == expected_group[group]
            and label["File Name"] == f"{patient}_{group}_MRI_DWI"
            and label["Image Modality"] == "MRI(DWI)"
            and [label["Imsize Rows"], label["Imsize Columns"]] == [256, 256],
            f"Metadata mismatch: {patient}/{group}")
    records = label["Ischemic Core"]
    require(records is None or isinstance(records, list), f"Invalid core: {patient}")
    points = {}
    for entry in records or []:
        slide, pixels = entry["Slide Number"], entry["Coordinate"]
        require(type(slide) is int and 1 <= slide <= 64 and slide not in points and pixels,
                f"Empty or repeated annotated slice: {patient}/{slide}")
        for pair in pixels:
            require(isinstance(pair, list) and len(pair) == 2
                    and all(type(v) is int and 0 <= v < 256 for v in pair),
                    f"Invalid pixel: {patient}/{slide}/{pair}")
        points[slide] = pixels
    require(label["MRI Lesion Presence"] == str(int(bool(points)))
            and (group != "NC" or not points), f"Lesion flag mismatch: {patient}/{group}")
    return points


def index_archives(root):
    """Join all volumes and labels by filename and verify split membership."""
    volumes = []
    for split, (source_prefix, label_prefix) in PREFIXES.items():
        for group in ("IS", "NC"):
            source = archive(root, source_prefix, group)
            labels = archive(root, label_prefix, group)
            with ZipFile(source) as images, ZipFile(labels) as annotations:
                stacks = {}
                for member in images.namelist():
                    path = Path(member)
                    match = NAME.fullmatch(path.stem)
                    require(match and match[2] == group and match[3] and path.suffix == ".png",
                            f"Unexpected image member: {member}")
                    stack = stacks.setdefault(match[1], {})
                    number = int(match[3])
                    require(number not in stack, f"Duplicate slice: {member}")
                    stack[number] = member
                for member in sorted(annotations.namelist()):
                    path = Path(member)
                    match = NAME.fullmatch(path.stem)
                    require(match and match[2] == group and match[3] is None
                            and path.suffix == ".json" and match[1] in stacks,
                            f"Unexpected or unmatched label: {member}")
                    patient = match[1]
                    stack = stacks.pop(patient)
                    require(set(stack) == set(range(1, 65)), f"Missing slices: {patient}/{group}")
                    volumes.append(dict(patient=patient, group=group, split=split,
                                        archive=source.relative_to(root).as_posix(),
                                        label_archive=labels.relative_to(root).as_posix(),
                                        label_member=member,
                                        slices=[stack[i] for i in range(1, 65)],
                                        points=parse_label(annotations.read(member), patient, group)))
                require(not stacks, f"Images without annotations: {len(stacks)} in {source}")
    ids = [{v["patient"] for v in volumes if v["split"] == split} for split in PREFIXES]
    require(not ids[0] & ids[1], "Patient identifiers overlap across official splits")
    return volumes
