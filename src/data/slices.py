from collections import defaultdict
import random
import numpy as np
from torch.utils.data import Dataset
from .aihub import image_array, require


class Slices(Dataset):
    """Load native-resolution slices on demand and rasterize only listed pixels."""

    def __init__(self, volumes, handles):
        self.volumes, self.handles = volumes, handles

    def __len__(self):
        return 64 * len(self.volumes)

    def __getitem__(self, index):
        case, z = divmod(index, 64)
        volume = self.volumes[case]
        image = image_array(self.handles[volume["archive"]], volume["slices"][z])
        require(image.shape == (256, 256), f"Unexpected image shape: {volume['slices'][z]}")
        mask = np.zeros(image.shape, dtype=np.uint8)
        points = volume["points"].get(str(z + 1))
        if points:
            x, y = np.asarray(points).T
            mask[y, x] = 1
        return image.copy()[None], mask[None], case


def training_batches(dataset, steps, batch_size, seed):
    """Give each batch lesion, non-lesion stroke, and control slices."""
    pools = defaultdict(list)
    for case, volume in enumerate(dataset.volumes):
        for z in range(64):
            original = volume.get("original_points", volume["points"])
            key = "positive" if str(z + 1) in original else volume["group"]
            pools[key].append(case * 64 + z)
    rng = random.Random(seed)
    for _ in range(steps):
        counts = (batch_size // 2, batch_size // 4)
        indices = rng.choices(pools["positive"], k=counts[0])
        indices += rng.choices(pools["IS"], k=counts[1])
        indices += rng.choices(pools["NC"], k=batch_size - sum(counts))
        rng.shuffle(indices)
        yield indices
