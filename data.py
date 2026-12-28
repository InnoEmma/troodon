"""Lift chunk dataset for task 01 (ACT-style action chunking).

The replayed demos are .npz files with keys:
    images   (T, 84, 84, 3) uint8
    proprio  (T, 16)        float64  - eef pos, eef quat, gripper qpos, joint pos
    action   (T, 7)         float64  - normalised OSC_POSE delta + gripper

ChunkDataset(files, mean, std, H) yields one sample per demo step:
    image   (3, 84, 84) float32 in [0, 1]
    proprio (16,)       float32
    target  (H, 7)      float32  - normalised actions, zero-padded past the demo end
    mask    (H,)        bool     - True where the target row is real
"""

import numpy as np
import torch
from torch.utils.data import Dataset


def make_chunk(actions_norm, t, H):
    """Slice a (H, 7) action chunk at step t, zero-pad past the end, return a mask."""
    chunk = actions_norm[t : t + H]
    m = len(chunk)
    out = torch.zeros((H, 7), dtype=torch.float32)
    out[:m] = chunk
    mask = torch.zeros(H, dtype=torch.bool)
    mask[:m] = True
    return out, mask


class ChunkDataset(Dataset):
    def __init__(self, files, mean, std, H):
        super().__init__()
        self.H = H
        self.mean = torch.as_tensor(np.asarray(mean), dtype=torch.float32)
        self.std = torch.as_tensor(np.asarray(std), dtype=torch.float32)

        self.sample = []
        self.images = []
        self.proprio = []
        self.action = []
        self.state_norm = []

        for i, path in enumerate(files):
            d = np.load(path)
            action = d["action"]
            self.images.append(d["images"])
            self.proprio.append(d["proprio"])
            self.action.append(action)
            for t in range(len(action)):
                self.sample.append((i, t))
            a = torch.as_tensor(action, dtype=torch.float32)
            self.state_norm.append((a - self.mean) / self.std)

    def __len__(self):
        return len(self.sample)

    def __getitem__(self, index):
        i, t = self.sample[index]

        img = torch.from_numpy(self.images[i][t]).float() / 255.0
        img = img.permute(2, 0, 1)                       # (3, 84, 84)

        prop = torch.from_numpy(self.proprio[i][t]).float()   # (16,)

        out, mask = make_chunk(self.state_norm[i], t, self.H)
        return img, prop, out, mask
