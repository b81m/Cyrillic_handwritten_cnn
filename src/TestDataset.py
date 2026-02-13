import os
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset

class TestingDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        self.files = [f for f in os.listdir(self.root_dir)]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        file_path = self.files[idx]
        file = Image.open(self.root_dir / file_path).convert('RGB')

        if self.transform:
            file = self.transform(file)

        return file
