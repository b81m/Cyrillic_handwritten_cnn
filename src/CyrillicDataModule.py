import json
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

from src.transforms.InvertColors import InvertColors
from sklearn.model_selection import train_test_split

from src.transforms.RandomMorphology import RandomMorphology
from src.utils import white_bg_loader


class CyrillicDataModule:
    """Data module for cyrillic symbols with train/val/test split.

    Implements pattern DataModule: encapsulate dataset preparation and DataLoader creation logic.
    Must call `setup()` method before accessing loaders.

    Args:
        data_dir (str): path to dataset.
        dataset_stats_path (str): path to JSON file containing dataset statistics
            (contains keys: 'image_size','mean','std','num_channels').
        batch_size (int): size of batches.
        num_workers (int): number of subprocesses to use for data loading.

    Attributes:
        image_size (int): size of image
        mean (List[float]): mean of each channel
        std (List[float]): standard deviation of each channel
        num_channels (int): number of channels
        batch_size (int): size of batches
        classes (List[str] or None): list of class labels
        train_dataset (Subset or None): training dataset
        val_dataset (Subset or None): validation dataset
        test_dataset (Subset or None): testing dataset

    Example:
        dm = CyrillicDataModule(
            data_dir='./data/Cyrillic',
            datastats_path='./config/dataset_stats.json',
            batch_size=128
        )
        dm.setup()
        train_loader = dm.get_train_dataloader()
    """
    def __init__(self, data_dir, dataset_stats_path, batch_size=256, num_workers=4):
        with open(dataset_stats_path, 'r') as f:
            dataset_stats = json.load(f)

        self.image_size = dataset_stats['image_size']
        self.mean = dataset_stats['mean']
        self.std = dataset_stats['std']
        self.num_channels = dataset_stats['num_channels']

        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.classes = None
        self.test_dataset = None
        self.train_dataset = None
        self.val_dataset = None
        self.transform = None

    def get_transforms(self, train=True):
        """Create transforms for dateset.
        Test and validation dataset shouldn't contain random turns and stretches

        Both pipelines apply:
            -transform to GrayScale with num_channels from attributes,
            -resize to image_size (n x n),
            -transform to tensor,
            -invert color for background (black -> white, white -> black), need black background
            -and normalize for every image with std and mean counted on another file

        Args:
            train(bool):
                train=True for transform in train dataset
                train=False for transform in validation dataset or test dataset
        Return:
            torchvision.transforms.Compose: Transform pipeline.
        """
        if not train:
            transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=self.num_channels),
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                InvertColors(),
                transforms.Normalize(mean=self.mean, std=self.std)
            ])
        else:
            transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=self.num_channels),
                transforms.Resize((self.image_size, self.image_size)),
                transforms.RandomAffine(
                    degrees=12,
                    translate=(0.1, 0.1),  # offset from center by x,y coordinates
                    scale=(0.9, 1.1),  # zoom image from 85% to 115%
                    shear=10,
                    fill=255
                ),
                transforms.RandomApply([
                    transforms.ElasticTransform(alpha=50.0, sigma=5.0, fill=50)
                ], p=0.1),
                InvertColors(),
                transforms.RandomChoice([
                    RandomMorphology(kernel_size=3, p=1.0),
                    RandomMorphology(kernel_size=5, p=1.0),
                    transforms.Lambda(lambda x: x)
                ], [0.4, 0.3,0.3]),
                transforms.ToTensor(),
                transforms.RandomErasing(p=0.5, scale=(0.02, 0.1), value=0),
                transforms.Normalize(mean=self.mean, std=self.std)
            ])
        return transform

    def setup(self):
        """Split dataset into train, validation and test set

        Use stratify split (70/15/15) with fixed random_state = 42
        Initialize attributes: `train_dataset`, `val_dataset`, `test_dataset`

        Note:
            Should be called once before calling get_*_dataloader()
        """
        dataset=datasets.ImageFolder(root=self.data_dir,
                                 transform=self.get_transforms(train=True),
                                 loader=white_bg_loader)

        dataset_len = len(dataset)
        targets = np.array(dataset.targets)
        indices = torch.arange(dataset_len)
        train_idx, temp_idx = train_test_split(indices, test_size=0.3,stratify=targets, random_state=42)
        temp_targets = targets[temp_idx]
        val_idx, test_idx = train_test_split(temp_idx, test_size=0.5,stratify=temp_targets, random_state=42)

        train_ds_struct = datasets.ImageFolder(root=self.data_dir,
                                               transform=self.get_transforms(train=True),
                                               loader=white_bg_loader)
        eval_ds_struct = datasets.ImageFolder(root=self.data_dir,
                                              transform=self.get_transforms(train=False),
                                              loader=white_bg_loader)
        self.train_dataset = Subset(train_ds_struct,train_idx)
        self.val_dataset = Subset(eval_ds_struct,val_idx)
        self.test_dataset = Subset(eval_ds_struct,test_idx)
        self.classes = dataset.classes

    def get_train_dataloader(self):
        """Return Dataloader for the train set

        Returns:
            Dataloader: dataloader with shuffle (`shuffle=True`)
        """
        train_loader = DataLoader(self.train_dataset,
                                  batch_size=self.batch_size,
                                  shuffle=True,
                                  num_workers=self.num_workers,
                                  pin_memory=True)
        return train_loader

    def get_val_dataloader(self):
        """Return Dataloader for the validation set

        Returns:
            Dataloader: dataloader with shuffle (`shuffle=False`)
        """
        val_loader = DataLoader(self.val_dataset,
                                  batch_size=self.batch_size,
                                  shuffle=False,
                                  num_workers=self.num_workers,
                                  # pin_memory=True
        )
        return val_loader

    def get_test_dataloader(self):
        """Return Dataloader for the test set

        Returns:
            Dataloader: dataloader with shuffle (`shuffle=False`)
        """
        test_loader = DataLoader(self.test_dataset,
                                  batch_size=self.batch_size,
                                  shuffle=False,
                                  num_workers=self.num_workers,
                                  # pin_memory=True
                                 )
        return test_loader

    def get_classes(self):
        """Return list of classes
        Returns:
            list: list of classes
        """
        return self.classes
