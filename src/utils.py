from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch
import json

from src.transforms.InvertColors import InvertColors


def white_bg_loader(path):
    """Load an image and replace transparent background with white.

    Opens an image file, converts it to RGBA,
    then creates a white background and pastes the original image on it,
    then converts it to RGB

    Args:
        path (str): path to image file

    Returns: PIL.Image.Image: Image with white background in RGB format

    Raises:
        FileNotFoundError: if path does not exist
        OSError: if image cannot be opened or processed
    """
    with open(path, 'rb') as f,Image.open(f) as img:
        img = img.convert('RGBA')
        background = Image.new('RGBA', img.size, (255, 255, 255, 255))
        background.paste(img, (0, 0), img)
        return background.convert('RGB')


def compute_mean_std(data_dir, transform, batch_size, num_channels):
    """Compute mean and standard deviation of a dataset.

    Args:
        data_dir (str): path to dataset.
        transform (torchvision.transforms.Compose): transform to be applied on a sample.
        batch_size (int): size of batch.
        num_channels (int): number of channels.

    Returns:
        Tuple[torch.Tensor,torch.Tensor]:
            torch.Tensor: mean
            torch.Tensor: std (Standard Deviation)
    """
    dataset = datasets.ImageFolder(root=data_dir, transform=transform, loader=white_bg_loader)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    cnt = 0
    fst_moment = torch.empty(num_channels)
    snd_moment = torch.empty(num_channels)

    for images, _ in loader:
        b, c, h, w = images.shape
        nb_pixels = b * h * w

        sum_ = torch.sum(images, dim=[0, 2, 3])
        sum_of_square = torch.sum(images ** 2, dim=[0, 2, 3])

        fst_moment = (cnt * fst_moment + sum_) / (cnt + nb_pixels)
        snd_moment = (cnt * snd_moment + sum_of_square) / (cnt + nb_pixels)

        cnt += nb_pixels

    mean = fst_moment
    std = torch.sqrt(snd_moment - fst_moment ** 2)

    return mean,std

def create_json_std_mean(data_dir="Cyrillic",image_size=32, batch_size=512,num_channels=1,save_dir='./src/config'):
    """ Create JSON file with mean and standard deviation of a dataset.
    Also add to JSON image_size and num_channels.

    Args:
        data_dir (str): path to dataset.
        image_size (int): size of image.
        batch_size (int): size of batch.
        num_channels (int): number of channels.
        save_dir (str): path to save json file
    """
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=num_channels),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        InvertColors()
    ])
    mean, std = compute_mean_std(data_dir,transform,batch_size,num_channels)

    json_str = {
        'image_size': image_size,
        'num_channels': num_channels,
        'mean': mean.tolist(),
        'std': std.tolist(),
    }
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    with open(f'{save_dir}/dataset_stats_{image_size}x{image_size}_{num_channels}.json', 'w') as f:
        json.dump(json_str, f,indent=4)
