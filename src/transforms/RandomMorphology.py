import cv2
import numpy as np
import torch
from PIL import Image


class RandomMorphology:
    """Apply erosion or dilation on an image.

    Args:
        kernel_size (int): kernel size for erosion and dilation.
        p (float): probability for erosion and dilation.

    Attributes:
        kernel_size (int): kernel size for erosion and dilation.
        p (float): probability of applying transformation.
        kernel (np.ndarray): square kernel of shape (kernel_size, kernel_size).
    """
    def __init__(self, kernel_size=3, p=None):
        self.kernel_size = kernel_size
        self.p = p
        self.kernel = np.ones((kernel_size, kernel_size), np.uint8)

    def __call__(self, image):
        if torch.rand(1) > self.p:
            return image

        image_np = np.array(image)

        operation = np.random.randint(0, 2)

        if operation == 0:
            augmented = cv2.erode(image_np, self.kernel, iterations=1)
        else:
            augmented = cv2.dilate(image_np, self.kernel, iterations=1)

        return Image.fromarray(augmented)