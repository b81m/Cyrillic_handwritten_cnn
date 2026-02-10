from torch import nn

class TinyVGG(nn.Module):
    """Implementation of tiny vgg 5 architecture for Cyrillic character classification.

    Network for image classification size of 32x32 (1 channel, grayscale), classifying into
    33 classes (Cyrillic letters). Output layer produces raw logits (without softmax).

    Architecture:
        - Conv(1->32,3x3) -> ReLu -> Conv(32->32,3x3) -> MaxPool(2x2).
        - Conv(32->64,3x3) -> ReLu -> Conv(64->64,3x3) -> ReLu -> MaxPool(2x2).
        - Flatten -> Linear(64*8*8 ->120) -> ReLU.
        - Linear(120 ->33)

    Shape:
        Input: (N, 1, 32, 32)
        Output: (N, 33)
    """
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels=1,
                      out_channels=32,
                      kernel_size=3,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=32,
                      out_channels=32,
                      kernel_size=3,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2),

            nn.Conv2d(in_channels=32,
                      out_channels=64,
                      kernel_size=3,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=64,
                      out_channels=64,
                      kernel_size=3,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2),

            nn.Flatten(),

            nn.Linear(in_features=64 * 8 * 8,
                      out_features=120),
            nn.ReLU(),
            nn.Linear(in_features=120,
                      out_features=33)
        )

    def forward(self, x):
        return self.cnn(x)

    def __repr__(self):
        return self.__class__.__name__