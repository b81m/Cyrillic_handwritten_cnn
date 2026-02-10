from torch import nn

class LeNet5Basic(nn.Module):
    """Implementation of LeNet 5 architecture with decomposition of a 5×5 convolution into two 3×3 convolutions
    for Cyrillic character classification.

    Network for image classification size of 32x32 (1 channel, grayscale), classifying into
    33 classes (Cyrillic letters). Output layer produces raw logits (without softmax).

    Architecture:
        - Conv(1->6,3x3) -> ReLu -> Conv(6->6,3x3) -> MaxPool(2x2).
        - Conv(6->16,3x3) -> ReLu -> Conv(16->16,3x3) -> ReLu -> MaxPool(2x2).
        - Flatten -> Linear(400 ->120) -> ReLU.
        - Linear(120 ->84) -> ReLU.
        - Linear(84 ->33)

    Shape:
        Input: (N, 1, 32, 32)
        Output: (N, 33)
    """
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels=1,
                      out_channels=6,
                      kernel_size=3,
                      padding=0),
            nn.ReLU(),
            nn.Conv2d(in_channels=6,
                      out_channels=6,
                      kernel_size=3,
                      padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2),

            nn.Conv2d(in_channels=6,
                      out_channels=16,
                      kernel_size=3,
                      padding=0),
            nn.ReLU(),
            nn.Conv2d(in_channels=16,
                      out_channels=16,
                      kernel_size=3,
                      padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2),

            nn.Flatten(),

            nn.Linear(in_features=16 * 5 * 5,
                      out_features=120),
            nn.ReLU(),
            nn.Linear(in_features=120,
                      out_features=84),
            nn.ReLU(),
            nn.Linear(in_features=84,
                      out_features=33)
        )

    def forward(self, x):
        return self.cnn(x)

    def __repr__(self):
        return self.__class__.__name__