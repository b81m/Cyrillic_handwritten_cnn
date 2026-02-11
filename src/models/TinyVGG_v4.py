from torch import nn

class TinyVGG_v4(nn.Module):
    """Implementation of tiny vgg architecture for Cyrillic character classification.

    Network for image classification size of 32x32 (1 channel, grayscale), classifying into
    33 classes (Cyrillic letters). Output layer produces raw logits (without softmax).

    Architecture:
        - Conv(1->32,3x3) -> BatchNorm2d(32) -> ReLu -> Conv(32->32,3x3) -> BatchNorm2d(32) -> ReLu -> MaxPool(2x2).
        - Conv(32->64,3x3) -> BatchNorm2d(64) -> ReLu -> Conv(64->64,3x3) -> BatchNorm2d(64) -> ReLu -> MaxPool(2x2).
        - Conv(64->128,3x3) -> BatchNorm2d(128)-> ReLu -> Conv(128->128,3x3) -> BatchNorm2d(128) -> ReLu -> MaxPool(2x2).
        - Flatten -> Linear(128*4*4 ->256) -> ReLU.
        - Linear(256 ->33)

    Shape:
        Input: (N, 1, 32, 32)
        Output: (N, 33)
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels=1,
                        out_channels=32,
                        kernel_size=3,
                        padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(in_channels=32,
                        out_channels=32,
                        kernel_size=3,
                        padding=1),
            nn.BatchNorm2d(32),          
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                            stride=2),

            # Block 2
            nn.Conv2d(in_channels=32,
                        out_channels=64,
                        kernel_size=3,
                        padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(in_channels=64,
                        out_channels=64,
                        kernel_size=3,
                        padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                            stride=2),

            # Block 3
            nn.Conv2d(in_channels=64,
                        out_channels=128,
                        kernel_size=3,
                        padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(in_channels=128,
                        out_channels=128,
                        kernel_size=3,
                        padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                            stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=128 * 4 * 4,
                        out_features=256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(in_features=256,
                        out_features=33)
        )


    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def __repr__(self):
        return self.__class__.__name__