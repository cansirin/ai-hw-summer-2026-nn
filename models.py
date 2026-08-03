"""Three architectures for MNIST digit classification.

All of them take a batch of (1, 28, 28) images and return 10 logits, so the
training and evaluation code is identical across them and the comparison is fair.
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """A shallow multi-layer perceptron.

    The image is flattened to 784 numbers and passed through a single hidden
    layer. Flattening throws away the fact that pixels have neighbours, which is
    the main thing to compare against the CNN.
    """

    def __init__(self, hidden: int = 256, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """A small convolutional network.

    Convolution assumes nearby pixels are related and that a feature is the same
    feature wherever it appears in the image. Both assumptions are true of
    handwritten digits, which is why this is the strongest model here.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 14 * 14, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class TransformerEncoder(nn.Module):
    """A small vision transformer encoder.

    The image is cut into 4x4 patches, each patch is projected to an embedding,
    and a stack of self-attention layers is run over the sequence of patches. A
    learned class token collects the result and feeds the classifier.

    Unlike the CNN this has no built-in notion that nearby pixels belong
    together. Position embeddings are the only spatial information it gets, and
    it has to learn the rest from data.
    """

    def __init__(
        self,
        patch: int = 4,
        dim: int = 64,
        depth: int = 4,
        heads: int = 4,
        num_classes: int = 10,
    ):
        super().__init__()
        self.patch = patch
        num_patches = (28 // patch) ** 2  # 49 patches of 4x4

        self.project = nn.Linear(patch * patch, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _patchify(self, x):
        # (B, 1, 28, 28) -> (B, 49, 16)
        b = x.size(0)
        p = self.patch
        x = x.unfold(2, p, p).unfold(3, p, p)      # (B, 1, 7, 7, 4, 4)
        x = x.contiguous().view(b, -1, p * p)      # (B, 49, 16)
        return x

    def forward(self, x):
        x = self.project(self._patchify(x))
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.encoder(x)
        return self.head(self.norm(x[:, 0]))


MODELS = {
    "mlp": MLP,
    "cnn": CNN,
    "transformer": TransformerEncoder,
}


def build(name: str) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, expected one of {list(MODELS)}")
    return MODELS[name]()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
