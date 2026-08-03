"""MNIST data loading.

Training uses the train split and evaluation uses the test split, so the two are
built by separate functions here and the test transform never includes
augmentation.
"""

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Standard MNIST channel statistics.
MEAN, STD = 0.1307, 0.3081

DATA_ROOT = "data"


def _normalize():
    return [transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))]


def train_transform(augment: bool):
    """Training transform. Augmentation is optional and off by default.

    Small rotations, shifts and scalings only. Digits are not flipped, since a
    mirrored 2 is not a 2 and a flipped 6 is a 9.
    """
    if not augment:
        return transforms.Compose(_normalize())
    return transforms.Compose(
        [
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            *_normalize(),
        ]
    )


def test_transform():
    return transforms.Compose(_normalize())


def train_loader(batch_size: int = 128, augment: bool = False) -> DataLoader:
    ds = datasets.MNIST(
        DATA_ROOT, train=True, download=True, transform=train_transform(augment)
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def test_loader(batch_size: int = 512) -> DataLoader:
    ds = datasets.MNIST(
        DATA_ROOT, train=False, download=True, transform=test_transform()
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=False)
