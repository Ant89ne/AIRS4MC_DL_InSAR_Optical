import torch
from torch.utils.data import DataLoader

from .isslide_dataset import DEFAULT_ROOT, ISSLIDEDataset
from .isslide_multimodal import Multi_ISSLIDE

MODALITIES = ("sar", "both")

# Keys accepted in `config`, by modality (keys of the other modality are ignored)
CONFIG_KEYS = {
    "sar": ("baselines", "transform", "cache"),
    "both": ("baselines", "transform", "cache", "spot_resolution"),
}


def get_dataloaders(mode="single", batch_size=32, modality="sar", config=None, root=DEFAULT_ROOT, num_workers=0):
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}")
    config = dict(config or {})
    kwargs = {k: v for k, v in config.items() if k in CONFIG_KEYS[modality]}

    cls = ISSLIDEDataset if modality == "sar" else Multi_ISSLIDE
    train = cls("train", mode, root=root, **kwargs)
    val = cls("test", mode, root=root, **kwargs)
    pin = torch.cuda.is_available()
    return (DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin),
            DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin))
