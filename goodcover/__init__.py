"""Learn, compress and reconstruct feature tensors with chart models."""

from ._binary import FormatError
from .codec import Archive, compress, decompress, inspect
from .files import compress_file, decompress_file, train_file
from .metrics import encode_checked, quality
from .model import Model
from .training import fit

__version__ = "0.1.0"
__all__ = [
    "Archive",
    "FormatError",
    "Model",
    "compress",
    "compress_file",
    "decompress",
    "decompress_file",
    "encode_checked",
    "fit",
    "inspect",
    "quality",
    "train_file",
]
