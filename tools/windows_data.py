"""Populate a fresh Windows distribution with reproducible numeric samples and notices."""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import shutil
import sys
from pathlib import Path

from examples.make_features import features
from goodcover import compress_file, train_file


def notices(root):
    folder = root / "licenses"
    folder.mkdir()
    versions = [f"Python {sys.version.split()[0]}"]
    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", folder / "Python.txt")
    for group in ("tcl8.6", "tk8.6"):
        path = Path(sys.base_prefix) / "tcl" / group / "license.terms"
        if path.is_file():
            shutil.copyfile(path, folder / (group + ".txt"))
    for name in (
        "numpy",
        "scipy",
        "torch",
        "sympy",
        "mpmath",
        "networkx",
        "typing_extensions",
        "filelock",
        "fsspec",
        "jinja2",
        "markupsafe",
        "pillow",
        "packaging",
        "setuptools",
        "pyinstaller",
        "pluggy",
        "pygments",
        "colorama",
        "python-dateutil",
        "tzdata",
    ):
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            continue
        versions.append(f"{name} {dist.version}")
        for item in dist.files or ():
            if ".dist-info/" in str(item) and item.name.lower().startswith(
                ("license", "copying", "notice")
            ):
                src = Path(dist.locate_file(item))
                out = folder / f"{name}-{item.name.removesuffix('.txt')}.txt"
                if src.is_file() and not out.exists():
                    shutil.copyfile(src, out)
    (folder / "versions.txt").write_text("\n".join(versions) + "\n", encoding="utf-8")


def samples(root):
    import numpy as np

    folder = root / "sample"
    folder.mkdir()
    for name, seed, shape in [("train", 20, (3072,)), ("features", 21, (32, 64))]:
        np.save(folder / f"{name}.npy", features(seed, shape), allow_pickle=False)
    model = folder / "model.gcm"
    train = train_file(folder / "train.npy", model, method="cae")
    encoded = compress_file(folder / "features.npy", folder / "example.gcz", model)
    for name, result in [("training", train), ("compression", encoded)]:
        (folder / f"{name}.json").write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not (args.folder / "GoodCover.exe").is_file():
        parser.error("expected the directory containing GoodCover.exe")
    notices(args.folder)
    samples(args.folder)
    source = Path(__file__).resolve().parents[1] / "docs" / "windows-ja.txt"
    shutil.copyfile(source, args.folder / "はじめに.txt")
