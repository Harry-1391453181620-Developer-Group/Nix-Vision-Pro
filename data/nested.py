"""Nested image-folder discovery for MAOL.

A leaf class is a directory that directly contains images and no nested class
directories.  Every ancestor directory is an internal MAOL well.  This keeps the
tree encoded by the filesystem itself, as required by the theory.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from maol.tree import ClassTree

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
_SKIP_DIRS = {"__pycache__", ".git", ".stfolder", ".tmp", "logs"}


@dataclass(frozen=True)
class DatasetIndex:
    root: Path
    paths: tuple[Path, ...]
    labels: np.ndarray
    class_names: tuple[str, ...]
    tree: ClassTree
    class_counts: np.ndarray
    node_weights: np.ndarray

    def __len__(self) -> int:
        return int(self.labels.shape[0])


def _images_in(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def discover_nested_dataset(root: str | Path) -> DatasetIndex:
    """Walk ``root`` and return leaf classes, labels, and the encoded tree."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    leaf_paths: list[str] = []
    leaf_files: dict[str, list[Path]] = {}

    def walk(directory: Path, relative_parts: tuple[str, ...]) -> None:
        subdirs = sorted(
            child
            for child in directory.iterdir()
            if child.is_dir() and child.name not in _SKIP_DIRS
        )
        images = _images_in(directory)
        if images and subdirs:
            raise ValueError(
                f"Directory {directory} contains both images and nested class directories. "
                "Keep each class in a directory with no child class directories."
            )
        if images:
            if not relative_parts:
                raise ValueError(
                    "Dataset root cannot contain images directly; place each class in a folder."
                )
            relative_path = "/".join(relative_parts)
            leaf_paths.append(relative_path)
            leaf_files[relative_path] = images
            return
        for child in subdirs:
            walk(child, relative_parts + (child.name,))

    walk(root, ())
    if not leaf_paths:
        raise ValueError(f"No leaf class directories containing images were found under {root}")

    tree = ClassTree.from_leaf_paths(leaf_paths)
    leaf_path_set = set(leaf_paths)
    paths: list[Path] = []
    labels: list[int] = []
    for node in tree.nodes:
        if node.path not in leaf_path_set:
            continue
        class_index = node.leaf_index
        if class_index is None:
            raise RuntimeError(f"Tree node {node.path!r} is not marked as a leaf")
        files = leaf_files[node.path]
        paths.extend(files)
        labels.extend([int(class_index)] * len(files))

    labels_array = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels_array, minlength=tree.num_leaves).astype(np.int64)
    node_weights = np.asarray(tree.node_weights_from_labels(labels_array.tolist()), dtype=np.float64)
    return DatasetIndex(
        root=root,
        paths=tuple(paths),
        labels=labels_array,
        class_names=tree.class_names,
        tree=tree,
        class_counts=counts,
        node_weights=node_weights,
    )


def stratified_split(
    labels: np.ndarray,
    val_split: float,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split by class so every class with at least two samples appears in validation."""
    labels = np.asarray(labels, dtype=np.int64)
    if not (0.0 <= float(val_split) < 1.0):
        raise ValueError("val_split must satisfy 0 <= value < 1")
    if float(val_split) <= 0.0 or labels.size < 2:
        order = np.random.default_rng(seed).permutation(labels.size)
        return order.astype(np.int64), np.empty((0,), dtype=np.int64)

    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for class_index in range(int(labels.max()) + 1):
        indices = np.flatnonzero(labels == class_index)
        if indices.size == 0:
            continue
        rng.shuffle(indices)
        if indices.size == 1:
            train_parts.append(indices)
            continue
        requested = int(round(indices.size * float(val_split)))
        val_count = min(max(1, requested), indices.size - 1)
        val_parts.append(indices[:val_count])
        train_parts.append(indices[val_count:])

    train = np.concatenate(train_parts) if train_parts else np.empty((0,), dtype=np.int64)
    val = np.concatenate(val_parts) if val_parts else np.empty((0,), dtype=np.int64)
    rng.shuffle(train)
    rng.shuffle(val)
    return train.astype(np.int64), val.astype(np.int64)


def _file_digest(path: Path, *, chunk_size: int) -> str:
    """Return a BLAKE2b-128 digest over a file's full contents."""
    digest = hashlib.blake2b(digest_size=16)
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def deduplicate_dataset(
    index: DatasetIndex,
    *,
    chunk_size: int = 1 << 20,
) -> tuple[DatasetIndex, dict[str, object]]:
    """Drop byte-identical duplicate images before splitting.

    Duplicates that straddle the train/validation boundary inflate validation
    accuracy, so the first copy in dataset order is kept and later copies are
    removed.  The decision uses full-file BLAKE2b digests, never file names.
    The report lists examples and flags duplicate groups whose labels differ.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    first_seen: dict[str, tuple[Path, int]] = {}
    kept_paths: list[Path] = []
    kept_labels: list[int] = []
    removed: list[dict[str, object]] = []
    conflicting: list[dict[str, object]] = []
    for path, raw_label in zip(index.paths, index.labels.tolist(), strict=True):
        current = Path(path)
        label = int(raw_label)
        digest = _file_digest(current, chunk_size=chunk_size)
        original = first_seen.get(digest)
        if original is None:
            first_seen[digest] = (current, label)
            kept_paths.append(current)
            kept_labels.append(label)
            continue
        entry = {
            "removed": str(current),
            "kept": str(original[0]),
            "class": index.class_names[label],
        }
        removed.append(entry)
        if original[1] != label:
            conflicting.append(entry)
    kept_labels_array = np.asarray(kept_labels, dtype=np.int64)
    deduped = DatasetIndex(
        root=index.root,
        paths=tuple(kept_paths),
        labels=kept_labels_array,
        class_names=index.class_names,
        tree=index.tree,
        class_counts=np.bincount(kept_labels_array, minlength=index.tree.num_leaves).astype(np.int64),
        node_weights=np.asarray(index.tree.node_weights_from_labels(kept_labels_array.tolist()), dtype=np.float64),
    )
    report: dict[str, object] = {
        "scanned": int(index.labels.shape[0]),
        "kept": int(deduped.labels.shape[0]),
        "duplicates_removed": len(removed),
        "duplicate_groups": len({str(entry["kept"]) for entry in removed}),
        "removed_examples": removed[:10],
        "conflicting_label_groups": conflicting,
    }
    return deduped, report


def stratified_three_way_split(
    labels: np.ndarray,
    val_split: float,
    test_split: float,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split by class into train / validation / test index arrays.

    Validation is allocated exactly like :func:`stratified_split`, so the same
    dataset and seed keep the same validation set when ``test_split == 0``.  The
    test split is carved from the training side, one block per class, and must
    never be used for gradients, checkpoint selection, or early stopping.
    """
    labels = np.asarray(labels, dtype=np.int64)
    val_split = float(val_split)
    test_split = float(test_split)
    if not (0.0 <= val_split < 1.0):
        raise ValueError("val_split must satisfy 0 <= value < 1")
    if not (0.0 <= test_split < 1.0):
        raise ValueError("test_split must satisfy 0 <= value < 1")
    if val_split + test_split >= 1.0:
        raise ValueError("val_split + test_split must be < 1")
    if (val_split <= 0.0 and test_split <= 0.0) or labels.size < 2:
        order = np.random.default_rng(seed).permutation(labels.size)
        return order.astype(np.int64), np.empty((0,), np.int64), np.empty((0,), np.int64)

    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for class_index in range(int(labels.max()) + 1):
        indices = np.flatnonzero(labels == class_index)
        if indices.size == 0:
            continue
        rng.shuffle(indices)
        if indices.size == 1:
            train_parts.append(indices)
            continue
        if val_split > 0.0:
            requested_val = int(round(indices.size * val_split))
            val_count = min(max(1, requested_val), indices.size - 1)
        else:
            val_count = 0
        remaining = indices.size - val_count
        if test_split > 0.0 and remaining > 1:
            requested_test = int(round(indices.size * test_split))
            test_count = min(max(1, requested_test), remaining - 1)
        else:
            test_count = 0
        if val_count:
            val_parts.append(indices[:val_count])
        if test_count:
            test_parts.append(indices[val_count : val_count + test_count])
        train_parts.append(indices[val_count + test_count :])

    train = np.concatenate(train_parts) if train_parts else np.empty((0,), dtype=np.int64)
    val = np.concatenate(val_parts) if val_parts else np.empty((0,), dtype=np.int64)
    test = np.concatenate(test_parts) if test_parts else np.empty((0,), dtype=np.int64)
    rng.shuffle(train)
    if val.size:
        rng.shuffle(val)
    if test.size:
        rng.shuffle(test)
    return train.astype(np.int64), val.astype(np.int64), test.astype(np.int64)


def split_dataset(
    index: DatasetIndex,
    train_indices: Iterable[int],
    val_indices: Iterable[int],
) -> tuple[list[Path], np.ndarray, list[Path], np.ndarray]:
    """Materialize path/label lists for the trainer."""
    train_idx = np.asarray(list(train_indices), dtype=np.int64)
    val_idx = np.asarray(list(val_indices), dtype=np.int64)
    train_paths = [index.paths[int(i)] for i in train_idx]
    val_paths = [index.paths[int(i)] for i in val_idx]
    return (
        train_paths,
        index.labels[train_idx],
        val_paths,
        index.labels[val_idx],
    )


__all__ = [
    "DatasetIndex",
    "IMAGE_SUFFIXES",
    "deduplicate_dataset",
    "discover_nested_dataset",
    "split_dataset",
    "stratified_three_way_split",
    "stratified_split",
]
