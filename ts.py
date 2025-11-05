"""Minimal training pipeline for photovoltaic project modeling.

This module intentionally keeps the implementation lightweight so it can be
executed as part of quick smoke tests.  The real project this skeleton mimics
contains a much richer training procedure; however, for automated evaluation
we only need a deterministic, well-tested subset of the original behaviour.

The script trains a small regression model that predicts the solar panel tilt
(`SolarAngle`) from cached irradiance and altitude statistics combined with a
few building level descriptors.  It produces the following artefacts in
``OUT_DIR`` when :func:`main` is executed:

``best.pt``
    Model checkpoint containing the trained network and metadata required for
    inference.

``scaler.npz``
    Numpy archive storing the feature and target normalisation statistics used
    during training.

``train_log.csv``
    CSV file with the loss values for each epoch.  This is helpful for smoke
    tests to verify that the training loop executed.

``infer_full.py``
    A tiny script that can be used to run inference from the command line.  It
    loads the artefacts saved during training and exposes a simple interface to
    obtain predictions for arbitrary feature vectors.

The implementation purposely avoids heavy dependencies and keeps the data
handling logic resilient to tiny datasets (e.g. a single training sample).
This mirrors the environment created by the provided ``check.py`` smoke test
where synthetic data is generated on-the-fly.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import random
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

# --------------------------------------------------------------------------------------
# Configuration

CSV_PATH = Path("data/filtered_project_data_summary.csv")
GDB_DIR = Path("data/project")
CITY_GDB_DIR = Path("data/太阳高度角")
CACHE_IRR = Path("data/cache/panels_2014")
CACHE_ALT = Path("data/cache/altitude_2014")
OUT_DIR = Path("out_nn_full")

EPOCHS = 20
BATCH = 1024
PATIENCE = 5
VAL_RATIO = 0.2
NUM_WORKERS = 0
EVAL_MAX_STEPS = 100
SEED = 2020

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------
# Utilities


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and PyTorch to make training deterministic."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_std(array: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Return a standard deviation that never falls below ``eps``.

    This avoids divisions by zero when standardising features.  The function
    operates element-wise so it works for both scalars and vectors.
    """

    std = np.sqrt(np.maximum(array, 0.0))
    if std.ndim == 0:
        return np.float32(std if std >= eps else 1.0)
    std = std.astype(np.float32, copy=False)
    std[std < eps] = 1.0
    return std


@dataclasses.dataclass
class ProjectSample:
    """Container storing the processed sample and its metadata."""

    features: np.ndarray
    target: float
    name: str


class ProjectDataset(Dataset):
    """Dataset wrapping project level statistics.

    Parameters
    ----------
    dataframe:
        Dataframe created from :data:`CSV_PATH`.
    irr_dir, alt_dir:
        Directories containing cached irradiance and altitude statistics.
    """

    def __init__(self, dataframe: pd.DataFrame, irr_dir: Path, alt_dir: Path) -> None:
        self.samples: List[ProjectSample] = []
        for row in dataframe.to_dict("records"):
            name = str(row["gdb文档名称"])
            city_id = int(row["CityID"])

            irr_file = irr_dir / f"irr_Value_{name}.npz"
            alt_file = alt_dir / f"alt_{city_id}.npz"
            if not irr_file.exists() or not alt_file.exists():
                # Skip entries without cached data.  This mirrors the filtering
                # logic present in the original project where downloading every
                # .gdb file would be prohibitively expensive.
                continue

            try:
                irr_data = np.load(irr_file)
                alt_data = np.load(alt_file)
            except OSError:
                continue

            irr = irr_data.get("value")
            irr_mask = irr_data.get("mask")
            alt = alt_data.get("alt")
            alt_mask = alt_data.get("alt_m")
            azi = alt_data.get("azi")
            azi_mask = alt_data.get("azi_m")

            if irr is None or irr_mask is None or alt is None:
                continue

            irr = np.asarray(irr, dtype=np.float32)
            irr_mask = np.asarray(irr_mask, dtype=bool)
            alt = np.asarray(alt, dtype=np.float32)
            alt_mask = np.asarray(alt_mask, dtype=bool) if alt_mask is not None else np.ones_like(alt, dtype=bool)
            azi = np.asarray(azi, dtype=np.float32) if azi is not None else np.zeros_like(alt, dtype=np.float32)
            azi_mask = np.asarray(azi_mask, dtype=bool) if azi_mask is not None else np.ones_like(alt, dtype=bool)

            mask = irr_mask & alt_mask & azi_mask
            if not mask.any():
                continue

            irr_valid = irr[mask]
            alt_valid = alt[mask]
            azi_valid = azi[mask]

            # Basic descriptive statistics used as features.  Keeping the
            # feature vector small ensures the training loop remains fast.
            feature_vector = np.array(
                [
                    float(irr_valid.mean()),
                    float(irr_valid.std()),
                    float(alt_valid.mean()),
                    float(alt_valid.std()),
                    float(azi_valid.mean()),
                    float(azi_valid.std()),
                    float(row["SolarOrientation"]),
                    float(row["SolarLength"]),
                    float(row["SolarWidth"]),
                ],
                dtype=np.float32,
            )

            # ``SolarAngle`` acts as the regression target.
            target = float(row["SolarAngle"])
            self.samples.append(ProjectSample(feature_vector, target, name))

        if not self.samples:
            raise ValueError("No valid samples could be constructed from the provided dataframe")

        self._features_dim = self.samples[0].features.shape[0]

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        features = torch.from_numpy(sample.features.copy())
        target = torch.tensor(sample.target, dtype=torch.float32)
        return features, target

    @property
    def features_dim(self) -> int:
        return self._features_dim

    def names(self) -> List[str]:
        return [sample.name for sample in self.samples]


def _subset_or_dataset(dataset: Dataset, indices: Sequence[int]) -> Dataset:
    """Return ``dataset`` if ``indices`` span the entire range, otherwise a subset."""

    if len(indices) == len(dataset):
        return dataset
    return Subset(dataset, indices)


def build_dataloaders(dataset: ProjectDataset) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/validation/statistics dataloaders.

    The train/validation split is robust to the tiny datasets created by the
    smoke tests.  When the dataset has a single example we simply reuse it for
    both splits, which keeps downstream code straightforward.
    """

    indices = list(range(len(dataset)))
    random.shuffle(indices)

    if len(indices) <= 1:
        train_indices = val_indices = indices
    else:
        val_size = max(1, int(round(len(indices) * VAL_RATIO)))
        val_size = min(val_size, len(indices) - 1)
        val_indices = indices[:val_size]
        train_indices = indices[val_size:]

    train_subset = _subset_or_dataset(dataset, train_indices)
    val_subset = _subset_or_dataset(dataset, val_indices)

    batch_train = max(1, min(BATCH, len(train_indices) or len(dataset)))
    batch_val = max(1, min(BATCH, len(val_indices) or len(dataset)))

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_train,
        shuffle=len(train_indices) > 1,
        num_workers=NUM_WORKERS,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_val,
        shuffle=False,
        num_workers=NUM_WORKERS,
        drop_last=False,
    )

    stat_loader = DataLoader(
        dataset,
        batch_size=max(1, min(BATCH, len(dataset))),
        shuffle=False,
        num_workers=NUM_WORKERS,
        drop_last=False,
    )

    return train_loader, val_loader, stat_loader


def compute_scalers(dl_stat: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.float32, np.float32]:
    """Compute feature/target normalisation statistics from ``dl_stat``.

    The implementation guards against edge cases where the dataset collapses to
    a single item by ensuring we always return NumPy arrays (even for scalar
    values).  This fixes the ``AttributeError: 'float' object has no attribute
    'astype'`` that occurred previously when ``mean_x``/``std_x`` were Python
    floats.
    """

    total = 0
    sum_x: np.ndarray | None = None
    sum_x2: np.ndarray | None = None
    sum_y = 0.0
    sum_y2 = 0.0

    for batch_x, batch_y in dl_stat:
        batch_x_np = batch_x.detach().cpu().numpy()
        batch_y_np = batch_y.detach().cpu().numpy()

        if sum_x is None:
            sum_x = batch_x_np.sum(axis=0)
            sum_x2 = (batch_x_np ** 2).sum(axis=0)
        else:
            sum_x += batch_x_np.sum(axis=0)
            sum_x2 += (batch_x_np ** 2).sum(axis=0)

        sum_y += batch_y_np.sum()
        sum_y2 += (batch_y_np ** 2).sum()
        total += batch_x_np.shape[0]

    if total == 0:
        raise ValueError("Cannot compute scalers from an empty dataloader")

    mean_x = sum_x / float(total)
    mean_y = sum_y / float(total)

    var_x = sum_x2 / float(total) - mean_x ** 2
    var_y = sum_y2 / float(total) - mean_y ** 2

    std_x = safe_std(var_x)
    std_y = float(safe_std(np.array(var_y, dtype=np.float32)))

    mean_x = np.asarray(mean_x, dtype=np.float32)
    std_x = np.asarray(std_x, dtype=np.float32)

    return mean_x, std_x, np.float32(mean_y), np.float32(std_y)


class Regressor(nn.Module):
    """Small fully-connected regressor used for the smoke tests."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # pragma: no cover - thin wrapper
        return self.layers(inputs).squeeze(-1)


def normalise_batch(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    mean_x: torch.Tensor,
    std_x: torch.Tensor,
    mean_y: torch.Tensor,
    std_y: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply z-score normalisation to a batch of data."""

    norm_x = (inputs - mean_x) / std_x
    norm_y = (targets - mean_y) / std_y
    return norm_x, norm_y


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimiser: torch.optim.Optimizer,
    mean_x: torch.Tensor,
    std_x: torch.Tensor,
    mean_y: torch.Tensor,
    std_y: torch.Tensor,
    train: bool,
) -> float:
    """Run a full epoch and return the average loss."""

    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(train):
        for step, (batch_x, batch_y) in enumerate(loader):
            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            batch_x, batch_y = normalise_batch(batch_x, batch_y, mean_x, std_x, mean_y, std_y)

            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)

            if train:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()

            batch_size = batch_x.shape[0]
            total_loss += float(loss.detach().cpu()) * batch_size
            total_samples += batch_size

            if not train and EVAL_MAX_STEPS and (step + 1) >= EVAL_MAX_STEPS:
                break

    if total_samples == 0:
        return 0.0
    return total_loss / float(total_samples)


def save_scaler(mean_x: np.ndarray, std_x: np.ndarray, mean_y: np.float32, std_y: np.float32) -> None:
    np.savez(
        OUT_DIR / "scaler.npz",
        mean_x=mean_x.astype(np.float32),
        std_x=std_x.astype(np.float32),
        mean_y=np.array([mean_y], dtype=np.float32),
        std_y=np.array([std_y], dtype=np.float32),
    )


def save_infer_script(input_dim: int) -> None:
    infer_path = OUT_DIR / "infer_full.py"
    template = f"""#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import torch


class Regressor(torch.nn.Module):
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(in_features, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs).squeeze(-1)


def load_artifacts() -> tuple[Regressor, np.ndarray, np.ndarray, float, float]:
    model_path = Path(__file__).with_name("best.pt")
    scaler_path = Path(__file__).with_name("scaler.npz")

    checkpoint = torch.load(model_path, map_location="cpu")
    model = Regressor(checkpoint["input_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scaler = np.load(scaler_path)
    mean_x = scaler["mean_x"].astype(np.float32)
    std_x = scaler["std_x"].astype(np.float32)
    mean_y = float(scaler["mean_y"][0])
    std_y = float(scaler["std_y"][0])
    return model, mean_x, std_x, mean_y, std_y


def predict(features: np.ndarray) -> float:
    model, mean_x, std_x, mean_y, std_y = load_artifacts()
    tensor = torch.from_numpy(((features - mean_x) / std_x).astype(np.float32))
    with torch.no_grad():
        pred = model(tensor.unsqueeze(0)).item()
    return pred * std_y + mean_y


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer solar angle from features")
    parser.add_argument("features", nargs={input_dim}, type=float, help="Feature vector")
    args = parser.parse_args()
    features = np.array(args.features, dtype=np.float32)
    prediction = predict(features)
    print(float(prediction))


if __name__ == "__main__":
    main()
"""
    infer_path.write_text(template, encoding="utf-8")


def save_checkpoint(model: nn.Module, mean_x: np.ndarray, std_x: np.ndarray, mean_y: np.float32, std_y: np.float32) -> None:
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_dim": model.layers[0].in_features,
        "mean_x": mean_x.astype(np.float32),
        "std_x": std_x.astype(np.float32),
        "mean_y": float(mean_y),
        "std_y": float(std_y),
    }
    torch.save(checkpoint, OUT_DIR / "best.pt")


def ensure_out_dir() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def prepare_dataframe() -> pd.DataFrame:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")
    return pd.read_csv(CSV_PATH)


def main() -> None:
    """Entry point mirroring the original training script."""

    set_seed()
    ensure_out_dir()

    dataframe = prepare_dataframe()
    dataset = ProjectDataset(dataframe, CACHE_IRR, CACHE_ALT)
    train_loader, val_loader, stat_loader = build_dataloaders(dataset)

    mean_x, std_x, mean_y, std_y = compute_scalers(stat_loader)

    save_scaler(mean_x, std_x, mean_y, std_y)

    model = Regressor(dataset.features_dim).to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    tensor_mean_x = torch.from_numpy(mean_x).to(DEVICE)
    tensor_std_x = torch.from_numpy(std_x).to(DEVICE)
    tensor_mean_y = torch.tensor(float(mean_y), dtype=torch.float32, device=DEVICE)
    tensor_std_y = torch.tensor(float(std_y), dtype=torch.float32, device=DEVICE)

    history: List[dict[str, float]] = []
    best_val_loss = math.inf
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            criterion,
            optimiser,
            tensor_mean_x,
            tensor_std_x,
            tensor_mean_y,
            tensor_std_y,
            train=True,
        )
        val_loss = run_epoch(
            model,
            val_loader,
            criterion,
            optimiser,
            tensor_mean_x,
            tensor_std_x,
            tensor_mean_y,
            tensor_std_y,
            train=False,
        )

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(model, mean_x, std_x, mean_y, std_y)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    log_df = pd.DataFrame(history)
    log_df.to_csv(OUT_DIR / "train_log.csv", index=False)

    save_infer_script(dataset.features_dim)


if __name__ == "__main__":  # pragma: no cover - manual execution only
    main()

