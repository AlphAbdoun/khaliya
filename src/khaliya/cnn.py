"""A small convolutional network trained from scratch on the cell images."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from khaliya.data import LEVELS, Cells
from khaliya.features import normalise


@dataclass
class TrainConfig:
    epochs: int = 30
    batch: int = 32
    lr: float = 2e-3
    weight_decay: float = 1e-4
    width: int = 16
    dropout: float = 0.3
    threads: int = 4
    seed: int = 0


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class Net(nn.Module):
    def __init__(self, width: int = 16, dropout: float = 0.3) -> None:
        super().__init__()
        w = width
        self.features = nn.Sequential(_block(2, w), _block(w, 2 * w), _block(2 * w, 4 * w), _block(4 * w, 8 * w))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(8 * w, LEVELS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).mean(dim=(2, 3)))


def inputs(cells: Cells) -> np.ndarray:
    """Median-normalised image plus a constant plane telling the network mono from poly."""
    x = normalise(cells.images) - 1.0
    kind = np.broadcast_to(cells.mono[:, None, None].astype(np.float32), x.shape)
    return np.stack([x, kind], axis=1).astype(np.float32)


def augment(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Cells are square and symmetric, so any of the eight flips and quarter turns is a valid view;
    exposure is jittered as it differs between imaging sessions."""
    k = int(torch.randint(4, (1,), generator=generator))
    batch = torch.rot90(batch, k, dims=(2, 3))
    if torch.rand(1, generator=generator) < 0.5:
        batch = torch.flip(batch, dims=(3,))
    gain = 1 + 0.15 * (torch.rand(len(batch), 1, 1, generator=generator) * 2 - 1)
    image = (batch[:, 0] + 1) * gain - 1
    return torch.stack([image, batch[:, 1]], dim=1)


class CellNet:
    def __init__(self, config: TrainConfig | None = None) -> None:
        self.config = config or TrainConfig()
        self.net = Net(self.config.width, self.config.dropout)

    def fit(self, cells: Cells) -> CellNet:
        c = self.config
        torch.manual_seed(c.seed)
        torch.set_num_threads(c.threads)
        generator = torch.Generator().manual_seed(c.seed)
        x = torch.tensor(inputs(cells))
        y = torch.tensor(cells.level)
        counts = np.bincount(cells.level, minlength=LEVELS).astype(np.float64)
        # Square-root weighting: the rare middle grades count more, without drowning the clear cases.
        weight = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=weight / weight.mean())
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        steps = c.epochs * int(np.ceil(len(x) / c.batch))
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=c.lr, total_steps=steps)
        self.net.train()
        for _ in range(c.epochs):
            order = torch.randperm(len(x), generator=generator)
            for start in range(0, len(x), c.batch):
                idx = order[start : start + c.batch]
                logits = self.net(augment(x[idx], generator))
                loss = loss_fn(logits, y[idx])
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                schedule.step()
        return self

    @torch.no_grad()
    def proba(self, cells: Cells, batch: int = 128) -> np.ndarray:
        self.net.eval()
        x = torch.tensor(inputs(cells))
        out = [torch.softmax(self.net(x[i : i + batch]), dim=1) for i in range(0, len(x), batch)]
        return torch.cat(out).numpy().astype(np.float64)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "weights.pt")
        (folder / "cellnet.json").write_text(json.dumps({"config": asdict(self.config)}, indent=2) + "\n")

    @classmethod
    def load(cls, folder: Path) -> CellNet:
        meta = json.loads((folder / "cellnet.json").read_text())
        model = cls(TrainConfig(**meta["config"]))
        model.net.load_state_dict(torch.load(folder / "weights.pt", weights_only=True))
        model.net.eval()
        return model
