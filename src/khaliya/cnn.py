"""Convolutional networks trained from scratch on the cell images.

Two heads are available. "ce" predicts the four grades as separate classes. "ordinal" predicts one
defect score per cell and three ordered thresholds on it (cumulative logits), so a cell graded 1
counts as more defective than one graded 2/3, which counts as more than 1/3: the grades are a scale,
and a classifier that treats them as unrelated labels wastes the few middle-grade examples.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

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
    arch: str = "plain"
    head: str = "ce"
    tta: bool = False
    threads: int = 4
    seed: int = 0


def _double(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class Residual(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = (
            nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))
            if stride != 1 or cin != cout
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(out)) + self.skip(x))


def _trunk(arch: str, w: int) -> tuple[nn.Sequential, int]:
    if arch == "plain":
        return nn.Sequential(_double(2, w), _double(w, 2 * w), _double(2 * w, 4 * w), _double(4 * w, 8 * w)), 8 * w
    stem = nn.Sequential(nn.Conv2d(2, w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
    layers, cin = [stem], w
    for i, cout in enumerate((w, 2 * w, 4 * w, 8 * w)):
        layers += [Residual(cin, cout, 1 if i == 0 else 2), Residual(cout, cout, 1)]
        cin = cout
    return nn.Sequential(*layers), cin


class Net(nn.Module):
    def __init__(self, width: int = 16, dropout: float = 0.3, arch: str = "plain", head: str = "ce") -> None:
        super().__init__()
        self.features, channels = _trunk(arch, width)
        self.dropout = nn.Dropout(dropout)
        self.ordinal = head == "ordinal"
        self.linear = nn.Linear(channels, 1 if self.ordinal else LEVELS)
        # Thresholds start ordered and spread so the three cumulative logits begin rank-consistent.
        self.thresholds = nn.Parameter(torch.tensor([0.5, 0.0, -0.5])) if self.ordinal else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._head(self.features(x))

    def _head(self, maps: torch.Tensor) -> torch.Tensor:
        out = self.linear(self.dropout(maps.mean(dim=(2, 3))))
        return out + self.thresholds if self.ordinal else out

    def both(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Outputs and evidence from one pass through the trunk."""
        maps = self.features(x)
        return self._head(maps), self._evidence(maps)

    def evidence(self, x: torch.Tensor) -> torch.Tensor:
        """Class activation map: the defect score's contribution at each position of the last feature map."""
        return self._evidence(self.features(x))

    def _evidence(self, maps: torch.Tensor) -> torch.Tensor:
        weight = self.linear.weight
        if not self.ordinal:
            grades = torch.arange(LEVELS, dtype=weight.dtype) / (LEVELS - 1)
            weight = ((grades - grades.mean())[:, None] * weight).sum(dim=0, keepdim=True)
        return torch.einsum("nchw,c->nhw", maps, weight[0])


def to_proba(raw: torch.Tensor, ordinal: bool, temperature: float = 1.0) -> torch.Tensor:
    if not ordinal:
        return torch.softmax(raw / temperature, dim=1)
    above = torch.sigmoid(raw / temperature)  # P(grade > k) for k = 0, 1, 2
    above = torch.cummin(above, dim=1).values  # keep the three probabilities ordered
    ones, zeros = torch.ones_like(above[:, :1]), torch.zeros_like(above[:, :1])
    edges = torch.cat([ones, above, zeros], dim=1)
    return (edges[:, :-1] - edges[:, 1:]).clamp_min(0)


def ordinal_loss(raw: torch.Tensor, level: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    targets = (level[:, None] > torch.arange(LEVELS - 1)).float()
    per = F.binary_cross_entropy_with_logits(raw, targets, reduction="none").sum(dim=1)
    return (per * weight[level]).mean()


def inputs(cells: Cells) -> np.ndarray:
    """Median-normalised image plus a constant plane telling the network mono from poly."""
    x = normalise(cells.images) - 1.0
    kind = np.broadcast_to(cells.mono[:, None, None].astype(np.float32), x.shape)
    return np.stack([x, kind], axis=1).astype(np.float32)


VIEWS = [(k, flip) for k in range(4) for flip in (False, True)]


def view(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    x = torch.rot90(x, k, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if flip else x


def unview(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    if flip:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, -k, dims=(-2, -1))


def augment(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Cells are square and symmetric, so any of the eight flips and quarter turns is a valid view;
    exposure is jittered as it differs between imaging sessions."""
    k, flip = VIEWS[int(torch.randint(len(VIEWS), (1,), generator=generator))]
    batch = view(batch, k, flip)
    gain = 1 + 0.15 * (torch.rand(len(batch), 1, 1, generator=generator) * 2 - 1)
    image = (batch[:, 0] + 1) * gain - 1
    return torch.stack([image, batch[:, 1]], dim=1)


class CellNet:
    def __init__(self, config: TrainConfig | None = None) -> None:
        self.config = config or TrainConfig()
        c = self.config
        self.net = Net(c.width, c.dropout, c.arch, c.head)
        self.temperature = 1.0

    @property
    def ordinal(self) -> bool:
        return self.config.head == "ordinal"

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
        weight = weight / weight.mean()
        if self.ordinal:

            def loss_fn(raw, level):
                return ordinal_loss(raw, level, weight)
        else:
            loss_fn = nn.CrossEntropyLoss(weight=weight)
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        steps = c.epochs * int(np.ceil(len(x) / c.batch))
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=c.lr, total_steps=steps)
        self.net.train()
        for _ in range(c.epochs):
            order = torch.randperm(len(x), generator=generator)
            for start in range(0, len(x), c.batch):
                idx = order[start : start + c.batch]
                loss = loss_fn(self.net(augment(x[idx], generator)), y[idx])
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                schedule.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def raw(self, cells: Cells, batch: int = 128) -> torch.Tensor:
        """Network outputs before the softmax or sigmoid, averaged over the eight views when tta is on."""
        self.net.eval()
        x = torch.tensor(inputs(cells))
        views = VIEWS if self.config.tta else VIEWS[:1]
        out = []
        for i in range(0, len(x), batch):
            chunk = x[i : i + batch]
            out.append(torch.stack([self.net(view(chunk, k, f)) for k, f in views]).mean(dim=0))
        return torch.cat(out)

    def proba(self, cells: Cells) -> np.ndarray:
        return to_proba(self.raw(cells), self.ordinal, self.temperature).numpy().astype(np.float64)

    @torch.no_grad()
    def raw_and_evidence(self, cells: Cells, batch: int = 64) -> tuple[torch.Tensor, np.ndarray]:
        """Outputs and heat maps together, both averaged over the eight views. The heat maps are where
        the network sees a defect, at the cell's own resolution."""
        self.net.eval()
        x = torch.tensor(inputs(cells))
        size = x.shape[-1]
        raws, out = [], []
        for i in range(0, len(x), batch):
            chunk = x[i : i + batch]
            pairs = [self.net.both(view(chunk, k, f)) for k, f in VIEWS]
            raws.append(torch.stack([r for r, _ in pairs]).mean(dim=0))
            maps = torch.stack([unview(m, k, f) for (_, m), (k, f) in zip(pairs, VIEWS, strict=True)]).mean(dim=0)
            out.append(F.interpolate(maps[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0])
        return torch.cat(raws), torch.cat(out).numpy()

    def evidence(self, cells: Cells) -> np.ndarray:
        return self.raw_and_evidence(cells)[1]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "weights.pt")
        meta = {"config": asdict(self.config), "temperature": self.temperature}
        (folder / "cellnet.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load(cls, folder: Path) -> CellNet:
        meta = json.loads((folder / "cellnet.json").read_text())
        known = {f.name for f in fields(TrainConfig)}
        model = cls(TrainConfig(**{k: v for k, v in meta["config"].items() if k in known}))
        state = torch.load(folder / "weights.pt", weights_only=True)
        if "head.1.weight" in state:  # day 1 layout: Sequential(Dropout, Linear)
            state = {k.replace("head.1.", "linear."): v for k, v in state.items()}
        model.net.load_state_dict(state)
        model.temperature = meta.get("temperature", 1.0)
        model.net.eval()
        return model
