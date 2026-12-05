"""Content check: a renamed or disguised copy of ETTh1 or ILI is refused by its values, not only by its name.

Every selected channel of a task (its kept rows, before they are written) is compared with every channel of the
train and validation copies of ETTh1 and ILI in data/trainval/, which are read for this fingerprint only (that
folder holds no test row; each file's SHA-256 is checked against its MANIFEST.json first). The comparison is a
sliding-window Pearson correlation: windows of WINDOWS[name] rows of the reference, half overlapping (or the
whole of the shorter series), slid over the channel at every lag. Pearson is blind to rescaling and offsets, and
long windows ride over rounding and float32 round trips. Each reference is also taken at stride 2 (both phases),
which catches a copy kept every second step, and each channel is also compared after exp(ln(b) (x - max x)) for
b in e, 10 and 2, which turns a log copy back into an affine one. A task whose largest absolute correlation
reaches THRESHOLD is refused; the largest is recorded in the task manifest either way (CONTENT_RULE).
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from leaguetst.data.datasets import load_benchmark_frame
from leaguetst.data.trainval import check_trainval_file
from leaguetst.external import guard

THRESHOLD = 0.98
WINDOWS = {"ETTh1": 1440, "ILI": 208}
LOG_BASES = {"exp e": math.e, "exp 10": 10.0, "exp 2": 2.0}
# A lag window whose standard deviation is below this share of the channel's is flat: its correlation would be
# rounding noise divided by a vanishing norm, so it is skipped.
MIN_WINDOW_STD = 1e-5
CONTENT_RULE = ("max over channels, channel forms (raw, exp e, exp 10, exp 2), reference channels at stride 1 and 2 "
                "(both phases), half-overlapping reference windows of WINDOWS rows and every lag whose window is not "
                "flat (MIN_WINDOW_STD), of the absolute Pearson correlation; refused at or above THRESHOLD")


@lru_cache(maxsize=4)
def load_references(trainval_dir: str) -> dict[str, dict[str, np.ndarray]]:
    """Reference series by dataset: every channel at stride 1 and at stride 2 (both phases), digests checked."""
    references: dict[str, dict[str, np.ndarray]] = {}
    for name in WINDOWS:
        try:
            entry = check_trainval_file(trainval_dir, name)
            frame = load_benchmark_frame(trainval_dir, name)
        except (OSError, KeyError, ValueError) as error:
            raise guard.DeniedSource(f"the content check needs the train and validation copy of {name} in "
                                     f"{trainval_dir} ({error}); nothing is built without it") from error
        if len(frame) != int(entry["rows"]):
            raise guard.DeniedSource(f"{trainval_dir}: {name} has {len(frame)} rows, its manifest says {entry['rows']}")
        series = {}
        for column in frame.columns:
            values = frame[column].to_numpy(dtype=np.float64)
            series[f"{column}"] = values
            series[f"{column} stride 2 phase 0"] = values[0::2]
            series[f"{column} stride 2 phase 1"] = values[1::2]
        references[name] = series
    return references


def channel_forms(values: np.ndarray) -> dict[str, np.ndarray]:
    """The channel as written and after exp(ln(b) (x - max x)), which undoes a base-b log copy up to scale."""
    forms = {"raw": values}
    span = values - values.max()
    for label, base in LOG_BASES.items():
        forms[label] = np.exp(math.log(base) * span)
    return forms


def _standardize(x: np.ndarray) -> np.ndarray | None:
    std = x.std()
    return None if not np.isfinite(std) or std <= 1e-12 * (1.0 + abs(x.mean())) else (x - x.mean()) / std


def windows_of(reference: np.ndarray, width: int) -> np.ndarray:
    """Half-overlapping windows of ``width`` rows covering ``reference`` to its last row."""
    starts = list(range(0, len(reference) - width + 1, max(1, width // 2)))
    if starts[-1] != len(reference) - width:
        starts.append(len(reference) - width)
    return np.stack([reference[s : s + width] for s in starts])


class Templates:
    """Reference windows of one width, centred, with their norms and FFTs for signals of ``n`` rows."""

    def __init__(self, name: str, labels: list[str], windows: np.ndarray, n: int):
        centred = windows - windows.mean(axis=1, keepdims=True)
        norm = np.sqrt((centred ** 2).sum(axis=1))
        keep = norm > 1e-12 * np.sqrt(windows.shape[1])
        self.name, self.width, self.n = name, windows.shape[1], n
        self.labels = [label for label, k in zip(labels, keep) if k]
        self.norm = norm[keep]
        self.size = 1 << int(math.ceil(math.log2(n + self.width)))
        self.spectra = np.conj(np.fft.rfft(centred[keep], self.size, axis=1))

    def max_corr(self, x: np.ndarray) -> tuple[float, str]:
        """Largest absolute Pearson correlation of a window with any lag of the standardized signal ``x``."""
        if not self.labels:
            return 0.0, ""
        width = self.width
        cross = np.fft.irfft(np.fft.rfft(x, self.size)[None, :] * self.spectra, self.size, axis=1)
        cross = cross[:, : self.n - width + 1]
        sums = np.concatenate([[0.0], np.cumsum(x)])
        squares = np.concatenate([[0.0], np.cumsum(x * x)])
        s1 = sums[width:] - sums[:-width]
        x_norm = np.sqrt(np.clip(squares[width:] - squares[:-width] - s1 * s1 / width, 0.0, None))
        valid = x_norm > MIN_WINDOW_STD * np.sqrt(width)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(valid[None, :], cross / (x_norm[None, :] * self.norm[:, None]), 0.0)
        r = np.abs(np.clip(r, -1.0, 1.0))
        flat = int(r.argmax())
        return float(r.flat[flat]), self.labels[flat // r.shape[1]]


def templates_for(references: dict[str, dict[str, np.ndarray]], n: int) -> list[Templates]:
    """Every reference window, grouped by width, for channels of ``n`` rows."""
    out = []
    for name, series in references.items():
        by_width: dict[int, tuple[list[str], list[np.ndarray]]] = {}
        for label, values in series.items():
            width = min(WINDOWS[name], len(values), n)
            labels, windows = by_width.setdefault(width, ([], []))
            for window in windows_of(values, width):
                labels.append(label)
                windows.append(window)
        out += [Templates(name, labels, np.stack(windows), n) for width, (labels, windows) in sorted(by_width.items())]
    return out


def content_check(names: list[str], kept: np.ndarray, trainval_dir: str | Path) -> dict[str, Any]:
    """The largest correlation of every reference with the task's channels; refused at THRESHOLD or above."""
    references = load_references(str(Path(trainval_dir).resolve()))
    groups = templates_for(references, len(kept))
    best = {name: 0.0 for name in references}
    worst: dict[str, Any] = {"r": 0.0}
    for position, channel in enumerate(names):
        for form, values in channel_forms(kept[:, position]).items():
            x = _standardize(values)
            if x is None:
                continue
            for group in groups:
                r, label = group.max_corr(x)
                best[group.name] = max(best[group.name], r)
                if r > worst["r"]:
                    worst = {"r": r, "channel": channel, "form": form, "reference": f"{group.name} {label}"}
    record = {"threshold": THRESHOLD, "max_abs_r": {k: round(v, 4) for k, v in best.items()},
              "worst": {**worst, "r": round(worst["r"], 4)}, "windows": dict(WINDOWS), "rule": CONTENT_RULE}
    if worst["r"] >= THRESHOLD:
        raise guard.DeniedSource(f"channel {worst['channel']!r} ({worst['form']}) correlates at {worst['r']:.4f} with "
                                 f"{worst['reference']} of the held-out data, at or above {THRESHOLD}")
    return record
