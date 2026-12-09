"""The per-task referee by E2's recipe (scripts/fidelity.py, scripts/e5_referee.py), with LCBench features.

* numpy.random.default_rng(150).permutation over the eligible ids in ascending integer order; the first 150 choose
  k, the next 300 train the referee; the pool is the eligible ids minus the 300.
* k in (1, 2, 3): the highest Kendall tau of epoch-k (best validation cross-entropy in epochs 1 to k) against lw's
  epoch-50 value on the 150, tau rounded to six decimals, ties to the smaller k (fidelity.py's rule).
* Referee: GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0) on the seven hyperparameters
  (natural log for max_units, batch_size and learning_rate), log validation cross-entropy at epochs 1 to k and log
  training cross-entropy at epochs 1 to k (floored at 1e-12, as replay._features); target the log of lw's epoch-50
  validation cross-entropy; fitted on the 300 in ascending id order (as e5_referee.py fits on sorted ids).
* Baselines: epoch-k; a config-only model (the same regressor on the seven hyperparameters, the same 300); parameter
  count, signed by its Kendall tau with lw's epoch-50 value on the 300 (a tau of 0 or nan keeps the sign +1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import kendalltau

from leaguetst.lcbench.schema import StopRun


@dataclass
class Referee:
    k: int
    k_taus: dict[int, float]
    k_select_ids: list[int]
    train_ids: list[int]
    pool: list[int]
    predicted: dict[int, float]  # referee, on the pool
    config_only: dict[int, float]  # config-only model, on the pool
    epoch_k: dict[int, float]  # best validation cross-entropy in epochs 1 to k, on the pool
    param_sign: float
    param_tau_train: float
    param_score: dict[int, float]  # sign * model_parameters, on the pool


def draw(eligible_ids, seed: int, n_select: int, n_train: int) -> tuple[list[int], list[int]]:
    ids = [int(c) for c in eligible_ids]
    order = np.random.default_rng(seed).permutation(len(ids))
    return [ids[i] for i in order[:n_select]], [ids[i] for i in order[n_select:n_select + n_train]]


def epoch_k_values(val_rows: np.ndarray, k: int) -> np.ndarray:
    return np.min(val_rows[:, :k], axis=1)


def choose_k(val_rows: np.ndarray, final: np.ndarray, ks) -> tuple[int, dict[int, float]]:
    """fidelity.py's rule on the k-selection configs: max over k of (round(tau, 6), -k)."""
    taus = {k: float(kendalltau(epoch_k_values(val_rows, k), final)[0]) for k in ks}
    return max(ks, key=lambda k: (round(taus[k], 6), -k)), taus


def hp_features(hp_rows: np.ndarray, names: list[str], log_scale: list[str]) -> np.ndarray:
    x = np.array(hp_rows, dtype=float, copy=True)
    for j, name in enumerate(names):
        if name in log_scale:
            x[:, j] = np.log(x[:, j])
    return x


def features(hp_rows: np.ndarray, val_rows: np.ndarray, train_rows: np.ndarray, k: int, names: list[str],
             log_scale: list[str]) -> np.ndarray:
    if np.any(val_rows[:, :k] <= 0):
        raise StopRun("a validation cross-entropy in epochs 1 to k is not positive; its log is undefined")
    return np.hstack([hp_features(hp_rows, names, log_scale), np.log(val_rows[:, :k]),
                      np.log(np.maximum(train_rows[:, :k], 1e-12))])


def build(data, eligible_ids, cfg: dict[str, Any]) -> Referee:
    """Fit the referee and the baselines of one task (``data`` is a leaguetst.lcbench.table.TaskData)."""
    from sklearn.ensemble import GradientBoostingRegressor

    r, h = cfg["referee"], cfg["hyperparameters"]
    names, log_scale = h["names"], h["log_scale"]
    row = {int(c): i for i, c in enumerate(data.ids)}
    final = data.final
    select, train = draw(eligible_ids, r["permutation_seed"], r["n_k_select"], r["n_train"])
    sel_rows = [row[c] for c in select]
    k, k_taus = choose_k(data.val[sel_rows], final[sel_rows], tuple(r["k_grid"]))
    fit_ids = sorted(train)
    fit_rows = [row[c] for c in fit_ids]
    train_set = set(train)
    pool = [int(c) for c in eligible_ids if int(c) not in train_set]
    pool_rows = [row[c] for c in pool]
    if np.any(final[fit_rows] <= 0):
        raise StopRun("an epoch-50 validation cross-entropy of a training config is not positive; its log is undefined")
    target = np.log(final[fit_rows])

    def regressor():
        return GradientBoostingRegressor(**r["model_params"])

    full = regressor().fit(features(data.hp[fit_rows], data.val[fit_rows], data.train[fit_rows], k, names, log_scale),
                           target)
    predicted = full.predict(features(data.hp[pool_rows], data.val[pool_rows], data.train[pool_rows], k, names,
                                      log_scale))
    config = regressor().fit(hp_features(data.hp[fit_rows], names, log_scale), target)
    config_pred = config.predict(hp_features(data.hp[pool_rows], names, log_scale))
    param_tau = float(kendalltau(data.model_parameters[fit_rows], final[fit_rows])[0])
    sign = -1.0 if param_tau < 0 else 1.0
    epoch_k = epoch_k_values(data.val[pool_rows], k)
    return Referee(k=k, k_taus=k_taus, k_select_ids=select, train_ids=train, pool=pool,
                   predicted=dict(zip(pool, map(float, predicted))), config_only=dict(zip(pool, map(float, config_pred))),
                   epoch_k=dict(zip(pool, map(float, epoch_k))), param_sign=sign, param_tau_train=param_tau,
                   param_score={c: sign * float(data.model_parameters[row[c]]) for c in pool})
