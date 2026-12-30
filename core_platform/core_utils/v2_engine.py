"""V2 Core Engine: purged expanding OOS schedule, Contestant B (Ridge + shallow GBDT),
Contestant C track priors, and conservative lightweight mathematical referee.

100% pure NumPy + PyTorch (zero scipy/sklearn/lightgbm dependencies), 100% JSON-serializable,
and strictly zero look-ahead.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from core_platform.core_utils.validation import _average_rank_1d, rank_average_scores


def _date_idx(dates: list[str], target: str, is_end: bool = False) -> int:
    if is_end:
        idxs = [i for i, d in enumerate(dates) if d <= target]
        return idxs[-1] if idxs else len(dates) - 1
    idxs = [i for i, d in enumerate(dates) if d >= target]
    return idxs[0] if idxs else 0


def build_expanding_oos_schedule(
    dates: list[str],
    train_start: str,
    oos_years: tuple[int, ...] = (2024, 2025, 2026),
    purge_days: int = 21,
    n_internal_folds: int = 3,
    min_internal_train_bars: int = 120,
    min_fit_bars: int = 260,
) -> list[dict[str, Any]]:
    """Build annual purged expanding OOS schedule for true multi-year Walk-Forward evaluation.

    For each OOS year Y:
      - `fit_e <= test_s - purge_days - 1` so forward targets inside `[fit_s, fit_e]`
        never touch a single bar of OOS year Y.
      - `internal_folds` are trailing annual sub-folds strictly inside `[fit_s, fit_e]`,
        used by the lightweight referee to score A/B/C with zero blind-test peeking.
    """
    fit_s = _date_idx(dates, train_start, is_end=False)
    schedule: list[dict[str, Any]] = []
    for yr in oos_years:
        ys, ye = f"{yr}-01-01", f"{yr}-12-31"
        in_yr = [i for i, d in enumerate(dates) if ys <= d <= ye]
        if len(in_yr) < 20:
            continue
        test_s, test_e = in_yr[0], in_yr[-1]
        fit_e = test_s - int(purge_days) - 1
        if fit_e <= fit_s + int(min_fit_bars):
            continue

        internal_folds: list[dict[str, Any]] = []
        for off in range(n_internal_folds, 0, -1):
            i_yr = yr - off
            i_idxs = [i for i, d in enumerate(dates) if f"{i_yr}-01-01" <= d <= f"{i_yr}-12-31" and i <= fit_e]
            if len(i_idxs) < 40:
                continue
            ivs, ive = i_idxs[0], i_idxs[-1]
            ite = ivs - int(purge_days) - 1
            if ite <= fit_s + int(min_internal_train_bars):
                continue
            internal_folds.append({
                "name": f"IN-{i_yr}",
                "train_s": fit_s,
                "train_e": ite,
                "val_s": ivs,
                "val_e": ive,
                "val_start_date": dates[ivs],
                "val_end_date": dates[ive],
            })
        if not internal_folds:
            continue

        schedule.append({
            "year": int(yr),
            "fit_s": int(fit_s),
            "fit_e": int(fit_e),
            "fit_end_date": dates[fit_e],
            "test_s": int(test_s),
            "test_e": int(test_e),
            "test_start_date": dates[test_s],
            "test_end_date": dates[test_e],
            "internal_folds": internal_folds,
        })
    return schedule


def build_live_fit_spec(
    dates: list[str],
    train_start: str,
    purge_days: int = 21,
    n_internal_folds: int = 3,
    min_internal_train_bars: int = 120,
) -> dict[str, Any]:
    """Build the latest deployment fit window strictly <= `len(dates) - 1 - purge_days`."""
    fit_s = _date_idx(dates, train_start, is_end=False)
    fit_e = max(fit_s + 260, len(dates) - 1 - int(purge_days))
    last_yr = int(dates[fit_e][:4])
    internal_folds: list[dict[str, Any]] = []
    for yr in range(last_yr - n_internal_folds + 1, last_yr + 1):
        idxs = [i for i, d in enumerate(dates) if f"{yr}-01-01" <= d <= f"{yr}-12-31" and i <= fit_e]
        if len(idxs) < 40:
            continue
        ivs, ive = idxs[0], idxs[-1]
        ite = ivs - int(purge_days) - 1
        if ite <= fit_s + int(min_internal_train_bars):
            continue
        internal_folds.append({
            "name": f"LIVE-IN-{yr}",
            "train_s": fit_s,
            "train_e": ite,
            "val_s": ivs,
            "val_e": ive,
            "val_start_date": dates[ivs],
            "val_end_date": dates[ive],
        })
    return {
        "year": last_yr,
        "fit_s": int(fit_s),
        "fit_e": int(fit_e),
        "fit_end_date": dates[fit_e],
        "internal_folds": internal_folds,
    }


def compute_forward_rank_target(
    hfq_open: np.ndarray,
    tradable_mask: np.ndarray,
    horizons: tuple[int, ...] = (10,),
    weights: tuple[float, ...] = (1.0,),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly forward open-to-open cross-sectional rank target in [-0.5, +0.5].

    Signal at close `t` enters at `open[t+1]` and exits at `open[t+1+h]`.
    `valid_target_mask[:, t]` is False when `t + 1 + max_h >= T`.
    """
    ho = np.asarray(hfq_open, dtype=np.float64)
    mask = np.asarray(tradable_mask, dtype=bool)
    n, t_len = ho.shape
    w_sum = max(float(sum(weights)), 1e-9)
    ws = [float(w) / w_sum for w in weights]
    max_h = max(int(h) for h in horizons)

    target = np.zeros((n, t_len), dtype=np.float64)
    valid_tmask = np.zeros((n, t_len), dtype=bool)

    for h, wh in zip(horizons, ws):
        h_i = int(h)
        if t_len <= h_i + 1:
            continue
        end_t = t_len - 1 - h_i
        p0 = ho[:, 1 : end_t + 1]
        p1 = ho[:, 1 + h_i : end_t + 1 + h_i]
        ok = (p0 > 0) & (p1 > 0) & np.isfinite(p0) & np.isfinite(p1) & mask[:, :end_t]
        fwd = np.zeros((n, end_t), dtype=np.float64)
        fwd[ok] = np.clip(p1[ok] / p0[ok] - 1.0, -0.50, 0.80)
        for t in range(end_t):
            m = ok[:, t]
            if int(m.sum()) < 3:
                continue
            rk = _average_rank_1d(fwd[m, t]) - 0.5
            target[m, t] += wh * rk
            if h_i == max_h:
                valid_tmask[m, t] = True

    if len(horizons) > 1:
        # Ensure ALL horizons had valid entry/exit prices for a row to be flagged valid
        all_ok = mask.copy()
        for h in horizons:
            h_i = int(h)
            end_t = max(0, t_len - 1 - h_i)
            all_ok[:, end_t:] = False
            if end_t > 0:
                p0 = ho[:, 1 : end_t + 1]
                p1 = ho[:, 1 + h_i : end_t + 1 + h_i]
                all_ok[:, :end_t] &= (p0 > 0) & (p1 > 0) & np.isfinite(p0) & np.isfinite(p1)
        valid_tmask = all_ok
        # Clear incomplete horizon entries
        target[~valid_tmask] = 0.0
    return target, valid_tmask


def _extract_panel_xy(
    feat_np: np.ndarray,
    mask_np: np.ndarray,
    target_np: np.ndarray,
    valid_tmask: np.ndarray,
    fit_s: int,
    fit_e: int,
    half_life_days: float = 900.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten valid [N, F, T] observations inside [fit_s, fit_e] into (X, y, weights, t_idx)."""
    s0 = max(0, int(fit_s))
    e0 = min(feat_np.shape[2] - 1, int(fit_e))
    if e0 < s0:
        f_dim = feat_np.shape[1]
        return np.zeros((0, f_dim)), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int32)

    m_sub = mask_np[:, s0 : e0 + 1] & valid_tmask[:, s0 : e0 + 1]  # [N, L]
    n_idx, rel_t = np.where(m_sub)
    if len(n_idx) == 0:
        f_dim = feat_np.shape[1]
        return np.zeros((0, f_dim)), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int32)
    t_abs = s0 + rel_t
    X = np.nan_to_num(feat_np[n_idx, :, t_abs].astype(np.float64), nan=0.0, posinf=3.5, neginf=-3.5)
    y = np.nan_to_num(target_np[n_idx, t_abs].astype(np.float64), nan=0.0, posinf=0.5, neginf=-0.5)
    age = (e0 - t_abs).astype(np.float64)
    w = np.exp(-np.log(2.0) * age / max(float(half_life_days), 60.0))
    return X, y, w, t_abs.astype(np.int32)


def _solve_ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    w_sum = max(float(w.sum()), 1e-12)
    wn = w / w_sum
    x_mean = np.sum(X * wn[:, None], axis=0)
    y_mean = float(np.sum(y * wn))
    Xc = X - x_mean[None, :]
    yc = y - y_mean
    # Scale penalty proportionally to effective sample count scale for stable alpha grid
    xtwx = (Xc * wn[:, None]).T @ Xc
    xtwy = (Xc * wn[:, None]).T @ yc
    scale_alpha = float(alpha) / max(w_sum, 1.0)
    reg = np.eye(X.shape[1], dtype=np.float64) * max(scale_alpha, 1e-8)
    coef = np.linalg.solve(xtwx + reg, xtwy)
    intercept = float(y_mean - np.dot(x_mean, coef))
    return intercept, coef


def _mean_daily_ic(preds: np.ndarray, y: np.ndarray, t_arr: np.ndarray) -> float:
    if len(preds) == 0:
        return -1.0
    _, inv = np.unique(t_arr, return_inverse=True)
    n_g = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n_g).astype(np.float64)
    sx = np.bincount(inv, weights=preds, minlength=n_g)
    sy = np.bincount(inv, weights=y, minlength=n_g)
    sxx = np.bincount(inv, weights=preds * preds, minlength=n_g)
    syy = np.bincount(inv, weights=y * y, minlength=n_g)
    sxy = np.bincount(inv, weights=preds * y, minlength=n_g)
    valid = cnt >= 4.0
    if not np.any(valid):
        return -1.0
    c = cnt[valid]
    vx = sxx[valid] / c - (sx[valid] / c) ** 2
    vy = syy[valid] / c - (sy[valid] / c) ** 2
    cov = sxy[valid] / c - (sx[valid] / c) * (sy[valid] / c)
    ok = (vx > 1e-18) & (vy > 1e-18)
    if not np.any(ok):
        return -1.0
    ics = cov[ok] / np.sqrt(vx[ok] * vy[ok])
    ics = ics[np.isfinite(ics)]
    return float(np.mean(ics)) if len(ics) else -1.0


def fit_ridge_panel(
    feat_np: np.ndarray,
    mask_np: np.ndarray,
    target_np: np.ndarray,
    valid_tmask: np.ndarray,
    fit_s: int,
    fit_e: int,
    feature_names: tuple[str, ...] | list[str],
    alphas: tuple[float, ...] = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0),
    purge_days: int = 21,
    half_life_days: float = 900.0,
) -> dict[str, Any]:
    """Closed-form time-decayed Ridge regression with purged internal temporal alpha selection."""
    X, y, w, t_arr = _extract_panel_xy(feat_np, mask_np, target_np, valid_tmask, fit_s, fit_e, half_life_days=half_life_days)
    f_dim = feat_np.shape[1]
    if len(X) < 40:
        return {"alpha": float(alphas[-1]), "intercept": 0.0, "coef": [0.0] * f_dim, "feature_names": list(feature_names)}

    span = int(fit_e - fit_s)
    val_cut = fit_s + int(span * 0.78)
    tr_cut = val_cut - int(purge_days)
    tr_sel = t_arr <= tr_cut
    va_sel = t_arr >= val_cut

    best_alpha = float(alphas[2] if len(alphas) > 2 else alphas[0])
    if int(tr_sel.sum()) >= 30 and int(va_sel.sum()) >= 20:
        best_ic = -1e9
        for a in alphas:
            b0, cf = _solve_ridge(X[tr_sel], y[tr_sel], w[tr_sel], float(a))
            p_va = X[va_sel] @ cf + b0
            ic = _mean_daily_ic(p_va, y[va_sel], t_arr[va_sel])
            if ic > best_ic:
                best_ic = ic
                best_alpha = float(a)

    intercept, coef = _solve_ridge(X, y, w, best_alpha)
    return {
        "alpha": float(best_alpha),
        "intercept": round(float(intercept), 8),
        "coef": [round(float(c), 8) for c in coef],
        "feature_names": list(feature_names),
    }


def predict_ridge_panel(model_dict: dict[str, Any], feat_np: np.ndarray) -> np.ndarray:
    coef = np.asarray(model_dict["coef"], dtype=np.float64)
    intercept = float(model_dict["intercept"])
    f_clean = np.nan_to_num(feat_np.astype(np.float64), nan=0.0, posinf=3.5, neginf=-3.5)
    # [N, F, T] dot F -> [N, T]
    return np.tensordot(f_clean, coef, axes=([1], [0])) + intercept


class ShallowGBDTRegressor:
    """Fast pure-NumPy histogram GBDT (max_depth=2) with 100% JSON serialization."""

    def __init__(
        self,
        n_estimators: int = 25,
        max_depth: int = 2,
        learning_rate: float = 0.06,
        reg_lambda: float = 25.0,
        min_child_samples: int = 60,
        n_bins: int = 16,
        subsample: float = 0.8,
        colsample: float = 0.75,
        seed: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.reg_lambda = float(reg_lambda)
        self.min_child_samples = int(min_child_samples)
        self.n_bins = int(n_bins)
        self.subsample = float(subsample)
        self.colsample = float(colsample)
        self.seed = int(seed)
        self.base_score: float = 0.0
        self.trees: list[dict[str, Any]] = []

    def _find_best_split(
        self,
        X_bins: np.ndarray,
        thresholds: list[np.ndarray],
        g: np.ndarray,
        w: np.ndarray,
        feat_idxs: np.ndarray,
    ) -> tuple[int, float, float, float, float]:
        g_tot = float(g.sum())
        w_tot = float(w.sum())
        parent_score = (g_tot * g_tot) / (w_tot + self.reg_lambda)
        best_gain = 1e-8
        best_feat = -1
        best_thr = 0.0
        best_lv = 0.0
        best_rv = 0.0
        n_tot = len(g)
        min_child = min(self.min_child_samples, max(8, n_tot // 5))

        for fi in feat_idxs:
            thrs = thresholds[fi]
            k_bins = len(thrs) + 1
            if k_bins <= 1:
                continue
            b_col = X_bins[:, fi]
            cnt_h = np.bincount(b_col, minlength=k_bins)
            g_h = np.bincount(b_col, weights=g, minlength=k_bins)
            w_h = np.bincount(b_col, weights=w, minlength=k_bins)

            c_l = np.cumsum(cnt_h[:-1])
            c_r = n_tot - c_l
            g_l = np.cumsum(g_h[:-1])
            w_l = np.cumsum(w_h[:-1])
            g_r = g_tot - g_l
            w_r = w_tot - w_l

            valid = (c_l >= min_child) & (c_r >= min_child)
            if not np.any(valid):
                continue
            gains = (
                (g_l * g_l) / (w_l + self.reg_lambda)
                + (g_r * g_r) / (w_r + self.reg_lambda)
                - parent_score
            )
            gains = np.where(valid, gains, -1.0)
            bi = int(np.argmax(gains))
            if gains[bi] > best_gain:
                best_gain = float(gains[bi])
                best_feat = int(fi)
                best_thr = float(thrs[bi])
                best_lv = float(g_l[bi] / (w_l[bi] + self.reg_lambda))
                best_rv = float(g_r[bi] / (w_r[bi] + self.reg_lambda))
        return best_feat, best_thr, best_lv, best_rv, best_gain

    def _find_best_split_cuda(
        self,
        X_bins_t: torch.Tensor,
        thresholds: list[np.ndarray],
        g_t: torch.Tensor,
        w_t: torch.Tensor,
        feat_idxs: np.ndarray,
    ) -> tuple[int, float, float, float, float]:
        """Parallel multi-feature histogram split finder via single flattened CUDA torch.bincount."""
        dev = g_t.device
        n_tot = int(g_t.numel())
        min_child = min(self.min_child_samples, max(8, n_tot // 5))
        g_tot = g_t.sum()
        w_tot = w_t.sum()
        parent_score = (g_tot * g_tot) / (w_tot + self.reg_lambda)

        k_max = self.n_bins
        f_idx_t = torch.as_tensor(feat_idxs, dtype=torch.long, device=dev)
        f_sub = len(feat_idxs)
        b_sub = X_bins_t[:, f_idx_t].transpose(0, 1).contiguous()  # [F_sub, N]
        offsets = (torch.arange(f_sub, device=dev, dtype=torch.long) * k_max).unsqueeze(1)
        flat_bins = (b_sub + offsets).reshape(-1)
        total_slots = f_sub * k_max
        cnt_h = torch.bincount(flat_bins, minlength=total_slots).view(f_sub, k_max).to(torch.float64)
        g_h = torch.bincount(flat_bins, weights=g_t.unsqueeze(0).expand(f_sub, n_tot).reshape(-1), minlength=total_slots).view(f_sub, k_max)
        w_h = torch.bincount(flat_bins, weights=w_t.unsqueeze(0).expand(f_sub, n_tot).reshape(-1), minlength=total_slots).view(f_sub, k_max)

        c_l = torch.cumsum(cnt_h[:, :-1], dim=1)
        c_r = float(n_tot) - c_l
        g_l = torch.cumsum(g_h[:, :-1], dim=1)
        w_l = torch.cumsum(w_h[:, :-1], dim=1)
        g_r = g_tot - g_l
        w_r = w_tot - w_l

        max_thr_len = torch.tensor([len(thresholds[int(fi)]) for fi in feat_idxs], device=dev, dtype=torch.long).unsqueeze(1)
        col_pos = torch.arange(k_max - 1, device=dev, dtype=torch.long).unsqueeze(0)
        valid = (col_pos < max_thr_len) & (c_l >= float(min_child)) & (c_r >= float(min_child))
        gains = (g_l * g_l) / (w_l + self.reg_lambda) + (g_r * g_r) / (w_r + self.reg_lambda) - parent_score
        gains = torch.where(valid, gains, torch.full_like(gains, -1.0))
        flat_best = int(torch.argmax(gains).item())
        s_i = flat_best // (k_max - 1)
        bi = flat_best % (k_max - 1)
        best_gain = float(gains[s_i, bi].item())
        if best_gain <= 1e-8:
            return -1, 0.0, 0.0, 0.0, 0.0
        best_feat = int(feat_idxs[s_i])
        best_thr = float(thresholds[best_feat][bi])
        best_lv = float((g_l[s_i, bi] / (w_l[s_i, bi] + self.reg_lambda)).item())
        best_rv = float((g_r[s_i, bi] / (w_r[s_i, bi] + self.reg_lambda)).item())
        return best_feat, best_thr, best_lv, best_rv, best_gain

    def _build_node(
        self,
        X_raw: np.ndarray,
        X_bins: np.ndarray,
        thresholds: list[np.ndarray],
        g: np.ndarray,
        w: np.ndarray,
        feat_idxs: np.ndarray,
        depth: int,
        X_bins_t: torch.Tensor | None = None,
        g_t: torch.Tensor | None = None,
        w_t: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        leaf_val = float(g.sum() / (w.sum() + self.reg_lambda))
        if depth >= self.max_depth or len(g) < max(16, 2 * min(self.min_child_samples, max(8, len(g) // 4))):
            return {"leaf": round(leaf_val, 8)}

        if X_bins_t is not None and g_t is not None and w_t is not None:
            fi, thr, _, _, gain = self._find_best_split_cuda(X_bins_t, thresholds, g_t, w_t, feat_idxs)
        else:
            fi, thr, _, _, gain = self._find_best_split(X_bins, thresholds, g, w, feat_idxs)
        if fi < 0 or gain <= 1e-8:
            return {"leaf": round(leaf_val, 8)}
        left_m = X_raw[:, fi] <= thr
        right_m = ~left_m
        if not np.any(left_m) or not np.any(right_m):
            return {"leaf": round(leaf_val, 8)}
        if X_bins_t is not None and g_t is not None and w_t is not None:
            lm_t = torch.from_numpy(left_m).to(X_bins_t.device)
            rm_t = ~lm_t
            return {
                "f": int(fi),
                "thr": round(float(thr), 8),
                "l": self._build_node(X_raw[left_m], X_bins[left_m], thresholds, g[left_m], w[left_m], feat_idxs, depth + 1, X_bins_t[lm_t], g_t[lm_t], w_t[lm_t]),
                "r": self._build_node(X_raw[right_m], X_bins[right_m], thresholds, g[right_m], w[right_m], feat_idxs, depth + 1, X_bins_t[rm_t], g_t[rm_t], w_t[rm_t]),
            }
        return {
            "f": int(fi),
            "thr": round(float(thr), 8),
            "l": self._build_node(X_raw[left_m], X_bins[left_m], thresholds, g[left_m], w[left_m], feat_idxs, depth + 1),
            "r": self._build_node(X_raw[right_m], X_bins[right_m], thresholds, g[right_m], w[right_m], feat_idxs, depth + 1),
        }

    @staticmethod
    def _eval_node_vec(node: dict[str, Any], X: np.ndarray) -> np.ndarray:
        if "leaf" in node:
            return np.full(X.shape[0], float(node["leaf"]), dtype=np.float64)
        left_m = X[:, int(node["f"])] <= float(node["thr"])
        out = np.empty(X.shape[0], dtype=np.float64)
        if np.any(left_m):
            out[left_m] = ShallowGBDTRegressor._eval_node_vec(node["l"], X[left_m])
        if np.any(~left_m):
            out[~left_m] = ShallowGBDTRegressor._eval_node_vec(node["r"], X[~left_m])
        return out

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        device: str | torch.device | None = None,
    ) -> "ShallowGBDTRegressor":
        rng = np.random.default_rng(self.seed)
        X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=3.5, neginf=-3.5)
        y = np.nan_to_num(np.asarray(y, dtype=np.float64), nan=0.0, posinf=0.5, neginf=-0.5)
        n_rows, n_feat = X.shape
        w = np.ones(n_rows, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        self.base_score = float(np.sum(y * w) / max(float(w.sum()), 1e-12))
        self.trees = []
        if n_rows < 32 or n_feat == 0:
            return self

        # Strictly training-only quantile bin thresholds
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        thresholds: list[np.ndarray] = []
        X_bins = np.zeros((n_rows, n_feat), dtype=np.int32)
        for fi in range(n_feat):
            th = np.unique(np.quantile(X[:, fi], qs))
            thresholds.append(th)
            if len(th) > 0:
                X_bins[:, fi] = np.searchsorted(th, X[:, fi], side="right")

        use_cuda = False
        cuda_dev: torch.device | None = None
        if device is not None:
            cand = torch.device(device)
            if cand.type == "cuda" and torch.cuda.is_available():
                use_cuda = True
                cuda_dev = cand
        X_bins_all_t = torch.from_numpy(X_bins.astype(np.int64)).to(cuda_dev) if use_cuda else None
        w_all_t = torch.from_numpy(w).to(cuda_dev, dtype=torch.float64) if use_cuda else None

        preds = np.full(n_rows, self.base_score, dtype=np.float64)
        row_k = max(24, int(n_rows * self.subsample))
        col_k = max(1, int(round(n_feat * self.colsample)))

        for _ in range(self.n_estimators):
            r_idx = rng.choice(n_rows, size=min(row_k, n_rows), replace=False) if row_k < n_rows else np.arange(n_rows)
            c_idx = rng.choice(n_feat, size=min(col_k, n_feat), replace=False) if col_k < n_feat else np.arange(n_feat)
            # Negative gradient of 0.5 * w * (y - pred)^2 is w * (y - pred), hessian = w
            g_sub = (y[r_idx] - preds[r_idx]) * w[r_idx]
            if use_cuda and X_bins_all_t is not None and w_all_t is not None:
                r_t = torch.from_numpy(r_idx).to(cuda_dev, dtype=torch.long)
                g_t = torch.from_numpy(g_sub).to(cuda_dev, dtype=torch.float64)
                tree = self._build_node(X[r_idx], X_bins[r_idx], thresholds, g_sub, w[r_idx], c_idx, depth=0, X_bins_t=X_bins_all_t[r_t], g_t=g_t, w_t=w_all_t[r_t])
            else:
                tree = self._build_node(X[r_idx], X_bins[r_idx], thresholds, g_sub, w[r_idx], c_idx, depth=0)
            self.trees.append(tree)
            preds += self.learning_rate * self._eval_node_vec(tree, X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=3.5, neginf=-3.5)
        out = np.full(X.shape[0], self.base_score, dtype=np.float64)
        for tree in self.trees:
            out += self.learning_rate * self._eval_node_vec(tree, X)
        return out

    def predict_panel(self, feat_np: np.ndarray) -> np.ndarray:
        n, f_dim, t_len = feat_np.shape
        flat = np.transpose(feat_np, (0, 2, 1)).reshape(n * t_len, f_dim)
        preds = self.predict(flat)
        return preds.reshape(n, t_len)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "reg_lambda": self.reg_lambda,
            "min_child_samples": self.min_child_samples,
            "n_bins": self.n_bins,
            "subsample": self.subsample,
            "colsample": self.colsample,
            "seed": self.seed,
            "base_score": round(self.base_score, 8),
            "trees": self.trees,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShallowGBDTRegressor":
        obj = cls(
            n_estimators=int(data.get("n_estimators", 25)),
            max_depth=int(data.get("max_depth", 2)),
            learning_rate=float(data.get("learning_rate", 0.06)),
            reg_lambda=float(data.get("reg_lambda", 25.0)),
            min_child_samples=int(data.get("min_child_samples", 60)),
            n_bins=int(data.get("n_bins", 16)),
            subsample=float(data.get("subsample", 0.8)),
            colsample=float(data.get("colsample", 0.75)),
            seed=int(data.get("seed", 42)),
        )
        obj.base_score = float(data.get("base_score", 0.0))
        obj.trees = list(data.get("trees", []))
        return obj


class ContestantBModel:
    """Regularized multi-factor ML contestant: Ridge + bagged shallow GBDT (pure JSON!)."""

    def __init__(
        self,
        ridge: dict[str, Any],
        gbdt: ShallowGBDTRegressor | None = None,
        ridge_weight: float = 0.60,
        gbdt_bags: list[ShallowGBDTRegressor] | None = None,
    ) -> None:
        self.ridge = ridge
        if gbdt_bags is not None and len(gbdt_bags) > 0:
            self.gbdt_bags = list(gbdt_bags)
        elif gbdt is not None:
            self.gbdt_bags = [gbdt]
        else:
            raise ValueError("ContestantBModel requires gbdt or gbdt_bags")
        self.gbdt = self.gbdt_bags[0]
        self.ridge_weight = float(ridge_weight)

    @classmethod
    def fit(
        cls,
        feat_np: np.ndarray,
        mask_np: np.ndarray,
        target_np: np.ndarray,
        valid_tmask: np.ndarray,
        fit_s: int,
        fit_e: int,
        feature_names: tuple[str, ...] | list[str],
        purge_days: int = 21,
        seed: int = 42,
        half_life_days: float = 900.0,
        device: str | torch.device | None = None,
        n_bags: int = 3,
    ) -> "ContestantBModel":
        ridge = fit_ridge_panel(
            feat_np, mask_np, target_np, valid_tmask, fit_s, fit_e, feature_names,
            purge_days=purge_days, half_life_days=half_life_days,
        )
        X, y, w, t_arr = _extract_panel_xy(feat_np, mask_np, target_np, valid_tmask, fit_s, fit_e, half_life_days=half_life_days)
        n_bags_i = max(1, int(n_bags))

        # Purged internal temporal selection of Ridge vs GBDT blend weight
        ridge_weight = 0.60
        span = int(fit_e - fit_s)
        val_cut = fit_s + int(span * 0.78)
        tr_cut = val_cut - int(purge_days)
        tr_sel = t_arr <= tr_cut
        va_sel = t_arr >= val_cut
        if int(tr_sel.sum()) >= 60 and int(va_sel.sum()) >= 30:
            b0_in, cf_in = _solve_ridge(X[tr_sel], y[tr_sel], w[tr_sel], float(ridge["alpha"]))
            pr_va = X[va_sel] @ cf_in + b0_in
            g_in = ShallowGBDTRegressor(
                n_estimators=20, max_depth=2, learning_rate=0.055,
                reg_lambda=30.0, min_child_samples=60, n_bins=16,
                subsample=0.8, colsample=0.75, seed=seed + 991,
            )
            g_in.fit(X[tr_sel], y[tr_sel], sample_weight=w[tr_sel], device=device)
            pg_va = g_in.predict(X[va_sel])
            pr_s = float(np.std(pr_va)) + 1e-8
            pg_s = float(np.std(pg_va)) + 1e-8
            pr_z = (pr_va - float(np.mean(pr_va))) / pr_s
            pg_z = (pg_va - float(np.mean(pg_va))) / pg_s
            best_ic = -1e9
            for rw in (0.35, 0.50, 0.65, 0.80):
                ic = _mean_daily_ic(rw * pr_z + (1.0 - rw) * pg_z, y[va_sel], t_arr[va_sel])
                if ic > best_ic:
                    best_ic = ic
                    ridge_weight = float(rw)

        gbdt_bags: list[ShallowGBDTRegressor] = []
        for b in range(n_bags_i):
            gbdt_b = ShallowGBDTRegressor(
                n_estimators=20, max_depth=2, learning_rate=0.055,
                reg_lambda=30.0, min_child_samples=60, n_bins=16,
                subsample=0.8, colsample=0.75, seed=int(seed) + 17 * b,
            )
            gbdt_b.fit(X, y, sample_weight=w, device=device)
            gbdt_bags.append(gbdt_b)
        return cls(ridge=ridge, gbdt=gbdt_bags[0], ridge_weight=ridge_weight, gbdt_bags=gbdt_bags)

    def predict_rank_matrix(self, feat_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        r_mat = predict_ridge_panel(self.ridge, feat_np)
        g_mat = np.mean([g.predict_panel(feat_np) for g in self.gbdt_bags], axis=0)
        rk_r = rank_average_scores([r_mat], mask_np)
        rk_g = rank_average_scores([g_mat], mask_np)
        blend = self.ridge_weight * rk_r + (1.0 - self.ridge_weight) * rk_g
        return rank_average_scores([blend], mask_np)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "ridge_plus_shallow_gbdt_v2",
            "ridge_weight": self.ridge_weight,
            "ridge": self.ridge,
            "gbdt": self.gbdt_bags[0].to_dict(),
            "gbdt_bags": [g.to_dict() for g in self.gbdt_bags],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContestantBModel":
        bags_raw = data.get("gbdt_bags")
        if bags_raw:
            bags = [ShallowGBDTRegressor.from_dict(g) for g in bags_raw]
        else:
            bags = [ShallowGBDTRegressor.from_dict(data["gbdt"])]
        return cls(
            ridge=dict(data["ridge"]),
            gbdt=bags[0],
            ridge_weight=float(data.get("ridge_weight", 0.60)),
            gbdt_bags=bags,
        )


def compute_forward_1d_target(
    hfq_open_1d: np.ndarray,
    horizon: int = 10,
    horizons: tuple[int, ...] | None = None,
    weights: tuple[float, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly forward open-to-open return target for 1D timing tracks (e.g., Gold).

    Supports both legacy single `horizon` and multi-horizon `(horizons, weights)` blend.
    Signal at close `t` enters at `open[t+1]` and exits at `open[t+1+h]`.
    `valid[t]` is False when any horizon `t + 1 + h >= T` or prices invalid.
    """
    ho = np.asarray(hfq_open_1d, dtype=np.float64).reshape(-1)
    t_len = len(ho)
    if horizons is None:
        hs = (int(horizon),)
        ws = (1.0,)
    else:
        hs = tuple(int(h) for h in horizons)
        if weights is None:
            ws = tuple(1.0 / len(hs) for _ in hs)
        else:
            w_sum = max(float(sum(weights)), 1e-9)
            ws = tuple(float(w) / w_sum for w in weights)

    target = np.zeros(t_len, dtype=np.float64)
    all_valid = np.ones(t_len, dtype=bool)
    for h_i, w_i in zip(hs, ws):
        if t_len <= h_i + 1:
            return np.zeros(t_len, dtype=np.float64), np.zeros(t_len, dtype=bool)
        end_t = t_len - 1 - h_i
        p0 = ho[1 : end_t + 1]
        p1 = ho[1 + h_i : end_t + 1 + h_i]
        ok = (p0 > 0) & (p1 > 0) & np.isfinite(p0) & np.isfinite(p1)
        part = np.zeros(t_len, dtype=np.float64)
        part[:end_t][ok] = np.clip(p1[ok] / p0[ok] - 1.0, -0.35, 0.50)
        target += w_i * part
        valid_h = np.zeros(t_len, dtype=bool)
        valid_h[:end_t] = ok
        all_valid &= valid_h
    target[~all_valid] = 0.0
    return target, all_valid


def _extract_1d_xy(
    feat_np: np.ndarray,
    target_1d: np.ndarray,
    valid_tmask_1d: np.ndarray,
    fit_s: int,
    fit_e: int,
    half_life_days: float = 900.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f_arr = np.asarray(feat_np, dtype=np.float64)
    f_2d = f_arr[0].T if f_arr.ndim == 3 else f_arr.T  # [T, F]
    t_len, f_dim = f_2d.shape
    s0 = max(0, int(fit_s))
    e0 = min(t_len - 1, int(fit_e))
    if e0 < s0:
        return np.zeros((0, f_dim)), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int32)
    rel_ok = np.where(valid_tmask_1d[s0 : e0 + 1])[0]
    if len(rel_ok) == 0:
        return np.zeros((0, f_dim)), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int32)
    t_abs = s0 + rel_ok
    X = np.nan_to_num(f_2d[t_abs, :], nan=0.0, posinf=4.0, neginf=-4.0)
    y = np.nan_to_num(target_1d[t_abs], nan=0.0, posinf=0.5, neginf=-0.35)
    age = (e0 - t_abs).astype(np.float64)
    w = np.exp(-np.log(2.0) * age / max(float(half_life_days), 60.0))
    return X, y, w, t_abs.astype(np.int32)


def _scalar_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 10 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return -1.0
    c = float(np.corrcoef(a, b)[0, 1])
    return c if np.isfinite(c) else -1.0


class ContestantB1DModel:
    """1D timing Contestant B: Ridge + bagged shallow GBDT, pure JSON, zero look-ahead."""

    def __init__(
        self,
        ridge: dict[str, Any],
        gbdt: ShallowGBDTRegressor | None = None,
        ridge_weight: float = 0.65,
        norm_stats: dict[str, float] | None = None,
        gbdt_bags: list[ShallowGBDTRegressor] | None = None,
    ) -> None:
        self.ridge = ridge
        if gbdt_bags is not None and len(gbdt_bags) > 0:
            self.gbdt_bags = list(gbdt_bags)
        elif gbdt is not None:
            self.gbdt_bags = [gbdt]
        else:
            raise ValueError("ContestantB1DModel requires gbdt or gbdt_bags")
        self.gbdt = self.gbdt_bags[0]
        self.ridge_weight = float(ridge_weight)
        self.norm_stats = norm_stats or {"r_mean": 0.0, "r_std": 1.0, "g_mean": 0.0, "g_std": 1.0}

    @classmethod
    def fit(
        cls,
        feat_np: np.ndarray,
        target_1d: np.ndarray,
        valid_tmask_1d: np.ndarray,
        fit_s: int,
        fit_e: int,
        feature_names: tuple[str, ...] | list[str],
        alphas: tuple[float, ...] = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0),
        purge_days: int = 21,
        seed: int = 42,
        half_life_days: float = 900.0,
        device: str | torch.device | None = None,
        n_bags: int = 3,
    ) -> "ContestantB1DModel":
        X, y, w, t_arr = _extract_1d_xy(feat_np, target_1d, valid_tmask_1d, fit_s, fit_e, half_life_days=half_life_days)
        f_dim = feat_np.shape[1] if np.asarray(feat_np).ndim == 3 else feat_np.shape[0]
        if len(X) < 50:
            ridge = {"alpha": float(alphas[-1]), "intercept": 0.0, "coef": [0.0] * f_dim, "feature_names": list(feature_names)}
            gbdt = ShallowGBDTRegressor(n_estimators=1, max_depth=1, seed=seed)
            return cls(ridge=ridge, gbdt=gbdt, ridge_weight=0.65, gbdt_bags=[gbdt])

        span = int(fit_e - fit_s)
        val_cut = fit_s + int(span * 0.78)
        tr_cut = val_cut - int(purge_days)
        tr_sel = t_arr <= tr_cut
        va_sel = t_arr >= val_cut
        best_alpha = float(alphas[2] if len(alphas) > 2 else alphas[0])
        ridge_weight = 0.65
        if int(tr_sel.sum()) >= 35 and int(va_sel.sum()) >= 20:
            best_c = -1e9
            for a in alphas:
                b0, cf = _solve_ridge(X[tr_sel], y[tr_sel], w[tr_sel], float(a))
                p_va = X[va_sel] @ cf + b0
                sc = _scalar_corr(p_va, y[va_sel])
                if sc > best_c:
                    best_c = sc
                    best_alpha = float(a)
            # Purged inner selection of Ridge vs GBDT blend weight
            b0_in, cf_in = _solve_ridge(X[tr_sel], y[tr_sel], w[tr_sel], best_alpha)
            pr_va = X[va_sel] @ cf_in + b0_in
            g_in = ShallowGBDTRegressor(
                n_estimators=20, max_depth=2, learning_rate=0.055,
                reg_lambda=30.0, min_child_samples=40, n_bins=12,
                subsample=0.8, colsample=0.75, seed=seed + 991,
            )
            g_in.fit(X[tr_sel], y[tr_sel], sample_weight=w[tr_sel], device=device)
            pg_va = g_in.predict(X[va_sel])
            pr_z = (pr_va - float(np.mean(pr_va))) / (float(np.std(pr_va)) + 1e-8)
            pg_z = (pg_va - float(np.mean(pg_va))) / (float(np.std(pg_va)) + 1e-8)
            best_bc = -1e9
            for rw in (0.35, 0.50, 0.65, 0.80):
                bc = _scalar_corr(rw * pr_z + (1.0 - rw) * pg_z, y[va_sel])
                if bc > best_bc:
                    best_bc = bc
                    ridge_weight = float(rw)

        intercept, coef = _solve_ridge(X, y, w, best_alpha)
        ridge = {
            "alpha": float(best_alpha),
            "intercept": round(float(intercept), 8),
            "coef": [round(float(c), 8) for c in coef],
            "feature_names": list(feature_names),
        }
        n_bags_i = max(1, int(n_bags))
        gbdt_bags: list[ShallowGBDTRegressor] = []
        for b in range(n_bags_i):
            gbdt_b = ShallowGBDTRegressor(
                n_estimators=20, max_depth=2, learning_rate=0.055,
                reg_lambda=30.0, min_child_samples=40, n_bins=12,
                subsample=0.8, colsample=0.75, seed=int(seed) + 17 * b,
            )
            gbdt_b.fit(X, y, sample_weight=w, device=device)
            gbdt_bags.append(gbdt_b)

        r_tr = X @ coef + intercept
        g_tr = np.mean([g.predict(X) for g in gbdt_bags], axis=0)
        norm_stats = {
            "r_mean": round(float(np.mean(r_tr)), 8),
            "r_std": round(float(max(np.std(r_tr), 1e-6)), 8),
            "g_mean": round(float(np.mean(g_tr)), 8),
            "g_std": round(float(max(np.std(g_tr), 1e-6)), 8),
        }
        return cls(ridge=ridge, gbdt=gbdt_bags[0], ridge_weight=ridge_weight, norm_stats=norm_stats, gbdt_bags=gbdt_bags)

    def predict_1d(self, feat_np: np.ndarray) -> np.ndarray:
        f_arr = np.asarray(feat_np, dtype=np.float64)
        f_2d = f_arr[0].T if f_arr.ndim == 3 else f_arr.T  # [T, F]
        f_clean = np.nan_to_num(f_2d, nan=0.0, posinf=4.0, neginf=-4.0)
        coef = np.asarray(self.ridge["coef"], dtype=np.float64)
        intercept = float(self.ridge["intercept"])
        r_raw = f_clean @ coef + intercept
        g_raw = np.mean([g.predict(f_clean) for g in self.gbdt_bags], axis=0)
        ns = self.norm_stats
        r_z = np.clip((r_raw - float(ns["r_mean"])) / max(float(ns["r_std"]), 1e-6), -4.0, 4.0)
        g_z = np.clip((g_raw - float(ns["g_mean"])) / max(float(ns["g_std"]), 1e-6), -4.0, 4.0)
        return self.ridge_weight * r_z + (1.0 - self.ridge_weight) * g_z

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "ridge_plus_shallow_gbdt_1d_v2",
            "ridge_weight": self.ridge_weight,
            "ridge": self.ridge,
            "gbdt": self.gbdt_bags[0].to_dict(),
            "gbdt_bags": [g.to_dict() for g in self.gbdt_bags],
            "norm_stats": self.norm_stats,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContestantB1DModel":
        bags_raw = data.get("gbdt_bags")
        if bags_raw:
            bags = [ShallowGBDTRegressor.from_dict(g) for g in bags_raw]
        else:
            bags = [ShallowGBDTRegressor.from_dict(data["gbdt"])]
        return cls(
            ridge=dict(data["ridge"]),
            gbdt=bags[0],
            ridge_weight=float(data.get("ridge_weight", 0.65)),
            norm_stats=dict(data.get("norm_stats") or {"r_mean": 0.0, "r_std": 1.0, "g_mean": 0.0, "g_std": 1.0}),
            gbdt_bags=bags,
        )


def _causal_zscore_1d(arr: np.ndarray, window: int = 60, min_periods: int = 15) -> np.ndarray:
    x = np.nan_to_num(np.asarray(arr, dtype=np.float64).reshape(-1), nan=0.0, posinf=4.0, neginf=-4.0)
    out = np.zeros_like(x)
    for t in range(len(x)):
        s = max(0, t - window + 1)
        seg = x[s : t + 1]
        if len(seg) < min_periods:
            out[t] = 0.0
            continue
        mu = float(np.mean(seg))
        sd = float(np.std(seg)) + 1e-6
        out[t] = float(np.clip((x[t] - mu) / sd, -4.0, 4.0))
    return out


def blend_contestant_scores_1d(
    scores_dict: dict[str, np.ndarray],
    weights_dict: dict[str, float],
    window: int = 250,
) -> np.ndarray:
    """Strictly causal rolling z-score weighted blend of 1D timing contestants."""
    ref = next(iter(scores_dict.values())).reshape(-1)
    acc = np.zeros_like(ref, dtype=np.float64)
    w_tot = 0.0
    for k, w in weights_dict.items():
        wf = float(w)
        if wf <= 1e-8 or k not in scores_dict:
            continue
        acc += wf * _causal_zscore_1d(scores_dict[k], window=window)
        w_tot += wf
    if w_tot <= 1e-8:
        return _causal_zscore_1d(ref, window=window)
    return acc / w_tot


def blend_target_weights_1d(
    weights_dict: dict[str, np.ndarray],
    referee_weights: dict[str, float],
) -> np.ndarray:
    """Convex blend of causal 1D target exposure arrays in [0, 1] (zero double z-scoring!)."""
    ref = next(iter(weights_dict.values())).reshape(-1)
    acc = np.zeros(len(ref), dtype=np.float64)
    w_tot = 0.0
    for k, rw in referee_weights.items():
        wf = float(rw)
        if wf <= 1e-8 or k not in weights_dict:
            continue
        arr = np.clip(np.nan_to_num(np.asarray(weights_dict[k], dtype=np.float64).reshape(-1), nan=0.0), 0.0, 1.0)
        acc += wf * arr
        w_tot += wf
    if w_tot <= 1e-8:
        return np.clip(np.nan_to_num(ref.astype(np.float64), nan=0.0), 0.0, 1.0)
    return np.clip(acc / w_tot, 0.0, 1.0)


def compute_fold_excess_ir(nav_series: Any, bm_nav_series: Any) -> float:
    """Compute annualized daily excess information ratio clipped to [-3, 3] (strictly causal per fold)."""
    a = np.asarray(nav_series, dtype=np.float64).reshape(-1)
    b = np.asarray(bm_nav_series, dtype=np.float64).reshape(-1)
    ln = min(len(a), len(b))
    if ln < 15:
        return 0.0
    ra = a[1:ln] / np.maximum(a[: ln - 1], 1e-12) - 1.0
    rb = b[1:ln] / np.maximum(b[: ln - 1], 1e-12) - 1.0
    diff = np.nan_to_num(ra - rb, nan=0.0, posinf=0.0, neginf=0.0)
    sd = float(np.std(diff))
    if sd < 1e-7:
        return 0.0
    ir = float(np.mean(diff) / sd * np.sqrt(252.0))
    return float(np.clip(ir, -3.0, 3.0))


def compute_fold_ew_nav(
    px_mat: np.ndarray,
    mask_mat: np.ndarray | None,
    s_idx: int,
    e_idx: int,
) -> np.ndarray:
    """Strictly causal equal-weight universe NAV over [s_idx .. e_idx] (handles 1D [T] or 2D [N, T])."""
    arr = np.asarray(px_mat, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n, t_len = arr.shape
    m = np.ones((n, t_len), dtype=bool) if mask_mat is None else np.asarray(mask_mat, dtype=bool)
    n_days = e_idx - s_idx + 1
    nav = np.ones(max(n_days, 1), dtype=np.float64)
    for k in range(1, n_days):
        t = s_idx + k
        p0 = arr[:, t - 1]
        p1 = arr[:, t]
        ok = m[:, t - 1] & (p0 > 0) & (p1 > 0) & np.isfinite(p0) & np.isfinite(p1)
        if np.any(ok):
            r = float(np.mean(np.clip(p1[ok] / p0[ok] - 1.0, -0.35, 0.50)))
        else:
            r = 0.0
        nav[k] = nav[k - 1] * max(1.0 + r, 0.05)
    return nav


def compute_prior_score_1a(
    feat_np: np.ndarray,
    mask_np: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
) -> np.ndarray:
    """Zero-DOF Track 1A classic quant prior: smooth trend + momentum + Sharpe - vol."""
    idx = {name: i for i, name in enumerate(feature_names)}
    mats = [
        feat_np[:, idx["TREND_SCORE_20"], :],
        feat_np[:, idx["RET_20"], :],
        feat_np[:, idx["SHARPE_20"], :],
        -feat_np[:, idx["VOL_20"], :],
    ]
    return rank_average_scores(mats, mask_np)


def compute_prior_score_1b(
    feat_np: np.ndarray,
    mask_np: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
) -> np.ndarray:
    """Zero-DOF Track 1B sector prior: multi-horizon trend + excess momentum + Sharpe + low drawdown."""
    idx = {name: i for i, name in enumerate(feature_names)}
    mats = [
        feat_np[:, idx["TREND_SCORE_20"], :],
        feat_np[:, idx["TREND_SCORE_60"], :],
        feat_np[:, idx["EXCESS_RET_20"], :],
        feat_np[:, idx["SHARPE_20"], :],
        feat_np[:, idx["DD_20"], :],
    ]
    return rank_average_scores(mats, mask_np)


def compute_prior_score_2(
    feat_np: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
) -> np.ndarray:
    """Zero-DOF Track 2 1D gold macro prior (strictly causal normalized features)."""
    f_arr = np.asarray(feat_np, dtype=np.float64)
    f_2d = f_arr[0] if f_arr.ndim == 3 else f_arr  # [F, T]
    idx = {name: i for i, name in enumerate(feature_names)}
    raw = (
        0.35 * f_2d[idx["GOLD_RET_20"]]
        + 0.30 * f_2d[idx["GOLD_MA_DEV_60"]]
        - 0.15 * f_2d[idx["DXY_CHG_10"]]
        - 0.15 * f_2d[idx["US10Y_CHG_10"]]
        + 0.05 * f_2d[idx["GOLD_OVER_EQUITY"]]
    )
    return np.nan_to_num(raw, nan=0.0, posinf=4.0, neginf=-4.0)


def compute_prior_score_3(
    feat_np: np.ndarray,
    mask_np: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
) -> np.ndarray:
    """Zero-DOF Track 3 classic quant prior: value (EP, BP) + reversal (-RET_5) + low vol + low turnover."""
    idx = {name: i for i, name in enumerate(feature_names)}
    mats = [
        feat_np[:, idx["EP"], :],
        feat_np[:, idx["BP"], :],
        -feat_np[:, idx["RET_5"], :],
        -feat_np[:, idx["VOL_20"], :],
        -feat_np[:, idx["TURNOVER_RATIO"], :],
    ]
    return rank_average_scores(mats, mask_np)


def compute_prior_score_4a(
    feat_np: np.ndarray,
    mask_np: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
) -> np.ndarray:
    """Zero-DOF Track 4A bond duration prior: multi-horizon trend + low drawdown - vol spike."""
    idx = {name: i for i, name in enumerate(feature_names)}
    mats = [
        feat_np[:, idx["RET_120"], :],
        feat_np[:, idx["RET_60"], :],
        feat_np[:, idx["RET_20"], :],
        feat_np[:, idx["DD_20"], :],
        -feat_np[:, idx["VOL_SPIKE"], :],
    ]
    return rank_average_scores(mats, mask_np)


def compute_prior_score_4b(
    feat_np: np.ndarray,
    mask_np: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
) -> np.ndarray:
    """Zero-DOF Track 4B CB defensive prior: double-low + low price + low prem + small scale + catch-up + reversal."""
    idx = {name: i for i, name in enumerate(feature_names)}
    mats = [
        feat_np[:, idx["NEG_DOUBLE_LOW"], :],
        feat_np[:, idx["NEG_CB_PRICE"], :],
        feat_np[:, idx["NEG_PREM_RATE"], :],
        feat_np[:, idx["NEG_LOG_SCALE"], :],
        feat_np[:, idx["CB_VS_STOCK_5"], :],
        -feat_np[:, idx["CB_RET_10"], :],
    ]
    return rank_average_scores(mats, mask_np)


def compute_prior_score_4c(
    feat_np: np.ndarray,
    mask_np: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
) -> np.ndarray:
    """Zero-DOF Track 4C mutual-fund prior: steady medium-term trend - vol."""
    idx = {name: i for i, name in enumerate(feature_names)}
    mats = [
        feat_np[:, idx["RET_60"], :],
        feat_np[:, idx["RET_120"], :],
        feat_np[:, idx["MA_DEV_60"], :],
        -feat_np[:, idx["VOL_60"], :],
    ]
    return rank_average_scores(mats, mask_np)


def compute_prior_score_5a(
    feat_np: np.ndarray,
    mask_np: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
) -> np.ndarray:
    """Zero-DOF Track 5A overseas ETF prior: smooth slope + 20D/60D momentum - vol."""
    idx = {name: i for i, name in enumerate(feature_names)}
    mats = [
        feat_np[:, idx["SLOPE_R2_20"], :],
        feat_np[:, idx["RET_20"], :],
        feat_np[:, idx["RET_60"], :],
        -feat_np[:, idx["VOL_20"], :],
    ]
    return rank_average_scores(mats, mask_np)


def compute_prior_score_5b(
    feat_np: np.ndarray,
    mask_np: np.ndarray,
    feature_names: tuple[str, ...] | list[str],
) -> np.ndarray:
    """Zero-DOF Track 5B all-weather prior: trend + Sharpe - vol - equity correlation."""
    idx = {name: i for i, name in enumerate(feature_names)}
    mats = [
        feat_np[:, idx["SLOPE_R2_20"], :],
        feat_np[:, idx["RET_60"], :],
        feat_np[:, idx["SHARPE_60"], :],
        -feat_np[:, idx["VOL_60"], :],
        -feat_np[:, idx["CORR_TO_EQUITY_60"], :],
    ]
    return rank_average_scores(mats, mask_np)


def compute_referee_weights(
    oof_metrics_by_contestant: dict[str, list[float]],
    prior_weights: tuple[float, float, float] = (0.15, 0.30, 0.55),
    beta: float = 1.5,
    shrink: float = 0.35,
    max_weight: float = 0.65,
    c_soft_floor: float = -0.10,
    oof_excess_ir_by_contestant: dict[str, list[float]] | None = None,
    excess_weight: float = 0.0,
    knockout_floor: float = 0.0,
    max_weight_by_contestant: dict[str, float] | None = None,
    min_diversification_floor: float = 0.0,
    underperform_c_margin: float | None = None,
) -> dict[str, Any]:
    """Conservative lightweight mathematical referee (NO neural meta-model!).

    Reads ONLY out-of-fold post-cost Sharpe ratios (and optional excess IR vs benchmark)
    for contestants A, B, C. Defaults preserve exact legacy behavior when optional
    excess/diversification/underperformance arguments are omitted.
    """
    keys = ("A", "B", "C")
    p_map = {"A": float(prior_weights[0]), "B": float(prior_weights[1]), "C": float(prior_weights[2])}
    ew = float(np.clip(excess_weight, 0.0, 1.0)) if oof_excess_ir_by_contestant is not None else 0.0

    utilities: dict[str, float] = {}
    mean_sh: dict[str, float] = {}
    min_sh: dict[str, float] = {}
    mean_eir: dict[str, float] = {}
    eff_means: dict[str, float] = {}
    survivors: list[str] = []

    for k in keys:
        vals = [float(x) for x in oof_metrics_by_contestant.get(k, []) if np.isfinite(x)]
        if not vals:
            mean_sh[k], min_sh[k], mean_eir[k], eff_means[k], utilities[k] = -1.0, -1.0, 0.0, -1.0, -2.0
            continue
        mu = float(np.mean(vals))
        mn = float(np.min(vals))
        mean_sh[k] = round(mu, 3)
        min_sh[k] = round(mn, 3)
        if ew > 0.0 and oof_excess_ir_by_contestant is not None:
            e_vals = [float(x) for x in oof_excess_ir_by_contestant.get(k, []) if np.isfinite(x)]
            ln = min(len(vals), len(e_vals))
            if ln > 0:
                eff_vals = [(1.0 - ew) * vals[i] + ew * e_vals[i] for i in range(ln)]
                mean_eir[k] = round(float(np.mean(e_vals[:ln])), 3)
            else:
                eff_vals = vals
                mean_eir[k] = 0.0
        else:
            eff_vals = vals
            mean_eir[k] = 0.0

        mu_eff = float(np.mean(eff_vals))
        eff_means[k] = mu_eff
        sd_eff = float(np.std(eff_vals))
        mn_eff = float(np.min(eff_vals))
        u = mu_eff - 0.40 * sd_eff + 0.25 * mn_eff
        utilities[k] = round(u, 3)
        u_floor = float(knockout_floor) - (0.85 if float(knockout_floor) < 0.0 else 0.15)
        if mu_eff > float(knockout_floor) and u > u_floor:
            survivors.append(k)

    # Optional v0.2.4 lag guard: stop forcing diversification floor onto contestants clearly trailing prior C
    lagging_contestants: set[str] = set()
    if underperform_c_margin is not None and "C" in survivors:
        margin = max(float(underperform_c_margin), 0.05)
        c_eff = eff_means["C"]
        c_sh = mean_sh["C"]
        kept_survivors: list[str] = []
        for k in survivors:
            if k == "C":
                kept_survivors.append(k)
                continue
            gap_eff = c_eff - eff_means[k]
            gap_sh = c_sh - mean_sh[k]
            # Severe lag vs strong prior C -> knock out cleanly
            if (gap_eff > 1.5 * margin and gap_sh > margin) or (mean_sh[k] < 0.05 and c_sh >= 0.35):
                continue
            if gap_eff > margin or gap_sh > margin:
                lagging_contestants.add(k)
            kept_survivors.append(k)
        survivors = kept_survivors

    def _cap_of(k: str) -> float:
        if max_weight_by_contestant is not None and k in max_weight_by_contestant:
            return float(max_weight_by_contestant[k])
        return float(max_weight)

    name_map = {"A": "短公式AI", "B": "多因子ML", "C": "经典先验"}
    if not survivors:
        weights = {"A": 0.0, "B": 0.0, "C": 1.0}
        exp_cn = "三位选手滚动样本外均不稳定或夏普≤0，裁判触发保底策略：100% 回退经典先验 C。"
    elif len(survivors) == 1:
        sole = survivors[0]
        weights = {"A": 0.0, "B": 0.0, "C": 0.0}
        cap_s = _cap_of(sole)
        if sole != "C" and mean_sh["C"] >= float(c_soft_floor) and 0.0 < cap_s < 1.0:
            cap_v = round(cap_s, 4)
            weights[sole] = cap_v
            weights["C"] = round(1.0 - cap_v, 4)
            exp_cn = (
                f"仅 {name_map[sole]}({sole}) 达标，触发单选手上限保护({cap_v:.0%})，"
                f"保留经典先验(C) {weights['C']:.0%} 作为稳定压舱石。"
            )
        else:
            weights[sole] = 1.0
            exp_cn = f"仅 {name_map[sole]}({sole}) 在滚动样本外达标[OOF夏普{mean_sh[sole]:+.2f}]，独享 100% 权重。"
    else:
        max_u = max(utilities[k] for k in survivors)
        raw_q = {k: float(np.exp(float(beta) * (utilities[k] - max_u))) for k in survivors}
        sum_q = max(sum(raw_q.values()), 1e-12)
        sum_p = max(sum(p_map[k] for k in survivors), 1e-12)
        blended = {
            k: (1.0 - float(shrink)) * (raw_q[k] / sum_q) + float(shrink) * (p_map[k] / sum_p)
            for k in survivors
        }
        tot_b = max(sum(blended.values()), 1e-12)
        raw_caps = {
            k: (min(_cap_of(k), 0.10) if k in lagging_contestants else _cap_of(k))
            for k in survivors
        }
        cap_sum = sum(raw_caps.values())
        if cap_sum >= 1.0 - 1e-9:
            eff_caps = raw_caps
        else:
            non_lag = [k for k in survivors if k not in lagging_contestants]
            if non_lag:
                extra = (1.0 - cap_sum) / len(non_lag)
                eff_caps = {k: (min(1.0, raw_caps[k] + extra) if k in non_lag else raw_caps[k]) for k in survivors}
            else:
                eff_caps = {k: max(raw_caps[k], 1.0 / len(survivors)) for k in survivors}
        eff_floors = {
            k: (
                0.0
                if k in lagging_contestants
                else (min(float(min_diversification_floor), eff_caps[k], 1.0 / len(survivors)) if float(min_diversification_floor) > 0.0 else 0.0)
            )
            for k in survivors
        }
        w_cur = {k: blended[k] / tot_b for k in survivors}
        # Iterative bounded projection onto sum(w)=1, eff_floors[k] <= w[k] <= eff_caps[k]
        locked: dict[str, float] = {}
        for _ in range(len(survivors) * 2 + 2):
            changed = False
            free = [k for k in survivors if k not in locked]
            if not free:
                break
            rem_mass = max(0.0, 1.0 - sum(locked.values()))
            free_sum = sum(blended[k] for k in free)
            for k in free:
                w_cur[k] = (rem_mass / len(free)) if free_sum <= 1e-12 else rem_mass * (blended[k] / free_sum)
            for k in free:
                if w_cur[k] > eff_caps[k] + 1e-12:
                    locked[k] = eff_caps[k]
                    changed = True
                elif w_cur[k] < eff_floors[k] - 1e-12:
                    locked[k] = eff_floors[k]
                    changed = True
            if not changed:
                break
        final_f = {k: locked[k] if k in locked else w_cur[k] for k in survivors}
        f_sum = sum(final_f.values())
        if abs(f_sum - 1.0) > 1e-9 and f_sum > 1e-12:
            final_f = {k: v / f_sum for k, v in final_f.items()}
        weights = {k: round(final_f[k], 4) if k in final_f else 0.0 for k in keys}
        diff = round(1.0 - sum(weights.values()), 4)
        if abs(diff) > 1e-9:
            room_cands = [k for k in survivors if (diff > 0 and weights[k] < eff_caps[k]) or (diff < 0 and weights[k] > eff_floors[k])] or survivors
            adj_k = max(room_cands, key=lambda x: weights[x])
            weights[adj_k] = round(weights[adj_k] + diff, 4)
        if ew > 0.0:
            parts = [f"{name_map[k]}({k}) {weights[k]:.0%}[夏普{mean_sh[k]:+.2f}/超额IR{mean_eir[k]:+.2f}]" for k in keys]
            exp_cn = f"裁判保守软加权（含{ew:.0%}超额IR，分选手封顶）:" + "，".join(parts) + "。"
        else:
            eff_cap_disp = max(eff_caps.values())
            parts = [f"{name_map[k]}({k}) {weights[k]:.0%}[OOF夏普{mean_sh[k]:+.2f}]" for k in keys]
            exp_cn = f"裁判保守软加权（上限{eff_cap_disp:.0%}，基于严格滚动样本外扣费夏普与稳定性）：" + "，".join(parts) + "。"

    return {
        "weights": weights,
        "utilities": utilities,
        "oof_mean_sharpes": mean_sh,
        "oof_min_sharpes": min_sh,
        "oof_mean_excess_ir": mean_eir,
        "survivors": survivors,
        "prior_weights": p_map,
        "beta": float(beta),
        "shrink": float(shrink),
        "max_weight": float(max_weight),
        "explanation_cn": exp_cn,
    }


def blend_contestant_scores(
    scores_dict: dict[str, np.ndarray],
    weights_dict: dict[str, float],
    mask_np: np.ndarray,
) -> np.ndarray:
    """Weighted blend of standardized [0, 1] contestant rank matrices, re-ranked to [0, 1]."""
    ref = next(iter(scores_dict.values()))
    acc = np.zeros_like(ref, dtype=np.float64)
    w_tot = 0.0
    for k, w in weights_dict.items():
        wf = float(w)
        if wf <= 1e-8 or k not in scores_dict:
            continue
        acc += wf * np.nan_to_num(np.asarray(scores_dict[k], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        w_tot += wf
    if w_tot <= 1e-8:
        return rank_average_scores([ref], mask_np)
    return rank_average_scores([acc / w_tot], mask_np)
