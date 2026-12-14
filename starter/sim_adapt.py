"""CP4 · Đo khoảng cách Sim-to-Real từ log thật chưa gán nhãn và áp dụng Targeted Domain Randomization."""
from __future__ import annotations

import numpy as np


def channel_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính trung bình và độ lệch chuẩn riêng cho từng kênh đặc trưng (chiều D) của ma trận X (N, D).

    Độ lệch chuẩn mỗi kênh được chặn dưới bởi 1e-6 để tránh chia cho 0.
    """
    X = np.asarray(X, dtype=float)
    if len(X) == 0:
        return np.zeros(X.shape[1]), np.full(X.shape[1], 1e-6)
    return X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)


def sanitize_sim_pool(
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    max_abs: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Loại bỏ các khung mô phỏng bị lỗi render (chứa NaN, Inf hoặc giá trị gai nhiễu |x| > max_abs).

    Nếu không làm sạch trước, một khung chứa NaN/Inf hoặc gai ±48 sẽ phá hỏng toàn bộ thống kê
    `channel_mean_std` và làm hỏng quá trình huấn luyện.

    Trả về `(clean_embs, clean_labels, stats)` với `stats` gồm:
        `total`, `dropped_nonfinite`, `dropped_outlier`, `kept` (mẫu nonfinite ưu tiên đếm trước outlier).
    """
    finite = np.isfinite(sim_embs).all(axis=1)
    outlier = finite & np.any(np.abs(sim_embs) > max_abs, axis=1)
    keep = finite & ~outlier
    return sim_embs[keep], sim_labels[keep], {
        "total": len(sim_embs),
        "dropped_nonfinite": int(np.count_nonzero(~finite)),
        "dropped_outlier": int(np.count_nonzero(outlier)),
        "kept": int(np.count_nonzero(keep)),
    }


def estimate_real_gap(
    sim_embs: np.ndarray,
    real_unlabeled_embs: np.ndarray,
    zero_tol: float = 1e-6,
) -> dict:
    """Ước lượng thống kê khoảng cách Sim-to-Real từ tập đặc trưng đêm mưa thật chưa gán nhãn.

    Cần tính:
        1. `dropout_p` : tỷ lệ phần tử trong `real_unlabeled_embs` bị rớt tín hiệu (`|x| <= zero_tol`).
        2. `sim_mean`, `sim_std` : trung bình và độ lệch chuẩn từng kênh của `sim_embs` (dùng `channel_mean_std`).
        3. `real_active_mean`, `real_active_std` : trên từng kênh j = 0..D-1, lấy các phần tử chưa bị rớt
           (`|real_unlabeled_embs[:, j]| > zero_tol`) để tính mean và std (chặn dưới std >= 1e-6; nếu cả kênh đều rớt
           thì lấy 0.0 và 1.0). Lý do: khi áp dropout sau bước căn chỉnh, phân phối đầu ra sẽ khớp đúng log thật!
        4. `mean_l2_gap` : chuẩn L2 `||real_active_mean - sim_mean||_2`.

    Trả về dict chứa các khoá trên.
    """
    sim_mean, sim_std = channel_mean_std(sim_embs)
    real = np.asarray(real_unlabeled_embs, dtype=float)
    dropped = np.abs(real) <= zero_tol
    real_mean = np.zeros(real.shape[1])
    real_std = np.ones(real.shape[1])
    for idx, channel in enumerate(real.T):
        active = channel[~dropped[:, idx]]
        if active.size:
            real_mean[idx] = active.mean()
            real_std[idx] = max(float(active.std()), 1e-6)
    return {
        "dropout_p": float(dropped.mean()) if real.size else 0.0,
        "sim_mean": sim_mean,
        "sim_std": sim_std,
        "real_active_mean": real_mean,
        "real_active_std": real_std,
        "mean_l2_gap": float(np.linalg.norm(real_mean - sim_mean)),
    }


def apply_targeted_dr(
    sim_embs: np.ndarray,
    gap_stats: dict,
    seed: int = 0,
    jitter_range: float = 0.15,
) -> np.ndarray:
    """Biến đổi đặc trưng mô phỏng sang miền thật kèm Domain Randomization có mục tiêu (Targeted DR).

    Các bước với `rng = np.random.default_rng(seed)` trên `S = np.asarray(sim_embs, dtype=float)`:
        1. Chuẩn hoá theo kênh: `Z = (S - sim_mean) / sim_std`.
        2. Lấy hệ số co giãn ngẫu nhiên `scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=S.shape)`
           và độ dịch ngẫu nhiên `shift = rng.normal(0.0, jitter_range, size=S.shape) * real_active_std`.
        3. Đưa sang miền thật: `X = Z * (real_active_std * scale) + real_active_mean + shift`.
        4. Giả lập rớt tín hiệu cảm biến: lấy `drop_mask = rng.random(S.shape) < dropout_p`, gán `X[drop_mask] = 0.0`.
        5. Trả về `X` (kiểu float).
    """
    sim = np.asarray(sim_embs, dtype=float)
    rng = np.random.default_rng(seed)
    standardized = (sim - gap_stats["sim_mean"]) / gap_stats["sim_std"]
    scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=sim.shape)
    real_std = gap_stats["real_active_std"]
    shift = rng.normal(0.0, jitter_range, size=sim.shape) * real_std
    adapted = standardized * (real_std * scale) + gap_stats["real_active_mean"] + shift
    adapted[rng.random(sim.shape) < gap_stats["dropout_p"]] = 0.0
    return adapted
