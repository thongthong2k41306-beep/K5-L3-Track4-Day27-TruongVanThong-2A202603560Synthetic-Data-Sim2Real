"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np

from lib.model import train_detector_head
from starter import audit, curation, label_trust, sim_adapt


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        count = int(np.count_nonzero(m))
        if count:
            ece += (count / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return ece


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0.0 <= alpha <= 0.95:
        raise ValueError("alpha must be between 0.0 and 0.95")
    budget = len(real_y)
    if alpha == 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(budget, dtype=float)
    real_weights = np.full(budget, 1.0 - alpha)
    synth_weights = np.full(len(synth_y), alpha * budget / len(synth_y))
    return (
        np.concatenate((real_X, synth_X)),
        np.concatenate((real_y, synth_y)),
        np.concatenate((real_weights, synth_weights)),
    )


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    def day_f1(row):
        return row.get("day_clear_f1", row["day_clear_recall"])

    rows = sorted(sweep_rows, key=lambda row: row["alpha"])
    baseline = rows[0]
    min_f1 = day_f1(baseline) - max_day_drop
    min_recall = baseline["day_clear_recall"] - max_day_drop
    eligible = [
        row for row in rows
        if day_f1(row) + 1e-12 >= min_f1 and row["day_clear_recall"] + 1e-12 >= min_recall
    ]
    best_recall = max(row["night_rain_recall"] for row in eligible)
    selected = next(row for row in eligible if best_recall - row["night_rain_recall"] <= 1e-9)
    eligible_alphas = [row["alpha"] for row in eligible]
    return {
        "selected_alpha": selected["alpha"],
        "baseline_day_clear_f1": day_f1(baseline),
        "min_allowed_day_clear_f1": min_f1,
        "selected_night_rain_recall": selected["night_rain_recall"],
        "selected_day_clear_f1": day_f1(selected),
        "selected_day_clear_recall": selected["day_clear_recall"],
        "eligible_alphas": eligible_alphas,
        "rejected_alphas": [row["alpha"] for row in rows if row["alpha"] not in eligible_alphas],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    rows = _threshold_rows(y_true, y_prob, slice_ids)
    eligible = [row for row in rows if row["day_clear_fpr"] <= max_day_fpr]
    if not eligible:
        min_fpr = min(row["day_clear_fpr"] for row in rows)
        eligible = [row for row in rows if row["day_clear_fpr"] == min_fpr]
    best_f1 = max(row["night_rain_f1"] for row in eligible)
    tied = [row for row in eligible if best_f1 - row["night_rain_f1"] <= 1e-9]
    best = min(tied, key=lambda row: round(abs(row["threshold"] - 0.50), 10))
    return {key: best[key] for key in ("threshold", "night_rain_f1", "night_rain_recall", "day_clear_fpr")}


def _threshold_rows(y_true, y_prob, slice_ids):
    day = slice_ids == 0
    rain = slice_ids == 3
    day_negatives = day & (y_true == 0)
    negative_count = int(np.count_nonzero(day_negatives))
    rows = []
    for tick in range(15, 86, 5):
        threshold = tick / 100
        predicted = y_prob >= threshold
        rain_metrics = audit._binary_prf(y_true[rain], predicted[rain])
        day_metrics = audit._binary_prf(y_true[day], predicted[day])
        false_positives = int(np.count_nonzero(predicted & day_negatives))
        rows.append({
            "threshold": threshold,
            "night_rain_f1": rain_metrics["f1"],
            "night_rain_recall": rain_metrics["recall"],
            "day_clear_f1": day_metrics["f1"],
            "day_clear_fpr": false_positives / negative_count if negative_count else 0.0,
        })
    return rows


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    baseline = train_detector_head(real_train_X, real_train_y)
    baseline_probs = baseline.predict_proba(real_val_X)
    baseline_day = audit.slice_metrics(real_val_y, baseline_probs, real_val_slices)
    min_day_f1 = baseline_day["per_slice"]["day_clear"]["f1"] - 0.025

    trusted, _ = label_trust.filter_label_trust(gen_pack)
    keep, _ = curation.dedup_and_decontaminate(gen_pack["emb"], trusted, real_val_X)
    gen_X, gen_y = gen_pack["emb"][keep], gen_pack["label"][keep]
    clean_sim_X, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    if len(clean_sim_X) and len(real_unlabeled_nr):
        gap = sim_adapt.estimate_real_gap(clean_sim_X, real_unlabeled_nr)
        clean_sim_X = sim_adapt.apply_targeted_dr(clean_sim_X, gap)
    else:
        clean_sim_X, clean_sim_y = clean_sim_X[:0], clean_sim_y[:0]

    sources = [(gen_X, gen_y), (clean_sim_X, clean_sim_y)]
    if len(gen_y) and len(clean_sim_y):
        sources.append((np.vstack((gen_X, clean_sim_X)), np.concatenate((gen_y, clean_sim_y))))

    best_model = baseline
    best_threshold = 0.5
    best_rank = (-np.inf, -np.inf, -np.inf)

    def consider(model, probs, alpha):
        nonlocal best_model, best_threshold, best_rank
        ece = expected_calibration_error(real_val_y, probs)
        for row in _threshold_rows(real_val_y, probs, real_val_slices):
            if row["day_clear_f1"] + 1e-12 < min_day_f1:
                continue
            score = row["night_rain_f1"] / 0.38 - 5.0 * max(0.0, ece - 0.06)
            rank = (score, -alpha, -abs(row["threshold"] - 0.5))
            if rank > best_rank:
                best_rank = rank
                best_model = model
                best_threshold = row["threshold"]

    consider(baseline, baseline_probs, 0.0)
    for synth_X, synth_y in sources:
        if not len(synth_y):
            continue
        for alpha in (0.10, 0.20, 0.30, 0.45, 0.65, 0.85):
            X, y, weights = make_same_budget_mix(real_train_X, real_train_y, synth_X, synth_y, alpha)
            model = train_detector_head(X, y, weights)
            consider(model, model.predict_proba(real_val_X), alpha)
    return {"w": best_model.w, "b": best_model.b, "threshold": best_threshold}
