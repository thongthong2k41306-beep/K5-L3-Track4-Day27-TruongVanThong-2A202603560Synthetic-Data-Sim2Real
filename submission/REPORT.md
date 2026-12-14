# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603560
- **Họ và tên:** Trương Văn Thông
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Dự đoán Recall đêm mưa tăng do các khung liền kề cùng cảnh xuất hiện ở cả tập huấn luyện và tập kiểm định. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Dự đoán Recall đêm mưa chỉ tăng nhẹ vì nhãn sai làm yếu tín hiệu học. Recall ban ngày có thể giảm khi dữ liệu đêm mưa chiếm thêm trọng số. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Có 360 lượt sử dụng nhưng chỉ có 24 khung gốc. Các bản lặp tăng trọng số của những khung này nên ESS thấp hơn số lượt danh nghĩa. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Dự đoán Targeted DR cho Recall đêm mưa cao hơn vì mức nhiễu và tỷ lệ mất tín hiệu gần với log thật, giúp giữ tín hiệu phân biệt vật thể. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Theo dõi F1 và Recall của `day_clear` so với mốc `α = 0`. F1 có thể giảm khi báo động giả tăng dù Recall ban ngày gần như giữ nguyên. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Khi chia theo cảnh, Recall `day_clear` là 97,78 %, Recall `night_rain` là 61,67 % và macro Recall là 88,19 %.
- Khi chia theo khung, Recall đêm mưa là 95,45 %, cao hơn 33,79 điểm phần trăm.
- Recall tổng vẫn đạt 90,52 % khi chia theo cảnh vì các lát cắt dễ hơn chiếm phần lớn mẫu. Khi chia theo khung, 432/432 khung kiểm định có cảnh xuất hiện trong tập huấn luyện, khiến Recall đêm mưa cao hơn nhiều so với khi đánh giá trên cảnh mới.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Đầu vào cổng Label Trust. |
| Bị loại do thiếu vật / lệch hộp / vật ma | 193 mẫu (64 / 64 / 65), còn 447 | Precision mẫu sạch trên tập kiểm tay đạt 100 % (45/45 mẫu giữ lại). |
| Bị loại do rò rỉ tập kiểm định và gần trùng | 134 mẫu (27 / 107), còn 313 | Chọn tiếp 140 mẫu theo ngân sách và độ bất định. |
| Cỡ mẫu hiệu dụng khi oversample ×15 | 215,27 | Tương đương 25,27 % của 852 lượt danh nghĩa, tính trên toàn bộ tập huấn luyện có trọng số. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu `dropout_p` là 21,67 % và `mean_l2_gap` là 8,5133. Bước làm sạch giữ 407/420 khung mô phỏng sau khi loại 9 khung có giá trị không hữu hạn và 4 khung ngoại lai.

| Cấu hình | Recall đêm mưa | Recall ban ngày |
|---|---:|---:|
| `real_only` | 61,67 % | 97,78 % |
| `raw_sim` | 73,33 % | 53,89 % |
| `wide_dr` | 85,00 % | 96,11 % |
| `targeted_dr` | 96,67 % | 95,00 % |

Sim gốc có thống kê đặc trưng lệch và thiếu hiện tượng mất tín hiệu như log thật. Nhiễu rộng cải thiện kết quả nhưng có thể làm mất tín hiệu hữu ích. Targeted DR tăng Recall đêm mưa thêm 23,33 điểm phần trăm so với sim gốc trên bộ dữ liệu MSHV này.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Chọn `α* = 0,30`. Các tỷ lệ 0,45, 0,65 và 0,85 đều vi phạm giới hạn giảm 4 điểm phần trăm đối với F1 và Recall ban ngày.
- Ngưỡng sau hiệu chuẩn là 0,65, cho FPR ban ngày 5,00 % và Recall đêm mưa 93,33 %. ECE của ứng viên là 0,03608.

| Cấu hình cùng ngân sách | Recall đêm mưa | F1 ban ngày |
|---|---:|---:|
| `v1` (α = 0) | 61,67 % | 96,70 % |
| Trộn dữ liệu chưa lọc (α = 0,30) | 66,67 % | 82,68 % |
| `det-v2` đã lọc và áp dụng Targeted DR (α = 0,30, trước hiệu chuẩn ngưỡng) | 96,67 % | 93,96 % |

- Tập kiểm tra có lẫn mẫu sinh có thể thưởng cho mô hình học đặc trưng của nguồn sinh. Ví dụ, đường chấm này đạt đỉnh 97,93 % ở α = 0,65, trong khi F1 ban ngày trên tập thật giảm còn 90,46 %, dưới ngưỡng 92,70 %.
- **B1** trong `audit.optimism_gap` đảo dấu độ thổi phồng do rò rỉ. **B2** trong `label_trust.box_area` có thể tính diện tích dương khi cả hai cạnh âm, làm sai IoU. **B3** trong `sim_adapt.channel_mean_std` dùng thống kê gộp, làm sai phép căn chỉnh từng kênh. **B4** trong `mixing.expected_calibration_error` cho các bin trọng số ngang nhau, khiến bin ít mẫu tác động quá lớn đến ECE.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- **Dự đoán 1:** Đúng. Chia theo khung nâng Recall đêm mưa thêm 33,79 điểm phần trăm, đồng thời toàn bộ khung val bị trùng cảnh.
- **Dự đoán 2:** Recall đêm mưa tăng nhẹ 5,00 điểm phần trăm. Ở nhóm ban ngày, số liệu so sánh trộn thô cho thấy F1 giảm 14,02 điểm phần trăm. Bảng này chỉ ghi F1 ban ngày nên chưa kết luận được chiều thay đổi riêng của Recall.
- **Dự đoán 3:** Đúng. Việc lặp mẫu cho 852 lượt danh nghĩa trên toàn bộ tập huấn luyện nhưng ESS chỉ 215,27.
- **Dự đoán 4:** Đúng đối với Recall đêm mưa. Targeted DR đạt 96,67 %, cao hơn 85,00 % của Wide DR, với Recall ban ngày thấp hơn 1,11 điểm phần trăm.
- **Dự đoán 5:** Đúng. Tại α = 0,85, F1 ban ngày giảm từ 96,70 % xuống 84,53 %, Recall ban ngày giảm từ 97,78 % xuống 85,00 %.
- Ở Buổi 13, phát lại log trên các cảnh chưa dùng để chọn tỷ lệ hoặc ngưỡng. Kiểm thử vòng kín với `det-v1` và `det-v2` trên cùng kịch bản đêm mưa và ban ngày, rồi so sánh bỏ sót vật cản, báo động giả và lần phanh không cần thiết trước khi quyết định phát hành.
