# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng: OpenAI Codex.
- Mục đích sử dụng: đọc yêu cầu, hỗ trợ cài đặt CP1–CP5 và sửa B1–B4, chạy kiểm thử, soạn dự đoán và hỗ trợ tổng hợp số liệu báo cáo.

## 2. Kiểm chứng độc lập

- Chạy pipeline và bộ chấm thử trên máy cá nhân. CP1–CP5 đều báo đạt và `evaluate.py` cho 70/70 điểm trên bộ công khai P1, P2. Riêng B4, bộ chấm trả ECE bằng 0,2300, khớp với phép tính theo trọng số bin: 9/10 × 0,15 + 1/10 × 0,95 = 0,23.
