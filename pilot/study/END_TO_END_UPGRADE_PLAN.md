# Kế Hoạch Nâng Cấp & Hoàn Thiện End-to-End (Bài 1 v6.1 → H100 Ultra → Bài 2)

> File gương đồng bộ trong workspace `d:\projects\research-paper`. Nguồn đối chiếu Q1–Q2 nằm tại `q1_q2_research_report.md` và `q1_q2_research/NEW_STUDY_KICKOFF_TA_QHYBRID.md`.

## 1. Đã Hoàn Tất & Kiểm Chứng Độc Lập (04/12/2026 — Bài 1 TMLR `v6.1`)
Tất cả 8/8 cổng kiểm định độc lập (`verifier`) đã **PASS** (`120/120` unit test `study/` + `6/6` unit test `colab_ultra_h100`, `verify_freeze.py --lineage-only`, `mechanistic_audit_v6.py --check`, `verify_analysis.py --require-sections all`, `verify_release.py --strict-blind-manifest --check-urls`, `verify_replay_v6.py` khớp từng byte):

- **Bản thảo ẩn danh TMLR `v6.1` sẵn sàng nộp:**
  - PDF: `pilot/study/deliverables_v6/revision-study-double-blind.pdf` (`51` trang, thân bài `<= 12` trang, `min_font_pt = 7.1731 >= 7.0`, `0` Overfull `\hbox`, `0` va chạm cột, SHA-256 `2b05f6a9e6be3ed77f0fedcf0abf7ec990552d058a1ce2130c01e2f8bbace3e3`).
  - Reproducibility ZIP: `pilot/study/deliverables_v6/reproducibility-double-blind.zip` (`605` tệp, 0 PII, replay byte-identical, SHA-256 `33f99b96cce31e94441695f715bc5a4ab8558d734f5adb77540d15f4d4089b8f`).
- **Đã gỡ bỏ hoàn toàn lỗi chặn *Major Revision*:** Chuyển bảng OpenRouter dang dở (`259/1,260`) ra khỏi thân bài chính xuống Phụ lục F (`Table 28`) kèm công bố đầy đủ hướng lệch do bỏ trống; bổ sung rõ mẫu số `TabFact-200` (`111 refuted, 89 entailed`); sửa 100% lỗi va chạm cột bảng xoay ngang và lỗi dấu trang 9.
- **4 Phát hiện cơ chế mới đã gắn SHA-256 (`tmlr_upgrade/mechanistic_v6/mechanistic_results_v6.json`):**
  - **M1 (Bảo toàn số nền & thứ tự `SciGen`):** `mask_then_revise` giữ `248/256 (96.9%)` số nền và `103/103 (0 đảo thứ tự)` so với `regenerate_from_table` chỉ giữ `52/256 (20.3%)` và đảo thứ tự `4/106` đoạn.
  - **M2 (Ranh giới luật che cứng `Table-Span-Mask`):** Bắt `60/60 (100%)` số cũ nhưng che nhầm `22/64 (34.4%)` số so sánh hợp lệ của baseline trong đoạn văn.
  - **M3 (Study 3C Overwrite vs. Spillover):** Phân tách ghi đè ô đích (`70/240` vs `33/240`, `+15.42 pp`) và tràn mệnh đề dòng cũ (`22/240` vs `0/240`, `+9.17 pp`).
  - **M4 (`Phi-4-Mini Q8_0` vs `Q4_K_M`):** `Q8_0` giảm giữ số cũ không có trong bảng từ `23.3% (14/60)` xuống `1.7% (1/60)` (`p = 0.00781`), đẩy tương phản xác nhận từ bảng lên `+28.33 pp` (`p = 0.00195`).

## 2. Bộ Chạy Google AI Ultra (`H100 80GB High-RAM` + `30 TB Drive` + `2,498.75 CU`)
- **Notebook tổng:** `pilot/study/colab_ultra_h100/Colab_Ultra_H100_30TB_Master.ipynb`
- **Gói input tự chứa:** `pilot/study/deliverables_v6/study_ultra_h100_input.zip` (`71` files, `10.09 MB`, SHA-256 `20b6f70b5bca2b19fe768a569e0315a925b3e608992a0b75b007418bf9c45152`)
- **Hosted Colab MCP:** Đã cấu hình tại `.agents/mcp_config.json` (`https://colaboratory.googleapis.com/mcp`) — chỉ cần bấm **Authenticate** trong **Customizations → Installed → MCP Servers** để Antigravity tự gọi `create_runtime` (`H100`, `SHAPE_HIGHMEM`) và chạy trọn vẹn 3 trụ cột (`3.8B → 72B`, `3-seed 7B/14B BF16 LoRA`, `TabFact LoRA Critic`) lưu thẳng lên `/content/drive/MyDrive/research_paper_ultra_30tb/`.
- **Bước kế tiếp sau khi hoàn tất Bài 1:** Chuyển sang Bài 2 (`TA-QHybrid / Q-Escalate`) theo `q1_q2_research/NEW_STUDY_KICKOFF_TA_QHYBRID.md` (dùng H100 encode trọn 7 tập BEIR x 4 encoder trong <20 phút).
