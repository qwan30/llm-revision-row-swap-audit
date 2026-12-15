# Audit tính toàn vẹn thí nghiệm v2 của bài 1

Audit này đi sâu vào giai đoạn thí nghiệm v2 của nghiên cứu hiện tại. [Hậu kiểm tổng thể bài 1](PAPER_1_REVIEW.md) bao quát cả v1, v2 và quá trình từ review tới bản thảo.

Ngày 21/11/2026 · reviewer Codex ngữ cảnh mới, quyền đọc · **FAIL cho tuyên bố xác nhận v2**. Phiên audit riêng dùng GPT‑6.2‑Astra (ultra), cùng model family với Codex thực hiện hậu kiểm. Kết luận semantic ở mức provisional. Các kiểm tra bằng hash, phép đếm và replay có thể tái hiện độc lập. [Trace reviewer](../../.aris/traces/experiment-audit/2026-11-21_run01/001-v2-integrity.response.md).

| Kiểm tra | Verdict | Bằng chứng |
| --- | --- | --- |
| A · Nguồn ground truth | FAIL | Reviewer kiểm tra 18 nguồn BEIR khớp digest và tính lại 1.824 điểm panel từ CSV. Trong đó có 288 hàng gắn `dev` nhưng dùng score test. 44/47 topic COVID của held-out xuất hiện ở train, 39/47 xuất hiện ở calibration. [Nguồn điểm và biến thể](../study/ir_baselines.py#L319) · [Gán cờ dev](../study/difficulty_ladder.py#L289) · [Chia theo ID dẫn xuất](../study/difficulty_ladder.py#L523). |
| B · Chuẩn hóa điểm | PASS | nDCG chia cho ideal DCG từ qrels. Min–max của BM25 dùng để phối hợp điểm xếp hạng candidate, trước khi đo nDCG. [nDCG và candidate ranking](../study/ir_baselines.py#L319). |
| C · Kết quả và bản thảo | FAIL | 21 file lock và 4 GGUF khớp. Raw cache khớp 4.608 lần sinh lưu. Số v2 tái lập được. Tại snapshot của reviewer, văn bản báo 0/136 và bảng đi kèm báo 826/3.456. Bản thảo được cập nhật trong lúc audit, nhưng 389 ambiguous/376 omission trong prose v2 vẫn lệch 373/392 trong bảng. Bảng TeX contrasts chạy công thức khác canonical và hai ZIP vẫn là v1. [Văn bản](../study/paper/generated/results.tex#L12) · [Bảng](../study/tables_v2/sealed_heldout-cells-v2.csv) · [Contrasts](../study/tables_v2/sealed_heldout-contrasts-v2.csv#L2). |
| D · Đường chạy và đo lường | FAIL | GLM chính có ba cột family tên cũ toàn 0; script sửa được chạy riêng ngoài lock. Nhánh local gán cứng số stderr warning, và phép đo AUC chấm cùng dữ liệu dùng fit. [GLM](../study/analyze_v2.py#L335) · [GLM sửa](../study/glm_family_check.py#L20) · [AUC](../study/analyze_v2.py#L606) · [stderr](../study/models_adapter.py#L298). |
| E · Phạm vi suy luận | FAIL | 36 block và một cấu hình greedy trên bốn editor lượng tử hóa 2–4B. Các block dùng lại query, rung thay nhiều yếu tố một lần, và hai contrast Near/Far hay ID ở Near đổi dấu theo evaluator. Verifier mạnh cùng điểm trên 2.691 claim đã resolve; 765 claim ngoài mẫu số verifier. [Thiết kế](../study/protocol_v2.md#L21) · [Verifier](../study/evidence/verifier_eval_heldout_v2.json#L5). |
| F · Loại bằng chứng | WARN | Retrieval dùng qrels và điểm đo thật. V2 GPU dùng văn bản sinh từ model local. Stress test có metadata distractor và ca phản chứng dựng. Nhãn chính là parser; neural judge là phép đối chiếu còn dùng logic phân loại liên quan. CSV mẫu 60 chưa có nhãn human. [Nhãn parser/judge](../study/run_v2.py#L262) · [CSV mẫu](../study/evidence/scoring_v2/sealed_heldout/human-calibration-60.csv). |

## Tác động đến claim

- Hỗ trợ kết luận mô tả rằng tỷ lệ gán nhầm tăng từ L1 đến L3 với cả hai bộ nhãn trong stress test này.
- Hạ kết luận Near/Far và result ID xuống phân tích phụ thuộc phép chấm. Chưa đủ bằng chứng cho hiệu ứng cùng chiều qua cách chấm.
- Báo V3/V4/V5 ngang nhau trên claim đã resolve dưới rubric hiện tại, kèm coverage trên toàn bộ claim.
- Dùng một nguồn bảng, xây gói v2 từ commit có phiên bản thống nhất, và dùng held-out mới theo origin nếu muốn xác nhận.

Reviewer kiểm tra raw, label, checksum và score giữ trong repo. Codex chính chạy 60 test và tái dựng 35 bảng trong thư mục tạm. Không có lượt sinh editor mới, lượt retrieval trên toàn corpus hay đợt chấm human trong hậu kiểm.
