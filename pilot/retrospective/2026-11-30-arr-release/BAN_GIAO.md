# Bản phát hành để tác giả duyệt

Bài có 8 trang nội dung chính và 26 trang tổng cộng. Gửi tác giả [PDF ẩn danh](../../study/deliverables/revision-study-double-blind.pdf) và [gói tái lập ẩn danh](../../study/deliverables/reproducibility-double-blind.zip). Nguồn để chỉnh tiếp là [ZIP Overleaf ẩn danh](../../study/deliverables/overleaf-source-double-blind.zip). Bản có tên tác giả nằm trong [PDF preprint](../../study/deliverables/revision-study.pdf).

## Kết quả

| Câu hỏi | Bằng chứng của bản này |
|---|---|
| Số cũ trong bản nháp ảnh hưởng thế nào khi sửa đoạn Results? | Kết quả chính đã khóa của Wave 1 là 57/240 so với 162/240 kết quả mục tiêu bị chấm sai hoặc thiếu, chênh +43,75 điểm phần trăm. Ở cấp đoạn, 39/120 so với 91/120 có ít nhất một lỗi. |
| Khi giữ nguyên bản nháp, việc bảng chứa cặp số cũ có làm thay đổi tần suất số đó xuất hiện trong câu trả lời? | Trong 30 khối CQADupStack-TeX mới, 136/240 cơ hội có số lặp lại khi bảng chứa cặp số cũ, so với 46/240 khi thay đúng dòng đó. Chênh +37,50 điểm phần trăm, KTC 95% từ +27,62 đến +47,38. Phép chấm đếm chuỗi số ở mọi vị trí trong đoạn. Bốn checkpoint là cố định. Wave 2 cũ vẫn có yếu tố gây nhiễu. [Dữ liệu và KTC theo khối](../../study/study3b/result.json) |
| Hai agent chấm 144 đoạn có đồng ý không? | Hai phiên Codex cùng họ mô hình, chấm mù riêng biệt. Đồng thuận 144/144 cho tính đúng toàn đoạn và tiêu chí chỉ cho phép thông tin về đối tượng đích (κ = 1,00 cho cả hai). Đồng thuận về chiều so sánh là 131/144 (κ = 0,445). Agent thứ ba phân xử 13 bất đồng. Với nhãn đúng toàn đoạn, bộ kiểm tra cấu trúc chấp nhận sai 0/86 đoạn lỗi và từ chối sai 0/58 đoạn đúng. Cận trên 95% theo thiết kế mẫu lần lượt là 8,14% và 12,07%. Chưa có nhãn người độc lập. [Hai phiếu, lý do phân xử và bảng kết quả](../../study/ai_replication/README.md) |
| Lớp kiểm tra ngữ nghĩa giúp gì và đánh đổi bao nhiêu? | Trong 12 phát biểu sai đã biết mà bộ cấu trúc cho qua, thêm Scoped MiniCheck chặn 11, thêm Bespoke chặn 12. Cả hai giữ được đoạn đối chứng đúng. Trên 360 đoạn Study 3 với nhãn AI của R5, bộ cấu trúc, bộ kết hợp Scoped và bộ kết hợp Bespoke cùng cho qua 0/206 đoạn lỗi, nhưng từ chối nhầm lần lượt 1, 3 và 5 trong 154 đoạn đúng. [Kết quả theo tập và bộ kiểm tra](../../study/postfreeze_verifiers/summary.json) |

## Kiểm chứng

Hai bản PDF khớp từng byte khi biên dịch riêng từ hai ZIP Overleaf. Từ bản giải nén mới của gói ẩn danh, chạy lại mã chấm và phân tích cho cả ba mở rộng tạo ra đúng nội dung LaTeX trong bản nộp. Bộ kiểm thử gốc đạt 97/97 tại workspace và 95/97 trong archive, với hai skip do thiếu dữ liệu SciFact thô và gói chấm v1 cũ. Bốn kiểm thử đối soát và ba kiểm thử lưu/khôi phục kết quả Study 3B đều đạt. Phép tái lập CPU riêng của phần R5 khớp 31 tệp LaTeX và cả ba ảnh hình ở 144 dpi. Năm JSON Study 1 tính lại có sai khác số thực tối đa 7,78 × 10⁻¹⁶. [Biên bản và mã SHA-256](verification.json)

Tác giả còn quyết định nơi nộp, xác nhận khai báo AI, tác quyền, hồ sơ OpenReview, người đảm nhận nghĩa vụ phản biện và gửi hồ sơ. Chưa nộp bài hay đăng preprint. So sánh qua API với mô hình lớn chưa được chạy. Không phát sinh lượt gọi API trả phí cho phép thử quy mô.


Một phiên Codex độc lập đã đọc cả 26 trang, kiểm 64/64 tệp bằng chứng trong biên nhận R5 và đối chiếu các kết quả chính với dữ liệu đã đóng gói. [Biên bản đọc PDF và ZIP](reader-verdict.json). Qwen2.5-7B cũng đã đối chiếu các số trong phần trích tóm tắt và phụ lục. [Phạm vi lượt đối chiếu bằng Qwen](cross-family-read.json).

Khi trích chữ từ PDF cuối, các ký hiệu như số mũ, chỉ số dưới và dấu chú thích có cỡ từ 5,72 pt. Tiêu chí 7 pt trong kế hoạch có ngoại lệ ở các ký hiệu này. Tag Git nội bộ `arr-2027-01-rc1` lưu ba tệp ẩn danh đã kiểm.

[Ảnh từng trang đã sửa và ảnh toàn bài](pages/) · [Log kiểm thử và phát hành](logs/)
