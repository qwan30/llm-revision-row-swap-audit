# Bàn giao bản R5 ngày 30/11/2026

[Bản PDF ẩn danh](../../study/deliverables/revision-study-double-blind.pdf) · [Gói tái lập](../../study/deliverables/reproducibility-double-blind.zip) · [Nguồn Overleaf](../../study/deliverables/overleaf-source-double-blind.zip)

## Kết quả cần tác giả duyệt

Phần kết trang 8 mở bằng phép đếm mô tả ở Study 3, Wave 1. Trong 120 đoạn của mỗi nhánh, có ít nhất một kết quả mục tiêu bị chấm sai ở 39 đoạn dùng chỗ trống và 91 đoạn điền sẵn số cũ từ dòng khác. Mỗi đoạn có hai kết quả mục tiêu. Ở cấp kết quả, số bị chấm sai lần lượt là 57/240 và 162/240. Phép so sánh xác định trước trong 30 khối ghép cặp cho chênh lệch +43,75 điểm phần trăm, KTC 95% từ +34,20 đến +53,30. Định nghĩa này tính cả trường hợp mô hình bỏ sót kết quả.

Một lượt đọc trích đoạn PDF và số liệu ZIP bằng Qwen2.5-7B nêu nghi vấn về hai mẫu số. Chấm lại đầu ra thô với bộ chấm Wave 1 đã khóa cho bảng đối chiếu dưới đây. Ví dụ, 20 đoạn sai một kết quả và 71 đoạn sai hai kết quả tạo thành 91 đoạn có lỗi và 162 kết quả bị chấm sai.

| Bản nháp | Đoạn có 0 lỗi | Đoạn có 1 lỗi | Đoạn có 2 lỗi | Đoạn có ít nhất 1 lỗi | Kết quả mục tiêu bị chấm sai |
|---|---:|---:|---:|---:|---:|
| Chỗ trống | 81 | 21 | 18 | 39/120 | 57/240 |
| Số cũ từ bảng | 29 | 20 | 71 | 91/120 | 162/240 |

Kết luận nêu giới hạn của Wave 2 ngay sau ước lượng chính. Các số cũ và thời điểm chạy cùng thay đổi. Chú thích Bảng 4 ở trang 7 ghi cả hai số đổi phía so với đích trong 19/30 khối. Với bộ kiểm tra, 0/206 là số đoạn lỗi được chấp nhận theo nhãn có AI hỗ trợ và tác giả phân xử. Bảng 20 cho thấy bộ kiểm tra vẫn có thể chấp nhận một câu phủ định chính số vừa báo cáo đúng.

## Kiểm chứng bản bàn giao

Bản PDF có 8 trang nội dung và 25 trang tổng cộng. Biên dịch từ ZIP Overleaf sạch cho PDF khớp từng byte. Cả hai ZIP chỉ thay đổi nguồn `main.tex` so với bản phản biện ngày 28/11. Gói vượt kiểm tra phát hành ẩn danh nghiêm ngặt, kiểm tra phân tách dữ liệu, ba kiểm tra khóa thí nghiệm và tám phần kiểm chứng phân tích. Trong 97 kiểm thử từ ZIP, 95 đạt và hai được bỏ qua do thiếu gói chấm phiên bản cũ và bộ dữ liệu SciFact thô. [Biên bản và SHA-256 của ba tệp bàn giao](verification.json)

Kiểm tra lại dữ liệu đã đóng gói tái tạo đúng SHA-256 của biên bản phân tích. Khi tính lại từ đầu trên CPU theo các phiên bản thư viện trong gói, năm tệp JSON của Study 1 lệch tối đa 7,78 × 10⁻¹⁶. Do đó biên bản gắn mã băm của dữ liệu tính lại có mã khác. Tất cả 31 tệp LaTeX sinh tự động chứa bảng và ký hiệu số khớp từng byte. Lượt chấm lại Wave 1 bằng mã đã khóa khớp ở cả 240 đoạn. Trường siêu dữ liệu về tình trạng chấm người mang giá trị lịch sử khác như mô tả trong quy trình tái lập.

Ba hình trong ZIP mang thông tin Matplotlib 3.11.2, trong khi `requirements-lock.txt` ghi 3.10.1. Chạy bản 3.10.1 làm thay đổi cách vẽ, kể cả khoảng cách giữa các vạch chia ở hình tổng quan. Khi dùng 3.11.2 để chạy riêng `plot_v4.py` trên dữ liệu tính lại, cả ba hình khớp văn bản, kích thước trang và từng điểm ảnh ở 144 dpi. Các PDF hình tạo riêng vẫn khác mã băm. PDF bài nộp biên dịch với các hình đóng gói khớp từng byte.

## Chấm độc lập nếu có người tham gia

Mỗi gói dưới đây chỉ chứa phiếu riêng và hướng dẫn chấm. Hai phiếu có cùng 144 mã đoạn duy nhất, thứ tự khác nhau, bảng nguồn đi kèm từng đoạn và toàn bộ ô chấm còn trống. Điều phối viên gửi riêng từng gói, giữ bản gốc của hai phiếu trả về và ghi SHA-256 trước khi mở đối chiếu. Tính đồng thuận và κ trên nhãn ban đầu, lưu quyết định phân xử cùng lý do, rồi tính tỷ lệ chấp nhận sai và từ chối sai theo thiết kế phân tầng. Đợt chấm này đánh giá bộ kiểm tra ở cấp đoạn.

- [Gói cho người chấm 1](study3-annotator-1.zip)
- [Gói cho người chấm 2](study3-annotator-2.zip)

## Mốc nộp để tác giả quyết định

Kỳ ARR tháng 1/2027 là một lựa chọn cho long paper hướng tới ACL 2027. Hạn của hội nghị là 23:59 ngày 04/01/2027 UTC−12, tương ứng 18:59 ngày 05/01/2027 giờ Việt Nam. Tác giả quyết định kỳ nộp và duyệt PDF trước khi gửi. [CFP ACL 2027](https://2027.aclweb.org/calls/main/)

Trước khi gửi, tác giả đối chiếu phần khai báo AI trong Ethics Statement với công việc và mức kiểm tra mình thực sự đã thực hiện, xác nhận tác quyền, danh sách tác giả, hồ sơ OpenReview và ORCID. ARR yêu cầu Responsible NLP Checklist trong vòng 48 giờ sau hạn nộp. Theo chính sách hiện hành, để được bảo đảm phản biện, bài cần người đóng góp dịch vụ đủ điều kiện xác nhận sẵn sàng phản biện và đăng ký đúng hạn. [CFP ARR](https://aclrollingreview.org/cfp) · [Lịch và yêu cầu đăng ký](https://aclrollingreview.org/dates)
