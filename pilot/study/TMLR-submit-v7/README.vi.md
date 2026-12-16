# TMLR v7 · Kiểm tra trước khi nộp

**Đã hoàn tất kiểm tra kỹ thuật ngày 16/12/2026. Chưa nộp bài.** Bản v7 giữ nguyên dữ liệu đo, kết quả chính và toàn bộ 162 tệp bằng chứng đã ràng buộc. [Hồ sơ OpenReview](OpenReview-TMLR-v7.vi.md) có tóm tắt khớp PDF, ba kết luận chính và các khai báo cần tác giả xác nhận.

## Hai tệp để nộp

| Trường trên OpenReview | Tệp |
|---|---|
| Manuscript | [revision-study-double-blind.pdf](anonymous/revision-study-double-blind.pdf) |
| Supplementary material | [reproducibility-double-blind.zip](anonymous/reproducibility-double-blind.zip) |

[Bản nguồn Overleaf](overleaf-v7.zip) và [main.tex](source/main.tex) dùng để chỉnh sửa. Chỉ dùng cặp trong thư mục anonymous khi gửi. Giữ báo cáo và nhật ký nội bộ ngoài hồ sơ công khai.

## Kết quả phản biện và kiểm tra

Phụ lục F, trang 44–45, bổ sung kiểm tra hậu nghiệm 240 câu. Hai phiên Codex cùng mô hình đồng thuận trên 480 tập giá trị. Bảy tập khác parser ở bốn câu Mistral. Bốn nhãn điểm cũ đổi, chia đều hai nhánh. Kết quả parser là 70 và 33, chấm lại là 72 và 35, mỗi nhánh 240 ô. Chênh lệch cùng bằng +15,42 điểm phần trăm. Khoảng 95% theo khối lần lượt là [6,78, 24,06] và [7,41, 23,42]. Kịch bản bất lợi cho 18 ô nhánh gốc và 5 ô nhánh thay còn +12,50 điểm. Không có nhãn độc lập của con người. Phần README riêng trong ZIP mô tả giới hạn của chấm mù và việc không lưu cấu hình giải mã của hai phiên.

- [Kiểm tra tệp](checks/pair-integrity.json) xác nhận 606 mục trong ZIP, 12 mục mới và 4 mục thay đổi. Tải và dựng hình đủ 48 trang, kiểm tra khung trang cùng 448 liên kết PDF về đích trang nội bộ. Đã xem trực tiếp trang [44](checks/page-44.png), [45](checks/page-45.png) và [48](checks/page-48.png). Cỡ chữ nhỏ nhất theo bộ kiểm tra từ là 7,81 pt. Chỉ số, ký hiệu và các đoạn rời dưới 7 pt giống bản trước.
- [Dựng lại từ đầu](checks/cleanroom_replay.json) khớp 14 tệp tái tạo và cả hai tệp nộp theo từng byte. [Nhật ký](checks/offline.log) xác nhận 13 phép tổng hợp trong kiểm tra mới. [Overleaf](checks/overleaf.log) cho cùng PDF, không có tham chiếu chưa xác định hoặc dòng tràn ngang.
- [Kiểm tra số liệu](checks/claims.log), [tám phần phân tích](checks/analysis_receipt_v6.json), [16 kiểm thử](checks/regression.log) và [kiểm tra phát hành](checks/release.log) đều đạt. Phạm vi kiểm tra ẩn danh là cặp tệp gửi đi. Bản sao manifest trong checks dùng đường dẫn tương đối từ thư mục study sau giải nén.
- Hai phiên Codex mới kiểm tra riêng cặp tệp cuối, không phát hiện lỗi cản trở nộp. Một cảnh báo sắp xếp lệnh import trong mã kiểm tra xuất phát từ việc thêm thư mục scorer vào đường dẫn trước khi import. Kiểm tra giới hạn trong Codex và dữ liệu cục bộ theo yêu cầu của tác giả. Không có xác nhận từ nhà cung cấp mô hình khác hay phản biện con người.

Hãy đối chiếu [SHA-256](SHA256SUMS.txt) nếu chuyển tệp sang máy khác.
