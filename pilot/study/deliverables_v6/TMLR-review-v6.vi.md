# Đánh giá trước khi nộp TMLR · v6 · 12/12/2026

**Đủ điều kiện về bản thảo và gói tái lập để gửi phản biện.** Hai lượt review độc lập bằng AI đều kết luận PASS. Bài chưa được gửi lên OpenReview. Đánh giá này không dự báo quyết định của tạp chí.

## Hai tiêu chí khoa học

**Bằng chứng cho kết luận.** Kết quả mạnh nhất là so sánh có kế hoạch trước trên cùng 30 khối dữ liệu. Khi thay chỗ trống bằng điểm cũ có thật trong bảng, số phát biểu không đúng tăng từ 57 lên 162 trên 240 ở mỗi điều kiện. Mức tăng là 43,75 điểm phần trăm, khoảng tin cậy 95% từ 34,20 đến 53,30. Phân tích riêng ở Study 3C giữ nguyên bản nháp và thay điểm trong hàng gây nhiễu. Tỷ lệ gán điểm cũ cho đối tượng đích giảm 15,42 điểm phần trăm. Đây là bằng chứng về hành vi trong những phép so sánh đã thiết kế. Chưa đủ bằng chứng để xác định cơ chế nhận thức hay suy rộng sang mô hình lớn.

**Giá trị với người đọc.** Người nghiên cứu chỉnh sửa văn bản dựa trên bảng có thể dùng kết quả này để phân biệt hai việc. Một con số có thể tồn tại trong bảng nhưng thuộc về thí nghiệm khác. Khi đã biết chính xác ô và vị trí cần sửa, thay số trực tiếp khôi phục được 30/30 đoạn SciGen. Câu hỏi còn mở là tìm đúng vị trí và gắn đúng ô khi chỉnh sửa tự do.

## Những điểm dễ bị hỏi

- **SciGen, trang 5–6.** Masking và sinh lại từ bảng khôi phục lần lượt 220/240 và 221/240 giá trị đích. Khoảng tin cậy của chênh lệch là −5,39 đến +4,56 điểm phần trăm. Chưa thể kết luận hai cách tương đương. Chỉ số giữ số nền kiểm tra giá trị có xuất hiện ở đầu ra. Một lần xuất hiện có thể khớp nhiều vị trí nguồn. Trên 23 bài có số nền, chênh lệch trung bình theo bài là +73,42 điểm phần trăm [58,99 đến 87,86]. Chỉ số này chưa đo việc giữ đúng quan hệ ngữ nghĩa.
- **Nhãn, trang 6–7 và Phụ lục D.** Sáu phiếu chấm độc lập còn trống. Nhãn đánh giá bản sửa IR do hai mô hình hỗ trợ và tác giả phân xử. Chỉ phần TabFact riêng dùng nhãn người chấm công khai.
- **Khả năng khái quát, trang 6 và 53.** Kết quả chính dựa trên bốn cấu hình 4-bit. Chỉ 259/1.260 phản hồi hosted được lưu, gồm cả đầu ra trống hoặc bị cắt. Phần này chỉ có tính thăm dò. Không có lượt suy luận hosted mới.
- **Trình bày.** Hình 1 còn dày và một số chữ viết tắt được giải thích muộn. Trang 5 có thể mô tả cụ thể hơn việc bỏ dấu phần trăm và dấu sao khỏi ô số. Đây là góp ý nhỏ. Bản đã review được giữ nguyên.

## Phạm vi kiểm tra

Phiên Codex độc lập đọc cặp PDF/ZIP, tính lại các so sánh chính và chấm lại 360 bản sửa SciGen. Gemini 4 Neon đánh giá độc lập nội dung trích từ trang 1–7, thông tin PDF, tóm tắt kiểm tra ZIP và các đoạn mã, macro, hướng dẫn liên quan. Gemini không chạy lại gói. Các phép kiểm tra cục bộ tái tạo PDF và ZIP giống từng byte trong môi trường đã ghim phiên bản. Gói nguồn Overleaf biên dịch cục bộ cho cùng PDF. Chưa chỉnh dự án Overleaf trực tuyến.

Khi nộp, dùng revision-study-double-blind.pdf và reproducibility-double-blind.zip. Tệp overleaf-v6-double-blind.zip chỉ dành cho chỉnh sửa. Các biên bản kiểm tra và báo cáo này dành cho tác giả.

Việc xác nhận đóng góp của tác giả, tính nguyên gốc, đồng thuận, hồ sơ OpenReview và các khai báo liên quan thuộc về tác giả. Phạm vi kiểm tra không bao gồm các tài khoản này.

Đối chiếu với [tiêu chí TMLR](https://jmlr.org/tmlr/acceptance-criteria.html), [hướng dẫn nộp bài](https://jmlr.org/tmlr/author-guide.html), [quy định về công cụ AI](https://jmlr.org/tmlr/faq.html) và [chính sách tác giả](https://jmlr.org/tmlr/editorial-policies.html).
