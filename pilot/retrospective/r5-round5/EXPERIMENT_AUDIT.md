# R5 sau vòng 4 — báo cáo kiểm tra vòng 5

Ngày 27/11/2026. **Kết luận: kết quả chính của Study 3 tái lập được. Cần chỉnh cách diễn giải ở §4.2 và Phụ lục D, đồng thời sửa cách chứng nhận báo cáo review ngoài.** Phạm vi kiểm tra là PDF ẩn danh và ZIP mà bản bàn giao chỉ định.

## Kết quả đã tái lập

| Hạng mục vòng 4 | Kết quả trên bản mới |
|---|---|
| Bảng 4, trang 7 | Bộ phân tích đóng băng cho 162/240 so với 57/240 claim không đạt, chênh lệch **+43,75 điểm phần trăm**, KTC 95% theo block **[+34,20; +53,30]**. Chỉ số phụ so khớp cùng giá trị gây nhiễu ở hai nhánh là **134/240 so với 5/240**, tức **+53,75 điểm**, KTC **[+44,40; +63,10]**. Chú thích bảng mới giải thích rõ vì sao tỷ lệ giữ số thật sự có trong bản nháp của nhánh stale là 55,83%. Các trường kết quả của Wave 1 khớp khi chạy lại, trừ trường trạng thái đánh giá của con người đã được ghi nhận từ trước. |
| Study 1, hai nhãn có từ “significantly” | Giữ nguyên dự đoán và trọng số, đổi riêng hai nhãn như phân tích độ nhạy đã công bố cho FAR **1,1702% → 1,8344%**, FRR **4,5366% → 4,0843%**. Có **242/281** đoạn thuộc 32 block cũng xuất hiện trong 80 đoạn đã kiểm tra khi phát triển. So khớp văn bản sau khi bỏ khoảng trắng đầu cuối cho 0 đoạn trùng giữa hai nhóm trên đầu vào verifier. |
| Nhãn strict trên panel NUBN | So sánh toàn bộ 1.046 bản ghi với ZIP vòng trước tìm được đúng một bản ghi thay đổi, `S3G_ed5b46bd5e42`. Nhãn strict nay khớp bản sao Qwen. Cả 1.046 nhãn factual giữ nguyên. Có 705 mục trong sổ phân xử và 341 mục giữ đồng thuận hai mô hình, trong đó 129 mục có Phi-4 tham gia. |
| Thứ tự gửi yêu cầu Wave 1 | Erratum ghi đúng seed **2026112499** và gọi trường này là thứ tự gửi trong batch song song. Test trên ZIP dựng lại **240/240** giá trị. |
| Receipt mặc định | Hai trường `automated_packaging_integrity_check` và `independent_review_claimed=false` mô tả đúng nguồn gốc của receipt đang phát hành. Nhánh tùy chọn nhận báo cáo ngoài còn lỗi, mô tả bên dưới. |

## Phát hiện còn mở

### 1. Phụ lục D diễn giải quá rộng về độ nhất quán giữa hai nguồn nhãn

Phụ lục D cho biết kết quả so sánh bộ xác minh nhất quán giữa các đoạn do tác giả phân xử và các đoạn giữ phán quyết đồng thuận của hai mô hình. Kiểm tra lại so sánh `V5_schema` với MiniCheck ở ngưỡng 0,234 cho thấy câu này cần tách chiều chênh lệch quan sát được khỏi bằng chứng thống kê trong từng nhóm.

| Tập đánh giá và nguồn nhãn | Số đoạn bị gán nhãn lỗi | V5 chấp nhận sai | MiniCheck chấp nhận sai | McNemar hai phía | p theo block như Bảng 18 |
|---|---:|---:|---:|---:|---:|
| Study 2C, tất cả | 78 | 2 | 13 | 0,00739 | 0,03244 |
| Study 2C, có phân xử | 76 | 2 | 13 | 0,00739 | 0,02706 |
| Study 2C, giữ đồng thuận | 2 | 0 | 0 | 1 | 1 |
| Study 3, có phân xử | 139 | 0 | 25 | <0,0001 | <0,0001 |
| Study 3, giữ đồng thuận | 67 | 0 | 2 | 0,50 | 0,25684 |

Trong Study 2C, toàn bộ chênh lệch FAR quan sát được đến từ nhóm có phân xử. Trong Study 3, chênh lệch cùng chiều ở cả hai nhóm nhưng chỉ nhóm có phân xử cho bằng chứng rõ khi xét riêng. Đây là phân tích mô tả theo nguồn nhãn, vốn được quyết định một phần bởi bất đồng giữa các giám khảo. Các số trên không chứng minh việc phân xử gây ra khác biệt về hiệu năng. Có thể giữ kết luận chung trên từng cohort và thay câu về hai nhóm bằng số đếm theo nguồn nhãn. [Phụ lục D](../../study/paper/main.tex#L341) · [Phương pháp tính Bảng 18](../../study/render_v4.py#L1587)

### 2. §4.2 gắn nhầm giá trị p với phân tích đóng băng của Study 2B

Chấm lại 384 đoạn ở 24 block × 4 checkpoint × 4 điều kiện cho chênh lệch Near − Far **−2,0833 điểm**. Phép thử tương đương bằng hai kiểm định một phía (TOST) với biên ±5 điểm cho **p = 0,08055** khi dùng chênh lệch ghép cặp theo 24 block như trong phân tích đóng băng. Phân tích độ nhạy theo mô hình hiệu ứng ngẫu nhiên chéo (CRE) cho **p = 0,11265**. §4.2 đặt số 0,113 ngay sau cụm “frozen … TOST”. Nên ghi tên hai phép phân tích ngay cạnh hai con số. Cả hai đều chưa xác lập tương đương ở ngưỡng 0,05. Kiểm định riêng biên gây hại phía trên +5 điểm cho p lần lượt **0,00093** và **0,00192**. [§4.2](../../study/paper/main.tex#L197) · [Bảng kết quả](../../study/paper/generated_v4/study2-contrasts.tex#L11)

### 3. Tùy chọn gắn báo cáo ngoài có thể cấp phán quyết sai phiên bản

Trong thư mục tạm, dùng PDF và ZIP mới với một báo cáo đối chứng ghi rõ `verdict=revise` và SHA-256 của **PDF vòng trước**. Hàm đóng gói vẫn tạo `verdict=pass`, `independent_review_claimed=true` cùng SHA-256 của PDF mới. Bộ kiểm tra chạy với `--strict-blind-manifest` cũng trả về `PASS release`. Mã chỉ yêu cầu tệp báo cáo tồn tại rồi tính hash của tệp đó. Khi dùng chế độ này, cần kiểm tra phán quyết và bộ hash mà người review thực sự đánh giá. Nếu báo cáo chỉ là tài liệu tham chiếu, có thể lưu hash đính kèm và giữ nguyên trạng thái chưa được duyệt. Receipt mặc định của bản mới khai báo chính xác rằng nó được tạo tự động. [Bộ đóng gói](../../study/package_release.py#L512) · [Kiểm tra phán quyết](../../study/verify_release.py#L1166)

### 4. Mô tả nguồn gốc nhãn cần chính xác hơn trong hướng dẫn tái lập

`REPRODUCE.md` mô tả việc phân xử là “item-by-item human table adjudication”. Gói công khai phân biệt được 705 mục có bản ghi phân xử và 341 mục giữ đồng thuận. Với mục NUBN vừa sửa, sổ ghi “Author audit”, bàn giao ghi thao tác sửa của agent, và bằng chứng được cung cấp chưa xác nhận ai trực tiếp duyệt sửa đổi. Nên mô tả đúng quy trình có thể kiểm tra hoặc dẫn xác nhận của tác giả nếu có. Hai giá trị 0,542 và 0,534 trong bản sửa khớp bảng nguồn. [Hướng dẫn tái lập](../../study/REPRODUCE.md#L3) · [Bản ghi phân xử](../../study/evidence/gold_v5/author_item_adjudication_ledger_v5.json#L3622)

## Phạm vi xác minh

- PDF SHA-256 `de19925cdf190fb4250ce02617f729e6a32b42112ad896868d2e3a1a05eb598e`. ZIP SHA-256 `7eadf53abd686c35c5e00929786e13e8d658676157d408979f40b9f56f9e8fad`. Dựng PDF bốn lượt theo UTC và đóng gói lại từ bản giải nén đều khớp từng byte với hai tệp phát hành.
- ZIP độc lập có **94 test đạt, 2 bỏ qua**; kiểm tra lineage, ba lần kiểm tra freeze và tám phần của audit thống kê trên 60 tệp đều đạt. Đối chiếu với ZIP cũ xác nhận không có thay đổi nội dung bản ghi ở 1.008 đầu ra Study 2 và 360 đầu ra Study 3.
- Vòng này dùng đầu ra mô hình đã lưu. Reviewer Codex cùng họ trong phiên riêng gửi phát hiện sơ bộ về Study 2B rồi chạm giới hạn sử dụng trước khi hoàn tất phán quyết. Số liệu ở trên được kiểm tra trực tiếp trong phiên chính. Chưa có phán quyết hoàn tất từ reviewer độc lập cho phiên bản này.
