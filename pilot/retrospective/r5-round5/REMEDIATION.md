# Bản sửa sau audit vòng 5

Bản ghi này đối chiếu [bốn phát hiện vòng 5](EXPERIMENT_AUDIT.md) với PDF ẩn danh có SHA-256 `d830f729f8c696146a3e15bc89a6da3be39e6f92eb274d4dc20b1a1508ad8601` và ZIP có SHA-256 `1df1221c886f1d9946badc6024b5eb8ddc395f746b2a6e514bf7bedf96021fed`.

| Phát hiện | Bằng chứng trong bản phát hành |
|---|---|
| So sánh giữa hai nguồn nhãn | Trang 19 báo số lần chấp nhận sai của V5 và MiniCheck theo nguồn nhãn. Trong Study 2C, hai bộ xác minh chấp nhận sai lần lượt 2/76 và 13/76 đoạn lỗi đã phân xử. Cả hai đều chấp nhận sai 0/2 đoạn lỗi có nhãn đồng thuận. Trong Study 3, các số tương ứng là 0/139 và 25/139 ở nhóm phân xử, 0/67 và 2/67 ở nhóm đồng thuận (McNemar hai phía, p = 0,50). |
| Giá trị p của phép thử tương đương | Trang 7 và 9 ghi p = 0,0806 cho phép thử ghép cặp theo 24 block đã đóng băng và p = 0,113 cho mô hình hiệu ứng ngẫu nhiên chéo. Cả hai cho bằng chứng chưa đủ để xác lập tương đương trong biên ±5 điểm. |
| Báo cáo review ngoài | Chạy CLI với báo cáo ghi `revise` và với báo cáo ghi `pass` cho PDF cũ đều bị từ chối. Trong cả hai trường hợp, receipt trước và sau giống từng byte. Bộ kiểm tra đối chiếu văn bản báo cáo nhúng, phán quyết, phiên, track, phạm vi do reviewer khai và ba hash. Chỉ track được review mới nhận receipt ngoài. Danh tính và tính độc lập do reviewer tự khai. Bản phát hành này dùng receipt tự động. |
| Nguồn gốc nhãn | Trang 9, hướng dẫn tái lập và sổ phân xử ghi rõ việc đối chiếu hai bản sao trên panel NUBN có AI hỗ trợ. Chưa có xác nhận cá nhân của người duyệt cho mục này. So với bản phát hành trước, trong 1.046 bản ghi chỉ trường ghi chú phân xử của `S3G_ed5b46bd5e42` đổi. |

## Tái lập

Workspace đạt 97/97 test. Chạy từ ZIP độc lập đạt 95 test, hai test bỏ qua vì thiếu gói chấm v1 và corpus SciFact gốc. Kiểm tra lineage, ba bản freeze và cả tám phần của audit phân tích đều đạt. Bộ phân tích Study 3 đóng băng cho mức tăng 43,75 điểm phần trăm ở chỉ số chính và 53,75 điểm ở chỉ số phụ so khớp giá trị gây nhiễu. Dựng và đóng gói trong thư mục sạch tái tạo đúng từng byte của PDF và ZIP ẩn danh. PDF có 25 trang, phần Limitations bắt đầu ở trang 9.
