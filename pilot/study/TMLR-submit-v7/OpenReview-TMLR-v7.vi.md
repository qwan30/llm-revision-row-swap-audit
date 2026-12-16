# Chuẩn bị hồ sơ TMLR · Bản 7

Tài liệu nội bộ ngày 16/12/2026. Chỉ tải lên hai tệp trong [anonymous](anonymous/), gồm [bản thảo](anonymous/revision-study-double-blind.pdf) và [supplement](anonymous/reproducibility-double-blind.zip). Giữ riêng bản nguồn Overleaf, các báo cáo và thư mục checks. Các đoạn tiếng Anh bên dưới dùng cho biểu mẫu. Chưa gửi bài hoặc thanh toán.

## Title

When Similar Results Get Swapped: Editing Stale Numerical Claims Against Tables

## Abstract

An editor updating a results paragraph can retain a score that belongs to a different experiment in the same table. We tested four local four-bit models (3.84B–8.03B parameters) on 30 paired information-retrieval blocks. In the prespecified comparison, replacing placeholders with stale scores increased non-correct target claims from 57/240 to 162/240 (+43.75 percentage points, 95% paired-block interval [+34.20, +53.30]). In a separate test with the draft fixed, the parser detected stale scores assigned to the target in 70/240 slots when a distractor row contained those scores and 33/240 after a matched substitution. On 30 SciGen excerpts with planted errors, donor values recurred in 53/240 cases under direct editing and 6/240 when editors filled two known gaps. Gap filling and table-only generation recovered 220/240 and 221/240 target values, respectively. More background values reappeared with gap filling. When both spans and target cells were supplied, direct replacement restored all 30 excerpts.

## Key claims

1. Across four local four-bit checkpoints and 30 paired retrieval blocks, replacing two draft placeholders with stale scores increased the non-correct target claim rate by 43.75 percentage points (57/240 to 162/240). The log and editing instructions were held fixed within each pair.
2. On 30 separate, selected English and Gaming blocks with the stale draft held fixed, the frozen parser detected more stale scores assigned to the target with the original distractor row than with its matched replacement (70/240 versus 33/240, a pooled difference of 15.42 percentage points).
3. On 30 SciGen excerpts with two planted errors each, donor values recurred less often when filling known gaps than under direct editing (6/240 versus 53/240). Gap filling and table-only generation recovered 220/240 and 221/240 target values, respectively. Direct replacement restored all 30 excerpts when both spans and target cells were supplied.

## Keywords

Scientific text revision, numerical factuality, table grounding, language model evaluation, information retrieval

## Research vision

Bản nháp cho tác giả tự xác nhận theo định hướng nghiên cứu thực tế, mỗi tác giả cần câu trả lời riêng.

I study how to make machine-assisted scientific editing auditable. This project tests whether an editor assigns a reported number to the correct experiment and identifies when a direct table lookup can repair a known error.

## AI assistance

Có thể dùng khi biểu mẫu hỏi về việc sử dụng AI. Bổ sung các công cụ hoặc quy trình khác nếu có.

AI tools assisted with manuscript revision, code and consistency checks. For the post hoc Study 3C sensitivity analysis, two blinded sessions of the same AI model extracted scores from archived revisions. No independent human annotations were collected for this check. The prespecified parser results remain primary. The manuscript separately describes AI-assisted reference labels for the verifier analyses.

## Kiểm tra trước khi gửi

- [TMLR](https://www.jmlr.org/tmlr/) thông báo nhận bài trở lại ngày **04/01/2027**. Kiểm tra biểu mẫu chính thức lúc mở cổng.
- Theo [hướng dẫn tác giả](https://www.jmlr.org/tmlr/author-guide.html), xác nhận hồ sơ OpenReview đã được kích hoạt và đầy đủ, thông tin cơ quan thực tế, tác giả, xung đột lợi ích, tài trợ, nghiên cứu trên người và đề xuất action editor phù hợp. Các khai báo cá nhân chưa được xác minh. Kiểm tra tình trạng nộp song song, công bố trước và liên kết bản cũ nếu đây là lần nộp lại.
- Theo [cập nhật chính sách 2027](https://blog.tmlr.org/2026/a-few-more-policy-updates-for-2027/), kiểm tra hạn mức trượt 365 ngày tính cả bài năm 2026 và phí OpenReview 20 USD. Danh sách key claims sẽ công khai. Danh tính tác giả sẽ được công bố sau quy trình, kể cả với bài bị từ chối hoặc rút. PDF và supplement vẫn phải ẩn danh khi nộp.
- [Định hướng nghiên cứu và phỏng vấn](https://blog.tmlr.org/2026/towards-more-ambitious-and-responsible-research/) có thể được hỏi khi sàng lọc. Cần giải thích vì sao đơn vị suy luận là 30 khối, vì sao chấm lại giữ mức +15,42 nhưng thay đổi khoảng tin cậy, và vì sao không suy rộng sang mô hình lớn từ dữ liệu hosted chưa đầy đủ.
- Giữ kết quả 70/240 và 33/240 trong key claims. Các số 72/240 và 35/240 thuộc phân tích độ nhạy hậu nghiệm ở Phụ lục F, trang 44–45. Hai phiên cùng mô hình có thể mắc chung lỗi. Không gọi đây là đánh giá bởi con người.
