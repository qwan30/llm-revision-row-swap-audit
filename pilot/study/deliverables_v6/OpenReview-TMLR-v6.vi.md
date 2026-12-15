# TMLR · Phiếu chuẩn bị OpenReview cho v6

**Ngày kiểm tra 12/12/2026 · Chưa nộp · Dùng riêng cho tác giả.** Không tải phiếu này lên OpenReview.

[TMLR thông báo mở lại vào 04/01/2027](https://www.jmlr.org/tmlr/). Bản nháp dựa trên [biểu mẫu OpenReview vừa hết hạn](https://api2.openreview.net/invitations?id=TMLR/-/Submission&expired=true) và [thay đổi đã công bố cho tháng 1](https://blog.tmlr.org/2026/towards-more-ambitious-and-responsible-research/). Khi [cổng nộp bài](https://openreview.net/group?id=TMLR) mở lại, đối chiếu tên trường và giới hạn trước khi dùng. Chưa thể kiểm tra biểu mẫu tháng 1 hay điều kiện tài khoản riêng.

## 1. Cần xử lý trước khi tải lên

- [ ] **Đưa v6 về mẫu 10 pt.** Trong ZIP, `study/paper_v6/main.tex` dòng 2 dùng `11pt`. Mẫu gốc dùng `10pt`. Kiểm tra cả các thiết lập đầu trang và lề ở dòng 4–5, cỡ toán ở dòng 7–9 và cỡ bảng ở dòng 40–41. Các tệp `tmlr.sty`, `tmlr.bst`, `fancyhdr.sty` khớp bản chính thức khi bỏ qua khác biệt xuống dòng. TMLR cảnh báo thay đổi cỡ chữ và bố cục có thể dẫn đến từ chối trước phản biện. Xem [mẫu chính thức](https://github.com/JmlrOrg/tmlr-style-file/blob/main/main.tex) và [hướng dẫn nộp](https://www.jmlr.org/tmlr/submissions.html).
- [ ] Sau khi sửa, dựng lại cả PDF và ZIP vì ZIP chứa nguồn LaTeX. Kiểm tra trang đầu, ngắt trang, trích dẫn, ẩn danh, số trang nội dung, tóm tắt, tái lập và mã băm của cặp mới. Không dùng biên bản của cặp cũ để xác nhận tệp mới.
- [ ] Xác nhận danh sách tác giả, hồ sơ, hạn mức, tuyên bố của từng người, lịch sử nộp, nguồn hỗ trợ và nghiên cứu có người tham gia ở mục 3.

## 2. Nội dung tiếng Anh có thể sao chép

### Title

When Similar Results Get Swapped: Editing Stale Numerical Claims Against Tables

### Abstract

A number copied from a results table can still be wrong for the experiment named in a draft. We test how stale draft scores affect revision in four local 3.84B–8.03B four-bit model configurations. In the prespecified comparison across 30 information-retrieval blocks, replacing placeholders with stale in-table scores increased non-correct target claims from 57/240 to 162/240 (+43.75 percentage points, 95% paired-block interval [+34.20, +53.30]). In a separate paired audit with the draft fixed, substituting the two scores in a distractor row changed the rate at which the original scores were assigned to the target, from 70/240 with the original row to 33/240 with the matched replacement. On 30 SciGen excerpts with planted errors, masking two known stale spans reduced recurrence of the injected values from 53/240 to 6/240. The masked and table-only outputs contained the values of 248/256 and 52/256 source background-number occurrences, respectively. With both spans and target cells supplied, a deterministic patch restored all 30 original excerpts.

Tiêu đề 79/250 ký tự. Tóm tắt 158 từ, 1.060/5.000 ký tự. Đã nối dòng từ trang 1 thành một đoạn và giữ nguyên số liệu.

### Loại bài và tệp

| Trường | Giá trị dự kiến |
|---|---|
| Submission Type | **Regular submission (no more than 12 pages of main content)**. Bản hiện tại có References bắt đầu ở trang 7. Tổng 53 trang gồm cả tài liệu tham khảo và phụ lục. |
| PDF | `revision-study-double-blind.pdf` · 916.942 byte · giới hạn cũ 50 MB |
| Beyond PDF | Để trống. Bài dùng PDF thông thường. |
| Supplementary Material | `reproducibility-double-blind.zip` · 19.262.409 byte · ZIP tự chứa, tối đa 100 MB. Không tải gói nguồn Overleaf vào đây. |
| License | CC BY 4.0 theo thiết lập TMLR. Giữ thông báo giấy phép riêng của tài liệu bên thứ ba trong ZIP. |
| Signatures | Nếu được hỏi, chọn hồ sơ OpenReview của người nộp có tên trong danh sách tác giả. |

[Hướng dẫn tác giả](https://jmlr.org/tmlr/author-guide.html) yêu cầu ẩn danh cả bài và phụ lục. Cặp hiện tại có 53 trang US Letter, metadata tác giả là Anonymous, khai báo AI ở trang 1 và chi tiết ở trang 7. ZIP có 607 mục, kiểm tra toàn vẹn đạt, 162/162 tệp bằng chứng khớp. Chuẩn bị với giả định tài liệu sẽ được công khai.

## 3. Tác giả cần xác nhận

### Authors / Author IDs

Chọn đúng hồ sơ đang hoạt động của **từng người**, theo thứ tự thống nhất. Tên thật đi vào mục tác giả trên hệ thống. Giữ tên ẩn trong tệp. Không lấy tên tài khoản máy hoặc chủ Overleaf làm danh sách tác giả.

| Thứ tự | Tên đầy đủ trên OpenReview | Profile ID dạng ~Name1 | Đơn vị và email đã xác minh | Đồng ý bản cuối và đủ hạn mức |
|---|---|---|---|---|
| 1 | Chờ xác nhận | Chờ xác nhận | Chờ kiểm tra | Chờ xác nhận |

Thêm một hàng cho mỗi đồng tác giả. Kiểm tra lịch sử công tác, công bố, cố vấn, cộng tác và xung đột cá nhân hoặc tổ chức trong hồ sơ, đặc biệt ba năm gần đây. Mỗi tác giả cần đáp ứng điều kiện đóng góp và chịu trách nhiệm về bài. TMLR không cho thêm hoặc bỏ tác giả sau khi nộp. Đối chiếu [chính sách tác giả và xung đột](https://jmlr.org/tmlr/editorial-policies.html) và [công cụ kiểm tra hạn mức theo năm](https://www.cs.cmu.edu/~nihars/quota/author.html?A=9&N1=2&NA=9&rule=generalized) cho năm nộp thực tế.

### Broader research vision and agenda · yêu cầu công bố cho tháng 1/2027

[Thông báo của ban biên tập](https://blog.tmlr.org/2026/towards-more-ambitious-and-responsible-research/) yêu cầu mỗi tác giả viết 1–2 câu trong một ô chung, ghi tên trước từng phần. Nội dung sẽ công khai khi danh tính được mở. Dưới đây là gợi ý cho một tác giả, chỉ dùng sau khi tự xác nhận và chỉnh theo kinh nghiệm thật. Thay phần trong ngoặc vuông, mỗi người viết riêng.

> [Full name]: I am interested in how language models can help researchers update scientific reports without assigning a result to the wrong experiment. This study tests when a plausible number in an earlier draft survives revision and informs my longer-term goal of linking each numerical claim to the table cell that supports it.

### Lịch sử nộp và tính nguyên gốc

- [ ] Xác nhận bài chưa từng bị TMLR từ chối. Nếu đúng, bỏ trống **Previous TMLR Submission URL** và **Changes Since Last Submission**. “v6” chỉ là số phiên bản nội bộ.
- Nếu từng bị từ chối, kiểm tra quyền nộp lại và tình trạng ẩn danh của bài cũ. Cung cấp URL forum cũ và mô tả thay đổi đối với chính lần nộp đó, tối đa 5.000 ký tự theo mẫu cũ. Không dùng URL Overleaf.
- [ ] Xác nhận không nộp song song và không tái sử dụng văn bản, hình hoặc kết quả từ bài đã công bố, đã được nhận hoặc đang gửi ở nơi phản biện có xuất bản lưu trữ. Phân biệt preprint và workshop không lưu trữ theo [chính sách TMLR](https://jmlr.org/tmlr/editorial-policies.html).

### Competing Interests · tối đa 5.000 ký tự theo mẫu cũ

Chờ xác nhận của tất cả tác giả về 36 tháng tính lùi từ lúc nộp. Kiểm tra quan hệ ngoài những gì hồ sơ đã nêu, kể cả việc làm, trợ cấp, thù lao, tài trợ thiết bị, GPU, quyền dùng cloud và tín dụng API được tặng. Việc dùng dịch vụ có trả phí không tự chứng minh có tài trợ. Nếu không có gì cần khai, điền `N/A`. Nếu có, dùng sự kiện cụ thể.

> [Author] received [type of support] from [organization] during [dates]. The support covered [resources or work]. The organization’s role in the design, analysis, writing and publication decision was [describe accurately].

### Human Subjects Reporting · tối đa 5.000 ký tự theo mẫu cũ

Dự kiến `N/A` **nếu tác giả xác nhận** không thực hiện thí nghiệm với người tham gia. V6 dùng bộ dữ liệu đã có và đầu ra mô hình. Nhãn TabFact có sẵn. Phiếu chấm độc lập cho các đoạn IR còn trống. Không mô tả đánh giá có AI hỗ trợ thành khảo sát người dùng. Nếu có nghiên cứu với người tham gia, khai đánh giá đạo đức, tên hội đồng và mã phê duyệt hoặc căn cứ miễn xét duyệt nếu có theo hồ sơ thật.

### Nguồn tài trợ và AI

[Hướng dẫn tác giả](https://jmlr.org/tmlr/author-guide.html) có nhắc nguồn tài trợ. Mẫu gần nhất không tách riêng ô Funding. Chuẩn bị tên nhà tài trợ, mã tài trợ và vai trò nếu có. Nếu được hỏi riêng và đúng sự thật, có thể dùng “This work received no external funding.”

Theo [FAQ của TMLR](https://jmlr.org/tmlr/faq.html), khai báo dùng LLM phải có ở trang 1. Nếu biểu mẫu mới hỏi thêm, bản tóm tắt dựa trên trang 1 và 7 là

> The authors used AI assistants for study design, implementation, manuscript drafting, internal review and exploratory annotation. Two separate Codex sessions rated a blinded sample of Study 3 passages, and a third AI session adjudicated disagreements. The paper distinguishes these exploratory labels from independent human judgments. The authors take responsibility for the analyses, results and claims.

## 4. Dự phòng nếu mẫu thay đổi

Mẫu gần nhất không có trường Keywords, TLDR hay cover letter riêng. Chỉ dùng các gợi ý sau nếu cần.

**Keywords**  
language model evaluation, table-grounded text revision, numerical factuality, scientific writing, factual consistency

**TLDR**  
Across four local language model configurations, plausible stale scores increased revision errors. Masking known stale spans reduced recurrence of the injected values in scientific excerpts.

## 5. Sau khi nộp trong tương lai

Theo [hướng dẫn nộp bài](https://www.jmlr.org/tmlr/submissions.html), TMLR gửi email yêu cầu đề xuất Action Editors sau khi nhận bài. Có thể cân nhắc các tên dưới đây theo [danh sách biên tập viên](https://jmlr.org/tmlr/editorial-board.html). Lọc xung đột của mọi tác giả và đối chiếu danh sách thực tế trước khi chọn. Chưa đề cử hay liên hệ ai.

| Ứng viên | Lý do phù hợp |
|---|---|
| [Mirella Lapata](https://openreview.net/profile?id=~Mirella_Lapata1) | Sinh văn bản, suy luận ngôn ngữ và tóm tắt liên quan đến giữ đúng quan hệ giữa số và ngữ cảnh. |
| [Michel Galley](https://openreview.net/profile?id=~Michel_Galley1) | Sinh ngôn ngữ tự nhiên và đánh giá các bản sửa do mô hình tạo. |
| [Fabrizio Silvestri](https://openreview.net/profile?id=~Fabrizio_Silvestri2) | NLP và truy hồi thông tin phù hợp với phần đánh giá trên bảng kết quả tìm kiếm. |

Từ tháng 1, một số bài có thể được chọn để phỏng vấn tác giả. Mỗi người nên tự giải thích được cách ghép cặp 30 khối, vì sao Study 3C giữ nguyên bản nháp, giới hạn khi biết sẵn vị trí lỗi SciGen, nguồn nhãn verifier và vì sao 259/1.260 phản hồi hosted không đủ để suy rộng. [Thông báo chính thức](https://blog.tmlr.org/2026/towards-more-ambitious-and-responsible-research/)

## Mốc đối chiếu v6 hiện tại

Cặp trong [thư mục hai tệp](./TMLR-submit-v6/) khớp biên bản review và tái lập trước đó. Các mã dưới đây chỉ áp dụng cho bản 11 pt đã kiểm tra.

- PDF SHA-256 `95dd42ff649125635117d95196dd8b2ef718cb2f54b93aa212839433834348be`
- ZIP SHA-256 `8992cf3c550bfee658c769656247045fa36a40580596101dc05a724adb296c7b`
