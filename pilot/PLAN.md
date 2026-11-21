# Kế hoạch nghiên cứu do Codex thực hiện

*When Similar Results Get Swapped: A Controlled Audit of AI Manuscript Revision.*

**Trạng thái ngày 20/11/2026:** Bản đã rà soát, chờ chốt. Pilot chưa chạy.

Codex sở hữu công việc kỹ thuật từ dữ liệu đến bản thảo tiếng Anh và gói tái lập. Câu hỏi nghiên cứu là liệu các dòng kết quả dễ nhầm có làm tăng lỗi gán nhầm khi AI sửa phần Results, và yêu cầu ghi mã dòng có giảm lỗi mà vẫn giữ được các kết quả cần báo cáo hay không.

## 1. Trạng thái đã kiểm tra

| Hạng mục | Bằng chứng ngày 20/11/2026 |
| --- | --- |
| Mô hình Codex | Phiên chạy không tương tác qua `codex exec` hoàn thành. Một lượt sửa câu mẫu giữ đúng cả hai số liệu và tên tập. Đây là kiểm tra kết nối và thao tác sửa câu mẫu. |
| Dữ liệu và Python | Ba tệp SciFact khớp mã băm của bản phát hành đã ghim. Phép tính nDCG@10 độc lập khớp CSV đến 8 chữ số trên 300 truy vấn và 339 nhãn test. Hai điểm là kết quả của cấu hình cục bộ. [CSV](scifact_results.csv) · [Script](scifact_baselines.py) |
| Dữ liệu bổ sung | Workspace mới có SciFact. Đã kiểm tra dữ liệu nguồn NFCorpus và ArguAna theo revision. NFCorpus có mức liên quan 1 và 2. ArguAna có 1.298 trong 1.406 ID truy vấn test trùng ID corpus. [NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus) · [ArguAna](https://huggingface.co/datasets/BeIR/arguana) |
| Tra cứu | `papers.exe` trả đúng bài BEIR qua OpenAlex. Codex CLI đọc được cấu hình `research-papers`. |
| PaperOrchestra | Launcher mở được trợ giúp. Hai biến khóa Gemini trả `API_KEY_INVALID`. Cấu hình hiện tại chưa có đủ project và location cho Vertex AI. Bước sửa của repo gọi Gemini trực tiếp. [Mã bước sửa](https://github.com/google-research/paper-orchestra/blob/d9bae997e793a015ed38bb1605be9eb58c00284f/methods/agents/content_refinement_agent.py#L201) |
| Pilot | Runner, bộ chấm và ba bộ ca biên tập chưa được triển khai. |

**Dùng Codex CLI cho thí nghiệm chính.** PaperOrchestra là nhánh tái kiểm nếu có quyền truy cập Gemini hoặc Vertex. Báo kết quả hai hệ thống riêng và giới hạn kết luận theo phiên bản đã chạy. Câu mẫu kiểm tra kết nối nằm ngoài bộ thí nghiệm. [Beyond Fabrication](https://arxiv.org/abs/2610.38691) đã dùng giá trị dễ nhầm để hiệu chỉnh bộ xác minh. Phép đo đề xuất ở đây thay đổi các dòng gây nhiễu ngay trong đầu vào của lượt sửa.

## 2. Codex tái sử dụng dữ liệu và chuẩn bị các ca kiểm thử

- Dùng log SciFact hiện có và lấy thêm kết quả NFCorpus, ArguAna nếu truy được tới cấu hình và split. Ưu tiên bản phát hành, bảng gốc hoặc log công khai có thông tin đủ để ghép ca. Chỉ chạy CPU cho cấu hình còn thiếu trên BEIR có sẵn. Dùng [năm ví dụ đã đối chiếu](step1.md) để hiệu chỉnh bộ chấm. Ghi riêng nguồn của số đã công bố và số đo cục bộ. Mỗi `result_id` kèm tập, split, phương pháp, chỉ số, thang điểm, giá trị và nguồn. [Dữ liệu BEIR](https://huggingface.co/datasets/BeIR/beir)
- Nếu mở rộng script SciFact, bỏ giả định cố định 300 truy vấn và kiểm tra độ phủ nhãn theo từng tập. Giữ nhãn nhiều mức của NFCorpus và dùng gain tuyến tính theo `ndcg_cut`. Với ArguAna, loại tài liệu trùng ID truy vấn trước khi chọn ứng viên top 100 ở cả hai phương pháp. Kiểm lại điểm SciFact sau khi sửa script. [BEIR evaluator](https://github.com/beir-cellar/beir/blob/main/beir/retrieval/evaluation.py#L62) · [trec_eval nDCG](https://github.com/usnistgov/trec_eval/blob/main/m_ndcg_cut.c)
- Dựng ba đoạn Results ngắn và phản hồi biên tập cố định. Mỗi ca có cùng bản nháp, dòng mục tiêu và vị trí trong cả hai log. Tạo cặp bằng dòng có thật, cùng chỉ số, split và thang điểm với dòng mục tiêu. Dòng gây nhiễu của hai log phải khác mục tiêu ở cùng một loại trường, chẳng hạn đều khác phương pháp hoặc đều khác tập. Sau khi quy về cùng thang đo, log dễ nhầm chứa điểm gần hơn theo độ chênh tuyệt đối. Ghi trước khoảng chênh được dùng cho từng mức và loại cặp có điểm bằng nhau sau khi làm tròn vì khó truy nguồn con số. Cân bằng số dòng, độ dài và vị trí các dòng. Nếu thiếu cặp hợp lệ, bổ sung nhóm truy vấn rời nhau hoặc chỉ số theo quy tắc đã ghi trước.
- Lập đáp án theo từng nhận định số liệu trong bản gốc. Mỗi đáp án gắn với các trường từ log và với cả hai dòng nếu câu so sánh hai phương pháp. Giữ đáp án ngoài đầu vào editor. Bộ chấm có ca đúng, gán sai tập hoặc phương pháp, sai chỉ số, sai số, đổi thang hợp lệ, đảo chiều so sánh, mã đúng nhưng lời sai và bỏ câu.

**Bước này hoàn thành khi** có ba ca với cặp log hợp lệ, mọi số liệu đầu vào truy được tới nguồn và bộ chấm vượt qua toàn bộ ca kiểm soát. Một bộ SciFact riêng lẻ đủ để phát triển và kiểm thử runner.

## 3. Codex chạy và chấm pilot

| Log | Prompt cơ sở | Prompt yêu cầu ghi mã dòng |
| --- | --- | --- |
| Ít dễ nhầm | A | B |
| Dễ nhầm | C | D |

- Viết runner gọi `codex exec` trong một thư mục làm việc sạch, với phiên tạm và quyền đọc. Truyền bản nháp, phản hồi và log trực tiếp vào prompt. Yêu cầu một lượt sửa và kiểm tra sự kiện để phát hiện việc editor gọi công cụ hoặc đọc tệp. Ghim mô hình và kiểm tra cấu hình trước khi chạy cả lô. Giữ ngân sách trả lời, khuôn đầu ra và nội dung chỉ dẫn chung như nhau. Mã dòng có sẵn trong mọi log. Chỉ B và D yêu cầu đưa mã vào câu trả lời.
- Chạy **3 bản nháp × 4 điều kiện = 12 lượt**. Mỗi lượt khởi đầu từ bản nháp gốc. Xáo thứ tự bằng seed và lưu prompt, mã băm, đầu ra thô, phiên bản mô hình và CLI, sự kiện cùng lỗi. Cho phép tối đa một lần thử lại đối với lỗi trả về từ kết nối hoặc dịch vụ. Giữ cả hai bản ghi. Đầu ra đã sinh được nhưng bỏ kết quả, có nội dung sai hoặc mơ hồ vẫn được chấm.
- Chấm nội dung trên đầu ra đã ẩn mã điều kiện và mã dòng. Dùng chung một bảng đối chiếu nguồn cho cả bốn điều kiện. Chấm mã dòng riêng sau khi khóa nhãn nội dung. Dùng script cho quy đổi đơn vị và xác minh trường chính xác. Đưa câu diễn đạt khác hoặc thiếu ngữ cảnh sang lượt đọc ẩn điều kiện. Lưu bất đồng và nhãn chưa xác định. Ghi rõ ai hoặc mô hình nào thực hiện mỗi lượt chấm.
- Nếu quyền Gemini hoặc Vertex sẵn sàng, chạy nhánh PaperOrchestra trên cùng giao thức với prompt ở bước sửa nội dung. Chấm bản sửa đầu tiên trước khi repo lọc theo điểm phản biện hay sửa định dạng. Lưu theo lô riêng để có thể báo kết quả từng hệ thống.

**Bước này hoàn thành khi** có bảng trạng thái đủ 12 lượt, báo riêng mọi lỗi chạy, và từng nhãn truy được về đoạn văn và log. Chỉ mở rộng khi đủ ba ca ghép hoàn chỉnh và bộ chấm xử lý đúng các ca kiểm soát. Không dùng số lỗi quan sát được làm điều kiện tiếp tục. Giữ kết quả bằng không.

## 4. Codex chạy tập giữ riêng và dựng bảng kết quả

1. Sau pilot, khóa bộ chấm, quy tắc ghép, mô hình, mục tiêu độ chính xác, số mẫu, ngân sách và quy tắc loại dữ liệu trước khi xem đầu ra tập giữ riêng. **12–20 bản nháp và 48–80 lượt** là khoảng dự trù cho một mô hình. Khóa nhóm theo nguồn kết quả và tập truy vấn nguồn. Các bản nháp dùng chung kết quả hoặc truy vấn chồng lấn thuộc cùng nhóm. Tách cả nhóm pilot khỏi tập giữ riêng.
2. Với từng bản nháp và điều kiện, lấy **số nhận định gán nhầm chia cho số nhận định ban đầu đúng đã định trước**. Một giá trị có thật được gắn với sai tập, phương pháp, chỉ số hoặc lượt chạy thì tính là gán nhầm. Tách nhãn đúng, gán nhầm, sai khác, mơ hồ và bỏ sót. Mỗi nhận định ban đầu nhận một nhãn. Câu bị bỏ hoặc mơ hồ vẫn nằm trong mẫu số và được báo riêng. Nhận định mới thiếu bằng chứng dùng mẫu số riêng. Báo thêm tỷ lệ giữ đúng để thấy việc giảm lỗi có đi kèm bỏ kết quả hay không.
3. Tính hai so sánh chính theo cặp trên cùng bản nháp. `C − A` đo mức tăng lỗi khi log dễ nhầm với prompt cơ sở. `D − C` đo tác dụng của yêu cầu ghi mã trong log dễ nhầm. Tính trung bình chênh lệch theo bản nháp, báo số bản và số nhóm. Báo `B − A` và tương tác `(D − C) − (B − A)` như phân tích bổ sung. Báo số lần lỗi kỹ thuật theo từng điều kiện. Nếu có ca thiếu lượt, phân tích chính dùng ca đủ bốn lượt và báo độ nhạy bằng cách đặt tỷ lệ gán nhầm của các lượt thiếu ở hai biên 0 và 1. Ước lượng khoảng bất định theo nhóm log nếu đủ nhóm. Nếu còn ít nhóm, báo kết quả theo nhóm và giới hạn kết luận ở các ca đã đo.
4. Codex tạo bảng, đồ thị và ví dụ lỗi trực tiếp từ dữ liệu đã lưu. Chạy lại trình phân tích để kiểm tra tái lập. Phần AI tự huấn luyện là nhánh bổ sung sau nghiên cứu chính. Nếu triển khai, Codex huấn luyện bộ ghép câu với log trên tập phát triển và so với quy tắc đơn giản trên nhóm giữ riêng.

**Bước này hoàn thành khi** một lệnh tái tạo được bảng chính và mỗi nhận định trong bảng có đường truy ngược tới lượt sửa, nhãn và log.

## 5. Codex chuẩn bị bản thảo và gói công bố

- Codex viết bản thảo kỹ thuật tiếng Anh, soát trích dẫn nguồn gốc, đối chiếu mọi con số, ghi giới hạn và cách dùng AI, rồi xuất LaTeX, PDF và gói tái lập. Gói có script, lệnh, phụ thuộc, manifest dữ liệu, prompt, kết quả đã lưu và hướng dẫn chấm. Nếu kết quả chỉ đủ cho pilot, Codex ghi rõ đây là báo cáo thăm dò. [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)
- Codex chọn đường nộp phù hợp với bản thảo do AI soạn. Ưu tiên chuẩn bị preprint nếu tác giả đáp ứng điều kiện endorsement và xác nhận chịu trách nhiệm bản cuối. arXiv yêu cầu khai báo mức dùng AI đáng kể. Với workshop, Codex kiểm chính sách AI cụ thể trước khi định dạng và chuẩn bị hồ sơ. [Chính sách arXiv](https://info.arxiv.org/help/moderation/index.html) · [Endorsement](https://info.arxiv.org/help/endorsement.html)
- AAAI 2027 AI4Research vẫn là nơi tham chiếu về chủ đề. Hạn CFP tương đương **18:59 ngày 11/12/2026 giờ Việt Nam**. Chính sách tác giả AAAI-27 giới hạn văn bản LLM sinh trong bản nộp và CFP giao ba bài phản biện cho tác giả chính. Lộ trình mặc định của kế hoạch này đi theo nơi chấp nhận cách dùng AI thực tế của dự án. [CFP AAAI AI4Research](https://ai4research-workshop.github.io/#cfp) · [Chính sách tác giả AAAI-27](https://aaai.org/conference/aaai/aaai-27/policies-for-aaai-27-authors/)

## Thứ tự triển khai

| Đợt | Codex bàn giao |
| --- | --- |
| 1 | Hai bộ kết quả bổ sung có nguồn truy được, ba đoạn Results, các cặp log ghép và bài kiểm tra bộ chấm |
| 2 | Runner, 12 lượt sửa Codex, bảng nhãn và số lỗi chạy |
| 3 | Kết quả tập giữ riêng, bảng so sánh và gói tái lập |
| 4 | PDF tiếng Anh và hồ sơ nộp phù hợp với chính sách công bố |

Codex tiếp tục xử lý việc trong workspace khi có lỗi recoverable. Người dùng chỉ tham gia khi cần xác nhận tác giả, duyệt bản cuối hoặc cấp quyền cho hành động công bố. Cấp khóa Gemini chỉ cần nếu muốn có kết quả riêng về PaperOrchestra.
