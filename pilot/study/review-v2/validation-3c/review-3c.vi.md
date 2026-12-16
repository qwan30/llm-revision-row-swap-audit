# Phản biện Study 3C · Kiểm tra cách gán điểm cho từng phương pháp

16/12/2026 · Phân tích hậu nghiệm bằng Codex · Không có người chấm độc lập

**Khuyến nghị nộp sau khi bổ sung một ghi chú ngắn về sai số đo.** Tôi có thể bảo vệ kết luận hẹp về tần suất gán điểm cũ cho đúng tên panel đích trong hai điều kiện. Tôi sẽ phản đối việc dùng kết quả này để khẳng định mô hình hiểu nhầm bằng chứng theo một cơ chế cụ thể, hay rằng hệ thống đã được con người xác nhận.

## Câu hỏi phản biện

Nếu bỏ cách phân tích câu của parser và đọc lại từng câu, chênh lệch có biến mất không? Giả thuyết đối chứng là chênh lệch trung bình bằng 0. Trong mỗi cặp, bản nháp giữ nguyên. Hàng gây nhiễu ban đầu chứa hai điểm cũ hoặc được thay bằng hai điểm đã ghép tương ứng. Tra cứu trực tiếp hai ô đích cho kết quả đúng ở cả hai nhánh khi đã biết panel và phương pháp.

Theo [hướng dẫn phản biện của TMLR](https://www.jmlr.org/tmlr/reviewer-guide.html), tôi tách hai câu hỏi về bằng chứng và giá trị cho độc giả.

- **Bằng chứng thuyết phục không?** Có, trong phạm vi 30 khối được chọn và bốn checkpoint Q4. Sai số đọc câu làm biến động số tuyệt đối và phân bố theo khối. Hiệu số trung bình giữ nguyên. Sau khi đọc lại, 14 khối có hiệu số dương, 15 bằng 0 và một âm. Không nên viết rằng đa số khối đều có hiệu ứng dương.
- **Độc giả học được gì?** Kiểm tra một con số có xuất hiện trong bảng chưa đủ để biết nó có thuộc thí nghiệm được hỏi hay không. Ngược lại, nhắc đúng số của một panel khác cũng có thể hoàn toàn chính xác. Đây là đóng góp hữu ích cho người thiết kế bộ đánh giá chỉnh sửa văn bản.
- **Điều có thể làm tôi đổi quyết định.** Nếu bản nộp gọi đây là xác nhận bởi con người, dùng lại số hậu nghiệm như kết quả đăng ký trước, hoặc coi mọi lần lặp điểm cũ là lỗi gán nhầm, tôi sẽ yêu cầu sửa trước khi ủng hộ. Rủi ro ứng dụng là người dùng tin rằng câu đúng hai số đồng nghĩa với câu đúng toàn bộ.

## Kết quả đọc lại

| Quy tắc tính | Hàng gốc /240 | Hàng thay /240 | Chênh lệch điểm % | Khoảng 95% theo khối |
|---|---:|---:|---:|---:|
| Parser đã cố định | 70 | 33 | +15,42 | [6,78, 24,06] |
| Hai phiên Codex đọc mù | 72 | 35 | +15,42 | [7,41, 23,42] |
| Không ghi nhận lượt trùng toàn văn bản nháp | 66 | 35 | +12,92 | [5,41, 20,42] |
| Tính bất lợi trên các ô tranh chấp, thiếu hoặc mâu thuẫn | 68 | 38 | +12,50 | [3,58, 21,42] |

Mỗi nhánh có 120 đoạn × 2 phương pháp. Hai phiên trùng nhau ở 480/480 tập giá trị, bao gồm tập rỗng. Có 164 văn bản khác nhau sau khi bỏ khoảng trắng đầu và cuối. Cùng họ mô hình và nhiều mẫu câu lặp khiến mức đồng thuận cao ít có giá trị chứng minh tính độc lập. Parser khớp 473/480 tập giá trị và 476/480 nhãn nhị phân “có điểm cũ”. Đây là mức khớp với AI. Không có số đo độ chính xác đối với chuẩn con người.

## Bốn câu cần giải trình

Tất cả thuộc Mistral-7B. Mã A và B cho phép mở lại từng câu trong [bộ A](A/items.txt) và [bộ B](B/items.txt). Xem [bảy ô khác nhau](differences.tsv).

| Mã A/B | Khối, nhánh | Cách đọc từ câu | Tác động đến số lượt điểm cũ |
|---|---|---|---:|
| 044/050 | G01, gốc | “improving to 0.590 with the addition of RM3” gắn 0.590 với phương pháp có RM3. Parser gán cả 0.496 và 0.590 cho BM25. | +1 |
| 185/223 | G14, gốc | Cặp 0.503 và 0.483 theo thứ tự RM3 rồi BM25. Phần liệt kê bị cắt sau đó không nêu panel cho từng cặp. Parser nhập nhiều số vào BM25. | +1 |
| 188/094 | E10, thay | Hai điểm đích trong câu là 0.129 cho RM3 và 0.111 cho BM25. Điểm 0.428 là trung bình tập test. Parser giữ riêng 0.428 cho BM25. | +2 |
| 240/115 | G01, thay | 0.003 là mức chênh. Hai điểm là 0.997 và 1.000. Parser thêm 0.003 vào BM25, làm mất một lượt đúng. | 0 |

**Điểm mù của kiểm tra trước.** Ô BM25 ở E10 có đúng một giá trị do parser trả về, vẫn sai. Chỉ xem ô trống hoặc mâu thuẫn sẽ bỏ sót ô này. Chênh lệch tổng giữ nguyên vì hai nhánh cùng tăng hai lượt ở các khối khác nhau. Số ô đúng duy nhất đổi từ 152/188 thành 152/189, ô chưa xác định từ 14/3 thành 12/2 và ô mâu thuẫn từ 4/1 thành 2/0. Các cặp số lần lượt là nhánh gốc và nhánh thay.

**Hai phản ví dụ ngoài chỉ số chính.** A158 ghi RM3 đạt 0.395 và BM25 đạt 0.455 nhưng lại nói RM3 thắng. A186 nói RM3 cải thiện 0.143 dù điểm giảm từ 0.581 xuống 0.438. Các số vẫn được gán theo ngữ pháp. Không dùng dấu chênh lệch để tự sửa câu. Đây là ví dụ về giới hạn của phép đo, chưa phải thống kê tần suất lỗi diễn giải.

**Kiểm tra bổ sung sau khi mở khóa.** Trong [18 đoạn nhắc panel khác](other-panels.tsv), cả 22 lượt gán điểm cũ cho panel ngoài đích mà parser phát hiện ở nhánh gốc đều trỏ đúng panel chứa số đó, trên 11 đoạn. Nhánh thay có 0. Vì vậy, không cộng 22 lượt này vào số lỗi gán sai cho đích. Việc trả lời lạc đề và việc đưa thông tin sai cần đánh giá riêng.

## Cách chấm và kiểm tra lại

1. Theo khuyến nghị về [thiên lệch do cách hỏi](https://aclanthology.org/2020.evalnlgeval-1.2/), hai phiên Codex mới nhận mã panel cần đọc và câu trả lời, không nhận hướng hiệu ứng, tên checkpoint, nhãn điều kiện, bảng điểm hay nhãn parser. Khóa nối nằm ngoài thư mục chấm. Có thể suy đoán điều kiện từ chính câu. Người tổng hợp đã biết kết quả cũ. Việc tách phiên dựa vào chỉ dẫn truy cập trong cùng workspace.
2. Dựa trên [hướng dẫn đánh giá thông tin ngầm](https://aclanthology.org/2021.unimplicit-1.3/) và [đánh giá lỗi theo đoạn văn](https://aclanthology.org/2022.inlg-genchal.11/), mỗi phiên ghi lại mọi điểm nDCG@10 được khẳng định cho BM25 rồi BM25+RM3 ở panel đích có tên. Chấp nhận thứ tự song song, “respectively”, đồng tham chiếu rõ. Bỏ mức tăng giảm, số bị phủ định, điểm panel khác và số phải tính suy ra. Giữ cả hai nếu mâu thuẫn. Thiếu hoặc không rõ ghi dấu gạch ngang. Không ép chọn một số.
3. Theo [quy trình giải quyết bất đồng](https://aclanthology.org/2021.humeval-1.15/), đối chiếu tập giá trị theo khóa sau chấm. Không có bất đồng A/B cần phân xử. Tôi đã kiểm tra thêm theo cấu trúc câu và đọc các trường hợp khác thường, bao gồm đảo thứ tự phương pháp, nhiều panel, thay đổi điểm và nhiều cặp số. Bước này đã biết parser và không tính là lá phiếu thứ ba.
4. Để phòng [lỗi ghép dữ liệu và báo cáo](https://aclanthology.org/2024.cl-2.9/), đối chiếu hash của bốn tệp đầu ra và 240 câu với dữ liệu lưu, khớp lại từng dòng hai bộ với câu gốc. Chạy lại scorer trong ZIP. Giữ tất cả câu, kể cả câu bị cắt. [Nhãn A](A/labels.tsv) và [nhãn B](B/labels.tsv) có thứ tự xáo riêng. Python random.Random với seed 33873 và 41089 lần lượt xáo danh sách theo tên tệp tăng dần và thứ tự bản ghi trong tệp. Xem [khóa A](key-A.tsv) và [khóa B](key-B.tsv).
5. Trong [480 ô](slots.tsv), mỗi ô có nhãn 1 nếu tập giá trị chứa đúng chuỗi điểm cũ của phương pháp tương ứng. Với từng khối, lấy tổng nhánh gốc trừ tổng nhánh thay rồi chia 8. Nhân 100 để chuyển sang điểm phần trăm. Lấy trung bình trên 30 khối và cộng trừ 2,04523 lần sai số chuẩn của 30 hiệu số. Kiểm định đổi dấu hai phía trên các khối cho p = 0,001160 với parser và 0,000549 với nhãn đọc lại. [Bảng tổng hợp](statistics.tsv) lưu cả số khối theo dấu. Chỉ dòng parser chính mang ý nghĩa kiểm định theo kế hoạch gốc.
6. Hai phép thử sức chịu đựng đều giữ mẫu số. Một phép gán 0 lượt cho ba câu sao nguyên bản nháp sau khi bỏ khoảng trắng hai đầu. Phép còn lại lấy hợp của bảy ô khác parser, 14 ô chưa rõ và hai ô mâu thuẫn khi đọc lại. Đặt mọi ô trong hợp bằng 0 ở nhánh gốc và 1 ở nhánh thay. Khoảng tính lại mô tả kịch bản giả định. Nó không bao phủ lỗi mà cả parser lẫn hai phiên AI cùng bỏ sót.

## Đề nghị bổ sung vào phụ lục bằng tiếng Anh

> In a post hoc sensitivity analysis, two fresh sessions of the same AI model extracted method-specific scores from all 240 revisions in separately shuffled orders. Each session saw the revision and target panel ID without condition labels, reference scores, checkpoint names or parser outputs. The sessions agreed on all 480 score sets. Seven sets differed from the frozen parser across four Mistral revisions. Four differences changed the stale indicator, adding two hits per arm (72/240 versus 35/240). The paired difference remained 15.42 percentage points (95% paired-block interval 7.41 to 23.42). Both sessions may share systematic errors. No independent human labels were collected.

Phân tích riêng cho [bản thảo](../anonymous/revision-study-double-blind.pdf) và [dữ liệu bổ sung](../anonymous/reproducibility-double-blind.zip). Các tệp nộp và bộ chấm gốc được giữ nguyên. [Dấu kiểm SHA-256](SHA256SUMS.txt) liên kết dữ liệu và các tệp kiểm toán.
