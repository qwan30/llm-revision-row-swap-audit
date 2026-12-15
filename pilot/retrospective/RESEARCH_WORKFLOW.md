# Quy trình cho nghiên cứu tương lai (bài 2)

Bài 2 là một nghiên cứu riêng, chưa bắt đầu. Quy trình này chuyển các bài học từ [toàn bộ bài 1](PAPER_1_REVIEW.md), gồm cả v1 và v2, thành các bước có thể áp dụng khi bắt đầu đề tài mới.

Dùng file này làm brief khởi động trong Antigravity, Codex hoặc Claude Code. Điền [mẫu run](RUN_TEMPLATE.md), rồi yêu cầu agent tự thực hiện từ hợp đồng nghiên cứu đến bản thảo có thể tái lập. Tác giả giữ quyền duyệt nội dung khoa học cuối cùng và quyết định nộp. Có thể áp dụng quy trình cho chủ đề mới đã được xác định.

## 1. Hợp đồng nghiên cứu trước khi chạy

Viết một câu hỏi, một đóng góp có thể bị bác bỏ và một câu nêu vì sao baseline mạnh nhất chưa trả lời câu hỏi. Chốt population, đơn vị chia, đơn vị suy luận, endpoint và contrast chính, quy tắc xử lý run lỗi, mức khác biệt có ý nghĩa với bài và ngân sách CPU/GPU/thời gian. Dùng `paper-search` rồi `scoop-check` để tìm công trình gần nhất và đối chiếu từng claim novelty. Chốt cách ghi nhận kết quả null hoặc trần đo.

Preflight trên 1–2 ca dev qua đường chạy thật, gồm cả một ca sai có bằng chứng. Kiểm tra quyền nguồn, revision/license/hash, parser, metric, model/runtime và giới hạn tài nguyên. Mỗi run phải ghi loại nguồn sinh thực tế: dữ liệu đo, output model hoặc dữ liệu mô phỏng. Fixture mô phỏng cần đánh dấu ngay khi tạo. Trace thiếu nguồn sinh hoặc model ID thì dừng stage sử dụng số liệu.

## 2. Bốn vai trò đủ để bắt đầu

| Vai trò | Phạm vi | Bàn giao |
| --- | --- | --- |
| Lead nghiên cứu | Giao thức, ngân sách, nhật ký thay đổi và phạm vi claim. | Một manifest của run và một bảng theo dõi claim. |
| Agent dữ liệu và thí nghiệm | Thu nhận, làm sạch, chia theo origin, sinh panel, baseline, training và inference. Có thể tách Data/ML nếu thực sự chạy song song trên file khác nhau. | File nguồn, lineage, cấu hình, raw response, lỗi, checkpoint và bảng số tự sinh. |
| Reviewer phương pháp | Ngữ cảnh mới, đọc evidence gốc trước khi xem kết luận. Kiểm tra mẫu, thống kê, đánh nhãn và lỗi đo; có quyền chặn freeze hoặc release bằng bằng chứng. | Từng finding có severity, đường dẫn, số liệu hoặc lệnh kiểm tra và ảnh hưởng đến claim. |
| Writer và citation | Lấy số từ bảng đã duyệt, đối chiếu primary source cho từng claim tài liệu, dựng bản thảo từ đúng commit. | Bản thảo, bibliography, ZIP tái lập và build log. |

Lead có thể nhận luôn việc writer ở run nhỏ. Reviewer giữ ngữ cảnh riêng. Chỉ chuyển lên hội đồng nhiều vai trò khi có bất đồng cụ thể ảnh hưởng kết luận. Các reviewer dùng cùng model family vẫn có ích để tìm lỗi; ghi đúng quan hệ family và quyền đã dùng. Cross-family review cần xác nhận model thực tế, context riêng, input có hash và phản hồi hoàn chỉnh. Khi lỗi quota, giữ trạng thái `BLOCKED`, checkpoint và quay lại route đã khai báo; thay backend có ý nghĩa khoa học thì tạo run mới.

## 3. Lặp trên dev, đóng băng rồi mới mở test

| Gate | Điều kiện để đi tiếp |
| --- | --- |
| G0 · Nguồn và thiết kế | Mỗi input có nguồn, revision, checksum và quyền sử dụng. Mỗi biến thể/clone/augmentation đều có `source_group_id` gốc. Dataset phụ thuộc nhiều nguồn phải ghi mọi nguồn góp vào từng block, gồm distractor và ví dụ dành cho judge. |
| G1 · Split | Tạo bảng TSV `split, block_id, source_group_id` từ lineage thực tế. Chạy checker bên dưới. Với thiết kế cần reuse có chủ đích, chốt đơn vị lấy mẫu và phương pháp xử lý phụ thuộc trước rồi viết test phù hợp thiết kế. |
| G2 · Baseline và dev loop | Baseline đơn giản và baseline mạnh cùng đầu vào, metric và phần cứng khi so hiệu năng. Mỗi vòng ghi giả thuyết, một thay đổi chính, cost, metric, khác biệt dự kiến và quyết định giữ/quay lại. Đo quality cùng coverage, false accept/false reject, latency và missingness khi phù hợp. Chạy ít trước. Dừng theo failure mode đã giải hoặc ngân sách đã chốt. |
| G3 · Kiểm định thước đo | Một bộ fixture mù và một mẫu độc lập để kiểm tra parser/judge. Chốt trước rubric, stratification, cách xử lý bất đồng, tỷ lệ lỗi chấp nhận được và CI theo nhóm. Nếu có gold human, hai người chấm độc lập, lưu nhãn gốc và adjudication. Khi chỉ có model/parser, báo hai estimate, disagreement và độ nhạy. Test xem có thể đoán condition từ blind packet bằng dự đoán ngoài fold, chia fold theo block/origin. |
| G4 · Freeze và held-out | Khóa commit, manifest, metric, analysis script, model/weights, prompt, labels rubric, threshold và kế hoạch kiểm định. Executor không có dữ liệu test trong workspace dev. Runner riêng kiểm tra hash trước khi cấp quyền đọc, ghi timestamp và audit log append-only. Đã chạy test mà sửa rubric hay analysis có ảnh hưởng đến claim thì tạo version mới và holdout mới. |
| G5 · Claim và release | Mỗi claim định lượng trỏ tới input, output, script, denominator và CI. Build PDF/ZIP trong thư mục sạch, giải nén ZIP và replay lại. Đối chiếu version ở abstract/results/tables/bibliography. Reviewer báo từng blocker và bằng chứng. Tác giả duyệt nội dung và quyết định phát hành. |

Chạy preflight chia dữ liệu từ thư mục gói này:

```powershell
python check_splits.py study-splits.tsv
```

Bảng TSV cần một dòng cho mỗi cặp block–nhóm nguồn ở mọi split. `source_group_id` dùng ID gốc đã chuẩn hóa và phải nhất quán sau khi đổi tiền xử lý hoặc ghép panel. Mẫu `beir/trec-covid/topic-17` chỉ một chủ đề ở mọi biến thể. Nếu bộ dữ liệu có clone xuyên corpus, dùng cùng ID cụm cho chúng. Checker kiểm tra trùng theo lineage được cung cấp. Việc suy ra lineage và phát hiện clone thuộc loader.

## 4. Mỗi vòng cần mua được thông tin gì

- **Thử nghiệm biến gây nhiễu.** Nếu muốn đo ảnh hưởng của chênh lệch số, giữ số hàng, vị trí, nhiệm vụ và ID cố định hoặc đặt chúng thành các factor riêng. Ghi trước dự đoán nào sẽ khiến giả thuyết bị bác bỏ.
- **So sánh model.** Đo một rule gần tối ưu trước khi thêm neural model. Tách natural, synthetic và ca lỗi kỹ thuật. Giữ ca bỏ sót trong mẫu số đầu-cuối. Báo latency và cost theo cùng điều kiện. Dùng PR/AUPRC khi lớp lỗi hiếm, và Brier/reliability khi diễn giải xác suất. [Saito và Rehmsmeier](https://pmc.ncbi.nlm.nih.gov/articles/PMC4349800/) · [Gneiting và Raftery](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf).
- **Chọn kết quả.** Chốt contrast chính và họ kiểm định; subgroup và candidate còn lại là exploratory hoặc có hiệu chỉnh. Tách tuning khỏi confirmatory vì chọn phân tích sau khi xem test làm thay đổi giá trị suy luận. [Dwork và cộng sự](https://pubmed.ncbi.nlm.nih.gov/26250683/).
- **Kiểm tra judge.** κ đo agreement trên rubric đã dùng. Kiểm tra đồng thời literal grounding, dấu hiệu model tự ưu ái, disagreement theo lớp và theo nhóm. Giữ raw nhãn để tính lại mức độ nhạy của kết luận. [Zheng và cộng sự](https://arxiv.org/abs/2306.05685).

## 5. Nối với bộ công cụ hiện có

Mỗi host đọc cùng brief này, manifest và evidence. Dùng `wf` hoặc gọi trực tiếp nhánh `wf-research` đã cài. Selector nhận `--host codex`, `--host claude` hoặc `--host gemini` (Gemini CLI và Antigravity). Đi qua `paper-search` và `scoop-check`, chạy `experiment-audit` trước freeze, rồi chạy `citation-crosscheck` khi bibliography ổn định. `idea-spark` dùng khi cần tìm giả thuyết hoặc bài toán mới. `scholar-evaluation` dùng để phát hiện thiếu sót và phản chứng. SLP phù hợp khi các phần việc có thể chạy độc lập và lead kiểm tra artifact trước khi nhận PASS. [Workflow dùng chung và lệnh kiểm tra freeze](<C:/Users/NITRO/.codex/plugins/marketplaces/ecc/skills/wf-research/SKILL.md>).

Selector dùng bản ARIS có `shared-references`. Với workspace bài 1, nó dùng checkout trong `research-tools/ARIS` thay cho overlay thiếu thư mục này. Trước một run mới, kiểm tra bằng một lượt truy xuất paper, một fixture scorer, một reviewer ngữ cảnh mới có phản hồi lưu được và một smoke inference. Claude hoặc Antigravity có thể cung cấp lượt chấm bổ sung nếu model/provider đã được xác nhận. OpenClaw có thể hỗ trợ thu thập nguồn theo cùng schema. Nếu reviewer route chưa khả dụng, quy trình vẫn tự chạy đo và replay trên dev. Kết luận cần review giữ trạng thái provisional.
