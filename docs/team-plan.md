# Kế hoạch làm việc cho 2 người

| | mảng chính | người phụ trách |
|---|---|---|
| **Thành viên A** | thị giác máy tính, luồng thời gian thực, cảnh báo Telegram | Lê Minh Hoàng |
| **Thành viên B** | tra cứu tài liệu, fine-tune LLM, chatbot, giao diện | Huỳnh Trung Nghĩa |

Hai mảng chạy song song và gặp nhau ở `InspectionResult` (xem [`architecture.md`](architecture.md)).
Người không phụ trách sẽ review, để cả hai nắm được toàn bộ hệ thống.

Độ lớn là ước lượng tương đối: **S** gọn trong một buổi, **M** vài buổi, **L** nhiều buổi và nên tách nhỏ hơn
khi bắt đầu.

**Tránh nhầm mã:** mã ở tiêu đề task (A7, B2…) là mã **task**. Mã trong [`experiment-plan.md`](experiment-plan.md)
là mã **thí nghiệm**, được ghi kèm chữ "thí nghiệm" khi dễ nhầm. Ví dụ task A7 là metric phân vùng, còn thí nghiệm A7 là so
sánh backbone. Tên run nên có tiền tố `exp-`.

## 1. Cách làm chung

1. Mỗi task một branch: `a3-classifier-matrix`, `b4-bm25`. Không đẩy thẳng lên `main`.
2. PR nhỏ, ghi: câu hỏi cần trả lời, thay đổi gì, cách kiểm tra, kết quả. CI phải xanh.
3. Người review phải chạy lại được ít nhất một lệnh trong PR.
4. **Giảng lại:** trước khi merge, tác giả giải thích trong 10 phút, người review đặt 3 câu hỏi kiểu
   phỏng vấn. Câu nào chưa trả lời được thì ghi vào sổ học của mình.
5. Commit trước khi chạy GPU. Run ghi lại commit và cờ `git_dirty`; run có `git_dirty: true` không
   được dùng làm kết quả chính thức.
6. Chạy GPU tốn tiền: ước lượng thời gian, chạy smoke trước, báo người kia trước khi chạy cả ma trận.
7. Không commit ảnh gốc, checkpoint, token.

**Một task xong khi:** có test, CI xanh, tài liệu liên quan đã cập nhật, số liệu do script sinh ra, đã
review và giảng lại.

## 2. Thứ tự

| đợt | Thành viên A | Thành viên B | kết quả của đợt |
|---|---|---|---|
| 0 | T0.1, T0.2 | T0.1, T0.3 | hợp đồng dữ liệu, kho tài liệu |
| 1 | A1, A2, A3 | B1, B2, B3 | baseline phân loại; bộ câu hỏi chuẩn |
| 2 | A14, A4, A5, A6, A7 | B4, B5, B6 | kết quả phân loại cuối, bảng so sánh backbone và tra cứu |
| 3 | A8, A9, A10, A11 | B7, B14, B8, B9 | phân vùng; chọn xong LLM gốc; trả lời có trích dẫn |
| 4 | A12, A15, A16, A17 | B10, B11, B15 | kiểm tra theo thời gian thực; dữ liệu fine-tune |
| 5 | A18, A19, A20 | B16, B17, B12 | bot Telegram; chatbot dùng LLM đã fine-tune; giao diện |
| 6 | A13, J1, J3 | B18, B19, B13, J1, J2, J3 | hệ thống nối liền, báo cáo cuối |

Mỗi đợt kết thúc bằng một thứ demo được. Nếu thiếu thời gian, dừng ở cuối một đợt và viết báo cáo, không bắt đầu
nhiều phần dở dang. Phần tối thiểu để dự án vẫn có ý nghĩa là hết đợt 3.

## 3. Đợt 0 — làm chung

### T0.1 Chốt `InspectionResult` · M · cả hai
- **Làm:** viết schema bằng Pydantic cho `InspectionResult`, tin nhắn khung hình (`FrameMessage`) và sự kiện cảnh báo (`AlertEvent`). `decision` nhận `PASS`, `FAIL` hoặc `REVIEW`. Tạo file JSON mẫu: PASS, FAIL một vùng, FAIL nhiều vùng, REVIEW, thiếu segmentation, có cảnh báo.
- **File:** `src/indvis/contracts.py`, `tests/fixtures/inspections/`.
- **Lý thuyết:** thiết kế API, phiên bản schema, validation.
- **Xong khi:** JSON sai bị từ chối với thông báo rõ; B dùng được file mẫu mà không cần model của A.

### T0.2 Thiết lập làm việc chung · S · A làm, B review
- **Làm:** bật bảo vệ nhánh `main`, kiểm tra CI chạy trên GitHub, thêm mẫu PR, đặt ngân sách Modal.
- **Xong khi:** một PR thử không merge được nếu CI đỏ hoặc chưa có review.

### T0.3 Chọn kho tài liệu · M · B làm, A review
- **Làm:** chọn tài liệu công khai về kiểm tra bằng mắt và kiểm soát chất lượng. Ứng viên để kiểm tra: NIST/SEMATECH e-Handbook, FAA AC 43-204, cùng tài liệu của chính repo này. Viết thêm 3–5 quy trình QC và ghi rõ là tổng hợp. Xem [`data-plan.md`](data-plan.md).
- **File:** `data/knowledge/sources.yaml` ghi URL, giấy phép, ngày tải, sha256.
- **Lý thuyết:** bản quyền dữ liệu, data card.
- **Xong khi:** từng nguồn có giấy phép đã đọc và ghi lại; nguồn không rõ giấy phép bị loại.

## 4. Thành viên A — thị giác máy tính

### A1 Recall tại FPR cố định · S · review: B
- **Vì sao:** đặc tả yêu cầu recall tại FPR ≤ 1% và ≤ 5%, code chưa có.
- **Làm:** thêm hàm vào `evaluation/metrics.py`, đưa vào `metrics.json` kèm bootstrap CI.
- **Lý thuyết:** đường ROC, Neyman–Pearson, score trùng nhau.
- **Xong khi:** test có ví dụ tính tay và đối chiếu `sklearn.metrics.roc_curve`. Lưu ý val chỉ có 313 mẫu tốt, nên FPR ≤ 1% nghĩa là tối đa 3 mẫu loại nhầm.

### A2 Run Modal đầu tiên · S · cần: commit sạch · review: B
- **Làm:** tải dữ liệu lên volume, chạy `check_data`, smoke, rồi A2 seed 42 theo [`m2-classification.md`](milestones/m2-classification.md).
- **Lý thuyết:** container, volume, AMP, đọc learning curve.
- **Xong khi:** JSON trong `reports/experiments/` có commit, `git_dirty: false`, thời gian và bộ nhớ GPU đo thật.

### A3 Ma trận A0–A4 · M · cần: A1, A2 · review: B
- **Làm:** chạy từng config, sau đó lặp 3 seed cho hai cấu hình tốt nhất. Viết script gộp bảng kết quả.
- **Lý thuyết:** transfer learning, mất cân bằng lớp, augmentation, phương sai theo seed.
- **Xong khi:** bảng trung bình ± độ lệch chuẩn do script sinh; kết luận nói rõ khác biệt nào chưa vượt nhiễu.

### A4 Phân tích lỗi phân loại · M · cần: A3 · review: B
- **Làm:** xem mọi false negative và false positive trên val, chia nhóm theo diện tích và độ tương phản.
- **Lý thuyết:** error analysis, calibration, reliability diagram.
- **Xong khi:** báo cáo nêu kiểu lỗi chính kèm số lượng và một đề xuất có thể kiểm chứng.

### A5 Đánh giá test một lần · M · cần: A4, A14 · review: B
- **Làm:** script nhận checkpoint và ngưỡng đã đóng băng, ghi nhật ký mỗi lần chạm test, từ chối chạy lần hai cho cùng họ model.
- **Lý thuyết:** tuning trên test làm lạc quan kết quả ra sao, bootstrap CI.
- **Xong khi:** có bảng val cạnh test; test tự động chứng minh lần chạy hai bị chặn.

### A6 Dữ liệu phân vùng · M · review: B
- **Làm:** dataset trả ảnh và mask, augmentation biến đổi cả hai như nhau, mask dùng nội suy nearest.
- **Lý thuyết:** nội suy, lấy mẫu khi vùng lỗi rất nhỏ.
- **Xong khi:** test chứng minh ảnh và mask lật, xoay khớp nhau; mask luôn là 0/1.

### A7 Metric phân vùng · M · review: B
- **Làm:** Dice, IoU, pixel ROC-AUC, tỉ lệ lỗi được tìm thấy ở IoU ≥ 0,1 và 0,3.
- **Lý thuyết:** Dice và IoU, micro và macro, connected components.
- **Xong khi:** quy ước cho mask rỗng được viết rõ và có test; metric tính trên kích thước ảnh gốc.

### A8 U-Net, thí nghiệm B0–B2 · L · cần: A6, A7 · review: B
- **Làm:** U-Net nhỏ, U-Net với encoder ResNet-18, loss BCE + Dice, app Modal để train.
- **Lý thuyết:** encoder–decoder, skip connection, transposed convolution và upsampling, Dice loss.
- **Xong khi:** overfit được một tập rất nhỏ; có bảng B0–B2 trên val.

### A9 Ablation B3–B5 và test · M · cần: A8 · review: B
- **Làm:** so loss, so độ phân giải, chọn ngưỡng pixel, chấm test một lần bằng cơ chế của A5.
- **Lý thuyết:** focal loss, thiết kế ablation.
- **Xong khi:** mỗi ablation chỉ đổi một biến; có gallery gồm cả ca sai.

### A10 Grad-CAM so với mask · S · cần: A3 · review: B
- **Làm:** đo Grad-CAM của bộ phân loại chồng lên mask thật bao nhiêu.
- **Lý thuyết:** Grad-CAM, giới hạn của các phương pháp giải thích.
- **Xong khi:** trả lời được bằng số: bộ phân loại có nhìn đúng chỗ không?

### A11 Xuất ONNX · M · cần: A5 · review: B
- **Làm:** xuất model, so output với PyTorch, đo p50, p95 trên CPU.
- **Lý thuyết:** đồ thị tính toán, quantization, đo độ trễ có warm-up.
- **Xong khi:** sai lệch nằm trong dung sai đặt trước; quyết định PASS/FAIL trên val không đổi.

### A12 API kiểm tra ảnh · M · cần: T0.1, A11 · review: B
- **Làm:** `POST /v1/inspections` nhận ảnh, trả `InspectionResult`; `GET /healthz`, `GET /readyz`.
- **Lý thuyết:** FastAPI, giới hạn kích thước upload, ảnh độc hại, idempotency.
- **Xong khi:** ảnh hỏng, quá lớn, sai định dạng trả lỗi 4xx; tiền xử lý dùng chung code với lúc train.

### A13 Drift và tải · M · cần: A12 · review: B
- **Làm:** theo dõi phân bố độ sáng, điểm số, tỉ lệ FAIL; giả lập đổi ánh sáng; chạy load test.
- **Lý thuyết:** data drift và concept drift, PSI, kiểm định KS.
- **Xong khi:** drift giả lập bị phát hiện, dữ liệu bình thường không báo động giả quá mức đã đặt trước.

### A14 So sánh backbone (thí nghiệm A7) · M · cần: A3 · review: B
- **Vì sao:** cần bằng chứng cho câu "vì sao dùng model này".
- **Làm:** thêm `timm` và các backbone trong [`model-selection.md`](model-selection.md), chạy 3 seed, đo độ trễ CPU, viết phiếu quyết định.
- **Lý thuyết:** học tự giám sát, ViT và CNN, linear probe và fine-tune, so sánh nhiều lần.
- **Xong khi:** bảng có AP, recall tại FPR 5%, CI, p95 và giấy phép; phiếu quyết định nêu lý do loại từng model.

### A15 Camera mô phỏng và hàng đợi · M · cần: T0.1 · review: B
- **Làm:** phát ảnh validation theo các chế độ trong [`data-plan.md`](data-plan.md), đẩy vào Redis Streams.
- **File:** `src/indvis/streaming/camera.py`, `queue.py`.
- **Lý thuyết:** hàng đợi, Poisson, backpressure, giao ít nhất một lần.
- **Xong khi:** cùng seed cho cùng thứ tự và thời điểm; hàng đợi đầy thì có báo động; test chạy được không cần Redis.

### A16 Worker thời gian thực (thí nghiệm E0–E3) · L · cần: A11, A15 · review: B
- **Làm:** đọc hàng đợi, chạy ONNX, ghi bảng `inspections`, phát sự kiện, ack sau khi ghi.
- **Lý thuyết:** idempotency, transaction, định luật Little, p99.
- **Xong khi:** tắt worker giữa chừng rồi bật lại không mất và không ghi trùng ảnh; có bảng độ trễ E0–E3 do script sinh.

### A17 Cảnh báo tỉ lệ lỗi (thí nghiệm E5) · S · cần: A16 · review: B
- **Làm:** p-chart theo cửa sổ, cảnh báo khi vượt giới hạn, chống báo lặp.
- **Lý thuyết:** kiểm soát quá trình bằng thống kê, báo động giả, độ trễ phát hiện.
- **Xong khi:** phát hiện được đợt tăng lỗi giả lập; báo số báo động giả trên đoạn bình thường.

### A18 Bot Telegram gửi cảnh báo (thí nghiệm E4) · M · cần: A17, B11 · review: B
- **Làm:** liên kết tài khoản, bảng `outbox`, gộp tin, giờ yên lặng, nút xác nhận hoặc báo nhầm. Theo [`architecture.md`](architecture.md) mục 9.
- **File:** `src/indvis/notify/`.
- **Lý thuyết:** outbox pattern, rate limit, quản lý secret, phân quyền.
- **Xong khi:** test bằng client giả cho lỗi 429, mất mạng và người chưa liên kết; tắt Telegram thì đường nhanh vẫn chạy.

### A19 Phản hồi và chọn mẫu gán nhãn lại · M · cần: A18 · review: B
- **Làm:** lưu xác nhận của người dùng, chọn mẫu gần ngưỡng để xem lại, xuất danh sách ứng viên cho lần train sau.
- **Lý thuyết:** active learning, thiên lệch khi chỉ xem lại ảnh FAIL, phiên bản dữ liệu.
- **Xong khi:** mọi phản hồi truy được về người, model và ngưỡng; có lấy mẫu ngẫu nhiên cả ảnh PASS để ước lượng lỗi lọt.

### A20 Tìm ca tương tự · M · cần: A14, A16 · review: B
- **Làm:** cắt vùng lỗi, lấy embedding từ backbone ở A14, lập chỉ mục FAISS, trả về ca giống nhất kèm quyết định cũ.
- **Lý thuyết:** embedding ảnh, metric learning, tìm kiếm vector.
- **Xong khi:** hai người chấm độc lập top 5 của 30 ca và báo độ đồng thuận; so với chọn ngẫu nhiên. Không gọi kết quả là "cùng loại lỗi", vì dữ liệu không có nhãn loại lỗi.

## 5. Thành viên B — NLP, tra cứu, LLM

### B1 Nạp tài liệu · M · cần: T0.3 · review: A
- **Làm:** đọc PDF và HTML thành văn bản, chuẩn hoá Unicode, giữ tiêu đề và số trang.
- **File:** `src/indvis/rag/ingest.py`.
- **Lý thuyết:** Unicode NFC, tokenization, nhiễu khi đọc PDF.
- **Xong khi:** chạy lại cho kết quả giống hệt; mỗi đoạn truy ngược được về nguồn và trang.

### B2 Chunking · M · cần: B1 · review: A
- **Làm:** hai cách: cắt cố định có chồng lấn, và cắt theo tiêu đề.
- **Lý thuyết:** đánh đổi cỡ chunk, chồng lấn, metadata.
- **Xong khi:** không mất chữ, không vượt giới hạn token; ID của chunk ổn định.

### B3 Bộ câu hỏi chuẩn · M · cần: B1 · review: A
- **Làm:** viết tay ít nhất 60 câu, gồm tiếng Việt, tiếng Anh và câu không có đáp án; gắn đoạn đúng; chia dev và test. Mỗi người tự gắn nhãn riêng một phần chung.
- **Lý thuyết:** xây dữ liệu đánh giá, Cohen's kappa.
- **Xong khi:** đóng băng trước B5; báo độ đồng thuận giữa hai người.

### B4 BM25 và metric tra cứu · M · cần: B2, B3 · review: A
- **Làm:** tự viết BM25, recall@k, MRR, nDCG; đối chiếu với `rank-bm25`.
- **Lý thuyết:** TF-IDF, BM25, chỉ mục ngược.
- **Xong khi:** có kết quả C0; ví dụ tính tay khớp code.

### B5 Tìm kiếm bằng vector · M · cần: B4 · review: A
- **Làm:** so 5 embedding trong [`model-selection.md`](model-selection.md) bằng FAISS chính xác, tách câu tiếng Việt và câu tiếng Anh.
- **Lý thuyết:** sentence embedding, contrastive learning, cosine, HNSW và IVF.
- **Xong khi:** có kết quả C1; ghi model, phiên bản, giấy phép; test không cần tải model.

### B6 Hybrid và rerank · M · cần: B5 · review: A
- **Làm:** gộp bằng RRF, so 3 reranker với không rerank, thử cỡ chunk.
- **Lý thuyết:** RRF, bi-encoder và cross-encoder, bootstrap theo cặp.
- **Xong khi:** bảng C0–C4 có CI và độ trễ; chấm test một lần cho cấu hình đã chọn.

### B7 Chạy LLM trên máy cá nhân · M · review: A
- **Làm:** chạy `llama-server` với một file GGUF, so CPU với GPU tích hợp (Vulkan), viết interface client và client giả cho test.
- **Lý thuyết:** KV cache, quantization, băng thông bộ nhớ, ước lượng RAM.
- **Xong khi:** đo được RAM, thời gian tới token đầu và token/giây với prompt ngắn và prompt RAG dài; LLM tắt thì client báo lỗi rõ, không treo.

### B8 Trả lời có trích dẫn · L · cần: B6, B14 · review: A
- **Làm:** ghép ngữ cảnh, prompt có phiên bản, trích dẫn theo ID đoạn, từ chối khi thiếu nguồn.
- **Lý thuyết:** prompt, context window, hallucination, sampling.
- **Xong khi:** code kiểm tra mọi trích dẫn trỏ tới đoạn có thật; có kết quả D0–D2 trên dev.

### B9 Báo cáo kiểm tra · M · cần: T0.1, B7 · review: A
- **Làm:** từ `InspectionResult` sinh báo cáo nháp theo JSON schema.
- **Lý thuyết:** structured output, giới hạn của constrained decoding.
- **Xong khi:** mọi con số khớp đầu vào khi kiểm tra bằng code; báo cáo không nêu loại lỗi hay nguyên nhân không có nguồn.

### B10 Đánh giá LLM và an toàn · M · cần: B8, B9 · review: A
- **Làm:** chấm độ bám nguồn, từ chối đúng và sai; thử prompt injection cài trong tài liệu.
- **Lý thuyết:** faithfulness, LLM chấm LLM và thiên lệch của nó, prompt injection gián tiếp.
- **Xong khi:** có bảng kết quả kèm ca thất bại; bộ thử injection chạy lại được bằng một lệnh.

### B11 API hỏi đáp và lưu trữ · M · cần: B8 · review: A
- **Làm:** `POST /v1/questions`, `POST /v1/inspections/{id}/report`, lưu phản hồi của người dùng.
- **Lý thuyết:** SQL, migration, timeout, retry, streaming.
- **Xong khi:** LLM hỏng thì API trả lỗi rõ ràng và phần kiểm tra ảnh không bị ảnh hưởng.

### B12 Giao diện · M · cần: A12, B11 · review: A
- **Làm:** xem dòng ảnh đang kiểm tra (đẩy bằng SSE hoặc WebSocket), tỉ lệ lỗi, vùng lỗi; tải ảnh lẻ; khung chat; sửa quyết định kèm lý do. Có chế độ demo phát lại kết quả đã ghi sẵn để đưa lên Vercel.
- **Lý thuyết:** human-in-the-loop, automation bias.
- **Xong khi:** người dùng thấy điểm, ngưỡng, nguồn trích dẫn; mọi lần sửa được lưu lại.

### B13 Theo dõi LLM · M · cần: B11 · review: A
- **Làm:** ghi độ trễ từng bước, số token, chi phí, phiên bản prompt, tỉ lệ từ chối.
- **Lý thuyết:** log, metric, trace; p50 và p95; dữ liệu nhạy cảm trong log.
- **Xong khi:** từ một câu trả lời tìm lại được đúng các đoạn đã dùng và phiên bản prompt.

### B14 Chọn LLM gốc (thí nghiệm D4) · M · cần: B6, B7 · review: A
- **Làm:** chạy 4 ứng viên trong [`model-selection.md`](model-selection.md) với cùng prompt, cùng đoạn tài liệu, tắt chế độ suy nghĩ; viết phiếu quyết định.
- **Lý thuyết:** đánh giá LLM, so sánh theo cặp, đánh đổi chất lượng và độ trễ.
- **Xong khi:** bảng có chất lượng kèm CI, độ trễ, RAM, giấy phép; người chấm không biết câu trả lời của model nào.

### B15 Dữ liệu hội thoại · L · cần: T0.1, B3, B14 · review: A
- **Làm:** viết và đóng băng 100 kịch bản đánh giá trước, rồi tạo khoảng 500 hội thoại train theo [`data-plan.md`](data-plan.md).
- **File:** `data/chat/`, `src/indvis/llm/dataset.py`, data card.
- **Lý thuyết:** chat template, loss masking, leakage theo mẫu câu, dữ liệu tổng hợp.
- **Xong khi:** code chứng minh train và đánh giá không chung mẫu câu; mỗi dòng có nguồn và giấy phép; A duyệt lại một phần mẫu.

### B16 Fine-tune LLM (thí nghiệm D5, D6, D8) · L · cần: B10, B15 · review: A
- **Làm:** `modal_apps/train_llm.py` dùng TRL và PEFT, LoRA 16-bit; overfit 10 mẫu trước, rồi train thật; gộp adapter, đổi sang GGUF, đánh giá lại trên máy cá nhân (thí nghiệm D8).
- **Lý thuyết:** LoRA, SFT, catastrophic forgetting, learning curve, lượng tử hoá.
- **Xong khi:** có bảng D5, D6, D8; kết luận nói rõ fine-tune có hơn prompt cộng RAG hay không, kể cả khi câu trả lời là không.

### B17 Chatbot gọi tool · L · cần: B8, B11 · review: A
- **Làm:** vòng lặp gọi tool chỉ đọc, nhớ hội thoại, kiểm tra số liệu và trích dẫn bằng code. Bắt đầu với model gốc, thay bằng bản fine-tune nếu D5 và D8 tốt hơn.
- **Lý thuyết:** function calling, giới hạn số bước, phân quyền tool.
- **Xong khi:** đạt mục tiêu đã chốt trên bộ kịch bản; tham số sai, tool lỗi và câu hỏi vượt quyền đều có test.

### B18 Chatbot trong Telegram · S · cần: A18, B17 · review: A
- **Làm:** nối chatbot vào bot, thêm `/status`, `/report`, `/ask`; hiện trạng thái đang trả lời khi LLM khởi động.
- **Lý thuyết:** webhook và long polling, phiên hội thoại, giới hạn tần suất theo người dùng.
- **Xong khi:** mỗi người chỉ thấy lịch sử của mình; LLM hỏng thì lệnh `/status` vẫn trả lời.

### B19 Báo cáo cuối ca · S · cần: A18, B17 · review: A
- **Làm:** SQL tính số liệu của ca, LLM viết phần lời, gửi qua Telegram theo giờ hẹn.
- **Lý thuyết:** tác vụ định kỳ, kiểm tra số liệu trong văn bản sinh ra.
- **Xong khi:** mọi con số khớp kết quả SQL khi kiểm tra bằng code; LLM hỏng thì vẫn gửi bản chỉ có số.

## 6. Làm chung ở cuối

### J1 Nối toàn hệ thống · M · cần: A18, B12, B17
- **Xong khi:** một lệnh dựng được hệ thống bằng Docker Compose; test đi từ khung hình mô phỏng tới cảnh báo và câu trả lời của chatbot, dùng LLM và Telegram giả.

### J2 Rà soát bảo mật · S · cần: J1 · B làm, A review
- **Xong khi:** đã kiểm tra upload, token, phân quyền, dependency; mỗi vấn đề có cách xử lý hoặc lý do chấp nhận.

### J3 Báo cáo cuối và demo · M · cần: J1
- **Xong khi:** mỗi người trình bày được phần của người kia; báo cáo có kết quả âm tính và hạn chế.

## 7. Mở rộng, chỉ làm khi phần chính đã xong

| ý tưởng | học được gì | điều kiện |
|---|---|---|
| PatchCore | phát hiện bất thường chỉ từ ảnh tốt | có kết quả A5 để so |
| DPO sau SFT (D7) | học từ cặp trả lời tốt – kém | B16 còn lỗi lặp lại, có người chọn cặp |
| Tự train một model ngôn ngữ rất nhỏ từ đầu | tokenizer, attention, vòng lặp pretrain | chỉ để học, không dùng trong chatbot |
| Shadow và canary cho model mới | phát hành an toàn, model registry | A16 xong, có hai model để so |
| Hỏi bằng giọng nói tiếng Việt | nhận dạng giọng nói (PhoWhisper) | B18 xong |
| So với model nhìn ảnh – ngôn ngữ (VLM) | VLM không train có thay được model chuyên không? | A5 xong, đo trên validation |
| Phân loại ghi chú của người kiểm tra | TF-IDF + logistic so với transformer | có ghi chú thật, hoặc dữ liệu ghi rõ là tổng hợp |
| 5-fold cross-validation | ước lượng phương sai | val quá nhiễu để chọn model |
