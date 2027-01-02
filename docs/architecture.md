# Kiến trúc hệ thống

Mục tiêu: một trợ lý kiểm tra chất lượng bề mặt. Hệ thống nhìn ảnh, quyết định PASS/FAIL, khoanh vùng
lỗi, báo ngay cho người phụ trách, rồi giúp họ hỏi đáp, tra cứu quy trình và viết báo cáo.

Chọn model: [`model-selection.md`](model-selection.md). Dữ liệu: [`data-plan.md`](data-plan.md).

## 0. Hệ thống giúp ai, làm gì

Model phát hiện lỗi chỉ trả lời "chi tiết này có lỗi không". Người làm việc ở xưởng còn cần biết: chuyện gì đang
xảy ra, có đang xấu đi không, phải làm gì tiếp, và ai đã quyết định điều gì.

| người dùng | cần gì |
|---|---|
| Người kiểm tra | xem vùng lỗi, xác nhận hoặc sửa quyết định, tra quy trình |
| Trưởng ca | biết ngay khi tỉ lệ lỗi tăng, nhận báo cáo cuối ca |
| Người phụ trách model | biết model sai ở đâu, khi nào cần train lại |

| # | chức năng | kỹ thuật AI | task chính |
|---|---|---|---|
| 1 | Phát hiện và khoanh vùng lỗi | phân loại, phân vùng ảnh | A1–A9 |
| 2 | Kiểm tra liên tục theo dòng ảnh | inference thời gian thực | A15, A16 |
| 3 | Cảnh báo khi tỉ lệ lỗi bất thường | kiểm soát quá trình bằng thống kê | A17, A18 |
| 4 | Tìm ca cũ giống ca này | embedding ảnh, tìm kiếm vector | A20 |
| 5 | Tra quy trình có trích nguồn | RAG | B1–B8 |
| 6 | Trợ lý ca kiểm tra (chatbot) | LLM tự fine-tune, gọi tool | B14–B18 |
| 7 | Báo cáo cuối ca | SQL tính số, LLM viết lời | B9, B19 |
| 8 | Học từ phản hồi, theo dõi model | active learning, drift | A13, A19, B13 |

**Chatbot để làm gì?** Để trả lời các câu cần ghép nhiều nguồn, thứ mà một màn hình hay một nút bấm không làm được:

- *"Từ 8 giờ tới giờ trạm 2 có gì lạ không?"* → số liệu từ DB, so với giới hạn cảnh báo.
- *"Chi tiết này bị loại, giờ phải làm gì?"* → kết quả kiểm tra + đoạn quy trình có trích nguồn.
- *"Trước đây có ca nào giống vậy, người ta xử lý sao?"* → tìm ảnh tương tự + quyết định đã lưu.

Việc nào một nút bấm làm được thì dùng nút bấm. Bỏ chatbot đi, các chức năng 1–4 vẫn chạy đầy đủ.

## 1. Luồng dữ liệu

```mermaid
flowchart LR
    subgraph RT[Đường nhanh]
        CAM[Camera mô phỏng] --> Q1[(Hàng đợi)]
        Q1 --> W[Worker: phân loại T1, phân vùng T2]
        W --> RES[InspectionResult + luật PASS/FAIL]
        RES --> DB[(Cơ sở dữ liệu)]
        RES --> EV[Sự kiện và cảnh báo]
    end
    subgraph SLOW[Đường chậm]
        BOT[Chatbot] --> TOOL[Tool chỉ đọc]
        BOT --> RET[Tra cứu + rerank]
        BOT --> LLM[LLM đã fine-tune, llama.cpp]
    end
    DOC[Tài liệu QC] --> RET
    TOOL --> DB
    TOOL --> SIM[Tìm ca tương tự]
    SIM --> DB
    EV --> UI[Dashboard]
    EV --> TG[Bot Telegram]
    UI --> BOT
    TG --> BOT
    UI --> FB[Người kiểm tra xác nhận hoặc sửa]
    TG --> FB
    FB --> DB
    DB --> MON[Giám sát, drift, chọn mẫu để gán nhãn lại]
```

Hai đường tách nhau. Quyết định PASS/FAIL không chờ LLM, Telegram hay mạng ngoài. Khi LLM hoặc Telegram hỏng,
việc kiểm tra ảnh vẫn tiếp tục.

## 2. Trạng thái từng phần

| phần | code | trạng thái |
|---|---|---|
| Dữ liệu, audit, split | `src/indvis/data/` | xong (M1) |
| Phân loại | `src/indvis/vision/` | đã so backbone và chấm test một lần, chưa đạt mục tiêu 0,95 (M2) |
| Metric phân loại, phân vùng | `src/indvis/evaluation/` | xong |
| Train trên Modal | `modal_apps/train_classifier.py` | đã viết, chưa chạy từ xa |
| Phân vùng | `src/indvis/vision/segmentation_*.py` | đã có dữ liệu (A6) và baseline U-Net (A8), chưa đạt mục tiêu |
| Tra cứu tài liệu | `src/indvis/rag/` | planned (M4) |
| LLM, fine-tune, chatbot | `src/indvis/llm/`, `modal_apps/train_llm.py` | planned (M5) |
| Camera mô phỏng, hàng đợi, worker | `src/indvis/streaming/` | planned (M6) |
| API, DB, giao diện | `src/indvis/serving/` | planned (M6) |
| Bot Telegram | `src/indvis/notify/` | planned (M6) |
| Giám sát | `src/indvis/monitoring/` | planned (M7) |

Thư mục "planned" chỉ được tạo khi có code chạy được đi kèm test.

## 3. Hợp đồng `InspectionResult`

Đây là điểm nối duy nhất giữa phần ảnh và phần ngôn ngữ. Bản nháp, chốt ở task T0.1:

```json
{
  "schema_version": "1.0",
  "inspection_id": "01J...",
  "sample_id": "11810",
  "created_at": "2026-01-01T00:00:00Z",
  "decision": "FAIL",
  "decision_rule": "classifier_score >= threshold",
  "classifier": {"run_id": "a2-resnet18-seed42", "score": 0.87, "threshold": 0.41},
  "segmenter": {"run_id": "b2-unet-seed42", "pixel_threshold": 0.5},
  "regions": [
    {"region_id": 1, "bbox_xywh": [60, 210, 45, 80], "area_px": 1828, "area_fraction": 0.0124, "mean_score": 0.91}
  ],
  "mask_uri": "masks/01J....png",
  "warnings": []
}
```

Các con số trong ví dụ chỉ để minh hoạ định dạng, không phải kết quả model. `segmenter` và `mask_uri`
được phép là `null` cho tới khi M3 xong. Toạ độ luôn tính trên ảnh gốc, không phải ảnh đã resize.

## 4. Ranh giới không được vượt

1. **LLM không quyết định PASS/FAIL.** Quyết định đến từ model ảnh và ngưỡng chọn trên validation, vì
   phần đó đo được và lặp lại được.
2. **LLM không tự nêu loại lỗi hay nguyên nhân.** KolektorSDD2 chỉ có một lớp lỗi, không có nhãn loại
   lỗi. Báo cáo chỉ được nêu vị trí, diện tích, điểm số và nội dung có trích dẫn.
3. **Không có nguồn thì từ chối.** Câu trả lời không dựa trên đoạn tài liệu tra được là lỗi.
4. **Tài liệu là dữ liệu, không phải chỉ dẫn.** Văn bản trong tài liệu không được ra lệnh cho LLM.
5. **Dữ liệu tổng hợp phải ghi rõ là tổng hợp**, và không bao giờ báo cáo như dữ liệu nhà máy thật.
6. **Test set chỉ chấm một lần** cho mỗi họ model, kể cả bộ câu hỏi của RAG.
7. **Realtime ở đây là mô phỏng.** Ảnh được phát lại từ KolektorSDD2, không có camera thật. Giao diện, báo cáo và
   tin nhắn phải ghi rõ điều này.
8. **LLM chỉ được đọc.** Xác nhận hay sửa quyết định đi qua nút bấm, có kiểm tra quyền và ghi lại người thực hiện.
9. **Telegram là dịch vụ bên ngoài.** Chỉ gửi ảnh từ bộ dữ liệu công khai kèm ghi nguồn. Ảnh nhà máy thật không
   được gửi khi chưa có sự đồng ý của chủ dữ liệu.

## 5. Quyết định thiết kế

| quyết định | vì sao | đánh đổi, khi nào xem lại |
|---|---|---|
| Tách phân loại và phân vùng | metric và chi phí sai khác nhau, đánh giá độc lập được | hai model tốn tài nguyên hơn; gộp nếu độ trễ không đạt |
| Hybrid BM25 + dense | BM25 mạnh ở mã số và thuật ngữ; dense mạnh khi hỏi khác từ hoặc khác ngôn ngữ | thêm độ phức tạp; bỏ bớt nếu C2 không hơn C0 hoặc C1 |
| FAISS tìm chính xác, chưa dùng HNSW | kho tài liệu nhỏ, tìm chính xác đủ nhanh và không mất recall | chuyển sang chỉ mục xấp xỉ khi độ trễ đo được thành vấn đề |
| Modal chỉ để train; mọi thứ khác chạy trên máy cá nhân | chỉ trả tiền GPU khi train; demo không có cold start | LLM phải đủ nhỏ để chạy trên CPU hoặc GPU tích hợp |
| LLM chạy bằng llama.cpp, file GGUF 4-bit | chạy được không cần GPU NVIDIA, có API kiểu OpenAI và JSON schema | chậm hơn GPU rời, chất lượng có thể giảm khi nén, đo ở thí nghiệm D8 |
| Fine-tune model có sẵn, không pretrain từ đầu | pretrain cần lượng văn bản và GPU ngoài tầm dự án | phụ thuộc model gốc; một model ngôn ngữ rất nhỏ tự train từ đầu là bài học tùy chọn |
| Số liệu lấy từ tool, kiến thức lấy từ RAG, fine-tune chỉ dạy hành vi | số liệu đổi từng phút và cần nguồn; fine-tune không cập nhật được | chatbot có nhiều bộ phận hơn; phải đánh giá từng phần |
| Model ảnh chạy tại chỗ bằng ONNX | mất mạng vẫn chạy; đo thử ResNet-18 trên CPU có p95 khoảng 36 ms | model lớn hơn có thể cần GPU |
| Redis Streams làm hàng đợi | có xác nhận xử lý (ack) và nhóm worker, chạy một container | thêm một dịch vụ; Kafka chỉ đáng khi lưu lượng lớn hơn nhiều |
| Bot Telegram nhận tin bằng long polling | chạy được trên máy cá nhân, không cần địa chỉ công khai | chuyển sang webhook khi có máy chủ |
| Gọi LLM qua một interface nhỏ | test dùng client giả, không tốn GPU; đổi model không sửa logic | thêm một lớp trung gian |
| SQLite trước, PostgreSQL sau | một máy, ít ghi đồng thời | đổi khi có nhiều tiến trình cùng ghi |
| Tự viết pipeline RAG, chưa dùng framework | thấy rõ từng bước để học và gỡ lỗi | tự bảo trì; cân nhắc lại khi cần nhiều connector |

## 6. Phần nào chạy ở đâu

| nơi | chạy gì |
|---|---|
| **Modal** (GPU, trả tiền theo giây) | train phân loại, phân vùng, fine-tune LLM. Xong thì tải model về |
| **Máy cá nhân** | camera mô phỏng, Redis, worker ONNX, DB, API, tra cứu, LLM, bot Telegram |
| **Vercel** (tùy chọn) | chỉ giao diện web |

**Đường đi của model:** train trên Modal → tải checkpoint về → xuất ONNX (ảnh) hoặc gộp LoRA rồi đổi sang GGUF (LLM) →
chạy lại bộ đánh giá trên máy cá nhân → mới đưa vào dùng. Bước đánh giá lại là bắt buộc, vì đổi định dạng và nén có thể
làm kết quả khác đi.

**LLM trên máy cá nhân:**

- Dùng `llama-server`, chỉ nghe ở `127.0.0.1`, đặt `--api-key` nếu mở ra ngoài máy.
- Máy phát triển có Ryzen 7 7840HS, 32 GB RAM, băng thông lý thuyết khoảng 102 GB/s. Mỗi token phải đọc gần hết trọng số,
  nên file 2,74 GB (Qwen3.5-4B, 4-bit) có **trần lý thuyết** khoảng 37 token/giây. Tốc độ thật thấp hơn và do B7 đo.
- Prompt dài làm token đầu tiên ra chậm, nên chỉ đưa vào ít đoạn tài liệu và luôn hiện chữ dần dần (streaming).
- LLM và worker ảnh dùng chung CPU và RAM. Giới hạn số luồng của LLM, và đo lại độ trễ của worker khi LLM đang trả lời.

**Vercel:** hợp với giao diện, không hợp để chạy cả hệ thống. Function Python
[giới hạn 500 MB](https://vercel.com/docs/functions/limitations) (mức 5 GB đang là beta), có giới hạn thời gian chạy, nên không
hợp với LLM, worker chạy liên tục hay bot dùng long polling. Hai cách dùng:

| cách | khi nào dùng |
|---|---|
| Bản demo công khai phát lại kết quả đã ghi sẵn, không cần backend | gửi link cho nhà tuyển dụng, luôn mở được. Mặc định |
| Giao diện trên Vercel gọi về máy cá nhân qua tunnel | demo trực tiếp; phải có đăng nhập, máy phải bật |

## 7. Đường nhanh: kiểm tra theo thời gian thực

| bước | yêu cầu |
|---|---|
| Camera mô phỏng | phát theo tốc độ đặt trước, mỗi ảnh có `frame_id`, `station_id`, `captured_at` |
| Hàng đợi | giới hạn độ dài; đầy thì báo động, không âm thầm bỏ ảnh |
| Worker | ack **sau khi** đã ghi DB. Hàng đợi có thể giao lại một ảnh, nên `frame_id` là khóa duy nhất để không ghi trùng |
| Ảnh lỗi định dạng | thử lại có giới hạn, rồi chuyển sang hàng đợi lỗi để xem lại |
| Quá hạn hoặc model hỏng | trả `REVIEW` để người xem, không bao giờ tự cho PASS |

`REVIEW` phải có trong danh sách giá trị của `decision` khi chốt `InspectionResult` ở T0.1.

Độ trễ đo từ `captured_at` tới lúc ghi xong quyết định, gồm cả thời gian chờ trong hàng đợi. Mục tiêu bằng số được
chốt trong PR của A16 trước khi đo.

## 8. Chatbot

```text
câu hỏi ─► kiểm tra quyền ─► LLM chọn: gọi tool | tra tài liệu | hỏi lại | từ chối
                                  │
              tool chỉ đọc, tham số được kiểm tra bằng Pydantic
                                  │
              câu trả lời ─► code kiểm tra số liệu và trích dẫn ─► người dùng
```

| tool | trả về |
|---|---|
| `get_inspection(id)` | một `InspectionResult` |
| `list_inspections(from, to, decision, limit)` | danh sách rút gọn |
| `get_fail_rate(from, to, station_id)` | số ảnh, số FAIL, tỉ lệ |
| `search_documents(query)` | đoạn tài liệu kèm ID |
| `find_similar(inspection_id, k)` | ca cũ có vùng lỗi giống nhất, kèm quyết định của người kiểm tra |
| `draft_report(inspection_id)` | báo cáo nháp theo schema |

LLM không được viết SQL tự do. Mỗi tool giới hạn số dòng và khoảng thời gian.

## 9. Bot Telegram

- Bot [không thể nhắn trước](https://core.telegram.org/bots) cho người dùng. Mỗi người phải bấm Start.
- Liên kết tài khoản bằng mã dùng một lần trong link `t.me/<bot>?start=<mã>`. Người chưa liên kết không xem được gì.
- Cảnh báo gồm ảnh, vùng lỗi, điểm, ngưỡng, và nút **Đúng lỗi**, **Báo nhầm**, **Xem chi tiết**.
- Không gửi một tin cho mỗi ảnh FAIL. Gộp theo khoảng thời gian, gửi ngay khi tỉ lệ lỗi vượt giới hạn, và có giờ yên lặng.
- [Giới hạn gửi](https://core.telegram.org/bots/faq): khoảng 1 tin/giây mỗi cuộc chat và 20 tin/phút mỗi nhóm. Khi gặp
  lỗi 429, chờ đúng số giây trong `retry_after`.
- Tin cần gửi được ghi vào bảng `outbox` cùng lúc với sự kiện, một tiến trình riêng đọc và gửi. Telegram hỏng thì tin
  vẫn còn để gửi lại.
- Token của bot nằm trong biến môi trường hoặc secret. Lộ token thì phải thu hồi qua BotFather.

## 10. Quy tắc phụ thuộc giữa các package

```text
serving, notify ──► streaming ──► vision ──► data, evaluation ──► common
serving, notify ──► llm ──► rag ──► evaluation ──► common
contracts: mọi package đều được import, contracts không import package nào
```

`vision` và `streaming` không import `rag` hay `llm`, và ngược lại. Hai phía chỉ trao đổi qua `contracts` và cơ sở dữ liệu.
