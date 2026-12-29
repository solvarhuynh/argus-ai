# Kế hoạch dữ liệu

Trả lời ba câu: đang có gì, thiếu gì, và lấy phần thiếu ở đâu.

## 1. Kết luận

| phần | đủ chưa | việc cần làm |
|---|---|---|
| Phân loại, phân vùng | đủ cho một họ chi tiết, nhưng ít mẫu lỗi | báo cáo CI, chạy nhiều seed |
| Loại lỗi, nguyên nhân | **không có** | không hứa tính năng này |
| Realtime | **không có** video, thời gian, mã máy | phát lại ảnh như camera, ghi rõ là mô phỏng |
| Drift | ánh sáng rất đồng đều, không có drift tự nhiên | tạo drift giả lập |
| Tài liệu cho RAG | **không có** | T0.3, B1 |
| Hội thoại để fine-tune | **không có** | B15 |
| Bộ câu hỏi để đánh giá | **không có** | B3, B15 |

Thiếu lớn nhất là **văn bản**, không phải ảnh.

## 2. Ảnh đang có

| tập | ảnh | có lỗi | vùng lỗi < 500 px | 500–2.000 | 2.000–8.000 | > 8.000 |
|---|---|---|---|---|---|---|
| fit | 1.981 | 209 | 15 | 78 | 92 | 24 |
| validation | 350 | 37 | 8 | 14 | 11 | 4 |
| test | 1.004 | 110 | 12 | 35 | 46 | 17 |

- Validation chỉ có 8 ảnh lỗi rất nhỏ. Sai thêm một ảnh thì recall của nhóm này đổi 12,5 điểm phần trăm, nên không
  chọn model dựa riêng vào nhóm nhỏ.
- Độ sáng trung bình của ảnh khoảng 44, độ lệch chuẩn khoảng 3,4 (thang 0–255).
- **Thừa:** hai file `(copy)` đã bị loại khỏi manifest. Các file `split_weakly_*.pyb` chưa dùng tới. Cứ giữ nguyên,
  vì chúng thuộc bộ dữ liệu gốc.
- Giấy phép CC BY-NC-SA 4.0: chỉ dùng phi thương mại, phải ghi nguồn. Áp dụng cả với ảnh gửi qua Telegram.

### Có nên thêm bộ ảnh khác?

Không trộn vào tập train chính: khác vật liệu, camera và định nghĩa lỗi, nên sẽ không biết điểm tăng hay giảm do đâu.
Chỉ dùng cho câu hỏi riêng, sau khi có kết quả A5:

| bộ dữ liệu | dùng để | giấy phép ghi trên Hugging Face |
|---|---|---|
| [GC10-DET](https://huggingface.co/datasets/dronefreak/GC10-DET) | thử bài toán có nhiều loại lỗi | CC BY 4.0, do người đăng lại ghi |
| [VisA](https://huggingface.co/datasets/imaadd05/visa-anomaly-detection) | thử phát hiện bất thường (PatchCore) | CC BY 4.0 |

Giấy phép ở bản đăng lại có thể sai. Phải đối chiếu với trang của tác giả gốc trước khi dùng.

## 3. Dữ liệu realtime mô phỏng

- Camera mô phỏng đọc ảnh theo danh sách cố định, gắn `frame_id`, thời gian và mã trạm giả.
- Phát ảnh từ **validation**. Không phát ảnh test trước khi chấm xong A5 và A9, để không ai vô tình chỉnh hệ thống
  theo test. Ảnh fit chỉ dùng để đo tải, vì model đã thấy nên kết quả đẹp giả tạo.
- Chế độ phát: đều, ngẫu nhiên theo Poisson, dồn cục, và có sự cố (đèn tối dần, tỉ lệ lỗi tăng, camera mất kết nối).
- Giao diện, báo cáo và tin nhắn luôn hiện chữ "dữ liệu mô phỏng".

## 4. Văn bản cần tạo

| tập | nguồn | khởi điểm | dùng để |
|---|---|---|---|
| Tài liệu tra cứu | tài liệu công khai đã đọc giấy phép (T0.3), cộng 3–5 quy trình QC tự viết, ghi rõ **tổng hợp** | — | RAG |
| Câu hỏi RAG | viết tay (B3) | 60 câu | đánh giá C, D |
| Kịch bản chatbot | viết tay (B15) | 100 kịch bản | đánh giá trước và sau fine-tune |
| Hội thoại để train | sinh từ mẫu câu và `InspectionResult`, có người duyệt (B15) | 500 hội thoại | SFT |
| Cặp tốt – kém | lỗi thật của model sau SFT, có người chọn | khi cần | DPO, tùy chọn |

Con số khởi điểm là phỏng đoán để bắt đầu. Thí nghiệm D6 (train với 25%, 50%, 100% dữ liệu) cho biết có cần viết thêm.

### Hội thoại train gồm những gì

| nhóm | tỉ lệ khởi điểm | dạy điều gì |
|---|---|---|
| Gọi đúng tool | 35% | "ca này loại bao nhiêu chi tiết?" → gọi tool, không tự bịa số |
| Trả lời có trích dẫn | 25% | bám vào đoạn tài liệu được đưa |
| Từ chối hoặc hỏi lại | 20% | thiếu nguồn, hỏi loại lỗi, hỏi nguyên nhân, câu mơ hồ |
| Hội thoại nhiều lượt | 10% | nhớ ngữ cảnh "chi tiết đó" |
| Tiếng Việt thông thường | 10% | không quên cách nói chuyện bình thường |

Nhóm cuối có thể lấy từ
[`5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca`](https://huggingface.co/datasets/5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca)
(ghi Apache-2.0) sau khi đọc mẫu và kiểm tra nguồn.
[`Vietnamese-Function-Calling-Test`](https://huggingface.co/datasets/phamhai/Vietnamese-Function-Calling-Test) (Apache-2.0)
là bộ **đánh giá**, không được đưa vào train.
Không dùng `bkai-foundation-models/vi-alpaca`: trang không ghi giấy phép, và dữ liệu được tạo có dùng GPT-4.

### Quy tắc

1. Viết và đóng băng bộ đánh giá **trước** bộ train.
2. Chia train và đánh giá theo **mẫu câu và tài liệu**, không chia theo từng dòng. Hai câu sinh từ cùng một mẫu mà nằm
   ở hai bên là leakage.
3. Kiểm tra trùng và gần trùng giữa hai tập bằng code.
4. Nếu dùng model khác để sinh dữ liệu: chọn model có giấy phép cho phép, ghi tên model và prompt, người duyệt từng mẫu.
5. Không đưa tên, số điện thoại hay mã Telegram thật vào dữ liệu.
6. Mỗi dòng có `source`, `license`, `synthetic`, `template_id`, `reviewed_by`.
