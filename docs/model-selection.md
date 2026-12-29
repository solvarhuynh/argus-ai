# Chọn model

Tài liệu này trả lời câu "vì sao dùng model này mà không dùng model khác". Model được chọn bằng thí
nghiệm trên dữ liệu của dự án, không chọn vì mới hay vì điểm trên bảng xếp hạng.

Thông tin model lấy từ Hugging Face ngày **2026-12-29**. Giấy phép và phiên bản có thể đổi, nên phải
kiểm tra lại model card trước khi tải. **Chưa model nào dưới đây được chạy trên dữ liệu của dự án.**

## 1. Cách so sánh

Mỗi bảng so sánh có ít nhất ba vai:

| vai | để trả lời |
|---|---|
| baseline cũ, đơn giản | có thật sự cần model mới không? |
| model mới | tiến bộ gần đây có giúp trên dữ liệu này không? |
| model chuyên cho miền hoặc tiếng Việt | chuyên biệt có hơn model đa năng không? |

Quy tắc:

1. Chốt danh sách ứng viên, metric chính và tiêu chí chọn trong PR **trước khi** chạy.
2. Cùng dữ liệu, cùng split, cùng tiền xử lý, cùng ngân sách tinh chỉnh. Model thị giác chạy 3 seed.
3. Ghi đủ: chất lượng kèm CI, độ trễ p50/p95, VRAM hoặc RAM, chi phí, giấy phép.
4. So theo cặp trên cùng mẫu. CI của hiệu số chứa 0 thì kết luận là "chưa phân biệt được", khi đó chọn
   model nhỏ hơn, rẻ hơn hoặc giấy phép thoáng hơn.
5. Chọn trên validation hoặc dev. Chỉ baseline và model thắng được chấm trên test, mỗi model một lần.
6. Ghim `revision` (commit hash) của model trên Hugging Face, vì `main` có thể thay đổi.

## 2. Bộ phân loại ảnh (thí nghiệm A7, task A14)

| ứng viên | tham số | giấy phép | vai |
|---|---|---|---|
| ResNet-18 (torchvision) | 11 M | xem torchvision | baseline, đã có code |
| [`timm/efficientnetv2_rw_s.ra2_in1k`](https://huggingface.co/timm/efficientnetv2_rw_s.ra2_in1k) | 24 M | Apache-2.0 | CNN mạnh hơn, giấy phép thoáng |
| [`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small) | 22 M | Apache-2.0 | ViT học tự giám sát |
| [`facebook/dinov3-convnext-tiny-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-convnext-tiny-pretrain-lvd1689m) | 28 M | DINOv3 License, phải xin quyền | mới hơn, CNN học tự giám sát |

- DINOv2-small dùng patch 14, mà canvas 448×160 không chia hết cho 14. Phải chạy trên canvas 448×168 và chạy
  lại ResNet-18 trên đúng canvas đó, nếu không sẽ so lẫn cả tiền xử lý.
- Với backbone tự giám sát, thử cả hai cách: đóng băng backbone rồi chỉ train lớp cuối, và fine-tune toàn bộ.
  Chỉ có 209 mẫu lỗi để train, nên cách đóng băng có thể thắng.
- `timm/convnextv2_tiny` có trọng số CC BY-NC nên không đưa vào danh sách chính.

Độ trễ trên CPU, đo với trọng số ngẫu nhiên vì trọng số không ảnh hưởng nhiều tới tốc độ. Ảnh validation, canvas
448×160, batch 1, PyTorch, 8 luồng, tính cả đọc và resize ảnh:

| kiến trúc | p50 | p95 |
|---|---|---|
| ResNet-18 | 32 ms | 36 ms |
| EfficientNetV2-S (bản torchvision) | 75 ms | 92 ms |
| ConvNeXt-Tiny | 72 ms | 79 ms |

Số này chỉ dùng để ước lượng trước khi thiết kế. Số chính thức do task A11 và A16 đo.

## 3. Phân vùng

Hai cấu hình chính là U-Net từ đầu (B1) và U-Net với encoder ResNet-18 (B2). Chỉ thử encoder thắng ở A7 như
một ablation thêm.

| model đã xem | vì sao chưa dùng |
|---|---|
| Ultralytics YOLO26 | AGPL-3.0: phát hành hoặc cho dùng qua mạng thì phải mở mã nguồn theo AGPL; repo này là Apache-2.0 |
| [`nvidia/segformer-b0`](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) | giấy phép riêng, phải đọc điều khoản trước |
| SAM 3.1 | phải xin quyền; hợp để hỗ trợ gán nhãn hơn là kiểm tra theo thời gian thực |

## 4. Embedding và reranker (thí nghiệm C1, C3; task B5, B6)

| embedding | tham số | giấy phép | vai |
|---|---|---|---|
| [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) | 118 M | MIT | nhỏ, chạy được trên CPU |
| [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | 568 M | MIT | baseline đa ngữ quen thuộc |
| [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 596 M | Apache-2.0 | đa ngữ |
| [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) | 744 M | Apache-2.0 | mới nhất (2026-09) |
| [`AITeamVN/Vietnamese_Embedding_v2`](https://huggingface.co/AITeamVN/Vietnamese_Embedding_v2) | 568 M | Apache-2.0 | chuyên tiếng Việt |

| reranker | giấy phép | vai |
|---|---|---|
| không rerank | — | baseline |
| [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Apache-2.0 | baseline đa ngữ |
| [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | Apache-2.0 | đa ngữ |
| [`AITeamVN/Vietnamese_Reranker`](https://huggingface.co/AITeamVN/Vietnamese_Reranker) | Apache-2.0 | fine-tune từ `bge-reranker-v2-m3`, nên cặp này cho thấy riêng tác dụng của dữ liệu tiếng Việt |

Mỗi model có tiền tố riêng cho câu hỏi và cho tài liệu. Dùng sai tiền tố sẽ làm model kém đi một cách oan
uổng, nên phải làm đúng theo model card và có test cho phần này.

## 5. LLM cho chatbot (thí nghiệm D4, task B14)

LLM được fine-tune trên Modal nhưng **chạy trên máy cá nhân**, nên cỡ model là ràng buộc chính. So sánh trên đúng file GGUF
4-bit sẽ dùng thật, không so bản 16-bit trên GPU.

| ứng viên | tham số | file 4-bit (Q4_K_M) | giấy phép | vai |
|---|---|---|---|---|
| [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) | 2,3 tỉ | 1,28 GB | Apache-2.0 | nhanh nhất, model nhỏ có đủ không? |
| [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) | 4,7 tỉ | 2,74 GB | Apache-2.0 | ứng viên mặc định để fine-tune |
| [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) | 5,1 tỉ | 3,11 GB | Apache-2.0 | họ model khác |
| [`aisingapore/Gemma-SEA-LION-v5-E2B`](https://huggingface.co/aisingapore/Gemma-SEA-LION-v5-E2B) | 5,1 tỉ | có bản GGUF, chưa đo | MIT | post-train từ gemma-4-E2B-it cho tiếng Đông Nam Á, có tiếng Việt |

Cỡ file lấy từ các repo GGUF của Unsloth.

- **Cặp gemma-4-E2B-it và Gemma-SEA-LION-v5-E2B** có cùng kiến trúc và tokenizer. Khác biệt giữa hai model cho thấy tác
  dụng của việc huấn luyện thêm cho tiếng Đông Nam Á.
- **Cặp Qwen3.5-2B và 4B** cho thấy tăng cỡ model đáng bao nhiêu độ trễ.
- Các model này có chế độ suy nghĩ. Tắt ở mọi ứng viên khi so sánh, vì chatbot cần trả lời nhanh.
- Card của SEA-LION ghi model **chưa được căn chỉnh an toàn**, nên bộ thử ở B10 là bắt buộc.

**Vì sao không lấy model mới nhất là [`Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (2026-12)?** Chưa tìm
thấy bản Qwen4 nhỏ trên trang của Qwen. Bản 35B quá nặng để fine-tune trong ngân sách này: tài liệu của Unsloth ghi LoRA
16-bit cho Qwen3.5-35B-A3B cần khoảng 74 GB VRAM. Khi có bản Qwen4 nhỏ thì thêm vào danh sách và chạy lại D4.

**LoRA hay QLoRA?** [Unsloth](https://unsloth.ai/docs/models/qwen3.5/fine-tune) khuyên không train QLoRA 4-bit cho Qwen3.5 vì
sai số lượng tử hoá cao hơn bình thường. Họ ghi LoRA 16-bit cần khoảng 5 GB VRAM với bản 2B và 10 GB với bản 4B. Vì vậy
cấu hình khởi điểm là LoRA 16-bit trên GPU 24 GB. Cảnh báo này cũng là lý do phải đo D8 trước khi dùng file 4-bit.

## 6. Phiếu quyết định

Mỗi lần chốt model, chép mẫu này vào `docs/decisions/<số>-<tên>.md`:

```markdown
# <số>. Chọn <model> cho <việc>
Ngày · người quyết định · commit · file kết quả trong reports/experiments/

- Yêu cầu: <chất lượng tối thiểu, độ trễ, ngân sách, giấy phép>
- Ứng viên: <model + revision>
- Kết quả: <bảng do script sinh, có CI>
- Quyết định và lý do:
- Vì sao loại từng model còn lại:
- Điều chưa chắc chắn:
- Xem lại khi: <điều kiện>
```

## 7. Mốc so sánh từ bài báo

| nguồn | cách train | AP mức ảnh trên KolektorSDD2 |
|---|---|---|
| [Božič và cộng sự, 2021](https://arxiv.org/html/2104.06064v3), mục 5.3 | chỉ nhãn mức ảnh | 73,3% |
| như trên | 16 ảnh có mask | 83,2% |
| như trên | toàn bộ mask | 95,4% |

A0–A4 chỉ dùng nhãn mức ảnh, nên mốc gần nhất là dòng đầu. Bài báo dùng kiến trúc và cách train khác, và không có
validation split giống dự án này, nên chỉ so để biết mình đang ở khoảng nào.
