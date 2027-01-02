# Kế hoạch thực nghiệm

Tài liệu đi kèm [`project-spec.md`](project-spec.md). Tài liệu này chốt giao thức *trước khi* có
bất kỳ model nào, để kết quả không thể bị diễn giải theo kiểu "thấy kết quả rồi mới đặt luật".

## 0. Chính sách split và đánh giá (đóng băng)

| tập con | nguồn | số lượng | lỗi | dùng để |
|---|---|---|---|---|
| fit (`train.txt`) | official train trừ validation | 1.981 | 209 | cập nhật gradient |
| validation (`val.txt`) | official train, mẫu stratified, seed 42 | 350 | 37 | chọn model, chọn ngưỡng, ablation |
| test (`test.txt`) | official test, giữ nguyên | 1.004 | 110 | chỉ báo cáo cuối cùng |

Quy tắc:

1. Official test split không bao giờ được dùng để train, early stopping, chọn ngưỡng hay chọn
   kiến trúc. Mỗi họ model chỉ được đánh giá cuối cùng một lần.
2. Mọi ngưỡng quyết định được chọn trên validation và đóng băng trước khi chạm test.
3. Validation split được tạo bằng stratification theo nhãn. Kiểm tra ảnh gần trùng
   (32×32 grayscale, cosine ≥ 0,95) **không** tìm thấy nhóm trùng nào, nên grouping hiện là no-op;
   code vẫn được giữ trong `src/indvis/data/splits.py` để luận điểm này được kiểm tra lại chứ không
   phải giả định.
4. Mọi run ghi lại: đường dẫn + hash config, git commit, seed, hash split manifest, thiết bị,
   thời gian chạy.
5. Số liệu báo cáo do script sinh ra và lưu dưới `reports/experiments/`, không bao giờ gõ tay.

Validation nhỏ (350 ảnh, 37 mẫu dương): một split val đơn lẻ có thể dao động vài điểm F1. Giảm
nhẹ: 3 seed mỗi cấu hình, báo cáo trung bình ± độ lệch chuẩn, coi khác biệt nhỏ hơn độ tán của
seed là nhiễu. Nếu phương sai quá khó kiểm soát, chuyển sang 5-fold cross-validation *trên
training pool* (các fold val xoay vòng, test vẫn đóng băng) — quyết định trước, không quyết định
sau khi đã thấy kết quả.

## 1. Task A — phân loại lỗi nhị phân (PASS/FAIL)

Đầu vào: toàn ảnh được resize về kích thước cố định nhưng giữ tỉ lệ khung (ảnh là panel
~230×640; resize thành hình vuông sẽ làm biến dạng hình học vốn định nghĩa một vết xước). Kích
thước resize chính xác là một hyperparameter nhưng phải giống nhau giữa lúc train và lúc đánh giá
của cùng một model.

### Ma trận thí nghiệm

| id | model | mục đích | biến chính |
|---|---|---|---|
| A0 | dự đoán hằng (luôn PASS) | sàn: cho thấy vì sao accuracy vô nghĩa | — |
| A1 | CNN nhỏ từ đầu (4 khối conv) | có thực sự cần transfer learning? | — |
| A2 | ResNet-18, trọng số ImageNet | baseline chính | resize 224×640 vs 224×224 |
| A3 | A2 + augmentation | augmentation có giúp khi chỉ có 209 mẫu dương? | hflip, xoay nhẹ, brightness/contrast, random crop |
| A4 | A2 + trọng số loss | xử lý mất cân bằng | BCE vs BCE(pos_weight) vs focal |
| A5 | A2/A3 + nghiên cứu ngưỡng | điểm vận hành | quét ngưỡng trên val, F1 và recall@FPR |
| A6 | ensemble / TTA (tùy chọn) | khoảng cách còn lại có phải do phương sai model? | 3 seed, hflip TTA |
| A7 | so backbone: ResNet-18, EfficientNetV2-S, DINOv2-S, DINOv3 ConvNeXt-T | backbone mới có đáng đổi lấy độ trễ và ràng buộc giấy phép không? | backbone, đóng băng hoặc fine-tune |

A7 được thêm ngày 2026-12-29, **trước khi** có kết quả GPU nào. Danh sách ứng viên và cách so nằm ở
[`model-selection.md`](model-selection.md). A7 dùng cấu hình augmentation và loss thắng ở A3, A4. Chỉ ResNet-18 và
backbone thắng được chấm trên test.

### Quyết định cố định

* Loss: binary cross-entropy với logits (các lựa chọn khác chỉ được thử ở A4).
* Optimizer: AdamW, cosine schedule; learning rate được chọn trên validation cho từng họ model.
* Early stopping trên validation PR-AUC, patience ghi trong config.
* Metric báo cáo: PR-AUC, ROC-AUC, F1 tại ngưỡng chọn trên val, recall tại FPR ≤ 1% / 5%,
  confusion matrix, bootstrap 95% CI trên test set.
* Augmentation không được phá tính vật lý: xoay mạnh và lật dọc làm thay đổi hình dạng của
  "một vết xước". Mọi augmentation đều được biện luận trong ghi chú run, không thêm mặc định.

## 2. Task B — phân vùng lỗi (định vị)

Đầu vào A6 là ảnh RGB và mask `*_GT.png` từ cùng ID. Pipeline giữ tỷ lệ ảnh và thêm viền đến canvas mặc định
**640×256 (cao × rộng)**, gần kích thước gốc và chia hết cho 32. Canvas là tham số để A8/B4 có thể thử kích thước
khác. Nếu giảm còn 0,5× thì phải ghi rõ và đánh giá như một ablation về độ phân giải (B4), không coi là chi tiết phụ.
Đầu ra dự kiến của model là một logit mỗi pixel.

Ảnh dùng `ResizePad` và chuẩn hóa ImageNet. Mask dùng nội suy nearest khi resize hoặc xoay, đệm bằng 0 và nhị phân hóa
tại > 127. Dataset trả ảnh `(3, H, W)` và mask `float32` `(1, H, W)` chứa 0 hoặc 1. Augmentation mặc định tắt.
Khi bật, lấy một quyết định lật ngang và một góc xoay cho cả cặp. Đổi sáng chỉ áp dụng lên ảnh. Chạy validation với
augmentation tắt.

### Kiểm tra dữ liệu A6

Chạy `python scripts/check_segmentation_data.py` từ gốc repo. Script kiểm tra 1.981 ảnh fit và 350 ảnh validation,
ghi số liệu vào `runs/a6/metrics.json` và ảnh đối chiếu vào `runs/a6/overlay.png`.

| Chỉ số trên train + validation | Kết quả |
|---|---:|
| Ảnh có lỗi / tổng số ảnh | 246 / 2.331 |
| Mask thiếu | 0 |
| Tỷ lệ pixel lỗi trên ảnh gốc / sau khi đệm 640×256 | 0,284% / 0,256% |
| Mask lỗi nhỏ nhất trên ảnh gốc / canvas 640×256 / canvas 448×160 | 23 / 23 / 12 px |
| Vùng lỗi liên thông 8 bị mất sau khi resize và đệm 640×256 | 0 / 275 |
| Mask lỗi biến mất sau khi xoay ở hai góc −3° và +3° trên ảnh gốc | 0 / 246 |

Ca mất diện tích nhiều nhất sau phép thử xoay còn 17,2% diện tích mask gốc. Vì vậy A6 để xoay tắt mặc định và giữ
phép thử này làm căn cứ khi chọn augmentation ở A8.

### Quy ước chấm điểm (A7)

Code ở `src/indvis/evaluation/segmentation.py`. Đầu vào là logit đã được `restore_to_original` cắt viền và đưa về cỡ ảnh gốc.

| trường hợp | cách tính |
|---|---|
| Điểm chính `dice`, `iou` | gộp pixel của mọi ảnh, kể cả ảnh tốt |
| `mean_image_dice` | trung bình Dice của từng **ảnh lỗi**, để thấy được vết nhỏ |
| Ảnh lỗi, model không khoanh gì | Dice của ảnh đó bằng 0 |
| Ảnh tốt, model không khoanh gì | Dice của ảnh đó không xác định và không được tính là 1 |
| Ảnh tốt bị khoanh nhầm | làm giảm điểm chính, và tính vào `good_image_false_alarm_rate` |
| Chọn ngưỡng | quy tắc hai bước bên dưới, chỉ dùng validation |
| Mức vùng | liên thông 8, lấy cặp vùng có IoU cao nhất trong mỗi ảnh lỗi, đạt khi IoU ≥ 0,1 / 0,3 |

Nếu cho ảnh tốt không bị khoanh 1 điểm rồi lấy trung bình mọi ảnh, một model không khoanh gì sẽ được 313/350 = 0,894 trên
validation, cao hơn mục tiêu 0,60. Với quy ước trên nó được 0.

**Chọn ngưỡng** (`select_pixel_threshold`, chốt trước A8):

1. Trong các ngưỡng có ≤ 5% ảnh tốt bị khoanh nhầm **và** tìm thấy ≥ 90% ảnh lỗi (IoU ≥ 0,1), lấy ngưỡng có Dice gộp cao nhất.
2. Nếu không có ngưỡng nào như vậy: giữ mức 5%, lấy ngưỡng tìm thấy nhiều ảnh lỗi nhất, rồi mới xét Dice, và ghi
   `targets_met: false` kèm điều kiện bị trượt và số ảnh trong `missed_targets`.

Bằng nhau thì lấy ngưỡng cao hơn. Trên validation, mức này là tối đa 15/313 ảnh tốt bị khoanh nhầm và ít nhất 34/37 ảnh lỗi được
tìm thấy.

`threshold_table` in Dice, số ảnh lỗi tìm được, số ảnh tốt bị khoanh nhầm và lý do trượt ở từng ngưỡng, để người review lần lại được.
Sau khi chọn ngưỡng trên validation, `threshold_sensitivity` báo thêm hai ngưỡng liền kề trên lưới 0,01 nếu có.
Mỗi dòng kiểm tra cả ba mục tiêu, gồm Dice gộp ≥ 0,60. `local_passing_interval` là đoạn đạt chứa ngưỡng đã chọn trong
các điểm vừa kiểm tra, hoặc `null` nếu ngưỡng đã chọn trượt. Bảng này dùng để chẩn đoán, và quy tắc chọn ngưỡng giữ nguyên.

**Theo cỡ vết** (`scores_by_defect_size`). Tính theo **ảnh**, xếp nhóm theo tổng diện tích lỗi của ảnh ở cỡ gốc. Ranh giới là tam phân vị
của 209 ảnh lỗi tập train (1.487 và 3.711), làm tròn và chốt trước khi có kết quả U-Net. Chỉ để báo cáo, không dùng để chọn ngưỡng.

| nhóm | diện tích (pixel) | ảnh lỗi validation |
|---|---|---:|
| nhỏ | dưới 1.500 | 21 |
| vừa | 1.500 đến 3.699 | 7 |
| to | từ 3.700 | 9 |

Ngưỡng nằm trên lưới logit từ −16 đến 16, bước 0,01. Pixel cùng khoảng được coi là bằng điểm khi tính ROC-AUC. CI 95% bốc lại
theo ảnh 1.000 lần với ngưỡng giữ nguyên.

**Mức trần do đổi cỡ.** Mask thật đổi sang canvas rồi đưa về cỡ gốc không còn trùng hoàn toàn, nên model khó vượt mức này. Số đo trên
246 ảnh lỗi của train và validation, do `scripts/check_segmentation_data.py` sinh ra:

| canvas | Dice gộp | Dice trung bình từng ảnh lỗi |
|---|---:|---:|
| 640×256 | 0,998 | 0,997 |
| 448×160 | 0,991 | 0,981 |

### Ma trận thí nghiệm

| id | model | mục đích | biến chính |
|---|---|---|---|
| B0 | dự đoán mask trung bình | sàn: "luôn đoán một vết cố định" đạt bao nhiêu? | — |
| B1 | U-Net nhỏ, từ đầu | kiến trúc một mình có đủ không? | — |
| B2 | U-Net + encoder ResNet-18 pretrained | baseline chính | độ sâu encoder |
| B3 | B2 + loss/mất cân bằng | lỗi rất nhỏ so với nền | BCE+Dice vs chỉ Dice vs BCE có pos_weight |
| B4 | B2 + độ phân giải | giảm độ phân giải có phá lỗi mỏng không? | 1,0× vs 0,5× |
| B5 | B2 + nghiên cứu ngưỡng | điểm vận hành pixel | quét trên val, chọn theo Dice rồi kiểm tra ở précision cao |

B0–B2 đã chạy ngày 2027-01-02, chưa lượt nào đạt đủ ba mục tiêu. B2 là baseline cho B3–B5.
[Báo cáo A8](milestones/m3-segmentation-baseline.md).

### Kết quả A9 và vòng xác nhận cấu hình cuối

A9 đã chạy 12 lượt B2/B3/B4 và 3 lượt lật ngang trên Modal L4. Không lượt nào đạt cả ba mục tiêu trên validation.
B5 chấm ngưỡng pixel theo quy tắc A7. Vòng cải tiến tiếp theo dùng A14 lọc ảnh theo ngưỡng A5 và train lại B2 trên
canvas 640×256 với BCE + Dice, batch 2 ảnh lỗi và 6 ảnh tốt, lật ngang/dọc, thay đổi độ sáng và EMA.

Seed 43 đạt Dice 0,649 ở bước 2.000 và 0,094 ở bước 8.000. Hai seed xác nhận 42 và 44 train đến bước 2.000 với
lịch learning rate vẫn dài 8.000 bước. Cấu hình đề xuất lấy trung bình logit gốc từ ba checkpoint EMA bước 2.000
và dùng ngưỡng ensemble −1,67. Trên 350 ảnh validation, cấu hình đạt Dice gộp 0,674, phát hiện 34/37 ảnh lỗi
và khoanh nhầm 5/313 ảnh tốt. Sau khi khóa bộ lọc A14, ba checkpoint và ngưỡng, lượt test chính thức duy nhất đạt
Dice gộp 0,756, phát hiện 96/110 ảnh lỗi (87,3%) và khoanh nhầm 17/894 ảnh tốt (1,9%).
Tỷ lệ phát hiện còn thiếu 3 ảnh để đạt mốc 90%.
[Báo cáo A9 và quy trình train lại](milestones/m3-segmentation-final.md).

### Quyết định cố định

* Lỗi rất nhỏ: diện tích lỗi median ~1,5% panel, nhỏ nhất quan sát được 23 px. Pixel accuracy bị
  cấm làm metric chính.
* Mask được nhị phân hoá tại > 127 để train/đánh giá; ngưỡng dự đoán là một hyperparameter được báo cáo.
* Metric mức vùng được tính bằng connected components trên mask dự đoán tại ngưỡng đã chọn, ghép
  với các thành phần ground truth tại IoU ≥ 0,1 / 0,3.
* Được đánh giá trên hình học mask gốc khi model xuất ở độ phân giải đầy đủ; mọi phép upsampling
  dùng để chấm điểm đều được nêu rõ.

## 3. Giao thức phân tích chung

1. **Chọn ngưỡng.** Với mỗi model, quét ngưỡng trên validation và chọn theo tiêu chí chính nêu
   trong đặc tả (F1 cho T1; Dice cho T2). Đóng băng. Sau đó mới đánh giá test.
2. **Bất định.** Bootstrap 1.000 lần trên test set cho mọi metric đầu bảng; báo cáo khoảng phân
   vị 2,5–97,5.
3. **Phân tích lỗi.** Xem các false-negative và false-positive tại ngưỡng đã chọn; chia nhóm theo
   diện tích lỗi (nhỏ/trung bình/lớn) và theo độ tương phản của lỗi. Viết ra kiểu lỗi chiếm ưu thế
   trước khi cố gắng sửa nó.
4. **Kỷ luật so sánh.** So sánh các model trên cùng split, cùng resize, cùng chính sách ngưỡng.
   Model thắng nhờ đổi tiền xử lý được báo cáo là ablation tiền xử lý, không phải thắng kiến trúc.
5. **Kết quả âm tính là kết quả.** Nếu một cấu hình kém hơn và hiểu được lý do, nó được ghi vào
   ghi chú run kèm bằng chứng.

## 4. Checklist tái lập (mỗi run)

- [ ] file config đã commit dưới `configs/`, kèm hash trong bản ghi kết quả
- [ ] git commit hash được ghi lại
- [ ] hash split manifest được ghi lại (`data/splits/splits.json`)
- [ ] seed cố định (Python, NumPy, PyTorch; ghi chú về tính tất định của CUDA)
- [ ] resize / chuẩn hoá / augmentation được ghi lại
- [ ] thiết bị và thời gian chạy được ghi lại
- [ ] metrics JSON do script đánh giá ghi ra, không gõ tay
- [ ] figure được sinh lại từ prediction đã lưu, không phải từ trạng thái notebook

## 5. Ngân sách thời gian (M1–M3)

| milestone | công việc | giờ |
|---|---|---|
| M1 | thiết lập, đặc tả, kế hoạch, audit, splits, tests | 6 |
| M2 | phân loại: A0–A5, nghiên cứu ngưỡng, viết báo cáo | 9 |
| M3 | phân vùng: B0–B5, gallery overlay, viết báo cáo | 11 |

Bảng trên là ngân sách đặt ra lúc đầu cho phần thị giác. M4–M8 được ước lượng theo cỡ S/M/L trong
[`team-plan.md`](team-plan.md).

Phần đệm cố ý rất mỏng: nếu một milestone vượt thời gian, cắt phạm vi (bớt ablation), không cắt
chuẩn báo cáo.

## 6. Mẫu báo cáo (mỗi thí nghiệm)

```
## <id> <tên>
Config: configs/<file>.yaml (tiền tố sha256)   Commit: <hash>   Seed(s): <n>
Split: data/splits (val seed 42)                Thiết bị: <gpu>  Thời gian chạy: <hh:mm>
Tiền xử lý: <resize, chuẩn hoá, augmentation>

Validation: <bảng metric tại ngưỡng đã chọn>
Test (đánh giá một lần): <bảng metric + bootstrap CI>
Phân tích lỗi: <kiểu lỗi chiếm ưu thế, ví dụ>
Quyết định: <chấp nhận / loại / xem lại, và vì sao>
```

## 7. Rõ ràng những gì không làm ở M2/M3

* Không test-time training, không pseudo-labelling trên test.
* Không tìm kiếm kiến trúc ngoài ma trận đã liệt kê (ngân sách thời gian có hạn).
* Không tuyên bố sẵn sàng triển khai trước M6, và không có con số độ trễ trước khi đo thực tế.

## 8. Quyết định triển khai M2 (2026-12-16)

Phần này ghi lại các lựa chọn cụ thể đã hiện thực trong code M2 và lý do, để khi đọc kết quả
có thể truy ngược về quyết định. Mọi thông số đều có trong file `configs/classification/*.yaml`; con số
dưới đây chỉ để giải thích, không phải nguồn sự thật.

### 8.1 Tiền xử lý

- **Canvas `[448, 160]` (cao × rộng)**, giữ nguyên tỉ lệ ảnh (`ImageOps.pad`, nội suy BICUBIC).
  Ảnh gốc có median 229 × 637 (rộng × cao) nên khi đưa vào canvas 160 × 448 thì ảnh được thu
  nhỏ ~0.70 lần theo cạnh dài và không bị biến dạng. Vùng lỗi median 2.221 px vẫn còn ~1.100 px
  — đủ chi tiết cho một bộ phân loại toàn ảnh.
  - Từ chối 224 × 224: ép một ảnh 229 × 637 thành vuông làm méo hình học ~2.8 lần và mất
    ~65% chi tiết theo cạnh dài; lỗi nhỏ (min 23 px) sẽ bị nhoè.
  - Chi phí tính toán của 448 × 160 (71.680 px) lớn hơn 224² (50.176 px) ~1.4 lần — chấp nhận được.
- **Padding bằng màu median của chính ảnh** (tính trên bản thu nhỏ 32 × 32), không phải màu đen:
  viền đen tạo ra một cạnh tương phản nhân tạo mà lúc suy luận thật có thể không có.
- **Chuẩn hoá ImageNet** (mean/std) cho cả hai họ mô hình, kể cả `small_cnn` từ đầu, để mọi
  thí nghiệm dùng chung một tiền xử lý — chỉ kiến trúc/trọng số là biến số.
- **Augmentation chỉ dùng cho A3** (huấn luyện): lật ngang (`hflip`), xoay ±3° (tô viền bằng màu
  median), `ColorJitter` 0.2. Không lật dọc: lỗi trên bề mặt không có tính đối xứng trên–dưới rõ
  ràng và lật dọc có thể tạo mẫu không thực tế. Không random crop: cắt ngẫu nhiên có thể cắt
  mất đúng vùng lỗi nhỏ và biến ảnh DEFECT thành trông như PASS (nhãn sai).
- **Không load split test** ở bất kỳ đâu trong pipeline huấn luyện. `ClassificationDataset` từ
  chối `subset="test"`; `build_dataloaders` từ chối nếu id trong `train.txt`/`val.txt` có trường
  `split != "train"` trong manifest — hai lớp bảo vệ độc lập, có test riêng.

### 8.2 Mô hình

| tên | mô tả | tham số học |
|---|---|---|
| `majority` | A0, không phải mạng nơ-ron: score hằng 0 → tất cả PASS | 0 |
| `small_cnn` | 4 block conv (32/64/128/256, mỗi block 2× conv3×3 + BN + ReLU + maxpool), GAP, dropout 0.1, Linear(256, 1) | ~1.17 M |
| `resnet18` | torchvision ResNet-18, trọng số ImageNet (hoặc random nếu `pretrained: false`), `fc` thay bằng Linear(512, 1) | ~11.18 M |

Cả hai trả về logit shape `(B,)` (không phải xác suất; sigmoid chỉ áp dụng khi tính metric).

### 8.3 Loss và tối ưu

- **`BCEWithLogitsLoss`** — gộp sigmoid + binary cross-entropy, ổn định số học hơn
  `sigmoid` rồi `BCELoss`. Target là 0/1.
- **`pos_weight`**: `none` (mặc định A1, A2, A3), `auto` cho A1w/A4 = `(n_train − n_pos)/n_pos`
  = (1.981 − 209)/209 ≈ 8.48, tính **chỉ từ split train**. Nó nhân số hạng lỗi của mẫu lỗi, để
  model không đạt "accuracy tốt" bằng cách đoán PASS hết. `auto` làm tăng recall nhưng có thể
  giảm precision; vì vậy nó là một biến thể riêng (A1w, A4) chứ không phải mặc định.
- **Optimizer**: AdamW (A1: lr 1e-3; A2–A4: lr 3e-4; weight_decay 1e-4), **CosineAnnealingLR**
  trên tổng số epoch. `grad_clip = 1.0` (cắt tổng norm gradient).
- **AMP**: bật khi chạy CUDA (`autocast` + `GradScaler`); tự tắt trên CPU.
- **Checkpoint / early stopping**: theo `val_average_precision` (AP trên validation), patience 5.
  Không early-stop theo val loss vì loss bị chi phối bởi lớp đa số; AP mới phản ánh xếp hạng
  mẫu lỗi so với mẫu bình thường. Checkpoint tốt nhất được nạp lại để tính metric cuối.

### 8.4 Metrics và ngưỡng

- **Average Precision (AP)** ở đây là *step-interpolated* (tương đương
  `sklearn.metrics.average_precision_score`, tổng `(R_n − R_{n−1}) · P_n` trên ngưỡng phân biệt
  được), **không phải** COCO 101-point interpolation, **không phải** diện tích hình thang dưới
  đường precision–recall (trapezoidal PR-AUC cho số khác, thường cao hơn khi PR không đơn điệu).
  Có test đối chiếu với scikit-learn (kể cả khi score bị trùng).
- **ROC-AUC** định nghĩa Mann–Whitney (xác suất score lỗi > score bình thường + 0.5 khi bằng).
- **Recall tại FPR ≤ 1% / 5%** (`recall_at_fpr_1pct`, `recall_at_fpr_5pct`): recall cao nhất trong các ngưỡng loại nhầm
  không quá 1% / 5% mẫu tốt. Validation có 313 mẫu tốt, nên giới hạn là 3 và 15 mẫu. Các mẫu trùng score luôn vào hoặc ra
  cùng nhau. Ngưỡng được tìm trên chính tập đang chấm, nên đây là số đo khả năng xếp hạng như ROC-AUC, không phải kết quả
  tại ngưỡng đã đóng băng.
- **Tại ngưỡng**: precision, recall, F1, specificity, balanced accuracy, confusion `tp/fp/tn/fn`,
  **false accept rate** = `fn/(tp+fn)` (mẫu lỗi bị nhận nhầm là PASS — tốn kém nhất trong sản
  xuất), **false reject rate** = `fp/(tn+fp)` (mẫu tốt bị loại).
- **Chọn ngưỡng chỉ trên validation**, báo cáo 3 chính sách:
  - `max_f1` (mặc định): ngưỡng tối đa F1.
  - `recall_floor`: specificity cao nhất sao cho recall ≥ `recall_target`. `0.95` là **giả định
    minh hoạ về nhu cầu vận hành**, không phải yêu cầu đã được xác nhận — cần người dùng chốt.
  - `fixed` (dùng cho A0, ngưỡng 0.5) — vì score hằng nên không chọn ngưỡng được.
- **Khoảng tin cậy 95%**: percentile bootstrap (1.000 lần, seed 42) trên validation để nhắc rằng
  chỉ có 37 mẫu lỗi trong val → CI sẽ rộng, đặc biệt cho recall.

### 8.5 Thay đổi so với ma trận ban đầu

- Thêm **A1w** (`a1w_smallcnn_weighted.yaml`): đối chứng có trọng số của A1, để tách hiệu
  ứng kiến trúc khỏi hiệu ứng cân bằng lớp.
- `A3` đưa vào kế hoạch ở M2 dưới dạng "ResNet-18 + augmentation"; chưa có kết quả.
- Không đổi ID nào khác (A0, A1, A2, A4 giữ nguyên tên).

### 8.6 Trạng thái (2026-12-16)

- Pipeline huấn luyện/đánh giá đã hiện thực và kiểm chứng trên CPU (unit tests + smoke test).
- **Chưa chạy thí nghiệm thật nào trên GPU.** Các con số CPU smoke trong `docs/milestones/m2-classification.md`
  không phải kết quả thí nghiệm.
- Dữ liệu thô chưa được đưa lên Modal Volume; cần làm một lần trước khi chạy thí nghiệm đầu tiên.
- Thí nghiệm đầu tiên đề xuất: **A2 ResNet-18 pretrained**, seed 42, chờ duyệt.

**Cập nhật 2026-12-30:** A0–A4 đã chạy với seed 42 trên GPU cá nhân, xem [`m2-first-runs.md`](milestones/m2-first-runs.md).
Modal vẫn chưa được dùng.

## 9. Task C — tra cứu tài liệu (M4, planned)

Câu hỏi: cách tra cứu nào đưa đúng đoạn tài liệu lên đầu, kể cả khi câu hỏi tiếng Việt còn tài liệu
tiếng Anh?

| id | cấu hình | mục đích |
|---|---|---|
| C0 | BM25 | sàn, không cần model |
| C1 | dense embedding + FAISS chính xác (`IndexFlatIP`), 5 model trong [`model-selection.md`](model-selection.md) | tìm theo nghĩa có hơn khớp từ không, và model nào hợp? |
| C2 | C0 + C1 gộp bằng RRF | hai cách có bù cho nhau không? |
| C3 | C2 + cross-encoder rerank, 3 model | chất lượng tăng bao nhiêu so với độ trễ thêm vào? |
| C4 | C tốt nhất, đổi cỡ chunk | ablation về chunking |

Quy tắc cố định:

* Bộ câu hỏi viết tay, chia **dev** (để chọn cấu hình) và **test** (chấm một lần). Viết xong và đóng
  băng trước khi chạy C1.
* Mỗi câu ghi đoạn tài liệu đúng. Có cả câu không trả lời được từ tài liệu.
* Metric: recall@5, MRR@10, nDCG@10, độ trễ. Báo riêng câu tiếng Việt và câu tiếng Anh.
* So sánh trên cùng câu hỏi bằng bootstrap theo cặp; khác biệt có CI chứa 0 thì coi là chưa kết luận.

## 10. Task D — LLM trả lời và viết báo cáo (M5, planned)

| id | cấu hình | mục đích |
|---|---|---|
| D0 | LLM không có tài liệu | sàn: model tự nhớ được bao nhiêu? |
| D1 | RAG với cấu hình C tốt nhất | tài liệu có làm câu trả lời đúng hơn không? |
| D2 | D1 + yêu cầu trích dẫn và từ chối khi thiếu nguồn | giảm bịa đến đâu, có từ chối nhầm không? |
| D3 | báo cáo từ `InspectionResult`, output theo JSON schema | số liệu trong báo cáo có khớp đầu vào không? |
| D4 | cùng prompt và cùng đoạn tài liệu, đổi 4 LLM gốc | chọn model gốc để dùng và fine-tune |
| D5 | {model gốc, model fine-tune} × {không RAG, có RAG} | fine-tune đóng góp gì, RAG đóng góp gì? |
| D6 | fine-tune với 25%, 50%, 100% dữ liệu | viết thêm dữ liệu có đáng không? |
| D7 | D5 + DPO (tùy chọn) | có giảm được lỗi còn lại sau SFT không? |
| D8 | bản fine-tune: 16-bit, GGUF 8-bit, GGUF 4-bit | nén để chạy trên máy cá nhân làm mất bao nhiêu chất lượng? |

Quy tắc cố định:

* Metric: tỉ lệ câu đúng, tỉ lệ ý được nguồn trích dẫn hỗ trợ, tỉ lệ từ chối đúng và từ chối nhầm,
  tỉ lệ JSON hợp lệ, độ trễ, số token.
* Số liệu trong báo cáo D3 được đối chiếu bằng code, không nhờ LLM chấm.
* Nếu dùng LLM để chấm, phải so với nhãn người trên một phần mẫu và báo độ đồng thuận.
* D4–D7 đo thêm trên bộ kịch bản chatbot: tỉ lệ chọn đúng tool, đúng tham số, và tỉ lệ câu có số liệu không khớp
  kết quả của tool.
* Luôn kiểm tra model fine-tune có kém đi ở câu tiếng Việt thông thường hay không. Kém đi ở đó cũng phải báo cáo.
* Mục tiêu bằng số của C và D được chốt trong PR **trước** lần chạy dev đầu tiên, theo đúng quy tắc
  đã dùng cho T1 và T2.

## 11. Task E — hệ thống theo thời gian thực (M6–M7, planned)

| id | kịch bản | đo gì |
|---|---|---|
| E0 | một ảnh mỗi lần, không hàng đợi | thời gian xử lý thuần, p50 và p95 |
| E1 | phát đều, tăng dần tốc độ | tốc độ tối đa trước khi hàng đợi dài mãi |
| E2 | phát theo Poisson và dồn cục | p95 và p99 độ trễ đầu cuối |
| E3 | tắt worker giữa chừng rồi bật lại | số ảnh mất, số ảnh ghi trùng (cả hai phải bằng 0) |
| E4 | ngắt Telegram, tắt LLM, rồi cho LLM trả lời liên tục | đường nhanh có bị ảnh hưởng không, tin có được gửi lại không |
| E5 | tăng tỉ lệ lỗi hoặc làm tối ảnh từ một thời điểm biết trước | số ảnh tới khi có cảnh báo, số báo động giả |

Quy tắc cố định:

* Ghi rõ máy, số luồng, backend và số ảnh. Bỏ phần khởi động khỏi thống kê.
* Giới hạn cảnh báo được tính từ một đoạn phát lại bình thường, đóng băng trước khi chạy E5.
* Tỉ lệ FAIL trong mô phỏng là tỉ lệ của bộ dữ liệu, không phải tỉ lệ lỗi của một nhà máy.
