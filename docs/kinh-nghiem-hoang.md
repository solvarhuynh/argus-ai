# Sổ kinh nghiệm: Thành viên A

Hoàng ghi, Nghĩa học ké. Kế hoạch chính thức nằm ở [team-plan.md](team-plan.md). File này để hiểu **vì sao** làm vậy,
đã vấp ở đâu, và ôn phỏng vấn.

**Cách dùng:** trước khi làm task thì đọc mục 3 của task đó. Làm xong thì ghi một bài vào phần 5 theo `AGENTS.md` mục D và thử trả lời phần 6
mà không nhìn đáp án.

## Đang ở đâu (01/01/2027)

| việc | tình trạng |
|---|---|
| A1, A2, A3, A4 | code và kết quả đã xong, **chờ Nghĩa review và mình giảng lại** |
| A14 | đã chạy đủ 15 lượt và thống nhất với Nghĩa cấu hình dùng cho A5. Runner và các backbone thử nghiệm vẫn ở `runs/a14-local/` |
| T0.1 `InspectionResult` | chưa làm, cần xong trước A12 và A15 |
| T0.2 thiết lập chung | có mẫu PR và CI; chưa khóa `main`, chưa đặt ngân sách Modal |
| A5 | đã chấm test một lần với checkpoint và ngưỡng đã chốt. [Báo cáo A5](milestones/m2-test-evaluation.md) |
| A6 | đã có loader ảnh–mask và kiểm tra trên toàn bộ train + validation, chờ review. [Báo cáo A6](milestones/m3-segmentation-data.md) |
| A7 | đã có thước đo Dice, IoU, mức vùng và quy tắc chọn ngưỡng đã chốt với Nghĩa, chờ review. [Quy ước chấm điểm](experiment-plan.md#quy-ước-chấm-điểm-a7) |
| tiếp theo | A8: train U-Net, bắt đầu bằng đo bộ nhớ GPU ở 640×256 |

**Cấu hình đã chốt cho A5:** ResNet-18 pretrained ImageNet, canvas 448×160, batch train 16. A14 đo AP `0,930 ± 0,034`
và recall tại FPR ≤ 5% `0,928 ± 0,041` qua 3 seed. Checkpoint được chọn là **seed 43, epoch 12**. Ở ngưỡng đã chốt, nó bắt
**36/37 ảnh lỗi** và báo nhầm **13/313 ảnh tốt** trên validation. [Báo cáo A14](milestones/m2-backbone-comparison.md)

**Trên test A5**, cùng checkpoint và ngưỡng bắt **100/110 ảnh lỗi** và báo nhầm **36/894 ảnh tốt**. F1 là **0,813**
và recall tại FPR ≤ 5% là **0,909**, đều thấp hơn mục tiêu 0,95. [Báo cáo A5](milestones/m2-test-evaluation.md)

## 1. Hiểu dự án trong 2 phút

- **Đầu vào:** ảnh bề mặt kim loại, khoảng 229 × 637 px. **Đầu ra:** PASS hoặc FAIL, sau này thêm vùng lỗi.
- **Dữ liệu:** KolektorSDD2, 3.335 ảnh, chỉ 356 ảnh lỗi (10,7%).

| tập | ảnh | có lỗi | được dùng để |
|---|---|---|---|
| train | 1.981 | 209 | cập nhật trọng số |
| val | 350 | 37 | chọn model, chọn ngưỡng |
| test | 1.004 | 110 | chấm cuối cùng, **một lần** cho mỗi họ model |

```text
ảnh → resize giữ tỉ lệ + pad (448×160) → model → logit → sigmoid → điểm 0..1 → so với ngưỡng → PASS/FAIL
```

| muốn hiểu | mở file |
|---|---|
| ảnh được xử lý ra sao | `src/indvis/vision/transforms.py` |
| ảnh được nạp ra sao, test bị chặn thế nào | `src/indvis/vision/loaders.py` |
| vòng lặp train | `train_one_epoch` trong `src/indvis/vision/train.py` |
| cách chấm điểm | `src/indvis/evaluation/metrics.py` |

Nên đọc theo đúng thứ tự trên.

## 2. Bảy ý phải nắm chắc

Mỗi ý trả lời một câu hỏi. Đọc phần "Trả lời ngắn", rồi tự làm ví dụ trước khi đọc tiếp.

### 2.1 Vì sao accuracy cao mà model vẫn vô dụng?

**Trả lời ngắn:** khi một lớp rất hiếm, đoán toàn lớp còn lại đã được accuracy cao.

**Ví dụ:** 100 ảnh, 10 ảnh lỗi. Model luôn trả lời PASS thì đúng 90 ảnh, accuracy 90%, nhưng không bắt được ảnh lỗi nào.

**Trong dự án:** val có 350 ảnh, 37 ảnh lỗi. Mốc A0 luôn đoán PASS, đúng 313/350 = **89,4%**, recall bằng 0
(`reports/experiments/A0-majority-baseline.json`).

**Dễ nhầm:** "90% là khá tốt". Phải so với mốc đoán toàn một lớp, và nhìn recall (bắt được bao nhiêu phần ảnh lỗi) cùng
precision (trong các ảnh bị báo lỗi, bao nhiêu phần lỗi thật).

### 2.2 Recall, precision và F1 khác nhau ở đâu?

**Trả lời ngắn:** nhìn xem mỗi điểm chia cho số nào. Recall chia cho số hàng lỗi **thật**, precision chia cho số lần máy **báo** lỗi.

**Ví dụ:** có 20 sản phẩm lỗi. Máy báo FAIL 10 cái, trong đó 9 cái lỗi thật.

| điểm | chia cho | tính | thấp nghĩa là |
|---|---|---|---|
| recall | số hàng lỗi thật | 9/20 = 45% | bỏ sót nhiều |
| precision | số lần máy báo lỗi | 9/10 = 90% | báo nhầm nhiều |
| F1 | gộp hai điểm trên (trung bình điều hoà) | 2 × 0,45 × 0,9 / (0,45 + 0,9) = 60% | ít nhất một điểm bị thấp |

Máy này **bỏ sót nhiều** (11 cái) nhưng chỉ báo nhầm 1 cái.

**Trong dự án:** đặc tả đòi F1 ≥ 0,95 trên test. Trên val, A2 được 0,879 ± 0,023 qua 3 seed
([`m2-first-runs.md`](milestones/m2-first-runs.md)).

**Dễ nhầm:** đọc ngược recall và precision. Hoàng từng trả lời ngược câu này. F1 lại phụ thuộc ngưỡng, nên luôn ghi ngưỡng đi kèm.

### 2.3 Ngưỡng quyết định đổi điều gì?

**Trả lời ngắn:** model chỉ cho điểm. Ngưỡng biến điểm thành PASS/FAIL, và dời ngưỡng là đổi loại sai này lấy loại sai kia.

Có hai kiểu sai:
- **False negative (FN):** ảnh lỗi bị cho PASS. Hàng lỗi tới tay khách, thường đắt nhất.
- **False positive (FP):** ảnh tốt bị báo FAIL. Tốn công kiểm tra lại.

**Ví dụ:** 8 ảnh xếp theo điểm giảm dần (L là lỗi, T là tốt). Ảnh có điểm ≥ ngưỡng bị báo FAIL.

| điểm | 0,9 | 0,8 | 0,7 | 0,6 | 0,5 | 0,4 | 0,3 | 0,2 |
|---|---|---|---|---|---|---|---|---|
| thật | L | T | L | T | T | L | T | T |

| ngưỡng | báo FAIL | TP | FP | FN | recall | FPR (tỉ lệ ảnh tốt bị loại) |
|---|---|---|---|---|---|---|
| 0,9 | 1 ảnh | 1 | 0 | 2 | 1/3 | 0/5 |
| 0,7 | 3 ảnh | 2 | 1 | 1 | 2/3 | 1/5 |
| 0,4 | 6 ảnh | 3 | 3 | 0 | 3/3 | 3/5 |

Hạ ngưỡng thì bắt thêm lỗi nhưng loại nhầm thêm ảnh tốt.

**Trong dự án:** để bắt 36/37 ảnh lỗi, số ảnh tốt (trên 313) bị loại nhầm là (`threshold_alternatives.recall_floor` trong các
record `exp-a2-resnet18-seed*.json`, `exp-a3-resnet18-aug-seed*.json`):

| | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| A2 | 123 | 29 | 246 |
| A3 | 31 | 20 | 59 |

Cùng một cấu hình mà con số này nhảy gấp vài lần giữa các seed, vì nó do một hai ảnh lỗi khó nhất quyết định. A3 thấp hơn A2 ở cả
3 seed, nhưng đây là quan sát chưa có kiểm định.

**Dễ nhầm:** nghĩ có một ngưỡng "đúng". Ngưỡng phụ thuộc vào giá của hai kiểu sai, và phải chọn trên val.

### 2.4 AP và ROC-AUC đo gì, khác nhau ở đâu?

**Trả lời ngắn:** cả hai đo khả năng **xếp** ảnh lỗi lên trên ảnh tốt, không phụ thuộc ngưỡng. AP nhạy hơn với ảnh tốt chen
lên đầu danh sách.

**AP, từng bước** (dùng 8 ảnh ở 2.3): đi từ trên xuống, mỗi khi gặp ảnh lỗi thì tính precision tới vị trí đó.

| ảnh lỗi ở vị trí | số ảnh lỗi tới đó | precision |
|---|---|---|
| 1 | 1 | 1/1 = 1,00 |
| 3 | 2 | 2/3 = 0,67 |
| 6 | 3 | 3/6 = 0,50 |

AP = (1 + 0,67 + 0,5) / 3 = **0,722**. Cách tính này đúng khi không có điểm trùng nhau.

**ROC-AUC, từng bước:** ghép mỗi ảnh lỗi với mỗi ảnh tốt, được 3 × 5 = 15 cặp. Đếm cặp mà ảnh lỗi điểm cao hơn: ảnh lỗi 0,9
thắng 5 ảnh tốt, ảnh 0,7 thắng 4, ảnh 0,4 thắng 2. ROC-AUC = 11/15 = **0,733**.

**Trong dự án:** A0 có AP 0,106 (bằng tỉ lệ ảnh lỗi) và ROC-AUC 0,500: đó là mức đoán bừa của mỗi metric. A2 có AP 0,924 ± 0,010 qua 3 seed.

**Dễ nhầm:** AP cao không có nghĩa là bắt hết lỗi với ít báo nhầm. Mỗi ảnh lỗi chỉ đóng góp 1/37 vào AP, nên một ảnh lỗi bị
xếp rất sâu hầu như không kéo AP xuống. Đó là lý do A2 có AP cao nhưng có seed loại nhầm rất nhiều ở 2.3.

**Tự thử:** đổi chỗ ảnh ở vị trí 2 và 3. AP bằng bao nhiêu?
<details><summary>Đáp án</summary>

Thứ tự mới `L L T T T L T T`, AP = (1 + 1 + 3/6) / 3 = **0,833**.
</details>

### 2.5 Recall tại FPR cố định trả lời câu hỏi gì?

**Trả lời ngắn:** "nếu chỉ được loại nhầm tối đa x% ảnh tốt, bắt được bao nhiêu phần ảnh lỗi?". Mọi model bị so ở cùng mức
báo nhầm, nên công bằng hơn so F1 ở ngưỡng riêng của từng model.

**Ví dụ** (8 ảnh ở 2.3): FPR ≤ 20% nghĩa là được loại nhầm 0,2 × 5 = 1 ảnh tốt. Hạ ngưỡng tới 0,7 thì đã loại nhầm 1 ảnh
(0,8), hạ tiếp tới 0,6 là 2 ảnh, vượt mức. Vậy recall = **2/3**.

**Trong dự án:** val có 313 ảnh tốt, nên FPR ≤ 1% là tối đa 3 ảnh, FPR ≤ 5% là tối đa 15 ảnh. A2 đạt 0,829 và 0,919 (trung bình 3 seed,
`python scripts/compare_runs.py`). Hàm là `recall_at_fpr` trong `src/indvis/evaluation/metrics.py`.

**Dễ nhầm:**
- Ảnh **trùng điểm** phải vào hoặc ra cùng nhau. Tách chúng là tự chọn kết quả đẹp.
- Ngưỡng ở đây được tìm trên chính tập đang chấm, nên đây là số đo khả năng xếp hạng, không phải kết quả tại ngưỡng đã đóng băng.

### 2.6 Vì sao không được nhìn test?

**Trả lời ngắn:** chỉnh bất cứ gì theo điểm test thì điểm đó không còn đo được model chạy ra sao với ảnh mới.

**Ví dụ:** thử 10 cấu hình rồi giữ cái có điểm test cao nhất. Một phần độ cao đó là may mắn trên đúng 1.004 ảnh này, sang ảnh
mới sẽ mất.

**Trong dự án:** cấu hình, epoch và ngưỡng chọn trên val. Test chỉ chấm **một lần** cho mỗi họ model (task A5). Code train từ
chối nạp test ở hai chỗ: `ClassificationDataset` và `build_dataloaders`.

**Dễ nhầm:** điểm val cũng đã bị "dùng" để chọn epoch và ngưỡng, nên nó cũng đẹp hơn thực tế một chút.

### 2.7 Vì sao val nhỏ làm kết quả nhiễu?

**Trả lời ngắn:** khi chỉ có ít ảnh lỗi, đúng thêm hoặc sai thêm một ảnh đã đổi metric khá nhiều.

**Ví dụ:** val có 37 ảnh lỗi. Bắt thêm một ảnh làm recall tăng 1/37 ≈ **2,7 điểm phần trăm**.

**Trong dự án:** hiệu AP giữa A3 và A2 là −0,004, khoảng tin cậy 95% từ −0,040 đến +0,030. Khoảng này chứa 0, nên chưa phân
biệt được ([`m2-first-runs.md`](milestones/m2-first-runs.md)). Nhiễu do seed cũng lớn: ở seed 43, A3 hơn A2 (0,948 so với
0,936), còn ở seed 42 và 44 thì ngược lại. Chỉ chạy seed 43 là đã kết luận sai.

**Dễ nhầm:** "model A hơn B 0,01 AP nên A tốt hơn". Phải xem hiệu đó có lớn hơn độ tán giữa các seed không.

## 3. Học gì ở từng task

### Đợt 0
| task | ý chính | dễ sai |
|---|---|---|
| T0.1 `InspectionResult` | chốt định dạng trước thì hai người làm song song được | quên `REVIEW`; toạ độ phải theo **ảnh gốc**, không phải ảnh đã resize |
| T0.2 bảo vệ `main` | máy kiểm tra thay cho lời hứa | CI có chạy nhưng không bắt buộc thì vẫn merge được code hỏng |

### Đợt 1: có kết quả phân loại đầu tiên
**A1. Recall tại FPR cố định.** Câu hỏi: "Nếu chỉ được loại nhầm 1% hàng tốt thì bắt được bao nhiêu hàng lỗi?" So model kiểu
này công bằng hơn F1, vì mọi model chịu cùng một mức loại nhầm.
- Val có 313 ảnh tốt: FPR ≤ 1% là tối đa **3** ảnh, FPR ≤ 5% là tối đa **15** ảnh.
- Dễ sai: các ảnh **trùng điểm** phải vào hoặc ra cùng nhau, không được tách ra để lấy điểm đẹp.
- Dễ sai: không ngưỡng nào đạt thì recall là 0, không phải báo lỗi.

**A2. Lần train GPU đầu tiên.** Mục tiêu của task là kiểm tra toàn bộ đường chạy, từ nạp ảnh đến lưu checkpoint và ghi kết quả
validation. Thí nghiệm dùng ResNet-18 đã học sẵn trên ImageNet, seed 42.

- **Chạy thử trên máy cá nhân.** Hoàng chạy 1 epoch trên GTX 1650 với 64 ảnh train và 64 ảnh validation. Lượt thử này (*smoke test*)
  xác nhận pipeline nạp được dữ liệu, cập nhật trọng số trên GPU, chấm validation và ghi kết quả. Mẫu nhỏ giúp phát hiện lỗi sớm
  trước khi chạy toàn bộ dữ liệu.
- **Chạy đủ trên cùng GPU.** Lượt chính dùng 1.981 ảnh train và 350 ảnh validation. Sau 10 epoch, checkpoint được chọn ở epoch 5
  theo AP trên validation, đạt **0,918**. Lượt chạy mất khoảng **14 phút**, với mức dùng bộ nhớ GPU đỉnh được ghi là **0,78 GB**.
  Khi giảng lại, mở [bản ghi seed 42](../reports/experiments/exp-a2-resnet18-seed42.json) để chỉ ra commit `c3837c1`,
  `git_dirty: false`, thời gian, bộ nhớ GPU và epoch được chọn. Commit sạch giúp truy lại đúng code đã chạy.
- **Phần Modal còn mở.** Lượt local xác nhận pipeline train trên GPU. Theo [kế hoạch nhóm](team-plan.md), phần Modal còn cần kiểm
  tra dữ liệu trên volume (ổ lưu trữ của Modal) bằng `check_data`, chạy thử một lượt ngắn, rồi chạy đủ với seed 42 trong container.
  Xem [báo cáo lượt chạy](milestones/m2-first-runs.md) và [quy trình Modal](milestones/m2-classification.md).

**A3. So sánh A0–A4.** Mỗi thí nghiệm trả lời một câu hỏi:

| thí nghiệm | câu hỏi |
|---|---|
| A1 | có cần transfer learning không? |
| A2 | mốc chính: ResNet-18 đã học sẵn từ ImageNet |
| A3 | augmentation có giúp không? |
| A1w, A4 | tăng trọng số ảnh lỗi (khoảng 8,48 lần) có giúp không? |

Kết quả trên val (chi tiết ở [m2-first-runs.md](milestones/m2-first-runs.md)):

| câu hỏi | trả lời | AP |
|---|---|---|
| transfer learning? | nhiều khả năng có, chênh rất lớn | ResNet-18 0,924 so với CNN nhỏ 0,402 |
| augmentation? | chưa thấy giúp, nên chọn A2 vì đơn giản hơn | 0,921 so với 0,924 |
| tăng trọng số, CNN nhỏ? | có vẻ giúp | 0,454 so với 0,402 |
| tăng trọng số, ResNet-18? | chưa thấy giúp | 0,905 so với 0,924 |

A2 và A3 là trung bình 3 seed. A1, A1w và A4 mới chạy 1 seed, nên chưa chắc bằng. ResNet-18 và CNN nhỏ còn khác nhau về cấu trúc,
nên muốn chắc chắn là nhờ học sẵn thì phải train thêm ResNet-18 **không** học sẵn.

Coi chừng nhầm mã: **task** A1 là viết metric, **thí nghiệm** A1 là CNN nhỏ.

### Đợt 2–3: hiểu lỗi và khoanh vùng
**A4. Phân tích lỗi.** Câu hỏi: "A2 sai ở những ảnh nào, và vì sao?" Chi tiết ở
[m2-error-analysis.md](milestones/m2-error-analysis.md). Mỗi ảnh được chấm 3 lượt, một lượt cho mỗi seed:

| ảnh lỗi trong val | số ảnh | lượt bị bỏ sót |
|---|---|---|
| vết nhỏ (≤ 642 px) hoặc mờ (tương phản < 1) | 24 | 17/72 |
| vết vừa to vừa rõ | 13 | 0/39 |

- **Đoán sai lần 1:** tưởng model yếu với vết sát mép. Đếm đủ thì nó luôn bắt được 10/13 vết chạm mép.
- **Đoán sai lần 2:** tưởng ảnh to sẽ cứu vết nhỏ. Train lại với ảnh 640×224 thì AP được 0,907, không hơn 0,924. Khoảng tin cậy của
  mức chênh chứa 0, nên giữ 448×160 vì chạy nhanh hơn.
- **Dễ sai:** nhóm "nhỏ hoặc mờ" được chia sau khi đã xem kết quả, nên đây là giả thuyết, chưa phải bằng chứng.

| task | ý chính | dễ sai |
|---|---|---|
| A14 so backbone | đổi đúng một thứ mỗi lần | DINOv2 cần canvas khác, phải chạy lại ResNet-18 trên canvas đó |
| A5 chấm test | đóng băng ngưỡng trước | thấy điểm thấp rồi quay lại chỉnh |
| A6 dữ liệu mask | ảnh và mask phải biến đổi giống hệt nhau | resize mask bằng bilinear, sinh ra giá trị không phải 0/1 |
| A7 Dice, IoU | đo độ chồng giữa vùng đoán và vùng thật | không quy ước trước khi mask rỗng |
| A8, A9 U-Net | skip connection giữ chi tiết nhỏ | không thử overfit vài ảnh trước |
| A10 Grad-CAM | model nhìn đúng chỗ không? | coi Grad-CAM là bằng chứng chắc chắn |
| A11 ONNX | chạy không cần PyTorch | không so lại kết quả sau khi đổi định dạng |

### Đợt 4–6: chạy như hệ thống thật
| task | ý chính | dễ sai |
|---|---|---|
| A12 API | tiền xử lý phải dùng chung code với lúc train | viết lại resize, điểm lệch mà không ai biết |
| A15 camera mô phỏng | cùng seed thì phát giống hệt nhau | phát ảnh test trước khi chấm xong |
| A16 worker | ghi DB xong mới ack; `frame_id` là khóa duy nhất | ack trước rồi sập máy là mất ảnh |
| A17 cảnh báo | phân biệt dao động bình thường với sự cố | cảnh báo mỗi ảnh FAIL, người dùng sẽ tắt thông báo |
| A18 Telegram | lưu tin vào `outbox` rồi mới gửi | Telegram hỏng kéo theo cả hệ thống |
| A19 phản hồi | lấy cả ảnh PASS để kiểm tra | chỉ xem ảnh FAIL nên không biết đã lọt bao nhiêu |
| A20 ca tương tự | so ảnh bằng vector | gọi là "cùng loại lỗi" trong khi dữ liệu không có nhãn loại lỗi |
| A13 drift | dữ liệu mới có còn giống lúc train không? | chỉ theo dõi độ trễ, không theo dõi đầu vào |

**Ví dụ p-chart (A17):** tỉ lệ lỗi bình thường 10,57%, mỗi cửa sổ 100 ảnh. Giới hạn trên là
0,1057 + 3 × √(0,1057 × 0,8943 / 100) ≈ **19,8%**, tức là từ 20 ảnh FAIL trở lên mới báo.

## 4. Lệnh hay dùng

```bash
source .venv/bin/activate
python -m pytest                       # toàn bộ test, không cần dataset
python -m pytest tests/test_metrics.py # chỉ một file, dùng khi đang sửa
ruff check .                           # lint giống CI

git switch hoang-cv                    # nhánh làm việc của Hoàng, không đẩy thẳng lên main

# bảng so sánh mọi thí nghiệm, không cần dataset
python scripts/compare_runs.py

# xem config sẽ chạy, chưa train
python scripts/train_classifier.py --config configs/classification/a2_resnet18.yaml --print-config

# phân tích ảnh đoán sai, cần dataset và checkpoint trong runs/
python scripts/analyze_errors.py runs/exp-a2-resnet18-seed42 runs/exp-a2-resnet18-seed43 runs/exp-a2-resnet18-seed44
```

**Máy của Hoàng:** RAM khoảng 6,7 GB, thường chỉ trống khoảng 1 GB; GPU GTX 1650 4 GB. Config dùng 8 worker, máy này
chạy với `--set data.num_workers=2`. Đã train A1–A4 với AMP, không gặp NaN.

## 5. Nhật ký kinh nghiệm

Viết bài mới theo `AGENTS.md` mục D: mỗi bài một ý, tiêu đề nói luôn bài học, có "vì sao" từng bước và nguồn của số liệu.

### Kiểm tra config trước khi train, đừng để lỗi lộ ra ở bước cuối

_2026-12-29 · M2 · `src/indvis/vision/train.py`, `src/indvis/vision/config.py`_

**Chuyện gì xảy ra:** khi đọc code cũ thấy: nếu chọn ngưỡng kiểu `fixed` cho một model thật, việc train vẫn chạy hết, tới bước
chấm điểm cuối mới báo lỗi và không ghi `metrics.json`. Chưa mất kết quả thật nào, vì phát hiện khi đọc code.

**Vì sao:** hàm chấm điểm cần giá trị ngưỡng nhưng không được truyền vào. Config cũng không được kiểm tra lúc đầu, nên lỗi chỉ
lộ ra khi code chạy tới dòng dùng ngưỡng, tức là sau khi đã train xong.

**Đã xử lý:** truyền ngưỡng vào hàm chấm điểm và kiểm tra config ngay khi nạp.

**Lần sau:** với lệnh chạy lâu, kiểm tra mọi tham số trước khi bắt đầu. Lỗi ở giây đầu rẻ hơn nhiều so với lỗi sau một giờ GPU.

### Giá trị lạ phải báo lỗi, đừng để rơi vào nhánh `else`

_2026-12-29 · M2 · `checkpoint_metric` trong config_

**Chuyện gì xảy ra:** gõ sai tên `checkpoint_metric` thì code cũ không báo gì, mà lặng lẽ chọn checkpoint theo val loss.

**Vì sao:** code viết kiểu "nếu là AP thì chọn theo AP, còn lại thì theo loss". Mọi giá trị không phải AP, kể cả chữ gõ sai,
đều đi vào nhánh "còn lại". Run vẫn chạy và cho kết quả, chỉ là theo một tiêu chí khác với ý định.

**Đã xử lý:** liệt kê rõ các giá trị hợp lệ và báo lỗi với giá trị khác.

**Lần sau:** với tham số chỉ có vài lựa chọn, kiểm tra từng giá trị hợp lệ và báo lỗi khi không khớp.

### Code chạy trong container không thấy `.git`, nên phải gửi commit kèm theo

_2026-12-29 · M2 · `modal_apps/train_classifier.py`, `src/indvis/common.py`_

**Chuyện gì xảy ra:** khi đọc code thấy nếu train trên Modal, record sẽ ghi commit là `null`.

**Vì sao:** commit được lấy bằng cách hỏi git trong thư mục code. Modal chỉ chép các file code vào container, không chép thư
mục `.git`, nên git trong container không biết commit nào.

**Đã xử lý:** lấy commit và trạng thái `git_dirty` ở máy chạy lệnh, rồi gửi vào container.

**Lần sau:** khi đưa code sang máy khác, kiểm tra thông tin dùng để tái lập (commit, hash dữ liệu) còn đi theo không.

### Làm tròn điểm số có thể làm đổi AP

_2026-12-30 · thí nghiệm A4 · commit `56e2a1f`_

**Chuyện gì xảy ra:** tính lại AP từ `predictions_val.csv` được 0,879, trong khi `metrics.json` ghi 0,905. Hai số này đáng lẽ
phải bằng nhau.

**Vì sao:** AP chỉ phụ thuộc vào **thứ tự** các ảnh khi xếp theo điểm (xem 2.3). File CSV làm tròn điểm còn 6 chữ số thập
phân, nên 0,99999991 và 0,99999992 đều thành 1,000000. Hai ảnh có thứ tự rõ ràng trở thành bằng điểm, và AP thay đổi.
`metrics.json` không bị ảnh hưởng vì được tính trước khi làm tròn.

**Đã xử lý:** ghi điểm đủ độ chính xác, thêm test kiểm tra hai điểm rất gần nhau vẫn khác nhau sau khi ghi ra file. Các run
A0–A4 đã chạy trước khi sửa, nên khi phân tích phải tính lại điểm từ `best.pt`.

**Lần sau:** chỉ làm tròn khi hiển thị. Hai nơi ghi cùng một số mà lệch nhau thì tìm nguyên nhân trước khi viết kết luận.

### Run dài cần chạy tiếp được từ checkpoint

_2026-12-30 · thí nghiệm A2 seed 43_

**Chuyện gì xảy ra:** máy khởi động lại khi run đã tới epoch 15, phải train lại từ đầu.

**Vì sao:** nhiều khả năng máy hết pin, vì bắt đầu train khi đang dùng pin; chưa xác nhận được. Code lưu `best.pt` nhưng chưa
có cách chạy tiếp từ checkpoint, nên mọi epoch đã chạy đều mất.

**Đã xử lý:** chưa. Tạm thời cắm sạc trước khi train.

**Lần sau:** khi chạy nhiều seed, viết script bỏ qua run đã xong. Nếu thêm chức năng chạy tiếp, chỉ cho chạy tiếp khi config,
dữ liệu và code khớp với run dở dang (`AGENTS.md` quy tắc 23).

### Muốn biết model yếu ở đâu, phải đếm cả ca nó làm đúng

_2026-12-30 · task A4 · [`m2-error-analysis.md`](milestones/m2-error-analysis.md), `scripts/analyze_errors.py`_

**Chuyện gì xảy ra:** ba ảnh bị bỏ lọt nhiều nhất (11417, 10900, 12245) đều có vết sát mép, nên Hoàng đoán model yếu ở mép ảnh.
Sau đó lại đoán ảnh to hơn sẽ giúp bắt vết nhỏ. Cả hai giả thuyết đều sai.

**Vì sao đoán sai:** chỉ nhìn những ca model làm sai. Đếm đủ thì trong val có 13 vết chạm mép, và model luôn bắt được 10. Ba ảnh
kia bị sót vì lý do khác. Với giả thuyết thứ hai, train lại 3 seed với ảnh 640×224 được AP 0,907, không hơn 0,924 của 448×160.

**Đã xử lý:** chia ảnh lỗi theo kích thước và độ tương phản. Vết nhỏ (≤ 642 px) hoặc mờ bị sót 17/72 lượt, vết vừa to vừa rõ 0/39
lượt (mỗi ảnh chấm 3 lượt, một lượt mỗi seed). Nhóm này được chia **sau** khi xem kết quả, nên vẫn là giả thuyết. Giữ 448×160 vì
chạy nhanh hơn; learning rate chưa chỉnh cho ảnh to nên chưa loại hẳn hướng đó.

**Lần sau:** với mỗi giả thuyết, đếm cả ca đúng lẫn ca sai. Ghi quy tắc quyết định trước khi train để không chọn kết quả theo ý mình.

### AP cao nhất có phải là checkpoint phù hợp nhất?

_2026-12-31 · A14 và chuẩn bị A5 · [báo cáo và số liệu](milestones/m2-backbone-comparison.md)_

**Trả lời ngắn.** AP (Average Precision) đo chất lượng xếp hạng qua nhiều ngưỡng. Nếu yêu cầu là bắt nhiều lỗi nhất trong
giới hạn báo nhầm 5% thì phải xem số lỗi bắt được ngay trong giới hạn đó. Hai cách có thể chọn hai checkpoint khác nhau.

**Ví dụ tính tay.** Giả sử có 20 ảnh tốt và 5 ảnh lỗi. Giới hạn 5% cho phép báo nhầm `20 × 0,05 = 1` ảnh tốt. Nếu hai
checkpoint đều báo nhầm 1 ảnh, checkpoint bắt được 4/5 lỗi có recall 80%, cao hơn checkpoint bắt được 3/5 lỗi với recall 60%.

**Trong dự án.** Validation có 313 ảnh tốt nên giới hạn 5% cho phép báo nhầm tối đa 15 ảnh. Với ResNet-18 ở 448×160,
seed 42 có AP 0,952 và bắt được 34/37 lỗi với 11 báo nhầm. Seed 43 có AP 0,947, bắt được 36/37 lỗi với 13 báo nhầm. Cả hai
nằm trong giới hạn, nên Hoàng và Nghĩa chọn seed 43 để ưu tiên giảm bỏ sót.

**Dễ nhầm.** Chọn seed xong vẫn phải chốt ngưỡng riêng. Trên seed 43, ngưỡng tối đa F1 bắt 35 lỗi và báo nhầm 6 ảnh tốt.
Ngưỡng theo giới hạn FPR bắt thêm 1 lỗi và báo nhầm thêm 7 ảnh tốt. Nhóm chấp nhận đánh đổi đó và ghi nguyên giá trị
ngưỡng cùng checkpoint trước A5. Các số đếm trên lấy từ dự đoán validation, nên cần A5 để biết kết quả trên ảnh test.

<details><summary>Tự thử: Nếu chỉ cho báo nhầm tối đa 3% ảnh tốt, hai ngưỡng đã đo của seed 43 cho phép dùng ngưỡng nào?</summary>

3% của 313 là 9,39, nên được báo nhầm tối đa 9 ảnh. Trong hai ngưỡng đã đo, ngưỡng tối đa F1 có 6 ca báo nhầm nên đạt giới hạn.
Muốn tìm ngưỡng tốt nhất ở 3% thì quét lại điểm trên validation với giới hạn 9 ca.
</details>

### Recall trên validation đạt 95% thì test có đạt không?

_2026-12-31 · A5 · [bảng validation/test và bản ghi](milestones/m2-test-evaluation.md)_

**Trả lời ngắn.** Validation dùng để chọn checkpoint và ngưỡng. Test đo kết quả của lựa chọn đó trên ảnh để dành, nên cùng
một model và ngưỡng có thể cho recall khác nhau giữa hai tập.

**Ví dụ tính tay.** Giả sử có 20 ảnh lỗi trong mỗi tập. Bắt 19 ảnh trên validation thì recall là `19/20 = 95%`. Nếu cùng
ngưỡng chỉ bắt 18 ảnh trên test, recall còn `18/20 = 90%`. Mỗi ảnh bị bỏ sót thêm làm recall giảm 5 điểm phần trăm.

**Trong dự án.** Checkpoint ResNet-18 seed 43, epoch 12 bắt 36/37 ảnh lỗi trên validation (97,3%). A5 giữ đúng checkpoint
và ngưỡng, bắt được 100/110 ảnh lỗi trên test (90,9%). FPR trên test là 4,03%, còn F1 là 0,813. Tức là model vẫn dưới mức
báo nhầm 5%, nhưng hai mục tiêu chất lượng 0,95 chưa đạt. Trong 10 ca bỏ sót, 5 ca thuộc nhóm vết nhỏ, nhóm này chỉ có
15 ảnh. Đó là dấu hiệu để đặt câu hỏi cho phần phân vùng, và cần xác nhận lại trên validation của thử nghiệm sau.

**Dễ nhầm.** Chỉ số recall tại FPR ≤ 5% đo khả năng xếp hạng trên từng tập. Còn recall tại ngưỡng đã chốt đo đúng
quyết định PASS/FAIL sẽ dùng. A5 ghi cả hai. Script xác minh checkpoint, đối chiếu validation và ghi nhật ký trước khi đọc ảnh
test. Bài kiểm tra bằng dữ liệu tổng hợp xác nhận lượt chấm thứ hai bị chặn ngay cả khi lượt đầu dừng giữa chừng.

<details><summary>Tự thử: Để đạt recall ít nhất 95% trên 110 ảnh lỗi, cần bắt thêm bao nhiêu ảnh so với A5?</summary>

`110 × 0,95 = 104,5`. Vì số ảnh là số nguyên nên phải bắt ít nhất 105 ảnh, tức thêm **5 ảnh** so với 100 ảnh đã bắt.
Con số này chỉ giúp đọc kết quả. Lượt A5 vẫn giữ ngưỡng đã đóng băng.
</details>

### Vì sao ảnh và mask phải dùng chung một lần lấy mẫu biến đổi?

_2026-12-31 · A6 · [báo cáo A6](milestones/m3-segmentation-data.md)_

**Trả lời ngắn.** Mask là nhãn đúng theo từng điểm ảnh. Khi lật hoặc xoay, lấy một quyết định chung rồi áp cho cả ảnh và
mask để vùng mang nhãn vẫn khớp với vùng lỗi. Khi đổi kích thước, dùng nearest-neighbor cho mask để mỗi điểm mới lấy
giá trị của một điểm gần nhất và giữ nhãn 0 hoặc 1.

**Ví dụ tính tay.** Giả sử một hàng 5 điểm có vết lỗi ở cột 2. Sau khi lật ngang, nó nằm ở cột `5 + 1 − 2 = 4`.
Ảnh và mask đều phải chuyển vết lỗi sang cột 4. Nếu chỉ lật ảnh, cột 4 thành lỗi nhưng mask vẫn đánh dấu cột 2.

**Trong dự án.** Lệnh `python scripts/check_segmentation_data.py` kiểm tra 2.331 cặp trên train và validation. Canvas
640×256 giữ cả 275 vùng lỗi liên thông, với mask lỗi nhỏ nhất còn 23 px. Ở 448×160, mask lỗi nhỏ nhất còn 12 px. Xoay
thử ±3° trên ảnh gốc vẫn giữ ít nhất một điểm ở mỗi mask có lỗi, nhưng có mask chỉ còn 17,2% diện tích. Vì vậy lúc
chuẩn bị A6, mình để augmentation tắt mặc định và lưu overlay để đối chiếu cả ca vết sát mép.

**Dễ nhầm.** Ảnh và mask có thể cùng kích thước và mask vẫn toàn 0/1 dù đã lệch vị trí. Mình thử bỏ phép lật mask,
giữ phép lật ảnh, và test căn chỉnh bắt được lỗi. Cách kiểm tra là so vùng sáng với mask sau biến đổi, rồi xem ví dụ thật
trong `runs/a6/overlay.png`.

<details><summary>Tự thử: Nếu chỉ tăng sáng ảnh thì mask cần biến đổi thế nào?</summary>

Giữ nguyên mask. Tăng sáng thay đổi cường độ của điểm ảnh nhưng giữ nguyên vị trí của chúng, nên nhãn từng điểm vẫn đúng.
</details>

### Test xanh chưa chắc đã kiểm tra đúng điều ghi trong tên

_2027-01-01 · A6 · `tests/test_segmentation_data.py`_

**Chuyện gì xảy ra.** A6 có test tên "wrong size": đưa vào một mask khác cỡ với ảnh, dataset phải báo lỗi. Test qua. Nhưng khi xóa
hẳn dòng kiểm tra cỡ trên một bản sao code, test **vẫn qua**, 15/15.

**Vì sao, từng bước.**
1. Mask giả trong test có cỡ 1×1 và toàn màu đen.
2. Mask đen nghĩa là "không có lỗi", trong khi ảnh được dán nhãn có lỗi.
3. Dòng kiểm tra nhãn phía sau thấy hai điều này mâu thuẫn nên cũng báo lỗi.
4. Test chỉ đòi có lỗi kèm mã ảnh, không đòi đúng lý do. Lỗi nào cũng làm nó xanh.

Ở đây chưa gây hại, vì `PairTransform` cũng kiểm tra cỡ thêm một lần. Nhưng nếu ai đó xóa nhầm dòng kia, test sẽ không báo.

**Đã xử lý.** Đổi mask giả sang màu trắng để chỉ còn sai ở cỡ, và bắt cả bốn ca mask hỏng phải báo đúng lý do. Xóa lại dòng kiểm tra
cỡ thì test đỏ đúng ca "wrong size". Tổng cộng thử 8 lỗi cố ý, test bắt được cả 8.

**Lần sau.** Viết xong một test báo lỗi thì làm hai việc: kiểm tra **nội dung** thông báo lỗi, và thử xóa dòng code nó bảo vệ xem test
có đỏ không. Làm trên bản sao để khỏi quên trả code lại.

<details><summary>Tự thử: muốn test ca "nhãn không khớp mask" thì mask giả phải có cỡ thế nào?</summary>

Phải **đúng cỡ với ảnh**. Nếu sai cỡ, dòng kiểm tra cỡ sẽ báo lỗi trước và phần kiểm tra nhãn không được chạy tới. Nguyên tắc chung:
mỗi test chỉ làm sai đúng một thứ.
</details>

### Ảnh tốt mà máy không khoanh gì thì được mấy điểm?

_2027-01-01 · A7 · [quy ước chấm điểm](experiment-plan.md#quy-ước-chấm-điểm-a7), `src/indvis/evaluation/segmentation.py`_

**Trả lời ngắn.** Không chấm điểm riêng cho ảnh đó. Dice (độ trùng giữa vùng máy khoanh và vùng lỗi thật) bằng
`2 × phần trùng / (vùng máy khoanh + vùng thật)`. Ảnh tốt không bị khoanh thì cả hai vùng đều rỗng, thành 0/0.

**Vì sao không cho 1 điểm?** Nghe hợp lý vì máy làm đúng. Nhưng validation có 313 ảnh tốt trong 350 ảnh. Một máy **không bao giờ khoanh
gì** sẽ được trung bình 313/350 = 0,894, vượt mục tiêu 0,60 dù không tìm được vết nào. Đây lại là bẫy accuracy ở mục 2.1.

**Ví dụ tính tay.** Ảnh 1 có 2 điểm lỗi, máy khoanh 3 điểm và trúng 2: Dice = 2×2/(3+2) = 0,8. Ảnh 2 có 3 điểm lỗi, máy khoanh 1 điểm
và trúng 1: Dice = 2×1/(1+3) = 0,5. Ảnh 3 là ảnh tốt, máy khoanh nhầm 1 điểm.
- **Trung bình từng ảnh lỗi:** (0,8 + 0,5) / 2 = 0,65. Ảnh 3 không ảnh hưởng.
- **Dice gộp:** trúng 3, máy khoanh 5, vùng thật 5, nên 2×3/(5+5) = 0,6. Ảnh 3 kéo điểm xuống.

**Trong dự án.** Nhóm dùng Dice gộp làm điểm chính vì nó phạt khoanh nhầm trên ảnh tốt. Nhưng vết to có nhiều điểm ảnh nên chi phối điểm
này, vì vậy luôn đọc kèm Dice trung bình từng ảnh lỗi. Thử chấm một máy giả trên mask validation thật: không khoanh gì được 0, khoanh
đúng hết được 0,9986. Nó không đạt tròn 1 vì mask bị đổi cỡ rồi đưa về.

**Dễ nhầm.** Hai bài báo cùng ghi "Dice 0,7" có thể tính theo hai cách khác nhau, nên phải xem cách gộp trước khi so.

<details><summary>Tự thử: máy khoanh đúng hoàn toàn mọi ảnh lỗi, nhưng khoanh nhầm trên mọi ảnh tốt. Hai loại Dice thay đổi ra sao?</summary>

Dice trung bình từng ảnh lỗi vẫn bằng 1, vì không nhìn ảnh tốt. Dice gộp thấp hơn 1, và tỉ lệ ảnh tốt bị khoanh nhầm là 100%.
</details>

### Vì sao cần xem hai ngưỡng sát ngưỡng đã chọn?

_2027-01-02 · A7 · [Báo cáo A7](milestones/m3-segmentation-evaluation.md#3-kiểm-chứng)_

Một ngưỡng đạt cả ba tiêu chí có thể đổi kết luận chỉ sau một bước logit. Vì vậy, sau khi chọn ngưỡng trên validation,
mình chấm thêm hai ngưỡng liền kề. Mỗi dòng cho biết số ảnh lỗi tìm được, số ảnh tốt bị khoanh nhầm và tiêu chí nào trượt.
Nhìn số đếm giúp giải thích sự thay đổi cụ thể khi điểm Dice hoặc tỷ lệ thay đổi.

Trong ca mô phỏng có một ảnh lỗi và một ảnh tốt, ngưỡng 1,00 khoanh đúng ảnh lỗi và giữ ảnh tốt nguyên vẹn.
Hạ xuống 0,99 thì một pixel trên ảnh tốt bị khoanh nhầm. Tăng lên 1,01 thì vùng lỗi biến mất. Ca này cho thấy vì sao việc
đổi ngưỡng có thể làm hai lỗi tăng giảm theo hai hướng khác nhau. Kết quả của U-Net sẽ được đo ở A8.

Validation của dự án có 37 ảnh lỗi. Tìm được 34 ảnh là 91,9%, còn 33 ảnh là 89,2%. Chênh một ảnh đủ để đi qua mốc 90%.
Nếu A8 gặp trường hợp đó, mình sẽ xem lại ảnh khiến kết luận đổi và ghi số đếm cạnh tỷ lệ. A9 sẽ dùng ngưỡng đã khóa.

<details><summary>Tự thử: từ 15 lên 16 ảnh tốt bị khoanh nhầm trên 313 ảnh tốt thì kết luận đổi thế nào?</summary>

15/313 là 4,79%, đạt mốc 5%. 16/313 là 5,11%, trượt. Đây là lý do cần trình bày cả tử số lẫn mẫu số.
</details>

## 6. Tự kiểm tra kiểu phỏng vấn

Trả lời thành tiếng trước, rồi mới mở đáp án.

<details><summary>1. Vì sao không dùng accuracy?</summary>

Chỉ khoảng 10,7% ảnh có lỗi. Luôn đoán PASS đã được 89,4% trên val mà không bắt được lỗi nào.
</details>

<details><summary>2. AP khác ROC-AUC chỗ nào?</summary>

ROC-AUC là xác suất một ảnh lỗi có điểm cao hơn một ảnh tốt. AP nhìn vào precision, nên phản ánh rõ hơn việc báo nhầm khi ảnh
lỗi hiếm. Đoán bừa thì ROC-AUC khoảng 0,5, còn AP khoảng bằng tỉ lệ ảnh lỗi.
</details>

<details><summary>3. Vì sao resize giữ tỉ lệ rồi pad, không ép thành hình vuông?</summary>

Ảnh cao gần gấp 3 lần rộng. Ép vuông làm méo vết xước. Phần pad dùng màu median của ảnh, vì viền đen tạo ra một cạnh giả mà
model có thể học nhầm.
</details>

<details><summary>4. Vì sao không random crop?</summary>

Vết lỗi nhỏ có thể bị cắt mất, trong khi nhãn vẫn ghi là lỗi. Như vậy là dạy model bằng nhãn sai.
</details>

<details><summary>5. <code>pos_weight</code> làm gì?</summary>

Nhân phần loss của ảnh lỗi lên. Ở đây là 1.772 / 209 ≈ 8,48, chỉ tính từ tập train. Thường làm recall tăng nhưng có thể giảm
precision, và điểm số không còn đọc thẳng như xác suất được.
</details>

<details><summary>6. Vì sao dùng ResNet-18 mà không dùng model mới hơn?</summary>

ResNet-18 là mốc so sánh trong A14. Khi so cùng canvas, EfficientNetV2-S và hai cấu hình DINOv2 đều có recall thấp hơn ở
FPR ≤ 5%. Hoàng và Nghĩa giữ ResNet-18 ở 448×160 để chấm A5. [Báo cáo A14](milestones/m2-backbone-comparison.md)
</details>

<details><summary>7. Worker sập giữa chừng thì ảnh có mất không?</summary>

Không, nếu chỉ ack sau khi ghi DB. Hàng đợi có thể giao lại ảnh đó, nên `frame_id` phải là khóa duy nhất để không ghi trùng.
</details>

<details><summary>8. Hạn chế lớn nhất của dự án là gì?</summary>

Dữ liệu chỉ có một loại chi tiết và ít ảnh lỗi. Realtime là mô phỏng, không có camera thật. Không có nhãn loại lỗi, nên hệ
thống không nói được đó là lỗi gì hay do đâu.
</details>

<details><summary>9. Vì sao A2 và A3 gần bằng điểm mà lại chọn A2?</summary>

Chênh lệch AP là −0,004, khoảng tin cậy từ −0,040 đến +0,030, có chứa 0. Tức là chưa phân biệt được, nên chọn cách đơn giản hơn.
Không được nói augmentation vô ích, chỉ là chưa thấy nó giúp trên dữ liệu này.
</details>

<details><summary>10. Vì sao phải chạy 3 seed?</summary>

Mỗi lần train có may rủi. Ở seed 43, A3 hơn A2 (0,948 so với 0,936), nhưng ở seed 42 và 44 thì ngược lại. Chỉ chạy một seed là có thể
kết luận sai.
</details>

<details><summary>11. Model hay sai ở đâu, và sao biết không phải do vết sát mép?</summary>

Nó hay bỏ sót vết nhỏ hoặc mờ: 17/72 lượt, còn vết vừa to vừa rõ là 0/39. Vết sát mép thì phải đếm cả những ca model làm đúng: nó luôn
bắt được 10/13 vết.
</details>

<details><summary>12. Ảnh to hơn không giúp, vậy lần train đó có phí không?</summary>

Không. Quy tắc quyết định được ghi trước khi chạy, nên kết quả âm tính vẫn trả lời được câu hỏi. Nhưng learning rate giữ nguyên, chưa
chỉnh cho ảnh to, nên chưa thể loại hẳn hướng này.
</details>

<details><summary>13. Vì sao mask phải dùng nearest khi đổi cỡ?</summary>

Mask là đáp án 0 hoặc 1. Cách thu phóng thường trộn các điểm cạnh nhau nên ra số lẻ như 0,4, không rõ là lỗi hay không. Nearest lấy
nguyên giá trị của điểm gần nhất nên vẫn là 0 hoặc 1.
</details>

<details><summary>14. Vì sao không dùng pixel accuracy để chấm phân vùng?</summary>

Ở canvas 640×256, vùng lỗi chỉ chiếm 0,256% số điểm. Đoán "không có lỗi" ở mọi điểm vẫn đúng hơn 99,7% mà không tìm được vết nào. Đây
là cái bẫy của accuracy ở mục 2.1, nhưng nặng hơn. Vì vậy dùng Dice và IoU.
</details>

## 7. Tiến độ của mình

Chỉ đánh dấu khi đã review và **giảng lại được**. A1–A4 đã có code và kết quả. A14 đã chốt kết quả với Nghĩa, phần bàn giao
runner và backbone vào repo còn mở. A5 đã có kết quả test và bài kiểm tra tự động chặn lượt chấm thứ hai, sẵn sàng để review báo cáo.
A6 và A7 đã có code và test, chờ review.

- [ ] Đợt 0: T0.1 · T0.2
- [ ] Đợt 1: A1 · A2 · A3
- [ ] Đợt 2: A14 · A4 · A5 · A6 · A7
- [ ] Đợt 3: A8 · A9 · A10 · A11
- [ ] Đợt 4: A12 · A15 · A16 · A17
- [ ] Đợt 5: A18 · A19 · A20
- [ ] Đợt 6: A13 · J1 · J3
