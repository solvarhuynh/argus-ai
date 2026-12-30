# Sổ kinh nghiệm: Thành viên A

Hoàng ghi, Nghĩa học ké. Kế hoạch chính thức nằm ở [team-plan.md](team-plan.md). File này để hiểu **vì sao** làm vậy,
đã vấp ở đâu, và ôn phỏng vấn.

**Cách dùng:** trước khi làm task thì đọc mục 3 của task đó. Làm xong thì ghi một mục vào phần 5 và thử trả lời phần 6
mà không nhìn đáp án.

## Đang ở đâu (30/12/2026)

| việc | tình trạng |
|---|---|
| A1, A2, A3, A4 | code và kết quả đã xong, **chờ Nghĩa review và mình giảng lại** |
| T0.1 `InspectionResult` | chưa làm, cần xong trước A12 và A15 |
| T0.2 thiết lập chung | có mẫu PR và CI; chưa khóa `main`, chưa đặt ngân sách Modal |
| tiếp theo | A14: so ResNet-18 với model khác |

**Model tốt nhất hiện tại: thí nghiệm A2** (ResNet-18 học sẵn, ảnh 448×160). Trên val, trung bình 3 seed:

| | A2 đạt | mục tiêu (tính trên test) |
|---|---|---|
| AP | 0,924 | không đặt |
| F1 | 0,879 | 0,95 |
| recall khi loại nhầm tối đa 5% hàng tốt | 0,919 (khoảng 34/37 ảnh lỗi) | 0,95 |

Điểm yếu: hay bỏ sót vết quá nhỏ hoặc quá mờ. Tập test chưa được mở.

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

## 2. Sáu ý phải nắm chắc

### 2.1 Accuracy đánh lừa mình
Mốc sàn A0 luôn đoán PASS. Trên val nó đúng 313/350 = **89,4%**, nhưng bỏ sót cả 37 ảnh lỗi. Khi một lớp quá ít, phải nhìn
recall, precision và AP.

### 2.2 Hai kiểu sai có giá khác nhau
- **False negative:** hàng lỗi được cho qua. Thường đắt hơn vì tới tay khách.
- **False positive:** hàng tốt bị loại. Tốn công kiểm tra lại.

Hạ ngưỡng thì bắt được nhiều lỗi hơn nhưng loại nhầm nhiều hơn. Không có ngưỡng "đúng", chỉ có ngưỡng hợp với chi phí.

### 2.3 Ví dụ tính tay
8 ảnh, xếp theo điểm giảm dần. L là lỗi, T là tốt:

| điểm | 0,9 | 0,8 | 0,7 | 0,6 | 0,5 | 0,4 | 0,3 | 0,2 |
|---|---|---|---|---|---|---|---|---|
| thật | L | T | L | T | T | L | T | T |

- **Ngưỡng 0,7:** đoán FAIL 3 ảnh đầu. TP = 2, FP = 1, FN = 1. Precision = 2/3, recall = 2/3, FPR = 1/5 = 20%.
- **AP:** lấy precision tại mỗi ảnh lỗi rồi chia trung bình: (1/1 + 2/3 + 3/6) / 3 = **0,722**.
- **ROC-AUC:** trong 3 × 5 = 15 cặp (lỗi, tốt), có 5 + 4 + 2 = 11 cặp ảnh lỗi điểm cao hơn: 11/15 = **0,733**.
- **Recall tại FPR ≤ 20%:** được sai tối đa 1 ảnh tốt, nên hạ ngưỡng được tới 0,7. Recall = **2/3**.

(Cách tính AP này đúng khi không có điểm trùng nhau.)

### 2.4 Recall, precision, F1: nhìn xem chia cho số nào
Có 20 sản phẩm lỗi. Máy báo FAIL 10 cái, trong đó 9 cái lỗi thật.

| điểm | chia cho | tính | thấp nghĩa là |
|---|---|---|---|
| recall | số hàng lỗi **thật** | 9/20 = 45% | bỏ sót nhiều |
| precision | số lần máy **báo** lỗi | 9/10 = 90% | báo nhầm nhiều |
| F1 | gộp hai điểm trên | 2 × 0,45 × 0,9 / (0,45 + 0,9) = 60% | ít nhất một điểm bị thấp |

Máy này **bỏ sót nhiều** (11 cái), chỉ báo nhầm 1 cái. Mình từng trả lời ngược câu này.

### 2.5 Không được nhìn test
Chỉnh model theo điểm test thì điểm đó không còn cho biết model chạy ra sao với ảnh mới. Vì vậy ngưỡng và cấu hình chọn trên
val, còn test chỉ mở lúc cuối.

### 2.6 Val nhỏ nên điểm rất nhiễu
Val có 37 ảnh lỗi, nên đúng thêm **một ảnh** là recall nhảy khoảng 2,7 điểm phần trăm. Model hơn nhau 2 điểm chưa nói lên gì.
Vì vậy phải chạy nhiều seed và báo khoảng tin cậy.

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

**A2. Lần train đầu tiên.** Mục tiêu là chứng minh đường chạy thông, chưa phải điểm cao.
- Chạy thử 1 epoch với 64 ảnh trước, rồi mới chạy đủ.
- Đọc biểu đồ: train loss giảm mà val loss tăng thì nghi overfit. Cả hai không giảm thì nghi learning rate hoặc nhãn.
- Commit trước khi chạy. Run có `git_dirty: true` không được tính là kết quả chính thức.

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

## 5. Nhật ký kinh nghiệm

Mỗi mục nên ngắn: gặp gì, vì sao, rút ra gì. Ghi cả lần thất bại.

### 2026-12-29: train xong mới báo lỗi
- **Gặp gì:** bản code cũ, dùng ngưỡng `fixed` với model thật thì tới bước chấm điểm cuối mới lỗi, không có `metrics.json`.
  Phát hiện khi đọc code, chưa ai mất kết quả thật.
- **Vì sao:** hàm chấm điểm không được truyền giá trị ngưỡng, và config không kiểm tra trước.
- **Rút ra:** kiểm tra config **trước** khi train. Lỗi sau một giờ GPU đắt hơn nhiều so với lỗi ở giây đầu tiên. Đã sửa.

### 2026-12-29: gõ sai mà không ai báo
- **Gặp gì:** gõ sai `checkpoint_metric` thì code cũ âm thầm chuyển sang dùng val loss.
- **Vì sao:** code viết kiểu "nếu là AP thì..., còn lại thì...".
- **Rút ra:** giá trị lạ phải báo lỗi, đừng để rơi vào nhánh `else`. Đã sửa.

### 2026-12-29: chạy trong container thì mất git commit
- **Gặp gì:** đọc code thấy khi chạy trên Modal, commit sẽ là `null`.
- **Vì sao:** container chỉ chép code, không có thư mục `.git`.
- **Rút ra:** lấy commit ở máy mình rồi gửi kèm vào container. Đã sửa.

### 2026-12-29: máy của Hoàng
- RAM khoảng 6,7 GB, thường chỉ trống khoảng 1 GB. GPU GTX 1650 4 GB, PyTorch nhận được.
- **Cần nhớ:** config A2 dùng 8 worker, máy này dùng `--set data.num_workers=2`. Đã train A1–A4 với AMP, không gặp NaN.

### 2026-12-30: file kết quả làm tròn điểm
- **Gặp gì:** tính lại AP của thí nghiệm A4 từ `predictions_val.csv` chỉ được 0,879, trong khi `metrics.json` ghi 0,905.
- **Vì sao:** file CSV làm tròn điểm còn 6 chữ số, nhiều ảnh thành trùng điểm nên thứ hạng thay đổi.
- **Rút ra:** hai nơi ghi cùng một số mà lệch nhau thì phải tìm nguyên nhân trước khi viết kết luận. Đã sửa.

### 2026-12-30: mất một lần train giữa chừng
- **Gặp gì:** máy khởi động lại khi A2 seed 43 đã tới epoch 15, phải train lại từ đầu. Nhiều khả năng do hết pin.
- **Vì sao:** bắt đầu train khi máy đang dùng pin, và code chưa có cách chạy tiếp từ checkpoint.
- **Rút ra:** cắm sạc trước khi train. Chạy nhiều lần thì viết script biết bỏ qua lần đã xong.

### 2026-12-30: hai giả thuyết nghe hợp lý đều không đứng vững
- **Gặp gì:** thấy 3 ảnh bị sót có vết sát mép, nên nghĩ model yếu ở mép ảnh. Đếm đủ thì model luôn bắt được 10/13 vết chạm mép. Sau
  đó nghĩ ảnh to hơn sẽ cứu vết nhỏ, train 3 seed thì AP không tăng (0,907 so với 0,924).
- **Vì sao:** ban đầu chỉ nhìn những ca sai, không nhìn những ca giống vậy mà model làm đúng.
- **Rút ra:** luôn đếm cả ca đúng. Ghi quy tắc quyết định trước khi train, để không chọn kết quả theo ý mình.

### Mẫu để chép
```markdown
### <ngày>: <một câu tóm tắt>
- **Gặp gì:**
- **Vì sao:**
- **Rút ra:**
- **Chưa hiểu:**
```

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

Đây là mốc so sánh, không phải lựa chọn cuối. Nó nhỏ, nhanh, hợp với 209 ảnh lỗi. Task A14 sẽ so với model mới trên cùng dữ
liệu, rồi mới quyết định.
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

## 7. Tiến độ của mình

Chỉ đánh dấu khi đã review và **giảng lại được**. A1–A4 đã có code và kết quả, đang chờ hai bước này.

- [ ] Đợt 0: T0.1 · T0.2
- [ ] Đợt 1: A1 · A2 · A3
- [ ] Đợt 2: A14 · A4 · A5 · A6 · A7
- [ ] Đợt 3: A8 · A9 · A10 · A11
- [ ] Đợt 4: A12 · A15 · A16 · A17
- [ ] Đợt 5: A18 · A19 · A20
- [ ] Đợt 6: A13 · J1 · J3
