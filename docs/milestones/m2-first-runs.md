# M2: kết quả train A0–A4

30/12/2026. Người chạy: Lê Minh Hoàng, có Claude hỗ trợ. **Chỉ là kết quả validation.** Tập test chưa được dùng.

## 1. Tóm tắt

- **Đề xuất chọn A2** (ResNet-18 học sẵn từ ImageNet, không augmentation): AP 0,924 ± 0,010 qua 3 seed.
- **Augmentation (A3) chưa cho thấy lợi ích:** AP 0,921 ± 0,024, chưa phân biệt được với A2. Theo quy tắc của dự án thì chọn
  cách đơn giản hơn.
- **Transfer learning rất cần thiết:** CNN nhỏ train từ đầu chỉ đạt AP 0,402.
- **Nhiều khả năng chưa đạt mục tiêu.** Đặc tả đòi F1 và recall tại FPR ≤ 5% đều ≥ 0,95 trên test. Trên validation, A2 mới được
  0,879 và 0,919.

## 2. Kết quả

Bảng do `python scripts/compare_runs.py` sinh ra từ `reports/experiments/`. Lệnh này giờ in thêm dòng `A2-resnet18-canvas640`, thuộc
[phân tích lỗi](m2-error-analysis.md):

| experiment | seeds | AP | ROC-AUC | Recall@FPR≤1% | Recall@FPR≤5% | F1 |
|---|---|---|---|---|---|---|
| A0-majority-baseline | 1 | 0.106 | 0.500 | 0.000 | 0.000 | 0.000 |
| A1-smallcnn-scratch | 1 | 0.402 | 0.741 | 0.216 | 0.324 | 0.414 |
| A1w-smallcnn-weighted | 1 | 0.454 | 0.757 | 0.297 | 0.324 | 0.440 |
| A2-resnet18-pretrained | 3 | 0.924 ± 0.010 | 0.968 ± 0.020 | 0.829 ± 0.041 | 0.919 ± 0.027 | 0.879 ± 0.023 |
| A3-resnet18-augmented | 3 | 0.921 ± 0.024 | 0.983 ± 0.009 | 0.775 ± 0.016 | 0.901 ± 0.041 | 0.870 ± 0.009 |
| A4-resnet18-weighted | 1 | 0.905 | 0.983 | 0.784 | 0.919 | 0.880 |

Validation có 350 ảnh, 37 ảnh lỗi. F1 tính tại ngưỡng tốt nhất trên chính validation. Dấu ± là độ lệch chuẩn giữa các seed.
A2 và A3 được chạy thêm seed 43, 44 vì có AP cao nhất ở seed 42.

### Từng seed

| | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| AP của A2 | 0,918 | 0,936 | 0,919 |
| AP của A3 | 0,911 | 0,948 | 0,903 |

Nếu chỉ chạy seed 43 thì đã kết luận ngược lại là A3 tốt hơn.

### So theo cặp

Hiệu AP trên cùng 1.000 lần lấy mẫu lại (seed 42). Khoảng chứa 0 nghĩa là chưa phân biệt được. Bảng này tính bằng lệnh rời,
chưa có script trong repo.

| so sánh | số seed | hiệu AP | CI 95% | kết luận |
|---|---|---|---|---|
| A3 − A2 | 3 | −0,004 | −0,040 đến +0,030 | chưa phân biệt được |
| A4 − A2 | 1 | −0,014 | −0,069 đến +0,037 | chưa phân biệt được |
| A1 − A2 | 1 | −0,516 | −0,657 đến −0,381 | ImageNet giúp rất nhiều |
| A1w − A1 | 1 | +0,052 | +0,017 đến +0,089 | trọng số lớp có vẻ giúp CNN nhỏ, cần thêm seed |

Các khoảng này chỉ tính nhiễu do chọn mẫu, chưa tính đủ nhiễu do seed, nên thực tế còn rộng hơn.

## 3. Đọc learning curve (seed 42)

- **A2 overfit nhanh:** từ epoch 4, train loss dưới 0,02 còn AP trên val dao động 0,84–0,92.
- **A3 ổn định hơn ở cuối:** 5 epoch cuối nằm trong 0,90–0,91, nhưng điểm cao nhất không hơn A2.
- **A4 nhảy mạnh:** AP từ 0,539 ở epoch 5 lên 0,905 ở epoch 6.
- **A1w có thể chưa train đủ:** tốt nhất ở epoch 19/20.

## 4. Những ảnh lỗi bị bỏ lọt

Đếm qua 6 lần chạy của A2 và A3, mỗi lần tại ngưỡng F1 tốt nhất của nó:

| ảnh | bị bỏ lọt | quan sát bằng mắt |
|---|---|---|
| 11417 | 6/6 | vết lỗi sát góc trên |
| 10900 | 5/6 | vết lỗi sát mép trên |
| 12245 | 5/6 | vết lỗi sát góc dưới |
| 12041 | 4/6 | chưa xem |
| 10045 | 3/6 | vết lỗi chỉ 23 px |
| 10403 | 3/6 | vết mảnh, lẫn vào nền |

**Giả thuyết cho task A4:** model yếu với vết lỗi sát mép ảnh. Mới dựa trên 3 ảnh nên chưa phải kết luận. Cần đếm xem có bao
nhiêu ảnh lỗi sát mép mà model vẫn bắt được.

Ở seed 42, A2 loại nhầm 3 ảnh tốt: 10820 và 11756 có đốm sáng giống vết xước, 11294 có mảng sáng tối tương phản mạnh.

## 5. Cách chạy

- Máy cá nhân, GTX 1650 4 GB, torch 2.5.1. **Không dùng Modal**, nên phần Modal của task A2 vẫn chưa được kiểm chứng.
- Mọi run có `git_dirty: false`. Seed 42 chạy ở commit `c3837c1`, seed 43 và 44 ở `949bf57`. Giữa hai commit, code train chỉ đổi
  cách ghi `predictions_val.csv`.
- `num_workers` là 0 hoặc 2 tùy RAM trống, thay cho 8 trong config. Giá trị thật nằm trong từng file kết quả.
- A2 seed 43 phải chạy lại từ đầu vì lần đầu máy khởi động lại giữa chừng.

| seed 42 | A1 | A1w | A2 | A3 | A4 |
|---|---|---|---|---|---|
| epoch chạy / tốt nhất | 18 / 13 | 20 / 19 | 10 / 5 | 20 / 16 | 11 / 6 |
| thời gian (phút) | 29 | 32 | 14 | 23 | 12 |
| GPU đỉnh (GB) | 1,56 | 1,56 | 0,78 | 0,78 | 0,78 |

```bash
python scripts/train_classifier.py --config configs/classification/a2_resnet18.yaml \
    --set seed=43 --set data.num_workers=2 --run-dir runs/exp-a2-resnet18-seed43
```

## 6. Lưu ý khi dùng kết quả

- **Điểm validation thường đẹp hơn thực tế**, vì đã dùng nó để chọn epoch và ngưỡng.
- **Không đọc điểm số như xác suất:** ngưỡng tốt nhất của A2 chỉ từ 0,001 đến 0,009, và đổi theo seed.
- **Không so thẳng với bài báo** (AP 73,3% khi chỉ dùng nhãn mức ảnh): đó là điểm trên test, còn đây là validation.
- **`predictions_val.csv` của các run seed 42 bị làm tròn 6 chữ số.** Tính lại AP của A4 từ file đó chỉ được 0,879 thay vì 0,905.
  `metrics.json` không bị ảnh hưởng. Code đã sửa; khi phân tích A4 thì tính lại điểm từ `best.pt`.

## 7. Việc tiếp theo

1. **Cần Nghĩa thống nhất:** chọn A2 làm mốc chính, và task A2 chạy trên máy cá nhân có được tính là xong không?
2. **T0.1:** chốt `InspectionResult`, làm chung.
3. **Task A14:** thử backbone khác, vì mốc hiện tại nhiều khả năng chưa đạt mục tiêu.
4. **Task A4:** đã làm, xem [`m2-error-analysis.md`](m2-error-analysis.md). Giả thuyết vết lỗi sát mép ở mục 4 không đứng vững.
5. Chưa chấm test cho tới khi chốt model và ngưỡng.
