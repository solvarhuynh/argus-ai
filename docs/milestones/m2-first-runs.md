# M2: lần train đầu tiên, A0–A4

Đêm 29–30/12/2026. Người chạy: Lê Minh Hoàng, có Claude hỗ trợ. **Chỉ là kết quả validation với một seed.** Tập test chưa được dùng.

## 1. Tóm tắt

- **ResNet-18 đã học sẵn từ ImageNet là đủ mạnh để làm mốc chính:** AP 0,918, bắt được 32/37 ảnh lỗi, loại nhầm 3/313 ảnh tốt.
- **Transfer learning rất cần thiết:** CNN nhỏ train từ đầu chỉ đạt AP 0,402.
- **Chưa phân biệt được A2, A3, A4.** Phải chạy thêm seed trước khi chọn.

## 2. Kết quả

Bảng do `python scripts/compare_runs.py` sinh ra từ `reports/experiments/`:

| experiment | seeds | AP | ROC-AUC | Recall@FPR≤1% | Recall@FPR≤5% | F1 |
|---|---|---|---|---|---|---|
| A0-majority-baseline | 1 | 0.106 | 0.500 | 0.000 | 0.000 | 0.000 |
| A1-smallcnn-scratch | 1 | 0.402 | 0.741 | 0.216 | 0.324 | 0.414 |
| A1w-smallcnn-weighted | 1 | 0.454 | 0.757 | 0.297 | 0.324 | 0.440 |
| A2-resnet18-pretrained | 1 | 0.918 | 0.967 | 0.865 | 0.919 | 0.889 |
| A3-resnet18-augmented | 1 | 0.911 | 0.977 | 0.784 | 0.865 | 0.866 |
| A4-resnet18-weighted | 1 | 0.905 | 0.983 | 0.784 | 0.919 | 0.880 |

Validation có 350 ảnh, 37 ảnh lỗi. F1 tính tại ngưỡng tốt nhất trên chính validation. Khoảng tin cậy 95% của AP:

| | A1 | A1w | A2 | A3 | A4 |
|---|---|---|---|---|---|
| AP | 0,248–0,557 | 0,293–0,606 | 0,843–0,980 | 0,830–0,972 | 0,814–0,970 |

### So theo cặp

Hiệu AP trên cùng 1.000 lần lấy mẫu lại (seed 42). Khoảng chứa 0 nghĩa là chưa phân biệt được. Bảng này tính một lần bằng lệnh
rời, chưa có script trong repo. Điểm của A2, A3, A4 được tính lại từ checkpoint.

| so sánh | hiệu AP | CI 95% | kết luận |
|---|---|---|---|
| A1 − A2 | −0,516 | −0,657 đến −0,381 | ImageNet giúp rất nhiều |
| A1w − A1 | +0,052 | +0,017 đến +0,089 | trọng số lớp có vẻ giúp CNN nhỏ, cần thêm seed |
| A3 − A2 | −0,007 | −0,063 đến +0,047 | chưa phân biệt được |
| A4 − A2 | −0,014 | −0,069 đến +0,037 | chưa phân biệt được |

Các khoảng này chỉ tính nhiễu do chọn mẫu, **chưa tính nhiễu do seed**, nên thực tế còn rộng hơn.

## 3. Đọc learning curve

- **A2 overfit nhanh:** từ epoch 4, train loss dưới 0,02 còn AP trên val dao động 0,84–0,92. Tốt nhất ở epoch 5, dừng ở epoch 10.
- **A3 ổn định hơn ở cuối:** 5 epoch cuối nằm trong 0,90–0,91, nhưng điểm cao nhất không hơn A2.
- **A4 nhảy mạnh:** AP từ 0,539 ở epoch 5 lên 0,905 ở epoch 6.
- **A1w có thể chưa train đủ:** tốt nhất ở epoch 19/20.

## 4. Những ảnh đoán sai

Xem bằng mắt 8 ảnh sai của A2. Số ảnh quá ít để kết luận, phần phân tích đầy đủ thuộc task A4.

| | ảnh | quan sát |
|---|---|---|
| Bỏ lọt | 10900, 11417, 12245 | vết lỗi nằm sát mép ảnh |
| Bỏ lọt | 10045 | vết lỗi chỉ 23 px |
| Bỏ lọt | 10403 | vết mảnh, lẫn vào nền |
| Loại nhầm | 10820, 11756 | có đốm sáng giống vết xước |
| Loại nhầm | 11294 | mảng sáng tối tương phản mạnh |

Cả A2, A3 và A4 đều bỏ lọt **10045, 10900, 11417**.

## 5. Cách chạy

- Máy cá nhân, GTX 1650 4 GB, torch 2.5.1. **Không dùng Modal**, nên phần Modal của task A2 vẫn chưa được kiểm chứng.
- Mọi run có `git_dirty: false`, commit `c3837c1`, seed 42.
- `num_workers` là 0 ở A0 và A2, là 2 ở các run khác, thay cho 8 trong config, vì máy ít RAM.

| | A1 | A1w | A2 | A3 | A4 |
|---|---|---|---|---|---|
| epoch chạy / tốt nhất | 18 / 13 | 20 / 19 | 10 / 5 | 20 / 16 | 11 / 6 |
| thời gian (phút) | 29 | 32 | 14 | 23 | 12 |
| GPU đỉnh (GB) | 1,56 | 1,56 | 0,78 | 0,78 | 0,78 |

```bash
python scripts/train_classifier.py --config configs/classification/a2_resnet18.yaml \
    --set data.num_workers=2 --run-dir runs/exp-a2-resnet18-seed42
```

## 6. Lưu ý khi dùng kết quả

- **Điểm validation thường đẹp hơn thực tế**, vì đã dùng nó để chọn epoch và ngưỡng.
- **Không đọc điểm số như xác suất:** ngưỡng tốt nhất của A2 chỉ là 0,006.
- **Không so thẳng với bài báo** (AP 73,3% khi chỉ dùng nhãn mức ảnh): đó là điểm trên test, còn đây là validation.
- **File `predictions_val.csv` của các run này bị làm tròn 6 chữ số.** Tính lại AP của A4 từ file đó chỉ được 0,879 thay vì 0,905.
  `metrics.json` không bị ảnh hưởng. Code đã sửa; khi phân tích các run này thì tính lại điểm từ `best.pt`.

## 7. Việc tiếp theo

1. **A3 chưa xong:** cần 3 seed cho hai cấu hình tốt nhất. Đề xuất A2 và A3. Khoảng 1–1,5 giờ trên máy này.
2. **T0.1:** chốt `InspectionResult`, làm chung.
3. **Cần thống nhất:** A2 chạy trên máy cá nhân có được tính là xong không, hay tách phần thử Modal thành task riêng?
4. **Task A4:** phân tích lỗi đầy đủ, chú ý vết lỗi sát mép và vết rất nhỏ.
