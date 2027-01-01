# A14 — Chọn backbone phân loại lỗi

31/12/2026 · Hoàng và Nghĩa đã thống nhất cấu hình cho A5.

Giữ ResNet-18 pretrained ImageNet ở canvas 448×160, batch train 16. Các ứng viên có recall thấp hơn ResNet-18 khi
so trên cùng canvas. Chênh lệch recall giữa hai canvas của ResNet-18 còn trong khoảng bất định.

## Cấu hình đã chốt cho A5

- **Checkpoint:** seed 43, epoch 12, tại `runs/a14-local/full/resnet160-seed43/best.pt`.
- **SHA-256 checkpoint:** `4e617b9098dec3f9d3d7be9279b7cb59159712518a74ea4a6c68ea369222bc42`.
- **Ngưỡng PASS/FAIL:** báo FAIL khi điểm sau sigmoid ≥ `0.00031015597051009536`, còn lại báo PASS.

Hoàng và Nghĩa chọn checkpoint theo recall tại FPR ≤ 5% trên validation. Với mỗi checkpoint, bảng lấy ngưỡng cao nhất trong
các ngưỡng đạt recall tối đa dưới giới hạn này để giảm số ảnh tốt bị báo nhầm. Các số đếm lấy từ `predictions_val.csv`.

| Checkpoint ResNet-18 448×160 | AP | Ảnh lỗi bắt được | Ảnh tốt báo nhầm | Recall |
|---|---:|---:|---:|---:|
| Seed 42 · epoch 11 | 0,952 | 34/37 | 11/313 | 0,919 |
| **Seed 43 · epoch 12** | 0,947 | **36/37** | 13/313 | **0,973** |
| Seed 44 · epoch 3 | 0,890 | 33/37 | 15/313 | 0,892 |

Trên seed 43, hai quy tắc chọn ngưỡng cho kết quả sau.

| Quy tắc | Ngưỡng | Ảnh lỗi bắt được | Ảnh tốt báo nhầm | F1 |
|---|---:|---:|---:|---:|
| **Tối đa recall tại FPR ≤ 5%** | `0.00031015597051009536` | **36/37** | 13/313 (4,15%) | 0,837 |
| Tối đa F1 | `0.0004784255870617926` | 35/37 | 6/313 (1,92%) | 0,897 |

Hai người thống nhất chấp nhận thêm 7 ca báo nhầm để bắt thêm 1 ảnh lỗi trên validation. Giữ nguyên checkpoint và ngưỡng
đã chọn cho lượt chấm test A5.

## Kết quả ma trận

Hoàn thành 15/15 lượt chính trên split đã đóng băng, với 1.981 ảnh fit và 350 ảnh validation (37 ảnh lỗi).
Batch 16 và AdamW. EfficientNet chạy FP32 sau khi AMP cho điểm không hữu hạn. Các cấu hình khác dùng AMP.
Mỗi lượt chạy tối đa 20 epoch, dừng sớm sau 5 epoch liên tiếp mà AP trên validation không cải thiện. Tập test dành cho A5.

| Cấu hình | Seed xong | AP | Recall@FPR≤5% | CPU p50/p95 (ms) | VRAM train đỉnh (GB) | Trọng số / giấy phép |
|---|---:|---:|---:|---:|---:|---|
| ResNet-18 · 448×160 | 3 | 0.930 ± 0.034 | 0.928 ± 0.041 | 34.7/39.0 | 0.49 | torchvision/resnet18 / BSD-3-Clause (torchvision) |
| EfficientNetV2-S · 448×160 | 3 | 0.797 ± 0.029 | 0.748 ± 0.068 | 84.4/93.8 | 0.85 | timm/efficientnetv2_rw_s.ra2_in1k / apache-2.0 |
| ResNet-18 · 448×168 | 3 | 0.921 ± 0.007 | 0.937 ± 0.016 | 36.3/37.8 | 0.50 | torchvision/resnet18 / BSD-3-Clause (torchvision) |
| DINOv2-Small đóng băng · 448×168 | 3 | 0.774 ± 0.003 | 0.694 ± 0.016 | 106.9/110.5 | 0.30 | facebook/dinov2-small / apache-2.0 |
| DINOv2-Small fine-tune · 448×168 | 3 | 0.606 ± 0.009 | 0.541 ± 0.000 | 105.0/114.2 | 0.63 | facebook/dinov2-small / apache-2.0 |

CPU batch 1, 8 luồng, 5 lượt làm nóng, 50 ảnh validation, tính cả đọc ảnh và tiền xử lý.
Số VRAM là bộ nhớ PyTorch cấp phát. Thời gian train từng seed có thể chênh do một số lượt chạy song song trên cùng GTX 1650.

**Chưa chạy DINOv3 ConvNeXt-Tiny.** Ứng viên này có trong [tài liệu chọn model](../model-selection.md) nhưng có giấy phép riêng và
phải xin quyền tải. Vì vậy A14 chưa cho biết nó tốt hơn hay kém hơn ResNet-18.

## Kết quả từng seed

| Cấu hình | Seed | Epoch chọn / đã chạy | AP | Recall tại FPR ≤ 5% | Thời gian train (phút) |
|---|---:|---:|---:|---:|---:|
| ResNet-18 · 448×160 | 42 | 11 / 16 | 0.952 | 0.919 | 23.1 |
| ResNet-18 · 448×160 | 43 | 12 / 17 | 0.947 | 0.973 | 40.8 |
| ResNet-18 · 448×160 | 44 | 3 / 8 | 0.890 | 0.892 | 21.0 |
| EfficientNetV2-S · 448×160 | 42 | 6 / 11 | 0.763 | 0.676 | 27.5 |
| EfficientNetV2-S · 448×160 | 43 | 4 / 9 | 0.816 | 0.811 | 20.6 |
| EfficientNetV2-S · 448×160 | 44 | 5 / 10 | 0.811 | 0.757 | 24.8 |
| ResNet-18 · 448×168 | 42 | 11 / 16 | 0.914 | 0.919 | 24.7 |
| ResNet-18 · 448×168 | 43 | 6 / 11 | 0.929 | 0.946 | 28.9 |
| ResNet-18 · 448×168 | 44 | 15 / 20 | 0.919 | 0.946 | 56.7 |
| DINOv2-Small đóng băng · 448×168 | 42 | 19 / 20 | 0.772 | 0.703 | 100.1 |
| DINOv2-Small đóng băng · 448×168 | 43 | 20 / 20 | 0.778 | 0.676 | 99.0 |
| DINOv2-Small đóng băng · 448×168 | 44 | 19 / 20 | 0.773 | 0.703 | 99.7 |
| DINOv2-Small fine-tune · 448×168 | 42 | 1 / 6 | 0.596 | 0.541 | 97.2 |
| DINOv2-Small fine-tune · 448×168 | 43 | 17 / 20 | 0.612 | 0.541 | 327.8 |
| DINOv2-Small fine-tune · 448×168 | 44 | 6 / 11 | 0.611 | 0.541 | 123.8 |

## Chênh lệch trên cùng mẫu

| So sánh | Seed chung | Δ AP (CI 95%) | Δ Recall tại FPR ≤ 5% (CI 95%) |
|---|---:|---:|---:|
| EfficientNetV2-S · 448×160 − ResNet-18 · 448×160 | 3 | -0.133 [-0.213, -0.059] | -0.180 [-0.297, -0.081] |
| DINOv2-Small đóng băng · 448×168 − ResNet-18 · 448×168 | 3 | -0.147 [-0.248, -0.060] | -0.243 [-0.369, -0.072] |
| DINOv2-Small fine-tune · 448×168 − ResNet-18 · 448×168 | 3 | -0.314 [-0.435, -0.207] | -0.396 [-0.532, -0.252] |
| DINOv2-Small fine-tune · 448×168 − DINOv2-Small đóng băng · 448×168 | 3 | -0.168 [-0.288, -0.054] | -0.153 [-0.324, -0.018] |
| ResNet-18 · 448×168 − ResNet-18 · 448×160 | 3 | -0.009 [-0.043, +0.020] | +0.009 [-0.054, +0.054] |

Khoảng tin cậy dùng 1.000 lượt bootstrap phân tầng theo nhãn và ghép cặp trên cùng ảnh,
giữ nguyên tập seed đã chạy. Khoảng này đo bất định do lấy mẫu ảnh.

## Vết nhỏ hoặc mờ bị bỏ sót

Dùng nhóm 24 vết nhỏ (≤ 642 px) hoặc mờ (tương phản < 1) đã xác định trong [phân tích lỗi A4](m2-error-analysis.md). Mỗi cấu hình được chấm
ở ngưỡng giữ FPR trên validation ≤ 5%, với ảnh trùng điểm được xử lý chung. Mỗi ảnh được chấm một lượt
cho mỗi seed. Đây là phân tích chẩn đoán trên cùng validation.

| Cấu hình | Bỏ sót / lượt chấm nhóm nhỏ hoặc mờ | Bỏ sót / lượt chấm nhóm còn lại |
|---|---:|---:|
| ResNet-18 · 448×160 | 8/72 | 0/39 |
| EfficientNetV2-S · 448×160 | 25/72 | 3/39 |
| ResNet-18 · 448×168 | 6/72 | 1/39 |
| DINOv2-Small đóng băng · 448×168 | 31/72 | 3/39 |
| DINOv2-Small fine-tune · 448×168 | 44/72 | 7/39 |

## Điểm cần cân nhắc khi chốt

- Chỉ số chính là recall tại FPR ≤ 5%. Với 313 ảnh tốt, giới hạn này cho phép tối đa 15 ảnh bị loại nhầm.
- So EfficientNet với ResNet-18 ở 448×160 và so DINOv2 với ResNet-18 ở 448×168.
- Mỗi thống kê lấy từ validation đã dùng để chọn checkpoint. Sau khi chốt backbone và ngưỡng, A5 mới chấm test.
- Kết quả khi fine-tune DINOv2 phản ánh cấu hình đã chạy, gồm learning rate 0,0003. Ma trận giữ chung ngân sách và chưa quét learning rate riêng.
- EfficientNet chạy FP32 với gradient checkpointing để tránh điểm không hữu hạn ở lượt AMP đầu tiên. Điều này cần tính đến khi so thời gian và VRAM train.
- Trọng số được ghim phiên bản. Bản ghi của từng lượt lưu config, phiên bản thư viện và mã nhận diện runner.

## Lượt thử và trạng thái

- ResNet-18 · 448×160: 3/3 lượt chính, lượt thử đạt.
- EfficientNetV2-S · 448×160: 3/3 lượt chính, lượt thử đạt.
- ResNet-18 · 448×168: 3/3 lượt chính, lượt thử đạt.
- DINOv2-Small đóng băng · 448×168: 3/3 lượt chính, lượt thử đạt.
- DINOv2-Small fine-tune · 448×168: 3/3 lượt chính, lượt thử đạt.

## Dữ liệu để review lại

- Kế hoạch so sánh và danh sách ứng viên nằm trong [tài liệu chọn model](../model-selection.md).
- [15 bản ghi A14](../../reports/experiments/a14-local/) là bản sao nguyên vẹn của `metrics.json` do các lượt train sinh ra.
  Tái tạo bảng AP, recall và các chỉ số validation tổng hợp bằng `python scripts/compare_runs.py --records reports/experiments/a14-local`.
  Cột F1 của lệnh dùng ngưỡng tối đa F1 của từng lượt. Bảng ngưỡng A5 ở đầu báo cáo lấy từ dự đoán của checkpoint đã chọn.
- Dự đoán từng ảnh, checkpoint, benchmark CPU và runner đầy đủ nằm cục bộ tại `runs/a14-local/`. Trường `git_commit` trong
  bản ghi ghi phiên bản repo tại lúc chạy. `runner_sha256` nhận diện bản runner cục bộ dùng cho từng lượt. Việc tái lập toàn bộ
  A14 từ checkout còn phụ thuộc phần tích hợp runner vào pipeline.
- **Không còn giữ đúng bản runner của 14/15 lượt.** Runner được sửa trong lúc chạy ma trận: 3 lượt ghi hash `a1837533…`, 11 lượt ghi
  `fa5a594b…` (gồm checkpoint đã chốt), 1 lượt ghi `42d197e8…`. Chỉ bản cuối còn trên máy. Cấu hình từng lượt vẫn có trong bản ghi,
  nhưng không thể chứng minh train lại sẽ chạy đúng code cũ.
- Bản ghi seed 42 của EfficientNetV2-S và hai cấu hình ResNet-18 lấy từ lần chạy thứ hai. Lần đầu của cả ba dừng giữa chừng và không
  có `metrics.json`, nên không có kết quả nào bị bỏ đi để chọn số đẹp hơn.
- Revision của EfficientNetV2-S là `ee38fe1c4e8ca084db9b6ec22c3d6a7d02990704`. Revision của DINOv2-Small là
  `ed25f3a31f01632728cabb09d1542f84ab7b0056`. ResNet-18 dùng torchvision ImageNet V1.

## Trạng thái bàn giao

- Ma trận 15 lượt và quyết định A14 đã hoàn tất. Runner A14, `timm` và các backbone thử nghiệm đang được dùng cục bộ trong
  `runs/a14-local/`. Phần tích hợp vào pipeline của repo còn mở theo [kế hoạch nhóm](../team-plan.md).
- A5 đọc checkpoint, ngưỡng và hash đã đóng băng từ [cấu hình đánh giá](../../configs/a5_evaluation.yaml).

## Chạy thử A5 trên validation

Lượt chấm chính thức đã hoàn tất. Xem [kết quả A5](m2-test-evaluation.md) trước khi dùng chế độ test.

Chạy từ thư mục gốc repo với môi trường Python đã kích hoạt.

```bash
python scripts/evaluate_classifier.py --split val --run-dir runs/a5/val-review-nghia
```

Chọn một thư mục đầu ra mới cho mỗi lượt thử. Script chạy ResNet-18 trên CPU, đối chiếu từng quyết định PASS/FAIL với dự
đoán validation đã lưu ở A14, rồi ghi `predictions_val.csv`, `metrics.json` và `report.md`.

Khi chấm test, script đối chiếu lại validation, ghi trạng thái `started` vào `runs/a5/ledger/resnet18.jsonl`, rồi mới đọc ảnh
test. Một lượt đã ghi `started` sẽ chặn lượt test kế tiếp, kể cả khi bị gián đoạn. Nhật ký chỉ nằm trên máy đã chấm, nên script
còn từ chối khi thấy bản ghi kết quả đã commit. Nhờ vậy bản clone trên máy khác cũng bị chặn. Nếu file `predictions_test.csv` đã được ghi đủ, dùng điểm đã lưu để khôi
phục báo cáo. Bảng A5 trình bày riêng metric ở ngưỡng đã chốt và recall tại FPR cố định.
