# M3: dữ liệu ảnh và mask cho phân vùng (task A6)

01/01/2027. Người làm: Lê Minh Hoàng, có Claude hỗ trợ. Chỉ dùng train và validation. Tập test không được đọc. Chờ Nghĩa review.

## 1. Tóm tắt

- **Dữ liệu đã sẵn sàng để train model khoanh vùng lỗi.** Mỗi mẫu gồm một ảnh và một mask khớp nhau từng điểm ảnh.
- **Không mất vết lỗi nào khi đổi cỡ.** Canvas 640×256 giữ đủ 275/275 vùng lỗi, vết nhỏ nhất còn nguyên 23 px.
- **Augmentation tắt mặc định.** Xoay ±3° có thể cắt bớt vết sát mép, ca nặng nhất chỉ còn 17,2% diện tích.
- **Phần phân loại không bị ảnh hưởng.** Model đã chốt ở A5 vẫn cho đúng 350/350 quyết định cũ trên validation.

## 2. Đã làm gì

| file | vai trò |
|---|---|
| `src/indvis/vision/segmentation_data.py` | `PairTransform` biến đổi ảnh và mask cùng lúc, `SegmentationDataset` trả về từng cặp |
| `src/indvis/data/manifest.py` | đọc thêm `mask_path`, không đổi file manifest |
| `scripts/check_segmentation_data.py` | kiểm tra toàn bộ train và validation, xuất số liệu và ảnh đối chiếu |
| `tests/test_segmentation_data.py` | 15 test trên dữ liệu tổng hợp |

Dataset trả ảnh `(3, 640, 256)` và mask `(1, 640, 256)` chỉ chứa 0 hoặc 1. Quy tắc xử lý chi tiết nằm ở
[kế hoạch thực nghiệm](../experiment-plan.md#2-task-b--phân-vùng-lỗi-định-vị).

Dataset từ chối đọc khi: ID thuộc tập test, mask bị thiếu, mask khác cỡ với ảnh, hoặc nhãn không khớp mask.

## 3. Kết quả trên dữ liệu thật

```bash
python scripts/check_segmentation_data.py
```

Lệnh cần dataset, không cần GPU, mất khoảng 30 giây trên máy của Hoàng.

| chỉ số, 2.331 ảnh train + validation | kết quả |
|---|---:|
| ảnh có lỗi | 246 |
| vùng lỗi bị mất ở 640×256 | 0/275 |
| vết nhỏ nhất: ảnh gốc / 640×256 / 448×160 | 23 / 23 / 12 px |
| tỉ lệ pixel lỗi: ảnh gốc / 640×256 | 0,284% / 0,256% |
| mask biến mất khi xoay −3° hoặc +3° | 0/246 |
| diện tích còn lại thấp nhất khi xoay | 17,2% |

**Vì sao chọn 640×256:** gần cỡ ảnh gốc (median 229×637, rộng × cao) và chia hết cho 32, tiện cho U-Net dùng encoder ResNet-18.
Canvas là tham số, A8 vẫn đổi được.

## 4. Kiểm chứng

- **Test:** 112/112 test của repo qua, trong đó 15 test mới. `ruff check .` sạch.
- **Cố tình làm sai 8 chỗ trên một bản sao code,** test bắt được cả 8: không lật mask, không xoay mask, xoay mask ngược chiều, kéo
  giãn mask, sai ngưỡng ở giá trị 127, bỏ chặn tập test, bỏ kiểm tra cỡ, bỏ kiểm tra nhãn.
- **Xem bằng mắt:** 4 ảnh có vết nhỏ hoặc sát mép, trước và sau khi lật, xoay. Viền mask nằm đúng vết lỗi. Ảnh nằm ở
  `runs/a6/overlay.png`, không commit vì chứa ảnh gốc.

## 5. Giới hạn

- **Chưa có model phân vùng,** nên chưa biết 640×256 có tốt hơn cỡ khác hay không.
- **Chưa đo bộ nhớ GPU** cho U-Net ở 640×256 trên GTX 1650 4 GB.
- **Vùng lỗi rất hiếm,** chỉ 0,256% số pixel. Model đoán "không có lỗi" ở mọi điểm vẫn đúng hơn 99,7%, nên không được dùng pixel
  accuracy.
- **Mask do người vẽ,** thường rộng hơn vết lỗi một chút. Điểm Dice và IoU sau này phụ thuộc vào cách vẽ đó.

## 6. Việc tiếp theo

1. **A7:** viết Dice, IoU và chấm trên cỡ ảnh gốc, tức là phải bỏ phần viền đã thêm.
2. **A8:** chạy thử U-Net để đo bộ nhớ GPU, rồi mới train đủ. Quyết định có lấy mẫu ảnh lỗi nhiều hơn hay không.
