# M3: baseline phân vùng lỗi B0–B2 (task A8)

02/01/2027. Người làm: Lê Minh Hoàng, có AI hỗ trợ. Chỉ dùng train và validation. Tập test không được đọc. Chờ Nghĩa review.

## 1. Tóm tắt

- **Chưa lượt nào đạt đủ ba mục tiêu** đã chốt ở [A7](m3-segmentation-evaluation.md).
- **B2 (U-Net với encoder ResNet-18) được chọn làm baseline cho A9.** Lượt B2 thấp nhất có Dice 0,506, vẫn cao hơn lượt B1 cao nhất
  (0,491).
- **Kiểu lỗi chính là khoanh thiếu.** Ở ngưỡng đã chọn, B2 chỉ khoanh được 42% số pixel lỗi, kể cả ở vết to.

## 2. Cấu hình

| mục | giá trị |
|---|---|
| dữ liệu | 1.981 ảnh để train, 350 ảnh validation (37 ảnh lỗi, 313 ảnh tốt) |
| canvas | 640×256, không augmentation |
| B0 | bản đồ tần suất pixel lỗi của tập train, dùng chung cho mọi ảnh |
| B1 | U-Net nhỏ, khởi tạo từ đầu |
| B2 | U-Net, encoder ResNet-18 pretrained ImageNet |
| loss | trung bình của BCE (mọi ảnh) và Dice loss (từng ảnh lỗi) |
| train | AdamW, lr 0,0003, batch 4, tối đa 20 epoch, dừng sau 5 epoch không cải thiện |
| chọn checkpoint | validation loss thấp nhất |
| chọn ngưỡng | [quy tắc A7](../experiment-plan.md#quy-ước-chấm-điểm-a7) |
| máy | GTX 1650 4 GB, khoảng 25 phút mỗi lượt |

B1 và B2 khác nhau cả kiến trúc encoder lẫn cách khởi tạo, nên không tách được phần đóng góp của riêng pretraining.

## 3. Kết quả trên validation

Bảng do `python scripts/compare_segmentation_runs.py` sinh ra từ `reports/experiments/segmentation/`.

| model | seed | ngưỡng (logit) | Dice gộp (≥ 0,60) | tìm thấy lỗi (≥ 34/37) | khoanh nhầm (≤ 15/313) | đạt |
|---|---:|---:|---:|---:|---:|---|
| B0 | 42 | 16,00 | 0,000 | 0/37 | 0/313 | không |
| B1 | 42 | 6,34 | 0,491 | 30/37 | 12/313 | không |
| B1 | 43 | 2,47 | 0,457 | 31/37 | 11/313 | không |
| B1 | 44 | 4,77 | 0,411 | 27/37 | 15/313 | không |
| B2 | 42 | 4,27 | 0,506 | 30/37 | 15/313 | không |
| B2 | 43 | 4,65 | 0,583 | 31/37 | 15/313 | không |
| B2 | 44 | 6,70 | 0,529 | 31/37 | 10/313 | không |

Trung bình ± độ lệch chuẩn qua 3 seed:

| chỉ số | B1 | B2 |
|---|---:|---:|
| Dice gộp | 0,453 ± 0,040 | 0,539 ± 0,039 |
| Dice trung bình từng ảnh lỗi | 0,483 ± 0,041 | 0,575 ± 0,026 |
| precision theo pixel | 0,714 ± 0,179 | 0,787 ± 0,152 |
| recall theo pixel | 0,347 ± 0,072 | 0,420 ± 0,060 |
| tìm thấy lỗi, IoU ≥ 0,1 | 0,793 ± 0,056 | 0,829 ± 0,016 |
| tìm thấy lỗi, IoU ≥ 0,3 | 0,613 ± 0,031 | 0,703 ± 0,027 |
| pixel ROC-AUC | 0,898 ± 0,020 | 0,811 ± 0,048 |

B2 không hơn ở mọi chỉ số: pixel ROC-AUC của B2 thấp hơn B1. Mức hơn về tỉ lệ tìm thấy (IoU ≥ 0,1) chỉ khoảng 1 ảnh, chưa đủ để
kết luận. Lý do chọn B2 là Dice.

## 4. Model sai ở đâu

B2, cộng 3 seed:

| cỡ vết | tìm thấy | Dice trung bình từng ảnh |
|---|---:|---:|
| nhỏ (dưới 1.500 px) | 50/63 (79%) | 0,581 |
| vừa (1.500–3.699 px) | 19/21 (90%) | 0,610 |
| to (từ 3.700 px) | 23/27 (85%) | 0,531 |

- **Vết nhỏ bị sót nhiều nhất về số lượng,** nhưng tỉ lệ tìm thấy không kém xa vết to. Mỗi seed chỉ có 7 ảnh vừa và 9 ảnh to, nên
  chênh lệch này chưa chắc chắn.
- **Vết to có Dice thấp nhất,** và chúng chi phối Dice gộp.

Chẩn đoán thêm trên 3 checkpoint B2, chạy bằng script tạm chưa đưa vào repo:

- Ảnh `10306` có vết to nhất validation (14.386 px) và bị sót ở cả 3 seed. Seed 43 chỉ khoanh 800 px.
- Khi bỏ giới hạn khoanh nhầm, Dice gộp cao nhất của 3 seed cũng chỉ 0,515–0,588. Vậy chỉ đổi ngưỡng thì không đạt 0,60.
- Hạ ngưỡng về logit 0 thì tìm thấy 34–37/37 ảnh lỗi, nhưng khoanh nhầm 60–72 ảnh tốt.

## 5. Kiểm chứng

- **Học thuộc tập rất nhỏ:** B1 đạt Dice 0,90–0,94 trên 4 ảnh lỗi của tập train sau 100 bước (mốc đặt trước là 0,90). Nó vẫn khoanh
  nhầm cả 2 ảnh tốt trong tập này, nên phép thử chỉ chứng minh model học được vùng lỗi.
- **Chấm lại:** nạp lại 3 checkpoint B2 cho đúng Dice đã ghi.
- **Test:** 153 test của repo qua, trong đó 5 test cho A8. Train bị ngắt rồi chạy tiếp cho kết quả giống hệt chạy liền mạch trên CPU.

## 6. Giới hạn

- **Nguồn code.** 7 lượt chạy từ commit tạm `a6a8a78` trên máy Hoàng, `git_dirty: false`. Mã commit này không có trên GitHub.
  Code train trong PR giống commit đó, chỉ thêm một test. Bản lưu commit và checkpoint nằm ở `runs/a8-local-a6a8a78/`, không đưa lên git.
- **Bảy lượt dùng cùng validation** để chọn checkpoint, chọn ngưỡng và báo cáo, nên các số ở đây có thể lạc quan hơn test.
- **Validation loss đôi lúc nhảy vọt** (B1 seed 42: 0,32 lên 4,02 ở epoch 20). Chưa tìm nguyên nhân.
- **App Modal** đã viết nhưng chưa chạy.

## 7. Bàn giao cho A9

1. **B3, đổi loss trên B2.** Ngoài ba mục tiêu, theo dõi recall theo pixel vì lỗi chính là khoanh thiếu.
2. **B4, đổi độ phân giải,** theo kế hoạch.
3. **Đề xuất thêm:** thử augmentation và train lâu hơn. Chưa có bằng chứng là sẽ giúp.

Mỗi lần đổi một biến, chạy đủ 3 seed. Chốt cấu hình và ngưỡng trên validation rồi mới chấm test một lần.

## 8. Chạy lại

```bash
python scripts/train_segmentation.py B1 --overfit --output runs/a8/overfit
python scripts/train_segmentation.py B2 --seed 43 --device cuda --output runs/a8/B2-seed43
python scripts/compare_segmentation_runs.py
```
