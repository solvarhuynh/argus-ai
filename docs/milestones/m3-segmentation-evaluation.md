# M3 — Bộ đánh giá phân vùng lỗi (A7)

Ngày 02/01/2027 · Lê Minh Hoàng · Sẵn sàng để Nghĩa review sau khi A6 vào `main`.

## 1. Phạm vi

A7 chấm mask dự đoán ở kích thước ảnh gốc sau khi bỏ phần đệm và khôi phục kích thước từ A6. Bộ chấm tính Dice và IoU gộp,
Dice trung bình theo ảnh lỗi, pixel ROC-AUC và tỷ lệ tìm thấy lỗi ở IoU vùng ≥ 0,1 và ≥ 0,3. Ảnh tốt bị khoanh nhầm
làm giảm Dice gộp và được đếm riêng. Ảnh lỗi có mask dự đoán rỗng được tính Dice bằng 0.

| Tiêu chí | Mức đạt | Quy đổi trên 350 ảnh validation |
|---|---:|---:|
| Dice gộp | ≥ 0,60 | Tính trên toàn bộ pixel ở kích thước ảnh gốc |
| Ảnh lỗi được tìm thấy ở IoU vùng ≥ 0,1 | ≥ 90% | Ít nhất 34/37 ảnh lỗi |
| Ảnh tốt bị khoanh nhầm từ một pixel | ≤ 5% | Nhiều nhất 15/313 ảnh tốt |

## 2. Chọn và kiểm tra ngưỡng

Trên validation, chọn Dice gộp cao nhất trong các ngưỡng đạt hai điều kiện về tỷ lệ ảnh. Nếu không có ngưỡng thỏa cả hai,
giữ giới hạn khoanh nhầm, ưu tiên số ảnh lỗi tìm được rồi mới xét Dice. Khi hòa điểm, ưu tiên ngưỡng cao hơn. Báo cáo chấm
cả ba tiêu chí tại ngưỡng đã chọn, gồm mốc Dice 0,60.

Báo cáo độ nhạy chấm thêm một bước logit 0,01 ở mỗi phía nếu có. Mỗi dòng ghi Dice, số ảnh lỗi tìm được, số ảnh tốt bị
khoanh nhầm và lý do trượt. Khoảng đạt chỉ bao phủ các điểm lân cận đã kiểm tra. Bảng theo cỡ vết dùng tổng diện tích lỗi
trong mỗi ảnh, với 21 ảnh nhỏ, 7 ảnh vừa và 9 ảnh to trên validation. Các nhóm ít ảnh cần đọc cả số đếm.

## 3. Kiểm chứng

Ca dưới đây dùng mask mô phỏng của **một ảnh lỗi và một ảnh tốt** trong unit test.

| Ngưỡng logit | Dice gộp | Ảnh lỗi tìm được | Ảnh tốt bị khoanh nhầm | Kết quả |
|---:|---:|---:|---:|---|
| 0,99 | 0,667 | 1/1 | 1/1 | Trượt tỷ lệ khoanh nhầm |
| **1,00** | **1,000** | **1/1** | **0/1** | Đạt cả ba tiêu chí |
| 1,01 | 0,000 | 0/1 | 0/1 | Trượt Dice và tỷ lệ tìm thấy |

Quy tắc chọn ngưỡng trả về 1,00. Hai dòng còn lại cho thấy quyết định thay đổi thế nào khi dịch ngưỡng một bước.
Kiểm tra riêng trong kế hoạch thực nghiệm ghi nhận Dice gộp 0,998 khi đổi cỡ rồi khôi phục mask chuẩn ở canvas 640×256
trên 246 ảnh lỗi thuộc train và validation. Đây là số đo của phép biến đổi kích thước mask.
[Nguồn và cách tính](../experiment-plan.md#quy-ước-chấm-điểm-a7).

Toàn bộ 148 test của repo đều qua trên máy local. Trong đó có 36 ca A7, gồm so sánh với scikit-learn, các mốc tỷ lệ
và ba ca về độ nhạy. Chạy lại bộ test A7 từ thư mục repo bằng lệnh sau.

```bash
python -m pytest tests/test_segmentation_metrics.py
```

## 4. Bàn giao cho A8

A8 cần chạy U-Net trên validation, ghi cả ba tiêu chí và báo cáo các ngưỡng liền kề trước khi khóa ngưỡng.
Khả năng đạt các tiêu chí của U-Net còn chờ kết quả A8. A9 dùng ngưỡng đã khóa để chấm trên test.
A7 được đánh dấu hoàn thành sau khi PR riêng được review và merge.

[Mã đánh giá](../../src/indvis/evaluation/segmentation.py) · [Test A7](../../tests/test_segmentation_metrics.py)
