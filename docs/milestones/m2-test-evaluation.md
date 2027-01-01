# A5 — Đánh giá ResNet-18 trên tập test

31/12/2026 · Một lượt chấm chính thức trên 1.004 ảnh test KolektorSDD2, dùng checkpoint seed 43, epoch 12
và canvas 448×160 đã chốt trong [báo cáo A14](m2-backbone-comparison.md#cấu-hình-đã-chốt-cho-a5).

Model bắt được **100/110 ảnh lỗi** và báo nhầm **36/894 ảnh tốt**
(FPR 4,03%). F1 tại ngưỡng đã chốt là **0,813** và recall tại FPR ≤ 5% là
**0,909**. Cả hai thấp hơn mục tiêu **0,95** trong [đặc tả](../project-spec.md#6-tiêu-chí-thành-công).

## Quy trình chấm

Checkpoint và ngưỡng được chọn trên validation rồi ghi vào [cấu hình A5](../../configs/a5_evaluation.yaml). Script xác minh
SHA-256 của checkpoint, manifest và danh sách ID đã đóng băng. Lượt kiểm tra trên CPU tái tạo đúng từng quyết định PASS/FAIL
của A14 trên cả 350 ảnh validation. Script ghi `started` vào nhật ký của họ ResNet-18 trước khi đọc ảnh test và ghi
`completed` sau khi đã lưu dự đoán, metric và báo cáo.

Bộ kiểm tra tự động dùng dữ liệu tổng hợp để xác nhận lần chấm thứ hai bị chặn, kể cả khi lượt đầu lỗi sau khi đã ghi
`started`. Số liệu bên dưới lấy từ ảnh thật của KolektorSDD2.

## Validation và test

Quy tắc quyết định là FAIL khi điểm sau sigmoid ≥ `0.00031015597051009536`. Recall tại FPR cố định đo khả năng xếp hạng
trên từng tập. Các số trong ngoặc vuông là khoảng tin cậy bootstrap 95%.

| Chỉ số | Validation | Test chính thức |
|---|---:|---:|
| AP | 0.947 [0.880, 0.991] | 0.928 [0.884, 0.963] |
| ROC-AUC | 0.977 [0.934, 0.999] | 0.971 [0.947, 0.989] |
| Recall tại FPR ≤ 1% | 0.865 [0.641, 1.000] | 0.818 [0.743, 0.916] |
| Recall tại FPR ≤ 5% | 0.973 [0.886, 1.000] | 0.909 [0.844, 0.958] |
| F1 tại ngưỡng đã chốt | 0.837 [0.744, 0.914] | 0.813 [0.756, 0.864] |
| Recall tại ngưỡng đã chốt | 0.973 [0.912, 1.000] | 0.909 [0.847, 0.958] |
| FPR tại ngưỡng đã chốt | 0.042 [0.022, 0.065] | 0.040 [0.027, 0.053] |
| Ảnh lỗi bắt được (TP) | 36 | 100 |
| Ảnh tốt báo nhầm (FP) | 13 | 36 |
| Ảnh tốt cho qua (TN) | 300 | 858 |
| Ảnh lỗi bỏ sót (FN) | 1 | 10 |

Trên validation, tại ngưỡng đã chốt, model bắt được 36/37 lỗi (97,3%) với FPR 4,15%. Trên test, FPR vẫn dưới 5%
ở mức 4,03%, còn recall giảm xuống 90,9%. Để đạt recall ít nhất 95% trên 110 ảnh lỗi, model cần bắt tối thiểu 105 ảnh.
Lượt chấm bắt được 100 ảnh. Recall tại FPR ≤ 5% cũng là 0,909 khi tính độc lập từ thứ hạng điểm trên test.

## Ca bỏ sót trên test

Dựa trên diện tích mask gốc, model bỏ sót **5/15** ảnh có vết lỗi ≤ 642 px
và **5/95** ảnh có vết lớn hơn. Dùng mốc diện tích từ [A4](m2-error-analysis.md)
để mô tả kết quả test. Nhóm vết nhỏ chiếm một nửa số ca bỏ sót dù chỉ có 15 ảnh. Đây là quan sát trên một nhóm nhỏ và
chỉ dựa vào diện tích mask.

ID ảnh lỗi bị bỏ sót: 20139, 20159, 20228, 20236, 20281, 20544, 20744, 20772, 20801, 20969.

## Kết luận và bàn giao

Giữ ResNet-18 ở 448×160 làm baseline đã đo của M2. A5 đã có kết quả test và bảng so với validation. Hai tiêu chí chất
lượng vẫn ở dưới mục tiêu. Giữ nguyên kết quả, checkpoint và ngưỡng của lượt này.

Sau khi review M2 với Nghĩa, phần phân vùng có thể dùng quan sát về vết nhỏ để đặt phép thử trên train và validation.
Ở A6, kiểm tra ảnh và mask vẫn khớp qua các phép biến đổi. Khi có baseline phân vùng, báo riêng tỷ lệ tìm được vết nhỏ
cùng Dice/IoU tổng thể. [Kế hoạch A6–A8](../team-plan.md#4-thành-viên-a--thị-giác-máy-tính)

## Lưu kết quả

- [Bản ghi gốc do script sinh](../../reports/experiments/a5/resnet18-frozen.json) có kết quả, ngưỡng và hash của
  checkpoint, manifest và split. Dự đoán từng ảnh và nhật ký lượt chấm nằm ở `runs/a5/official-resnet18/` và
  `runs/a5/ledger/resnet18.jsonl`.
- Chạy CPU với PyTorch `2.5.1+cu124`. Từ lúc ghi nhật ký bắt đầu chấm test đến lúc ghi xong báo cáo mất khoảng
  44 giây. Bản ghi giữ `git_dirty: true` vì script A5 chưa được commit khi chấm.
  SHA-256 của script đã chạy là `2f93c935bd47b32271c19721a875818945bb21a30d816b45edc3a390214919c6`, đúng bằng bản ở commit
  `cc81e03`. Script được sửa sau đó để chặn cả bản clone trên máy khác, phần tính điểm không đổi.
- Nhật ký đã có trạng thái `completed`. Giữ nguyên checkpoint và ngưỡng sau khi xem test.
