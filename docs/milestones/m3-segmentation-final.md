# M3 — A9 và cấu hình U-Net được đề xuất

**Trạng thái.** Ensemble ba checkpoint EMA ở bước 2.000, có A14 lọc trước, đạt cả ba mục tiêu trên validation. Lượt test T2
chính thức đã hoàn tất. Cấu hình đạt 2/3 mục tiêu trên test và trượt tỷ lệ phát hiện ảnh lỗi.

## 1. Từ A8 đến lần train lại

[A8](m3-segmentation-baseline.md) chọn B2 (U-Net với encoder ResNet-18 pretrained) làm baseline.
A9 chạy 12 lượt chính và 3 lượt lật ngang trên Modal L4. Mỗi cấu hình chạy seed 42, 43 và 44.
Các lượt B3 so sánh loss, B4 giảm canvas và B5 chấm ngưỡng trên validation. Bảng ghi trung bình của ba seed tại ngưỡng A7.

| Cấu hình A9 trước khi dùng A14 | Dice gộp | Phát hiện ảnh lỗi | Khoanh nhầm ảnh tốt | Seed đạt cả ba |
|---|---:|---:|---:|---:|
| B2, BCE + Dice, 640×256 | 0,539 ± 0,007 | 76,6% | 4,8% | 0/3 |
| B3, Dice-only | 0,479 ± 0,046 | 74,8% | 4,2% | 0/3 |
| B3, BCE trọng số 19 | 0,536 ± 0,069 | 76,6% | 4,6% | 0/3 |
| B4, BCE + Dice, 320×128 | 0,557 ± 0,054 | 73,9% | 4,2% | 0/3 |
| B2, thêm lật ngang | 0,525 ± 0,031 | 80,2% | 4,8% | 0/3 |

B4 thắng B2 ở 2/3 cặp seed theo quy tắc A9 và dùng ít VRAM hơn. Tỷ lệ phát hiện trung bình của B4 giảm.
Sau đó nhóm thử cho A14 lọc ảnh trước U-Net. A8 seed 43 với bộ lọc này đạt Dice 0,590, tìm thấy 34/37 ảnh lỗi
và khoanh nhầm 8/313 ảnh tốt. Vì vậy lượt train lại nhắm vào chất lượng vùng khoanh và tiếp tục đo đủ cả ba mục tiêu.

## 2. Quy trình train lại trên Modal

1. **Dữ liệu và khởi tạo.** Dùng 1.981 ảnh fit với mask, canvas 640×256 (cao × rộng), chuẩn hóa ImageNet và B2 khởi tạo
   encoder từ ImageNet. Validation gồm 350 ảnh, với 37 ảnh lỗi và 313 ảnh tốt. Việc cập nhật trọng số chỉ dùng fit.
2. **Batch và biến đổi.** Mỗi batch gồm 2 ảnh lỗi và 6 ảnh tốt, lấy mẫu theo nhóm từ fit. Ảnh và mask cùng lật ngang hoặc
   lật dọc với xác suất 0,5 cho mỗi phép lật. Riêng ảnh được nhân hệ số sáng lấy đều từ 0,8 đến 1,2 trước khi chuẩn hóa.
3. **Tối ưu và checkpoint.** Loss là 0,5 × BCE trên cả batch + 0,5 × Dice loss trung bình theo ảnh lỗi.
   Dùng AdamW với learning rate cực đại `5e-4`, weight decay `1e-2`, OneCycleLR có 8.000 bước và 5% bước tăng learning rate,
   cùng giới hạn chuẩn gradient ở 1. Huấn luyện bằng FP32 trên NVIDIA L4. Cập nhật EMA sau mỗi bước và lưu checkpoint mỗi
   500 bước gồm trọng số, EMA, optimizer, lịch học và số bước để chạy tiếp.
4. **Diễn biến seed 43.** Lượt đầu lưu được checkpoint bước 2.000. Sau đó resume từ đúng checkpoint này và hoàn tất bước
   8.000. Cùng bộ lọc A14, Dice ở bước 2.000 là 0,649, còn ở bước 8.000 là 0,094. Hai mốc đều tìm thấy 34/37 ảnh lỗi.
   Ở bước 8.000, precision theo pixel tại ngưỡng A7 chỉ khoảng 5%, so với 68,2% ở bước 2.000.
5. **Xác nhận mốc 2.000.** Chọn mốc này sau khi xem seed 43, rồi chạy từ đầu seed 42 và 44 đến đúng 2.000 bước.
   Hai lượt vẫn khai báo OneCycleLR dài **8.000 bước**, nên dùng cùng phần đầu của lịch học với seed 43. Lấy EMA của cả ba seed.

Lượt seed 43 ban đầu dùng commit tạm `b4b9f22`, lượt resume đến bước 8.000 dùng `ab190d3`, hai lượt xác nhận dùng
`bbb04d2`. Các record train ghi commit sạch và hash dữ liệu. [Lượt resume seed 43](https://modal.com/apps/lehoang22kk66/main/ap-cxMNBckSI3pPhtZRdD3alL) · [Lượt xác nhận seed 42 và 44](https://modal.com/apps/lehoang22kk66/main/ap-ykogriCvMlGnzdHtqUtZOT)

## 3. Ghép model và kết quả trên validation

Giữ nguyên classifier A14 và ngưỡng đã khóa trong [cấu hình A5](../../configs/a5_evaluation.yaml). Ảnh có điểm dưới ngưỡng
classifier tạo mask rỗng. Với ảnh đi tiếp, chạy ba U-Net, cắt phần đệm và đưa từng bản đồ logit về kích thước ảnh gốc rồi lấy
trung bình. Quét ngưỡng logit trên lưới A7 bước 0,01 và chọn ngưỡng theo ba tiêu chí đã chốt. Ngưỡng của ensemble là **−1,67**.

| Cấu hình với cùng bộ lọc A14 | Ngưỡng U-Net | Dice ≥ 0,60 | Ảnh lỗi ≥ 34/37 | Khoanh nhầm ≤ 15/313 | Đạt cả ba |
|---|---:|---:|---:|---:|---|
| A8 seed 43 | −0,96 | 0,590366 | 34/37 | 8/313 | Chưa |
| A9 seed 42, EMA bước 2.000 | 0,93 | 0,663964 | 33/37 | 3/313 | Chưa |
| A9 seed 43, EMA bước 2.000 | −1,47 | 0,649090 | 34/37 | 5/313 | Có |
| A9 seed 44, EMA bước 2.000 | −3,30 | 0,682785 | 34/37 | 10/313 | Có |
| **A9 ensemble 42 + 43 + 44, EMA bước 2.000** | **−1,67** | **0,674373** | **34/37** | **5/313** | **Có** |

Ensemble tìm thấy 18/21 ảnh vết nhỏ, 7/7 ảnh vết vừa và 9/9 ảnh vết lớn. Seed 44 có Dice cao hơn ensemble. Cấu hình
đề xuất dùng cả ba seed theo quy tắc đã đặt cho vòng xác nhận. So với seed 44, ensemble giữ số ảnh
lỗi tìm thấy và giảm 5 ảnh khoanh nhầm. Mốc 2.000 được chọn sau khi xem seed 43, và cả vòng xác nhận vẫn dùng cùng
validation. Đây là kết quả chọn cấu hình, chưa phải điểm tổng quát hóa trên test.

So cùng seed 43 và cùng bộ lọc A14, checkpoint bước 2.000 tăng Dice từ 0,590366 lên 0,649090, giữ 34/37 ảnh lỗi tìm được
và giảm khoanh nhầm từ 8 xuống 5 ảnh. Ensemble tăng Dice thêm 0,025283 tại cùng số đếm. Thí nghiệm đổi cả cách lấy mẫu,
lịch học và augmentation, nên mức tăng này không tách được đóng góp của từng thay đổi.

## 4. Kết quả test chính thức

Chấm một lần trên 1.004 ảnh test, gồm 110 ảnh lỗi và 894 ảnh tốt. Trước khi mở test, bộ chấm kiểm tra SHA-256 của A14
và ba checkpoint U-Net, rồi replay validation khớp bản khóa tại logit −1,67. Nhật ký ghi một lượt bắt đầu và hoàn tất.

| Tiêu chí | Mục tiêu | Validation | Test | CI 95% trên test | Kết luận test |
|---|---|---:|---:|---:|---|
| Dice gộp | ≥ 0,60 | 0,674373 | **0,756463** | 0,682–0,824 | Đạt |
| Phát hiện ảnh lỗi tại IoU vùng ≥ 0,1 | ≥ 90% | 34/37 (91,9%) | **96/110 (87,3%)** | 80,9–93,6% | Trượt |
| Ảnh tốt bị khoanh nhầm | ≤ 5% | 5/313 (1,6%) | **17/894 (1,9%)** | 1,0–2,8% | Đạt |

Mục tiêu phát hiện cần ít nhất 99/110 ảnh lỗi. Chuỗi bỏ sót 14 ảnh và còn thiếu 3 ảnh để đạt mốc 90%.
Giữ nguyên kết quả này. Không dùng tập test đã mở để chọn checkpoint hoặc ngưỡng.

[Bản ghi test do script sinh](../../reports/experiments/segmentation/a9/unet-frozen-test.json).
Mã bộ chấm dùng commit tạm sạch `ba2c021`, được lưu trong `runs/a9/official-ensemble-source.bundle`.

## 5. Tái lập validation và bàn giao

Các số trong báo cáo lấy từ `runs/a9-modal-c1764eb/report.md`, các record `runs/a9-improve/modal-confirm2000/validation.json`
và `runs/a9-improve/modal-seed43-resume/seed43-at-8000-validation.json` trên máy đã chạy. Thư mục `runs/` lưu nguồn dạng bundle,
log, ba checkpoint và hash. Có thể chạy lại bước chấm validation từ gốc repo khi các file này đã có trên máy.

```bash
PYTHONPATH=src python runs/a9-improve/modal-confirm2000/score-validation.py \
  --seed42 runs/a9-improve/modal-confirm2000/seed42-final.pt \
  --seed43 runs/a9-improve/modal-seed43-step2000/seed43-last.pt \
  --seed44 runs/a9-improve/modal-confirm2000/seed44-final.pt \
  --out runs/a9-improve/modal-confirm2000/validation-replay.json
```

- A9 ghi nhận chuỗi đạt ba mốc trên validation và hai mốc trên test. A5/A14 tiếp tục dùng trọng số, ngưỡng và kết quả phân loại đã chốt.
- Nếu duyệt triển khai, A11/A12/A16 cần kiểm tra xuất ONNX, biểu diễn ảnh bị lọc ở API và thời gian toàn chuỗi với ba U-Net.
  Các task theo dõi tải, cảnh báo, phản hồi và tìm ca tương tự cần kiểm tra lại nếu chúng sử dụng vùng hoặc điểm của chuỗi mới.
- Nếu A14 bỏ qua một ảnh lỗi, U-Net không thể tìm lại ảnh đó. Giữ nguyên quyết định test và ghi rõ giới hạn này khi bàn giao.

## 6. Checklist review A9

- [x] Hoàn tất B3–B5, vòng xác nhận ba seed và một lượt test chính thức. Ghi cả kết quả âm tính ở tiêu chí phát hiện.
- [x] Lưu cấu hình đã khóa và bộ chấm tại commit tạm `ba2c021`. Lưu bản ghi test do script sinh và nhật ký bắt đầu, hoàn tất.
- [ ] Đưa bộ chấm, cấu hình khóa, báo cáo và bản ghi test vào PR A9 để nhóm review và merge.

Các checkpoint, ảnh gốc và log riêng nằm ngoài diff của PR. Bản ghi test đã sinh là dấu mốc để các clone khác nhận biết
lượt test T2 đã được dùng.
