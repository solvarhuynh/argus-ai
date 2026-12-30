# M2: phân tích lỗi phân loại (task A4)

30/12/2026. Người làm: Lê Minh Hoàng, có Claude hỗ trợ. **Chỉ dùng validation** (37 ảnh lỗi, 313 ảnh tốt). Tập test chưa được dùng.

## 1. Tóm tắt

- **Kiểu lỗi chính: bỏ sót vết nhỏ hoặc mờ.** Cả 9 ảnh lỗi mà A2 từng bỏ sót đều có vết nhỏ (≤ 642 px) hoặc tương phản thấp
  (< 1). 13 ảnh lỗi còn lại, vừa to vừa rõ, không bị sót lần nào.
- **Giả thuyết "model yếu với vết sát mép" không đứng vững ở dạng đơn giản.** Model luôn bắt được 10/13 vết chạm mép. Ba ảnh bị sót ở
  cả 3 seed đều **vừa chạm mép vừa mờ**.
- **Báo nhầm có ít:** 6 ảnh tốt, đa số có đốm sáng hoặc mảng sáng tối.
- **Đã thử ảnh gần kích thước gốc (640×224), chưa thấy giúp.** AP 0,907 ± 0,026 so với 0,924 ± 0,010, và vết nhỏ hoặc mờ còn bị sót
  nhiều hơn. Giữ canvas 448×160 (mục 5).

## 2. Cách làm

Dùng A2 (ResNet-18, 3 seed), mỗi seed chấm tại ngưỡng F1 tốt nhất của nó. Điểm được tính lại từ `best.pt` và khớp AP đã ghi.

- **Diện tích:** số pixel của mask, trên ảnh gốc.
- **Tương phản:** chênh lệch độ sáng trung bình giữa vết lỗi và vòng 15 px quanh nó, chia cho độ lệch chuẩn của vòng đó.
- **Chạm mép:** mask chạm biên ảnh.

```bash
python scripts/analyze_errors.py runs/exp-a2-resnet18-seed42 runs/exp-a2-resnet18-seed43 runs/exp-a2-resnet18-seed44
```

Lệnh cần dataset và checkpoint. Bảng từng ảnh và ảnh ghép nằm trong `runs/error-analysis/`, không commit vì chứa ảnh gốc.

## 3. Ảnh lỗi bị bỏ sót

Tổng cộng 17 lần sót trên 37 × 3 = 111 lượt, thuộc 9 ảnh.

| nhóm | số ảnh lỗi | từng bị sót | tỉ lệ sót |
|---|---|---|---|
| diện tích nhỏ (23–642 px) | 13 | 6 | 10/39 = 26% |
| diện tích vừa (852–3.090 px) | 12 | 2 | 4/36 = 11% |
| diện tích lớn (từ 3.346 px) | 12 | 1 | 3/36 = 8% |
| tương phản thấp (0,11–0,82) | 13 | 5 | 11/39 = 28% |
| tương phản vừa (1,02–2,11) | 12 | 2 | 3/36 = 8% |
| tương phản cao (từ 2,23) | 12 | 2 | 3/36 = 8% |
| chạm mép | 13 | 3 | 9/39 = 23% |
| không chạm mép | 24 | 6 | 8/72 = 11% |

Xem từng ảnh:

| ảnh | seed bị sót | diện tích | tương phản | chạm mép | nhìn thấy gì |
|---|---|---|---|---|---|
| 10900 | 3/3 | 940 | 0,18 | có | gần như không thấy bằng mắt |
| 11417 | 3/3 | 627 | 0,70 | có | cụm đốm nhạt ở góc trên |
| 12245 | 3/3 | 3.570 | 0,56 | có | mảng trầy mờ ở góc dưới |
| 10045 | 2/3 | 23 | 5,50 | không | một chấm sáng rất nhỏ |
| 12041 | 2/3 | 300 | 1,77 | không | mảng **tối** nhỏ, cách mép 8 px |
| 10403 | 1/3 | 545 | 1,33 | không | vết xước mảnh, nhạt |
| 11169 | 1/3 | 532 | 0,38 | không | lẫn vào nền nhiều hạt |
| 11912 | 1/3 | 96 | 3,32 | không | vệt sáng nhỏ |
| 11956 | 1/3 | 2.056 | 0,68 | không | một mảng tối mờ và một vệt sáng nhỏ |

**Lặp lại trên A3:** nhóm nhỏ hoặc mờ (24 ảnh) bị sót 15/72 lượt, nhóm còn lại (13 ảnh) bị sót 2/39. Ở A2 là 17/72 và 0/39.

## 4. Ảnh tốt bị báo nhầm

9 lần trên 313 × 3 = 939 lượt, thuộc 6 ảnh.

| ảnh | seed bị nhầm | nhìn thấy gì |
|---|---|---|
| 10820 | 2/3 | cụm đốm trắng, trông rất giống vết xước |
| 11756 | 2/3 | dải đốm nhạt nằm ngang |
| 11294 | 2/3 | ranh giới sáng tối chạy chéo ảnh |
| 11273 | 1/3 | mảng xanh nhạt |
| 11274 | 1/3 | không thấy lý do rõ |
| 12104 | 1/3 | một chấm sáng |

Chấm sáng ở ảnh tốt 12104 trông giống vết lỗi 23 px ở ảnh 10045, nên một phần lỗi có thể nằm ở ranh giới gán nhãn.

## 5. Kiểm chứng: ảnh lớn hơn có giúp không?

**Giả thuyết:** thu nhỏ ảnh làm mất vết nhỏ và mờ. Canvas 448×160 thu ảnh còn khoảng 70% mỗi chiều, nên vết 23 px chỉ còn khoảng
11 px.

**Thí nghiệm:** A2 giữ nguyên mọi thứ, chỉ đổi canvas thành 640×224 (khoảng 98% kích thước gốc), seed 42, 43, 44, commit
`1074710`, `git_dirty: false`.

**Quy tắc đặt trước khi chạy:** chỉ đổi sang canvas lớn nếu CI của hiệu AP nằm trên 0. Nếu CI chứa 0 thì giữ 448×160 vì nhanh hơn.

| trên validation, 3 seed | 448×160 | 640×224 |
|---|---|---|
| AP | **0,924 ± 0,010** | 0,907 ± 0,026 |
| ROC-AUC | 0,968 ± 0,020 | 0,975 ± 0,016 |
| Recall tại FPR ≤ 1% | **0,829 ± 0,041** | 0,766 ± 0,041 |
| Recall tại FPR ≤ 5% | **0,919 ± 0,027** | 0,883 ± 0,031 |
| F1 | **0,879 ± 0,023** | 0,843 ± 0,022 |
| lượt sót, vết nhỏ hoặc mờ | **17/72** | 25/72 |
| lượt sót, vết còn lại | 0/39 | 0/39 |
| lượt báo nhầm | 9/939 | 7/939 |
| GPU đỉnh | 0,78 GB | 1,35 GB |

AP từng seed của canvas lớn: 0,933, 0,908, 0,880. Hiệu AP (640 − 448) là −0,018, CI 95% từ −0,063 đến +0,024 (bootstrap 1.000 lần
trên cùng ảnh, tính bằng lệnh rời).

**Kết luận: giữ 448×160.** CI chứa 0, nên chưa thể nói canvas lớn tệ hơn, nhưng cũng không có dấu hiệu nó giúp. Giả thuyết "ảnh bị
thu nhỏ làm mất vết nhỏ" **không được ủng hộ**.

Cảnh báo: learning rate và số epoch được giữ nguyên, chưa chỉnh cho canvas lớn. Seed 43 đạt đỉnh ngay ở epoch 1 rồi dừng sớm, nên có
thể canvas lớn cần cách train khác.

**Hướng tiếp theo:** thử backbone khác ở task A14. Với vết quá mờ như 10900, cân nhắc trả về `REVIEW` để người kiểm tra.

## 6. Giới hạn

- **Ít mẫu:** mỗi nhóm 12–24 ảnh lỗi. Nhóm "nhỏ hoặc mờ" được chọn **sau khi** xem kết quả, nên đây là giả thuyết, chưa phải bằng
  chứng.
- **Lỗi đổi theo seed:** chỉ 3/9 ảnh bị sót ở cả 3 seed, và không có ảnh nào bị báo nhầm ở cả 3.
- **Ngưỡng được chọn trên chính validation,** nên số lỗi thật có thể cao hơn.
- **Mask vẽ rộng hơn vết lỗi,** nên diện tích và tương phản chỉ là gần đúng.
- **Chưa làm calibration.** Ngưỡng của A2 chỉ 0,001–0,009, nên điểm số chưa dùng làm xác suất được.
