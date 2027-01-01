# Hướng dẫn cho agent

File này áp dụng cho mọi agent (Claude Code, Codex, Copilot…) làm việc trong repo. Nếu một quy tắc ở đây
mâu thuẫn với tài liệu trong `docs/`, tài liệu trong `docs/` thắng và phải báo lại cho người yêu cầu.

## A. Quy tắc chung

### Trước khi sửa

1. Đọc README, tài liệu liên quan, file sắp sửa, cấu hình và `git status`. Không ghi đè thay đổi chưa
   commit của người khác.
2. Xác định rõ input, output, phạm vi và điều kiện hoàn thành. Chỉ hỏi lại khi câu trả lời làm thay đổi
   hướng làm; còn lại chọn phương án hợp lý và nêu giả định.
3. Trước khi xóa, đổi tên hoặc di chuyển, tìm mọi nơi đang dùng: import, lệnh CLI, cấu hình, script, CI
   và tài liệu.

### Khi sửa

4. Chỉ thay đổi những gì yêu cầu cần đến. Không tiện tay refactor, đổi format hay thêm tính năng; thấy
   vấn đề ngoài phạm vi thì báo lại.
5. Theo quy ước và cấu trúc có sẵn. Không thêm dependency hoặc lớp trừu tượng khi chưa thật sự cần.
6. Đặt tên file và thư mục theo chức năng. Tránh tên như `final_v2`, `new`, `test3`, tên lần thử hoặc
   viết tắt khó hiểu. Không tạo thư mục rỗng.
7. Giữ nguyên schema, API và định dạng mà bên ngoài phụ thuộc. Nếu buộc phải phá vỡ tương thích, hỏi trước.
8. Không sửa tay file được sinh tự động hoặc dữ liệu nguồn. Sửa bước tạo ra nó rồi sinh đầu ra mới.
9. Khi đổi đường dẫn, lệnh, cấu hình hoặc schema, cập nhật mọi nơi sử dụng và tài liệu trong cùng lượt.
   Tài liệu chỉ ghi lệnh và tùy chọn đã kiểm tra là tồn tại.
10. Không để file tạm, log, code thử nghiệm hoặc code chết trong sản phẩm bàn giao.

### An toàn

11. Hỏi trước khi làm việc khó hoàn tác hoặc ảnh hưởng ra ngoài: xóa dữ liệu, ghi đè bản gốc, force push,
    deploy, gửi dữ liệu ra dịch vụ ngoài, chạy tác vụ tốn phí. Việc đã được cho phép rõ ràng thì không
    cần hỏi lại, nhưng không vượt phạm vi đó.
12. Không đưa mật khẩu, token, khóa API hoặc dữ liệu riêng tư vào code, log hay commit.
13. Không stage, commit hoặc push khi chưa được yêu cầu.

### Xác minh và báo cáo

14. Chạy bước kiểm tra nhỏ nhất đủ chứng minh thay đổi hoạt động, rồi xem lại `git diff` và `git status`.
    Không lặp lại kiểm tra không giúp ra thêm quyết định nào.
15. Không nói "đã xong", "đã sửa" hay "nhanh hơn" khi chưa có bằng chứng. Phân biệt điều đã đo, điều suy
    luận và điều chưa biết.
16. Báo cáo ngắn gọn: file đã đổi, việc đã xác minh và kết quả, việc thất bại hoặc bỏ qua, giới hạn và
    bước còn lại.

## B. Dữ liệu, thí nghiệm và mô hình

Giao thức đầy đủ và đã đóng băng nằm ở [`docs/experiment-plan.md`](docs/experiment-plan.md) §0. Các quy tắc
dưới đây không thay thế nó.

17. Mọi con số phải đi kèm metric, cách tính, tập dữ liệu và cách chia. Không trộn kết quả validation,
    test, public, private hoặc một fold đơn lẻ như thể cùng loại.
18. Chống rò rỉ dữ liệu: không dùng tập test để huấn luyện, tinh chỉnh hoặc chọn mô hình. Gom các mẫu trùng
    hoặc gần trùng vào cùng một nhóm trước khi chia. Đáp án chuẩn chỉ được mở ở bước chấm điểm và chẩn đoán.
19. So sánh công bằng: cùng mẫu, cùng đầu vào, cùng cách chia và cùng cách chấm. Báo cả kết quả tổng, từng
    fold (hoặc từng seed) và độ bất định, chẳng hạn paired bootstrap theo nhóm.
20. Đặt tiêu chí chấp nhận và điều kiện dừng trước khi chạy. Cải thiện trên benchmark nội bộ không bảo đảm
    kết quả trên dữ liệu ẩn hoặc thực tế.
21. Không dùng checkpoint, cache, index hoặc dự đoán cũ khi chưa xác minh chúng khớp với dữ liệu, mô hình
    và cấu hình hiện tại.
22. Ghi đủ thông tin để tái lập: phiên bản hoặc hash của code, dữ liệu, mô hình và cấu hình; seed; thời
    gian; chi phí; kết quả.
23. Tác vụ dài phải lưu checkpoint định kỳ. Chỉ chạy tiếp khi input, mô hình, cấu hình và đầu ra dở dang
    đều khớp.
24. Tôn trọng ngân sách tính toán. Thử trên mẫu nhỏ trước khi chạy toàn bộ.

Cụ thể trong repo này:

- Split đóng băng: fit 1.981 / val 350 (37 lỗi) / test 1.004 (110 lỗi), seed 42, stratified theo nhãn. Kiểm
  tra gần trùng (32×32 grayscale, cosine ≥ 0,95) không tìm thấy nhóm nào, nên grouping hiện là no-op.
- Tập test chỉ chấm **một lần cho mỗi họ model**, kể cả bộ câu hỏi của RAG
  ([`docs/architecture.md`](docs/architecture.md) §4). Ngưỡng chọn trên validation và đóng băng trước khi
  chạm test.
- Code train từ chối load tập test (`ClassificationDataset` và `build_dataloaders`). Không gỡ hai lớp chặn này.
- Model thị giác so sánh bằng 3 seed ([`docs/model-selection.md`](docs/model-selection.md)); khác biệt nhỏ
  hơn độ tán giữa các seed là nhiễu.
- Số liệu báo cáo do script sinh ra và lưu ở `reports/experiments/`, không gõ tay. Bảng so sánh lấy từ
  `python scripts/compare_runs.py`.
- Commit trước khi chạy GPU. Run có `git_dirty: true` không được dùng làm kết quả chính thức.

## C. Thông tin riêng của repo

- **Mục tiêu sản phẩm:** kiểm tra lỗi bề mặt chi tiết kim loại trên KolektorSDD2: quyết định PASS/FAIL và
  mask vùng lỗi, mọi con số truy được về một lệnh tái lập. Đích cuối là một trợ lý kiểm tra hoàn chỉnh:
  luồng camera mô phỏng, cảnh báo Telegram, chatbot tiếng Việt trên LLM mã nguồn mở đã fine-tune và chạy
  tại chỗ (xem [`docs/architecture.md`](docs/architecture.md)). Dự án học tập và phỏng vấn của nhóm hai
  người, không phải sản phẩm thương mại.

- **Cấu trúc thư mục chính:**

  | đường dẫn | trách nhiệm |
  |---|---|
  | `src/indvis/common.py` | đường dẫn, hash, thông tin git của run |
  | `src/indvis/data/` | tìm dữ liệu, audit, manifest, chia tập |
  | `src/indvis/vision/` | tiền xử lý, loader, model, vòng train, config |
  | `src/indvis/evaluation/` | metric, chọn ngưỡng, bootstrap |
  | `configs/dataset.yaml`, `configs/classification/` | tham số dữ liệu; một YAML mỗi thí nghiệm A0–A4 |
  | `modal_apps/train_classifier.py` | train trên GPU Modal |
  | `scripts/` | lệnh dòng lệnh: giải nén, audit, train, so sánh run, vẽ hình |
  | `tests/` | test trên dữ liệu tổng hợp, không đọc `data/raw` |
  | `data/manifests/`, `data/splits/` | manifest và id-list đã audit (có commit) |
  | `docs/` | đặc tả, kiến trúc, kế hoạch thí nghiệm, kế hoạch nhóm, ghi chú milestone |
  | `reports/` | đầu ra do script sinh: audit, record run, hình |

  Package dự kiến (`rag`, `llm`, `streaming`, `serving`, `notify`, `monitoring`, `contracts`) chỉ được tạo
  khi có code chạy được kèm test. Hướng phụ thuộc giữa package theo
  [`docs/architecture.md`](docs/architecture.md) §10: `vision`/`streaming` không import `rag`/`llm` và
  ngược lại; hai phía chỉ gặp nhau qua `contracts`.

- **Lệnh cài đặt, chạy, kiểm tra và build:**

  ```bash
  pip install -e ".[dev]"            # thêm ".[modal]" nếu cần chạy Modal
  python scripts/extract_dataset.py  # cần data/KolektorSDD2.zip
  python scripts/audit_dataset.py    # sinh report, manifest, splits, hình
  python -m pytest                   # pyproject đã có -q, không thêm -q nữa
  ruff check .
  python scripts/train_classifier.py --config configs/classification/a2_resnet18.yaml --print-config
  python scripts/compare_runs.py
  modal run modal_apps/train_classifier.py --config configs/classification/a2_resnet18.yaml --run-name <tên>
  ```

  CI (`.github/workflows/ci.yml`) chạy `ruff check .` và `python -m pytest` trên Python 3.12 với torch bản CPU.
  Không có bước build riêng. Trên Windows chạy `modal volume put` bằng PowerShell, vì Git Bash đổi đường dẫn
  `/...` thành đường dẫn Windows.

- **Schema, API hoặc định dạng không được thay đổi:**
  - các trường của dòng trong `data/manifests/dataset_manifest.jsonl` (`sample_id`, `split`, `image_path`,
    `mask_path`, `width`, `height`, `label`, `image_sha256`, `mask_sha256`…) và định dạng
    `data/splits/*.txt` + `splits.json` (hash từng file phụ thuộc vào xuống dòng `\n`);
  - cấu trúc record run trong `reports/experiments/*.json`, vì `scripts/compare_runs.py` đọc chúng;
  - hợp đồng `InspectionResult` ([`docs/architecture.md`](docs/architecture.md) §3): hiện là bản nháp, chốt ở
    task T0.1; sau khi chốt, đổi schema phải tăng `schema_version`.

- **File và dữ liệu không được sửa trực tiếp:**
  - `data/raw/**`: dữ liệu gốc, chỉ đọc, không commit;
  - `data/manifests/*`, `data/splits/*`, `reports/dataset-audit.md`, `reports/figures/train_*_examples.png`:
    sinh bằng `scripts/audit_dataset.py`;
  - `reports/experiments/*.json`: sinh bằng lệnh train;
  - `reports/figures/m2_batch_preprocessing.png`: sinh bằng `scripts/visualize_batch.py`;
  - `docs/assets/inspection_workflow.svg`: sinh bằng `scripts/visualize_workflow.py`;
  - không commit `data/raw`, `*.zip`, `runs/`, checkpoint (`*.pt`…), `.env`, `.modal-profile`;
  - `GUIDE.md`, `KINH-NGHIEM.md` là ghi chú cá nhân, bị gitignore và git không giữ bản cũ: sao lưu trước khi sửa.

- **Công nghệ, mô hình hoặc dependency bắt buộc / bị cấm:**
  - bắt buộc: Python ≥ 3.11, PyTorch ≥ 2.4, torchvision ≥ 0.19 (`pyproject.toml`); ruff (line-length 140);
  - Modal chỉ dùng để train; hệ thống hoàn chỉnh chạy trên máy cá nhân. Model ảnh chạy tại chỗ bằng ONNX;
    LLM chạy bằng llama.cpp với file GGUF 4-bit ([`docs/architecture.md`](docs/architecture.md) §5);
  - không dùng API LLM bên ngoài (như Gemini) cho chatbot; LLM là model mã nguồn mở được fine-tune;
  - LLM không quyết định PASS/FAIL, không tự nêu loại lỗi, chỉ được đọc; xem đủ 9 ranh giới ở
    [`docs/architecture.md`](docs/architecture.md) §4;
  - dataset KolektorSDD2 theo giấy phép CC BY-NC-SA 4.0: phi thương mại, phải ghi nguồn.

- **Ngân sách và giới hạn tài nguyên:**
  - GPU: Modal `L4`, timeout 3.600 s mỗi run, `retries=0` (`modal_apps/train_classifier.py`); mọi run GPU cần
    người dùng duyệt rõ ràng, chạy smoke trước, báo người còn lại trước khi chạy cả ma trận;
  - hạn mức chi tiêu Modal: chưa rõ (task T0.2 có ghi "đặt ngân sách Modal", chưa thấy con số trong repo);
  - thời gian: ngân sách giờ cho M1–M3 ở [`docs/experiment-plan.md`](docs/experiment-plan.md) §5; M4–M8 ước
    lượng theo cỡ S/M/L trong [`docs/team-plan.md`](docs/team-plan.md);
  - CI: 15 phút.

- **Trạng thái hiện tại và thứ tự ưu tiên:**
  - M1 xong. M2 đang chờ review: đã so backbone (A14) và chấm test một lần (A5) với ResNet-18. Trên test, F1 0,813 và
    recall tại FPR ≤ 5% 0,909, đều dưới mục tiêu 0,95
    ([`docs/milestones/m2-test-evaluation.md`](docs/milestones/m2-test-evaluation.md)). **Không chấm lại test, không chỉnh
    model hay ngưỡng theo kết quả test**;
  - bước tiếp theo: review M2, đưa runner A14 vào repo, chốt T0.1;
  - thứ tự đợt và task theo [`docs/team-plan.md`](docs/team-plan.md) §2. Thành viên A (Lê Minh Hoàng): thị giác,
    realtime, Telegram. Thành viên B (Huỳnh Trung Nghĩa): tra cứu, LLM, chatbot, giao diện;
  - quy trình nhóm: mỗi task một branch, không đẩy thẳng lên `main`, PR cần CI xanh và review;
  - người dùng làm theo từng milestone và dừng lại để review sau mỗi milestone; không tự làm M3 trở đi khi
    chưa được yêu cầu.

## D. Viết sổ kinh nghiệm

Áp dụng khi viết vào `KINH-NGHIEM.md`, `docs/kinh-nghiem-hoang.md` hoặc sổ kinh nghiệm khác. Mục tiêu: người chưa làm
phần đó đọc một lần là hiểu vì sao và tự giải thích lại được.

25. Chỉ viết điều đáng học: kết quả khác dự đoán, lỗi có thể gặp lại, quyết định có đánh đổi, khái niệm khó. Không chép
    nhật ký công việc hay điều đọc code là thấy.
26. Mỗi bài một ý, khoảng 150–350 từ, chưa tính bảng và code. Tiêu đề nói luôn bài học hoặc câu hỏi.
27. Bài sự cố: chuyện gì xảy ra (kèm số) → vì sao, từng bước → đã xử lý và kiểm tra ra sao → lần sau làm gì cụ thể.
28. Bài khái niệm: trả lời ngắn → ví dụ số nhỏ tính tay, không nhảy bước → số liệu thật trong repo → chỗ dễ nhầm →
    câu tự thử, đáp án trong `<details>`.
29. Giải thích thuật ngữ ở lần đầu dùng. Bỏ mục không có nội dung, không viết cho đủ khung.
30. Số liệu lấy từ repo và ghi nguồn (file, lệnh, commit); ví dụ tự đặt thì ghi là ví dụ. Tách điều đã đo, suy luận và
    chưa biết. Ghi cả cách đã thử mà thất bại.
31. Quá ngắn là khi người đọc phải hỏi "vì sao?" hoặc "số này ở đâu ra?". Quá dài là khi bỏ một đoạn mà vẫn hiểu.
32. Nối tiếp bài cũ, không ghi đè. Bài cũ chỉ sửa theo quy tắc này khi được yêu cầu.
