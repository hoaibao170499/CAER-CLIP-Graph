# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Trả lời người dùng bằng **tiếng Việt**; giữ nguyên thuật ngữ kỹ thuật tiếng Anh (mAP, backbone, fusion, checkpoint…).

## Mục tiêu dự án

Repo **CAER-CLIP-Graph** (https://github.com/hoaibao170499/CAER-CLIP-Graph) dựng trên [openai/CLIP](https://github.com/openai/CLIP), phục vụ bài báo về **context-aware emotion recognition** với CLIP đóng băng + fusion body/context/mặt + nhánh text (nhánh graph/DGL đã bỏ ngày 2026-12-29), thực nghiệm trên hai dataset:

| Dataset | Bài toán | Loss | Metric | Package |
|---|---|---|---|---|
| **EMOTIC** | multi-label, 26 nhãn | `DiscreteLoss` (MSE có trọng số trên sigmoid) | mAP + AP từng lớp | `emotic/` |
| **CAER-S** | single-label, 7 lớp | cross-entropy | accuracy, precision, recall, F1 | `caers/` |

## Cấu trúc

| Đường dẫn | Vai trò |
|---|---|
| `clip/` | Code gốc của OpenAI. **Không sửa**; nếu bắt buộc phải sửa thì ghi rõ lý do. |
| `emotic/` | Code EMOTIC: `data.py` (`load_data`, `select_valid_faces`, `collate_emotic`), `model.py` (`FrozenClipEmotionClassifier`, `ConcatFusion`/`BodyContextFusion`/`FaceResidualFusion`, `HFFaceEncoder`), `losses.py`, `metrics.py` (kèm `EMOTIC_CATEGORIES`, `paired_bootstrap_map`), `train.py` (`train_and_evaluate(config)`, `run_name`), `utils.py` (hàm hỗ trợ: `check_config`/`REQUIRED_KEYS`/`VALID_VALUES`, `set_seed`, `save_checkpoint`, `numpy_to_pil`, `infer_clip_embed_dim`), `face_extract.py` (trích mặt từ ảnh gốc). Không có file config: config nằm trong notebook. |
| `caers/` | Code CAER-S: `__init__.py` (`CAERS_CATEGORIES`), `losses.py` (`CAERSLoss`), `metrics.py` (`compute_metrics`, `compute_class_report`, `compute_confusion_matrix`). **Chưa có** dataset, model và vòng train. |
| `notebooks/kaggle_emotic.ipynb` | Notebook chạy chính cho EMOTIC: kiểm tra phiên bản → `pip install` repo → kiểm tra GPU/dữ liệu → `train_and_evaluate(CONFIG)` → tóm tắt → (cell 8) so sánh A/B/C nhiều seed + bootstrap. |
| `notebooks/emotic-extract-face.ipynb` | Trích mặt trên Kaggle từ ảnh gốc EMOTIC + CSV gốc (`Folder`, `Filename`, `BBox`): so nhãn từng dòng, chạy thử, trích toàn bộ, xem tay để chốt ngưỡng. Output dùng làm `face_root`. |
| `tests/test_face_geometry.py`, `tests/test_face_fusion.py` | Test quy tắc cắt mặt (Python thuần) và nhánh mặt/collate/bootstrap (cần torch). Chạy từng file; **không** chạy `pytest` cả thư mục vì `tests/test_consistency.py` của OpenAI tải mọi model CLIP. |
| `notebooks/test_connection.ipynb` | Kiểm tra kết nối Kaggle Jupyter Server và GPU. |
| `notebooks/clip-v3.ipynb`, `emotic_frozen_clip_multilabel_kaggle.ipynb`, `clip-openai.ipynb` | Notebook cũ, giữ để đối chiếu output (logic của `clip-v3` đã chuyển vào `emotic/`; `clip-openai` là baseline frozen CLIP + Linear). Không phát triển tiếp ở đây. |
| `setup.py`, `MANIFEST.in` | **Bắt buộc** cho `pip install git+...`. `find_packages()` tự lấy `clip`, `emotic`, `caers`; `MANIFEST.in` đóng gói file vocab BPE của CLIP. |
| `LICENSE` | MIT của OpenAI. Bắt buộc giữ. |

Nguyên tắc: **notebook mỏng, code nằm trong package**. Logic mới (model, loss, metric, dữ liệu) viết vào `emotic/` hoặc `caers/`. Notebook chỉ cài đặt, khai báo `CONFIG` và gọi hàm.

**Config EMOTIC (người dùng muốn config nằm hết trong notebook, không dùng file config.py):**
- Thí nghiệm mới: chỉ sửa cell 4 của `kaggle_emotic.ipynb`, gồm `EXPERIMENT_NAME` + dict `CONFIG` **đầy đủ** 21 khóa, có comment giá trị hợp lệ.
- `train_and_evaluate(CONFIG)` gọi `check_config` trước khi load CLIP/dữ liệu: báo lỗi khi thiếu khóa, có khóa lạ (gợi ý tên gần đúng) hoặc `fusion_case`/`image_fusion`/`loss_weight_type` sai; `face_residual` mà thiếu `face_root`; `fusion_dim` không chia hết cho `fusion_heads`.
- Thêm khóa mới: thêm vào `REQUIRED_KEYS` (và `VALID_VALUES` nếu có tập giá trị) trong `emotic/utils.py` **và** vào `CONFIG` ở cell 4.
- `train_and_evaluate` ghi `config_{fusion_case}_{image_fusion}.json` vào `output_dir`.

## Quy trình chạy (VS Code ↔ GitHub ↔ Kaggle)

1. Sửa code ở local (Windows, không có dữ liệu, không có torch).
2. Commit và push lên `main` (chỉ khi người dùng yêu cầu).
3. Trong VS Code, chọn kernel là Kaggle Jupyter Server. Chạy cell 2 của `kaggle_emotic.ipynb`: `pip install -q --force-reinstall --no-deps git+https://github.com/hoaibao170499/CAER-CLIP-Graph.git`, sau đó **restart kernel** rồi chạy lại từ đầu.
   - `--force-reinstall`: version trong `setup.py` không đổi, thiếu cờ này pip sẽ không lấy commit mới.
   - `--no-deps`: không để pip động vào torch/torchvision.
4. Phiên Kaggle cần: Accelerator **GPU**, Internet **On**, Add Input `emotic-npy`, `minh-emotic-texts`, và dataset mặt khi dùng `face_residual`.

**Claude không chạy được cell trên Kaggle.** Người dùng tự chạy; Claude đọc output đã lưu trong file `.ipynb` để kiểm tra (execution_count, outputs).

## Kiểm tra ở local

Python hệ thống không có torch. Venv `.venv/` (bỏ qua trong `.gitignore`) do người dùng tạo, có `torch==2.11.0+cpu` (cùng phiên bản với Kaggle), không có GPU:

```bash
.venv/Scripts/python.exe tests/test_face_geometry.py   # chạy được cả bằng python hệ thống
.venv/Scripts/python.exe tests/test_face_fusion.py
python -m py_compile emotic/*.py caers/*.py
python -m pip wheel -q --no-deps . -w <scratchpad>   # xem wheel có đủ clip/ (kèm vocab), emotic/, caers/; xong thì xóa build/
```

Đọc `.ipynb` hoặc in tiếng Việt: dùng `python -X utf8` (console mặc định cp1252 sẽ lỗi; `PYTHONIOENCODING` bị bỏ qua khi chạy với `-I`).

## Kiến trúc thư viện `clip/`

- `clip.load(name, device, jit=False)` (`clip/clip.py`): `name` là tên model trong `_MODELS` (tải về `~/.cache/clip`, kiểm tra SHA256) **hoặc** đường dẫn checkpoint local. Thử mở như JIT archive trước, không được thì mở như state dict. Với `jit=False`, hàm gọi `model.build_model(state_dict)`, hàm này **suy ra kiến trúc từ shape của tensor** (có `visual.proj` → ViT, không có → ModifiedResNet). Trả về `(model, preprocess)`, `preprocess` = Resize bicubic → CenterCrop → Normalize theo CLIP, kích thước `visual.input_resolution`.
- **Dtype:** `build_model` chuyển trọng số sang **fp16**; chỉ khi `device == "cpu"` mới chuyển lại fp32. Trên GPU, `encode_image`/`encode_text` trả về fp16, nên phải `.float()` trước khi vào head, và cũng phải làm vậy nếu fine-tune CLIP.
- `CLIP.encode_text` lấy đặc trưng tại token EOT (`text.argmax(-1)`) rồi nhân `text_projection`.
- `clip.tokenize(texts, context_length=77, truncate=False)`: text dài hơn 77 token sẽ báo lỗi, trừ khi `truncate=True`.

## Môi trường Kaggle

- Dùng **torch mặc định của Kaggle** (2.11 tại 2026-12-28), không cài lại torch, không cần DGL. Cell 1 của `kaggle_emotic.ipynb` chỉ in phiên bản; không cần Restart kernel trừ khi cài lại package `emotic` trong cùng kernel.
- `num_workers=0` trên Kaggle: `build_loader` tự đặt về 0 khi có `KAGGLE_KERNEL_RUN_TYPE`.
- Phiên Kaggle hiện có **2 × Tesla T4**.

## Dữ liệu EMOTIC (Kaggle input)

Mọi split **khớp theo chỉ số dòng**: mẫu thứ i trong mọi file là cùng một người. Thêm nguồn dữ liệu mới thì phải giữ đúng thứ tự này.

- `data_root` (`emotic-npy`): `{train,val,test}_context.npy`, `{split}_body.npy` (ảnh numpy), `{split}_cat.npy` (multi-hot `[N, 26]`).
- `text_root` (`minh-emotic-texts`): `{split}.csv`, mô tả ở cột **`Output`** (NaN → `""`), tokenize với `truncate=True`; cột `Filename` dùng để kiểm tra thứ tự dòng với dữ liệu mặt và làm nhóm khi bootstrap.
- `face_root` (output của `emotic-extract-face.ipynb`): `{split}_faces.npy` (**chỉ các mặt cắt được**, M ≤ N ảnh 224×224×3) và `{split}_face_rows.csv` (đủ N dòng: `face_index` = vị trí trong `faces.npy` hoặc -1, `kind` full/partial, `conf`, `short_side` theo pixel ảnh gốc, `n_people`, `area_ratio`, `face_shared`). "Mặt rõ" được chọn lúc train bằng `face_conf_full`, `face_conf_partial`, `face_min_size` (`select_valid_faces`).
- Ảnh gốc và CSV gốc (có `BBox`) nằm ở máy người dùng: `E:\47.01.104.051_Bảo\HK7\Khóa luận\EMOTIC\` (`emotic.zip`, `train/val/test.csv`, 23266 / 3315 / 7203 dòng).
- Thứ tự 26 nhãn cố định trong `EMOTIC_CATEGORIES`. Không đổi.

## Mô hình EMOTIC (`emotic/model.py`)

- `FrozenClipEmotionClassifier`:
  - context, body (L2-normalize) → module theo `image_fusion` → `z_image`:
    - `concat` (A): Linear trên [context; body] (baseline cũ);
    - `body_context` (B): [t_b, t_c] → 2 lớp transformer (pre-norm) → mean → Linear;
    - `face_residual` (C): [t_b, t_c] → 1 lớp → `z_bc`; **chỉ mẫu có mặt rõ**: [t_f, h_b, h_c] → 1 lớp → mean → Linear khởi tạo 0 → Δ, cộng vào đúng dòng đó (`index_add`). Mẫu không có mặt rõ không đi vào nhánh mặt: không điền 0, không điền nhiễu, không token thay thế. B và C có số tham số gần bằng nhau (chênh khoảng 4%).
  - `fusion_case = image_text`: thêm text → `text_head` → `z_text`, `z = z_image + σ(γ_text)·z_text`; `fusion_case = image`: `z = z_image`.
  - output là `sigmoid(z)`.
  - mặt encode bằng chính CLIP đóng băng (`face_encoder = "clip"`) hoặc một model Hugging Face (`HFFaceEncoder`, cần `transformers`), chỉ encode các mặt có thật.
- CLIP (và face encoder) có `requires_grad=False` và luôn `eval()` (`model.set_mode`). Checkpoint chỉ lưu `trainable_state_dict()`; `train.py` load bằng `strict=False` rồi **báo lỗi** nếu thiếu/thừa key ngoài `clip_model.*`/`face_encoder.*`.
- Chỉ tạo module cho cấu hình đang chạy, nên "Trainable parameters" so sánh được giữa các cấu hình.
- `DiscreteLoss` (theo Kosti et al.): **lấy tổng (sum)**, `weight_type` = `mean` | `static` | `dynamic`; giá trị loss phụ thuộc batch size.

## CAER-S (`caers/`)

- `CAERS_CATEGORIES = [Anger, Disgust, Fear, Happy, Neutral, Sad, Surprise]` (thứ tự alphabet = thứ tự `ImageFolder`). **Chưa xác nhận** khớp với cách mã hóa nhãn trong dữ liệu của người dùng; phải hỏi lại trước khi dùng.
- `CAERSLoss`: cross-entropy trên **logits thô** `[B, 7]`, nhận nhãn `[B]` hoặc one-hot; **lấy trung bình (mean)**; tùy chọn `class_weights`, `label_smoothing`. Model CAER-S **không** được áp sigmoid/softmax trước loss (khác model EMOTIC).
- `compute_metrics(preds, labels, average="macro")`: accuracy + precision/recall/F1. Khi báo cáo phải ghi rõ kiểu average (macro/weighted).

## Giao thức đánh giá

- EMOTIC: metric chính là **mAP** trên 26 lớp (`test_scikit_ap`; lớp không có mẫu dương thì AP = 0), luôn kèm **AP từng lớp** (`compute_class_ap`).
- CAER-S: **accuracy, precision, recall, F1**, kèm báo cáo từng lớp và confusion matrix.
- Chọn checkpoint theo **metric trên tập val**, rồi báo cáo test bằng checkpoint đó. **Không tune trên tập test.**
- Seed mặc định 42. Ablation (`fusion_case`, loss weight, backbone CLIP…) chỉ đổi một yếu tố mỗi lần.
- Output trong `output_dir`, đặt tên theo `{fusion_case}_{image_fusion}`: `best_*.pt`, `last_*.pt`, `history_*.json`, `test_metrics_*.json` (kèm tỉ lệ mặt rõ, mAP trên nhóm có/không có mặt), `test_class_ap_*.csv`, `test_preds_*.npy`, `test_face_index_*.npy`, cùng `test_labels.npy`, `test_filenames.json`. Mỗi thí nghiệm dùng một `output_dir` riêng.
- So sánh có mặt / không mặt: C − B trên toàn bộ test, khoảng tin cậy 95% bằng `paired_bootstrap_map` (lấy mẫu lại theo ảnh, trung bình nhiều seed). Kết luận "tăng" chỉ khi cận dưới > 0.

## Quy ước làm việc

- **Sau khi sửa notebook**: in diff theo từng cell (`-` cũ / `+` mới), vì công cụ sửa notebook không hiện diff trong VS Code.
- Sửa notebook theo từng cell. Không ghi đè cả file `.ipynb`, vì sẽ mất output đã chạy trên Kaggle.
- Khi di chuyển hoặc gộp code: so sánh AST từng hàm cũ và mới để chứng minh logic không đổi.
- Đề xuất phương pháp mới: nói rõ đổi phần nào (backbone, head, fusion, loss), số tham số train thay đổi ra sao, so với baseline nào.
- Không bịa số liệu. Chỉ trích mAP/accuracy/F1 từ output hoặc file metrics thật.
- Không commit hay push trừ khi người dùng yêu cầu. Khi commit, chỉ đưa vào file liên quan đến việc đang làm; thay đổi riêng của người dùng giữ nguyên trừ khi họ muốn đưa vào.

## Tiến trình đang dở (cập nhật 2026-12-29)

**Đã bỏ hẳn DGL và nhánh graph** (người dùng quyết định). Đã thêm nhánh mặt có cổng cứng; plan đầy đủ ở `papers-idea/reports/Bỏ DGL và thêm nhánh mặt vào repo CLIP.md`. Chưa train lần nào.

Bước tiếp theo:
1. Người dùng tạo `.venv/` (torch 2.11.0 CPU) → Claude chạy `tests/test_face_fusion.py`, smoke test pipeline trên dữ liệu giả, cắt thử mặt trên vài ảnh gốc.
2. Người dùng push lên GitHub, upload ảnh gốc + CSV gốc lên Kaggle, chạy `emotic-extract-face.ipynb`, tạo dataset mặt.
3. Chạy `kaggle_emotic.ipynb` cell 1 → 7 với `epochs=2`, rồi cell 8 (so sánh A/B/C).

Việc tồn đọng khác:
- **DataParallel 2 GPU**: người dùng chọn làm sau. Thiết kế: chỉ bọc phần CLIP (`ClipFeatureEncoder` + `nn.DataParallel`), các head ở GPU 0; bỏ ép `num_workers=0`.
- 4 notebook người dùng đã xóa ở local (`clip-openai`, `clip-v3`, `emotic_frozen_clip_multilabel_kaggle`, `test_connection`) **chưa commit** — chờ người dùng xác nhận; bảng Cấu trúc ở trên vẫn còn nhắc chúng. `test_conn.ipynb` thay cho `test_connection.ipynb`.
- `setup.py`: `author="<tên tác giả>"` chưa điền. Đề xuất chuyển sang `pyproject.toml` bị người dùng dừng lại, chưa làm.
- Thứ tự nhãn CAER-S (`CAERS_CATEGORIES`) chưa xác nhận.
