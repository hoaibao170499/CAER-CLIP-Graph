# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Trả lời người dùng bằng **tiếng Việt**; giữ nguyên thuật ngữ kỹ thuật tiếng Anh (mAP, backbone, fusion, checkpoint…).

## Mục tiêu dự án

Repo **CAER-CLIP-Graph** (https://github.com/hoaibao170499/CAER-CLIP-Graph) dựng trên [openai/CLIP](https://github.com/openai/CLIP), phục vụ bài báo về **context-aware emotion recognition** với CLIP đóng băng + nhánh text + nhánh graph, thực nghiệm trên hai dataset:

| Dataset | Bài toán | Loss | Metric | Package |
|---|---|---|---|---|
| **EMOTIC** | multi-label, 26 nhãn | `DiscreteLoss` (MSE có trọng số trên sigmoid) | mAP + AP từng lớp | `emotic/` |
| **CAER-S** | single-label, 7 lớp | cross-entropy | accuracy, precision, recall, F1 | `caers/` |

## Cấu trúc

| Đường dẫn | Vai trò |
|---|---|
| `clip/` | Code gốc của OpenAI. **Không sửa**; nếu bắt buộc phải sửa thì ghi rõ lý do. |
| `emotic/` | Code EMOTIC: `data.py`, `model.py`, `losses.py`, `metrics.py` (kèm `EMOTIC_CATEGORIES`), `train.py` (`train_and_evaluate(config)`), `utils.py` (hàm hỗ trợ: `check_config`/`REQUIRED_KEYS`/`VALID_VALUES`, `seed_everything`, `save_checkpoint`, `numpy_to_pil`, `get_graph_node_features`, `infer_clip_embed_dim`). Không có file config: config nằm trong notebook. |
| `caers/` | Code CAER-S: `__init__.py` (`CAERS_CATEGORIES`), `losses.py` (`CAERSLoss`), `metrics.py` (`compute_metrics`, `compute_class_report`, `compute_confusion_matrix`). **Chưa có** dataset, model và vòng train. |
| `notebooks/kaggle_emotic.ipynb` | Notebook chạy chính cho EMOTIC: cài môi trường → `pip install` repo → kiểm tra GPU/dữ liệu → `train_and_evaluate(CONFIG)` → tóm tắt. |
| `notebooks/test_connection.ipynb` | Kiểm tra kết nối Kaggle Jupyter Server và GPU. |
| `notebooks/clip-v3.ipynb`, `emotic_frozen_clip_multilabel_kaggle.ipynb`, `clip-openai.ipynb` | Notebook cũ, giữ để đối chiếu output (logic của `clip-v3` đã chuyển vào `emotic/`; `clip-openai` là baseline frozen CLIP + Linear). Không phát triển tiếp ở đây. |
| `setup.py`, `MANIFEST.in` | **Bắt buộc** cho `pip install git+...`. `find_packages()` tự lấy `clip`, `emotic`, `caers`; `MANIFEST.in` đóng gói file vocab BPE của CLIP. |
| `LICENSE` | MIT của OpenAI. Bắt buộc giữ. |

Nguyên tắc: **notebook mỏng, code nằm trong package**. Logic mới (model, loss, metric, dữ liệu) viết vào `emotic/` hoặc `caers/`. Notebook chỉ cài đặt, khai báo `CONFIG` và gọi hàm.

**Config EMOTIC (người dùng muốn config nằm hết trong notebook, không dùng file config.py):**
- Thí nghiệm mới: chỉ sửa cell 4 của `kaggle_emotic.ipynb`, gồm `EXPERIMENT_NAME` + dict `CONFIG` **đầy đủ** 17 khóa, có comment giá trị hợp lệ.
- `train_and_evaluate(CONFIG)` gọi `check_config` trước khi load CLIP/dữ liệu: báo lỗi khi thiếu khóa, có khóa lạ (gợi ý tên gần đúng) hoặc `fusion_case`/`loss_weight_type` sai.
- Thêm khóa mới: thêm vào `REQUIRED_KEYS` (và `VALID_VALUES` nếu có tập giá trị) trong `emotic/utils.py` **và** vào `CONFIG` ở cell 4.
- `train_and_evaluate` ghi `config.json` vào `output_dir`.

## Quy trình chạy (VS Code ↔ GitHub ↔ Kaggle)

1. Sửa code ở local (Windows, không có dữ liệu, không có torch).
2. Commit và push lên `main` (chỉ khi người dùng yêu cầu).
3. Trong VS Code, chọn kernel là Kaggle Jupyter Server. Chạy cell 2 của `kaggle_emotic.ipynb`: `pip install -q --force-reinstall --no-deps git+https://github.com/hoaibao170499/CAER-CLIP-Graph.git`, sau đó **restart kernel** rồi chạy lại từ đầu.
   - `--force-reinstall`: version trong `setup.py` không đổi, thiếu cờ này pip sẽ không lấy commit mới.
   - `--no-deps`: không để pip động vào torch/torchvision.
4. Phiên Kaggle cần: Accelerator **GPU**, Internet **On**, Add Input `emotic-npy`, `minh-emotic-texts`, `emotic-graphs`.

**Claude không chạy được cell trên Kaggle.** Người dùng tự chạy; Claude đọc output đã lưu trong file `.ipynb` để kiểm tra (execution_count, outputs).

## Kiểm tra ở local

Máy local không có torch/numpy/sklearn, nên chỉ kiểm tra được:

```bash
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

- Cell 1 của `kaggle_emotic.ipynb` chỉ cài `torch==2.4.0` cu124 + DGL (wheel `torch-2.4/cu124`) khi môi trường chưa đúng. Kiểm tra bằng `importlib.metadata`, không import torch. Nếu phải cài lại torch thì restart kernel.
- DGL phải khớp torch/CUDA. Lỗi import `dgl` thường là do lệch phiên bản. `emotic/__init__.py` đặt `DGLBACKEND=pytorch` trước khi import dgl.
- `num_workers=0` trên Kaggle: `build_loader` tự đặt về 0 khi có `KAGGLE_KERNEL_RUN_TYPE`.
- `test_connection.ipynb` từng cho `GPU available: False`. Luôn xác nhận GPU (cell 3) trước khi train.

## Dữ liệu EMOTIC (Kaggle input)

Mọi split **khớp theo chỉ số dòng**: mẫu thứ i trong mọi file là cùng một người. Thêm nguồn dữ liệu mới thì phải giữ đúng thứ tự này.

- `data_root` (`emotic-npy`): `{train,val,test}_context.npy`, `{split}_body.npy` (ảnh numpy), `{split}_cat.npy` (multi-hot `[N, 26]`).
- `text_root` (`minh-emotic-texts`): `{split}.csv`, mô tả ở cột **`Output`** (NaN → `""`), tokenize với `truncate=True`.
- `graph_root` (`emotic-graphs`): `{split}_graphs.bin` (DGL graph list, mỗi mẫu một graph; `graph_in_dim=300`). Key node feature được dò tự động trong `get_graph_node_features`; `edata["weight"]` (nếu có) làm trọng số cạnh.
- Thứ tự 26 nhãn cố định trong `EMOTIC_CATEGORIES`. Không đổi.

## Mô hình EMOTIC (`emotic/model.py`)

- `FrozenClipGraphEmotionClassifier`:
  - context + body (L2-normalize, ghép lại) → `image_head` → `z_image`
  - text → `text_head` → `z_text`
  - graph → `GraphEmotionPrior` (GraphConv, weighted sum pooling) → `z_graph`
  - fusion logit có gate theo từng nhãn: `z = z_image + σ(γ_text)·z_text + σ(γ_graph)·z_graph`
  - `fusion_case`: `image_graph` | `image_text` | `image_text_graph`
  - output là `sigmoid(z)`
- CLIP có `requires_grad=False` và luôn `eval()` (`set_model_mode`). Checkpoint chỉ lưu `trainable_state_dict()`, nên load bằng `strict=False`; phải kiểm tra key thiếu/thừa vì `strict=False` bỏ qua lỗi mà không báo.
- Hạn chế đã biết: nhánh không dùng của `fusion_case` vẫn được tính và vẫn được đếm vào "Trainable parameters". Đừng dùng con số này để so sánh số tham số giữa các cấu hình khi chưa sửa.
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
- Output trong `output_dir`, đặt tên theo `fusion_case`: `best_*.pt`, `last_*.pt`, `history_*.json`, `test_metrics_*.json`, `test_class_ap_*.csv`. Mỗi thí nghiệm dùng một `output_dir` riêng.

## Quy ước làm việc

- **Sau khi sửa notebook**: in diff theo từng cell (`-` cũ / `+` mới), vì công cụ sửa notebook không hiện diff trong VS Code.
- Sửa notebook theo từng cell. Không ghi đè cả file `.ipynb`, vì sẽ mất output đã chạy trên Kaggle.
- Khi di chuyển hoặc gộp code: so sánh AST từng hàm cũ và mới để chứng minh logic không đổi.
- Đề xuất phương pháp mới: nói rõ đổi phần nào (backbone, head, fusion, loss), số tham số train thay đổi ra sao, so với baseline nào.
- Không bịa số liệu. Chỉ trích mAP/accuracy/F1 từ output hoặc file metrics thật.
- Không commit hay push trừ khi người dùng yêu cầu. Khi commit, chỉ đưa vào file liên quan đến việc đang làm; thay đổi riêng của người dùng giữ nguyên trừ khi họ muốn đưa vào.
