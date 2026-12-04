# CLAUDE.md

Hướng dẫn cho Claude Code khi làm việc trong repo này. Trả lời người dùng bằng **tiếng Việt**; giữ nguyên thuật ngữ kỹ thuật tiếng Anh (mAP, backbone, fusion, checkpoint…).

## Mục tiêu dự án

Repo là bản clone của [openai/CLIP](https://github.com/openai/CLIP), được dùng làm nền cho thực nghiệm bài báo về **multi-label context-aware emotion recognition trên EMOTIC** (26 nhãn cảm xúc rời rạc, một người có thể mang nhiều nhãn).

## Cấu trúc

| Đường dẫn | Vai trò |
|---|---|
| `clip/` | Code gốc của OpenAI (`clip.load`, `clip.tokenize`, `model.py`). **Không sửa** nếu không thật cần thiết; nếu phải sửa thì ghi rõ lý do. |
| `notebooks/emotic_frozen_clip_multilabel_kaggle.ipynb` | Notebook thực nghiệm chính: frozen CLIP + text + graph (DGL), có `fusion_case`. |
| `notebooks/clip-openai.ipynb` | Baseline: frozen CLIP, ghép [context, body, text] rồi qua một `nn.Linear`. |
| `notebooks/test.ipynb` | Notebook nháp để kiểm tra môi trường. |


## Lệnh thường dùng

Không có bước build hay lint. Package `clip` được cài như một thư viện Python thông thường:

```bash
pip install -e .                      # cài thư viện clip từ repo local (cần torch, torchvision)
pytest                                # chạy test (CI: Python 3.8, torch 1.7.1/1.9.1/1.10.1, CPU)
```

## Kiến trúc thư viện `clip/`

- `clip.load(name, device, jit=False)` (`clip/clip.py`): tham số `name` là tên model trong `_MODELS` (tải về `~/.cache/clip` và kiểm tra SHA256) **hoặc** đường dẫn tới file checkpoint local. File được thử mở như JIT archive trước, nếu không được thì mở như state dict. Với `jit=False`, hàm sẽ gọi `model.build_model(state_dict)`, hàm này **suy ra toàn bộ kiến trúc từ shape của các tensor**: có `visual.proj` thì là ViT, không có thì là ModifiedResNet. Hàm trả về `(model, preprocess)`, trong đó `preprocess` gồm Resize bicubic → CenterCrop → Normalize theo mean/std của CLIP, với kích thước bằng `visual.input_resolution`.
- **Dtype:** `build_model` gọi `convert_weights` để chuyển trọng số sang **fp16**. Chỉ khi `device == "cpu"` thì `load` mới chuyển lại sang fp32. Vì vậy trên GPU, `encode_image` và `encode_text` trả về fp16. Notebook phải gọi `.float()` trước khi đưa vào head, và phải làm tương tự nếu muốn fine-tune CLIP.
- `CLIP.encode_text` lấy đặc trưng tại vị trí token EOT (`text.argmax(-1)`) rồi nhân với `text_projection`. `forward(image, text)` trả về cosine similarity nhân với `logit_scale.exp()` (khoảng 100).
- `clip.tokenize(texts, context_length=77, truncate=False)`: nếu text dài hơn 77 token, hàm sẽ báo lỗi, trừ khi đặt `truncate=True`.
- `hubconf.py`: tạo một entrypoint `torch.hub` cho mỗi model, tên được thay ký tự đặc biệt bằng `_` (ví dụ `ViT_B_32`).

## Môi trường chạy

- **Thực nghiệm chạy trên Kaggle (GPU)**, không chạy trên máy local. Máy local là Windows và không có dữ liệu; chỉ dùng để sửa code và notebook. Đừng tự chạy training ở local.
<!-- - Trên Kaggle, notebook cài CLIP bằng `pip install git+https://github.com/openai/CLIP.git`, **không dùng thư mục `clip/` của repo này**.  -->
- Kaggle P100 (sm_60): bản PyTorch mới có thể không hỗ trợ. Notebook có cờ `INSTALL_TORCH_FOR_P100` để cài torch 2.6.0 cu118; cài xong phải restart kernel.
- DGL phải khớp phiên bản torch và CUDA (ví dụ `torch==2.4.0` cu124 đi với wheel DGL `torch-2.4/cu124`). Lỗi import `dgl` thường là do lệch phiên bản.
- `num_workers=0` trên Kaggle: `build_loader` tự đặt về 0 khi có `KAGGLE_KERNEL_RUN_TYPE`.
- Khi đọc file `.ipynb` hoặc in tiếng Việt bằng Python ở local, đặt `PYTHONIOENCODING=utf-8`, vì console mặc định cp1252 sẽ lỗi.

## Dữ liệu (Kaggle input)

Mọi split đều **khớp theo chỉ số dòng (index)**: mẫu thứ i trong mọi file phải là cùng một người. Khi thêm nguồn dữ liệu mới, phải giữ đúng thứ tự này.

- `data_root` (`emotic-npy`): `{train,val,test}_context.npy`, `{split}_body.npy` (ảnh dạng numpy), `{split}_cat.npy` (nhãn multi-hot, shape `[N, 26]`).
- `text_root` (`minh-emotic-texts`): `{split}.csv`, mô tả nằm ở cột **`Output`** (NaN được thay bằng `""`). CLIP tokenize với `truncate=True`, tối đa 77 token.
- `graph_root` (`graph-100d`): `{split}_graphs_emotion_senticnet_100d.bin` (DGL graph list, mỗi mẫu một graph, node feature 100 chiều). Key của node feature được dò tự động trong `get_graph_node_features`; nếu có `edata["weight"]` thì dùng làm trọng số cạnh.
- Thứ tự 26 nhãn được cố định trong `EMOTIC_CATEGORIES` (Affection … Yearning). Không được đổi thứ tự.

## Mô hình (notebook chính)

- `FrozenClipGraphEmotionClassifier`:
  - Đặc trưng CLIP của context và body (đã L2-normalize) được ghép lại rồi qua `image_head` → `z_image`
  - Đặc trưng text → `text_head` → `z_text`
  - Graph → `GraphEmotionPrior` (GraphConv nhiều lớp, weighted sum pooling) → `z_graph`
  - Fusion dạng logit có cổng (gate) học được theo từng nhãn: `z = z_image + σ(γ_text)·z_text + σ(γ_graph)·z_graph`
  - `fusion_case`: `image_graph` | `image_text` | `image_text_graph`
  - Output là `sigmoid(z)`
- Toàn bộ tham số CLIP có `requires_grad=False` và luôn ở `eval()` (`set_model_mode`). Checkpoint chỉ lưu `trainable_state_dict()` (bỏ `clip_model.*`), nên khi load phải dùng `strict=False`. Cần kiểm tra lại các key thiếu hoặc thừa, vì `strict=False` sẽ bỏ qua lỗi mà không báo.
- Loss `DiscreteLoss` (theo baseline EMOTIC của Kosti et al.): MSE có trọng số trên xác suất sigmoid, **lấy tổng (sum) chứ không lấy trung bình**. `weight_type` là `mean` | `static` | `dynamic`. Khi so sánh loss giữa các cấu hình, nhớ rằng giá trị loss phụ thuộc batch size.

## Giao thức đánh giá

- Metric chính: **mAP** trên 26 lớp (`test_scikit_ap`, dùng sklearn `average_precision_score`). Lớp không có mẫu dương được tính AP = 0.
- Chọn checkpoint theo **val mAP tốt nhất**, sau đó báo cáo kết quả trên test với checkpoint đó. **Không tune hyperparameter trên tập test.**
- Luôn báo cáo kèm **AP theo từng lớp** (`compute_class_ap`), vì EMOTIC mất cân bằng nhãn rất mạnh.
- Seed mặc định là 42. Khi so sánh các cấu hình (ví dụ ablation giữa các `fusion_case`, loss weight, backbone CLIP), chỉ thay đổi một yếu tố mỗi lần và giữ nguyên seed cùng các hyperparameter khác.
- File output được đặt tên theo `fusion_case` và lưu trong `output_dir`: `best_*.pt`, `last_*.pt`, `history_*.json`, `test_metrics_*.json`, `test_class_ap_*.csv`.

## Quy ước làm việc

- **Sau khi sửa notebook**: in ra diff theo từng cell (`-` dòng cũ / `+` dòng mới) để người dùng đối chiếu, vì công cụ sửa notebook không hiển thị diff trong VS Code và phần lớn notebook chưa được git theo dõi.
- Sửa notebook theo từng cell bằng công cụ sửa notebook. Không ghi đè toàn bộ file `.ipynb`, vì sẽ mất output đã chạy trên Kaggle.
- Giữ hai notebook dùng chung các thành phần như `DiscreteLoss`, `test_scikit_ap`, `numpy_to_pil` và `EMOTIC_CATEGORIES`. Nếu sửa ở một notebook thì phải cập nhật cả notebook kia, hoặc đề xuất tách ra thành module `.py` dùng chung.
- Khi đề xuất phương pháp mới, cho biết nó thay đổi phần nào (backbone, head, fusion hay loss), số tham số huấn luyện thay đổi ra sao và nó so sánh với baseline nào.
- Không bịa số liệu kết quả. Chỉ trích dẫn mAP từ output hoặc file metrics thực tế mà người dùng cung cấp.
- Không commit hay push trừ khi người dùng yêu cầu.
