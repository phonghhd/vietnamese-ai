# ViDoc-Vision Benchmark v1 & Lộ Trình Tinh Gọn Lõi `v32.0.0`

## 1. Bộ Chuẩn Đo Thực Nghiệm `ViDoc-Vision Benchmark v1`

`BoChuanDoThiGiacViDoc` (`ViDocVisionBenchmark`) là bộ chuẩn đo không mô phỏng (**Zero-Mock**), chạy hoàn toàn tái lập được trên CPU/GPU để đo kiểm 6 trục thị giác máy tính cạnh cho tài liệu Việt Nam:

1. **Deskew Angle Recovery (`uoc_luong_goc_nghieng_va_xoay_thang`)**: Đo sai số tuyệt đối trung bình (`MAE °`), sai số tối đa và độ trễ trung vị (`p50 ms`) trên 10 góc nghiêng từ `-10°` đến `+10°`.
2. **Document Layout BFS (`tim_bo_cuc_tai_lieu_bfs`)**: Đo `Precision / Recall / F1` cho phát hiện **con dấu đỏ hành chính**, **chữ ký mực xanh** và **bảng biểu** trên 4 lớp tài liệu Việt Nam (Hợp đồng, Hóa đơn VAT, Công văn, Biên bản sạch).
3. **Lá chắn Che PII Hình Ảnh NĐ 13/2023/NĐ-CP (`ChePIIHinhAnh`)**: Đo `Recall` phát hiện vùng nhạy cảm (khuôn mặt, dấu đỏ, chữ ký), tỷ lệ diện tích che phẫu thuật (`%`) và thông lượng (`trang/s`).
4. **Kho Đa Phương Thức `.vaidb` Mã hóa AES-256-GCM (`KhoDaPhuongThucVAIDB`)**: Đo `Recall@1`, `Recall@3`, `Recall@5`, `MRR@5` cho truy vấn tiếng Việt có dấu & không dấu, kèm quét byte thô trên đĩa xác minh **0 byte plaintext rò rỉ**.
5. **Huấn luyện Mạng CNN Giải Tích Thuần NumPy (`MangCNN`)**: Đo độ hội tụ hàm mất mát (`Loss`) và độ chính xác thực trên tập kiểm thử 4 lớp thị giác.
6. **Suy luận ONNX Runtime Thực Tế (5 Preset Ghim SHA-256)**: Tải & xác minh SHA-256 fail-closed cho `yunet-face`, `yunet-face-int8`, `scrfd-2.5g`, `doclayout-yolo`, `vietocr-onnx`, đo tốc độ suy luận thật (`p50 / p95 ms`, `FPS`) và `CER / WER` tiếng Việt.

### Cách chạy nhanh bằng CLI

```bash
# Chạy 5 trục Offline (không cần Internet)
vai benchmark-vision

# Chạy đủ 6 trục kèm tải & suy luận thật 5 mô hình ONNX ghim SHA-256
vai benchmark-vision --download-onnx --output reports/vidoc_vision_v1.json
```

### Số Liệu Đo Kiểm Thực Tế Trên Modal 8-vCPU (`2026-12-21`, Zero-GPU, Zero-Mock)

| Hạng mục đo thực tế | Kết quả đo trực tiếp | Ghi chú |
|---|---|---|
| **Deskew Angle Recovery (`-10°..+10°`)** | `MAE = 0.000°` · `Max = 0.000°` · `p50 = 475.4 ms` | 10/10 góc khớp tuyệt đối |
| **Document Layout BFS (20 tài liệu / 4 lớp VN)** | Dấu đỏ `F1=1.0` · Chữ ký `F1=1.0` · Bảng `F1=1.0` · `5.43 trang/s` | 0 FP / 0 FN trên CPU |
| **Visual PII Shield NĐ 13 (12 hồ sơ)** | Recall `100.0%` · Diện tích che phẫu thuật `4.64%` · `9.28 trang/s` | `p50 = 106.3 ms` |
| **Multimodal `.vaidb` AES-256-GCM (20 docs / 20 QA)** | `R@1 = 1.0` · `R@5 = 1.0` · `MRR@5 = 1.0` · `p50 = 0.542 ms` | `Zero-Plaintext-Leak = True` |
| **Analytical CNN (`MangCNN`, 12 epochs NumPy)** | Loss `1.2554 -> 0.0047` (`-99.62%`) · Test Acc `100.0%` | `217.8 ms` |
| **`yunet-face` / `yunet-face-int8` (`640×640`)** | `59.35 ms` (`16.85 FPS`) / `52.91 ms` (`18.90 FPS`) | SHA-256 Verified |
| **`scrfd-2.5g` ONNX (`640×640`, 5 landmarks)** | `41.22 ms` (`24.26 FPS`) | SHA-256 Verified |
| **`doclayout-yolo` ONNX (`1024×1024`, 71.8 MB)** | `833.22 ms` (`1.20 FPS`) · 7 vùng bố cục | SHA-256 Verified |
| **`vietocr-onnx` (147 MB, Zero-PyTorch/Tesseract)** | Mean CER `1.88%` · WER `9.09%` · `264.5 ms/dòng` | Tiếng Việt đủ dấu, SHA-256 Verified |

---

## 2. Lộ Trình Tinh Gọn Mã Nguồn Cho Vòng Đời `v32.0.0`

Từ `v31.2.0`, toàn bộ các module nguyên mẫu nghiên cứu / mô phỏng không thuộc lõi sản xuất đã được gắn `DeprecationWarning` tường minh và đăng ký trong `DANH_MUC_LOI_THOI_V32` (`vietnamese_ai.utils.feature_status`).

### Chạy kiểm toán tự động bằng CLI

```bash
vai audit-v32
vai audit-v32 --json
```

Công cụ `bao_cao_don_dep_v32()` thực hiện đồng thời 2 bước:
- Đếm chính xác số tệp và số dòng mã nguồn (LOC) sẽ được tách khỏi gói lõi khi nâng lên `v32.0.0`.
- Quét cây cú pháp **AST** trên toàn bộ các gói lõi sản xuất (`core`, `crypto`, `nlp`, `rag`, `security`, `vision`) để bảo đảm **0 phụ thuộc ngược** vào bất kỳ module lỗi thời nào.

### Bảng Di Trú Chính Thức (`v31.x` → `v32.0.0`)

| Module dự kiến tách/dọn ở `v32.0.0` | Trạng thái từ | Giải pháp sản xuất thay thế chính thức |
|---|---|---|
| `vietnamese_ai.federated` | `v31.2.0` | PyTorch Distributed / Flower / Ray Train |
| `vietnamese_ai.salm` | `v31.2.0` | `vietnamese_ai.training.alignment` (DPO / GRPO / ViAlign-SafeLoop) |
| `vietnamese_ai.edge.wasm_node` | `v31.2.0` | `vietnamese_ai.edge.native_inference` (GGUF / ONNX Runtime) |
| `vietnamese_ai.edge.webxr_node` | `v31.2.0` | `vietnamese_ai.vision` (Edge Vision BFS/DFS + ONNX Hub) |
| `vietnamese_ai.edge.tee_zkp_node` | `v31.2.0` | `vietnamese_ai.crypto.pqc` (NIST FIPS 203 ML-KEM-768 + FIPS 204 ML-DSA-65) |
| `vietnamese_ai.mobile.mobile_tools` | `v31.2.0` | EvoNet Desktop (Tauri v2 + Rust) & ONNX / GGUF Export |
| `vietnamese_ai.plugin.*` (shim cũ) | `v31.2.0` | `vietnamese_ai.plugins.finance.*` |
| `vietnamese_ai.serving.paged_attention` | `v31.2.0` | vLLM / `llama-server` / `EvoNetGateway` |
| `vietnamese_ai.extensions.web3` | `v31.2.0` | `vietnamese_ai.crypto.pqc` + `vietnamese_ai.crypto.merkle` |
