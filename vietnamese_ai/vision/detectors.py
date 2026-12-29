"""Phát hiện Khuôn mặt (YuNet/SCRFD ONNX + MTCNN kế thừa + Skin-BFS), Vật thể/Bố cục YOLO ONNX & Che PII Ảnh (NĐ 13/2023).

Kiến trúc Edge-First & Zero-Mock minh bạch:
- `nms_khung`, `resize_letterbox`, `giai_ma_toa_do_letterbox`: Thuần NumPy, không yêu cầu OpenCV.
- `BoPhatHienKhuonMat` (`EdgeFaceDetector`):
  1. Ưu tiên sản xuất: **YuNet ONNX** (`face_detection_yunet_2023mar.onnx`) & **SCRFD ONNX** chạy thật qua `onnxruntime`.
  2. Tương thích học thuật/so sánh: **MTCNN** (gọi `facenet-pytorch`/`mtcnn` nếu đã cài; báo rõ lỗi nếu `strict=True`).
  3. Dự phòng Zero-Dependency: Phân vùng sắc tố da **YCbCr + BFS Connected Components** (gắn nhãn rõ `skin_bfs_heuristic`).
- `BoPhatHienVatTheONNX` (`ONNXObjectAndLayoutDetector`): Giải mã chuẩn đầu ra **YOLO11 / YOLOv8 / DocLayout-YOLO ONNX**
  (hỗ trợ cả dạng `(1, 4+C, N)`, `(1, N, 4+C)` và post-NMS `(1, N, 6)`); dự phòng sang `tim_bo_cuc_tai_lieu_bfs`.
- `ChePIIHinhAnh` (`VisualPIIShield`): Che khuôn mặt, con dấu đỏ, chữ ký xanh, mã QR & vùng nhạy cảm trên ảnh CCCD/tài liệu
  theo Nghị định 13/2023/NĐ-CP trước khi gửi lên Cloud/LLM.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from vietnamese_ai.vision.cnn import TrinhChayONNXThiGiac
from vietnamese_ai.vision.image_ops import (
    KhungGioiHan,
    _gop_khung_chong_lap,
    gian_no_nhi_phan,
    lam_mo_vung_anh,
    phat_hien_bien_sobel,
    tach_dau_do_va_chu_ky_xanh,
    tim_bo_cuc_tai_lieu_bfs,
    tim_thanh_phan_lien_thong_bfs,
)

DOCLAYOUT_LABELS: Dict[int, str] = {
    0: "title",
    1: "plain_text",
    2: "abandon",
    3: "figure",
    4: "figure_caption",
    5: "table",
    6: "table_caption",
    7: "table_footnote",
    8: "isolate_formula",
    9: "formula_caption",
}


def nms_khung(
    khung_list: Sequence[KhungGioiHan],
    nguong_iou: float = 0.45,
    theo_nhan: bool = False,
) -> List[KhungGioiHan]:
    """Loại bỏ khung trùng lặp (Non-Maximum Suppression) chuẩn xác theo điểm tin cậy giảm dần."""
    if not khung_list:
        return []
    thresh = float(nguong_iou)
    ordered = sorted(khung_list, key=lambda b: float(b.do_tin_cay), reverse=True)
    kept: List[KhungGioiHan] = []
    for cand in ordered:
        suppressed = False
        for chosen in kept:
            if theo_nhan and cand.nhan != chosen.nhan:
                continue
            if cand.iou(chosen) > thresh:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept


def _resize_song_tuyen_numpy(anh_rgb: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Thay đổi kích thước ảnh `(H, W, C)` thuần NumPy bằng nội suy song tuyến (bilinear)."""
    h, w = anh_rgb.shape[:2]
    if h == new_h and w == new_w:
        return anh_rgb.astype(np.float32, copy=True)

    y_coords = np.linspace(0.0, max(0.0, float(h - 1)), new_h, dtype=np.float32)
    x_coords = np.linspace(0.0, max(0.0, float(w - 1)), new_w, dtype=np.float32)
    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (y_coords - y0)[:, None, None]
    wx = (x_coords - x0)[None, :, None]

    top = anh_rgb[y0][:, x0] * (1.0 - wx) + anh_rgb[y0][:, x1] * wx
    bot = anh_rgb[y1][:, x0] * (1.0 - wx) + anh_rgb[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _chuan_hoa_anh_rgb(anh: np.ndarray) -> np.ndarray:
    """Chuẩn hóa đầu vào ảnh 2D/3D sang mảng RGB 3 kênh `float32`."""
    arr = np.asarray(anh, dtype=np.float32)
    if arr.ndim == 2:
        return np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=-1)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return arr[..., :3]
    raise ValueError(f"Định dạng ảnh không hợp lệ cho detector: shape={arr.shape}")


def resize_letterbox(
    anh: np.ndarray,
    kich_thuoc_dich: Tuple[int, int] = (640, 640),
    gia_tri_dem: float = 114.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Co giãn ảnh bảo toàn tỷ lệ khung hình (Letterbox) thuần NumPy cho đầu vào YOLO/YuNet/SCRFD.

    Args:
        anh: Mảng ảnh `(H, W)` hoặc `(H, W, 3/4)`.
        kich_thuoc_dich: `(dst_h, dst_w)` kích thước đích.
        gia_tri_dem: Giá trị pixel vùng đệm (mặc định 114.0 chuẩn YOLO).

    Returns:
        `(anh_letterbox_float32, meta_quy_doi)`
    """
    rgb = _chuan_hoa_anh_rgb(anh)
    orig_h, orig_w = rgb.shape[:2]
    dst_h, dst_w = int(kich_thuoc_dich[0]), int(kich_thuoc_dich[1])
    if dst_h <= 0 or dst_w <= 0:
        raise ValueError(f"Kích thước đích không hợp lệ: {kich_thuoc_dich}")

    scale = min(float(dst_w) / max(1.0, float(orig_w)), float(dst_h) / max(1.0, float(orig_h)))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = _resize_song_tuyen_numpy(rgb, new_h, new_w)

    pad_left = (dst_w - new_w) // 2
    pad_top = (dst_h - new_h) // 2
    canvas = np.full((dst_h, dst_w, 3), float(gia_tri_dem), dtype=np.float32)
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized

    meta: Dict[str, float] = {
        "scale": float(scale),
        "pad_x": float(pad_left),
        "pad_y": float(pad_top),
        "orig_h": float(orig_h),
        "orig_w": float(orig_w),
        "dst_h": float(dst_h),
        "dst_w": float(dst_w),
    }
    return canvas, meta


def giai_ma_toa_do_letterbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    meta: Mapping[str, float],
) -> Tuple[int, int, int, int]:
    """Quy đổi tọa độ bounding box từ không gian letterbox về tọa độ pixel ảnh gốc."""
    scale = max(1e-6, float(meta["scale"]))
    pad_x = float(meta["pad_x"])
    pad_y = float(meta["pad_y"])
    max_w = max(0, int(round(meta["orig_w"])) - 1)
    max_h = max(0, int(round(meta["orig_h"])) - 1)

    ox1 = int(round(max(0.0, min(float(max_w), (float(x1) - pad_x) / scale))))
    oy1 = int(round(max(0.0, min(float(max_h), (float(y1) - pad_y) / scale))))
    ox2 = int(round(max(float(ox1), min(float(max_w), (float(x2) - pad_x) / scale))))
    oy2 = int(round(max(float(oy1), min(float(max_h), (float(y2) - pad_y) / scale))))
    return ox1, oy1, ox2, oy2


def _giai_ma_diem_moc_letterbox(
    kps: Sequence[Tuple[float, float]],
    meta: Mapping[str, float],
) -> List[Tuple[float, float]]:
    """Quy đổi danh sách điểm mốc (landmarks) từ không gian letterbox về ảnh gốc."""
    scale = max(1e-6, float(meta["scale"]))
    pad_x = float(meta["pad_x"])
    pad_y = float(meta["pad_y"])
    max_w = max(0.0, float(meta["orig_w"]) - 1.0)
    max_h = max(0.0, float(meta["orig_h"]) - 1.0)
    out: List[Tuple[float, float]] = []
    for px, py in kps:
        ox = max(0.0, min(max_w, (float(px) - pad_x) / scale))
        oy = max(0.0, min(max_h, (float(py) - pad_y) / scale))
        out.append((ox, oy))
    return out


# =============================================================================
# Bộ giải mã Tensor ONNX thực tế: YuNet, SCRFD & YOLO11/DocLayout-YOLO
# =============================================================================
def giai_ma_yunet_outputs(
    outputs: Sequence[np.ndarray],
    kich_thuoc_vao: Tuple[int, int],
    meta: Mapping[str, float],
    nguong_tin_cay: float = 0.6,
    nguong_nms: float = 0.35,
    strides: Tuple[int, int, int] = (8, 16, 32),
) -> List[KhungGioiHan]:
    """Giải mã chuẩn đầu ra YuNet ONNX (12 tensor: cls[3], obj[3], bbox[3], kps[3] hoặc 9 tensor không kps)."""
    n_strides = len(strides)
    if len(outputs) not in (n_strides * 3, n_strides * 4):
        raise ValueError(
            f"YuNet ONNX yêu cầu {n_strides * 3} hoặc {n_strides * 4} tensor đầu ra, nhận {len(outputs)}."
        )
    has_kps = len(outputs) == n_strides * 4
    in_h, in_w = int(kich_thuoc_vao[0]), int(kich_thuoc_vao[1])
    candidates: List[KhungGioiHan] = []

    for idx, stride in enumerate(strides):
        cls_arr = np.asarray(outputs[idx], dtype=np.float32).reshape(-1)
        obj_arr = np.asarray(outputs[idx + n_strides], dtype=np.float32).reshape(-1)
        bbox_arr = np.asarray(outputs[idx + 2 * n_strides], dtype=np.float32).reshape(-1, 4)
        kps_arr = (
            np.asarray(outputs[idx + 3 * n_strides], dtype=np.float32).reshape(-1, 10)
            if has_kps
            else None
        )

        fh = (in_h + stride - 1) // stride
        fw = (in_w + stride - 1) // stride
        total = min(len(cls_arr), len(obj_arr), len(bbox_arr), fh * fw)
        if total <= 0:
            continue

        scores = np.sqrt(np.clip(cls_arr[:total], 0.0, 1.0) * np.clip(obj_arr[:total], 0.0, 1.0))
        keep_idx = np.nonzero(scores >= float(nguong_tin_cay))[0]
        if keep_idx.size == 0:
            continue

        for pos in keep_idx.tolist():
            row = pos // fw
            col = pos % fw
            dx, dy, dw, dh = bbox_arr[pos]
            cx = (float(col) + float(dx)) * float(stride)
            cy = (float(row) + float(dy)) * float(stride)
            bw = float(np.exp(np.clip(dw, -10.0, 10.0))) * float(stride)
            bh = float(np.exp(np.clip(dh, -10.0, 10.0))) * float(stride)
            ox1, oy1, ox2, oy2 = giai_ma_toa_do_letterbox(
                cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0, meta
            )
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            landmarks: Optional[List[Tuple[float, float]]] = None
            if kps_arr is not None and pos < len(kps_arr):
                raw_kps = [
                    ((float(col) + float(kps_arr[pos, 2 * k])) * float(stride),
                     (float(row) + float(kps_arr[pos, 2 * k + 1])) * float(stride))
                    for k in range(5)
                ]
                landmarks = _giai_ma_diem_moc_letterbox(raw_kps, meta)

            candidates.append(
                KhungGioiHan(
                    x1=ox1,
                    y1=oy1,
                    x2=ox2,
                    y2=oy2,
                    dien_tich=(ox2 - ox1 + 1) * (oy2 - oy1 + 1),
                    nhan="face",
                    do_tin_cay=float(scores[pos]),
                    diem_moc=landmarks,
                )
            )

    return nms_khung(candidates, nguong_iou=nguong_nms, theo_nhan=False)


def giai_ma_scrfd_outputs(
    outputs: Sequence[np.ndarray],
    kich_thuoc_vao: Tuple[int, int],
    meta: Mapping[str, float],
    nguong_tin_cay: float = 0.6,
    nguong_nms: float = 0.35,
    strides: Tuple[int, int, int] = (8, 16, 32),
) -> List[KhungGioiHan]:
    """Giải mã chuẩn đầu ra SCRFD ONNX (6 tensor: scores[3], bboxes[3] hoặc 9 tensor kèm 5 landmarks kps[3])."""
    fmc = len(strides)
    if len(outputs) not in (fmc * 2, fmc * 3):
        raise ValueError(
            f"SCRFD ONNX yêu cầu {fmc * 2} hoặc {fmc * 3} tensor đầu ra, nhận {len(outputs)}."
        )
    has_kps = len(outputs) == fmc * 3
    in_h, in_w = int(kich_thuoc_vao[0]), int(kich_thuoc_vao[1])
    candidates: List[KhungGioiHan] = []

    for idx, stride in enumerate(strides):
        scores = np.asarray(outputs[idx], dtype=np.float32).reshape(-1)
        bboxes = np.asarray(outputs[idx + fmc], dtype=np.float32).reshape(-1, 4) * float(stride)
        kps = (
            np.asarray(outputs[idx + 2 * fmc], dtype=np.float32).reshape(-1, 10) * float(stride)
            if has_kps
            else None
        )

        fh = max(1, in_h // stride)
        fw = max(1, in_w // stride)
        grid_cells = fh * fw
        num_anchors = max(1, int(round(len(scores) / float(grid_cells))))
        yy, xx = np.mgrid[:fh, :fw]
        centers = np.stack([xx, yy], axis=-1).reshape(-1, 2).astype(np.float32) * float(stride)
        if num_anchors > 1:
            centers = np.repeat(centers, num_anchors, axis=0)

        total = min(len(scores), len(bboxes), len(centers))
        keep_idx = np.nonzero(scores[:total] >= float(nguong_tin_cay))[0]
        if keep_idx.size == 0:
            continue

        for pos in keep_idx.tolist():
            cx, cy = float(centers[pos, 0]), float(centers[pos, 1])
            dl, dt, dr, db = bboxes[pos]
            ox1, oy1, ox2, oy2 = giai_ma_toa_do_letterbox(
                cx - float(dl), cy - float(dt), cx + float(dr), cy + float(db), meta
            )
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            landmarks: Optional[List[Tuple[float, float]]] = None
            if kps is not None and pos < len(kps):
                raw_kps = [
                    (cx + float(kps[pos, 2 * k]), cy + float(kps[pos, 2 * k + 1]))
                    for k in range(5)
                ]
                landmarks = _giai_ma_diem_moc_letterbox(raw_kps, meta)

            candidates.append(
                KhungGioiHan(
                    x1=ox1,
                    y1=oy1,
                    x2=ox2,
                    y2=oy2,
                    dien_tich=(ox2 - ox1 + 1) * (oy2 - oy1 + 1),
                    nhan="face",
                    do_tin_cay=float(scores[pos]),
                    diem_moc=landmarks,
                )
            )

    return nms_khung(candidates, nguong_iou=nguong_nms, theo_nhan=False)


def giai_ma_yolo_outputs(
    raw_output: np.ndarray,
    meta: Mapping[str, float],
    nhan_lop: Optional[Mapping[int, str]] = None,
    nguong_tin_cay: float = 0.35,
    nguong_nms: float = 0.45,
) -> List[KhungGioiHan]:
    """Giải mã đầu ra YOLO11 / YOLOv8 / DocLayout-YOLO ONNX.

    Hỗ trợ tự động 3 định dạng xuất ONNX phổ biến:
    - `(1, 4 + C, N)` hoặc `(4 + C, N)` chuẩn Ultralytics YOLOv8/YOLO11 (`cx, cy, w, h, cls_0..cls_{C-1}`).
    - `(1, N, 4 + C)` hoặc `(N, 4 + C)` dạng chuyển vị.
    - `(1, N, 6)` hoặc `(N, 6)` dạng End-to-End Post-NMS (`x1, y1, x2, y2, score, class_id`).
    """
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return []

    labels_map = dict(nhan_lop) if nhan_lop is not None else DOCLAYOUT_LABELS
    candidates: List[KhungGioiHan] = []

    # Trường hợp End-to-End Post-NMS: (N, 6) với cột [x1, y1, x2, y2, conf, cls_id]
    if arr.shape[1] == 6 and arr.shape[0] != 6:
        for row in arr:
            score = float(row[4])
            if score < float(nguong_tin_cay):
                continue
            cls_id = int(round(float(row[5])))
            ox1, oy1, ox2, oy2 = giai_ma_toa_do_letterbox(
                float(row[0]), float(row[1]), float(row[2]), float(row[3]), meta
            )
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            candidates.append(
                KhungGioiHan(
                    x1=ox1,
                    y1=oy1,
                    x2=ox2,
                    y2=oy2,
                    dien_tich=(ox2 - ox1 + 1) * (oy2 - oy1 + 1),
                    nhan=labels_map.get(cls_id, f"class_{cls_id}"),
                    do_tin_cay=score,
                )
            )
        return nms_khung(candidates, nguong_iou=nguong_nms, theo_nhan=True)

    # Chuẩn hóa về (N, 4 + C): Ultralytics mặc định xuất (4 + C, N) với số hàng nhỏ hơn số cột
    preds = arr.T if arr.shape[0] < arr.shape[1] else arr
    if preds.shape[1] < 5:
        return []

    boxes_xywh = preds[:, :4]
    cls_scores = preds[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    best_scores = cls_scores[np.arange(len(preds)), cls_ids]
    keep_idx = np.nonzero(best_scores >= float(nguong_tin_cay))[0]

    for idx in keep_idx.tolist():
        cx, cy, bw, bh = boxes_xywh[idx]
        ox1, oy1, ox2, oy2 = giai_ma_toa_do_letterbox(
            float(cx - bw / 2.0),
            float(cy - bh / 2.0),
            float(cx + bw / 2.0),
            float(cy + bh / 2.0),
            meta,
        )
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        cid = int(cls_ids[idx])
        candidates.append(
            KhungGioiHan(
                x1=ox1,
                y1=oy1,
                x2=ox2,
                y2=oy2,
                dien_tich=(ox2 - ox1 + 1) * (oy2 - oy1 + 1),
                nhan=labels_map.get(cid, f"class_{cid}"),
                do_tin_cay=float(best_scores[idx]),
            )
        )

    return nms_khung(candidates, nguong_iou=nguong_nms, theo_nhan=True)


# =============================================================================
# Bộ Phát Hiện Khuôn Mặt (YuNet / SCRFD ONNX + MTCNN Kế Thừa + Skin-BFS)
# =============================================================================
def _tu_dong_khop_kich_thuoc_onnx(
    runtime: Optional[TrinhChayONNXThiGiac],
    mac_dinh: Tuple[int, int],
) -> Tuple[int, int]:
    """Đọc kích thước đầu vào tĩnh `(H, W)` từ đồ thị ONNX nếu mô hình cố định chiều ảnh."""
    if runtime is None:
        return mac_dinh
    try:
        inps = runtime._session.get_inputs()
        if inps and len(inps[0].shape) == 4:
            h_dim, w_dim = inps[0].shape[2], inps[0].shape[3]
            if isinstance(h_dim, int) and isinstance(w_dim, int) and h_dim > 0 and w_dim > 0:
                return (h_dim, w_dim)
    except Exception:
        pass
    return mac_dinh


class BoPhatHienKhuonMat:
    """Bộ phát hiện khuôn mặt Edge-First (`EdgeFaceDetector`).

    Hỗ trợ minh bạch 4 chế độ:
    - `yunet_onnx`: Chạy thật mô hình YuNet ONNX (~230KB, nhanh ~5ms trên CPU, khuyến nghị 2026).
    - `scrfd_onnx`: Chạy thật mô hình SCRFD ONNX (~2.5MB, độ chính xác cao trên mặt nhỏ/nghiêng).
    - `mtcnn`: Chế độ so sánh/kế thừa gọi thư viện `facenet-pytorch` hoặc `mtcnn` nếu cài đặt.
    - `skin_bfs_fallback`: Dự phòng Zero-Dependency dùng không gian màu YCbCr + BFS Connected Components
      (ghi rõ nhãn `skin_bfs_heuristic`, chỉ dùng khi không có file trọng số ONNX).
    """

    def __init__(
        self,
        che_do: str = "auto",
        duong_dan_onnx: Optional[Union[str, Path]] = None,
        kich_thuoc_dau_vao: Tuple[int, int] = (320, 320),
        nguong_tin_cay: float = 0.6,
        nguong_nms: float = 0.35,
        strict: bool = False,
        nha_cung_cap: Optional[Sequence[str]] = None,
    ) -> None:
        self.che_do_yeu_cau = str(che_do).strip().lower()
        self.duong_dan_onnx = Path(duong_dan_onnx) if duong_dan_onnx is not None else None
        self.kich_thuoc_dau_vao = (int(kich_thuoc_dau_vao[0]), int(kich_thuoc_dau_vao[1]))
        self.nguong_tin_cay = float(nguong_tin_cay)
        self.nguong_nms = float(nguong_nms)
        self.strict = bool(strict)
        self._runtime: Optional[TrinhChayONNXThiGiac] = None
        self._mtcnn_backend: Any = None
        self._mtcnn_loai: str = ""
        self.thong_tin_lan_chay_cuoi: Dict[str, Any] = {}

        if self.che_do_yeu_cau in ("yunet_onnx", "scrfd_onnx") or (
            self.che_do_yeu_cau == "auto" and self.duong_dan_onnx is not None
        ):
            if self.duong_dan_onnx is None:
                if self.strict:
                    raise ValueError(f"Chế độ '{self.che_do_yeu_cau}' bắt buộc truyền `duong_dan_onnx`.")
            else:
                try:
                    self._runtime = TrinhChayONNXThiGiac(
                        self.duong_dan_onnx, nha_cung_cap=nha_cung_cap
                    )
                    self.kich_thuoc_dau_vao = _tu_dong_khop_kich_thuoc_onnx(
                        self._runtime, self.kich_thuoc_dau_vao
                    )
                except (FileNotFoundError, RuntimeError):
                    if self.strict:
                        raise
                    self._runtime = None

        if self.che_do_yeu_cau == "mtcnn":
            self._khoi_tao_mtcnn_tuy_chon()

    def _khoi_tao_mtcnn_tuy_chon(self) -> None:
        try:
            from facenet_pytorch import MTCNN as FacenetMTCNN  # type: ignore

            self._mtcnn_backend = FacenetMTCNN(keep_all=True)
            self._mtcnn_loai = "facenet_pytorch"
            return
        except ImportError:
            pass
        try:
            from mtcnn import MTCNN as LegacyMTCNN  # type: ignore

            self._mtcnn_backend = LegacyMTCNN()
            self._mtcnn_loai = "mtcnn"
            return
        except ImportError:
            if self.strict:
                raise RuntimeError(
                    "Chế độ `mtcnn` (kế thừa 2016) yêu cầu cài `facenet-pytorch` hoặc `mtcnn`. "
                    "Khuyến nghị sản xuất 2026: dùng `che_do='yunet_onnx'` hoặc `'scrfd_onnx'` với "
                    "`pip install 'vietnamese-ai[vision-onnx]'` (nhanh hơn 10-20x trên CPU)."
                )

    def _phat_hien_skin_bfs(self, rgb: np.ndarray) -> List[KhungGioiHan]:
        """Phát hiện vùng khuôn mặt dự phòng bằng sắc tố da YCbCr + BFS Connected Components."""
        h, w = rgb.shape[:2]
        r = rgb[..., 0]
        g = rgb[..., 1]
        b = rgb[..., 2]
        # Công thức chuyển đổi ITU-R BT.601 chuẩn sang YCbCr
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b

        skin_mask = (y >= 55.0) & (cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0)
        if not np.any(skin_mask):
            return []
        min_area = max(36, int((h * w) * 0.002))
        dilated = gian_no_nhi_phan(skin_mask, kich_thuoc_y=3, kich_thuoc_x=3)
        _, raw_boxes = tim_thanh_phan_lien_thong_bfs(
            dilated, ket_noi=8, dien_tich_toi_thieu=min_area, nhan_mac_dinh="face"
        )
        faces: List[KhungGioiHan] = []
        for box in raw_boxes:
            aspect = float(box.rong) / max(1.0, float(box.cao))
            box_area = float(max(1, box.rong * box.cao))
            # Tỷ lệ độ phủ pixel da thật bên trong khung (solidity)
            true_skin = float(np.sum(skin_mask[box.y1 : box.y2 + 1, box.x1 : box.x2 + 1]))
            solidity = true_skin / box_area
            if 0.50 <= aspect <= 1.65 and solidity >= 0.32:
                # Điểm tin cậy heuristic tỷ lệ theo solidity, giới hạn <= 0.85 để không nhầm với model neural
                conf = min(0.85, max(0.35, solidity))
                faces.append(
                    KhungGioiHan(
                        x1=box.x1,
                        y1=box.y1,
                        x2=box.x2,
                        y2=box.y2,
                        dien_tich=int(true_skin),
                        nhan="face",
                        do_tin_cay=conf,
                    )
                )
        return nms_khung(faces, nguong_iou=self.nguong_nms, theo_nhan=False)

    def _phat_hien_mtcnn(self, rgb: np.ndarray) -> List[KhungGioiHan]:
        img_u8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        faces: List[KhungGioiHan] = []
        if self._mtcnn_loai == "facenet_pytorch":
            boxes, probs, landmarks = self._mtcnn_backend.detect(img_u8, landmarks=True)
            if boxes is None:
                return []
            for i, b in enumerate(boxes):
                score = float(probs[i]) if probs is not None and probs[i] is not None else 0.0
                if score < self.nguong_tin_cay:
                    continue
                kps = (
                    [(float(pt[0]), float(pt[1])) for pt in landmarks[i]]
                    if landmarks is not None and landmarks[i] is not None
                    else None
                )
                x1, y1, x2, y2 = int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3]))
                faces.append(
                    KhungGioiHan(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        dien_tich=max(1, (x2 - x1 + 1) * (y2 - y1 + 1)),
                        nhan="face",
                        do_tin_cay=score,
                        diem_moc=kps,
                    )
                )
            return nms_khung(faces, nguong_iou=self.nguong_nms)

        raw = self._mtcnn_backend.detect_faces(img_u8)
        for item in raw or []:
            score = float(item.get("confidence", 0.0))
            if score < self.nguong_tin_cay:
                continue
            bx, by, bw, bh = item["box"]
            kp_dict = item.get("keypoints") or {}
            kps = (
                [
                    (float(kp_dict[k][0]), float(kp_dict[k][1]))
                    for k in ("left_eye", "right_eye", "nose", "mouth_left", "mouth_right")
                    if k in kp_dict
                ]
                or None
            )
            faces.append(
                KhungGioiHan(
                    x1=max(0, int(bx)),
                    y1=max(0, int(by)),
                    x2=max(0, int(bx + bw)),
                    y2=max(0, int(by + bh)),
                    dien_tich=max(1, int(bw * bh)),
                    nhan="face",
                    do_tin_cay=score,
                    diem_moc=kps,
                )
            )
        return nms_khung(faces, nguong_iou=self.nguong_nms)

    def _chon_che_do_onnx(self, outputs: Sequence[np.ndarray]) -> str:
        if self.che_do_yeu_cau in ("yunet_onnx", "scrfd_onnx"):
            return self.che_do_yeu_cau
        name_lower = str(self.duong_dan_onnx or "").lower()
        if "scrfd" in name_lower or len(outputs) == 6:
            return "scrfd_onnx"
        if "yunet" in name_lower or len(outputs) == 12:
            return "yunet_onnx"
        return "scrfd_onnx" if len(outputs) == 9 else "yunet_onnx"

    def phat_hien(self, anh_rgb: np.ndarray) -> List[KhungGioiHan]:
        """Phát hiện danh sách khuôn mặt trong ảnh RGB `(H, W, 3)`."""
        t0 = time.perf_counter()
        rgb = _chuan_hoa_anh_rgb(anh_rgb)

        if self._runtime is not None:
            canvas, meta = resize_letterbox(rgb, kich_thuoc_dich=self.kich_thuoc_dau_vao, gia_tri_dem=0.0)
            # Tiền xử lý chuẩn: YuNet dùng BGR [0..255], SCRFD dùng RGB chuẩn hóa (x - 127.5)/128
            hint_scrfd = self.che_do_yeu_cau == "scrfd_onnx" or "scrfd" in str(self.duong_dan_onnx or "").lower()
            if hint_scrfd:
                tensor = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None, ...].astype(np.float32)
            else:
                bgr = canvas[..., ::-1]
                tensor = bgr.transpose(2, 0, 1)[None, ...].astype(np.float32)

            outputs = self._runtime.suy_luan(tensor)
            mode_used = self._chon_che_do_onnx(outputs)
            if mode_used == "scrfd_onnx":
                boxes = giai_ma_scrfd_outputs(
                    outputs,
                    self.kich_thuoc_dau_vao,
                    meta,
                    nguong_tin_cay=self.nguong_tin_cay,
                    nguong_nms=self.nguong_nms,
                )
            else:
                boxes = giai_ma_yunet_outputs(
                    outputs,
                    self.kich_thuoc_dau_vao,
                    meta,
                    nguong_tin_cay=self.nguong_tin_cay,
                    nguong_nms=self.nguong_nms,
                )
            self.thong_tin_lan_chay_cuoi = {
                "phuong_phap": mode_used,
                "la_du_phong": False,
                "providers": list(self._runtime.active_providers),
                "so_khuon_mat": len(boxes),
                "thoi_gian_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "canh_bao": "",
            }
            return boxes

        if self._mtcnn_backend is not None:
            boxes = self._phat_hien_mtcnn(rgb)
            self.thong_tin_lan_chay_cuoi = {
                "phuong_phap": f"mtcnn_legacy ({self._mtcnn_loai})",
                "la_du_phong": False,
                "so_khuon_mat": len(boxes),
                "thoi_gian_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "canh_bao": (
                    "MTCNN là kiến trúc 2016 dành cho mục đích tương thích/so sánh; "
                    "khuyến nghị YuNet hoặc SCRFD ONNX cho sản xuất 2026."
                ),
            }
            return boxes

        # Zero-dependency heuristic fallback (minh bạch 100%, không giả lập mạng nơ-ron)
        boxes = self._phat_hien_skin_bfs(rgb)
        warn = (
            "Đang chạy chế độ dự phòng heuristic YCbCr+BFS (zero-dependency) do chưa truyền tệp mô hình "
            "YuNet/SCRFD `.onnx`. Khuyến nghị cung cấp `.onnx` cho độ chính xác sản xuất."
        )
        if self.che_do_yeu_cau == "mtcnn":
            warn = (
                "Thư viện `facenet-pytorch`/`mtcnn` chưa được cài đặt; đã chuyển minh bạch sang "
                "dự phòng YCbCr+BFS (hoặc chuyển sang YuNet/SCRFD ONNX để đạt tốc độ cao nhất)."
            )
        self.thong_tin_lan_chay_cuoi = {
            "phuong_phap": "skin_bfs_heuristic",
            "la_du_phong": True,
            "so_khuon_mat": len(boxes),
            "thoi_gian_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "canh_bao": warn,
        }
        return boxes

    def phat_hien_kem_bao_cao(self, anh_rgb: np.ndarray) -> Dict[str, Any]:
        """Trả về danh sách khuôn mặt kèm đầy đủ siêu dữ liệu minh bạch."""
        boxes = self.phat_hien(anh_rgb)
        return {
            **self.thong_tin_lan_chay_cuoi,
            "khuon_mat": [b.to_dict() for b in boxes],
        }

    @classmethod
    def tu_hub(
        cls,
        preset: str = "yunet-face",
        *,
        thu_muc_luu: Optional[Union[str, Path]] = None,
        tu_dong_tai: bool = False,
        nguong_tin_cay: float = 0.6,
        nguong_nms: float = 0.35,
        strict: bool = False,
        nha_cung_cap: Optional[Sequence[str]] = None,
    ) -> "BoPhatHienKhuonMat":
        """Khởi tạo trực tiếp bộ phát hiện khuôn mặt từ preset Vision Hub (`yunet-face`, `yunet-face-int8`, `scrfd-2.5g`)."""
        from vietnamese_ai.edge.model_hub import QuanLyMoHinhEdge

        hub = QuanLyMoHinhEdge(thu_muc_luu=thu_muc_luu)
        ma = preset.strip().lower()
        if ma not in hub.danh_muc_thi_giac:
            raise ValueError(f"Preset khuôn mặt '{preset}' không có trong Vision Hub.")
        info = hub.danh_muc_thi_giac[ma]
        onnx_path = hub.tim_mo_hinh_thi_giac(ma)
        if onnx_path is None and tu_dong_tai:
            res = hub.tai_mo_hinh_thi_giac(ma, chay_that=True)
            onnx_path = Path(str(res["duong_dan_onnx"]))
        che_do = "scrfd_onnx" if info.loai == "face_scrfd" else "yunet_onnx"
        if onnx_path is None and not strict:
            che_do = "auto"
        return cls(
            che_do=che_do,
            duong_dan_onnx=onnx_path,
            kich_thuoc_dau_vao=info.kich_thuoc_dau_vao,
            nguong_tin_cay=nguong_tin_cay,
            nguong_nms=nguong_nms,
            strict=strict,
            nha_cung_cap=nha_cung_cap,
        )

    from_hub = tu_hub


# =============================================================================
# Bộ Phát Hiện Vật Thể & Bố Cục Tài Liệu YOLO11 / DocLayout-YOLO ONNX
# =============================================================================
class BoPhatHienVatTheONNX:
    """Bộ phát hiện vật thể & bố cục tài liệu dùng YOLO11/YOLOv8/DocLayout-YOLO ONNX (`ONNXObjectAndLayoutDetector`)."""

    def __init__(
        self,
        duong_dan_onnx: Optional[Union[str, Path]] = None,
        nhan_lop: Optional[Mapping[int, str]] = None,
        kich_thuoc_dau_vao: Tuple[int, int] = (640, 640),
        nguong_tin_cay: float = 0.35,
        nguong_nms: float = 0.45,
        strict: bool = False,
        nha_cung_cap: Optional[Sequence[str]] = None,
    ) -> None:
        self.duong_dan_onnx = Path(duong_dan_onnx) if duong_dan_onnx is not None else None
        self.nhan_lop: Dict[int, str] = dict(nhan_lop) if nhan_lop is not None else dict(DOCLAYOUT_LABELS)
        self.kich_thuoc_dau_vao = (int(kich_thuoc_dau_vao[0]), int(kich_thuoc_dau_vao[1]))
        self.nguong_tin_cay = float(nguong_tin_cay)
        self.nguong_nms = float(nguong_nms)
        self.strict = bool(strict)
        self._runtime: Optional[TrinhChayONNXThiGiac] = None
        self.thong_tin_lan_chay_cuoi: Dict[str, Any] = {}

        if self.duong_dan_onnx is not None:
            try:
                self._runtime = TrinhChayONNXThiGiac(self.duong_dan_onnx, nha_cung_cap=nha_cung_cap)
                self.kich_thuoc_dau_vao = _tu_dong_khop_kich_thuoc_onnx(
                    self._runtime, self.kich_thuoc_dau_vao
                )
            except (FileNotFoundError, RuntimeError):
                if self.strict:
                    raise
                self._runtime = None
        elif self.strict:
            raise ValueError("`strict=True` yêu cầu truyền `duong_dan_onnx` hợp lệ cho YOLO/DocLayout-YOLO.")

    def phat_hien(self, anh_rgb: np.ndarray) -> List[KhungGioiHan]:
        """Chạy suy luận YOLO ONNX hoặc phân tích bố cục tài liệu bằng BFS khi ở chế độ zero-dependency."""
        t0 = time.perf_counter()
        rgb = _chuan_hoa_anh_rgb(anh_rgb)

        if self._runtime is not None:
            canvas, meta = resize_letterbox(rgb, kich_thuoc_dich=self.kich_thuoc_dau_vao, gia_tri_dem=114.0)
            tensor = (canvas / 255.0).transpose(2, 0, 1)[None, ...].astype(np.float32)
            outputs = self._runtime.suy_luan(tensor)
            boxes = giai_ma_yolo_outputs(
                outputs[0],
                meta=meta,
                nhan_lop=self.nhan_lop,
                nguong_tin_cay=self.nguong_tin_cay,
                nguong_nms=self.nguong_nms,
            )
            self.thong_tin_lan_chay_cuoi = {
                "phuong_phap": "yolo_onnx",
                "la_du_phong": False,
                "providers": list(self._runtime.active_providers),
                "so_doi_tuong": len(boxes),
                "thoi_gian_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "canh_bao": "",
            }
            return boxes

        # Dự phòng thuần NumPy: phân tích bố cục tài liệu BFS
        layout = tim_bo_cuc_tai_lieu_bfs(rgb)
        boxes = [
            KhungGioiHan(
                x1=int(item["x1"]),
                y1=int(item["y1"]),
                x2=int(item["x2"]),
                y2=int(item["y2"]),
                dien_tich=int(item["dien_tich"]),
                nhan=str(item["nhan"]),
                do_tin_cay=float(item.get("do_tin_cay", 1.0)),
            )
            for item in layout["tat_ca_vung"]
        ]
        self.thong_tin_lan_chay_cuoi = {
            "phuong_phap": "document_layout_bfs_fallback",
            "la_du_phong": True,
            "so_doi_tuong": len(boxes),
            "thoi_gian_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "canh_bao": (
                "Chưa cung cấp tệp YOLO/DocLayout-YOLO `.onnx`; đã sử dụng bộ phân tích bố cục tài liệu "
                "BFS thuần NumPy (`tim_bo_cuc_tai_lieu_bfs`)."
            ),
        }
        return boxes

    def phat_hien_kem_bao_cao(self, anh_rgb: np.ndarray) -> Dict[str, Any]:
        boxes = self.phat_hien(anh_rgb)
        return {
            **self.thong_tin_lan_chay_cuoi,
            "doi_tuong": [b.to_dict() for b in boxes],
        }

    @classmethod
    def tu_hub(
        cls,
        preset: str = "doclayout-yolo",
        *,
        thu_muc_luu: Optional[Union[str, Path]] = None,
        tu_dong_tai: bool = False,
        nhan_lop: Optional[Mapping[int, str]] = None,
        nguong_tin_cay: float = 0.35,
        nguong_nms: float = 0.45,
        strict: bool = False,
        nha_cung_cap: Optional[Sequence[str]] = None,
    ) -> "BoPhatHienVatTheONNX":
        """Khởi tạo trực tiếp bộ tách bố cục tài liệu / vật thể từ Vision Hub (`doclayout-yolo`)."""
        from vietnamese_ai.edge.model_hub import QuanLyMoHinhEdge

        hub = QuanLyMoHinhEdge(thu_muc_luu=thu_muc_luu)
        ma = preset.strip().lower()
        if ma not in hub.danh_muc_thi_giac:
            raise ValueError(f"Preset vật thể/bố cục '{preset}' không có trong Vision Hub.")
        info = hub.danh_muc_thi_giac[ma]
        onnx_path = hub.tim_mo_hinh_thi_giac(ma)
        if onnx_path is None and tu_dong_tai:
            res = hub.tai_mo_hinh_thi_giac(ma, chay_that=True)
            onnx_path = Path(str(res["duong_dan_onnx"]))
        return cls(
            duong_dan_onnx=onnx_path,
            nhan_lop=nhan_lop if nhan_lop is not None else DOCLAYOUT_LABELS,
            kich_thuoc_dau_vao=info.kich_thuoc_dau_vao,
            nguong_tin_cay=nguong_tin_cay,
            nguong_nms=nguong_nms,
            strict=strict,
            nha_cung_cap=nha_cung_cap,
        )

    from_hub = tu_hub


# =============================================================================
# Lá Chắn Che PII Trên Hình Ảnh (Nghị định 13/2023/NĐ-CP)
# =============================================================================
class ChePIIHinhAnh:
    """Lá chắn che dữ liệu cá nhân nhạy cảm trên ảnh tài liệu/CCCD (`VisualPIIShield` — NĐ 13/2023/NĐ-CP).

    Tự động phát hiện & che mờ không thể khôi phục:
    - Khuôn mặt (qua `BoPhatHienKhuonMat` — YuNet/SCRFD ONNX hoặc YCbCr+BFS).
    - Con dấu đỏ hành chính (`tach_dau_do_va_chu_ky_xanh` + BFS).
    - Chữ ký mực xanh (`tach_dau_do_va_chu_ky_xanh` + BFS).
    - Mã QR mật độ biên vuông cao (tùy chọn `che_ma_qr_day_dac=True`, dùng Sobel + BFS).
    - Các vùng PII bổ sung do ứng dụng chỉ định (ví dụ vùng số CCCD, ngày sinh từ OCR).
    """

    def __init__(
        self,
        bo_phat_hien_mat: Optional[BoPhatHienKhuonMat] = None,
        che_mat: bool = True,
        che_dau_do: bool = True,
        che_chu_ky_xanh: bool = True,
        che_ma_qr_day_dac: bool = False,
        phuong_phap_che: str = "pixelate",
        kich_thuoc_khoi: int = 12,
        le_mo_rong_px: int = 4,
    ) -> None:
        self.bo_phat_hien_mat = bo_phat_hien_mat or BoPhatHienKhuonMat(che_do="auto")
        self.che_mat = bool(che_mat)
        self.che_dau_do = bool(che_dau_do)
        self.che_chu_ky_xanh = bool(che_chu_ky_xanh)
        self.che_ma_qr_day_dac = bool(che_ma_qr_day_dac)
        self.phuong_phap_che = str(phuong_phap_che)
        self.kich_thuoc_khoi = max(4, int(kich_thuoc_khoi))
        self.le_mo_rong_px = max(0, int(le_mo_rong_px))

    def _phat_hien_qr_sobel_bfs(self, rgb: np.ndarray) -> List[KhungGioiHan]:
        """Tìm các khối vuông mật độ biên Sobel rất cao (ứng viên mã QR trên CCCD/hóa đơn)."""
        h, w = rgb.shape[:2]
        mag, _, _ = phat_hien_bien_sobel(rgb)
        edge_thresh = float(np.percentile(mag, 88))
        if edge_thresh < 25.0:
            return []
        edge_mask = mag >= max(60.0, edge_thresh)
        dilated = gian_no_nhi_phan(edge_mask, kich_thuoc_y=5, kich_thuoc_x=5)
        _, comps = tim_thanh_phan_lien_thong_bfs(
            dilated, ket_noi=8, dien_tich_toi_thieu=max(100, int(h * w * 0.004)), nhan_mac_dinh="qr_candidate"
        )
        qr_boxes: List[KhungGioiHan] = []
        for box in comps:
            aspect = float(box.rong) / max(1.0, float(box.cao))
            if not (0.75 <= aspect <= 1.33):
                continue
            roi_edge_density = float(np.mean(edge_mask[box.y1 : box.y2 + 1, box.x1 : box.x2 + 1]))
            if roi_edge_density >= 0.30 and box.rong >= 18 and box.cao >= 18:
                qr_boxes.append(
                    KhungGioiHan(
                        x1=box.x1,
                        y1=box.y1,
                        x2=box.x2,
                        y2=box.y2,
                        dien_tich=box.dien_tich,
                        nhan="qr_candidate",
                        do_tin_cay=min(0.95, roi_edge_density),
                    )
                )
        return qr_boxes

    def _mo_rong_khung(self, box: KhungGioiHan, h: int, w: int) -> KhungGioiHan:
        pad = self.le_mo_rong_px
        nx1 = max(0, box.x1 - pad)
        ny1 = max(0, box.y1 - pad)
        nx2 = min(w - 1, box.x2 + pad)
        ny2 = min(h - 1, box.y2 + pad)
        return KhungGioiHan(
            x1=nx1,
            y1=ny1,
            x2=nx2,
            y2=ny2,
            dien_tich=(nx2 - nx1 + 1) * (ny2 - ny1 + 1),
            nhan=box.nhan or "pii_region",
            do_tin_cay=box.do_tin_cay,
            diem_moc=box.diem_moc,
        )

    def che_anh(
        self,
        anh: np.ndarray,
        khung_bo_sung: Optional[Sequence[KhungGioiHan]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Phát hiện và che mờ toàn bộ vùng PII trên ảnh, trả về `(anh_da_che, bao_cao_tuan_thu)`."""
        t0 = time.perf_counter()
        arr = np.asarray(anh)
        rgb = _chuan_hoa_anh_rgb(arr)
        h, w = rgb.shape[:2]

        vung_can_che: List[KhungGioiHan] = []
        face_method = "disabled"

        if self.che_mat:
            faces = self.bo_phat_hien_mat.phat_hien(rgb)
            face_method = str(self.bo_phat_hien_mat.thong_tin_lan_chay_cuoi.get("phuong_phap", "unknown"))
            vung_can_che.extend(faces)

        if (self.che_dau_do or self.che_chu_ky_xanh) and arr.ndim == 3 and arr.shape[2] >= 3:
            m_red, m_blue = tach_dau_do_va_chu_ky_xanh(rgb)
            if self.che_dau_do and np.any(m_red):
                _, stamps = tim_thanh_phan_lien_thong_bfs(
                    gian_no_nhi_phan(m_red, 3, 3),
                    ket_noi=8,
                    dien_tich_toi_thieu=20,
                    nhan_mac_dinh="red_stamp",
                )
                vung_can_che.extend(_gop_khung_chong_lap(stamps, le_px=4))
            if self.che_chu_ky_xanh and np.any(m_blue):
                _, sigs = tim_thanh_phan_lien_thong_bfs(
                    gian_no_nhi_phan(m_blue, 3, 5),
                    ket_noi=8,
                    dien_tich_toi_thieu=20,
                    nhan_mac_dinh="blue_signature",
                )
                vung_can_che.extend(_gop_khung_chong_lap(sigs, le_px=4))

        if self.che_ma_qr_day_dac:
            vung_can_che.extend(self._phat_hien_qr_sobel_bfs(rgb))

        if khung_bo_sung:
            for extra_box in khung_bo_sung:
                vung_can_che.append(
                    KhungGioiHan(
                        x1=extra_box.x1,
                        y1=extra_box.y1,
                        x2=extra_box.x2,
                        y2=extra_box.y2,
                        dien_tich=extra_box.dien_tich,
                        nhan=extra_box.nhan or "custom_pii",
                        do_tin_cay=extra_box.do_tin_cay,
                    )
                )

        expanded = [self._mo_rong_khung(b, h, w) for b in vung_can_che]
        anh_da_che = lam_mo_vung_anh(
            arr,
            expanded,
            kich_thuoc_khoi=self.kich_thuoc_khoi,
            phuong_phap=self.phuong_phap_che,
        )

        counts: Dict[str, int] = {}
        for b in expanded:
            counts[b.nhan] = counts.get(b.nhan, 0) + 1

        bao_cao: Dict[str, Any] = {
            "tieu_chuan": "ND13-2023-Visual-PII-Shield",
            "phuong_phap_che": self.phuong_phap_che,
            "phuong_phap_phat_hien_mat": face_method,
            "tong_so_vung_da_che": len(expanded),
            "chi_tiet_theo_loai": counts,
            "danh_sach_vung": [b.to_dict() for b in expanded],
            "thoi_gian_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return anh_da_che, bao_cao


# Alias song ngữ
non_max_suppression = nms_khung
EdgeFaceDetector = BoPhatHienKhuonMat
ONNXObjectAndLayoutDetector = BoPhatHienVatTheONNX
VisualPIIShield = ChePIIHinhAnh

__all__ = [
    "DOCLAYOUT_LABELS",
    "nms_khung",
    "non_max_suppression",
    "resize_letterbox",
    "giai_ma_toa_do_letterbox",
    "giai_ma_yunet_outputs",
    "giai_ma_scrfd_outputs",
    "giai_ma_yolo_outputs",
    "BoPhatHienKhuonMat",
    "EdgeFaceDetector",
    "BoPhatHienVatTheONNX",
    "ONNXObjectAndLayoutDetector",
    "ChePIIHinhAnh",
    "VisualPIIShield",
]
