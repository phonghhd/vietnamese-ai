"""Bộ chuẩn đo thực nghiệm ViDoc-Vision Benchmark v1 cho Edge Vision & Multimodal `.vaidb`.

Hoàn toàn không mô phỏng (Zero-Mock), xác định (deterministic) và đo trực tiếp trên phần cứng thật:
1. Deskew Angle Recovery (`uoc_luong_goc_nghieng_va_xoay_thang`): MAE (°), Max Error (°), p50 ms.
2. Document Layout BFS (`tim_bo_cuc_tai_lieu_bfs`): Precision/Recall/F1 cho Dấu đỏ, Chữ ký xanh, Bảng biểu.
3. Visual PII Shield NĐ 13 (`ChePIIHinhAnh`): Recall phát hiện vùng nhạy cảm, % diện tích che phẫu thuật, tốc độ.
4. Multimodal `.vaidb` Mã hóa AES-256-GCM (`KhoDaPhuongThucVAIDB`): Recall@1/3/5, MRR@5, Zero-Plaintext-Leak.
5. Analytical CNN (`MangCNN`): Độ hội tụ Loss & Accuracy thực trên bài toán phân loại thị giác 4 lớp.
6. Real Pinned ONNX Vision Hub (`yunet-face`, `yunet-face-int8`, `scrfd-2.5g`, `doclayout-yolo`, `vietocr-onnx`):
   Đo tải thật + xác minh SHA-256 + tốc độ suy luận ONNX Runtime (p50/p95 ms, FPS) & OCR CER/WER tiếng Việt.
"""

from __future__ import annotations

import io
import json
import math
import secrets
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from vietnamese_ai.vision.cnn import MangCNN
from vietnamese_ai.vision.detectors import BoPhatHienKhuonMat, BoPhatHienVatTheONNX, ChePIIHinhAnh
from vietnamese_ai.vision.image_ops import (
    KhungGioiHan,
    loc_gaussian,
    tim_bo_cuc_tai_lieu_bfs,
    uoc_luong_goc_nghieng_va_xoay_thang,
    xoay_anh_song_tuyen,
)


def _levenshtein(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Khoảng cách chỉnh sửa Levenshtein chính xác cho chuỗi ký tự (CER) hoặc từ (WER)."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def tinh_cer_wer(tham_chieu: str, du_doan: str) -> Dict[str, float]:
    """Tính Character Error Rate (CER) và Word Error Rate (WER) chuẩn Unicode NFC tiếng Việt."""
    ref_n = " ".join(unicodedata.normalize("NFC", str(tham_chieu or "")).strip().split())
    hyp_n = " ".join(unicodedata.normalize("NFC", str(du_doan or "")).strip().split())
    ref_chars = list(ref_n)
    hyp_chars = list(hyp_n)
    cer = float(_levenshtein(ref_chars, hyp_chars)) / max(1, len(ref_chars))
    ref_words = ref_n.split() if ref_n else []
    hyp_words = hyp_n.split() if hyp_n else []
    wer = float(_levenshtein(ref_words, hyp_words)) / max(1, len(ref_words))
    return {"cer": round(cer, 4), "wer": round(wer, 4)}


def _tinh_prf1(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    prec = float(tp) / max(1, tp + fp) if (tp + fp) > 0 else 1.0
    rec = float(tp) / max(1, tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _chuan_hoa_khung(item: Any) -> KhungGioiHan:
    """Chuẩn hóa khung bounding box từ `KhungGioiHan`, dict hoặc sequence `[x1, y1, x2, y2]`."""
    if isinstance(item, KhungGioiHan):
        return item
    if isinstance(item, dict):
        if "box" in item and isinstance(item["box"], (list, tuple)) and len(item["box"]) >= 4:
            x1, y1, x2, y2 = item["box"][:4]
            return KhungGioiHan(
                x1=int(round(float(x1))),
                y1=int(round(float(y1))),
                x2=int(round(float(x2))),
                y2=int(round(float(y2))),
                nhan=str(item.get("label") or item.get("loai") or item.get("nhan") or ""),
            )
        return KhungGioiHan(
            x1=int(round(float(item["x1"]))),
            y1=int(round(float(item["y1"]))),
            x2=int(round(float(item["x2"]))),
            y2=int(round(float(item["y2"]))),
            nhan=str(item.get("nhan") or item.get("label") or ""),
        )
    x1, y1, x2, y2 = item[:4]
    return KhungGioiHan(
        x1=int(round(float(x1))),
        y1=int(round(float(y1))),
        x2=int(round(float(x2))),
        y2=int(round(float(y2))),
    )


def _khop_khung_iou_raw(
    gt_boxes: Sequence[Any],
    pred_boxes: Sequence[Any],
    iou_thresh: float = 0.30,
) -> Tuple[int, int, int, List[float]]:
    """Khớp 1-1 tham lam (greedy) theo IoU, trả về `(tp, fp, fn, matched_ious)`."""
    gt_norm = [_chuan_hoa_khung(b) for b in gt_boxes]
    pred_norm = [_chuan_hoa_khung(b) for b in pred_boxes]
    thresh = float(iou_thresh)

    pairs: List[Tuple[float, int, int]] = []
    for gi, gb in enumerate(gt_norm):
        for pi, pb in enumerate(pred_norm):
            ov = gb.iou(pb)
            if ov >= thresh:
                pairs.append((ov, gi, pi))
    pairs.sort(key=lambda x: x[0], reverse=True)

    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matched_ious: List[float] = []
    for ov, gi, pi in pairs:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
        matched_ious.append(ov)

    tp = len(matched_ious)
    fn = len(gt_norm) - tp
    fp = len(pred_norm) - tp
    return tp, fp, fn, matched_ious


def _khop_khung_iou(
    gt_boxes: Sequence[Any],
    pred_boxes: Sequence[Any],
    iou_thresh: float = 0.30,
) -> Dict[str, Any]:
    """Khớp 1-1 tham lam (greedy) theo chỉ số IoU giữa danh sách khung ground-truth và dự đoán."""
    tp, fp, fn, matched_ious = _khop_khung_iou_raw(gt_boxes, pred_boxes, iou_thresh=iou_thresh)
    return _tong_hop_iou(tp, fp, fn, matched_ious)


def _tong_hop_iou(tp: int, fp: int, fn: int, matched_ious: Sequence[float]) -> Dict[str, Any]:
    prec = (float(tp) / float(tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = (float(tp) / float(tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "mean_matched_iou": round(float(np.mean(matched_ious)), 4) if matched_ious else 0.0,
    }


def _suy_giam_anh_scan_thuc_te(
    img: np.ndarray,
    rng: np.random.Generator,
    skew_deg: float = 0.0,
    jpeg_quality: int = 60,
    noise_sigma: float = 5.5,
    add_shadow: bool = True,
    blur_sigma: float = 0.6,
) -> np.ndarray:
    """Áp dụng suy giảm ảnh scan/chụp điện thoại thật: nghiêng, bóng đổ, làm mờ quang học, nhiễu cảm biến & nén JPEG Pillow."""
    from PIL import Image

    arr = np.asarray(img, dtype=np.float32).copy()

    # 1. Xoay nghiêng trang scan thật (nếu có)
    if abs(float(skew_deg)) > 1e-4:
        arr = xoay_anh_song_tuyen(arr, float(skew_deg), gia_tri_nen=255.0)

    # 2. Bóng đổ chiếu sáng không đều (gradient có hướng + tối góc hướng tâm)
    if add_shadow:
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        yn = yy / max(1.0, float(h - 1)) - 0.5
        xn = xx / max(1.0, float(w - 1)) - 0.5
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        dir_grad = (xn * math.cos(theta) + yn * math.sin(theta)) + 0.5  # ~[0, 1]
        radial = np.clip(np.sqrt(xn * xn + yn * yn) * 1.4142, 0.0, 1.0)
        strength = float(rng.uniform(0.14, 0.26))
        rad_strength = float(rng.uniform(0.04, 0.10))
        illum = np.clip(1.0 - strength * np.clip(dir_grad, 0.0, 1.0) - rad_strength * radial, 0.68, 1.0)
        if arr.ndim == 3:
            arr = arr * illum[..., None]
        else:
            arr = arr * illum

    # 3. Làm mờ nhẹ do ống kính/máy quét (Gaussian blur thật thuần NumPy)
    if float(blur_sigma) > 0.05:
        arr = loc_gaussian(arr, kich_thuoc=3, sigma=float(blur_sigma))

    # 4. Nhiễu cảm biến Gaussian thật
    if float(noise_sigma) > 0.0:
        arr = arr + rng.normal(0.0, float(noise_sigma), size=arr.shape).astype(np.float32)

    u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)

    # 5. Nén mất mát JPEG thật qua Pillow
    q = max(10, min(95, int(jpeg_quality)))
    buf = io.BytesIO()
    if u8.ndim == 2:
        Image.fromarray(u8, mode="L").save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("L"), dtype=np.uint8)
    Image.fromarray(u8[..., :3], mode="RGB").save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def _format_onnx_detector_benchmark(
    *,
    loai: str,
    kich_thuoc_dau_vao: Sequence[int],
    dung_luong_mb: float,
    sha256_verified: bool,
    pull_or_cache_ms: float,
    load_ms: float,
    p50_ms: float,
    p95_ms: Optional[float],
    so_vong_lap: int,
    last_detections: int,
) -> Dict[str, Any]:
    """Tạo bản ghi kết quả ONNX detector trung thực, fail-closed khi `last_detections == 0`."""
    det_ok = bool(int(last_detections) > 0)
    out: Dict[str, Any] = {
        "benchmark_tier": "onnx_runtime_throughput_only",
        "trang_thai": "verified_real_onnx" if det_ok else "throughput_only_zero_detections",
        "loai": str(loai),
        "kich_thuoc_dau_vao": [int(x) for x in kich_thuoc_dau_vao],
        "dung_luong_mb": float(dung_luong_mb),
        "sha256_verified": bool(sha256_verified),
        "pull_or_cache_ms": round(float(pull_or_cache_ms), 2),
        "load_ms": round(float(load_ms), 2),
        "p50_ms": round(float(p50_ms), 2),
        "fps": round(1000.0 / max(1e-3, float(p50_ms)), 2),
        "so_vong_lap": int(so_vong_lap),
        "last_detections": int(last_detections),
        "detection_verified": det_ok,
        "accuracy_evaluated": False,
    }
    if p95_ms is not None:
        out["p95_ms"] = round(float(p95_ms), 2)
    if not det_ok:
        out["warning"] = "zero_detections_on_probe_image_accuracy_not_verified"
    return out


def _tao_anh_tai_lieu_chuan(
    *,
    rong: int = 480,
    cao: int = 600,
    co_dau_do: bool = True,
    co_chu_ky_xanh: bool = True,
    co_bang: bool = True,
    co_chan_dung: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Tạo ảnh tài liệu hành chính Việt Nam có nhãn ground-truth chính xác (thuần NumPy)."""
    gen = rng if rng is not None else np.random.default_rng(42)
    bg_val = int(gen.integers(246, 254))
    img = np.full((cao, rong, 3), bg_val, dtype=np.uint8)
    gt: Dict[str, Any] = {
        "co_dau_do": co_dau_do,
        "co_chu_ky_xanh": co_chu_ky_xanh,
        "co_bang": co_bang,
        "co_chan_dung": co_chan_dung,
        "vung_nhay_cam": [],
        "boxes": [],
    }

    # Dòng văn bản đen đậm (tạo bố cục đọc thực tế)
    for idx in range(7):
        y0 = 36 + idx * 24
        w_line = int(gen.integers(int(rong * 0.48), int(rong * 0.72)))
        img[y0 : y0 + 7, 32 : 32 + w_line] = (24, 28, 36)

    # Ảnh chân dung tông da người (khi bật KYC / hồ sơ CCCD)
    if co_chan_dung:
        fx1, fy1, fx2, fy2 = rong - 122, 34, rong - 34, 150
        img[fy1:fy2, fx1:fx2] = (224, 232, 240)
        yy, xx = np.ogrid[fy1:fy2, fx1:fx2]
        cy, cx = (fy1 + fy2) / 2.0, (fx1 + fx2) / 2.0
        face_mask = ((xx - cx) / 28.0) ** 2 + ((yy - cy) / 36.0) ** 2 <= 1.0
        sub = img[fy1:fy2, fx1:fx2]
        sub[face_mask] = (212, 160, 128)
        gt["vung_nhay_cam"].append({"loai": "face", "box": [fx1, fy1, fx2, fy2]})
        gt["boxes"].append(
            {
                "label": "face",
                "box": [int(round(cx - 28)), int(round(cy - 36)), int(round(cx + 28)), int(round(cy + 36))],
            }
        )

    # Bảng thanh toán có đường kẻ ô ngang/dọc đậm rõ
    if co_bang:
        tx1, ty1, tx2, ty2 = 34, 225, rong - 34, 385
        img[ty1 : ty1 + 3, tx1:tx2] = (20, 24, 30)
        img[ty2 - 3 : ty2, tx1:tx2] = (20, 24, 30)
        img[ty1:ty2, tx1 : tx1 + 3] = (20, 24, 30)
        img[ty1:ty2, tx2 - 3 : tx2] = (20, 24, 30)
        for ry in (265, 305, 345):
            img[ry : ry + 2, tx1:tx2] = (22, 26, 34)
        for cx_line in (110, 290, 380):
            if cx_line < tx2 - 10:
                img[ty1:ty2, cx_line : cx_line + 2] = (22, 26, 34)
        for r_y in (238, 278, 318, 358):
            img[r_y : r_y + 6, 48:96] = (30, 34, 42)
            img[r_y : r_y + 6, 126:268] = (30, 34, 42)
        gt["boxes"].append({"label": "table_region", "box": [tx1, ty1, tx2, ty2]})

    # Con dấu đỏ tròn hành chính (dịch chuyển nhẹ theo rng để tránh khớp cứng vị trí)
    if co_dau_do:
        dx = int(gen.integers(-16, 17))
        dy = int(gen.integers(-14, 15))
        scx, scy, sr = 128 + dx, 488 + dy, 42
        yy, xx = np.ogrid[:cao, :rong]
        dist = np.sqrt((xx - scx) ** 2 + (yy - scy) ** 2)
        ring = ((dist <= sr) & (dist >= sr - 6)) | ((dist <= sr - 14) & (dist >= sr - 17))
        bar = (np.abs(yy - scy) <= 5) & (np.abs(xx - scx) <= 22)
        img[ring | bar] = (218, 26, 34)
        stamp_box = [scx - sr, scy - sr, scx + sr, scy + sr]
        gt["vung_nhay_cam"].append({"loai": "red_stamp", "box": stamp_box})
        gt["boxes"].append({"label": "red_stamp", "box": stamp_box})

    # Chữ ký mực xanh giám đốc
    if co_chu_ky_xanh:
        dx = int(gen.integers(-14, 15))
        dy = int(gen.integers(-12, 13))
        bx0, by0 = 285 + dx, 470 + dy
        pts = [(bx0 + k * 14, by0 + (0 if k % 2 == 0 else 28)) for k in range(9)]
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            steps = max(abs(x2 - x1), abs(y2 - y1), 1)
            xs = np.linspace(x1, x2, steps + 1).astype(int)
            ys = np.linspace(y1, y2, steps + 1).astype(int)
            for px, py in zip(xs, ys):
                img[max(0, py - 2) : min(cao, py + 3), max(0, px - 2) : min(rong, px + 3)] = (16, 60, 224)
        img[by0 + 34 : by0 + 38, bx0 + 4 : bx0 + 116] = (16, 60, 224)
        sig_box = [bx0, by0, bx0 + 120, by0 + 40]
        gt["vung_nhay_cam"].append({"loai": "blue_signature", "box": sig_box})
        gt["boxes"].append({"label": "blue_signature", "box": sig_box})

    return img, gt


class BoChuanDoThiGiacViDoc:
    """Bộ chuẩn đo ViDoc-Vision Benchmark v1 — 6 trục thực nghiệm Zero-Mock."""

    def do_xoay_thang_deskew(
        self,
        cac_goc_thu: Sequence[float] = (-10.0, -8.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 8.0, 10.0),
    ) -> Dict[str, Any]:
        """Trục 1: Đánh giá độ chính xác ước lượng góc nghiêng trang scan (MAE ° & p50 ms)."""
        h, w = 260, 380
        base = np.full((h, w), 255, dtype=np.uint8)
        for y in range(44, h - 44, 24):
            base[y : y + 7, 46 : w - 46] = 20

        sai_so: List[float] = []
        lat_ms: List[float] = []
        chi_tiet: List[Dict[str, float]] = []
        for gt_deg in cac_goc_thu:
            rotated = xoay_anh_song_tuyen(base, float(gt_deg), gia_tri_nen=255.0)
            t0 = time.perf_counter()
            _, est_corr_deg = uoc_luong_goc_nghieng_va_xoay_thang(rotated, goc_toi_da=15.0, buoc=0.5)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            # est_corr_deg là góc xoay bù ngược lại để làm thẳng ảnh -> góc nghiêng ước lượng có dấu là -est_corr_deg
            est_skew_deg = -float(est_corr_deg)
            err = abs(est_skew_deg - float(gt_deg))
            sai_so.append(err)
            chi_tiet.append(
                {
                    "goc_that_do": float(gt_deg),
                    "goc_uoc_luong_do": round(est_skew_deg, 2),
                    "goc_bu_xoay_do": round(float(est_corr_deg), 2),
                    "sai_so_do": round(err, 2),
                }
            )

        return {
            "benchmark_tier": "synthetic_micro",
            "so_mau": len(cac_goc_thu),
            "mae_do": round(float(np.mean(sai_so)), 3),
            "max_error_do": round(float(np.max(sai_so)), 3),
            "p50_ms": round(float(np.median(lat_ms)), 2),
            "chi_tiet": chi_tiet,
        }

    def do_bo_cuc_tai_lieu_bfs(self, so_mau_moi_lop: int = 5) -> Dict[str, Any]:
        """Trục 2: Precision/Recall/F1 phát hiện dấu đỏ, chữ ký xanh & bảng biểu trên 4 lớp tài liệu VN."""
        rng = np.random.default_rng(2026)
        specs = [
            ("hop_dong_day_du", True, True, True),
            ("hoa_don_vat", True, False, True),
            ("cong_van_hanh_chinh", True, False, False),
            ("bien_ban_sach", False, False, False),
        ]
        counts = {
            "dau_do": [0, 0, 0],  # tp, fp, fn
            "chu_ky_xanh": [0, 0, 0],
            "bang_bieu": [0, 0, 0],
        }
        lat_ms: List[float] = []
        total_docs = 0

        for _, has_stamp, has_sig, has_table in specs:
            for _ in range(max(1, int(so_mau_moi_lop))):
                img, _ = _tao_anh_tai_lieu_chuan(
                    co_dau_do=has_stamp,
                    co_chu_ky_xanh=has_sig,
                    co_bang=has_table,
                    rng=rng,
                )
                t0 = time.perf_counter()
                layout = tim_bo_cuc_tai_lieu_bfs(img)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                total_docs += 1

                preds = {
                    "dau_do": (has_stamp, len(layout["red_stamps"]) > 0),
                    "chu_ky_xanh": (has_sig, len(layout["blue_signatures"]) > 0),
                    "bang_bieu": (has_table, len(layout["table_regions"]) > 0),
                }
                for k, (gt_b, pred_b) in preds.items():
                    if gt_b and pred_b:
                        counts[k][0] += 1
                    elif (not gt_b) and pred_b:
                        counts[k][1] += 1
                    elif gt_b and (not pred_b):
                        counts[k][2] += 1

        total_s = sum(lat_ms) / 1000.0
        return {
            "benchmark_tier": "synthetic_micro",
            "so_tai_lieu": total_docs,
            "dau_do": _tinh_prf1(*counts["dau_do"]),
            "chu_ky_xanh": _tinh_prf1(*counts["chu_ky_xanh"]),
            "bang_bieu": _tinh_prf1(*counts["bang_bieu"]),
            "p50_ms": round(float(np.median(lat_ms)), 2),
            "pages_per_sec": round(total_docs / max(1e-6, total_s), 2),
        }

    def do_che_pii_hinh_anh_nd13(self, so_tai_lieu: int = 12) -> Dict[str, Any]:
        """Trục 3: Đánh giá Recall che vùng nhạy cảm (Mặt / Dấu đỏ / Chữ ký) & độ chọn lọc phẫu thuật NĐ 13."""
        rng = np.random.default_rng(132023)
        shield = ChePIIHinhAnh(
            che_mat=True,
            che_dau_do=True,
            che_chu_ky_xanh=True,
            che_ma_qr_day_dac=False,
            phuong_phap_che="pixelate",
            kich_thuoc_khoi=10,
        )
        hit_counts = {"face": [0, 0], "red_stamp": [0, 0], "blue_signature": [0, 0]}  # hit, total
        area_pcts: List[float] = []
        lat_ms: List[float] = []

        for _ in range(max(1, int(so_tai_lieu))):
            img, gt = _tao_anh_tai_lieu_chuan(
                co_dau_do=True,
                co_chu_ky_xanh=True,
                co_bang=True,
                co_chan_dung=True,
                rng=rng,
            )
            t0 = time.perf_counter()
            redacted, bc = shield.che_anh(img)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            det_map = bc.get("chi_tiet_theo_loai", {})
            for item in gt["vung_nhay_cam"]:
                loai = str(item["loai"])
                hit_counts[loai][1] += 1
                if int(det_map.get(loai, 0)) > 0:
                    hit_counts[loai][0] += 1
            delta = np.abs(img.astype(np.int16) - redacted.astype(np.int16)).max(axis=-1)
            area_pcts.append(float(np.mean(delta > 10) * 100.0))

        tot_hit = sum(v[0] for v in hit_counts.values())
        tot_all = sum(v[1] for v in hit_counts.values())
        total_s = sum(lat_ms) / 1000.0
        return {
            "benchmark_tier": "synthetic_micro",
            "so_tai_lieu": int(so_tai_lieu),
            "face_recall": round(hit_counts["face"][0] / max(1, hit_counts["face"][1]), 4),
            "red_stamp_recall": round(hit_counts["red_stamp"][0] / max(1, hit_counts["red_stamp"][1]), 4),
            "blue_signature_recall": round(hit_counts["blue_signature"][0] / max(1, hit_counts["blue_signature"][1]), 4),
            "overall_sensitive_recall": round(tot_hit / max(1, tot_all), 4),
            "avg_surgical_redacted_area_pct": round(float(np.mean(area_pcts)), 2),
            "p50_ms": round(float(np.median(lat_ms)), 2),
            "pages_per_sec": round(int(so_tai_lieu) / max(1e-6, total_s), 2),
        }

    def do_truy_van_da_phuong_thuc_vaidb(self) -> Dict[str, Any]:
        """Trục 4: Đánh giá Recall@1/3/5, MRR@5 & Zero-Plaintext-Leak trên `.vaidb` mã hóa AES-256-GCM."""
        from vietnamese_ai.rag.multimodal.vaidb_multimodal import KhoDaPhuongThucVAIDB

        docs_spec: List[Tuple[str, str, str, bool, bool, bool]] = [
            ("hd_lao_dong_01", "Hợp đồng lao động toàn thời gian kỹ sư trí tuệ nhân tạo lương bảo mật", "hợp đồng lao động kỹ sư trí tuệ nhân tạo", True, True, False),
            ("hd_thue_vp_02", "Hợp đồng thuê văn phòng tòa nhà Bitexco quận 1 thời hạn 36 tháng", "hop dong thue van phong toa nha Bitexco", True, True, True),
            ("hoa_don_gtgt_03", "Hóa đơn giá trị gia tăng dịch vụ điện toán đám mây GPU máy chủ", "hóa đơn giá trị gia tăng điện toán đám mây", True, False, True),
            ("bien_ban_nghiem_thu_04", "Biên bản nghiệm thu bàn giao hệ thống nhận diện khuôn mặt YuNet ONNX", "biên bản nghiệm thu bàn giao hệ thống YuNet", True, True, True),
            ("giay_phep_dkkd_05", "Giấy chứng nhận đăng ký doanh nghiệp cổ phần công nghệ phần mềm Việt Nam", "giay chung nhan dang ky doanh nghiep phan mem", True, False, False),
            ("phieu_thu_tien_06", "Phiếu thu tiền đặt cọc đợt một dự án số hóa kho lưu trữ tài liệu", "phiếu thu tiền đặt cọc dự án số hóa", True, True, False),
            ("bao_cao_tai_chinh_07", "Báo cáo tài chính kiểm toán quý bốn bảng cân đối kế toán doanh thu", "báo cáo tài chính kiểm toán cân đối kế toán", True, False, True),
            ("chung_thu_bao_lanh_08", "Chứng thư bảo lãnh thực hiện hợp đồng ngân hàng thương mại cổ phần", "chung thu bao lanh thuc hien hop dong ngan hang", True, True, False),
            ("quyet_dinh_bo_nhiem_09", "Quyết định bổ nhiệm giám đốc an toàn thông tin phụ trách Nghị định 13", "quyết định bổ nhiệm giám đốc an toàn thông tin", True, True, False),
            ("to_khai_thue_10", "Tờ khai quyết toán thuế thu nhập doanh nghiệp điện tử cơ quan thuế", "to khai quyet toan thue thu nhap doanh nghiep", True, False, True),
            ("ho_so_cccd_11", "Hồ sơ căn cước công dân gắn chip đại diện pháp luật cần che mờ PII", "hồ sơ căn cước công dân gắn chip che mờ", False, False, False),
            ("phu_luc_gia_han_12", "Phụ lục gia hạn hợp đồng bảo trì phần mềm doanh nghiệp thêm hai năm", "phụ lục gia hạn hợp đồng bảo trì phần mềm", True, True, False),
            ("de_nghi_thanh_toan_13", "Giấy đề nghị thanh toán chi phí thuê máy chủ NVIDIA L4 huấn luyện LoRA", "giay de nghi thanh toan may chu NVIDIA LoRA", False, True, True),
            ("bien_ban_hop_hdqt_14", "Biên bản họp hội đồng quản trị phê duyệt ngân sách chuyển đổi số AI", "biên bản họp hội đồng quản trị chuyển đổi số", True, True, False),
            ("thong_bao_phat_hanh_15", "Thông báo phát hành phiên bản mã nguồn mở bảo mật hậu lượng tử ML-DSA", "thong bao phat hanh ma nguon mo hau luong tu", True, False, False),
            ("don_khieu_nai_16", "Đơn kiến nghị điều chỉnh mức phạt vi phạm vượt trần tám phần trăm", "đơn kiến nghị mức phạt vi phạm vượt trần", False, True, False),
            ("bang_cham_cong_17", "Bảng chấm công nhân sự khối nghiên cứu phát triển tháng mười hai", "bảng chấm công nhân sự khối nghiên cứu", False, False, True),
            ("giay_uy_quyen_18", "Giấy ủy quyền ký kết hồ sơ thầu dự án y tế thông minh bệnh viện", "giay uy quyen ky ket ho so thau benh vien", True, True, False),
            ("bien_ban_ban_giao_tb_19", "Biên bản bàn giao thiết bị trạm làm việc chạy cục bộ không cần mạng", "biên bản bàn giao thiết bị trạm làm việc", False, True, True),
            ("chinh_sach_dlp_20", "Quy chế nội bộ phòng chống thất thoát dữ liệu nhạy cảm khách hàng", "quy che noi bo chong that thoat du lieu", True, False, False),
        ]

        rng = np.random.default_rng(777)
        key = secrets.token_bytes(32)
        probes: List[bytes] = []

        with tempfile.TemporaryDirectory(prefix="vidoc_bench_vaidb_") as tmpdir:
            db_path = Path(tmpdir) / "vidoc_encrypted.vaidb"
            store = KhoDaPhuongThucVAIDB(
                duong_dan=db_path,
                tenant_id="vidoc_bench",
                encryption_key=key,
                dung_clip=False,
                bat_bao_ve_anh=False,
            )
            try:
                t_in = time.perf_counter()
                for idx, (doc_id, desc, _, has_s, has_sig, has_tbl) in enumerate(docs_spec):
                    secret_probe = f"SECRETVIDOC999888{idx:02d}"
                    probes.append(secret_probe.encode("utf-8"))
                    img, _ = _tao_anh_tai_lieu_chuan(
                        rong=240,
                        cao=300,
                        co_dau_do=has_s,
                        co_chu_ky_xanh=has_sig,
                        co_bang=has_tbl,
                        rng=rng,
                    )
                    store.nap_hinh_anh(
                        doc_id,
                        img,
                        mo_ta=f"{desc} [ref:{secret_probe}]",
                        tu_dong_ocr=False,
                        tu_dong_bo_cuc=True,
                        che_pii_anh=False,
                    )
                ingest_s = time.perf_counter() - t_in

                r1 = r3 = r5 = 0
                rr_sum = 0.0
                q_lat_ms: List[float] = []
                for doc_id, _, query, _, _, _ in docs_spec:
                    t0 = time.perf_counter()
                    hits = store.tim_kiem_theo_van_ban(query, top_k=5)
                    q_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    ids = [str(h.get("ma_anh") or "") for h in hits]
                    if doc_id in ids:
                        rank = ids.index(doc_id) + 1
                        if rank <= 1:
                            r1 += 1
                        if rank <= 3:
                            r3 += 1
                        if rank <= 5:
                            r5 += 1
                        rr_sum += 1.0 / rank
            finally:
                store.dong()

            # Quét trực tiếp byte thô trên đĩa để chứng minh ZERO plaintext rò rỉ
            raw_bytes = db_path.read_bytes()
            leaked = [p.decode("ascii") for p in probes if p in raw_bytes]

        n = len(docs_spec)
        return {
            "benchmark_tier": "synthetic_micro",
            "so_tai_lieu": n,
            "so_truy_van": n,
            "encrypted_aes256_gcm": True,
            "zero_plaintext_leak_on_disk": len(leaked) == 0,
            "recall_at_1": round(r1 / n, 4),
            "recall_at_3": round(r3 / n, 4),
            "recall_at_5": round(r5 / n, 4),
            "mrr_at_5": round(rr_sum / n, 4),
            "ingest_docs_per_sec": round(n / max(1e-6, ingest_s), 2),
            "search_p50_ms": round(float(np.median(q_lat_ms)), 3),
        }

    def do_hoi_tu_mang_cnn(self, so_epoch: int = 12) -> Dict[str, Any]:
        """Trục 5: Huấn luyện thực `MangCNN` thuần NumPy (Conv2D+BN+ReLU+MaxPool+GAP+Linear) trên 4 lớp thị giác."""
        rng = np.random.default_rng(202604)

        def _make_split(per_class: int) -> Tuple[np.ndarray, np.ndarray]:
            xs: List[np.ndarray] = []
            ys: List[int] = []
            for cls in range(4):
                for _ in range(per_class):
                    patch = rng.normal(0.05, 0.04, size=(3, 16, 16)).astype(np.float32)
                    if cls == 0:
                        # Dòng văn bản ngang (đen/trắng)
                        for row in (3, 7, 11):
                            patch[:, row : row + 2, 2:14] += 0.85
                    elif cls == 1:
                        # Cột bảng biểu dọc
                        for col in (3, 7, 11):
                            patch[:, 2:14, col : col + 2] += 0.85
                    elif cls == 2:
                        # Dấu đỏ trung tâm (kênh R mạnh)
                        patch[0, 4:12, 4:12] += 0.95
                    else:
                        # Nét chữ ký xanh đường chéo (kênh B mạnh)
                        for k in range(2, 14):
                            patch[2, k, k] += 0.95
                            patch[2, k, max(0, k - 1)] += 0.75
                    xs.append(np.clip(patch, 0.0, 1.0))
                    ys.append(cls)
            return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)

        x_train, y_train = _make_split(12)
        x_test, y_test = _make_split(4)

        net = MangCNN(so_kenh_vao=3, so_lop=4, so_kenh_an=(8, 16), seed=42)
        t0 = time.perf_counter()
        hist = net.huan_luyen(x_train, y_train, so_epoch=max(4, int(so_epoch)), batch_size=16, lr=0.02)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        test_preds = net.du_doan(x_test)
        test_acc = float(np.mean(test_preds == y_test))
        init_loss = float(hist["loss_dau"])
        final_loss = float(hist["loss_cuoi"])
        drop_pct = ((init_loss - final_loss) / max(1e-9, init_loss)) * 100.0

        return {
            "benchmark_tier": "synthetic_micro",
            "so_epoch": int(so_epoch),
            "so_mau_huan_luyen": int(len(y_train)),
            "so_mau_kiem_thu": int(len(y_test)),
            "initial_loss": round(init_loss, 4),
            "final_loss": round(final_loss, 4),
            "loss_drop_pct": round(drop_pct, 2),
            "train_accuracy": round(float(hist["do_chinh_xac_cuoi"]), 4),
            "test_accuracy": round(test_acc, 4),
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def do_suy_luan_onnx_hub_thuc_te(
        self,
        *,
        thu_muc_hub: Optional[Union[str, Path]] = None,
        tu_dong_tai: bool = False,
        cac_preset: Optional[Sequence[str]] = None,
        so_vong_lap: int = 15,
    ) -> Dict[str, Any]:
        """Trục 6: Đo tốc độ suy luận & độ chính xác thực tế của 5 mô hình ONNX ghim SHA-256 trên CPU/GPU."""
        import importlib.util

        from vietnamese_ai.edge.model_hub import DANH_MUC_MO_HINH_THI_GIAC_ONNX, QuanLyMoHinhEdge
        from vietnamese_ai.vision.ocr import BoNhanDienChuVietONNX

        if importlib.util.find_spec("onnxruntime") is None:
            return {
                "benchmark_tier": "onnx_runtime_throughput_only",
                "trang_thai": "onnxruntime_not_installed",
                "mo_hinh": {},
            }

        hub = QuanLyMoHinhEdge(thu_muc_luu=thu_muc_hub)
        targets = list(cac_preset) if cac_preset else list(DANH_MUC_MO_HINH_THI_GIAC_ONNX.keys())
        results: Dict[str, Any] = {}

        # Ảnh kiểm thử thực tế cho các mô hình phát hiện khuôn mặt & bố cục
        doc_img, _ = _tao_anh_tai_lieu_chuan(rong=640, cao=800, co_dau_do=True, co_chu_ky_xanh=True, co_bang=True, co_chan_dung=True)

        for preset in targets:
            if preset not in DANH_MUC_MO_HINH_THI_GIAC_ONNX:
                continue
            info = DANH_MUC_MO_HINH_THI_GIAC_ONNX[preset]
            local_p = hub.tim_mo_hinh_thi_giac(preset)
            if local_p is None and not tu_dong_tai:
                results[preset] = {
                    "benchmark_tier": "onnx_runtime_throughput_only",
                    "trang_thai": "skipped_offline",
                    "dung_luong_mb": info.dung_luong_mb,
                }
                continue

            t_pull = time.perf_counter()
            pull_res = hub.tai_mo_hinh_thi_giac(preset, chay_that=True)
            pull_ms = (time.perf_counter() - t_pull) * 1000.0
            onnx_path = Path(str(pull_res["duong_dan_onnx"]))
            sha_ok = str(pull_res.get("sha256", "")).lower() == info.sha256.lower()

            if info.loai in ("face_yunet", "face_scrfd"):
                try:
                    t_ld = time.perf_counter()
                    det = BoPhatHienKhuonMat.tu_hub(preset, thu_muc_luu=hub.thu_muc_luu)
                    load_ms = (time.perf_counter() - t_ld) * 1000.0
                    _ = det.phat_hien(doc_img)
                    runs = max(3, int(so_vong_lap))
                    lats: List[float] = []
                    last_n = 0
                    for _ in range(runs):
                        t0 = time.perf_counter()
                        boxes = det.phat_hien(doc_img)
                        lats.append((time.perf_counter() - t0) * 1000.0)
                        last_n = len(boxes)
                    p50 = float(np.median(lats))
                    p95 = float(np.percentile(lats, 95))
                    results[preset] = _format_onnx_detector_benchmark(
                        loai=info.loai,
                        kich_thuoc_dau_vao=det.kich_thuoc_dau_vao,
                        dung_luong_mb=info.dung_luong_mb,
                        sha256_verified=sha_ok,
                        pull_or_cache_ms=pull_ms,
                        load_ms=load_ms,
                        p50_ms=p50,
                        p95_ms=p95,
                        so_vong_lap=runs,
                        last_detections=last_n,
                    )
                except Exception as exc:
                    results[preset] = {
                        "benchmark_tier": "onnx_runtime_throughput_only",
                        "trang_thai": "runtime_error",
                        "loai": info.loai,
                        "sha256_verified": sha_ok,
                        "detection_verified": False,
                        "accuracy_evaluated": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            elif info.loai == "document_layout":
                try:
                    t_ld = time.perf_counter()
                    obj_det = BoPhatHienVatTheONNX.tu_hub(preset, thu_muc_luu=hub.thu_muc_luu, nguong_tin_cay=0.15)
                    load_ms = (time.perf_counter() - t_ld) * 1000.0
                    _ = obj_det.phat_hien(doc_img)
                    runs = max(2, min(5, int(so_vong_lap)))
                    lats = []
                    last_n = 0
                    for _ in range(runs):
                        t0 = time.perf_counter()
                        boxes = obj_det.phat_hien(doc_img)
                        lats.append((time.perf_counter() - t0) * 1000.0)
                        last_n = len(boxes)
                    p50 = float(np.median(lats))
                    results[preset] = _format_onnx_detector_benchmark(
                        loai=info.loai,
                        kich_thuoc_dau_vao=obj_det.kich_thuoc_dau_vao,
                        dung_luong_mb=info.dung_luong_mb,
                        sha256_verified=sha_ok,
                        pull_or_cache_ms=pull_ms,
                        load_ms=load_ms,
                        p50_ms=p50,
                        p95_ms=None,
                        so_vong_lap=runs,
                        last_detections=last_n,
                    )
                except Exception as exc:
                    results[preset] = {
                        "benchmark_tier": "onnx_runtime_throughput_only",
                        "trang_thai": "runtime_error",
                        "loai": info.loai,
                        "sha256_verified": sha_ok,
                        "detection_verified": False,
                        "accuracy_evaluated": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            elif info.loai == "ocr_vn_onnx":
                results[preset] = self._benchmark_vietocr_onnx(
                    onnx_path.parent,
                    pull_ms=pull_ms,
                    sha_ok=sha_ok,
                    dung_luong_mb=info.dung_luong_mb,
                    ocr_cls=BoNhanDienChuVietONNX,
                )

        return {
            "benchmark_tier": "onnx_runtime_throughput_only",
            "trang_thai": "completed",
            "mo_hinh": results,
        }

    def _benchmark_vietocr_onnx(
        self,
        model_dir: Path,
        *,
        pull_ms: float,
        sha_ok: bool,
        dung_luong_mb: float,
        ocr_cls: Any,
    ) -> Dict[str, Any]:
        """Chạy thực `VietOCR ONNX` trên các dòng văn bản tiếng Việt đủ dấu được render bằng TrueType font."""
        t_ld = time.perf_counter()
        engine = ocr_cls(model_dir)
        load_ms = (time.perf_counter() - t_ld) * 1000.0

        samples = [
            "Cộng hòa Xã hội Chủ nghĩa Việt Nam",
            "Hợp đồng dịch vụ phần mềm năm 2026",
            "Mức phạt vi phạm tối đa 8 phần trăm",
            "Bảo vệ dữ liệu cá nhân Nghị định 13",
            "Mã số thuế doanh nghiệp 0109876543",
            "Tổng cộng tiền thanh toán 5.500.000 VNĐ",
        ]

        # Render dòng chữ tiếng Việt thật bằng Pillow + TrueType font hệ thống (DejaVuSans / LiberationSans)
        from PIL import Image, ImageDraw, ImageFont

        font_obj: Any = None
        for cand in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        ):
            if Path(cand).is_file():
                font_obj = ImageFont.truetype(cand, 24)
                break
        if font_obj is None:
            font_obj = ImageFont.load_default()

        cers: List[float] = []
        wers: List[float] = []
        lats: List[float] = []
        preds_log: List[Dict[str, Any]] = []
        runtime_error: Optional[str] = None

        for text in samples:
            canvas = Image.new("RGB", (560, 48), (255, 255, 255))
            draw = ImageDraw.Draw(canvas)
            draw.text((12, 10), text, fill=(15, 15, 15), font=font_obj)
            arr = np.asarray(canvas, dtype=np.uint8)
            try:
                t0 = time.perf_counter()
                pred = engine.nhan_dien_dong(arr)
                lat = (time.perf_counter() - t0) * 1000.0
                lats.append(lat)
                cw = tinh_cer_wer(text, pred)
                cers.append(cw["cer"])
                wers.append(cw["wer"])
                preds_log.append({"ref": text, "pred": pred, "cer": cw["cer"], "wer": cw["wer"], "ms": round(lat, 2)})
            except Exception as exc:
                runtime_error = f"{type(exc).__name__}: {exc}"
                break

        enc_inputs = [
            {"name": inp.name, "shape": list(inp.shape), "type": inp.type}
            for inp in engine.encoder._session.get_inputs()
        ]
        dec_inputs = [
            {"name": inp.name, "shape": list(inp.shape), "type": inp.type}
            for inp in engine.decoder._session.get_inputs()
        ]

        out: Dict[str, Any] = {
            "trang_thai": "verified_real_onnx" if runtime_error is None else "graph_mismatch",
            "loai": "ocr_vietocr",
            "dung_luong_mb": dung_luong_mb,
            "sha256_verified": sha_ok,
            "pull_or_cache_ms": round(pull_ms, 2),
            "load_ms": round(load_ms, 2),
            "vocab_size": len(engine.chars),
            "encoder_inputs": enc_inputs,
            "decoder_inputs": dec_inputs,
        }
        if runtime_error is not None:
            out["error"] = runtime_error
        else:
            out["so_dong_kiem_thu"] = len(samples)
            out["line_p50_ms"] = round(float(np.median(lats)), 2)
            out["mean_cer"] = round(float(np.mean(cers)), 4)
            out["mean_wer"] = round(float(np.mean(wers)), 4)
            out["mau_du_doan"] = preds_log
        return out

    def do_tai_lieu_suy_giam_thuc_te(
        self,
        so_mau_duong: int = 8,
        so_mau_am: int = 6,
        *,
        iou_thresh: float = 0.30,
    ) -> Dict[str, Any]:
        """Trục 7: Chuẩn đo tài liệu suy giảm thực tế (bóng đổ + nhiễu cảm biến + mờ quang học + nén JPEG Pillow) kèm IoU & Negative Control FPR."""
        rng = np.random.default_rng(202612)
        n_pos = max(1, int(so_mau_duong))
        n_neg = max(1, int(so_mau_am))
        shield = ChePIIHinhAnh(
            che_mat=True,
            che_dau_do=True,
            che_chu_ky_xanh=True,
            che_ma_qr_day_dac=False,
            phuong_phap_che="pixelate",
            kich_thuoc_khoi=10,
        )

        # Accumulators: [tp, fp, fn, matched_ious]
        layout_acc: Dict[str, List[Any]] = {
            "red_stamp": [0, 0, 0, []],
            "blue_signature": [0, 0, 0, []],
            "table_region": [0, 0, 0, []],
        }
        pii_acc: Dict[str, List[Any]] = {
            "face": [0, 0, 0, []],
            "red_stamp": [0, 0, 0, []],
            "blue_signature": [0, 0, 0, []],
        }
        pos_layout_ms: List[float] = []
        pos_pii_ms: List[float] = []
        jpeg_qualities_used: List[int] = []

        # 1. Positive degraded Vietnamese documents (known GT boxes for stamp, signature, table, face)
        for _ in range(n_pos):
            img, gt = _tao_anh_tai_lieu_chuan(
                rong=480,
                cao=600,
                co_dau_do=True,
                co_chu_ky_xanh=True,
                co_bang=True,
                co_chan_dung=True,
                rng=rng,
            )
            jq = int(rng.integers(48, 73))
            jpeg_qualities_used.append(jq)
            degraded = _suy_giam_anh_scan_thuc_te(
                img,
                rng,
                skew_deg=0.0,
                jpeg_quality=jq,
                noise_sigma=float(rng.uniform(4.5, 7.5)),
                add_shadow=True,
                blur_sigma=float(rng.uniform(0.45, 0.85)),
            )

            gt_by_label: Dict[str, List[Any]] = {
                "red_stamp": [],
                "blue_signature": [],
                "table_region": [],
                "face": [],
            }
            for item in gt.get("boxes", []):
                lbl = str(item.get("label") or "")
                if lbl in gt_by_label:
                    gt_by_label[lbl].append(item["box"])

            t_ly = time.perf_counter()
            layout = tim_bo_cuc_tai_lieu_bfs(degraded)
            pos_layout_ms.append((time.perf_counter() - t_ly) * 1000.0)

            pred_layout = {
                "red_stamp": layout.get("red_stamps", []),
                "blue_signature": layout.get("blue_signatures", []),
                "table_region": layout.get("table_regions", []),
            }
            for lbl in ("red_stamp", "blue_signature", "table_region"):
                tp, fp, fn, m_ious = _khop_khung_iou_raw(
                    gt_by_label[lbl], pred_layout[lbl], iou_thresh=iou_thresh
                )
                layout_acc[lbl][0] += tp
                layout_acc[lbl][1] += fp
                layout_acc[lbl][2] += fn
                layout_acc[lbl][3].extend(m_ious)

            t_pii = time.perf_counter()
            _, bc = shield.che_anh(degraded)
            pos_pii_ms.append((time.perf_counter() - t_pii) * 1000.0)
            pred_pii_by_label: Dict[str, List[Any]] = {"face": [], "red_stamp": [], "blue_signature": []}
            for reg in bc.get("danh_sach_vung", []):
                rlbl = str(reg.get("nhan") or "")
                if rlbl in pred_pii_by_label:
                    pred_pii_by_label[rlbl].append(reg)
            for lbl in ("face", "red_stamp", "blue_signature"):
                tp, fp, fn, m_ious = _khop_khung_iou_raw(
                    gt_by_label[lbl], pred_pii_by_label[lbl], iou_thresh=iou_thresh
                )
                pii_acc[lbl][0] += tp
                pii_acc[lbl][1] += fp
                pii_acc[lbl][2] += fn
                pii_acc[lbl][3].extend(m_ious)

        # 2. Negative control degraded pages (text + table ONLY; ZERO red stamps, ZERO blue signatures, ZERO faces)
        layout_fp_pages = 0
        layout_fp_boxes = 0
        pii_fp_pages = 0
        pii_fp_boxes = 0
        clean_false_redaction_pcts: List[float] = []
        for _ in range(n_neg):
            clean_img, _ = _tao_anh_tai_lieu_chuan(
                rong=480,
                cao=600,
                co_dau_do=False,
                co_chu_ky_xanh=False,
                co_bang=True,
                co_chan_dung=False,
                rng=rng,
            )
            jq = int(rng.integers(48, 73))
            jpeg_qualities_used.append(jq)
            degraded_neg = _suy_giam_anh_scan_thuc_te(
                clean_img,
                rng,
                skew_deg=0.0,
                jpeg_quality=jq,
                noise_sigma=float(rng.uniform(4.5, 7.5)),
                add_shadow=True,
                blur_sigma=float(rng.uniform(0.45, 0.85)),
            )
            neg_layout = tim_bo_cuc_tai_lieu_bfs(degraded_neg)
            n_ly_fp = len(neg_layout.get("red_stamps", [])) + len(neg_layout.get("blue_signatures", []))
            if n_ly_fp > 0:
                layout_fp_pages += 1
                layout_fp_boxes += n_ly_fp

            neg_redacted, neg_bc = shield.che_anh(degraded_neg)
            n_pii_fp = int(neg_bc.get("tong_so_vung_da_che", 0))
            if n_pii_fp > 0:
                pii_fp_pages += 1
                pii_fp_boxes += n_pii_fp
            delta_neg = np.abs(degraded_neg.astype(np.int16) - neg_redacted.astype(np.int16)).max(axis=-1)
            clean_false_redaction_pcts.append(float(np.mean(delta_neg > 10) * 100.0))

        # 3. Degraded Deskew (shadow + Gaussian noise + blur + JPEG compression + known skew angles)
        deskew_angles = (-9.0, -5.5, -2.5, 2.5, 5.5, 9.0)
        base_doc = np.full((300, 420, 3), 248, dtype=np.uint8)
        for y in range(44, 260, 24):
            base_doc[y : y + 7, 46:374] = (24, 26, 30)
        deg_deskew_errs: List[float] = []
        deg_deskew_lats: List[float] = []
        for gt_deg in deskew_angles:
            jq = int(rng.integers(48, 73))
            deg_rot = _suy_giam_anh_scan_thuc_te(
                base_doc,
                rng,
                skew_deg=float(gt_deg),
                jpeg_quality=jq,
                noise_sigma=float(rng.uniform(4.5, 8.0)),
                add_shadow=True,
                blur_sigma=float(rng.uniform(0.45, 0.85)),
            )
            t_dk = time.perf_counter()
            _, est_corr_deg = uoc_luong_goc_nghieng_va_xoay_thang(deg_rot, goc_toi_da=15.0, buoc=0.5)
            deg_deskew_lats.append((time.perf_counter() - t_dk) * 1000.0)
            deg_deskew_errs.append(abs((-float(est_corr_deg)) - float(gt_deg)))

        layout_iou_summary = {
            lbl: _tong_hop_iou(v[0], v[1], v[2], v[3]) for lbl, v in layout_acc.items()
        }
        layout_overall = _tong_hop_iou(
            sum(v[0] for v in layout_acc.values()),
            sum(v[1] for v in layout_acc.values()),
            sum(v[2] for v in layout_acc.values()),
            [x for v in layout_acc.values() for x in v[3]],
        )
        pii_iou_summary = {
            lbl: _tong_hop_iou(v[0], v[1], v[2], v[3]) for lbl, v in pii_acc.items()
        }
        pii_overall = _tong_hop_iou(
            sum(v[0] for v in pii_acc.values()),
            sum(v[1] for v in pii_acc.values()),
            sum(v[2] for v in pii_acc.values()),
            [x for v in pii_acc.values() for x in v[3]],
        )

        return {
            "benchmark_tier": "realistic_degraded_document",
            "iou_threshold": float(iou_thresh),
            "so_mau_duong": n_pos,
            "so_mau_am": n_neg,
            "degradations": {
                "shadow_gradient": True,
                "gaussian_noise_sigma_range": [4.5, 8.0],
                "gaussian_blur_sigma_range": [0.45, 0.85],
                "pillow_jpeg_quality_range": [min(jpeg_qualities_used), max(jpeg_qualities_used)],
            },
            "layout_iou": {
                **layout_iou_summary,
                "overall": layout_overall,
                "p50_ms": round(float(np.median(pos_layout_ms)), 2),
            },
            "pii_shield_iou": {
                **pii_iou_summary,
                "overall": pii_overall,
                "p50_ms": round(float(np.median(pos_pii_ms)), 2),
            },
            "negative_control": {
                "so_mau_am": n_neg,
                "layout_false_positive_pages": layout_fp_pages,
                "layout_false_positive_boxes": layout_fp_boxes,
                "layout_false_positive_rate": round(layout_fp_pages / float(n_neg), 4),
                "pii_false_positive_pages": pii_fp_pages,
                "pii_false_positive_boxes": pii_fp_boxes,
                "pii_false_positive_rate": round(pii_fp_pages / float(n_neg), 4),
                "clean_page_false_redaction_area_pct": round(float(np.mean(clean_false_redaction_pcts)), 4),
            },
            "layout_false_positive_rate": round(layout_fp_pages / float(n_neg), 4),
            "pii_false_positive_rate": round(pii_fp_pages / float(n_neg), 4),
            "clean_page_false_redaction_area_pct": round(float(np.mean(clean_false_redaction_pcts)), 4),
            "degraded_deskew_mae_do": round(float(np.mean(deg_deskew_errs)), 3),
            "degraded_deskew_max_error_do": round(float(np.max(deg_deskew_errs)), 3),
            "degraded_deskew_p50_ms": round(float(np.median(deg_deskew_lats)), 2),
        }

    def do_bo_du_lieu_thuc_te_ngoai(
        self,
        dataset_dir: Union[str, Path],
        *,
        iou_thresh: float = 0.30,
    ) -> Dict[str, Any]:
        """Đánh giá thật trên thư mục bộ dữ liệu ảnh ngoài kèm `manifest.json` (IoU theo nhãn + Negative-Page FPR + Deskew)."""
        from PIL import Image

        root = Path(dataset_dir).resolve()
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy manifest.json tại: {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset_name = str(manifest.get("dataset_name") or root.name)
        samples = list(manifest.get("samples") or [])
        if not samples:
            raise ValueError(f"manifest.json không chứa mẫu kiểm thử nào: {manifest_path}")

        shield = ChePIIHinhAnh(
            che_mat=True,
            che_dau_do=True,
            che_chu_ky_xanh=True,
            che_ma_qr_day_dac=False,
            phuong_phap_che="pixelate",
            kich_thuoc_khoi=10,
        )

        layout_labels = ("red_stamp", "blue_signature", "table_region")
        pii_labels = ("face", "red_stamp", "blue_signature")
        layout_acc: Dict[str, List[Any]] = {lbl: [0, 0, 0, []] for lbl in layout_labels}
        pii_acc: Dict[str, List[Any]] = {lbl: [0, 0, 0, []] for lbl in pii_labels}

        neg_samples = 0
        neg_layout_fp_pages = 0
        neg_pii_fp_pages = 0
        neg_false_redaction_pcts: List[float] = []
        deskew_errs: List[float] = []
        deskew_lats: List[float] = []
        layout_lats: List[float] = []
        pii_lats: List[float] = []

        for sample in samples:
            rel_img = str(sample.get("image") or "").strip()
            if not rel_img:
                raise ValueError("Mỗi phần tử trong manifest.json bắt buộc có trường `image`.")
            img_path = (root / rel_img).resolve()
            if not img_path.is_relative_to(root):
                raise ValueError(f"Đường dẫn ảnh vượt ra ngoài thư mục dataset: {rel_img}")
            if not img_path.is_file():
                raise FileNotFoundError(f"Không tìm thấy tệp ảnh trong dataset: {img_path}")

            with Image.open(img_path) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)

            gt_by_label: Dict[str, List[Any]] = {
                "red_stamp": [],
                "blue_signature": [],
                "table_region": [],
                "face": [],
            }
            for box_item in sample.get("boxes") or []:
                lbl = str(box_item.get("label") or "").strip()
                if lbl in gt_by_label and "box" in box_item:
                    gt_by_label[lbl].append(box_item["box"])

            if "skew_deg" in sample and sample["skew_deg"] is not None:
                gt_skew = float(sample["skew_deg"])
                t_dk = time.perf_counter()
                _, est_corr = uoc_luong_goc_nghieng_va_xoay_thang(arr, goc_toi_da=15.0, buoc=0.5)
                deskew_lats.append((time.perf_counter() - t_dk) * 1000.0)
                deskew_errs.append(abs((-float(est_corr)) - gt_skew))

            t_ly = time.perf_counter()
            layout = tim_bo_cuc_tai_lieu_bfs(arr)
            layout_lats.append((time.perf_counter() - t_ly) * 1000.0)
            pred_layout = {
                "red_stamp": layout.get("red_stamps", []),
                "blue_signature": layout.get("blue_signatures", []),
                "table_region": layout.get("table_regions", []),
            }
            for lbl in layout_labels:
                tp, fp, fn, m_ious = _khop_khung_iou_raw(
                    gt_by_label[lbl], pred_layout[lbl], iou_thresh=iou_thresh
                )
                layout_acc[lbl][0] += tp
                layout_acc[lbl][1] += fp
                layout_acc[lbl][2] += fn
                layout_acc[lbl][3].extend(m_ious)

            t_pii = time.perf_counter()
            redacted, bc = shield.che_anh(arr)
            pii_lats.append((time.perf_counter() - t_pii) * 1000.0)
            pred_pii: Dict[str, List[Any]] = {lbl: [] for lbl in pii_labels}
            for reg in bc.get("danh_sach_vung", []):
                rlbl = str(reg.get("nhan") or "")
                if rlbl in pred_pii:
                    pred_pii[rlbl].append(reg)
            for lbl in pii_labels:
                tp, fp, fn, m_ious = _khop_khung_iou_raw(
                    gt_by_label[lbl], pred_pii[lbl], iou_thresh=iou_thresh
                )
                pii_acc[lbl][0] += tp
                pii_acc[lbl][1] += fp
                pii_acc[lbl][2] += fn
                pii_acc[lbl][3].extend(m_ious)

            has_sensitive_gt = any(len(gt_by_label[lbl]) > 0 for lbl in pii_labels)
            if not has_sensitive_gt:
                neg_samples += 1
                if len(pred_layout["red_stamp"]) > 0 or len(pred_layout["blue_signature"]) > 0:
                    neg_layout_fp_pages += 1
                if int(bc.get("tong_so_vung_da_che", 0)) > 0:
                    neg_pii_fp_pages += 1
                delta_neg = np.abs(arr.astype(np.int16) - redacted.astype(np.int16)).max(axis=-1)
                neg_false_redaction_pcts.append(float(np.mean(delta_neg > 10) * 100.0))

        layout_iou = {lbl: _tong_hop_iou(v[0], v[1], v[2], v[3]) for lbl, v in layout_acc.items()}
        pii_iou = {lbl: _tong_hop_iou(v[0], v[1], v[2], v[3]) for lbl, v in pii_acc.items()}
        per_label_iou = {
            "red_stamp": layout_iou["red_stamp"],
            "blue_signature": layout_iou["blue_signature"],
            "table_region": layout_iou["table_region"],
            "face": pii_iou["face"],
        }

        out: Dict[str, Any] = {
            "benchmark_tier": "real_external_dataset",
            "dataset_name": dataset_name,
            "dataset_dir": str(root),
            "num_samples": len(samples),
            "iou_threshold": float(iou_thresh),
            "per_label_iou": per_label_iou,
            "layout_iou": {
                **layout_iou,
                "overall": _tong_hop_iou(
                    sum(v[0] for v in layout_acc.values()),
                    sum(v[1] for v in layout_acc.values()),
                    sum(v[2] for v in layout_acc.values()),
                    [x for v in layout_acc.values() for x in v[3]],
                ),
                "p50_ms": round(float(np.median(layout_lats)), 2),
            },
            "pii_shield_iou": {
                **pii_iou,
                "overall": _tong_hop_iou(
                    sum(v[0] for v in pii_acc.values()),
                    sum(v[1] for v in pii_acc.values()),
                    sum(v[2] for v in pii_acc.values()),
                    [x for v in pii_acc.values() for x in v[3]],
                ),
                "p50_ms": round(float(np.median(pii_lats)), 2),
            },
            "negative_control": {
                "negative_samples": neg_samples,
                "layout_false_positive_pages": neg_layout_fp_pages,
                "layout_false_positive_rate": round(neg_layout_fp_pages / float(neg_samples), 4)
                if neg_samples > 0
                else None,
                "pii_false_positive_pages": neg_pii_fp_pages,
                "pii_false_positive_rate": round(neg_pii_fp_pages / float(neg_samples), 4)
                if neg_samples > 0
                else None,
                "clean_page_false_redaction_area_pct": round(float(np.mean(neg_false_redaction_pcts)), 4)
                if neg_false_redaction_pcts
                else None,
            },
        }
        if deskew_errs:
            out["deskew"] = {
                "so_mau": len(deskew_errs),
                "mae_do": round(float(np.mean(deskew_errs)), 3),
                "max_error_do": round(float(np.max(deskew_errs)), 3),
                "p50_ms": round(float(np.median(deskew_lats)), 2),
            }
        return out

    evaluate_external_dataset = do_bo_du_lieu_thuc_te_ngoai

    def chay_toan_bo(
        self,
        *,
        bao_gom_onnx_hub: bool = False,
        thu_muc_hub: Optional[Union[str, Path]] = None,
        cac_preset_onnx: Optional[Sequence[str]] = None,
        cac_goc_deskew: Optional[Sequence[float]] = None,
        so_mau_bo_cuc_moi_lop: int = 5,
        so_tai_lieu_pii: int = 12,
        so_epoch_cnn: int = 12,
        so_mau_suy_giam_duong: int = 8,
        so_mau_suy_giam_am: int = 6,
        dataset_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Chạy trọn bộ ViDoc-Vision Benchmark v1 (gồm trục tài liệu suy giảm thực tế & tùy chọn bộ dữ liệu ngoài)."""
        t0 = time.perf_counter()
        deskew = (
            self.do_xoay_thang_deskew(cac_goc_thu=cac_goc_deskew)
            if cac_goc_deskew is not None
            else self.do_xoay_thang_deskew()
        )
        layout = self.do_bo_cuc_tai_lieu_bfs(so_mau_moi_lop=so_mau_bo_cuc_moi_lop)
        pii = self.do_che_pii_hinh_anh_nd13(so_tai_lieu=so_tai_lieu_pii)
        vaidb = self.do_truy_van_da_phuong_thuc_vaidb()
        cnn = self.do_hoi_tu_mang_cnn(so_epoch=so_epoch_cnn)
        onnx_hub = (
            self.do_suy_luan_onnx_hub_thuc_te(
                thu_muc_hub=thu_muc_hub,
                tu_dong_tai=True,
                cac_preset=cac_preset_onnx,
            )
            if bao_gom_onnx_hub
            else self.do_suy_luan_onnx_hub_thuc_te(thu_muc_hub=thu_muc_hub, tu_dong_tai=False)
        )
        realistic_degraded = self.do_tai_lieu_suy_giam_thuc_te(
            so_mau_duong=so_mau_suy_giam_duong,
            so_mau_am=so_mau_suy_giam_am,
        )
        res: Dict[str, Any] = {
            "benchmark": "ViDoc-Vision Benchmark v1",
            "tong_thoi_gian_s": round(time.perf_counter() - t0, 3),
            "deskew": deskew,
            "layout_bfs": layout,
            "visual_pii_shield_nd13": pii,
            "multimodal_vaidb_aes256": vaidb,
            "cnn_convergence": cnn,
            "onnx_vision_hub": onnx_hub,
            "realistic_degraded_document": realistic_degraded,
        }
        if dataset_dir is not None and str(dataset_dir).strip():
            res["external_real_dataset"] = self.do_bo_du_lieu_thuc_te_ngoai(dataset_dir)
            res["tong_thoi_gian_s"] = round(time.perf_counter() - t0, 3)
        return res


ViDocVisionBenchmark = BoChuanDoThiGiacViDoc

__all__ = [
    "BoChuanDoThiGiacViDoc",
    "ViDocVisionBenchmark",
    "tinh_cer_wer",
    "_suy_giam_anh_scan_thuc_te",
    "_khop_khung_iou",
    "_format_onnx_detector_benchmark",
]
