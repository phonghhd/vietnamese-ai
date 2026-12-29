"""Xử lý ảnh thuần NumPy & thuật toán đồ thị/không gian BFS, DFS (Zero-Dependency).

Cung cấp các phép toán nền tảng thị giác máy tính không phụ thuộc OpenCV:
- Tích chập 2D vector hóa (`sliding_window_view`), lọc Gaussian, biên Sobel.
- Nhị phân hóa Otsu & thích nghi (Integral Image O(H*W)), tự xoay thẳng trang scan (`deskew`).
- Tách dấu đỏ & chữ ký mực xanh trên tài liệu hành chính Việt Nam.
- BFS phân vùng thành phần liên thông (`tim_thanh_phan_lien_thong_bfs`), DFS tô loang lặp (`to_loang_dfs`),
  phân tích bố cục tài liệu (`tim_bo_cuc_tai_lieu_bfs`) và duyệt đồ thị BFS/DFS chuẩn.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, TypeVar

import numpy as np

_PILImage: Any
try:
    from PIL import Image as _PILImage
except Exception:
    _PILImage = None

TNode = TypeVar("TNode")


@dataclass
class KhungGioiHan:
    """Khung giới hạn 2D (Bounding Box) theo tọa độ pixel `[x1, y1, x2, y2]`."""

    x1: int
    y1: int
    x2: int
    y2: int
    dien_tich: int = 0
    nhan: str = ""
    do_tin_cay: float = 1.0
    diem_moc: Optional[List[Tuple[float, float]]] = None

    @property
    def rong(self) -> int:
        return max(0, int(self.x2) - int(self.x1) + 1)

    @property
    def cao(self) -> int:
        return max(0, int(self.y2) - int(self.y1) + 1)

    @property
    def tam(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def iou(self, khac: "KhungGioiHan") -> float:
        """Tính chỉ số giao trên hợp (Intersection over Union) với một khung khác."""
        ix1 = max(self.x1, khac.x1)
        iy1 = max(self.y1, khac.y1)
        ix2 = min(self.x2, khac.x2)
        iy2 = min(self.y2, khac.y2)
        inter_w = max(0, ix2 - ix1 + 1)
        inter_h = max(0, iy2 - iy1 + 1)
        inter = float(inter_w * inter_h)
        if inter <= 0.0:
            return 0.0
        area_a = float(self.rong * self.cao)
        area_b = float(khac.rong * khac.cao)
        union = area_a + area_b - inter
        return float(inter / union) if union > 0.0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "x1": int(self.x1),
            "y1": int(self.y1),
            "x2": int(self.x2),
            "y2": int(self.y2),
            "rong": self.rong,
            "cao": self.cao,
            "dien_tich": int(self.dien_tich or (self.rong * self.cao)),
            "nhan": self.nhan,
            "do_tin_cay": round(float(self.do_tin_cay), 4),
        }
        if self.diem_moc is not None:
            out["diem_moc"] = [[round(float(px), 2), round(float(py), 2)] for px, py in self.diem_moc]
        return out


BoundingBox = KhungGioiHan


def chuyen_anh_xam(anh: np.ndarray) -> np.ndarray:
    """Chuyển đổi mảng ảnh `(H, W)` hoặc `(H, W, 3/4)` sang đa mức xám `float32` `[0, 255]`."""
    arr = np.asarray(anh, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return arr[..., 0].astype(np.float32)
    raise ValueError(f"Định dạng mảng ảnh không hợp lệ: shape={arr.shape}")


def tich_chap_2d(
    anh: np.ndarray,
    kernel: np.ndarray,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Thực hiện phép tích chập 2D (cross-correlation) thuần NumPy cho ảnh 2D hoặc 3D `(H, W, C)`."""
    arr = np.asarray(anh, dtype=np.float32)
    k = np.asarray(kernel, dtype=np.float32)
    if k.ndim != 2:
        raise ValueError(f"Kernel 2D phải có 2 chiều, nhận được shape={k.shape}")
    if stride < 1:
        raise ValueError("stride phải >= 1")
    if padding < 0:
        raise ValueError("padding phải >= 0")

    kh, kw = k.shape
    if arr.ndim == 2:
        padded = np.pad(arr, ((padding, padding), (padding, padding)), mode="edge") if padding > 0 else arr
        if padded.shape[0] < kh or padded.shape[1] < kw:
            raise ValueError(f"Ảnh sau đệm {padded.shape} nhỏ hơn kernel {k.shape}")
        win = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))[::stride, ::stride]
        return np.tensordot(win, k, axes=([2, 3], [0, 1])).astype(np.float32)

    if arr.ndim == 3:
        channels = [tich_chap_2d(arr[..., c], k, stride=stride, padding=padding) for c in range(arr.shape[2])]
        return np.stack(channels, axis=-1).astype(np.float32)

    raise ValueError(f"Chỉ hỗ trợ ảnh 2D hoặc 3D, nhận được shape={arr.shape}")


def loc_gaussian(anh: np.ndarray, kich_thuoc: int = 5, sigma: float = 1.0) -> np.ndarray:
    """Làm mịn khử nhiễu ảnh bằng bộ lọc Gaussian 2D thuần NumPy."""
    size = max(3, int(kich_thuoc))
    if size % 2 == 0:
        size += 1
    sig = max(1e-3, float(sigma))
    half = size // 2
    ax = np.arange(-half, half + 1, dtype=np.float32)
    g1d = np.exp(-(ax * ax) / (2.0 * sig * sig))
    g1d /= float(np.sum(g1d))
    kernel = np.outer(g1d, g1d).astype(np.float32)
    return tich_chap_2d(anh, kernel, stride=1, padding=half)


def phat_hien_bien_sobel(anh: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Phát hiện biên cạnh bằng toán tử Sobel 3x3, trả về `(do_lon, gx, gy)`."""
    gray = chuyen_anh_xam(anh)
    kx = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=np.float32)
    ky = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=np.float32)
    gx = tich_chap_2d(gray, kx, stride=1, padding=1)
    gy = tich_chap_2d(gray, ky, stride=1, padding=1)
    mag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    return mag, gx, gy


def nhi_phan_otsu(anh_xam: np.ndarray, nen_sang: bool = True) -> Tuple[np.ndarray, float]:
    """Nhị phân hóa ảnh bằng ngưỡng Otsu tối ưu, trả về `(mat_na_tien_canh_bool, nguong)`."""
    gray = chuyen_anh_xam(anh_xam)
    flat = np.clip(np.rint(gray).ravel(), 0, 255).astype(np.int32)
    if flat.size == 0:
        return np.zeros_like(gray, dtype=bool), 128.0
    hist = np.bincount(flat, minlength=256).astype(np.float64)
    total = float(flat.size)
    bins = np.arange(256, dtype=np.float64)
    sum_total = float(np.dot(bins, hist))

    w_b = np.cumsum(hist)
    w_f = total - w_b
    sum_b = np.cumsum(bins * hist)
    valid = (w_b > 0) & (w_f > 0)
    if not np.any(valid):
        thresh = 128.0
    else:
        m_b = np.zeros(256, dtype=np.float64)
        m_f = np.zeros(256, dtype=np.float64)
        m_b[valid] = sum_b[valid] / w_b[valid]
        m_f[valid] = (sum_total - sum_b[valid]) / w_f[valid]
        var_between = w_b * w_f * ((m_b - m_f) ** 2)
        max_var = float(np.max(var_between))
        # Lấy trung điểm các ngưỡng đạt cực đại phương sai giữa lớp để tối đa biên phân cách 2 đỉnh
        best_bins = np.flatnonzero(var_between >= max_var - 1e-12)
        thresh = float(np.mean(best_bins)) if best_bins.size > 0 else float(int(np.argmax(var_between)))

    mask = (gray <= thresh) if nen_sang else (gray > thresh)
    return mask.astype(bool), thresh


def nhi_phan_thich_nghi(
    anh_xam: np.ndarray,
    kich_thuoc_cua_so: int = 15,
    hang_so_c: float = 8.0,
    nen_sang: bool = True,
) -> np.ndarray:
    """Nhị phân hóa thích nghi O(H*W) bằng ảnh tích phân (Integral Image), chống bóng đổ khi chụp/scan tài liệu."""
    gray = chuyen_anh_xam(anh_xam).astype(np.float64)
    h, w = gray.shape
    win = max(3, int(kich_thuoc_cua_so))
    if win % 2 == 0:
        win += 1
    r = win // 2

    padded = np.pad(gray, ((r, r), (r, r)), mode="edge")
    integ = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    integ = np.cumsum(np.cumsum(integ, axis=0), axis=1)

    y1 = np.arange(h)[:, None]
    y2 = y1 + win
    x1 = np.arange(w)[None, :]
    x2 = x1 + win
    local_sum = integ[y2, x2] - integ[y1, x2] - integ[y2, x1] + integ[y1, x1]
    local_mean = local_sum / float(win * win)

    if nen_sang:
        return (gray < (local_mean - float(hang_so_c))).astype(bool)
    return (gray > (local_mean + float(hang_so_c))).astype(bool)


def gian_no_nhi_phan(mask: np.ndarray, kich_thuoc_y: int = 3, kich_thuoc_x: int = 3) -> np.ndarray:
    """Phép giãn nở hình thái (Morphological Dilation) thuần NumPy dùng để gom ký tự thành dòng/khối."""
    m = np.asarray(mask, dtype=bool)
    ky = max(1, int(kich_thuoc_y))
    kx = max(1, int(kich_thuoc_x))
    py = ky // 2
    px = kx // 2
    padded = np.pad(m, ((py, ky - 1 - py), (px, kx - 1 - px)), mode="constant", constant_values=False)
    win = np.lib.stride_tricks.sliding_window_view(padded, (ky, kx))
    return np.any(win, axis=(2, 3)).astype(bool)


def tach_dau_do_va_chu_ky_xanh(anh_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Tách mặt nạ con dấu đỏ và chữ ký mực xanh trên tài liệu Việt Nam bằng thuần NumPy."""
    arr = np.asarray(anh_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        h, w = arr.shape[:2]
        empty = np.zeros((h, w), dtype=bool)
        return empty, empty
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]
    max_gb = np.maximum(g, b)
    max_rg = np.maximum(r, g)

    # Con dấu đỏ hành chính: kênh R nổi trội rõ rệt so với cả G và B (tránh nhầm tông da người có G cao)
    mask_dau_do = (r >= 115.0) & ((r - max_gb) >= 45.0) & (r >= max_gb * 1.60)
    # Chữ ký bút bi mực xanh: kênh B nổi trội so với R và không quá sáng (tránh nền trắng)
    mask_chu_ky = (b >= 90.0) & ((b - r) >= 35.0) & ((b - g) >= 15.0) & (max_rg <= 210.0)
    return mask_dau_do.astype(bool), mask_chu_ky.astype(bool)


def _gop_khung_chong_lap(khung_list: Sequence[KhungGioiHan], le_px: int = 4) -> List[KhungGioiHan]:
    """Gộp các khung con lồng nhau hoặc sát nhau (ví dụ vòng ngoài + vòng trong + ngôi sao của 1 con dấu tròn VN)."""
    if len(khung_list) <= 1:
        return list(khung_list)
    pad = max(0, int(le_px))
    boxes = [
        KhungGioiHan(
            x1=b.x1,
            y1=b.y1,
            x2=b.x2,
            y2=b.y2,
            dien_tich=b.dien_tich,
            nhan=b.nhan,
            do_tin_cay=b.do_tin_cay,
            diem_moc=b.diem_moc,
        )
        for b in khung_list
    ]
    changed = True
    while changed and len(boxes) > 1:
        changed = False
        merged: List[KhungGioiHan] = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            cur = boxes[i]
            used[i] = True
            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                oth = boxes[j]
                if (
                    cur.x1 - pad <= oth.x2
                    and oth.x1 - pad <= cur.x2
                    and cur.y1 - pad <= oth.y2
                    and oth.y1 - pad <= cur.y2
                ):
                    cur = KhungGioiHan(
                        x1=min(cur.x1, oth.x1),
                        y1=min(cur.y1, oth.y1),
                        x2=max(cur.x2, oth.x2),
                        y2=max(cur.y2, oth.y2),
                        dien_tich=cur.dien_tich + oth.dien_tich,
                        nhan=cur.nhan or oth.nhan,
                        do_tin_cay=max(cur.do_tin_cay, oth.do_tin_cay),
                    )
                    used[j] = True
                    changed = True
            merged.append(cur)
        boxes = merged
    boxes.sort(key=lambda b: (b.y1, b.x1))
    return boxes


def xoay_anh_song_tuyen(anh: np.ndarray, goc_do: float, gia_tri_nen: float = 255.0) -> np.ndarray:
    """Xoay ảnh 2D hoặc 3D theo góc độ bằng nội suy song tuyến (bilinear).

    Tự động tăng tốc bằng C/SIMD của Pillow khi có sẵn và tương thích; dự phòng
    100% thuần NumPy với toán tử nội suy song tuyến tương đương (Zero-Dependency).
    """
    raw = np.asarray(anh)
    if abs(float(goc_do)) < 1e-4:
        return np.asarray(raw, dtype=np.float32).copy()
    h, w = raw.shape[:2]
    rad = math.radians(float(goc_do))
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0

    # Tăng tốc tùy chọn bằng phép biến đổi Affine song tuyến của Pillow (cùng inverse map chính xác)
    if _PILImage is not None and (raw.ndim == 2 or (raw.ndim == 3 and raw.shape[2] == 3)) and h >= 2 and w >= 2:
        try:
            cxp = cx + 0.5
            cyp = cy + 0.5
            coeffs = (
                cos_a,
                sin_a,
                cxp - cos_a * cxp - sin_a * cyp,
                -sin_a,
                cos_a,
                cyp + sin_a * cxp - cos_a * cyp,
            )
            fill_f = float(gia_tri_nen)
            if raw.dtype == np.uint8:
                fill_i = max(0, min(255, int(round(fill_f))))
                if raw.ndim == 2:
                    im = _PILImage.fromarray(np.ascontiguousarray(raw), mode="L")
                    rot = im.transform(
                        (w, h),
                        _PILImage.Transform.AFFINE,
                        coeffs,
                        resample=_PILImage.Resampling.BILINEAR,
                        fillcolor=fill_i,
                    )
                    return np.asarray(rot, dtype=np.float32)
                im = _PILImage.fromarray(np.ascontiguousarray(raw), mode="RGB")
                rot = im.transform(
                    (w, h),
                    _PILImage.Transform.AFFINE,
                    coeffs,
                    resample=_PILImage.Resampling.BILINEAR,
                    fillcolor=(fill_i, fill_i, fill_i),
                )
                return np.asarray(rot, dtype=np.float32)
            if raw.ndim == 2:
                im_f = _PILImage.fromarray(np.ascontiguousarray(raw, dtype=np.float32), mode="F")
                rot_f = im_f.transform(
                    (w, h),
                    _PILImage.Transform.AFFINE,
                    coeffs,
                    resample=_PILImage.Resampling.BILINEAR,
                    fillcolor=fill_f,
                )
                return np.asarray(rot_f, dtype=np.float32)
            if raw.ndim == 3 and raw.shape[2] <= 4:
                out_f = np.empty((h, w, raw.shape[2]), dtype=np.float32)
                for ch in range(raw.shape[2]):
                    im_c = _PILImage.fromarray(np.ascontiguousarray(raw[:, :, ch], dtype=np.float32), mode="F")
                    rot_c = im_c.transform(
                        (w, h),
                        _PILImage.Transform.AFFINE,
                        coeffs,
                        resample=_PILImage.Resampling.BILINEAR,
                        fillcolor=fill_f,
                    )
                    out_f[:, :, ch] = np.asarray(rot_c, dtype=np.float32)
                return out_f
        except Exception:
            pass

    arr = np.asarray(raw, dtype=np.float32)
    cos_f = np.float32(cos_a)
    sin_f = np.float32(sin_a)
    cy_f = np.float32(cy)
    cx_f = np.float32(cx)

    dy = (np.arange(h, dtype=np.float32) - cy_f)[:, None]
    dx = (np.arange(w, dtype=np.float32) - cx_f)[None, :]
    src_x = cos_f * dx + sin_f * dy + cx_f
    src_y = (-sin_f) * dx + cos_f * dy + cy_f

    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    valid = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)

    out = np.full(arr.shape, np.float32(gia_tri_nen), dtype=np.float32)
    if not np.any(valid):
        return out

    vx0 = x0[valid]
    vy0 = y0[valid]
    wx = src_x[valid] - vx0
    wy = src_y[valid] - vy0
    one = np.float32(1.0)
    iwx = one - wx
    iwy = one - wy
    base_idx = vy0 * np.int32(w) + vx0

    if arr.ndim == 2:
        flat = np.ascontiguousarray(arr).ravel()
        top = flat[base_idx] * iwx + flat[base_idx + 1] * wx
        bot = flat[base_idx + w] * iwx + flat[base_idx + w + 1] * wx
        out[valid] = top * iwy + bot * wy
        return out

    flat3 = np.ascontiguousarray(arr).reshape(-1, arr.shape[2])
    wx3 = wx[:, None]
    wy3 = wy[:, None]
    iwx3 = iwx[:, None]
    iwy3 = iwy[:, None]
    top3 = flat3[base_idx] * iwx3 + flat3[base_idx + 1] * wx3
    bot3 = flat3[base_idx + w] * iwx3 + flat3[base_idx + w + 1] * wx3
    out[valid] = top3 * iwy3 + bot3 * wy3
    return out


def uoc_luong_goc_nghieng_va_xoay_thang(
    anh: np.ndarray,
    goc_toi_da: float = 12.0,
    buoc: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """Ước lượng góc nghiêng trang scan bằng chiếu tọa độ tiền cảnh đa phân giải (coarse-to-fine) và xoay thẳng."""
    arr = np.asarray(anh)
    if arr.size == 0 or arr.ndim < 2 or arr.shape[0] < 4 or arr.shape[1] < 4:
        return arr.copy(), 0.0

    h, w = arr.shape[:2]
    # Gộp trung bình khối (block-mean pooling) về cạnh lớn nhất <= 224 trước khi nhị phân hóa
    # giúp chống răng cưa nét chữ mảnh và loại bỏ chi phí Otsu toàn độ phân giải trên ảnh scan A4 300-DPI.
    scale = max(1, math.ceil(max(h, w) / 224.0))
    if scale > 1:
        sh = h // scale
        sw = w // scale
        if sh >= 4 and sw >= 4:
            inv_area = np.float32(1.0 / float(scale * scale))
            small_gray: Optional[np.ndarray] = None
            if _PILImage is not None and arr.dtype == np.uint8 and (
                arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 3)
            ):
                try:
                    crop_u8 = arr[: sh * scale, : sw * scale]
                    if not crop_u8.flags.c_contiguous:
                        crop_u8 = np.ascontiguousarray(crop_u8)
                    if arr.ndim == 3:
                        im_small = (
                            _PILImage.fromarray(crop_u8, mode="RGB")
                            .resize((sw, sh), resample=_PILImage.Resampling.BOX)
                            .convert("L")
                        )
                    else:
                        im_small = _PILImage.fromarray(crop_u8, mode="L").resize(
                            (sw, sh), resample=_PILImage.Resampling.BOX
                        )
                    small_gray = np.asarray(im_small, dtype=np.float32)
                except Exception:
                    small_gray = None

            if small_gray is not None:
                pass
            elif arr.ndim == 3 and arr.shape[2] >= 3:
                crop = arr[: sh * scale, : sw * scale, :3]
                if scale == 2:
                    b_rgb = (
                        crop[0::2, 0::2].astype(np.float32)
                        + crop[0::2, 1::2]
                        + crop[1::2, 0::2]
                        + crop[1::2, 1::2]
                    ) * inv_area
                else:
                    b_rgb = (
                        crop.reshape(sh, scale, sw, scale, 3)
                        .sum(axis=3, dtype=np.float32)
                        .sum(axis=1, dtype=np.float32)
                        * inv_area
                    )
                small_gray = (0.299 * b_rgb[..., 0] + 0.587 * b_rgb[..., 1] + 0.114 * b_rgb[..., 2]).astype(
                    np.float32
                )
            else:
                if arr.ndim == 2 and arr.dtype == np.uint8:
                    crop2_u8 = arr[: sh * scale, : sw * scale]
                    if scale == 2:
                        small_gray = (
                            crop2_u8[0::2, 0::2].astype(np.float32)
                            + crop2_u8[0::2, 1::2]
                            + crop2_u8[1::2, 0::2]
                            + crop2_u8[1::2, 1::2]
                        ) * inv_area
                    else:
                        small_gray = (
                            crop2_u8.reshape(sh, scale, sw, scale)
                            .sum(axis=3, dtype=np.uint32)
                            .sum(axis=1, dtype=np.uint32)
                            .astype(np.float32)
                            * inv_area
                        )
                else:
                    gray = chuyen_anh_xam(arr)
                    crop2 = gray[: sh * scale, : sw * scale]
                    if scale == 2:
                        small_gray = (
                            crop2[0::2, 0::2] + crop2[0::2, 1::2] + crop2[1::2, 0::2] + crop2[1::2, 1::2]
                        ) * inv_area
                    else:
                        small_gray = (
                            crop2.reshape(sh, scale, sw, scale)
                            .sum(axis=3, dtype=np.float32)
                            .sum(axis=1, dtype=np.float32)
                            * inv_area
                        )
        else:
            small_gray = chuyen_anh_xam(arr)
    else:
        small_gray = chuyen_anh_xam(arr)
    sh, sw = small_gray.shape

    small_mask, _ = nhi_phan_otsu(small_gray, nen_sang=True)
    fg_ratio = float(np.mean(small_mask))
    uneven_lighting = fg_ratio < 0.005 or fg_ratio > 0.45
    if not uneven_lighting and sh >= 8 and sw >= 8:
        # Đánh giá độ lệch nền giữa 4 góc phần tư và vùng tâm trên lưới rút gọn để phát hiện bóng đổ cực nhanh
        sg_sub = small_gray[::2, ::2]
        qh, qw = max(1, sg_sub.shape[0] // 2), max(1, sg_sub.shape[1] // 2)
        quad_bg = (
            float(np.median(sg_sub[:qh, :qw])),
            float(np.median(sg_sub[:qh, qw:])),
            float(np.median(sg_sub[qh:, :qw])),
            float(np.median(sg_sub[qh:, qw:])),
        )
        ch0, ch1 = sg_sub.shape[0] // 4, max(sg_sub.shape[0] // 4 + 1, (3 * sg_sub.shape[0]) // 4)
        cw0, cw1 = sg_sub.shape[1] // 4, max(sg_sub.shape[1] // 4 + 1, (3 * sg_sub.shape[1]) // 4)
        center_bg = float(np.median(sg_sub[ch0:ch1, cw0:cw1]))
        q_var = float(np.var(quad_bg))
        q_span = max(quad_bg) - min(quad_bg)
        if q_var >= 49.0 or q_span >= 16.0 or abs(center_bg - (sum(quad_bg) * 0.25)) >= 12.0:
            uneven_lighting = True
    if uneven_lighting:
        adapt_mask = nhi_phan_thich_nghi(small_gray, kich_thuoc_cua_so=15, hang_so_c=8.0, nen_sang=True)
        if int(np.sum(adapt_mask)) >= 20:
            small_mask = adapt_mask

    ys, xs = np.nonzero(small_mask)
    if ys.size < 8:
        return arr.copy(), 0.0

    cy = (sh - 1) / 2.0
    cx = (sw - 1) / 2.0
    dy = ys.astype(np.float32) - np.float32(cy)
    dx = xs.astype(np.float32) - np.float32(cx)
    n_bins = int(math.ceil(math.hypot(sh, sw))) + 8
    offset_half = np.float32(n_bins / 2.0 + 0.5)

    mean_sq = (float(ys.size) / float(n_bins)) ** 2
    inv_bins = 1.0 / float(n_bins)

    def _score_angle(ang_deg: float) -> float:
        # Khớp chính xác phép xoay thuận tương ứng với inverse map của `xoay_anh_song_tuyen`:
        # src_x = cos*dx_out + sin*dy_out, src_y = -sin*dx_out + cos*dy_out
        # => dy_out = sin*dx_src + cos*dy_src
        rad = math.radians(ang_deg)
        sin_a = np.float32(math.sin(rad))
        cos_a = np.float32(math.cos(rad))
        ry = (sin_a * dx + cos_a * dy + offset_half).astype(np.int32)
        np.clip(ry, 0, n_bins - 1, out=ry)
        counts = np.bincount(ry, minlength=n_bins)
        return float(np.dot(counts, counts)) * inv_bins - mean_sq

    max_ang = abs(float(goc_toi_da))
    fine_step = max(0.1, float(buoc))
    if max_ang < 1e-6:
        best_angle = 0.0
    else:
        coarse_step = max(fine_step, 2.0)
        n_coarse = max(2, int(round((2.0 * max_ang) / coarse_step)) + 1)
        coarse_angles = np.linspace(-max_ang, max_ang, n_coarse)

        evaluated: Dict[float, float] = {}
        coarse_scored: List[Tuple[float, float]] = []
        for ang in coarse_angles:
            a = round(float(ang), 4)
            sc = _score_angle(a)
            evaluated[a] = sc
            coarse_scored.append((sc, a))

        coarse_scored.sort(key=lambda item: item[0], reverse=True)
        top_peaks: List[float] = [coarse_scored[0][1]]
        for _, cand_a in coarse_scored[1:]:
            if abs(cand_a - top_peaks[0]) >= coarse_step * 0.9:
                top_peaks.append(cand_a)
                break
        if len(top_peaks) < 2 and len(coarse_scored) >= 2:
            top_peaks.append(coarse_scored[1][1])

        n_fine_full = max(2, int(round((2.0 * max_ang) / fine_step)) + 1)
        fine_grid = np.linspace(-max_ang, max_ang, n_fine_full)
        half_win = max(2.5, coarse_step * 1.5)

        best_score, best_angle = coarse_scored[0]
        for peak in top_peaks:
            lo = max(-max_ang, peak - half_win)
            hi = min(max_ang, peak + half_win)
            sub_angles = fine_grid[(fine_grid >= lo - 1e-6) & (fine_grid <= hi + 1e-6)]
            for ang in sub_angles:
                a = round(float(ang), 4)
                cached_sc = evaluated.get(a)
                if cached_sc is None:
                    sc = _score_angle(a)
                    evaluated[a] = sc
                else:
                    sc = cached_sc
                if sc > best_score:
                    best_score = sc
                    best_angle = a

    straightened = xoay_anh_song_tuyen(anh, best_angle, gia_tri_nen=255.0)
    return straightened, round(best_angle, 2)


def lam_mo_vung_anh(
    anh: np.ndarray,
    khung_list: Sequence[KhungGioiHan],
    kich_thuoc_khoi: int = 12,
    phuong_phap: str = "pixelate",
) -> np.ndarray:
    """Làm mờ / che kín các vùng nhạy cảm (Visual PII Redaction) theo phương pháp `pixelate`, `gaussian` hoặc `box`."""
    arr = np.asarray(anh)
    orig_dtype = arr.dtype
    out = arr.astype(np.float32).copy()
    h, w = out.shape[:2]
    bs = max(4, int(kich_thuoc_khoi))

    for box in khung_list:
        x1 = max(0, min(w - 1, int(box.x1)))
        y1 = max(0, min(h - 1, int(box.y1)))
        x2 = max(x1, min(w - 1, int(box.x2)))
        y2 = max(y1, min(h - 1, int(box.y2)))
        roi = out[y1 : y2 + 1, x1 : x2 + 1]
        if roi.size == 0:
            continue

        if phuong_phap == "box":
            roi[...] = 0.0
        elif phuong_phap == "gaussian":
            blurred = loc_gaussian(roi, kich_thuoc=max(5, (bs | 1)), sigma=max(2.0, bs / 3.0))
            out[y1 : y2 + 1, x1 : x2 + 1] = blurred
        else:
            # Pixelate (mosaic) không thể khôi phục chi tiết khuôn mặt/CCCD
            rh, rw = roi.shape[:2]
            for py in range(0, rh, bs):
                for px in range(0, rw, bs):
                    patch = roi[py : min(rh, py + bs), px : min(rw, px + bs)]
                    if roi.ndim == 3:
                        roi[py : min(rh, py + bs), px : min(rw, px + bs)] = np.mean(patch, axis=(0, 1))
                    else:
                        roi[py : min(rh, py + bs), px : min(rw, px + bs)] = float(np.mean(patch))

    if np.issubdtype(orig_dtype, np.integer):
        return np.clip(np.rint(out), 0, 255).astype(orig_dtype)
    return out.astype(orig_dtype)


# =============================================================================
# Thuật Toán BFS & DFS Thực Chiến Trên Ảnh 2D & Đồ Thị
# =============================================================================
def tim_thanh_phan_lien_thong_bfs(
    mask_nhi_phan: np.ndarray,
    ket_noi: int = 8,
    dien_tich_toi_thieu: int = 4,
    nhan_mac_dinh: str = "region",
) -> Tuple[np.ndarray, List[KhungGioiHan]]:
    """Phân vùng thành phần liên thông (Connected Components Labeling) bằng BFS lặp an toàn bộ nhớ.

    Trả về `(ban_do_nhan_int32, danh_sach_khung_gioi_han)` sắp xếp từ trên xuống dưới, trái sang phải.
    """
    mask = np.asarray(mask_nhi_phan, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"Mặt nạ nhị phân phải là mảng 2D, nhận được shape={mask.shape}")
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    neighbors = (
        ((-1, 0), (1, 0), (0, -1), (0, 1))
        if int(ket_noi) == 4
        else ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    )

    boxes: List[KhungGioiHan] = []
    cur_label = 0
    fg_ys, fg_xs = np.nonzero(mask)
    for start_y_np, start_x_np in zip(fg_ys.tolist(), fg_xs.tolist()):
        if labels[start_y_np, start_x_np] != 0:
            continue
        cur_label += 1
        q: deque[Tuple[int, int]] = deque([(start_y_np, start_x_np)])
        labels[start_y_np, start_x_np] = cur_label

        min_x = max_x = start_x_np
        min_y = max_y = start_y_np
        area = 0
        while q:
            cy, cx = q.popleft()
            area += 1
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            for dy, dx in neighbors:
                ny = cy + dy
                nx = cx + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labels[ny, nx] == 0:
                    labels[ny, nx] = cur_label
                    q.append((ny, nx))

        if area >= int(dien_tich_toi_thieu):
            boxes.append(
                KhungGioiHan(
                    x1=min_x,
                    y1=min_y,
                    x2=max_x,
                    y2=max_y,
                    dien_tich=area,
                    nhan=nhan_mac_dinh,
                    do_tin_cay=1.0,
                )
            )
        else:
            # Xóa nhãn nhiễu quá nhỏ khỏi label map
            labels[min_y : max_y + 1, min_x : max_x + 1][
                labels[min_y : max_y + 1, min_x : max_x + 1] == cur_label
            ] = 0

    boxes.sort(key=lambda b: (b.y1, b.x1))
    return labels, boxes


def to_loang_dfs(
    anh_hoac_mask: np.ndarray,
    diem_bat_dau: Tuple[int, int],
    gia_tri_moi: Any,
    nguong_sai_so: float = 0.0,
    ket_noi: int = 4,
) -> Tuple[np.ndarray, int]:
    """Thuật toán tô loang (Flood Fill) bằng DFS lặp (stack) — không bao giờ tràn ngăn xếp đệ quy.

    Args:
        anh_hoac_mask: Mảng ảnh 2D hoặc 3D `(H, W, C)`.
        diem_bat_dau: Tọa độ `(y, x)` bắt đầu tô loang.
        gia_tri_moi: Giá trị mới gán cho toàn bộ vùng liên thông.
        nguong_sai_so: Độ lệch tối đa (L-infinity) so với màu gốc để gộp vào vùng.
        ket_noi: 4 hoặc 8 hướng lân cận.

    Returns:
        `(anh_ket_qua, so_pixel_da_to)`
    """
    out = np.asarray(anh_hoac_mask).copy()
    h, w = out.shape[:2]
    sy, sx = int(diem_bat_dau[0]), int(diem_bat_dau[1])
    if not (0 <= sy < h and 0 <= sx < w):
        raise ValueError(f"Điểm bắt đầu ({sy}, {sx}) nằm ngoài kích thước ảnh ({h}, {w}).")

    seed_val = out[sy, sx].astype(np.float32) if out.ndim == 3 else float(out[sy, sx])
    tol = max(0.0, float(nguong_sai_so))
    visited = np.zeros((h, w), dtype=bool)
    neighbors = (
        ((-1, 0), (1, 0), (0, -1), (0, 1))
        if int(ket_noi) == 4
        else ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    )

    stack: List[Tuple[int, int]] = [(sy, sx)]
    visited[sy, sx] = True
    filled = 0
    while stack:
        cy, cx = stack.pop()
        out[cy, cx] = gia_tri_moi
        filled += 1
        for dy, dx in neighbors:
            ny = cy + dy
            nx = cx + dx
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                if out.ndim == 3:
                    diff = float(np.max(np.abs(out[ny, nx].astype(np.float32) - seed_val)))
                else:
                    diff = abs(float(out[ny, nx]) - float(seed_val))
                if diff <= tol:
                    visited[ny, nx] = True
                    stack.append((ny, nx))

    return out, filled


def tim_bo_cuc_tai_lieu_bfs(
    anh: np.ndarray,
    dien_tich_toi_thieu: int = 24,
    gop_ngang_px: int = 9,
    gop_doc_px: int = 3,
) -> Dict[str, Any]:
    """Phân tích bố cục tài liệu tiếng Việt thuần NumPy dùng BFS + tách dấu đỏ & chữ ký xanh.

    Phân tách tự động: `red_stamp` (con dấu đỏ), `blue_signature` (chữ ký xanh),
    `table_region` (khối bảng lớn mật độ biên cao) và `text_line` (dòng văn bản).
    """
    arr = np.asarray(anh)
    gray = chuyen_anh_xam(arr)
    h, w = gray.shape

    stamp_boxes: List[KhungGioiHan] = []
    sig_boxes: List[KhungGioiHan] = []
    if arr.ndim == 3 and arr.shape[2] >= 3:
        m_red, m_blue = tach_dau_do_va_chu_ky_xanh(arr)
        if np.any(m_red):
            _, stamp_boxes = tim_thanh_phan_lien_thong_bfs(
                gian_no_nhi_phan(m_red, 3, 3),
                ket_noi=8,
                dien_tich_toi_thieu=max(16, dien_tich_toi_thieu),
                nhan_mac_dinh="red_stamp",
            )
            stamp_boxes = _gop_khung_chong_lap(stamp_boxes, le_px=4)
        if np.any(m_blue):
            _, sig_boxes = tim_thanh_phan_lien_thong_bfs(
                gian_no_nhi_phan(m_blue, 3, 5),
                ket_noi=8,
                dien_tich_toi_thieu=max(16, dien_tich_toi_thieu),
                nhan_mac_dinh="blue_signature",
            )
            sig_boxes = _gop_khung_chong_lap(sig_boxes, le_px=4)

    # Nhị phân thích nghi + giãn nở ngang để gom chữ thành dòng
    fg_mask = nhi_phan_thich_nghi(gray, kich_thuoc_cua_so=15, hang_so_c=10.0, nen_sang=True)
    # Dự phòng nếu ảnh tổng hợp phẳng (biên sắc nét không bóng đổ)
    if int(np.sum(fg_mask)) < dien_tich_toi_thieu:
        fg_mask, _ = nhi_phan_otsu(gray, nen_sang=True)

    grouped = gian_no_nhi_phan(fg_mask, kich_thuoc_y=gop_doc_px, kich_thuoc_x=gop_ngang_px)
    _, raw_boxes = tim_thanh_phan_lien_thong_bfs(
        grouped, ket_noi=8, dien_tich_toi_thieu=dien_tich_toi_thieu, nhan_mac_dinh="text_line"
    )

    text_lines: List[KhungGioiHan] = []
    table_regions: List[KhungGioiHan] = []
    for box in raw_boxes:
        # Khối lớn có chiều cao và chiều rộng đáng kể (nhiều dòng nối liền bởi kẻ bảng) -> table_region
        if box.rong >= max(40, int(w * 0.25)) and box.cao >= max(36, int(h * 0.12)):
            box.nhan = "table_region"
            table_regions.append(box)
        else:
            box.nhan = "text_line"
            text_lines.append(box)

    all_regions = sorted(
        [*text_lines, *table_regions, *stamp_boxes, *sig_boxes],
        key=lambda b: (b.y1, b.x1),
    )
    return {
        "kich_thuoc_anh": {"cao": int(h), "rong": int(w)},
        "so_vung_tong": len(all_regions),
        "text_lines": [b.to_dict() for b in text_lines],
        "table_regions": [b.to_dict() for b in table_regions],
        "red_stamps": [b.to_dict() for b in stamp_boxes],
        "blue_signatures": [b.to_dict() for b in sig_boxes],
        "tat_ca_vung": [b.to_dict() for b in all_regions],
    }


def duyet_do_thi_bfs(
    do_thi: Mapping[TNode, Iterable[TNode]],
    dinh_bat_dau: TNode,
    dinh_dich: Optional[TNode] = None,
    do_sau_toi_da: Optional[int] = None,
) -> Dict[str, Any]:
    """Duyệt đồ thị theo chiều rộng (BFS) tìm đường đi ngắn nhất theo số cạnh (hỗ trợ scene graph / đồ thị luật)."""
    visited: Set[TNode] = {dinh_bat_dau}
    parent: Dict[TNode, Optional[TNode]] = {dinh_bat_dau: None}
    order: List[TNode] = []
    depths: Dict[TNode, int] = {dinh_bat_dau: 0}
    q: deque[Tuple[TNode, int]] = deque([(dinh_bat_dau, 0)])
    found = dinh_dich is not None and dinh_bat_dau == dinh_dich

    while q:
        node, depth = q.popleft()
        order.append(node)
        if dinh_dich is not None and node == dinh_dich:
            found = True
            break
        if do_sau_toi_da is not None and depth >= int(do_sau_toi_da):
            continue
        for nb in do_thi.get(node, ()):
            if nb not in visited:
                visited.add(nb)
                parent[nb] = node
                depths[nb] = depth + 1
                q.append((nb, depth + 1))

    path: List[TNode] = []
    if found and dinh_dich is not None:
        cur: Optional[TNode] = dinh_dich
        while cur is not None:
            path.append(cur)
            cur = parent.get(cur)
        path.reverse()

    return {
        "thu_tu_duyet": order,
        "do_sau": depths,
        "tim_thay_dich": found,
        "duong_di_ngan_nhat": path,
    }


def duyet_do_thi_dfs(
    do_thi: Mapping[TNode, Iterable[TNode]],
    dinh_bat_dau: TNode,
    do_sau_toi_da: Optional[int] = None,
) -> Dict[str, Any]:
    """Duyệt đồ thị theo chiều sâu (DFS lặp, phát hiện chu trình an toàn)."""
    visited: Set[TNode] = set()
    order: List[TNode] = []
    depths: Dict[TNode, int] = {}
    has_cycle = False
    stack: List[Tuple[TNode, int]] = [(dinh_bat_dau, 0)]

    while stack:
        node, depth = stack.pop()
        if node in visited:
            has_cycle = True
            continue
        visited.add(node)
        order.append(node)
        depths[node] = depth
        if do_sau_toi_da is not None and depth >= int(do_sau_toi_da):
            continue
        neighbors = list(do_thi.get(node, ()))
        for nb in reversed(neighbors):
            if nb not in visited:
                stack.append((nb, depth + 1))
            else:
                has_cycle = True

    return {
        "thu_tu_duyet": order,
        "do_sau": depths,
        "co_chu_trinh": has_cycle,
    }


# Alias song ngữ
ConnectedComponentsBFS = tim_thanh_phan_lien_thong_bfs
FloodFillDFS = to_loang_dfs
DocumentLayoutBFS = tim_bo_cuc_tai_lieu_bfs

__all__ = [
    "KhungGioiHan",
    "BoundingBox",
    "chuyen_anh_xam",
    "tich_chap_2d",
    "loc_gaussian",
    "phat_hien_bien_sobel",
    "nhi_phan_otsu",
    "nhi_phan_thich_nghi",
    "gian_no_nhi_phan",
    "tach_dau_do_va_chu_ky_xanh",
    "xoay_anh_song_tuyen",
    "uoc_luong_goc_nghieng_va_xoay_thang",
    "lam_mo_vung_anh",
    "tim_thanh_phan_lien_thong_bfs",
    "to_loang_dfs",
    "tim_bo_cuc_tai_lieu_bfs",
    "duyet_do_thi_bfs",
    "duyet_do_thi_dfs",
    "ConnectedComponentsBFS",
    "FloodFillDFS",
    "DocumentLayoutBFS",
]
