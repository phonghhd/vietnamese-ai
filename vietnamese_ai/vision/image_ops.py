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

    # Con dấu đỏ hành chính: kênh R nổi trội rõ rệt so với G và B
    mask_dau_do = (r >= 115.0) & ((r - max_gb) >= 40.0) & (r >= max_gb * 1.35)
    # Chữ ký bút bi mực xanh: kênh B nổi trội so với R và không quá sáng (tránh nền trắng)
    mask_chu_ky = (b >= 90.0) & ((b - r) >= 35.0) & ((b - g) >= 15.0) & (max_rg <= 210.0)
    return mask_dau_do.astype(bool), mask_chu_ky.astype(bool)


def xoay_anh_song_tuyen(anh: np.ndarray, goc_do: float, gia_tri_nen: float = 255.0) -> np.ndarray:
    """Xoay ảnh 2D hoặc 3D theo góc độ bằng nội suy song tuyến (bilinear) thuần NumPy."""
    arr = np.asarray(anh, dtype=np.float32)
    if abs(float(goc_do)) < 1e-4:
        return arr.copy()
    h, w = arr.shape[:2]
    rad = math.radians(float(goc_do))
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    dy = yy - cy
    dx = xx - cx
    src_x = cos_a * dx + sin_a * dy + cx
    src_y = -sin_a * dx + cos_a * dy + cy

    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = src_x - x0
    wy = src_y - y0

    valid = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y1, 0, h - 1)

    if arr.ndim == 2:
        val = (
            arr[y0c, x0c] * (1.0 - wx) * (1.0 - wy)
            + arr[y0c, x1c] * wx * (1.0 - wy)
            + arr[y1c, x0c] * (1.0 - wx) * wy
            + arr[y1c, x1c] * wx * wy
        )
        out = np.full((h, w), float(gia_tri_nen), dtype=np.float32)
        out[valid] = val[valid]
        return out

    out3 = np.full(arr.shape, float(gia_tri_nen), dtype=np.float32)
    wx3 = wx[..., None]
    wy3 = wy[..., None]
    val3 = (
        arr[y0c, x0c] * (1.0 - wx3) * (1.0 - wy3)
        + arr[y0c, x1c] * wx3 * (1.0 - wy3)
        + arr[y1c, x0c] * (1.0 - wx3) * wy3
        + arr[y1c, x1c] * wx3 * wy3
    )
    out3[valid] = val3[valid]
    return out3


def uoc_luong_goc_nghieng_va_xoay_thang(
    anh: np.ndarray,
    goc_toi_da: float = 12.0,
    buoc: float = 0.5,
) -> Tuple[np.ndarray, float]:
    """Ước lượng góc nghiêng trang scan bằng cực đại phương sai chiếu ngang và xoay thẳng ảnh."""
    gray = chuyen_anh_xam(anh)
    mask, _ = nhi_phan_otsu(gray, nen_sang=True)
    # Giảm độ phân giải nếu ảnh lớn để quét góc nhanh dưới 30ms trên CPU
    scale = max(1, int(max(mask.shape) // 240))
    small = mask[::scale, ::scale].astype(np.float32)

    best_angle = 0.0
    best_score = -1.0
    n_steps = int(round((2.0 * abs(goc_toi_da)) / max(0.1, float(buoc)))) + 1
    angles = np.linspace(-abs(goc_toi_da), abs(goc_toi_da), n_steps)
    for ang in angles:
        rot = xoay_anh_song_tuyen(small, float(ang), gia_tri_nen=0.0)
        row_proj = np.sum(rot > 0.5, axis=1, dtype=np.float64)
        score = float(np.var(row_proj))
        if score > best_score:
            best_score = score
            best_angle = float(ang)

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
        if np.any(m_blue):
            _, sig_boxes = tim_thanh_phan_lien_thong_bfs(
                gian_no_nhi_phan(m_blue, 3, 5),
                ket_noi=8,
                dien_tich_toi_thieu=max(16, dien_tich_toi_thieu),
                nhan_mac_dinh="blue_signature",
            )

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
