"""Mạng Nơ-ron Tích Chập thuần NumPy có lan truyền ngược giải tích (`MangCNN`) & ONNX Vision Runtime.

Thiết kế minh bạch hai tầng:
1. Tầng Học thuật & Zero-Dependency (`Conv2D`, `BatchNorm2D`, `ReLU`, `MaxPool2D`, `GlobalAvgPool2D`,
   `LopTuyenTinh`, `MangCNN`): Cài đặt lan truyền xuôi & ngược giải tích chuẩn bằng `im2col`/`col2im`
   và bộ tối ưu Adam thực sự trên NumPy (lưu/tải trọng số bằng `.npz` an toàn, không dùng pickle).
2. Tầng Sản xuất Zero-GPU (`TrinhChayONNXThiGiac`): Chạy suy luận mô hình CNN/MobileNet/ConvNeXt/YOLO
   chuẩn `.onnx` qua `onnxruntime` (CPU/CUDA/OpenVINO/CoreML) cho triển khai thực tế tốc độ cao.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


def _im2col(x: np.ndarray, kh: int, kw: int, stride: int, padding: int) -> Tuple[np.ndarray, int, int]:
    """Chuyển tensor `(N, C, H, W)` thành ma trận cột `(N * H_out * W_out, C * kh * kw)` cho GEMM."""
    n, c, h, w = x.shape
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w + 2 * padding - kw) // stride + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError(f"Kích thước đầu vào {(h, w)} không đủ cho kernel {(kh, kw)} với padding={padding}, stride={stride}")
    x_pad = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant") if padding > 0 else x
    # Tạo view cửa sổ trượt không sao chép thừa bộ nhớ
    win = np.lib.stride_tricks.sliding_window_view(x_pad, (kh, kw), axis=(2, 3))
    win = win[:, :, ::stride, ::stride, :, :]  # (N, C, H_out, W_out, kh, kw)
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * h_out * w_out, c * kh * kw)
    return cols, h_out, w_out


def _col2im(
    dcols: np.ndarray,
    x_shape: Tuple[int, int, int, int],
    kh: int,
    kw: int,
    stride: int,
    padding: int,
    h_out: int,
    w_out: int,
) -> np.ndarray:
    """Biến đổi ngược gradient ma trận cột về tensor `(N, C, H, W)` chính xác tuyệt đối."""
    n, c, h, w = x_shape
    h_pad = h + 2 * padding
    w_pad = w + 2 * padding
    dx_pad = np.zeros((n, c, h_pad, w_pad), dtype=dcols.dtype)
    dcols_6d = dcols.reshape(n, h_out, w_out, c, kh, kw).transpose(0, 3, 4, 5, 1, 2)  # (N, C, kh, kw, H_out, W_out)
    for i in range(kh):
        i_max = i + stride * h_out
        for j in range(kw):
            j_max = j + stride * w_out
            dx_pad[:, :, i:i_max:stride, j:j_max:stride] += dcols_6d[:, :, i, j, :, :]
    if padding > 0:
        return dx_pad[:, :, padding : padding + h, padding : padding + w]
    return dx_pad


class LopCNN:
    """Lớp cơ sở cho mọi tầng trong `MangCNN`."""

    def tien(self, x: np.ndarray, huan_luyen: bool = True) -> np.ndarray:
        raise NotImplementedError

    def lui(self, dout: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def tham_so_va_grad(self) -> List[Tuple[str, np.ndarray, np.ndarray]]:
        return []

    def lay_trang_thai(self) -> Dict[str, np.ndarray]:
        return {}

    def nap_trang_thai(self, state: Dict[str, np.ndarray]) -> None:
        return None


class Conv2D(LopCNN):
    """Tầng tích chập 2D thực sự `(N, C_in, H, W) -> (N, C_out, H_out, W_out)` có backprop giải tích."""

    def __init__(
        self,
        so_kenh_vao: int,
        so_kenh_ra: int,
        kich_thuoc_kernel: int = 3,
        stride: int = 1,
        padding: int = 1,
        seed: int = 42,
    ) -> None:
        self.c_in = int(so_kenh_vao)
        self.c_out = int(so_kenh_ra)
        self.k = int(kich_thuoc_kernel)
        self.stride = int(stride)
        self.padding = int(padding)
        rng = np.random.default_rng(int(seed))
        fan_in = self.c_in * self.k * self.k
        scale = float(np.sqrt(2.0 / max(fan_in, 1)))
        self.W = (rng.standard_normal((self.c_out, self.c_in, self.k, self.k)) * scale).astype(np.float64)
        self.b = np.zeros((self.c_out,), dtype=np.float64)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cache: Optional[Tuple[Tuple[int, int, int, int], np.ndarray, int, int]] = None

    def tien(self, x: np.ndarray, huan_luyen: bool = True) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        n = x64.shape[0]
        cols, h_out, w_out = _im2col(x64, self.k, self.k, self.stride, self.padding)
        w_col = self.W.reshape(self.c_out, -1)
        out = cols @ w_col.T + self.b  # (N*H_out*W_out, C_out)
        out = out.reshape(n, h_out, w_out, self.c_out).transpose(0, 3, 1, 2)
        if huan_luyen:
            self._cache = (x64.shape, cols, h_out, w_out)
        return out

    def lui(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_shape, cols, h_out, w_out = self._cache
        dout_2d = np.asarray(dout, dtype=np.float64).transpose(0, 2, 3, 1).reshape(-1, self.c_out)
        self.db[...] = np.sum(dout_2d, axis=0)
        dW_col = dout_2d.T @ cols
        self.dW[...] = dW_col.reshape(self.W.shape)
        w_col = self.W.reshape(self.c_out, -1)
        dcols = dout_2d @ w_col
        return _col2im(dcols, x_shape, self.k, self.k, self.stride, self.padding, h_out, w_out)

    def tham_so_va_grad(self) -> List[Tuple[str, np.ndarray, np.ndarray]]:
        return [("W", self.W, self.dW), ("b", self.b, self.db)]

    def lay_trang_thai(self) -> Dict[str, np.ndarray]:
        return {"W": self.W.copy(), "b": self.b.copy()}

    def nap_trang_thai(self, state: Dict[str, np.ndarray]) -> None:
        self.W[...] = state["W"]
        self.b[...] = state["b"]


class BatchNorm2D(LopCNN):
    """Chuẩn hóa theo lô 2D (`(N, C, H, W)`) với thống kê chạy (running mean/var) và backprop giải tích."""

    def __init__(self, so_kenh: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        self.c = int(so_kenh)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.gamma = np.ones((1, self.c, 1, 1), dtype=np.float64)
        self.beta = np.zeros((1, self.c, 1, 1), dtype=np.float64)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta = np.zeros_like(self.beta)
        self.running_mean = np.zeros((1, self.c, 1, 1), dtype=np.float64)
        self.running_var = np.ones((1, self.c, 1, 1), dtype=np.float64)
        self._cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = None

    def tien(self, x: np.ndarray, huan_luyen: bool = True) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        if huan_luyen:
            mean = np.mean(x64, axis=(0, 2, 3), keepdims=True)
            var = np.var(x64, axis=(0, 2, 3), keepdims=True)
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = (x64 - mean) * inv_std
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * var
            m = int(x64.shape[0] * x64.shape[2] * x64.shape[3])
            self._cache = (x_hat, inv_std, x64 - mean, m)
            return self.gamma * x_hat + self.beta
        inv_std = 1.0 / np.sqrt(self.running_var + self.eps)
        x_hat = (x64 - self.running_mean) * inv_std
        return self.gamma * x_hat + self.beta

    def lui(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_hat, inv_std, _xc, m = self._cache
        d64 = np.asarray(dout, dtype=np.float64)
        self.dbeta[...] = np.sum(d64, axis=(0, 2, 3), keepdims=True)
        self.dgamma[...] = np.sum(d64 * x_hat, axis=(0, 2, 3), keepdims=True)
        dx_hat = d64 * self.gamma
        sum_dx = np.sum(dx_hat, axis=(0, 2, 3), keepdims=True)
        sum_dx_xhat = np.sum(dx_hat * x_hat, axis=(0, 2, 3), keepdims=True)
        return (inv_std / float(m)) * (float(m) * dx_hat - sum_dx - x_hat * sum_dx_xhat)

    def tham_so_va_grad(self) -> List[Tuple[str, np.ndarray, np.ndarray]]:
        return [("gamma", self.gamma, self.dgamma), ("beta", self.beta, self.dbeta)]

    def lay_trang_thai(self) -> Dict[str, np.ndarray]:
        return {
            "gamma": self.gamma.copy(),
            "beta": self.beta.copy(),
            "running_mean": self.running_mean.copy(),
            "running_var": self.running_var.copy(),
        }

    def nap_trang_thai(self, state: Dict[str, np.ndarray]) -> None:
        self.gamma[...] = state["gamma"]
        self.beta[...] = state["beta"]
        self.running_mean[...] = state["running_mean"]
        self.running_var[...] = state["running_var"]


class ReLU(LopCNN):
    """Hàm kích hoạt ReLU giải tích."""

    def __init__(self) -> None:
        self._mask: Optional[np.ndarray] = None

    def tien(self, x: np.ndarray, huan_luyen: bool = True) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        if huan_luyen:
            self._mask = x64 > 0.0
        return np.maximum(0.0, x64)

    def lui(self, dout: np.ndarray) -> np.ndarray:
        assert self._mask is not None
        return np.asarray(dout, dtype=np.float64) * self._mask


class MaxPool2D(LopCNN):
    """Tầng gộp cực đại 2D `(N, C, H, W) -> (N, C, H_out, W_out)` có lan truyền ngược chính xác."""

    def __init__(self, kich_thuoc: int = 2, stride: int = 2) -> None:
        self.k = int(kich_thuoc)
        self.stride = int(stride)
        self._cache: Optional[Tuple[Tuple[int, int, int, int], np.ndarray, int, int]] = None

    def tien(self, x: np.ndarray, huan_luyen: bool = True) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        n, c, h, w = x64.shape
        h_out = (h - self.k) // self.stride + 1
        w_out = (w - self.k) // self.stride + 1
        win = np.lib.stride_tricks.sliding_window_view(x64, (self.k, self.k), axis=(2, 3))
        win = win[:, :, :: self.stride, :: self.stride, :, :]  # (N, C, H_out, W_out, k, k)
        flat_win = win.reshape(n, c, h_out, w_out, self.k * self.k)
        argmax = np.argmax(flat_win, axis=-1)
        out = np.max(flat_win, axis=-1)
        if huan_luyen:
            self._cache = (x64.shape, argmax, h_out, w_out)
        return out

    def lui(self, dout: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        (n, c, h, w), argmax, h_out, w_out = self._cache
        dx = np.zeros((n, c, h, w), dtype=np.float64)
        d64 = np.asarray(dout, dtype=np.float64)
        n_idx = np.arange(n)[:, None, None, None]
        c_idx = np.arange(c)[None, :, None, None]
        ho_idx = np.arange(h_out)[None, None, :, None]
        wo_idx = np.arange(w_out)[None, None, None, :]
        ky = argmax // self.k
        kx = argmax % self.k
        y_pos = ho_idx * self.stride + ky
        x_pos = wo_idx * self.stride + kx
        np.add.at(dx, (n_idx, c_idx, y_pos, x_pos), d64)
        return dx


class GlobalAvgPool2D(LopCNN):
    """Tầng gộp trung bình toàn cục `(N, C, H, W) -> (N, C)` giúp mô hình CNN nhẹ và chống overfitting."""

    def __init__(self) -> None:
        self._hw: Tuple[int, int] = (1, 1)

    def tien(self, x: np.ndarray, huan_luyen: bool = True) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        if huan_luyen:
            self._hw = (int(x64.shape[2]), int(x64.shape[3]))
        return np.mean(x64, axis=(2, 3))

    def lui(self, dout: np.ndarray) -> np.ndarray:
        h, w = self._hw
        scale = 1.0 / float(h * w)
        return np.broadcast_to(
            np.asarray(dout, dtype=np.float64)[:, :, None, None] * scale,
            (dout.shape[0], dout.shape[1], h, w),
        ).copy()


class LopTuyenTinh(LopCNN):
    """Tầng kết nối đầy đủ (Dense / Linear) `(N, in_f) -> (N, out_f)`."""

    def __init__(self, so_chieu_vao: int, so_chieu_ra: int, seed: int = 42) -> None:
        rng = np.random.default_rng(int(seed))
        scale = float(np.sqrt(2.0 / max(int(so_chieu_vao), 1)))
        self.W = (rng.standard_normal((int(so_chieu_vao), int(so_chieu_ra))) * scale).astype(np.float64)
        self.b = np.zeros((int(so_chieu_ra),), dtype=np.float64)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x: Optional[np.ndarray] = None

    def tien(self, x: np.ndarray, huan_luyen: bool = True) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        if x64.ndim > 2:
            x64 = x64.reshape(x64.shape[0], -1)
        if huan_luyen:
            self._x = x64
        return x64 @ self.W + self.b

    def lui(self, dout: np.ndarray) -> np.ndarray:
        assert self._x is not None
        d64 = np.asarray(dout, dtype=np.float64)
        self.dW[...] = self._x.T @ d64
        self.db[...] = np.sum(d64, axis=0)
        return d64 @ self.W.T

    def tham_so_va_grad(self) -> List[Tuple[str, np.ndarray, np.ndarray]]:
        return [("W", self.W, self.dW), ("b", self.b, self.db)]

    def lay_trang_thai(self) -> Dict[str, np.ndarray]:
        return {"W": self.W.copy(), "b": self.b.copy()}

    def nap_trang_thai(self, state: Dict[str, np.ndarray]) -> None:
        self.W[...] = state["W"]
        self.b[...] = state["b"]


class MangCNN:
    """Mạng Nơ-ron Tích Chập (`VietnameseCNN`) hoàn chỉnh thuần NumPy với Adam & lưu `.npz` an toàn.

    Kiến trúc mặc định:
    `Conv2D -> BatchNorm2D -> ReLU -> MaxPool2D -> Conv2D -> BatchNorm2D -> ReLU -> GlobalAvgPool2D -> Linear`.
    """

    def __init__(
        self,
        so_kenh_vao: int = 1,
        so_lop: int = 2,
        so_kenh_an: Tuple[int, int] = (8, 16),
        seed: int = 42,
    ) -> None:
        self.so_kenh_vao = int(so_kenh_vao)
        self.so_lop = int(so_lop)
        self.so_kenh_an = (int(so_kenh_an[0]), int(so_kenh_an[1]))
        self.seed = int(seed)
        c1, c2 = self.so_kenh_an
        self.cac_lop: List[LopCNN] = [
            Conv2D(self.so_kenh_vao, c1, kich_thuoc_kernel=3, stride=1, padding=1, seed=seed),
            BatchNorm2D(c1),
            ReLU(),
            MaxPool2D(kich_thuoc=2, stride=2),
            Conv2D(c1, c2, kich_thuoc_kernel=3, stride=1, padding=1, seed=seed + 1),
            BatchNorm2D(c2),
            ReLU(),
            GlobalAvgPool2D(),
            LopTuyenTinh(c2, self.so_lop, seed=seed + 2),
        ]
        self._adam_m: Dict[str, np.ndarray] = {}
        self._adam_v: Dict[str, np.ndarray] = {}
        self._adam_t: int = 0

    def _chuan_hoa_dau_vao(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 3:
            # (N, H, W) -> (N, 1, H, W)
            arr = arr[:, None, :, :]
        elif arr.ndim == 4 and arr.shape[1] != self.so_kenh_vao and arr.shape[-1] == self.so_kenh_vao:
            # (N, H, W, C) -> (N, C, H, W)
            arr = arr.transpose(0, 3, 1, 2)
        if arr.ndim != 4 or arr.shape[1] != self.so_kenh_vao:
            raise ValueError(f"Đầu vào MangCNN phải có dạng (N, {self.so_kenh_vao}, H, W), nhận {arr.shape}")
        return arr

    def tien(self, X: np.ndarray, huan_luyen: bool = False) -> np.ndarray:
        out = self._chuan_hoa_dau_vao(X)
        for layer in self.cac_lop:
            out = layer.tien(out, huan_luyen=huan_luyen)
        return out

    @staticmethod
    def _softmax_cross_entropy(logits: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray]:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        n = logits.shape[0]
        y_int = np.asarray(y, dtype=np.int64).ravel()
        loss = float(-np.mean(np.log(np.clip(probs[np.arange(n), y_int], 1e-12, 1.0))))
        dlogits = probs.copy()
        dlogits[np.arange(n), y_int] -= 1.0
        dlogits /= float(n)
        return loss, dlogits

    def _buoc_adam(self, lr: float, weight_decay: float = 1e-4) -> None:
        self._adam_t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        b1_corr = 1.0 - (beta1 ** self._adam_t)
        b2_corr = 1.0 - (beta2 ** self._adam_t)
        for li, layer in enumerate(self.cac_lop):
            for name, param, grad in layer.tham_so_va_grad():
                key = f"{li}_{name}"
                g = grad + (weight_decay * param if name == "W" else 0.0)
                if key not in self._adam_m:
                    self._adam_m[key] = np.zeros_like(param)
                    self._adam_v[key] = np.zeros_like(param)
                self._adam_m[key] = beta1 * self._adam_m[key] + (1.0 - beta1) * g
                self._adam_v[key] = beta2 * self._adam_v[key] + (1.0 - beta2) * (g * g)
                m_hat = self._adam_m[key] / b1_corr
                v_hat = self._adam_v[key] / b2_corr
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def huan_luyen(
        self,
        X: np.ndarray,
        y: np.ndarray,
        so_epoch: int = 15,
        batch_size: int = 16,
        lr: float = 5e-3,
        weight_decay: float = 1e-4,
    ) -> Dict[str, Any]:
        """Huấn luyện mạng CNN bằng mini-batch Adam và trả về lịch sử loss/accuracy thực tế."""
        x_data = self._chuan_hoa_dau_vao(X)
        y_data = np.asarray(y, dtype=np.int64).ravel()
        n = x_data.shape[0]
        if n != y_data.shape[0]:
            raise ValueError(f"Số mẫu X ({n}) và nhãn y ({y_data.shape[0]}) không khớp.")
        rng = np.random.default_rng(self.seed)
        losses: List[float] = []
        accs: List[float] = []

        for _ in range(max(1, int(so_epoch))):
            perm = rng.permutation(n)
            ep_loss = 0.0
            ep_correct = 0
            for start in range(0, n, max(1, int(batch_size))):
                idx = perm[start : start + batch_size]
                xb = x_data[idx]
                yb = y_data[idx]
                logits = self.tien(xb, huan_luyen=True)
                loss, dlogits = self._softmax_cross_entropy(logits, yb)
                dout = dlogits
                for layer in reversed(self.cac_lop):
                    dout = layer.lui(dout)
                self._buoc_adam(lr=lr, weight_decay=weight_decay)
                ep_loss += loss * len(idx)
                ep_correct += int(np.sum(np.argmax(logits, axis=1) == yb))
            losses.append(round(ep_loss / float(n), 5))
            accs.append(round(ep_correct / float(n), 4))

        return {
            "so_epoch": len(losses),
            "loss_lich_su": losses,
            "do_chinh_xac_lich_su": accs,
            "loss_dau": losses[0],
            "loss_cuoi": losses[-1],
            "do_chinh_xac_cuoi": accs[-1],
        }

    def du_doan_xac_suat(self, X: np.ndarray) -> np.ndarray:
        logits = self.tien(X, huan_luyen=False)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(shifted)
        return (exp_l / np.sum(exp_l, axis=1, keepdims=True)).astype(np.float32)

    def du_doan(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.du_doan_xac_suat(X), axis=1).astype(np.int64)

    def luu_trong_so(self, duong_dan: Union[str, Path]) -> str:
        """Lưu toàn bộ trọng số mô hình CNN sang tệp `.npz` an toàn (zero-pickle)."""
        path = Path(duong_dan)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "meta_config": np.array([self.so_kenh_vao, self.so_lop, self.so_kenh_an[0], self.so_kenh_an[1]], dtype=np.int64)
        }
        for li, layer in enumerate(self.cac_lop):
            for k, arr in layer.lay_trang_thai().items():
                payload[f"l{li}_{k}"] = arr
        np.savez_compressed(str(path), **payload)
        return str(path)

    @classmethod
    def tai_trong_so(cls, duong_dan: Union[str, Path]) -> "MangCNN":
        """Nạp lại mô hình `MangCNN` từ tệp `.npz` an toàn (`allow_pickle=False`)."""
        with np.load(str(duong_dan), allow_pickle=False) as data:
            cfg = data["meta_config"]
            model = cls(
                so_kenh_vao=int(cfg[0]),
                so_lop=int(cfg[1]),
                so_kenh_an=(int(cfg[2]), int(cfg[3])),
            )
            for li, layer in enumerate(model.cac_lop):
                prefix = f"l{li}_"
                st = {k[len(prefix) :]: data[k] for k in data.files if k.startswith(prefix)}
                if st:
                    layer.nap_trang_thai(st)
            return model


class TrinhChayONNXThiGiac:
    """Trình chạy suy luận ONNX Runtime Zero-GPU cho các mô hình Vision sản xuất (MobileNet, ConvNeXt, YOLO, YuNet, SCRFD)."""

    def __init__(
        self,
        duong_dan_onnx: Union[str, Path],
        nha_cung_cap: Optional[Sequence[str]] = None,
    ) -> None:
        self.duong_dan = Path(duong_dan_onnx)
        if not self.duong_dan.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp mô hình ONNX Vision: {self.duong_dan}")
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Cần cài đặt `onnxruntime` cho Vision ONNX sản xuất: pip install 'vietnamese-ai[vision-onnx]'"
            ) from exc

        avail = list(ort.get_available_providers())
        if nha_cung_cap:
            providers = [p for p in nha_cung_cap if p in avail] or ["CPUExecutionProvider"]
        else:
            preferred = [
                "CUDAExecutionProvider",
                "OpenVINOExecutionProvider",
                "CoreMLExecutionProvider",
                "DmlExecutionProvider",
                "CPUExecutionProvider",
            ]
            providers = [p for p in preferred if p in avail] or ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(self.duong_dan), sess_options=sess_opts, providers=providers)
        self.active_providers = list(self._session.get_providers())
        self.ten_dau_vao = [inp.name for inp in self._session.get_inputs()]
        self.hinh_dang_dau_vao = [inp.shape for inp in self._session.get_inputs()]
        self.ten_dau_ra = [out.name for out in self._session.get_outputs()]

    def suy_luan(self, feeds: Union[np.ndarray, Dict[str, np.ndarray]]) -> List[np.ndarray]:
        """Thực thi suy luận trực tiếp trên ONNX Runtime."""
        if isinstance(feeds, dict):
            feed_dict = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in feeds.items()}
        else:
            feed_dict = {self.ten_dau_vao[0]: np.ascontiguousarray(feeds, dtype=np.float32)}
        raw_outs = self._session.run(self.ten_dau_ra, feed_dict)
        return [np.asarray(o, dtype=np.float32) for o in raw_outs]

    def thong_tin(self) -> Dict[str, Any]:
        return {
            "duong_dan": str(self.duong_dan),
            "providers": self.active_providers,
            "inputs": self.ten_dau_vao,
            "input_shapes": [list(s) for s in self.hinh_dang_dau_vao],
            "outputs": self.ten_dau_ra,
        }


VietnameseCNN = MangCNN
ONNXVisionRuntime = TrinhChayONNXThiGiac

__all__ = [
    "LopCNN",
    "Conv2D",
    "BatchNorm2D",
    "ReLU",
    "MaxPool2D",
    "GlobalAvgPool2D",
    "LopTuyenTinh",
    "MangCNN",
    "VietnameseCNN",
    "TrinhChayONNXThiGiac",
    "ONNXVisionRuntime",
]
