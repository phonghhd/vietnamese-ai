"""KhoDaPhuongThucVAIDB (MultimodalVAIDBStore) — Kho Tri Thức Đa Phương Thức Bền Vững Trên `.vaidb`.

Nâng cấp trực tiếp từ `MultimodalStore` dạng bộ nhớ tạm sang lưu trữ bền vững một tệp `.vaidb`:
- Kế thừa trọn vẹn bảo mật lõi của `KhoTriThucVAIDB`: **AES-256-GCM encryption-at-rest**,
  **cô lập đa khách thuê theo hàng (row-level tenant isolation)**, **khóa đa tiến trình POSIX `flock`**
  và **chỉ mục toàn văn tiếng Việt FTS5 BM25 (có dấu & không dấu)**.
- Tự động trích xuất đặc trưng thị giác 512 chiều thuần NumPy (RGB histogram, 4x4 Spatial Pyramid,
  HOG-lite Sobel gradient, Perceptual aHash/dHash, Radial Profile — hoặc CLIP 512 chiều khi bật).
- Tự động phân tích bố cục tài liệu BFS (`red_stamps`, `blue_signatures`, `table_regions`, `text_lines`),
  OCR tiếng Việt và tùy chọn che mờ PII hình ảnh theo **Nghị định 13/2023/NĐ-CP** (`ChePIIHinhAnh`).
- Hỗ trợ 3 chế độ tìm kiếm thật: Ảnh → Ảnh (`tim_kiem_theo_anh`), Văn bản → Ảnh (`tim_kiem_theo_van_ban`),
  và Lai Đa Phương Thức RRF (`tim_kiem_da_phuong_thuc`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from vietnamese_ai.rag.multimodal.image_embedder import ImageEmbedder
from vietnamese_ai.rag.vaidb_store import KhoTriThucVAIDB
from vietnamese_ai.vision.detectors import ChePIIHinhAnh, resize_letterbox
from vietnamese_ai.vision.image_ops import tim_bo_cuc_tai_lieu_bfs
from vietnamese_ai.vision.ocr import TrichXuatVanBanAnh


def _anh_sang_mang_rgb(anh: Union[str, Path, np.ndarray, Any], bat_cdr: bool = True) -> np.ndarray:
    """Chuyển đường dẫn file, đối tượng PIL hoặc mảng NumPy sang mảng RGB `uint8` an toàn CDR."""
    if isinstance(anh, np.ndarray):
        arr = np.asarray(anh)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            max_v = float(np.max(arr)) if arr.size > 0 else 0.0
            scaled = arr * 255.0 if max_v <= 1.0 and np.issubdtype(arr.dtype, np.floating) else arr
            arr = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
        return arr

    if bat_cdr:
        from vietnamese_ai.security.data_defense import KhienBaoVeHinhAnh

        khien = KhienBaoVeHinhAnh()
        if isinstance(anh, (str, Path)):
            p = Path(anh)
            if not p.is_file():
                raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {p}")
            bc_pre = khien.quet_anh(str(p), chan_khi_nguy_hiem=False)
            for de_doa in bc_pre.get("moi_de_doa", []):
                if any(
                    tk in de_doa
                    for tk in ("Decompression Bomb", "ZIP/JAR", "ELF", "PE/EXE", "Shell script", "JavaScript", "XXE", "Pickle")
                ):
                    raise ValueError(f"Bảo mật chặn tệp ảnh nguy hiểm: {de_doa}")
        arr_cdr, _ = khien.khu_doc_anh_cdr(anh)
        return _anh_sang_mang_rgb(arr_cdr, bat_cdr=False)

    if isinstance(anh, (str, Path)):
        from PIL import Image  # type: ignore

        with Image.open(str(anh)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    if hasattr(anh, "convert"):
        return np.asarray(anh.convert("RGB"), dtype=np.uint8)

    raise ValueError(f"Định dạng đầu vào ảnh không được hỗ trợ: {type(anh).__name__}")


def nhung_mang_anh_512(anh_rgb: np.ndarray, dim: int = 512) -> np.ndarray:
    """Trích xuất vector đặc trưng thị giác 512 chiều chuẩn hóa L2 hoàn toàn thuần NumPy (không cần Pillow)."""
    rgb = _anh_sang_mang_rgb(anh_rgb, bat_cdr=False)
    resized, _ = resize_letterbox(rgb, kich_thuoc_dich=(64, 64), gia_tri_dem=255.0)
    arr = np.clip(resized.astype(np.float64) / 255.0, 0.0, 1.0)

    # 1. RGB Histograms: 3 kênh x 32 bins = 96 chiều
    hist_feats = [
        np.histogram(arr[:, :, c], bins=32, range=(0.0, 1.0))[0].astype(np.float64) / (64.0 * 64.0)
        for c in range(3)
    ]
    f_hist = np.concatenate(hist_feats)

    # 2. Spatial Pyramid 4x4: mean & std mỗi ô = 96 chiều
    spatial_feats: List[np.ndarray] = []
    for r in range(4):
        for c in range(4):
            patch = arr[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16, :]
            spatial_feats.append(np.mean(patch, axis=(0, 1)))
            spatial_feats.append(np.std(patch, axis=(0, 1)))
    f_spatial = np.concatenate(spatial_feats)

    # 3. HOG-lite Sobel gradient (4x4 cells x 8 bins = 128 chiều)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    ori = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi)

    hog_feats: List[np.ndarray] = []
    for r in range(4):
        for c in range(4):
            m_patch = mag[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16].ravel()
            o_patch = ori[r * 16 : (r + 1) * 16, c * 16 : (c + 1) * 16].ravel()
            hist_hog, _ = np.histogram(o_patch, bins=8, range=(0.0, 1.0), weights=m_patch)
            hog_feats.append(hist_hog / (float(np.linalg.norm(hist_hog)) + 1e-6))
    f_hog = np.concatenate(hog_feats)

    # 4. Perceptual aHash (64) + dHash (64) = 128 chiều
    small8 = gray.reshape(8, 8, 8, 8).mean(axis=(1, 3))
    ahash = (small8 > float(np.mean(small8))).astype(np.float64).ravel() * 2.0 - 1.0
    dhash = (np.roll(small8, -1, axis=1) > small8).astype(np.float64).ravel() * 2.0 - 1.0
    f_hash = np.concatenate([ahash, dhash]) * 0.25

    # 5. Radial intensity & edge profile = 64 chiều
    yy, xx = np.mgrid[0:64, 0:64]
    rad = np.hypot(yy - 31.5, xx - 31.5)
    rad_norm = rad / (float(np.max(rad)) + 1e-6)
    rad_hist, _ = np.histogram(rad_norm.ravel(), bins=32, range=(0.0, 1.0), weights=gray.ravel())
    rad_edge, _ = np.histogram(rad_norm.ravel(), bins=32, range=(0.0, 1.0), weights=mag.ravel())
    f_rad = np.concatenate(
        [
            rad_hist / (float(np.linalg.norm(rad_hist)) + 1e-6),
            rad_edge / (float(np.linalg.norm(rad_edge)) + 1e-6),
        ]
    )

    vec = np.concatenate([f_hist, f_spatial, f_hog, f_hash, f_rad])
    if vec.shape[0] < dim:
        vec = np.pad(vec, (0, dim - vec.shape[0]))
    else:
        vec = vec[:dim]
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec.astype(np.float32)


class KhoDaPhuongThucVAIDB:
    """Kho tri thức đa phương thức bền vững (`.vaidb`) hỗ trợ Ảnh + Văn bản + Bố cục BFS + NĐ 13."""

    KICH_THUOC_VECTOR = 512

    def __init__(
        self,
        duong_dan: Union[str, Path] = "vietnamese_ai_multimodal.vaidb",
        *,
        tenant_id: str = "global",
        encryption_key: Optional[Union[str, bytes]] = None,
        dung_clip: bool = False,
        bat_bao_ve_anh: bool = True,
    ) -> None:
        self.duong_dan = Path(str(duong_dan)) if str(duong_dan) != ":memory:" else Path(":memory:")
        self.tenant_id = str(tenant_id or "global").strip() or "global"
        self.bat_bao_ve_anh = bool(bat_bao_ve_anh)
        self.store = KhoTriThucVAIDB(
            duong_dan=duong_dan,
            kich_thuoc=self.KICH_THUOC_VECTOR,
            khoang_cach="cosine",
            tenant_id=self.tenant_id,
            encryption_key=encryption_key,
        )
        self.image_embedder = ImageEmbedder(dung_clip=dung_clip)
        self.ocr = TrichXuatVanBanAnh(bat_bao_ve_anh=self.bat_bao_ve_anh)
        self.pii_shield = ChePIIHinhAnh()

    def __enter__(self) -> "KhoDaPhuongThucVAIDB":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.dong()

    def _nhung_anh(self, anh: Union[str, Path, np.ndarray, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Trả về `(mang_rgb_uint8, vector_512_float32)`."""
        if isinstance(anh, (str, Path)):
            rgb = _anh_sang_mang_rgb(anh, bat_cdr=self.bat_bao_ve_anh)
            if self.image_embedder.dung_clip:
                vec = np.asarray(self.image_embedder.nhung_hinh_anh(str(anh))[0], dtype=np.float32)
                if vec.shape[0] != self.KICH_THUOC_VECTOR:
                    vec = nhung_mang_anh_512(rgb, dim=self.KICH_THUOC_VECTOR)
                return rgb, vec
            return rgb, nhung_mang_anh_512(rgb, dim=self.KICH_THUOC_VECTOR)

        rgb = _anh_sang_mang_rgb(anh, bat_cdr=self.bat_bao_ve_anh)
        return rgb, nhung_mang_anh_512(rgb, dim=self.KICH_THUOC_VECTOR)

    def nap_hinh_anh(
        self,
        ma_anh: str,
        anh: Union[str, Path, np.ndarray, Any],
        *,
        mo_ta: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        tu_dong_ocr: bool = True,
        tu_dong_bo_cuc: bool = True,
        che_pii_anh: bool = False,
    ) -> Dict[str, Any]:
        """Lập chỉ mục bền vững một hình ảnh (vector 512D + văn bản OCR + thẻ bố cục BFS) vào `.vaidb`."""
        rgb, vec = self._nhung_anh(anh)
        bao_cao_pii: Optional[Dict[str, Any]] = None
        if che_pii_anh:
            rgb, bao_cao_pii = self.pii_shield.che_anh(rgb)
            vec = nhung_mang_anh_512(rgb, dim=self.KICH_THUOC_VECTOR)

        bo_cuc_tom_tat: Dict[str, Any] = {}
        the_cau_truc: List[str] = []
        if tu_dong_bo_cuc:
            layout = tim_bo_cuc_tai_lieu_bfs(rgb)
            bo_cuc_tom_tat = {
                "so_dong_van_ban": len(layout["text_lines"]),
                "so_bang": len(layout["table_regions"]),
                "so_dau_do": len(layout["red_stamps"]),
                "so_chu_ky_xanh": len(layout["blue_signatures"]),
                "so_vung_tong": int(layout["so_vung_tong"]),
            }
            if bo_cuc_tom_tat["so_dau_do"] > 0:
                the_cau_truc.append("con dấu đỏ đóng dấu hành chính")
            if bo_cuc_tom_tat["so_chu_ky_xanh"] > 0:
                the_cau_truc.append("chữ ký mực xanh xác nhận")
            if bo_cuc_tom_tat["so_bang"] > 0:
                the_cau_truc.append("bảng biểu dữ liệu")
            if bo_cuc_tom_tat["so_dong_van_ban"] > 0:
                the_cau_truc.append("văn bản tài liệu")

        van_ban_ocr = ""
        if tu_dong_ocr:
            try:
                ocr_target = anh if isinstance(anh, (str, Path)) and not che_pii_anh else rgb
                kq_ocr = self.ocr.doc_van_ban(ocr_target)
                txt = str(kq_ocr.get("van_ban") or "").strip()
                if txt and not txt.startswith("Tài liệu gồm "):
                    van_ban_ocr = txt
            except Exception:
                van_ban_ocr = ""

        phan_noi_dung = [p for p in [mo_ta.strip(), van_ban_ocr, " | ".join(the_cau_truc)] if p]
        noi_dung_chi_muc = "\n".join(phan_noi_dung) if phan_noi_dung else f"Hình ảnh {ma_anh}"
        sha256_hex = hashlib.sha256(rgb.tobytes() + noi_dung_chi_muc.encode("utf-8")).hexdigest()

        meta_luu: Dict[str, Any] = {
            **(metadata or {}),
            "loai_phuong_thuc": "image_multimodal",
            "tai_lieu_goc": ma_anh,
            "ma_anh": ma_anh,
            "noi_dung": noi_dung_chi_muc,
            "mo_ta": mo_ta.strip(),
            "van_ban_ocr": van_ban_ocr,
            "kich_thuoc_anh": [int(rgb.shape[0]), int(rgb.shape[1])],
            "bo_cuc": bo_cuc_tom_tat,
            "da_che_pii_anh": bool(che_pii_anh),
            "sha256_anh": sha256_hex,
        }
        if bao_cao_pii is not None:
            meta_luu["bao_cao_pii_anh"] = {
                "tieu_chuan": bao_cao_pii["tieu_chuan"],
                "tong_so_vung_da_che": bao_cao_pii["tong_so_vung_da_che"],
                "chi_tiet_theo_loai": bao_cao_pii["chi_tiet_theo_loai"],
            }
        if isinstance(anh, (str, Path)):
            meta_luu["duong_dan_nguon"] = str(anh)

        self.store.chen(ma_anh, vec, meta_luu)
        self.store.ghi_nhan_tai_lieu(
            ma_tai_lieu=ma_anh,
            sha256_noi_dung=sha256_hex,
            so_chunks=1,
            duong_dan_nguon=str(anh) if isinstance(anh, (str, Path)) else None,
            kich_thuoc_bytes=int(rgb.nbytes),
            metadata={"loai": "image_multimodal", "bo_cuc": bo_cuc_tom_tat, "da_che_pii_anh": bool(che_pii_anh)},
        )
        return {
            "ma_anh": ma_anh,
            "sha256": sha256_hex,
            "kich_thuoc_anh": [int(rgb.shape[0]), int(rgb.shape[1])],
            "bo_cuc": bo_cuc_tom_tat,
            "van_ban_ocr": van_ban_ocr,
            "da_che_pii_anh": bool(che_pii_anh),
            "bao_cao_pii_anh": bao_cao_pii,
        }

    def tim_kiem_theo_anh(self, anh: Union[str, Path, np.ndarray, Any], top_k: int = 5) -> List[Dict[str, Any]]:
        """Truy xuất ảnh tương đồng thị giác (Image-to-Image) trên chỉ mục cosine `.vaidb`."""
        _, query_vec = self._nhung_anh(anh)
        hits = self.store.tim_kiem(query_vec, top_k=max(1, int(top_k)))
        out: List[Dict[str, Any]] = []
        for h in hits:
            meta = dict(h.get("metadata") or {})
            out.append(
                {
                    "ma_anh": str(h.get("ma") or meta.get("ma_anh") or ""),
                    "diem": round(float(h.get("diem", 0.0)), 4),
                    "loai_tim_kiem": "image_to_image",
                    "mo_ta": str(meta.get("mo_ta") or ""),
                    "van_ban_ocr": str(meta.get("van_ban_ocr") or ""),
                    "bo_cuc": meta.get("bo_cuc") or {},
                    "metadata": meta,
                }
            )
        return out

    def tim_kiem_theo_van_ban(self, cau_hoi: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Truy xuất ảnh bằng mô tả / từ khóa OCR / đặc trưng bố cục tiếng Việt (Text-to-Image)."""
        q = str(cau_hoi or "").strip()
        if not q:
            return []
        k = max(1, int(top_k))
        fts_hits = self.store.tim_kiem_fts(q, top_k=k * 2)

        # Nếu dùng CLIP thật, dung hợp thêm vector văn bản CLIP + FTS5
        vec_hits: List[Dict[str, Any]] = []
        if self.image_embedder.dung_clip:
            q_vec = np.asarray(self.image_embedder.nhung_van_ban([q])[0], dtype=np.float32)
            if q_vec.shape[0] == self.KICH_THUOC_VECTOR:
                vec_hits = self.store.tim_kiem(q_vec, top_k=k * 2)

        return self._dung_hop_rrf(fts_hits, vec_hits, top_k=k, w_a=0.75, w_b=0.25, loai="text_to_image")

    def tim_kiem_da_phuong_thuc(
        self,
        *,
        cau_hoi: Optional[str] = None,
        anh: Optional[Union[str, Path, np.ndarray, Any]] = None,
        top_k: int = 5,
        trong_so_anh: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """Tìm kiếm đa phương thức lai (Hybrid Multimodal RRF) kết hợp đồng thời truy vấn văn bản & hình ảnh."""
        if not cau_hoi and anh is None:
            return []
        k = max(1, int(top_k))
        if anh is not None and not cau_hoi:
            return self.tim_kiem_theo_anh(anh, top_k=k)
        if cau_hoi and anh is None:
            return self.tim_kiem_theo_van_ban(cau_hoi, top_k=k)

        _, q_vec = self._nhung_anh(anh)
        img_hits = self.store.tim_kiem(q_vec, top_k=k * 3)
        txt_hits = self.store.tim_kiem_fts(str(cau_hoi), top_k=k * 3)
        w_img = max(0.0, min(1.0, float(trong_so_anh)))
        return self._dung_hop_rrf(
            img_hits,
            txt_hits,
            top_k=k,
            w_a=w_img,
            w_b=1.0 - w_img,
            loai="hybrid_multimodal_rrf",
        )

    @staticmethod
    def _dung_hop_rrf(
        list_a: List[Dict[str, Any]],
        list_b: List[Dict[str, Any]],
        *,
        top_k: int,
        w_a: float,
        w_b: float,
        loai: str,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        scores: Dict[str, float] = {}
        metas: Dict[str, Dict[str, Any]] = {}
        for rank, item in enumerate(list_a, start=1):
            mid = str(item.get("ma") or "")
            if not mid:
                continue
            scores[mid] = scores.get(mid, 0.0) + w_a / float(rrf_k + rank)
            metas[mid] = dict(item.get("metadata") or {})
        for rank, item in enumerate(list_b, start=1):
            mid = str(item.get("ma") or "")
            if not mid:
                continue
            scores[mid] = scores.get(mid, 0.0) + w_b / float(rrf_k + rank)
            if mid not in metas:
                metas[mid] = dict(item.get("metadata") or {})

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        out: List[Dict[str, Any]] = []
        for mid, sc in ranked:
            meta = metas.get(mid, {})
            out.append(
                {
                    "ma_anh": mid,
                    "diem": round(float(sc), 6),
                    "loai_tim_kiem": loai,
                    "mo_ta": str(meta.get("mo_ta") or ""),
                    "van_ban_ocr": str(meta.get("van_ban_ocr") or ""),
                    "bo_cuc": meta.get("bo_cuc") or {},
                    "metadata": meta,
                }
            )
        return out

    def so_luong(self) -> int:
        return int(self.store.so_luong())

    def danh_sach_anh(self) -> List[Dict[str, Any]]:
        return self.store.danh_sach_tai_lieu()

    def xoa_anh(self, ma_anh: str) -> int:
        return int(self.store.xoa_tai_lieu(ma_anh))

    def thong_ke(self) -> Dict[str, Any]:
        st = self.store.thong_ke()
        st["loai_kho"] = "multimodal_vaidb"
        st["kich_thuoc_vector"] = self.KICH_THUOC_VECTOR
        return st

    def dong(self) -> None:
        self.store.dong()


MultimodalVAIDBStore = KhoDaPhuongThucVAIDB

__all__ = [
    "nhung_mang_anh_512",
    "KhoDaPhuongThucVAIDB",
    "MultimodalVAIDBStore",
]
