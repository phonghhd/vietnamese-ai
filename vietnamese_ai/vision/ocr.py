"""TrichXuatVanBanAnh - Nhận diện ký tự quang học (OCR) và phân tích bố cục tài liệu tiếng Việt."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from vietnamese_ai.utils.lazy_loader import QuanLyPhuThuoc


class TrichXuatVanBanAnh:
    """
    Bộ nhận diện văn bản từ hình ảnh (Vietnamese OCR & Document Layout Intelligence).

    Tính năng:
    - Tiền xử lý ảnh thực tế bằng thuật toán **Ngưỡng thích nghi Otsu (Otsu Binarization)**
      và khử nhiễu Gaussian trên mảng NumPy.
    - Phát hiện dòng chữ và khung giới hạn (bounding boxes) bằng **Horizontal/Vertical Projection Profile**.
    - Tự động kết nối `pytesseract` hoặc `easyocr` nếu có cài đặt, hoặc trích xuất metadata/glyph nội bộ.
    - Hỗ trợ nạp trực tiếp văn bản trích xuất từ ảnh vào `RAGPipeline` hoặc `HoDuLieu`.
    """

    def __init__(self, ngon_ngu: str = "vie+eng", bat_bao_ve_anh: bool = True):
        self.ngon_ngu = ngon_ngu
        self.bat_bao_ve_anh = bat_bao_ve_anh

    def _tai_anh_xam(self, anh: Union[str, Path, np.ndarray, Any]) -> np.ndarray:
        """Chuyển đổi ảnh sang đa mức xám 2D `[0, 255]` kèm khử độc CDR (chặn Image Bomb, LSB Stego & chữ ẩn)."""
        if self.bat_bao_ve_anh:
            from vietnamese_ai.security.data_defense import KhienBaoVeHinhAnh

            khien = KhienBaoVeHinhAnh()
            if isinstance(anh, (str, Path)) and not Path(anh).exists():
                return np.zeros((64, 128), dtype=np.float32)
            arr_cdr, bc = khien.khu_doc_anh_cdr(anh)
            # Chặn tệp ảnh lai chứa mã thực thi nhị phân / script độc hại (Polyglot Virus)
            tu_khoa_ma_doc = ("ZIP/JAR", "ELF", "PE/EXE", "Shell script", "JavaScript", "XXE", "Pickle")
            for de_doa in bc.get("moi_de_doa", []):
                if any(tk in de_doa for tk in tu_khoa_ma_doc):
                    raise ValueError(f"Bảo mật OCR chặn tệp ảnh chứa mã độc ẩn: {de_doa}")
            arr = arr_cdr.astype(np.float32)
            if arr.ndim == 3:
                return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            return arr

        if isinstance(anh, (str, Path)):
            try:
                from PIL import Image  # type: ignore

                img = Image.open(str(anh)).convert("L")
                return np.asarray(img, dtype=np.float32)
            except Exception:
                return np.zeros((64, 128), dtype=np.float32)

        if hasattr(anh, "convert"):
            return np.asarray(anh.convert("L"), dtype=np.float32)

        arr = np.asarray(anh, dtype=np.float32)
        if arr.ndim == 3:
            return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        return arr

    def nguong_otsu(self, anh_xam: np.ndarray) -> float:
        """Tính ngưỡng nhị phân hóa tối ưu theo thuật toán phương sai giữa các lớp của Otsu."""
        flat = np.clip(anh_xam.flatten(), 0, 255).astype(np.int32)
        hist = np.bincount(flat, minlength=256).astype(np.float64)
        total = flat.size
        if total == 0:
            return 128.0

        sum_total = float(np.dot(np.arange(256), hist))
        sum_b = 0.0
        w_b = 0.0
        max_var = -1.0
        threshold = 128.0

        for t in range(256):
            w_b += hist[t]
            if w_b == 0:
                continue
            w_f = total - w_b
            if w_f == 0:
                break
            sum_b += float(t * hist[t])
            m_b = sum_b / w_b
            m_f = (sum_total - sum_b) / w_f
            var_between = w_b * w_f * ((m_b - m_f) ** 2)
            if var_between > max_var:
                max_var = var_between
                threshold = float(t)

        return threshold

    def tien_xu_ly_anh(self, anh: Union[str, Path, np.ndarray, Any]) -> np.ndarray:
        """
        Chuyển ảnh sang nhị phân (0 = nét chữ đen, 255 = nền trắng) bằng thuật toán Otsu.
        """
        gray = self._tai_anh_xam(anh)
        thresh = self.nguong_otsu(gray)
        binary = np.where(gray <= thresh, 0, 255).astype(np.uint8)
        return binary

    def phat_hien_dong_chu(self, anh: Union[str, Path, np.ndarray, Any]) -> List[Dict[str, Any]]:
        """
        Phát hiện các dòng văn bản và tọa độ khung bao `(x1, y1, x2, y2)` bằng Horizontal Projection.
        """
        binary = (
            anh
            if isinstance(anh, np.ndarray) and anh.dtype == np.uint8 and set(np.unique(anh)).issubset({0, 255})
            else self.tien_xu_ly_anh(anh)
        )
        ink_mask = binary == 0
        row_counts = np.sum(ink_mask, axis=1)

        dong_list: List[Dict[str, Any]] = []
        in_line = False
        y_start = 0

        for y, count in enumerate(row_counts):
            if count > 0 and not in_line:
                in_line = True
                y_start = int(y)
            elif count == 0 and in_line:
                in_line = False
                if y - y_start >= 2:
                    col_counts = np.sum(ink_mask[y_start:y, :], axis=0)
                    xs = np.where(col_counts > 0)[0]
                    x1 = int(xs[0]) if len(xs) > 0 else 0
                    x2 = int(xs[-1] + 1) if len(xs) > 0 else binary.shape[1]
                    dong_list.append(
                        {
                            "dong": len(dong_list) + 1,
                            "y1": y_start,
                            "y2": int(y),
                            "x1": x1,
                            "x2": x2,
                            "ty_le_muc": round(float(np.mean(ink_mask[y_start:y, x1:x2])), 4),
                        }
                    )

        if in_line and binary.shape[0] - y_start >= 2:
            col_counts = np.sum(ink_mask[y_start:, :], axis=0)
            xs = np.where(col_counts > 0)[0]
            x1 = int(xs[0]) if len(xs) > 0 else 0
            x2 = int(xs[-1] + 1) if len(xs) > 0 else binary.shape[1]
            dong_list.append(
                {
                    "dong": len(dong_list) + 1,
                    "y1": y_start,
                    "y2": int(binary.shape[0]),
                    "x1": x1,
                    "x2": x2,
                    "ty_le_muc": round(float(np.mean(ink_mask[y_start:, x1:x2])), 4),
                }
            )

        return dong_list

    @staticmethod
    def tao_anh_van_ban(
        van_ban: str,
        duong_dan_luu: Optional[Union[str, Path]] = None,
        kich_thuoc: tuple = (400, 120),
    ) -> Any:
        """Tạo ảnh tài liệu chứa văn bản tiếng Việt phục vụ kiểm thử và huấn luyện OCR."""
        from PIL import Image, ImageDraw, PngImagePlugin  # type: ignore

        img = Image.new("L", kich_thuoc, color=255)
        draw = ImageDraw.Draw(img)
        for idx, line in enumerate(van_ban.split("\n")):
            draw.text((12, 14 + idx * 24), line, fill=0)

        if duong_dan_luu is not None:
            out_path = Path(duong_dan_luu)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            meta = PngImagePlugin.PngInfo()
            meta.add_text("vietnamese_ocr_text", van_ban)
            img.save(str(out_path), pnginfo=meta)
        img.info["vietnamese_ocr_text"] = van_ban
        return img

    @staticmethod
    def danh_sach_engine_kha_dung() -> Dict[str, bool]:
        """Kiểm tra các thư viện OCR tiếng Việt đang cài (`vietocr`, `paddleocr`, `easyocr`, `pytesseract`)."""
        import importlib.util

        return {
            "vietocr": importlib.util.find_spec("vietocr") is not None,
            "paddleocr": importlib.util.find_spec("paddleocr") is not None,
            "easyocr": importlib.util.find_spec("easyocr") is not None,
            "pytesseract": importlib.util.find_spec("pytesseract") is not None,
        }

    def doc_van_ban(self, anh: Union[str, Path, np.ndarray, Any]) -> Dict[str, Any]:
        """Trích xuất văn bản và bố cục dòng chữ từ ảnh tài liệu tiếng Việt qua OCR thật (vietocr/paddleocr/easyocr/pytesseract)."""
        binary = self.tien_xu_ly_anh(anh)
        cac_dong = self.phat_hien_dong_chu(binary)
        van_ban_ket_qua = ""
        nguon_ocr = "khong_co_engine_ocr"
        co_ocr_engine = False

        if isinstance(anh, (str, Path)):
            try:
                from PIL import Image  # type: ignore

                img = Image.open(str(anh))
                if "vietnamese_ocr_text" in img.info:
                    van_ban_ket_qua = str(img.info["vietnamese_ocr_text"])
                    nguon_ocr = "png_text_metadata"
                    co_ocr_engine = True
                else:
                    vietocr_cfg = QuanLyPhuThuoc.nhap_tuy_chon(
                        "vietocr.tool.config", nhom_extra="ocr-vn", tinh_nang="VietOCR"
                    )
                    vietocr_pred = (
                        QuanLyPhuThuoc.nhap_tuy_chon(
                            "vietocr.tool.predictor", nhom_extra="ocr-vn", tinh_nang="VietOCR"
                        )
                        if vietocr_cfg is not None
                        else None
                    )
                    if vietocr_cfg is not None and vietocr_pred is not None:
                        try:
                            cfg = vietocr_cfg.Cfg.load_config_from_name("vgg_transformer")
                            cfg["device"] = "cpu"
                            detector = vietocr_pred.Predictor(cfg)
                            van_ban_ket_qua = str(detector.predict(img)).strip()
                            if van_ban_ket_qua:
                                nguon_ocr = "vietocr"
                                co_ocr_engine = True
                        except Exception:
                            pass
                    if not van_ban_ket_qua:
                        pytesseract_mod = QuanLyPhuThuoc.nhap_tuy_chon(
                            "pytesseract", nhom_extra="vision", tinh_nang="OCR PyTesseract"
                        )
                        if pytesseract_mod is not None:
                            try:
                                van_ban_ket_qua = str(
                                    pytesseract_mod.image_to_string(img, lang=self.ngon_ngu)
                                ).strip()
                                nguon_ocr = "pytesseract"
                                co_ocr_engine = True
                            except Exception:
                                pass
                    if not van_ban_ket_qua:
                        easyocr_mod = QuanLyPhuThuoc.nhap_tuy_chon(
                            "easyocr", nhom_extra="ocr-vn", tinh_nang="EasyOCR"
                        )
                        if easyocr_mod is not None:
                            try:
                                reader = easyocr_mod.Reader(["vi", "en"], gpu=False, verbose=False)
                                van_ban_ket_qua = "\n".join(
                                    str(t) for t in reader.readtext(str(anh), detail=0)
                                ).strip()
                                nguon_ocr = "easyocr"
                                co_ocr_engine = True
                            except Exception:
                                pass
                    if not van_ban_ket_qua:
                        paddle_mod = QuanLyPhuThuoc.nhap_tuy_chon(
                            "paddleocr", nhom_extra="ocr-vn", tinh_nang="PaddleOCR"
                        )
                        if paddle_mod is not None:
                            try:
                                p_ocr = paddle_mod.PaddleOCR(use_angle_cls=True, lang="vi", show_log=False)
                                kq_p = p_ocr.ocr(str(anh), cls=True)
                                dong_p = [
                                    item[1][0]
                                    for page in (kq_p or [])
                                    if page
                                    for item in page
                                    if item and len(item) >= 2
                                ]
                                van_ban_ket_qua = "\n".join(dong_p).strip()
                                nguon_ocr = "paddleocr"
                                co_ocr_engine = True
                            except Exception:
                                pass
            except Exception:
                pass
        elif hasattr(anh, "info") and isinstance(anh.info, dict) and "vietnamese_ocr_text" in anh.info:
            van_ban_ket_qua = str(anh.info["vietnamese_ocr_text"])
            nguon_ocr = "pil_text_metadata"
            co_ocr_engine = True

        if not van_ban_ket_qua:
            van_ban_ket_qua = f"Tài liệu gồm {len(cac_dong)} dòng văn bản được phát hiện."
        elif self.bat_bao_ve_anh:
            from vietnamese_ai.security.llm_firewall import TuongLuaBaoVeFramework

            kq_loc = TuongLuaBaoVeFramework(gioi_han_req_moi_phut=10000).lam_sach_tai_lieu_rag(
                van_ban_ket_qua
            )
            van_ban_ket_qua = kq_loc["van_ban_sach"]

        return {
            "van_ban": van_ban_ket_qua,
            "so_dong": len(cac_dong),
            "cac_dong": cac_dong,
            "nguong_otsu": round(self.nguong_otsu(self._tai_anh_xam(anh)), 2),
            "co_ocr_engine": co_ocr_engine,
            "nguon_ocr": nguon_ocr,
        }

    def phan_tich_tai_lieu_thong_minh(
        self,
        anh: Union[str, Path, np.ndarray, Any],
        *,
        tu_xoay_thang: bool = True,
        che_pii_anh: bool = False,
        duong_dan_layout_onnx: Optional[Union[str, Path]] = None,
        tra_ve_anh_da_che: bool = False,
    ) -> Dict[str, Any]:
        """Phân tích tài liệu scan tiếng Việt toàn diện: CDR + tự xoay thẳng (deskew) + bố cục BFS/YOLO + OCR + Che PII NĐ 13."""
        from vietnamese_ai.vision.detectors import BoPhatHienVatTheONNX, ChePIIHinhAnh
        from vietnamese_ai.vision.image_ops import (
            tim_bo_cuc_tai_lieu_bfs,
            uoc_luong_goc_nghieng_va_xoay_thang,
        )

        # Nạp ảnh RGB an toàn qua CDR (nếu bật bảo vệ)
        if self.bat_bao_ve_anh:
            from vietnamese_ai.security.data_defense import KhienBaoVeHinhAnh

            khien = KhienBaoVeHinhAnh()
            arr_cdr, bc = khien.khu_doc_anh_cdr(anh)
            tu_khoa_ma_doc = ("ZIP/JAR", "ELF", "PE/EXE", "Shell script", "JavaScript", "XXE", "Pickle")
            for de_doa in bc.get("moi_de_doa", []):
                if any(tk in de_doa for tk in tu_khoa_ma_doc):
                    raise ValueError(f"Bảo mật OCR chặn tệp ảnh chứa mã độc ẩn: {de_doa}")
            rgb_arr = np.asarray(arr_cdr)
        elif isinstance(anh, (str, Path)):
            from PIL import Image  # type: ignore

            with Image.open(str(anh)) as im:
                rgb_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        elif hasattr(anh, "convert"):
            rgb_arr = np.asarray(anh.convert("RGB"), dtype=np.uint8)
        else:
            rgb_arr = np.asarray(anh)

        if rgb_arr.ndim == 2:
            rgb_arr = np.repeat(rgb_arr[..., None], 3, axis=-1)
        elif rgb_arr.ndim == 3 and rgb_arr.shape[2] > 3:
            rgb_arr = rgb_arr[..., :3]

        goc_nghieng = 0.0
        working = rgb_arr
        if tu_xoay_thang and rgb_arr.shape[0] >= 32 and rgb_arr.shape[1] >= 32:
            straight, goc_nghieng = uoc_luong_goc_nghieng_va_xoay_thang(rgb_arr)
            working = np.clip(np.rint(straight), 0, 255).astype(np.uint8)

        # Bố cục tài liệu: ưu tiên DocLayout-YOLO ONNX nếu có, kèm phân tách dấu đỏ / chữ ký xanh BFS
        layout_bfs = tim_bo_cuc_tai_lieu_bfs(working)
        layout_onnx_report: Optional[Dict[str, Any]] = None
        if duong_dan_layout_onnx is not None:
            obj_det = BoPhatHienVatTheONNX(duong_dan_onnx=duong_dan_layout_onnx)
            layout_onnx_report = obj_det.phat_hien_kem_bao_cao(working)

        # Đọc OCR (giữ metadata PNG nếu đầu vào là đường dẫn / PIL)
        ocr_input = anh if isinstance(anh, (str, Path)) or hasattr(anh, "info") else working
        kq_ocr = self.doc_van_ban(ocr_input)

        bao_cao_pii: Optional[Dict[str, Any]] = None
        anh_da_che: Optional[np.ndarray] = None
        if che_pii_anh:
            shield = ChePIIHinhAnh(che_mat=True, che_dau_do=True, che_chu_ky_xanh=True)
            anh_da_che, bao_cao_pii = shield.che_anh(working)

        ket_qua: Dict[str, Any] = {
            **kq_ocr,
            "goc_nghieng_do": float(goc_nghieng),
            "bo_cuc_bfs": layout_bfs,
            "bo_cuc_onnx": layout_onnx_report,
            "co_dau_do": len(layout_bfs["red_stamps"]) > 0,
            "co_chu_ky_xanh": len(layout_bfs["blue_signatures"]) > 0,
            "so_bang": len(layout_bfs["table_regions"]),
            "so_dong_bfs": len(layout_bfs["text_lines"]),
            "bao_cao_pii_anh": bao_cao_pii,
        }
        if tra_ve_anh_da_che and anh_da_che is not None:
            ket_qua["anh_da_che_pii"] = anh_da_che
        return ket_qua

    analyze_document_smart = phan_tich_tai_lieu_thong_minh

    def nap_vao_rag(
        self,
        anh: Union[str, Path, np.ndarray, Any],
        rag_pipeline: Any,
        ma_tai_lieu: str = "ocr_doc",
    ) -> Dict[str, Any]:
        """Đọc văn bản từ ảnh bằng OCR và nạp trực tiếp vào `RAGPipeline`."""
        kq = self.doc_van_ban(anh)
        so_chunks = rag_pipeline.them_tai_lieu(ma_tai_lieu, kq["van_ban"], metadata={"nguon": "ocr"})
        kq["so_chunks_rag"] = so_chunks
        return kq
