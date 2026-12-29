"""TrichXuatVanBanAnh - Nhận diện ký tự quang học (OCR) và phân tích bố cục tài liệu tiếng Việt."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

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

    _TU_KHOA_MA_DOC_CDR = ("ZIP/JAR", "ELF", "PE/EXE", "Shell script", "JavaScript", "XXE", "Pickle")

    def __init__(
        self,
        ngon_ngu: str = "vie+eng",
        bat_bao_ve_anh: bool = True,
        cho_phep_metadata_test: bool = False,
    ):
        self.ngon_ngu = ngon_ngu
        self.bat_bao_ve_anh = bat_bao_ve_anh
        self.cho_phep_metadata_test = bool(cho_phep_metadata_test)

    @staticmethod
    def _rgb_sang_xam(arr: np.ndarray) -> np.ndarray:
        arr_f = np.asarray(arr, dtype=np.float32)
        if arr_f.ndim == 3:
            return 0.299 * arr_f[..., 0] + 0.587 * arr_f[..., 1] + 0.114 * arr_f[..., 2]
        return arr_f

    @staticmethod
    def _chuan_hoa_rgb_uint8(arr: np.ndarray) -> np.ndarray:
        rgb = np.asarray(arr)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=-1)
        elif rgb.ndim == 3 and rgb.shape[2] > 3:
            rgb = rgb[..., :3]
        return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

    def _chuan_bi_anh_an_toan(
        self,
        anh: Union[str, Path, np.ndarray, Any],
        *,
        da_khu_doc: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Nạp ảnh 1 lần duy nhất kèm khử độc CDR (nếu bật và chưa khử độc) -> trả về `(rgb_uint8, gray_float32)`."""
        if self.bat_bao_ve_anh and not da_khu_doc:
            from vietnamese_ai.security.data_defense import KhienBaoVeHinhAnh

            if isinstance(anh, (str, Path)) and not Path(anh).exists():
                empty_rgb = np.zeros((64, 128, 3), dtype=np.uint8)
                return empty_rgb, np.zeros((64, 128), dtype=np.float32)
            khien = KhienBaoVeHinhAnh()
            arr_cdr, bc = khien.khu_doc_anh_cdr(anh)
            # Chặn tệp ảnh lai chứa mã thực thi nhị phân / script độc hại (Polyglot Virus)
            for de_doa in bc.get("moi_de_doa", []):
                if any(tk in de_doa for tk in self._TU_KHOA_MA_DOC_CDR):
                    raise ValueError(f"Bảo mật OCR chặn tệp ảnh chứa mã độc ẩn: {de_doa}")
            rgb_u8 = self._chuan_hoa_rgb_uint8(arr_cdr)
            return rgb_u8, self._rgb_sang_xam(arr_cdr)

        if isinstance(anh, (str, Path)):
            try:
                from PIL import Image  # type: ignore

                with Image.open(str(anh)) as img:
                    rgb_u8 = np.asarray(img.convert("RGB"), dtype=np.uint8)
                return rgb_u8, self._rgb_sang_xam(rgb_u8)
            except Exception:
                empty_rgb = np.zeros((64, 128, 3), dtype=np.uint8)
                return empty_rgb, np.zeros((64, 128), dtype=np.float32)

        if hasattr(anh, "convert"):
            rgb_u8 = np.asarray(anh.convert("RGB"), dtype=np.uint8)
            return rgb_u8, self._rgb_sang_xam(rgb_u8)

        arr_raw = np.asarray(anh)
        return self._chuan_hoa_rgb_uint8(arr_raw), self._rgb_sang_xam(arr_raw)

    def _tai_anh_xam(self, anh: Union[str, Path, np.ndarray, Any]) -> np.ndarray:
        """Chuyển đổi ảnh sang đa mức xám 2D `[0, 255]` kèm khử độc CDR (chặn Image Bomb, LSB Stego & chữ ẩn)."""
        _, gray = self._chuan_bi_anh_an_toan(anh, da_khu_doc=False)
        return gray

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

    def doc_van_ban(
        self,
        anh: Union[str, Path, np.ndarray, Any],
        *,
        cho_phep_metadata_test: Optional[bool] = None,
        _da_khu_doc: bool = False,
    ) -> Dict[str, Any]:
        """Trích xuất văn bản và bố cục dòng chữ từ ảnh tài liệu tiếng Việt qua OCR thật (vietocr/paddleocr/easyocr/pytesseract)."""
        allow_meta = (
            self.cho_phep_metadata_test if cho_phep_metadata_test is None else bool(cho_phep_metadata_test)
        )
        # 1. Khử độc CDR đúng 1 lần duy nhất trước khi đưa ảnh vào bất kỳ engine OCR nào
        sanitized_rgb, gray = self._chuan_bi_anh_an_toan(anh, da_khu_doc=_da_khu_doc)
        otsu_thresh = self.nguong_otsu(gray)
        binary = np.where(gray <= otsu_thresh, 0, 255).astype(np.uint8)
        cac_dong = self.phat_hien_dong_chu(binary)
        van_ban_ket_qua = ""
        nguon_ocr = "khong_co_engine_ocr"
        co_ocr_engine = False

        # 2. Chỉ đọc PNG/PIL `vietnamese_ocr_text` metadata khi được bật tường minh `cho_phep_metadata_test=True`
        if allow_meta:
            if isinstance(anh, (str, Path)) and Path(anh).exists():
                try:
                    from PIL import Image  # type: ignore

                    with Image.open(str(anh)) as meta_img:
                        if "vietnamese_ocr_text" in meta_img.info:
                            van_ban_ket_qua = str(meta_img.info["vietnamese_ocr_text"])
                            nguon_ocr = "png_text_metadata"
                            co_ocr_engine = True
                except Exception:
                    pass
            elif hasattr(anh, "info") and isinstance(anh.info, dict) and "vietnamese_ocr_text" in anh.info:
                van_ban_ket_qua = str(anh.info["vietnamese_ocr_text"])
                nguon_ocr = "pil_text_metadata"
                co_ocr_engine = True

        # 3. Chạy các OCR engine thật trên ảnh ĐÃ QUA CDR (tuyệt đối không truyền file thô chưa khử độc)
        if not van_ban_ket_qua:
            clean_pil: Optional[Any] = None
            try:
                from PIL import Image  # type: ignore

                clean_pil = Image.fromarray(sanitized_rgb)
            except Exception:
                clean_pil = None

            if clean_pil is not None:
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
                        van_ban_ket_qua = str(detector.predict(clean_pil)).strip()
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
                                pytesseract_mod.image_to_string(clean_pil, lang=self.ngon_ngu)
                            ).strip()
                            if van_ban_ket_qua:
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
                            str(t) for t in reader.readtext(sanitized_rgb, detail=0)
                        ).strip()
                        if van_ban_ket_qua:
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
                        kq_p = p_ocr.ocr(sanitized_rgb, cls=True)
                        dong_p = [
                            item[1][0]
                            for page in (kq_p or [])
                            if page
                            for item in page
                            if item and len(item) >= 2
                        ]
                        van_ban_ket_qua = "\n".join(dong_p).strip()
                        if van_ban_ket_qua:
                            nguon_ocr = "paddleocr"
                            co_ocr_engine = True
                    except Exception:
                        pass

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
            "nguong_otsu": round(otsu_thresh, 2),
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
        cho_phep_metadata_test: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Phân tích tài liệu scan tiếng Việt toàn diện: CDR (1 lượt) + tự xoay thẳng (deskew) + bố cục BFS/YOLO + OCR + Che PII NĐ 13."""
        from vietnamese_ai.vision.detectors import BoPhatHienVatTheONNX, ChePIIHinhAnh
        from vietnamese_ai.vision.image_ops import (
            tim_bo_cuc_tai_lieu_bfs,
            uoc_luong_goc_nghieng_va_xoay_thang,
        )

        # Nạp ảnh RGB an toàn qua CDR đúng 1 lần duy nhất
        rgb_arr, _ = self._chuan_bi_anh_an_toan(anh, da_khu_doc=False)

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

        # Đọc OCR trên ảnh đã khử độc & xoay thẳng (không chạy CDR lặp lại!)
        allow_meta = (
            self.cho_phep_metadata_test if cho_phep_metadata_test is None else bool(cho_phep_metadata_test)
        )
        ocr_input = anh if (allow_meta and (isinstance(anh, (str, Path)) or hasattr(anh, "info"))) else working
        kq_ocr = self.doc_van_ban(
            ocr_input,
            cho_phep_metadata_test=allow_meta,
            _da_khu_doc=True,
        )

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
        *,
        cho_phep_metadata_test: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Đọc văn bản từ ảnh bằng OCR và nạp trực tiếp vào `RAGPipeline`."""
        kq = self.doc_van_ban(anh, cho_phep_metadata_test=cho_phep_metadata_test)
        so_chunks = rag_pipeline.them_tai_lieu(ma_tai_lieu, kq["van_ban"], metadata={"nguon": "ocr"})
        kq["so_chunks_rag"] = so_chunks
        return kq


class BoNhanDienChuVietONNX:
    """Bộ nhận diện chữ tiếng Việt đủ dấu chạy thuần `onnxruntime` (`VietOCRONNXEngine` — ZERO PyTorch/Tesseract).

    Tương thích trực tiếp gói `vai pull vietocr-onnx` (`encoder.onnx`, `decoder.onnx`, `vocab.json`).
    """

    SOS_ID = 1
    EOS_ID = 2
    VOCAB_OFFSET = 4

    def __init__(
        self,
        thu_muc_mo_hinh: Union[str, Path],
        *,
        chieu_cao_dong: int = 32,
        do_dai_toi_da: int = 128,
        nha_cung_cap: Optional[List[str]] = None,
    ) -> None:
        import json

        from vietnamese_ai.vision.cnn import TrinhChayONNXThiGiac

        root = Path(thu_muc_mo_hinh)
        enc_path = root / "encoder.onnx"
        dec_path = root / "decoder.onnx"
        vocab_path = root / "vocab.json"
        for req_p in (enc_path, dec_path, vocab_path):
            if not req_p.is_file():
                raise FileNotFoundError(
                    f"Thiếu tệp VietOCR ONNX '{req_p.name}' trong {root}. "
                    "Hãy tải bằng lệnh: vai pull vietocr-onnx"
                )
        raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        if isinstance(raw_vocab, str):
            self.chars = list(raw_vocab)
        elif isinstance(raw_vocab, list):
            self.chars = [str(c) for c in raw_vocab]
        else:
            raise ValueError("Định dạng vocab.json không hợp lệ cho BoNhanDienChuVietONNX.")

        self.chieu_cao_dong = max(16, int(chieu_cao_dong))
        self.do_dai_toi_da = max(8, int(do_dai_toi_da))
        self.encoder = TrinhChayONNXThiGiac(enc_path, nha_cung_cap=nha_cung_cap)
        self.decoder = TrinhChayONNXThiGiac(dec_path, nha_cung_cap=nha_cung_cap)

    @classmethod
    def tu_hub(
        cls,
        *,
        thu_muc_luu: Optional[Union[str, Path]] = None,
        tu_dong_tai: bool = False,
        nha_cung_cap: Optional[List[str]] = None,
    ) -> "BoNhanDienChuVietONNX":
        """Khởi tạo trực tiếp `BoNhanDienChuVietONNX` từ `QuanLyMoHinhEdge` (`vai pull vietocr-onnx`)."""
        from vietnamese_ai.edge.model_hub import QuanLyMoHinhEdge

        hub = QuanLyMoHinhEdge(thu_muc_luu=thu_muc_luu)
        enc = hub.tim_mo_hinh_thi_giac("vietocr-onnx")
        if enc is None:
            if not tu_dong_tai:
                raise FileNotFoundError(
                    "Chưa tải preset 'vietocr-onnx'. Chạy `vai pull vietocr-onnx` hoặc truyền `tu_dong_tai=True`."
                )
            res = hub.tai_mo_hinh_thi_giac("vietocr-onnx", chay_that=True)
            enc = Path(str(res["duong_dan_onnx"]))
        return cls(enc.parent, nha_cung_cap=nha_cung_cap)

    from_hub = tu_hub

    def _tien_xu_ly_dong(self, anh_rgb: np.ndarray) -> np.ndarray:
        """Chuẩn hóa ảnh dòng văn bản sang tensor NCHW `(1, 3, H, W)` float32 `[0, 1]` thuần NumPy."""
        from vietnamese_ai.vision.detectors import _chuan_hoa_anh_rgb, _resize_song_tuyen_numpy

        rgb = _chuan_hoa_anh_rgb(anh_rgb)
        h, w = rgb.shape[:2]
        target_h = self.chieu_cao_dong
        new_w = max(32, min(512, int(round(w * (float(target_h) / max(1.0, float(h)))))))
        new_w = max(32, int(round(new_w / 16.0)) * 16)
        resized = _resize_song_tuyen_numpy(rgb, target_h, new_w) / 255.0
        return resized.transpose(2, 0, 1)[None, ...].astype(np.float32)

    def giai_ma_token_ids(self, token_ids: List[int]) -> str:
        """Chuyển dãy token ID VietOCR về chuỗi tiếng Việt đầy đủ dấu."""
        out: List[str] = []
        for tid in token_ids:
            if tid == self.EOS_ID:
                break
            idx = int(tid) - self.VOCAB_OFFSET
            if 0 <= idx < len(self.chars):
                out.append(self.chars[idx])
        return "".join(out).strip()

    def nhan_dien_dong(self, anh_dong_rgb: np.ndarray) -> str:
        """Nhận diện một ảnh dòng văn bản tiếng Việt bằng giải mã tham lam trên ONNX Runtime."""
        tensor = self._tien_xu_ly_dong(anh_dong_rgb)
        memory = self.encoder.suy_luan(tensor)[0]

        seq = [self.SOS_ID]
        dec_inputs = self.decoder.ten_dau_vao
        for _ in range(self.do_dai_toi_da):
            tgt = np.array(seq, dtype=np.int64).reshape(-1, 1)
            feeds: Dict[str, Any] = {}
            if len(dec_inputs) >= 2:
                feeds[dec_inputs[0]] = tgt
                feeds[dec_inputs[1]] = memory
            else:
                feeds[dec_inputs[0]] = tgt
            # Chạy trực tiếp session để giữ nguyên dtype int64 cho tgt_inp
            logits = np.asarray(self.decoder._session.run(self.decoder.ten_dau_ra, feeds)[0], dtype=np.float32)
            last_step = logits[-1, 0] if logits.ndim == 3 else logits[-1]
            next_id = int(np.argmax(last_step))
            if next_id == self.EOS_ID:
                break
            seq.append(next_id)
        return self.giai_ma_token_ids(seq[1:])


VietOCRONNXEngine = BoNhanDienChuVietONNX
