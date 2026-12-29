"""Extension Vision - Thị giác máy tính cạnh (BFS/DFS, CNN, YuNet/SCRFD/YOLO ONNX, Che PII Ảnh), OCR và VLM."""

from vietnamese_ai.utils.lazy_loader import tao_lazy_getattr

_LAZY = {
    "PhanLoaiHinhAnh": ("vietnamese_ai.vision.image_classifier", "PhanLoaiHinhAnh"),
    "TrichXuatVanBanAnh": ("vietnamese_ai.vision.ocr", "TrichXuatVanBanAnh"),
    "BoNhanDienChuVietONNX": ("vietnamese_ai.vision.ocr", "BoNhanDienChuVietONNX"),
    "VietOCRONNXEngine": ("vietnamese_ai.vision.ocr", "VietOCRONNXEngine"),
    "MoHinhThiGiacNgonNgu": ("vietnamese_ai.vision.vlm", "MoHinhThiGiacNgonNgu"),
    "VietnameseVLM": ("vietnamese_ai.vision.vlm", "VietnameseVLM"),
    "KhungGioiHan": ("vietnamese_ai.vision.image_ops", "KhungGioiHan"),
    "BoundingBox": ("vietnamese_ai.vision.image_ops", "BoundingBox"),
    "tim_thanh_phan_lien_thong_bfs": ("vietnamese_ai.vision.image_ops", "tim_thanh_phan_lien_thong_bfs"),
    "to_loang_dfs": ("vietnamese_ai.vision.image_ops", "to_loang_dfs"),
    "tim_bo_cuc_tai_lieu_bfs": ("vietnamese_ai.vision.image_ops", "tim_bo_cuc_tai_lieu_bfs"),
    "uoc_luong_goc_nghieng_va_xoay_thang": (
        "vietnamese_ai.vision.image_ops",
        "uoc_luong_goc_nghieng_va_xoay_thang",
    ),
    "MangCNN": ("vietnamese_ai.vision.cnn", "MangCNN"),
    "VietnameseCNN": ("vietnamese_ai.vision.cnn", "VietnameseCNN"),
    "TrinhChayONNXThiGiac": ("vietnamese_ai.vision.cnn", "TrinhChayONNXThiGiac"),
    "ONNXVisionRuntime": ("vietnamese_ai.vision.cnn", "ONNXVisionRuntime"),
    "BoPhatHienKhuonMat": ("vietnamese_ai.vision.detectors", "BoPhatHienKhuonMat"),
    "EdgeFaceDetector": ("vietnamese_ai.vision.detectors", "EdgeFaceDetector"),
    "BoPhatHienVatTheONNX": ("vietnamese_ai.vision.detectors", "BoPhatHienVatTheONNX"),
    "ONNXObjectAndLayoutDetector": ("vietnamese_ai.vision.detectors", "ONNXObjectAndLayoutDetector"),
    "ChePIIHinhAnh": ("vietnamese_ai.vision.detectors", "ChePIIHinhAnh"),
    "VisualPIIShield": ("vietnamese_ai.vision.detectors", "VisualPIIShield"),
    "KhoDaPhuongThucVAIDB": ("vietnamese_ai.rag.multimodal.vaidb_multimodal", "KhoDaPhuongThucVAIDB"),
    "MultimodalVAIDBStore": ("vietnamese_ai.rag.multimodal.vaidb_multimodal", "MultimodalVAIDBStore"),
    "BoChuanDoThiGiacViDoc": ("vietnamese_ai.vision.benchmark", "BoChuanDoThiGiacViDoc"),
    "ViDocVisionBenchmark": ("vietnamese_ai.vision.benchmark", "ViDocVisionBenchmark"),
    "tinh_cer_wer": ("vietnamese_ai.vision.benchmark", "tinh_cer_wer"),
}

__all__ = list(_LAZY.keys())
__getattr__ = tao_lazy_getattr(__name__, _LAZY, globals())
