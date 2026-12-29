"""Kho Plugin Mẫu Chuyên Ngành cho Vietnamese AI Framework.

Các tệp nguồn chính thức nằm tại `vietnamese_ai/plugins/`.
Tệp `__init__.py` này chỉ đóng vai trò tương thích ngược khi import từ thư mục gốc `plugins`.
"""

from __future__ import annotations

from vietnamese_ai.plugins.plugin_chungkhoan_crypto import PluginChungKhoanCrypto
from vietnamese_ai.plugins.plugin_taichinh import PluginTaiChinh
from vietnamese_ai.plugins.plugin_yte import PluginYTe

__all__ = ["PluginTaiChinh", "PluginYTe", "PluginChungKhoanCrypto"]
