# Domain Plugins Directory (`plugins/`)

Các plugin chuyên ngành chính thức của **Vietnamese AI Framework** đã được hợp nhất tại một nguồn duy nhất (Single Source of Truth):

- [`vietnamese_ai/plugins/`](../vietnamese_ai/plugins/)
  - `vietnamese_ai/plugins/plugin_taichinh.py` (`PluginTaiChinh`)
  - `vietnamese_ai/plugins/plugin_yte.py` (`PluginYTe`)
  - `vietnamese_ai/plugins/plugin_chungkhoan_crypto.py` (`PluginChungKhoanCrypto`)
  - `vietnamese_ai/plugins/finance/` (`market_feed.py`, `market_predictor.py`, `micro_features.py`, `quant_indicators.py`)

Thư mục `plugins/` ở root chỉ giữ lại shim mỏng (`__init__.py`, `plugin_chungkhoan_crypto.py`) để tương thích ngược và làm nơi thả (drop-in) plugin tùy biến của người dùng. Không sao chép trùng lặp mã nguồn từ `vietnamese_ai/plugins/` vào đây.

Ví dụ chạy qua CLI:

```bash
vai plugin list
vai plugin verify vietnamese_ai/plugins/plugin_taichinh.py
vai plugin info vietnamese_ai/plugins/plugin_yte.py
```
