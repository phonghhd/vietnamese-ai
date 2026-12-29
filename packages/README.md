# Phân phối Meta-Package Không Xung Đột & Staging `vietnamese-ai-labs` (SemVer 2.0.0)

Thư mục `packages/` chứa cấu hình PEP 621 (`pyproject.toml`) cho các gói phân phối PyPI theo kiến trúc **Zero File-Ownership Collision Meta-Packages**:
- Toàn bộ mã nguồn `vietnamese_ai.*` chỉ thuộc sở hữu duy nhất của gói gốc **`vietnamese-ai`** (tránh xung đột xóa nhầm tệp trong `site-packages` khi chạy `pip uninstall`).
- 5 gói mở rộng chuyên biệt (`vietnamese-ai-{nlp,edge,legal,zkml,classic-ml}`) là **pure meta-packages** (`[tool.setuptools] packages = []`) phụ thuộc trực tiếp vào `vietnamese-ai[<extra>]>=31.3.0,<32.0.0`.
- **`vietnamese-ai-labs`** là gói staging chuẩn bị cho lộ trình tách các phân hệ nghiên cứu/mô phỏng ở **v32.0.0**.

| Gói phân phối | Vai trò | Phụ thuộc chính | Xung đột tệp `site-packages` |
|---|---|---|---|
| **`vietnamese-ai`** (tại root) | Gói lõi duy nhất sở hữu `vietnamese_ai.*` | `numpy>=1.20.0,<3.0.0` | Không (chủ sở hữu duy nhất) |
| **`vietnamese-ai-nlp`** | Meta-package NLP tiếng Việt | `vietnamese-ai[nlp]>=31.3.0,<32.0.0` | `packages = []` (0 xung đột) |
| **`vietnamese-ai-edge`** | Meta-package Zero-GPU Edge CPU | `vietnamese-ai[edge]>=31.3.0,<32.0.0` | `packages = []` (0 xung đột) |
| **`vietnamese-ai-legal`** | Meta-package RAG Hành chính & Pháp lý VN | `vietnamese-ai[legal-rag]>=31.3.0,<32.0.0` | `packages = []` (0 xung đột) |
| **`vietnamese-ai-zkml`** | Meta-package Xác thực mật mã học | `vietnamese-ai[zkml]>=31.3.0,<32.0.0` | `packages = []` (0 xung đột) |
| **`vietnamese-ai-classic-ml`** | Meta-package Học máy cổ điển | `vietnamese-ai[classic-ml]>=31.3.0,<32.0.0` | `packages = []` (0 xung đột) |
| **`vietnamese-ai-labs`** | Staging tách module thử nghiệm/mô phỏng v32.0 | `vietnamese-ai>=31.3.0,<33.0.0` | `packages = []` (0 xung đột) |

## Quy tắc quản lý phiên bản (Semantic Versioning 2.0.0)

Tất cả gói tuân thủ nghiêm ngặt **SemVer 2.0.0** (`MAJOR.MINOR.PATCH`):
- **PATCH** (`31.3.x`): Vá lỗi bảo mật, sửa lỗi hồi quy, cải tiến tài liệu/hiệu năng không đổi API.
- **MINOR** (`31.x.0`): Bổ sung tính năng/sub-package/kernel mới, giữ 100% tương thích ngược.
- **MAJOR** (`32.0.0`): Tách các phân hệ thử nghiệm sang `vietnamese-ai-labs` và dọn dẹp module lỗi thời.

Kiểm tra tự động sự đồng bộ phiên bản bằng Python:

```python
from vietnamese_ai.utils import QuanLyPhatHanhGoi

bao_cao = QuanLyPhatHanhGoi.kiem_tra_tuan_thu_semver()
assert bao_cao["hop_le_semver"] and bao_cao["dong_bo_phien_ban"]
```
