# `vietnamese-ai-labs` — Target Extraction Package for v32.0 Experimental & Simulated Modules

`vietnamese-ai-labs` là gói đích chuẩn bị cho quá trình tinh gọn lõi **Vietnamese AI Framework v32.0.0**.
Trong dòng `v31.3.x`, gói đóng vai trò staging manifest không gây xung đột sở hữu tệp (`packages = []`, zero `site-packages` collision) trong khi toàn bộ API công khai hiện có trong `vietnamese-ai` vẫn giữ tương thích ngược 100%.

Khi cắt nhánh **v32.0.0**, các phân hệ nghiên cứu / nguyên mẫu học thuật / mô phỏng sau đây sẽ được di dời ra khỏi gói lõi `vietnamese-ai` sang `vietnamese-ai-labs`:

## Bảng Ánh Xạ Di Chuyển `v31.3.x` → `v32.0.0`

| Phân hệ hiện tại (`v31.3.x`) | Đích tại `vietnamese-ai-labs` (`v32.0`) | Phân loại hiện tại | Thay thế Production trong lõi `vietnamese-ai` |
|---|---|---|---|
| `vietnamese_ai.mobile` (`deployment.py`, `mobile_tools.py`, `sdk_generator.py`, `bridge.py`, `browser_copilot.py`) | `vietnamese_ai_labs.mobile` | `experimental` | `vietnamese_ai.portable.desktop_packager`, `vietnamese_ai.export.onnx_export`, `vietnamese_ai.export.gguf` |
| `vietnamese_ai.federated` (`learning.py`, `rlhf.py`) | `vietnamese_ai_labs.federated` | `experimental` | PyTorch Distributed / Flower / Ray Train cho học liên kết đa nút thực tế |
| `vietnamese_ai.salm` (`adaptive_lora.py`, `self_data.py`, `test_time_training.py`, `uncertainty.py`) | `vietnamese_ai_labs.salm` | `experimental` | `vietnamese_ai.agents.refinement` (`SelfRefine`, `SelfConsistency`) & `vietnamese_ai.fine_tuning` (DPO/GRPO) |
| `vietnamese_ai.distributed` (`distributed.py`, `multi_gpu.py`, `offload.py`, `ring_attention.py`) | `vietnamese_ai_labs.distributed` | `experimental` | `vietnamese_ai.fine_tuning.remote_gpu` (Remote GPU Burst) hoặc PyTorch Distributed / NCCL |
| `vietnamese_ai.ssm` (`mamba_block.py`, `jamba_block.py`) | `vietnamese_ai_labs.ssm` | `experimental` | `vietnamese_ai.transformer.gpt_model` & `vietnamese_ai.edge.native_inference` (GGUF) |
| `vietnamese_ai.evonet_os` (và nguyên mẫu `evonet_os/`) | `vietnamese_ai_labs.evonet_os` | `simulated` | `vietnamese_ai.ui.studio_dashboard` & EvoNet Desktop (Tauri v2 + Rust) |
| `vietnamese_ai.extensions.web3` + `vietnamese_ai.edge.{wasm_node,webxr_node,tee_zkp_node}` | `vietnamese_ai_labs.web3` | `simulated` | `vietnamese_ai.crypto.pqc` (FIPS 203/204) + `vietnamese_ai.security.verifiable_inference` + `vietnamese_ai.edge.native_inference` |
| `vietnamese_ai.serving.paged_attention` | `vietnamese_ai_labs.serving.paged_attention` | `simulated` | `vietnamese_ai.serving.continuous_batching` & `vietnamese_ai.api.gateway` (hoặc vLLM / llama.cpp) |
| `vietnamese_ai.agents.deep_research` | `vietnamese_ai_labs.agents.deep_research` | `experimental` | `vietnamese_ai.agents` (`TacTu`, `DoThiTrangThai`, MCP Server) + `vietnamese_ai.rag` |

## Kiểm toán tự động trước khi cắt v32.0

Chạy lệnh sau để kiểm tra báo cáo LOC, danh sách lazy export cần dọn và quét AST toàn bộ 16 phân hệ lõi sản xuất:

```bash
vai audit-v32
vai audit-v32 --json
```
