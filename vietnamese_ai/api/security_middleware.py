import json
import logging
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from fastapi import Request
    from fastapi.responses import JSONResponse
    from starlette.middleware.base import BaseHTTPMiddleware
else:
    try:
        from fastapi import Request
        from fastapi.responses import JSONResponse
        from starlette.middleware.base import BaseHTTPMiddleware
    except ImportError:
        Request = Any
        JSONResponse = Any
        BaseHTTPMiddleware = object

from vietnamese_ai.security.llm_firewall import TuongLuaAI


class AISecurityMiddleware(BaseHTTPMiddleware):
    """
    Middleware FastAPI đánh chặn mọi request gửi tới AI.
    Sử dụng TuongLuaAI để quét Payload (Prompt) và chặn ngay từ Gateway
    nếu phát hiện Prompt Injection hoặc truy vấn độc hại.
    """

    def __init__(self, app: Any, ghi_log: bool = True):
        super().__init__(app)
        self.tuong_lua = TuongLuaAI(ngat_ket_noi_khi_phat_hien=True)
        self.ghi_log = ghi_log
        self.logger = logging.getLogger("AISecurity")

    @staticmethod
    def _trich_xuat_van_ban_content(content: Any) -> list[str]:
        if isinstance(content, str):
            return [content] if content else []
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    for k in ("text", "content", "input_text"):
                        v = item.get(k)
                        if isinstance(v, str) and v:
                            parts.append(v)
            return parts
        return [str(content)] if content is not None else []

    async def dispatch(self, request: Request, call_next: Callable) -> Any:
        # Quét mọi endpoint nhận prompt/messages (OpenAI completions, chat, generate, query, rag)
        p = request.url.path.rstrip("/")
        should_scan = request.method.upper() == "POST" and any(
            p.endswith(suf) for suf in ("/completions", "/chat", "/generate", "/query", "/rag")
        )
        if should_scan:
            body = await request.body()
            if body:
                try:
                    data = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    # Fail-closed: từ chối JSON/UTF-8 lỗi thay vì bỏ qua tường lửa AI
                    return JSONResponse(
                        status_code=400,
                        content={
                            "error": "MalformedPayload",
                            "message": "Yêu cầu chứa JSON/UTF-8 không hợp lệ và đã bị Tường lửa AI từ chối.",
                        },
                    )
                if isinstance(data, dict):
                    texts_to_scan: list[str] = []
                    for key in ("prompt", "query", "message", "input"):
                        if key in data:
                            texts_to_scan.extend(self._trich_xuat_van_ban_content(data[key]))
                    messages = data.get("messages")
                    if isinstance(messages, list):
                        for msg in messages:
                            if isinstance(msg, dict) and msg.get("role") in ("user", "system", "tool", None):
                                texts_to_scan.extend(self._trich_xuat_van_ban_content(msg.get("content")))

                    for noi_dung in texts_to_scan:
                        an_toan, ly_do = self.tuong_lua.kiem_tra_prompt(noi_dung)
                        if not an_toan:
                            if self.ghi_log:
                                nguon = request.client.host if request.client else "unknown"
                                self.logger.warning(
                                    f"BẢO MẬT: Đã chặn truy vấn độc hại. Lý do: {ly_do}. Nguồn: {nguon}"
                                )
                            return JSONResponse(
                                status_code=400,
                                content={
                                    "error": "SecurityViolation",
                                    "message": f"Yêu cầu đã bị Tường lửa AI chặn. Lý do: {ly_do}",
                                },
                            )

        # Tiếp tục xử lý request bình thường nếu an toàn
        return await call_next(request)
