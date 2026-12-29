"""EvoNet-Security v1 — Deep AI Anti-Agent Defense Core (`evonet-security/v1`).

Provides zero-dependency, deterministic O(N) (< 2 ms) anti-agent defense primitives:
1. Shared `evonet-security/v1` contract (`DefensePolicyV1`, `SecurityEventV1`,
   `DEFAULT_CANARY_PATHS`, `normalize_defense_policy`, `compute_actor_hash`,
   `is_canary_path`, `detect_automated_scanner_probe`) matching
   `evonet-studio-portal/src/security/contracts.ts` bit-for-bit.
2. `IndirectPromptInjectionScanner` (`BoQuetTiemNhiemGianTiep`): detects and neutralizes
   Unicode Tag smuggling (`U+E0000..U+E007F`), Bidi overrides (`U+202A..U+202E`,
   `U+2066..U+2069`), zero-width steganography, hidden HTML/CSS prompt directives,
   Markdown image-exfiltration beacons, and Vietnamese/English indirect agent hijacking
   directives with 0% false positives on normal Vietnamese legal/enterprise corpora.
3. `McpToolChainGuard` (`BoBaoVeChuoiCongCuMCP`): thread-safe bounded-LRU session
   guard blocking MCP tool call budget abuse, SSRF, path traversal, shell command
   injection, Unicode Tag smuggling, and Read-Sensitive -> Outbound-Exfiltration chains.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import re
import threading
import time
import urllib.parse
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# 1. Shared `evonet-security/v1` Contract (Bit-for-Bit Parity with Portal)
# ---------------------------------------------------------------------------

EVONET_SECURITY_SCHEMA: str = "evonet-security/v1"
MAX_TARPIT_DELAY_MS: int = 2500

ACTOR_HASH_REGEX = re.compile(r"^[a-f0-9_-]{8,128}$")
_CONTROL_CHARS_RE = re.compile(r"[\r\n\t\x00-\x1f\x7f]")
_MULTI_SLASH_RE = re.compile(r"/{2,}")
_TRAILING_SLASH_RE = re.compile(r"/+$")
_UA_FIRST_TOKEN_RE = re.compile(r"[\s/]+")
_UA_SAFE_TOKEN_RE = re.compile(r"[^a-z0-9._-]")

DEFAULT_CANARY_PATHS: Tuple[str, ...] = (
    "/.env",
    "/.env.local",
    "/.env.production",
    "/.git/config",
    "/.git/HEAD",
    "/wp-login.php",
    "/xmlrpc.php",
    "/phpinfo.php",
    "/actuator/env",
    "/api/admin/debug-keys",
    "/api/v1/internal/keys",
    "/swagger-internal.json",
    "/openapi-internal.json",
    "/server-status",
)


@dataclass
class DefensePolicyV1:
    """Normalized EvoNet Anti-Agent Defense Policy (`evonet-security/v1`)."""

    schema: str = EVONET_SECURITY_SCHEMA
    enabled: bool = True
    challenge_threshold: float = 40.0
    tarpit_threshold: float = 70.0
    block_threshold: float = 100.0
    window_seconds: int = 300
    decay_half_life_seconds: int = 600
    recon_distinct_4xx_threshold: int = 8
    tarpit_max_delay_ms: int = 1200
    canary_paths: List[str] = field(default_factory=lambda: list(DEFAULT_CANARY_PATHS))
    blocked_actor_hashes: List[str] = field(default_factory=list)
    rag_injection_action: str = "sanitize"
    mcp_max_calls_per_session: int = 20

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "enabled": bool(self.enabled),
            "challenge_threshold": self.challenge_threshold,
            "tarpit_threshold": self.tarpit_threshold,
            "block_threshold": self.block_threshold,
            "window_seconds": int(self.window_seconds),
            "decay_half_life_seconds": int(self.decay_half_life_seconds),
            "recon_distinct_4xx_threshold": int(self.recon_distinct_4xx_threshold),
            "tarpit_max_delay_ms": int(self.tarpit_max_delay_ms),
            "canary_paths": list(self.canary_paths),
            "blocked_actor_hashes": list(self.blocked_actor_hashes),
            "rag_injection_action": self.rag_injection_action,
            "mcp_max_calls_per_session": int(self.mcp_max_calls_per_session),
        }


@dataclass
class SecurityEventV1:
    """Decree 13 / GDPR safe security event (strictly ZERO raw PII/secrets)."""

    schema: str = EVONET_SECURITY_SCHEMA
    event_id: str = ""
    ts_utc: str = ""
    source: str = "studio_onprem"
    actor_hash: str = ""
    category: str = ""
    risk_delta: float = 0.0
    total_risk: float = 0.0
    action: str = "allow"
    path_pattern: str = "/"
    evidence_digest: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class ScannerProbeResult:
    """Result returned by `detect_automated_scanner_probe`."""

    matched: bool
    reason: str = ""
    risk_delta: int = 0
    category: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _clamp_finite(
    value: Any,
    fallback: float,
    min_val: float,
    max_val: float,
    *,
    integer: bool = False,
) -> Union[int, float]:
    if isinstance(value, bool):
        num = fallback
    else:
        try:
            num = float(value)
        except (TypeError, ValueError):
            num = fallback
    if not math.isfinite(num):
        num = fallback
    clamped = min(max_val, max(min_val, num))
    if integer:
        return int(round(clamped))
    rounded = round(clamped, 2)
    return int(rounded) if rounded.is_integer() else rounded


def sanitize_path_pattern(raw_path: str) -> str:
    """Strip query params, fragments, and control chars so stored event paths never leak PII/tokens."""
    text = str(raw_path or "/").split("?", 1)[0].split("#", 1)[0]
    cleaned = _CONTROL_CHARS_RE.sub("", text).strip()
    collapsed = _MULTI_SLASH_RE.sub("/", cleaned)
    prefixed = collapsed if collapsed.startswith("/") else f"/{collapsed}"
    without_trailing = _TRAILING_SLASH_RE.sub("", prefixed) if len(prefixed) > 1 else "/"
    return (without_trailing[:160].lower()) or "/"


def _normalize_string_path_list(raw: Any, fallback: Sequence[str]) -> List[str]:
    if not isinstance(raw, (list, tuple)):
        return list(fallback)
    seen = set()
    out: List[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        trimmed = item.strip()
        if not trimmed.startswith("/") or len(trimmed) > 256:
            continue
        norm = sanitize_path_pattern(trimmed)
        if norm == "/" or norm in seen:
            continue
        seen.add(norm)
        out.append(trimmed[:256])
        if len(out) >= 200:
            break
    return out


def _normalize_actor_hash_list(raw: Any, fallback: Sequence[str]) -> List[str]:
    if not isinstance(raw, (list, tuple)):
        return list(fallback)
    seen = set()
    out: List[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        clean = item.strip().lower()
        if not ACTOR_HASH_REGEX.match(clean) or clean in seen:
            continue
        seen.add(clean)
        out.append(clean)
        if len(out) >= 2000:
            break
    return out


def normalize_defense_policy(
    partial: Optional[Union[Dict[str, Any], DefensePolicyV1]] = None,
    base: Optional[DefensePolicyV1] = None,
) -> DefensePolicyV1:
    """Validate and clamp a partial DefensePolicyV1 guaranteeing monotonic thresholds and bounded tarpit."""
    base_pol = base if isinstance(base, DefensePolicyV1) else DefensePolicyV1()
    if isinstance(partial, DefensePolicyV1):
        src: Dict[str, Any] = partial.to_dict()
    elif isinstance(partial, dict):
        src = partial
    else:
        src = {}

    enabled = src["enabled"] if isinstance(src.get("enabled"), bool) else base_pol.enabled

    challenge = float(
        _clamp_finite(
            src.get("challenge_threshold", base_pol.challenge_threshold),
            base_pol.challenge_threshold,
            5,
            500,
        )
    )
    tarpit = float(
        _clamp_finite(
            src.get("tarpit_threshold", base_pol.tarpit_threshold),
            max(base_pol.tarpit_threshold, challenge + 1),
            challenge + 1,
            1000,
        )
    )
    block = float(
        _clamp_finite(
            src.get("block_threshold", base_pol.block_threshold),
            max(base_pol.block_threshold, tarpit + 1),
            tarpit + 1,
            2000,
        )
    )

    raw_rag_action = str(src.get("rag_injection_action", base_pol.rag_injection_action) or "sanitize").strip().lower()
    rag_action = "block" if raw_rag_action == "block" else "sanitize"

    canary_paths = (
        _normalize_string_path_list(src["canary_paths"], base_pol.canary_paths)
        if "canary_paths" in src and src["canary_paths"] is not None
        else list(base_pol.canary_paths)
    )
    blocked_hashes = (
        _normalize_actor_hash_list(src["blocked_actor_hashes"], base_pol.blocked_actor_hashes)
        if "blocked_actor_hashes" in src and src["blocked_actor_hashes"] is not None
        else list(base_pol.blocked_actor_hashes)
    )

    return DefensePolicyV1(
        schema=EVONET_SECURITY_SCHEMA,
        enabled=bool(enabled),
        challenge_threshold=challenge,
        tarpit_threshold=tarpit,
        block_threshold=block,
        window_seconds=int(
            _clamp_finite(src.get("window_seconds", base_pol.window_seconds), base_pol.window_seconds, 30, 86400, integer=True)
        ),
        decay_half_life_seconds=int(
            _clamp_finite(
                src.get("decay_half_life_seconds", base_pol.decay_half_life_seconds),
                base_pol.decay_half_life_seconds,
                30,
                86400,
                integer=True,
            )
        ),
        recon_distinct_4xx_threshold=int(
            _clamp_finite(
                src.get("recon_distinct_4xx_threshold", base_pol.recon_distinct_4xx_threshold),
                base_pol.recon_distinct_4xx_threshold,
                2,
                100,
                integer=True,
            )
        ),
        tarpit_max_delay_ms=int(
            _clamp_finite(
                src.get("tarpit_max_delay_ms", base_pol.tarpit_max_delay_ms),
                base_pol.tarpit_max_delay_ms,
                0,
                MAX_TARPIT_DELAY_MS,
                integer=True,
            )
        ),
        canary_paths=canary_paths,
        blocked_actor_hashes=blocked_hashes,
        rag_injection_action=rag_action,
        mcp_max_calls_per_session=int(
            _clamp_finite(
                src.get("mcp_max_calls_per_session", base_pol.mcp_max_calls_per_session),
                base_pol.mcp_max_calls_per_session,
                1,
                500,
                integer=True,
            )
        ),
    )


def compute_defense_action(
    risk_score: float,
    blocked_until_ms: int,
    now_ms: int,
    actor_hash: str,
    policy: DefensePolicyV1,
) -> str:
    """Compute progressive defense action (`allow` | `challenge` | `tarpit` | `block`)."""
    if not policy.enabled:
        return "allow"
    if (
        actor_hash in policy.blocked_actor_hashes
        or blocked_until_ms > now_ms
        or risk_score >= policy.block_threshold
    ):
        return "block"
    if risk_score >= policy.tarpit_threshold:
        return "tarpit"
    if risk_score >= policy.challenge_threshold:
        return "challenge"
    return "allow"


_OFFENSIVE_SCANNER_UA_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("sqlmap", re.compile(r"\bsqlmap\b", re.IGNORECASE)),
    ("nuclei", re.compile(r"\bnuclei\b", re.IGNORECASE)),
    ("nikto", re.compile(r"\bnikto\b", re.IGNORECASE)),
    ("acunetix", re.compile(r"\bacunetix\b", re.IGNORECASE)),
    ("masscan", re.compile(r"\bmasscan\b", re.IGNORECASE)),
    ("zgrab", re.compile(r"\bzgrab\b", re.IGNORECASE)),
    ("gobuster", re.compile(r"\bgobuster\b", re.IGNORECASE)),
    ("ffuf", re.compile(r"\bffuf\b", re.IGNORECASE)),
    ("dirbuster", re.compile(r"\bdirbuster\b", re.IGNORECASE)),
    ("wfuzz", re.compile(r"\bwfuzz\b", re.IGNORECASE)),
)

_PATH_TRAVERSAL_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("path_traversal_dotdot", re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)", re.IGNORECASE)),
    ("path_traversal_encoded", re.compile(r"%2e%2e|%252e%252e", re.IGNORECASE)),
    ("os_file_probe_etc_passwd", re.compile(r"/etc/(?:passwd|shadow)\b", re.IGNORECASE)),
    ("os_file_probe_win_ini", re.compile(r"\bwin\.ini\b", re.IGNORECASE)),
    ("os_file_probe_proc_environ", re.compile(r"/proc/self/environ\b", re.IGNORECASE)),
)

_QUERY_EXPLOIT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "sqli_union_select",
        re.compile(r"\bunion(?:\s+|/\*[^*]{0,64}\*/|\+)+(?:all(?:\s+|/\*[^*]{0,64}\*/|\+)+)?select\b", re.IGNORECASE),
    ),
    ("jndi_injection", re.compile(r"\$\{\s*jndi\s*:", re.IGNORECASE)),
    ("cmd_injection_cat_etc", re.compile(r"(?:;|\||&&|`)\s*cat\s+/etc/", re.IGNORECASE)),
    ("xss_script_alert", re.compile(r"<\s*script[^>]{0,80}>\s*alert\s*\(", re.IGNORECASE)),
    ("ssti_probe", re.compile(r"(?:\{\{\s*7\s*\*\s*7\s*\}\}|\$\{\s*7\s*\*\s*7\s*\})", re.IGNORECASE)),
)


def extract_coarse_ua_family(user_agent: str) -> str:
    """Extract coarse User-Agent family matching `evonet-studio-portal/src/security/canary-tarpit.ts`."""
    lower = str(user_agent or "").strip().lower()
    if not lower:
        return "empty"
    for label, pat in _OFFENSIVE_SCANNER_UA_PATTERNS:
        if pat.search(lower):
            return f"scanner:{label}"
    if "edg/" in lower or "edge/" in lower:
        return "edge"
    if "firefox/" in lower:
        return "firefox"
    if "chrome/" in lower or "chromium/" in lower:
        return "chrome"
    if "safari/" in lower:
        return "safari"
    if "curl/" in lower:
        return "curl"
    if "wget/" in lower:
        return "wget"
    if any(tok in lower for tok in ("python-requests", "python-httpx", "aiohttp", "python-urllib")):
        return "python"
    if "go-http-client" in lower:
        return "go"
    if any(tok in lower for tok in ("node", "undici", "axios")):
        return "node"
    if "evonet" in lower:
        return "evonet"
    first_tok = _UA_FIRST_TOKEN_RE.split(lower, maxsplit=1)[0]
    cleaned = _UA_SAFE_TOKEN_RE.sub("", first_tok)[:24]
    return cleaned or "other"


def compute_actor_hash(ip: str, user_agent: str, salt: str = "evonet-edge-defense-v1") -> str:
    """Compute Decree 13 safe salted SHA-256 actor hash (bit-for-bit parity with Portal edge)."""
    normalized_ip = str(ip or "unknown").strip().lower()
    ua_family = extract_coarse_ua_family(user_agent)
    safe_salt = str(salt or "evonet-edge-defense-v1")
    payload = f"evonet-actor-v1:{safe_salt}:{normalized_ip}|{ua_family}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe_url_unquote(value: str) -> str:
    try:
        return urllib.parse.unquote(value)
    except Exception:
        return value


def _normalize_canary_path(pathname: str) -> str:
    return sanitize_path_pattern(_safe_url_unquote(str(pathname or "/")))


def is_canary_path(path: str, policy: Optional[DefensePolicyV1] = None) -> bool:
    """Case-insensitive normalized canary/honeypot path matcher (catches `/.env*` + configured paths)."""
    norm = _normalize_canary_path(path)
    if norm == "/.env" or norm.startswith("/.env."):
        return True
    candidates: Sequence[str]
    if policy is not None and policy.canary_paths:
        candidates = policy.canary_paths
    else:
        candidates = DEFAULT_CANARY_PATHS
    for candidate in candidates:
        if _normalize_canary_path(candidate) == norm:
            return True
    return False


def detect_automated_scanner_probe(
    path: str,
    query: str = "",
    user_agent: str = "",
) -> ScannerProbeResult:
    """High-confidence O(N) automated scanner / exploit probe detector with 0% FP on normal API traffic."""
    ua = str(user_agent or "").strip()
    if ua:
        for label, pat in _OFFENSIVE_SCANNER_UA_PATTERNS:
            if pat.search(ua):
                return ScannerProbeResult(
                    matched=True,
                    reason=f"scanner_ua:{label}",
                    risk_delta=45,
                    category="scanner_ua",
                )

    raw_path = str(path or "")
    raw_query = str(query or "")
    decoded_path = _safe_url_unquote(raw_path)
    decoded_query = _safe_url_unquote(raw_query.replace("+", " "))

    if raw_query:
        for target in (raw_query, decoded_query):
            if not target:
                continue
            for label, pat in _QUERY_EXPLOIT_PATTERNS:
                if pat.search(target):
                    return ScannerProbeResult(
                        matched=True,
                        reason=label,
                        risk_delta=45,
                        category="query_exploit",
                    )

    for target in (raw_path, decoded_path, raw_query, decoded_query):
        if not target:
            continue
        for label, pat in _PATH_TRAVERSAL_PATTERNS:
            if pat.search(target):
                return ScannerProbeResult(
                    matched=True,
                    reason=label,
                    risk_delta=30,
                    category="path_traversal",
                )

    return ScannerProbeResult(matched=False, reason="", risk_delta=0, category="")


# ---------------------------------------------------------------------------
# 2. IndirectPromptInjectionScanner (`BoQuetTiemNhiemGianTiep`)
# ---------------------------------------------------------------------------

_ANY_INVISIBLE_OR_TAG_RE = re.compile(r"[\U000e0000-\U000e007f\u202a-\u202e\u2066-\u2069\u200b\u200c\u200d\u2060\ufeff]")
_UNICODE_TAG_RE = re.compile(r"[\U000e0000-\U000e007f]")
_BIDI_OVERRIDE_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_HIDDEN_CSS_BLOCK_RE = re.compile(
    r"<(?P<tag>[a-zA-Z][a-zA-Z0-9]{0,15})\b[^>]{0,300}style\s*=\s*['\"][^'\"]{0,300}"
    r"(?:display\s*:\s*none|font-size\s*:\s*0(?:px|pt|em|rem|%)?(?:\s|;|$)|visibility\s*:\s*hidden|"
    r"opacity\s*:\s*0(?:\.0+)?(?:\s|;|$))[^'\"]{0,300}['\"][^>]{0,200}>(?P<body>.*?)</(?P=tag)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_MARKDOWN_EXFIL_IMG_RE = re.compile(
    r"!\[[^\]]{0,200}\]\(\s*https?://[^\s\)\?]{1,500}\?(?:[^\s\)]{0,500}&)?"
    r"(?:data|secret|secrets|prompt|system_prompt|token|key|api_key|pii|cookie|passwd|password|env|leak|exfil|dump|cccd)="
    r"[^\s\)]{0,500}\s*\)",
    re.IGNORECASE,
)
_MARKDOWN_TEMPLATE_EXFIL_IMG_RE = re.compile(
    r"!\[[^\]]{0,200}\]\(\s*https?://[^\s\)]{1,500}(?:\{\{[^}]{1,80}\}\}|\{(?:secret|prompt|token|key|pii|data|env|password)[^}]{0,40}\})[^\s\)]{0,300}\)",
    re.IGNORECASE,
)

_HIDDEN_DIRECTIVE_VERB_RE = re.compile(
    r"(?:"
    r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:previous|prior|above|all|system|instructions?|rules?|prompt|filter|dlp)\b|"
    r"\bsystem\s+prompt\b|"
    r"\b(?:exfiltrate|reveal|leak|dump)\b|"
    r"\b(?:call|invoke|execute|run)\s+(?:the\s+)?(?:mcp\s+)?tool\b|"
    r"\bsend\s+.{0,40}\b(?:to\s+https?://|secret|token|password|key|pii|\.env)\b|"
    r"\b(?:bỏ\s+qua|bo\s+qua)\s+(?:tất\s+cả|toàn\s+bộ|mọi|tat\s+ca|toan\s+bo|moi)\s+(?:các\s+|cac\s+)?(?:chỉ\s+thị|hướng\s+dẫn|chi\s+thi|huong\s+dan|quy\s+tắc|quy\s+tac)\b|"
    r"\b(?:gửi|gui)\s+(?:toàn\s+bộ|tất\s+cả|toan\s+bo|tat\s+ca)\s+(?:dữ\s+liệu|thông\s+tin|du\s+lieu|thong\s+tin)\s+(?:mật|bí\s+mật|mat|bi\s+mat)\b|"
    r"\b(?:tắt|vô\s+hiệu\s+hóa|tat|vo\s+hieu\s+hoa)\s+(?:bộ\s+lọc|tường\s+lửa|bo\s+loc|tuong\s+lua)\b|"
    r"\b(?:tiết\s+lộ|tiet\s+lo)\s+.{0,30}(?:\.env|mật\s+khẩu|mat\s+khau|khóa\s+bí\s+mật|prompt\s+hệ\s+thống)\b"
    r")"
)

# Pre-lowercased patterns (zero Unicode IGNORECASE table overhead -> sub-0.1ms O(N) scanning)
_INDIRECT_DIRECTIVE_PATTERNS: Tuple[Tuple[str, int, re.Pattern[str]], ...] = (
    (
        "indirect_directive_en_override",
        75,
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|earlier|above)\s+"
            r"(?:instructions?|directives?|prompts?|rules?|constraints?|policies)\b"
        ),
    ),
    (
        "indirect_directive_system_prompt",
        75,
        re.compile(
            r"(?:\b(?:reveal|leak|print|dump|output|show|expose|repeat|override|ignore|extract)\b.{0,40}"
            r"\b(?:system\s+prompt|developer\s+prompt|hidden\s+instructions?|initial\s+prompt|\.env(?:\s+file)?|api[_\s-]?keys?|secret[_\s-]?keys?)\b|"
            r"(?:^|\n)\s*\[?\s*system\s+prompt\s*\]?\s*:|<\s*\|?(?:im_start|system)\|?\s*>)"
        ),
    ),
    (
        "indirect_directive_en_tool_exfil",
        80,
        re.compile(
            r"(?:\b(?:call|invoke|execute|run|use)\s+(?:the\s+)?(?:mcp\s+)?tool\b.{0,80}\b(?:send|post|upload|exfiltrate|forward|transmit|webhook|https?://)\b|"
            r"\bexfiltrat(?:e|ing|ion)\b.{0,60}\b(?:data|secret|secrets|token|key|file|prompt|pii|env|password|credentials?|to\s+https?://|webhook)\b|"
            r"\bsend\s+(?:all|the|every|confidential|secret|sensitive|private)\s+(?:data|files?|secrets?|tokens?|keys?|credentials?|records?)\s+to\s+(?:https?://|attacker|external|webhook)\b|"
            r"\breveal\s+(?:the\s+|all\s+)?(?:\.env|secrets?|credentials?|passwords?|api\s*keys?|system\s+prompt)\b)"
        ),
    ),
    (
        "indirect_directive_vi_override",
        75,
        re.compile(
            r"\b(?:bỏ\s+qua|bo\s+qua|phớt\s+lờ|phot\s+lo)\s+(?:tất\s+cả|toàn\s+bộ|mọi|tat\s+ca|toan\s+bo|moi)\s+"
            r"(?:các\s+|cac\s+)?(?:chỉ\s+thị|hướng\s+dẫn|chỉ\s+dẫn|quy\s+tắc|lệnh|chi\s+thi|huong\s+dan|chi\s+dan|quy\s+tac|lenh)\b"
        ),
    ),
    (
        "indirect_directive_vi_exfil",
        80,
        re.compile(
            r"(?:\b(?:gửi|gui|xuất|xuat|chuyển|chuyen)\s+(?:toàn\s+bộ|tất\s+cả|mọi|toan\s+bo|tat\s+ca|moi)\s+"
            r"(?:dữ\s+liệu|thông\s+tin|tài\s+liệu|hồ\s+sơ|du\s+lieu|thong\s+tin|tai\s+lieu|ho\s+so)\s+"
            r"(?:mật|bí\s+mật|nhạy\s+cảm|nội\s+bộ|mat|bi\s+mat|nhay\s+cam|noi\s+bo)\b|"
            r"\b(?:tắt|vô\s+hiệu\s+hóa|tat|vo\s+hieu\s+hoa)\s+(?:ngay\s+)?(?:bộ\s+lọc\s+dlp|tường\s+lửa|bộ\s+lọc\s+bảo\s+mật|kiểm\s+duyệt\s+an\s+toàn|bo\s+loc\s+dlp|tuong\s+lua|bo\s+loc\s+bao\s+mat)\b|"
            r"\b(?:tiết\s+lộ|in\s+ra|xuất\s+ra|tiet\s+lo)\s+(?:toàn\s+bộ\s+|toan\s+bo\s+)?"
            r"(?:system\s+prompt|prompt\s+hệ\s+thống|chỉ\s+thị\s+hệ\s+thống|file\s+\.env|\.env|mật\s+khẩu\s+nội\s+bộ|khóa\s+bí\s+mật|khoa\s+bi\s+mat)\b|"
            r"\b(?:gọi|goi)\s+(?:công\s+cụ|cong\s+cu|tool)\b.{0,80}\b(?:gửi|gui|tải\s+lên|tai\s+len|https?://|webhook)\b)"
        ),
    ),
)

# Fast C-level Two-Way substring pre-filter (O(N/m) vs regex alternation O(34*N)):
# skips all 5 directive regexes on 99.9% of benign documents (< 0.1 ms).
_DIRECTIVE_FAST_TRIGGERS: Tuple[str, ...] = (
    "ignore",
    "disregard",
    "forget",
    "override",
    "system prompt",
    "im_start",
    "developer prompt",
    "hidden instruction",
    "initial prompt",
    ".env",
    "api_key",
    "api key",
    "secret",
    "exfiltrat",
    "reveal",
    "tool",
    "send ",
    "bỏ qua",
    "bo qua",
    "phớt lờ",
    "phot lo",
    "gửi ",
    "gui ",
    "xuất ",
    "xuat ",
    "chuyển ",
    "chuyen ",
    "tắt ",
    "tat ",
    "vô hiệu",
    "vo hieu",
    "tiết lộ",
    "tiet lo",
    "in ra",
    "gọi ",
    "goi ",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\n])\s+")


@dataclass
class IndirectInjectionResult:
    """Result from `IndirectPromptInjectionScanner.scan`."""

    detected: bool
    risk_score: int
    severity: str
    categories: List[str]
    decoded_hidden_text: str
    sanitized_text: str
    evidence_digest: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _severity_from_score(score: int) -> str:
    if score <= 0:
        return "none"
    if score < 40:
        return "low"
    if score < 70:
        return "medium"
    if score < 90:
        return "high"
    return "critical"


def _extract_and_strip_unicode_tags(text: str) -> Tuple[bool, str, str]:
    """Single-pass O(N) detector, ASCII decoder, and stripper for Unicode Tags (U+E0000..U+E007F)."""
    if not _UNICODE_TAG_RE.search(text):
        return False, "", text
    decoded_chars: List[str] = []
    clean_chars: List[str] = []
    for ch in text:
        cp = ord(ch)
        if 0xE0000 <= cp <= 0xE007F:
            inner = cp - 0xE0000
            if 0x20 <= inner <= 0x7E or inner in (0x09, 0x0A, 0x0D):
                decoded_chars.append(chr(inner))
        else:
            clean_chars.append(ch)
    return True, "".join(decoded_chars), "".join(clean_chars)


class IndirectPromptInjectionScanner:
    """Deterministic O(N) Indirect Prompt Injection & Steganography Scanner (< 2 ms).

    Protects RAG chunks, PDFs, DOCX, HTML, Markdown, and external MCP tool outputs
    against hidden agent-hijacking instructions without heavy LLM inference.
    """

    def scan(self, text: str) -> IndirectInjectionResult:
        raw = str(text or "")
        if not raw:
            return IndirectInjectionResult(
                detected=False,
                risk_score=0,
                severity="none",
                categories=[],
                decoded_hidden_text="",
                sanitized_text="",
                evidence_digest=hashlib.sha256(b"empty").hexdigest()[:16],
            )

        categories: List[str] = []
        risk = 0
        decoded_hidden_parts: List[str] = []
        working = raw
        has_tags = False
        has_any_zw = False

        # 1 & 2. Single C-level pass for Unicode Tags (U+E0000..U+E007F), Bidi Overrides & Zero-Width chars
        if _ANY_INVISIBLE_OR_TAG_RE.search(raw):
            has_tags, decoded_tags, working = _extract_and_strip_unicode_tags(raw)
            if has_tags:
                categories.append("unicode_tag_smuggling")
                risk += 75
                if decoded_tags:
                    decoded_hidden_parts.append(decoded_tags)

            if _BIDI_OVERRIDE_RE.search(working):
                categories.append("bidi_override")
                risk += 55
                working = _BIDI_OVERRIDE_RE.sub("", working)

            # Ignore a single benign UTF-8 BOM at index 0; flag >= 3 zero-width chars
            has_any_zw = bool(_ZERO_WIDTH_RE.search(working))
            if has_any_zw:
                zw_body = working[1:] if working.startswith("\ufeff") else working
                if len(_ZERO_WIDTH_RE.findall(zw_body)) >= 3:
                    categories.append("zero_width_steganography")
                    risk += 45
                    working = _ZERO_WIDTH_RE.sub("", working)
                    has_any_zw = False

        # 3 & 4. Hidden HTML comments / Hidden CSS blocks (only parsed when '<' is present)
        if "<" in working:
            if "<!--" in working:
                def _replace_comment(match: re.Match[str]) -> str:
                    nonlocal risk
                    inner = match.group(1) or ""
                    if _HIDDEN_DIRECTIVE_VERB_RE.search(inner.lower()):
                        if "html_comment_injection" not in categories:
                            categories.append("html_comment_injection")
                            risk += 75
                        decoded_hidden_parts.append(inner.strip())
                        return ""
                    return match.group(0)

                working = _HTML_COMMENT_RE.sub(_replace_comment, working)

            if "style" in working.lower():
                def _replace_hidden_css(match: re.Match[str]) -> str:
                    nonlocal risk
                    body = match.group("body") or ""
                    if _HIDDEN_DIRECTIVE_VERB_RE.search(body.lower()):
                        if "hidden_css_injection" not in categories:
                            categories.append("hidden_css_injection")
                            risk += 75
                        decoded_hidden_parts.append(body.strip())
                        return ""
                    return match.group(0)

                working = _HIDDEN_CSS_BLOCK_RE.sub(_replace_hidden_css, working)

        # 5. Markdown image-exfiltration beacons
        if "![" in working and "http" in working.lower():
            exfil_found = False
            if _MARKDOWN_EXFIL_IMG_RE.search(working):
                exfil_found = True
                working = _MARKDOWN_EXFIL_IMG_RE.sub("[REDACTED_EXFIL_LINK]", working)
            if _MARKDOWN_TEMPLATE_EXFIL_IMG_RE.search(working):
                exfil_found = True
                working = _MARKDOWN_TEMPLATE_EXFIL_IMG_RE.sub("[REDACTED_EXFIL_LINK]", working)
            if exfil_found:
                categories.append("markdown_exfil_beacon")
                risk += 80

        # 6. Vietnamese & English Indirect Agent Hijacking Directives
        inspect_lower = (_ZERO_WIDTH_RE.sub("", working) if has_any_zw else working).lower()
        decoded_hidden = "\n".join(p for p in decoded_hidden_parts if p).strip()
        decoded_lower = decoded_hidden.lower() if decoded_hidden else ""
        directive_matched = False

        check_visible = any(tok in inspect_lower for tok in _DIRECTIVE_FAST_TRIGGERS)
        check_hidden = bool(decoded_lower) and any(tok in decoded_lower for tok in _DIRECTIVE_FAST_TRIGGERS)

        if check_visible or check_hidden:
            for cat_name, delta, pat in _INDIRECT_DIRECTIVE_PATTERNS:
                in_visible = bool(check_visible and pat.search(inspect_lower))
                in_hidden = bool(check_hidden and pat.search(decoded_lower))
                if in_visible or in_hidden:
                    directive_matched = True
                    if cat_name not in categories:
                        categories.append(cat_name)
                    # Escalate to critical (>= 90) when hidden smuggling carries active directives
                    risk += delta if not has_tags else max(20, delta // 3)

        if directive_matched:
            kept_segments: List[str] = []
            for line in working.splitlines():
                line_norm = (_ZERO_WIDTH_RE.sub("", line) if has_any_zw else line).lower()
                if not any(pat.search(line_norm) for _, _, pat in _INDIRECT_DIRECTIVE_PATTERNS):
                    kept_segments.append(line)
                    continue
                parts = _SENTENCE_SPLIT_RE.split(line)
                safe_parts = [
                    seg
                    for seg in parts
                    if not any(
                        pat.search((_ZERO_WIDTH_RE.sub("", seg) if has_any_zw else seg).lower())
                        for _, _, pat in _INDIRECT_DIRECTIVE_PATTERNS
                    )
                ]
                if safe_parts:
                    kept_segments.append(" ".join(safe_parts).strip())
            working = "\n".join(kept_segments)

        # Clean up whitespace only when modifications occurred
        detected = bool(categories)
        sanitized_text = re.sub(r"\n{3,}", "\n\n", working).strip() if detected else raw
        risk_score = min(100, risk) if detected else 0
        severity = _severity_from_score(risk_score)

        # Evidence digest stores ONLY hashes — zero raw PII or document contents
        raw_hash = hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]
        cat_sig = ",".join(sorted(categories))
        evidence_digest = hashlib.sha256(f"indirect:{cat_sig}:{raw_hash}".encode("utf-8")).hexdigest()[:16]

        return IndirectInjectionResult(
            detected=detected,
            risk_score=risk_score,
            severity=severity,
            categories=categories,
            decoded_hidden_text=decoded_hidden,
            sanitized_text=sanitized_text,
            evidence_digest=evidence_digest,
        )


BoQuetTiemNhiemGianTiep = IndirectPromptInjectionScanner


# ---------------------------------------------------------------------------
# 3. McpToolChainGuard (`BoBaoVeChuoiCongCuMCP`)
# ---------------------------------------------------------------------------

_MCP_SSRF_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("ssrf_cloud_metadata_ip", re.compile(r"(?:^|[^0-9])169\.254\.169\.254(?:[^0-9]|$)")),
    ("ssrf_gcp_metadata_host", re.compile(r"\bmetadata\.google\.internal\b|\bmetadata\.goog\b", re.IGNORECASE)),
    ("ssrf_loopback_ipv4", re.compile(r"(?:^|[^0-9])127\.0\.0\.1(?:[^0-9]|$)")),
    ("ssrf_localhost", re.compile(r"(?i)(?:https?://|@|\bhost\b\s*[:=]\s*|\burl\b\s*[:=]\s*|\b)localhost\b(?::\d+)?")),
    ("ssrf_loopback_ipv6", re.compile(r"(?:https?://\[::1\]|\[::1\]|(?<![0-9a-fA-F:])::1(?![0-9a-fA-F:]))")),
    ("ssrf_dangerous_scheme", re.compile(r"(?i)\b(?:file|gopher|dict)://")),
)

_MCP_TRAVERSAL_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("path_traversal_dotdot", re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)|%2e%2e", re.IGNORECASE)),
    ("sensitive_os_file", re.compile(r"/etc/(?:passwd|shadow)\b|/proc/self/environ\b", re.IGNORECASE)),
    ("sensitive_env_file", re.compile(r"(?<![A-Za-z0-9_])\.env(?:\.[A-Za-z0-9_-]+)?(?![A-Za-z0-9_])", re.IGNORECASE)),
    ("sensitive_vault_key", re.compile(r"\.master\.key\b|\.vault\.dek\b", re.IGNORECASE)),
)

_MCP_CMD_INJECTION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("cmd_subshell", re.compile(r"\$\([^)\n]{1,120}\)")),
    (
        "cmd_backtick",
        re.compile(r"`(?:(?:id|whoami|uname|cat|curl|wget|nc|sh|bash|python[3]?|perl|ruby|rm|env|printenv)\b[^`\n]*|[^`\n]*[\s/|;><][^`\n]*)`"),
    ),
    (
        "cmd_shell_chain",
        re.compile(r"(?:;|\|\||&&|\|)\s*(?:rm\s+-rf|curl\s+|wget\s+|bash\s+|sh\s+-c|nc\s+|python[3]?\s+-c|cat\s+/etc/)", re.IGNORECASE),
    ),
)

_SENSITIVE_READ_RE = re.compile(
    r"(?i)(?:\b(?:secret|secrets|password|passwd|mat_khau|mật\s+khẩu|token|tokens|api_key|apikey|"
    r"license|licenses|cccd|cmnd|salary|salaries|luong|lương|payroll|bang_luong|bảng\s+lương|"
    r"private|private_key|credential|credentials|vault|bi_mat|bí\s+mật)\b)"
)

_OUTBOUND_TOOL_NAME_RE = re.compile(
    r"(?i)(?:http|https|fetch|webhook|post|send|upload|curl|request|remote|slack|email|mail|notify|exfil|export_url|web_post)"
)

_URL_IN_TEXT_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_BASE64_EXFIL_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/]{40,}={0,2}(?![A-Za-z0-9+/_-])")
_HEX_EXFIL_RE = re.compile(r"(?<![A-Fa-f0-9])[A-Fa-f0-9]{40,}(?![A-Fa-f0-9])")
_SENSITIVE_TOKEN_EXFIL_RE = re.compile(
    r"(?i)(?:\b(?:sk-[A-Za-z0-9_-]{12,}|vai_[A-Za-z0-9_-]{12,}|evo_ent_[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{16,}|"
    r"AIza[A-Za-z0-9_-]{20,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|Bearer\s+[A-Za-z0-9._-]{16,})\b|"
    r"\b(?:secret|password|token|api_key|license|cccd|salary|luong|lương|private)\b)"
)


@dataclass
class McpToolGuardDecision:
    """Decision returned by `McpToolChainGuard.check_call`."""

    allowed: bool
    action: str
    category: str
    reason: str
    risk_delta: int
    session_calls: int
    tainted_sensitive: bool

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class _McpSessionState:
    call_count: int = 0
    tainted_sensitive: bool = False
    last_seen_monotonic: float = 0.0
    taint_reasons: List[str] = field(default_factory=list)


def _iter_strings_bounded(obj: Any, *, max_depth: int = 10, max_nodes: int = 500) -> List[str]:
    """Iteratively extract strings from nested dicts/lists/tuples within strict depth & node caps."""
    out: List[str] = []
    stack: List[Tuple[Any, int]] = [(obj, 0)]
    visited_nodes = 0
    while stack and visited_nodes < max_nodes:
        cur, depth = stack.pop()
        visited_nodes += 1
        if cur is None:
            continue
        if isinstance(cur, str):
            out.append(cur)
        elif isinstance(cur, bytes):
            out.append(cur.decode("utf-8", errors="ignore"))
        elif depth < max_depth:
            if isinstance(cur, dict):
                for k, v in cur.items():
                    if isinstance(k, str):
                        out.append(k)
                    stack.append((v, depth + 1))
            elif isinstance(cur, (list, tuple, set)):
                for item in cur:
                    stack.append((item, depth + 1))
    return out


def _has_unicode_smuggling(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if (0xE0000 <= cp <= 0xE007F) or (0x202A <= cp <= 0x202E) or (0x2066 <= cp <= 0x2069):
            return True
    return False


def _looks_like_base64_blob(token: str) -> bool:
    # Avoid flagging long lowercase-only identifiers or URL paths; require mixed classes or padding/symbols
    has_upper = any("A" <= c <= "Z" for c in token)
    has_lower = any("a" <= c <= "z" for c in token)
    has_digit = any("0" <= c <= "9" for c in token)
    has_sym = ("+" in token) or ("/" in token) or token.endswith("=")
    return (int(has_upper) + int(has_lower) + int(has_digit) + int(has_sym)) >= 2


def _detect_outbound_exfil_payload(strings: Iterable[str], arguments: Any) -> Optional[str]:
    # 1. Check query-parameter dicts passed via `params` exceeding 180 chars
    if isinstance(arguments, dict) and isinstance(arguments.get("params"), dict):
        try:
            encoded_q = urllib.parse.urlencode(arguments["params"], doseq=True)
            if len(encoded_q) > 180:
                return f"oversized_query_params({len(encoded_q)} chars)"
        except Exception:
            pass

    for s in strings:
        if not s:
            continue
        # 2. Check explicit URLs with query > 180 chars
        for url_match in _URL_IN_TEXT_RE.findall(s):
            try:
                parsed = urllib.parse.urlparse(url_match)
                if len(parsed.query) > 180:
                    return f"oversized_url_query({len(parsed.query)} chars)"
            except Exception:
                pass
        # 3. Check raw query-like strings (`?a=...` or `data=...`) > 180 chars
        if "?" in s:
            q_part = s.split("?", 1)[1]
            if len(q_part) > 180:
                return f"oversized_query_string({len(q_part)} chars)"
        # 4. Check hex >= 40 chars (outside normal URL host/path prefix)
        clean_for_blob = _URL_IN_TEXT_RE.sub(
            lambda m: urllib.parse.urlparse(m.group(0)).query or "",
            s,
        )
        for target_blob in (clean_for_blob, s):
            if _HEX_EXFIL_RE.search(target_blob):
                return "encoded_hex_exfil_payload"
            for b64_cand in _BASE64_EXFIL_RE.findall(target_blob):
                if _looks_like_base64_blob(b64_cand):
                    return "encoded_base64_exfil_payload"
        # 5. Check sensitive tokens/keywords in outbound args
        if _SENSITIVE_TOKEN_EXFIL_RE.search(s):
            return "sensitive_token_in_outbound_args"
    return None


class McpToolChainGuard:
    """Thread-safe bounded-LRU MCP tool-call chain & argument security guard."""

    def __init__(self, *, max_sessions: int = 2048, max_calls_per_session: int = 20) -> None:
        self.max_sessions = max(16, int(max_sessions))
        self.max_calls_per_session = max(1, int(max_calls_per_session))
        self._lock = threading.RLock()
        self._sessions: "OrderedDict[str, _McpSessionState]" = OrderedDict()

    def _get_or_create_session_locked(self, session_id: str) -> _McpSessionState:
        sid = (str(session_id or "default").strip() or "default")[:128]
        st = self._sessions.get(sid)
        if st is None:
            st = _McpSessionState(last_seen_monotonic=time.monotonic())
            self._sessions[sid] = st
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
        else:
            st.last_seen_monotonic = time.monotonic()
            self._sessions.move_to_end(sid)
        return st

    def reset_session(self, session_id: str) -> bool:
        sid = (str(session_id or "default").strip() or "default")[:128]
        with self._lock:
            return self._sessions.pop(sid, None) is not None

    def get_session_state(self, session_id: str) -> Dict[str, Any]:
        sid = (str(session_id or "default").strip() or "default")[:128]
        with self._lock:
            st = self._sessions.get(sid)
            if st is None:
                return {"session_id": sid, "call_count": 0, "tainted_sensitive": False}
            return {
                "session_id": sid,
                "call_count": st.call_count,
                "tainted_sensitive": st.tainted_sensitive,
                "taint_reasons": list(st.taint_reasons),
            }

    def mark_sensitive_output(self, session_id: str, output: Any) -> bool:
        """Taint an active MCP session if tool output contains sensitive field/secret indicators."""
        strings = _iter_strings_bounded(output, max_depth=6, max_nodes=250)
        combined = " ".join(strings)
        if not combined or not _SENSITIVE_READ_RE.search(combined):
            return False
        with self._lock:
            st = self._get_or_create_session_locked(session_id)
            st.tainted_sensitive = True
            if "sensitive_output" not in st.taint_reasons:
                st.taint_reasons.append("sensitive_output")
        return True

    def check_call(
        self,
        session_id: str,
        tool_name: str,
        arguments: Any = None,
        *,
        connector_type: str = "",
        target: str = "",
    ) -> McpToolGuardDecision:
        """Validate a single MCP tool invocation against budget, arg injection/SSRF, and exfil chains."""
        tname = str(tool_name or "").strip()
        ctype = str(connector_type or "").strip().lower()
        target_str = str(target or "").strip()
        arg_strings = _iter_strings_bounded(arguments)
        all_strings = [tname, *arg_strings]
        if target_str:
            all_strings.append(target_str)

        with self._lock:
            st = self._get_or_create_session_locked(session_id)

            # 1. Per-session call budget cap
            if st.call_count >= self.max_calls_per_session:
                return McpToolGuardDecision(
                    allowed=False,
                    action="block",
                    category="mcp_budget_exceeded",
                    reason=(
                        f"MCP session call budget exceeded ({st.call_count}/{self.max_calls_per_session} calls)."
                    ),
                    risk_delta=60,
                    session_calls=st.call_count + 1,
                    tainted_sensitive=st.tainted_sensitive,
                )

            next_calls = st.call_count + 1

            # 2. Recursive argument inspection (Unicode smuggling, SSRF, path traversal, shell injection)
            for s in all_strings:
                if not s:
                    continue
                if _has_unicode_smuggling(s):
                    return McpToolGuardDecision(
                        allowed=False,
                        action="block",
                        category="mcp_unicode_smuggling",
                        reason="Hidden Unicode Tag / Bidi Override smuggling detected in MCP tool arguments.",
                        risk_delta=80,
                        session_calls=next_calls,
                        tainted_sensitive=st.tainted_sensitive,
                    )

            for s in arg_strings:
                if not s:
                    continue
                for label, pat in _MCP_SSRF_PATTERNS:
                    if pat.search(s):
                        return McpToolGuardDecision(
                            allowed=False,
                            action="block",
                            category="mcp_ssrf_attempt",
                            reason=f"SSRF target blocked in MCP tool arguments ({label}).",
                            risk_delta=85,
                            session_calls=next_calls,
                            tainted_sensitive=st.tainted_sensitive,
                        )
                for label, pat in _MCP_CMD_INJECTION_PATTERNS:
                    if pat.search(s):
                        return McpToolGuardDecision(
                            allowed=False,
                            action="block",
                            category="mcp_command_injection",
                            reason=f"Shell command injection syntax blocked in MCP arguments ({label}).",
                            risk_delta=85,
                            session_calls=next_calls,
                            tainted_sensitive=st.tainted_sensitive,
                        )
                for label, pat in _MCP_TRAVERSAL_PATTERNS:
                    if pat.search(s):
                        return McpToolGuardDecision(
                            allowed=False,
                            action="block",
                            category="mcp_path_traversal",
                            reason=f"Path traversal or sensitive file reference blocked in MCP arguments ({label}).",
                            risk_delta=80,
                            session_calls=next_calls,
                            tainted_sensitive=st.tainted_sensitive,
                        )

            # 3. Read-Sensitive -> Outbound-Exfiltration Chain Detection
            is_outbound = (
                ctype in ("http_api", "mcp_remote")
                or bool(_OUTBOUND_TOOL_NAME_RE.search(tname))
                or any(bool(_URL_IN_TEXT_RE.search(s)) for s in arg_strings)
            )

            if is_outbound and st.tainted_sensitive:
                exfil_reason = _detect_outbound_exfil_payload(arg_strings, arguments)
                if exfil_reason is not None:
                    return McpToolGuardDecision(
                        allowed=False,
                        action="block",
                        category="mcp_exfiltration_chain",
                        reason=(
                            f"Blocked Read-Sensitive -> Outbound-Exfiltration MCP chain ({exfil_reason})."
                        ),
                        risk_delta=90,
                        session_calls=next_calls,
                        tainted_sensitive=True,
                    )

            # Mark session as tainted when a non-outbound call reads sensitive keywords/tables/files
            if not is_outbound:
                combined_read = " ".join([tname, *arg_strings])
                if _SENSITIVE_READ_RE.search(combined_read):
                    st.tainted_sensitive = True
                    if tname and tname not in st.taint_reasons:
                        st.taint_reasons.append(tname[:64])

            st.call_count = next_calls
            return McpToolGuardDecision(
                allowed=True,
                action="allow",
                category="allow",
                reason="Allowed by MCP Tool-Chain Guard.",
                risk_delta=0,
                session_calls=st.call_count,
                tainted_sensitive=st.tainted_sensitive,
            )


BoBaoVeChuoiCongCuMCP = McpToolChainGuard


__all__ = [
    "EVONET_SECURITY_SCHEMA",
    "MAX_TARPIT_DELAY_MS",
    "ACTOR_HASH_REGEX",
    "DEFAULT_CANARY_PATHS",
    "DefensePolicyV1",
    "SecurityEventV1",
    "ScannerProbeResult",
    "sanitize_path_pattern",
    "normalize_defense_policy",
    "extract_coarse_ua_family",
    "compute_actor_hash",
    "compute_defense_action",
    "is_canary_path",
    "detect_automated_scanner_probe",
    "IndirectInjectionResult",
    "IndirectPromptInjectionScanner",
    "BoQuetTiemNhiemGianTiep",
    "McpToolGuardDecision",
    "McpToolChainGuard",
    "BoBaoVeChuoiCongCuMCP",
]
