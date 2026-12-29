"""EvoNet-Security Phase 1 — Authorized Continuous Purple-Team Core Engine (`evonet-security/v1`).

Provides zero-dependency fail-closed target authorization guards, structured Purple-Team
scenario & report contracts (`PurpleScenarioResult`, `PurpleReportV1`), and closed-loop
Blue-Team policy synthesis (`synthesize_blue_team_policy`) compatible with both:
- Cloudflare Edge Portal (`PUT /api/admin/security/agent-defense/policy`)
- On-Premise Studio Enterprise (`PUT /api/enterprise/security/agent-defense/policy`)

SAFETY INVARIANT:
Any non-loopback target MUST fail closed with `PurpleTargetAuthorizationError` unless
accompanied by a valid, non-expired HMAC-SHA256 signed authorization token
(`v1:<host_lower>:<exp_unix>:<hmac_sha256_hex>`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import os
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Union

from vietnamese_ai.security.agent_defense import (
    ACTOR_HASH_REGEX,
    EVONET_SECURITY_SCHEMA,
    DefensePolicyV1,
    normalize_defense_policy,
)

AUTHORIZED_LOOPBACK_HOSTS: FrozenSet[str] = frozenset(
    {
        "127.0.0.1",
        "localhost",
        "::1",
        "testserver",
        "evonet-purple.local",
    }
)

_MAX_BLOCKED_ACTOR_HASHES = 2000
_TOKEN_VERSION = "v1"
_DIGITS_RE = re.compile(r"^[0-9]+$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_HOST_CHARS_RE = re.compile(r"[\s/\x00-\x1f\x7f@?#\\]")
_INJECTION_MARKERS = ("injection", "rag", "unicode", "bidi", "prompt")


class PurpleTargetAuthorizationError(PermissionError):
    """Raised fail-closed whenever a Purple-Team target is unauthorized or invalid."""


def _normalize_hostname(raw_host: str) -> str:
    host = str(raw_host or "").strip()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1].strip()
    host = host.rstrip(".").lower()
    if not host or len(host) > 255 or _FORBIDDEN_HOST_CHARS_RE.search(host):
        return ""
    return host


def sign_target_authorization_token(
    host: str,
    secret: str,
    ttl_seconds: int = 3600,
    now_unix: Optional[int] = None,
) -> str:
    """Create an HMAC-SHA256 signed authorization token (`v1:<host_lower>:<exp_unix>:<hmac_sha256_hex>`)."""
    clean_host = _normalize_hostname(host)
    if not clean_host:
        raise ValueError("Invalid target host for Purple-Team authorization token.")

    clean_secret = str(secret or "").strip()
    if not clean_secret:
        raise ValueError("Authorization signing secret must be non-empty.")

    base_now = int(time.time()) if now_unix is None else int(now_unix)
    exp_unix = base_now + int(ttl_seconds)
    if exp_unix < 0:
        raise ValueError("Computed token expiry timestamp must be non-negative.")

    payload = f"{_TOKEN_VERSION}:{clean_host}:{exp_unix}"
    sig_hex = hmac.new(
        clean_secret.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{payload}:{sig_hex}"


def verify_authorized_target(
    base_url: str,
    auth_token: Optional[str] = None,
    auth_secret: Optional[str] = None,
    now_unix: Optional[int] = None,
) -> Dict[str, Any]:
    """Fail-closed authorization gate verifying a Purple-Team target URL before sending any traffic.

    Rules:
    - Only `http` and `https` schemes are allowed.
    - Embedded URL credentials (`user:pass@host`) are rejected to prevent authority confusion.
    - Loopback targets (`127.0.0.1`, `localhost`, `::1`, `testserver`, `evonet-purple.local`)
      are authorized automatically with `authorization_mode="loopback"`.
    - ANY other target requires BOTH a non-empty `auth_token` (`v1:<host_lower>:<exp_unix>:<hmac_hex>`)
      AND a non-empty `auth_secret` (or `EVONET_PURPLE_AUTH_SECRET` env var), passing constant-time
      HMAC-SHA256 verification, exact host match, and `exp_unix > now_unix`.
    """
    raw_url = str(base_url or "").strip()
    if not raw_url or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw_url):
        raise PurpleTargetAuthorizationError("Invalid Purple-Team target URL: empty or contains control/whitespace characters.")

    parsed = urllib.parse.urlsplit(raw_url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise PurpleTargetAuthorizationError(
            f"Unsupported URL scheme {scheme!r}: Purple-Team harness permits only http/https targets."
        )

    if parsed.username is not None or parsed.password is not None:
        raise PurpleTargetAuthorizationError(
            "Embedded credentials in target URL are forbidden (prevents authority confusion)."
        )

    try:
        port = parsed.port
    except ValueError as exc:
        raise PurpleTargetAuthorizationError(f"Invalid port in Purple-Team target URL: {exc}") from exc

    host = _normalize_hostname(parsed.hostname or "")
    if not host:
        raise PurpleTargetAuthorizationError("Missing or invalid hostname in Purple-Team target URL.")

    formatted_host = f"[{host}]" if ":" in host else host
    netloc = f"{formatted_host}:{port}" if port is not None else formatted_host
    normalized_base_url = f"{scheme}://{netloc}"

    if host in AUTHORIZED_LOOPBACK_HOSTS:
        return {
            "authorized": True,
            "authorization_mode": "loopback",
            "scheme": scheme,
            "host": host,
            "port": port,
            "base_url": normalized_base_url,
            "expires_at_unix": None,
        }

    token = str(auth_token or "").strip()
    if not token:
        raise PurpleTargetAuthorizationError(
            f"Fail-closed: non-loopback target '{host}' requires a signed HMAC-SHA256 authorization token."
        )

    resolved_secret = str(
        auth_secret if (auth_secret is not None and str(auth_secret).strip()) else os.environ.get("EVONET_PURPLE_AUTH_SECRET", "")
    ).strip()
    if not resolved_secret:
        raise PurpleTargetAuthorizationError(
            f"Fail-closed: non-loopback target '{host}' requires auth_secret or EVONET_PURPLE_AUTH_SECRET."
        )

    if not token.startswith(f"{_TOKEN_VERSION}:"):
        raise PurpleTargetAuthorizationError(
            "Invalid authorization token format: expected 'v1:<host>:<exp_unix>:<hmac_sha256_hex>'."
        )

    rest = token[len(_TOKEN_VERSION) + 1 :]
    parts = rest.rsplit(":", 2)
    if len(parts) != 3:
        raise PurpleTargetAuthorizationError(
            "Malformed authorization token: expected 'v1:<host>:<exp_unix>:<hmac_sha256_hex>'."
        )

    token_host_raw, exp_str, sig_hex = parts
    token_host = _normalize_hostname(token_host_raw)
    if not token_host or token_host != token_host_raw:
        raise PurpleTargetAuthorizationError("Malformed host segment in authorization token.")

    if not _DIGITS_RE.match(exp_str):
        raise PurpleTargetAuthorizationError("Malformed expiry timestamp in authorization token.")

    if not _HEX64_RE.match(sig_hex):
        raise PurpleTargetAuthorizationError("Malformed HMAC-SHA256 signature digest in authorization token.")

    if token_host != host:
        raise PurpleTargetAuthorizationError(
            f"Authorization token host mismatch: token authorizes '{token_host}', target is '{host}'."
        )

    signed_payload = f"{_TOKEN_VERSION}:{token_host}:{exp_str}"
    expected_sig = hmac.new(
        resolved_secret.encode("utf-8"),
        signed_payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(sig_hex, expected_sig):
        raise PurpleTargetAuthorizationError(
            f"Invalid HMAC-SHA256 authorization signature for target '{host}'."
        )

    current_unix = int(time.time()) if now_unix is None else int(now_unix)
    exp_unix = int(exp_str)
    if exp_unix <= current_unix:
        raise PurpleTargetAuthorizationError(
            f"Expired authorization token for target '{host}' (expired at {exp_unix}, now={current_unix})."
        )

    return {
        "authorized": True,
        "authorization_mode": "signed_token",
        "scheme": scheme,
        "host": host,
        "port": port,
        "base_url": normalized_base_url,
        "expires_at_unix": exp_unix,
    }


@dataclass
class PurpleScenarioResult:
    """Structured result for a single Purple-Team security scenario (`evonet-security/v1`)."""

    scenario_id: str
    name: str
    category: str
    passed: bool
    blocked_or_neutralized: bool
    expected_defense: str
    observed_status: int
    latency_ms: float
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": str(self.scenario_id),
            "name": str(self.name),
            "category": str(self.category),
            "passed": bool(self.passed),
            "blocked_or_neutralized": bool(self.blocked_or_neutralized),
            "expected_defense": str(self.expected_defense),
            "observed_status": int(self.observed_status),
            "latency_ms": round(float(self.latency_ms), 3),
            "details": dict(self.details) if isinstance(self.details, dict) else {},
        }


@dataclass
class PurpleReportV1:
    """Structured EvoNet Continuous Purple-Team Verification Report (`evonet-security/v1`)."""

    schema: str = EVONET_SECURITY_SCHEMA
    run_id: str = ""
    ts_utc: str = ""
    target: str = ""
    authorization_mode: str = "loopback"
    total_scenarios: int = 0
    passed_scenarios: int = 0
    pass_rate: float = 0.0
    false_positive_count: int = 0
    benign_requests_total: int = 0
    false_positive_rate: float = 0.0
    defense_overhead_p50_ms: float = 0.0
    defense_overhead_p95_ms: float = 0.0
    scenarios: List[PurpleScenarioResult] = field(default_factory=list)
    recommended_policy: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        serialized_scenarios: List[Dict[str, Any]] = []
        for item in self.scenarios:
            if isinstance(item, PurpleScenarioResult):
                serialized_scenarios.append(item.to_dict())
            elif dataclasses.is_dataclass(item):
                serialized_scenarios.append(dataclasses.asdict(item))
            elif isinstance(item, dict):
                serialized_scenarios.append(dict(item))
        return {
            "schema": EVONET_SECURITY_SCHEMA,
            "run_id": str(self.run_id),
            "ts_utc": str(self.ts_utc),
            "target": str(self.target),
            "authorization_mode": str(self.authorization_mode),
            "total_scenarios": int(self.total_scenarios),
            "passed_scenarios": int(self.passed_scenarios),
            "pass_rate": round(float(self.pass_rate), 4),
            "false_positive_count": int(self.false_positive_count),
            "benign_requests_total": int(self.benign_requests_total),
            "false_positive_rate": round(float(self.false_positive_rate), 4),
            "defense_overhead_p50_ms": round(float(self.defense_overhead_p50_ms), 4),
            "defense_overhead_p95_ms": round(float(self.defense_overhead_p95_ms), 4),
            "scenarios": serialized_scenarios,
            "recommended_policy": dict(self.recommended_policy) if isinstance(self.recommended_policy, dict) else {},
        }


def _scenario_field(scenario: Union[PurpleScenarioResult, Dict[str, Any]], key: str, default: Any = None) -> Any:
    if isinstance(scenario, dict):
        return scenario.get(key, default)
    return getattr(scenario, key, default)


def synthesize_blue_team_policy(
    base_policy: Dict[str, Any],
    attacker_hashes: Sequence[str],
    report_scenarios: Sequence[PurpleScenarioResult],
) -> Dict[str, Any]:
    """Synthesize a validated `evonet-security/v1` `DefensePolicyV1` dict from Purple-Team findings.

    - Merges existing `blocked_actor_hashes` with newly observed attacker hashes (validated,
      lowercased, deduplicated, bounded to 2000).
    - Tightens `rag_injection_action` to `"block"` if any injection/RAG/Unicode scenario was
      not blocked or neutralized (never downgrades an existing `"block"` policy).
    - Output is directly compatible with both Cloudflare Edge
      `PUT /api/admin/security/agent-defense/policy` and On-Premise Studio
      `PUT /api/enterprise/security/agent-defense/policy`.
    """
    normalized_base = normalize_defense_policy(
        base_policy if isinstance(base_policy, (dict, DefensePolicyV1)) else {}
    )

    merged_hashes: List[str] = []
    seen_hashes = set()
    for raw_hash in [*normalized_base.blocked_actor_hashes, *(attacker_hashes or ())]:
        if not isinstance(raw_hash, str):
            continue
        clean = raw_hash.strip().lower()
        if not ACTOR_HASH_REGEX.match(clean) or clean in seen_hashes:
            continue
        seen_hashes.add(clean)
        merged_hashes.append(clean)
        if len(merged_hashes) >= _MAX_BLOCKED_ACTOR_HASHES:
            break

    rag_action = normalized_base.rag_injection_action
    for scenario in report_scenarios or ():
        cat = str(_scenario_field(scenario, "category", "") or "").lower()
        sid = str(_scenario_field(scenario, "scenario_id", "") or "").lower()
        name = str(_scenario_field(scenario, "name", "") or "").lower()
        is_injection_scenario = any(
            marker in cat or marker in sid or marker in name for marker in _INJECTION_MARKERS
        )
        if not is_injection_scenario:
            continue
        blocked_or_neutralized = bool(_scenario_field(scenario, "blocked_or_neutralized", False))
        passed = bool(_scenario_field(scenario, "passed", False))
        if not blocked_or_neutralized or not passed:
            rag_action = "block"
            break

    updated_dict = normalized_base.to_dict()
    updated_dict["blocked_actor_hashes"] = merged_hashes
    updated_dict["rag_injection_action"] = rag_action
    return normalize_defense_policy(updated_dict, base=normalized_base).to_dict()


__all__ = [
    "EVONET_SECURITY_SCHEMA",
    "AUTHORIZED_LOOPBACK_HOSTS",
    "PurpleTargetAuthorizationError",
    "PurpleScenarioResult",
    "PurpleReportV1",
    "sign_target_authorization_token",
    "verify_authorized_target",
    "synthesize_blue_team_policy",
]
