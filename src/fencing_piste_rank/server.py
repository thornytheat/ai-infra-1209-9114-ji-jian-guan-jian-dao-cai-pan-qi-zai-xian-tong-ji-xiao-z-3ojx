"""Standard-library ThreadingHTTPServer JSON API for fencing_piste_rank."""

from __future__ import annotations

import argparse
import json
import os
import threading
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from fencing_piste_rank.bout_safety_ranker import SafetyRankerError
from fencing_piste_rank.boxcalib_age_rerank import BoxCalibError
from fencing_piste_rank.fencer_ctx_prep import CtxPrepError
from fencing_piste_rank.fencing_ndcg_eval import EvalSuiteError
from fencing_piste_rank.pipeline import FencingRerankPipeline
from fencing_piste_rank.piste_rank_log import RankLogError
from fencing_piste_rank.piste_welford_norm import WelfordNormError
from fencing_piste_rank.salle_policy_vault import (
    PolicyConflictError,
    PolicyNotFoundError,
    PolicyValidationError,
)
from fencing_piste_rank.weapon_div_mix import WeaponMixError

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness, storage mode, and policy hash check"},
    {"method": "GET", "path": "/routes", "summary": "Machine-readable API route directory"},
    {"method": "GET", "path": "/api/policy", "summary": "Active policy, revision history, and invalidations"},
    {"method": "POST", "path": "/api/policy/publish", "summary": "Optimistic-lock publish and cache invalidation"},
    {"method": "POST", "path": "/api/policy/rollback", "summary": "Optimistic-lock rollback and cache invalidation"},
    {"method": "POST", "path": "/api/pistes/rank", "summary": "Rank candidate pistes with weapon mix & calib gate"},
    {"method": "POST", "path": "/api/eval/benchmark", "summary": "Run offline NDCG@k, MRR, Recall@k, and ILD eval"},
    {"method": "GET", "path": "/api/logs/verify", "summary": "Verify SHA-256 hash chain integrity"},
    {"method": "POST", "path": "/api/logs/export", "summary": "Atomically export verified ranking audit logs"},
)


class _BadJsonBodyError(ValueError):
    """Raised when HTTP request body is missing or malformed JSON."""


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | None = None,
    policy_path: str | None = None,
    seed_path: str | None = None,
) -> tuple[ThreadingHTTPServer, FencingRerankPipeline]:
    """Instantiate ThreadingHTTPServer bound to a shared FencingRerankPipeline."""
    pipeline = FencingRerankPipeline(db_path=db_path, policy_path=policy_path, seed_path=seed_path)
    pipeline_lock = threading.RLock()

    class SalleRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: Any) -> None:
            encoded = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                content_length = int(raw_len)
            except ValueError as exc:
                raise _BadJsonBodyError(f"Invalid Content-Length: {raw_len!r}") from exc
            if content_length <= 0:
                return {}
            if content_length > 2 * 1024 * 1024:
                raise _BadJsonBodyError("Request body exceeds 2 MiB limit")
            raw_bytes = self.rfile.read(content_length)
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise _BadJsonBodyError(f"Malformed JSON body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise _BadJsonBodyError("JSON request body must be an object")
            return parsed

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            try:
                if path == "/healthz":
                    with pipeline_lock:
                        self._send_json(HTTPStatus.OK, pipeline.health_summary())
                elif path == "/routes":
                    self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
                elif path == "/api/policy":
                    with pipeline_lock:
                        active = pipeline.policy_vault.get_active_policy()
                        versions = pipeline.policy_vault.list_versions()
                        events = pipeline.policy_vault.list_invalidation_events()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "active": asdict(active),
                            "versions": [asdict(v) for v in versions],
                            "invalidation_events": events,
                        },
                    )
                elif path == "/api/logs/verify":
                    with pipeline_lock:
                        check = pipeline.rank_log.verify_chain()
                    status = HTTPStatus.OK if check.valid else HTTPStatus.CONFLICT
                    self._send_json(status, asdict(check))
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": type(exc).__name__, "detail": str(exc)},
                )

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                payload = self._read_json_body()
                with pipeline_lock:
                    if path == "/api/pistes/rank":
                        use_batch = bool(payload.get("use_batch_moments", False))
                        req_id = payload.get("request_id")
                        result = pipeline.rank_bout_queue(
                            payload,
                            request_id=str(req_id) if req_id is not None else None,
                            use_batch_moments=use_batch,
                        )
                        self._send_json(HTTPStatus.OK, result)
                    elif path == "/api/policy/publish":
                        if "expected_version" not in payload or "policy" not in payload:
                            raise PolicyValidationError("expected_version and policy are required")
                        result = pipeline.publish_policy(payload)
                        self._send_json(HTTPStatus.OK, result)
                    elif path == "/api/policy/rollback":
                        if "expected_version" not in payload or "target_version" not in payload:
                            raise PolicyValidationError("expected_version and target_version are required")
                        result = pipeline.rollback_policy(payload)
                        self._send_json(HTTPStatus.OK, result)
                    elif path == "/api/eval/benchmark":
                        result = pipeline.evaluate_benchmark(payload)
                        self._send_json(HTTPStatus.OK, result)
                    elif path == "/api/logs/export":
                        dest = str(payload.get("export_path", "")).strip()
                        if not dest:
                            raise RankLogError("export_path is required")
                        receipt = pipeline.rank_log.export_atomic_json(dest)
                        self._send_json(HTTPStatus.OK, asdict(receipt))
                    else:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
            except _BadJsonBodyError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_JSON", "detail": str(exc)})
            except PolicyConflictError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": "POLICY_CONFLICT", "detail": str(exc)})
            except PolicyNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "POLICY_NOT_FOUND", "detail": str(exc)})
            except (
                CtxPrepError,
                WelfordNormError,
                SafetyRankerError,
                WeaponMixError,
                BoxCalibError,
                PolicyValidationError,
                RankLogError,
                EvalSuiteError,
            ) as exc:
                self._send_json(
                    HTTPStatus.UNPROCESSABLE_ENTITY,
                    {"error": type(exc).__name__, "detail": str(exc)},
                )
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": type(exc).__name__, "detail": str(exc)},
                )

    httpd = ThreadingHTTPServer((host, port), SalleRequestHandler)
    return httpd, pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Run fencing_piste_rank ThreadingHTTPServer")
    parser.add_argument("--host", default=os.environ.get("SALLE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SALLE_PORT", "8000")))
    parser.add_argument("--db", default=None)
    parser.add_argument("--policy", default=None)
    parser.add_argument("--seed", default=None)
    args = parser.parse_args()

    httpd, pipeline = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        policy_path=args.policy,
        seed_path=args.seed,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        pipeline.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
