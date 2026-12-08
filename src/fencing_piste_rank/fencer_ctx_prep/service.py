"""Service for validating fencing squad context and sanitizing metallic piste candidates."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from .contracts import (
    ALLOWED_BOUT_FORMATS,
    ALLOWED_COACH_TIERS,
    ALLOWED_SURFACES,
    ALLOWED_TARGET_WEAPONS,
    ALLOWED_WEAPONS,
    WEAPON_ALIASES,
    CtxPrepError,
    PisteCandidate,
    PrepDiagnostics,
    PrepResult,
    RejectedPisteRecord,
    SquadPrepRequest,
)

NULL_SENTINELS: frozenset[str] = frozenset({"", "-", "N/A", "NA", "NULL", "NONE", "未知"})


def normalize_weapon_label(raw_label: Any) -> str:
    """Normalize multilingual or alias weapon names into canonical foil/epee/sabre/mixed."""
    if not isinstance(raw_label, str):
        raise CtxPrepError(f"Weapon label must be string, got {type(raw_label).__name__}")
    cleaned = raw_label.strip().lower()
    if cleaned in WEAPON_ALIASES:
        return WEAPON_ALIASES[cleaned]
    raw_stripped = raw_label.strip()
    if raw_stripped in WEAPON_ALIASES:
        return WEAPON_ALIASES[raw_stripped]
    raise CtxPrepError(f"Unsupported weapon label: {raw_label!r}")


def parse_utc_timestamp(raw_ts: str) -> datetime:
    """Parse ISO-8601 timestamp with Z or explicit offset and convert to UTC."""
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise CtxPrepError("Timestamp string must be non-empty")
    normalized = raw_ts.strip()
    if normalized.endswith("Z") or normalized.endswith("z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise CtxPrepError(f"Invalid ISO-8601 timestamp: {raw_ts!r}") from exc
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _is_null_sentinel(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip().upper() in NULL_SENTINELS:
        return True
    return False


def _parse_finite_float(value: Any, field_name: str) -> float:
    if _is_null_sentinel(value) or isinstance(value, bool):
        raise ValueError(f"Missing or boolean numeric field: {field_name}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid float for {field_name}: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Non-finite float for {field_name}: {value!r}")
    return parsed


class FencerCtxPrepService:
    """Validates club bout context, normalizes weapon codes, and isolates malformed pistes."""

    def __init__(self, default_max_ground_ohm: float = 5.0) -> None:
        if not math.isfinite(default_max_ground_ohm) or default_max_ground_ohm <= 0.0:
            raise CtxPrepError("default_max_ground_ohm must be positive and finite")
        self._default_max_ground_ohm = float(default_max_ground_ohm)

    def parse_request(self, payload: Mapping[str, Any]) -> SquadPrepRequest:
        if not isinstance(payload, Mapping):
            raise CtxPrepError("Request payload must be a mapping")
        squad_id = str(payload.get("squad_id", "")).strip()
        if not squad_id:
            raise CtxPrepError("squad_id is required")

        coach_level = str(payload.get("coach_level", "club")).strip().lower()
        if coach_level not in ALLOWED_COACH_TIERS:
            raise CtxPrepError(f"Unsupported coach_level: {coach_level!r}")

        target_weapon = normalize_weapon_label(payload.get("target_weapon", "mixed"))
        if target_weapon not in ALLOWED_TARGET_WEAPONS:
            raise CtxPrepError(f"Unsupported target_weapon: {target_weapon!r}")

        bout_format = str(payload.get("bout_format", "pool_5")).strip().lower()
        if bout_format not in ALLOWED_BOUT_FORMATS:
            raise CtxPrepError(f"Unsupported bout_format: {bout_format!r}")

        raw_max_ohm = payload.get("max_ground_ohm", self._default_max_ground_ohm)
        try:
            max_ground_ohm = _parse_finite_float(raw_max_ohm, "max_ground_ohm")
        except ValueError as exc:
            raise CtxPrepError(str(exc)) from exc
        if max_ground_ohm <= 0.0 or max_ground_ohm > 20.0:
            raise CtxPrepError(f"max_ground_ohm out of safe operational range (0, 20]: {max_ground_ohm}")

        raw_count = payload.get("requested_count", 4)
        if isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count < 0:
            raise CtxPrepError(f"requested_count must be a non-negative integer, got {raw_count!r}")

        raw_streak = payload.get("max_consecutive_weapon", 1)
        if isinstance(raw_streak, bool) or not isinstance(raw_streak, int) or raw_streak < 1:
            raise CtxPrepError(f"max_consecutive_weapon must be >= 1, got {raw_streak!r}")

        raw_eval_utc = payload.get("eval_utc")
        if _is_null_sentinel(raw_eval_utc):
            raise CtxPrepError("eval_utc is required")
        eval_dt = parse_utc_timestamp(str(raw_eval_utc))
        eval_utc_iso = eval_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        quotas = self._normalize_quotas(payload.get("weapon_quotas"), target_weapon)
        return SquadPrepRequest(
            squad_id=squad_id,
            coach_level=coach_level,
            target_weapon=target_weapon,
            bout_format=bout_format,
            max_ground_ohm=max_ground_ohm,
            requested_count=raw_count,
            eval_utc=eval_utc_iso,
            weapon_quotas=quotas,
            max_consecutive_weapon=raw_streak,
        )

    def _normalize_quotas(self, raw_quotas: Any, target_weapon: str) -> dict[str, float]:
        if raw_quotas is None:
            if target_weapon in ALLOWED_WEAPONS:
                return {w: (1.0 if w == target_weapon else 0.0) for w in ALLOWED_WEAPONS}
            return {"foil": 0.4, "epee": 0.35, "sabre": 0.25}
        if not isinstance(raw_quotas, Mapping):
            raise CtxPrepError("weapon_quotas must be a mapping")
        parsed: dict[str, float] = {w: 0.0 for w in ALLOWED_WEAPONS}
        for key, val in raw_quotas.items():
            canonical = normalize_weapon_label(key)
            if canonical not in ALLOWED_WEAPONS:
                raise CtxPrepError(f"Quota weapon must be foil/epee/sabre, got {key!r}")
            try:
                weight = _parse_finite_float(val, f"weapon_quotas.{canonical}")
            except ValueError as exc:
                raise CtxPrepError(str(exc)) from exc
            if weight < 0.0:
                raise CtxPrepError(f"Negative quota weight for {canonical}: {weight}")
            parsed[canonical] += weight
        total = sum(parsed.values())
        if total <= 0.0:
            raise CtxPrepError("weapon_quotas total weight must be positive")
        return {w: parsed[w] / total for w in ALLOWED_WEAPONS}

    def prepare_context(self, payload: Mapping[str, Any]) -> PrepResult:
        """Parse squad request and sanitize candidate piste records into deterministic order."""
        request = self.parse_request(payload)
        raw_candidates = payload.get("candidates")
        if raw_candidates is None:
            raw_candidates = []
        if not isinstance(raw_candidates, Sequence) or isinstance(raw_candidates, (str, bytes)):
            raise CtxPrepError("candidates must be a sequence of piste objects")

        accepted_by_id: dict[str, PisteCandidate] = {}
        rejected: list[RejectedPisteRecord] = []
        alias_rewrites: dict[str, str] = {}

        for idx, item in enumerate(raw_candidates):
            if not isinstance(item, Mapping):
                rejected.append(
                    RejectedPisteRecord(
                        piste_id=f"INDEX-{idx}",
                        reason_code="MALFORMED_CANDIDATE",
                        detail="Candidate entry is not a mapping",
                    )
                )
                continue
            raw_id = str(item.get("piste_id", "")).strip()
            piste_id = raw_id or f"INDEX-{idx}"
            if not raw_id:
                rejected.append(
                    RejectedPisteRecord(
                        piste_id=piste_id,
                        reason_code="MISSING_PISTE_ID",
                        detail="Candidate piste_id is empty",
                    )
                )
                continue

            if piste_id in accepted_by_id:
                rejected.append(
                    RejectedPisteRecord(
                        piste_id=piste_id,
                        reason_code="DUPLICATE_PISTE_CONFLICT",
                        detail="Duplicate piste_id encountered; keeping first valid record",
                    )
                )
                continue

            candidate, reject_rec, rewrite = self._validate_candidate(item, piste_id, request.max_ground_ohm)
            if reject_rec is not None:
                rejected.append(reject_rec)
                continue
            assert candidate is not None
            accepted_by_id[piste_id] = candidate
            if rewrite is not None:
                alias_rewrites[piste_id] = rewrite

        ordered_candidates = tuple(accepted_by_id[k] for k in sorted(accepted_by_id))
        status_code = "OK" if ordered_candidates else "EMPTY_CANDIDATE_POOL"
        diagnostics = PrepDiagnostics(
            total_raw_candidates=len(raw_candidates),
            accepted_count=len(ordered_candidates),
            rejected_count=len(rejected),
            alias_rewrites=alias_rewrites,
            status_code=status_code,
        )
        return PrepResult(
            request=request,
            candidates=ordered_candidates,
            rejected=tuple(rejected),
            diagnostics=diagnostics,
        )

    def _validate_candidate(
        self,
        item: Mapping[str, Any],
        piste_id: str,
        max_ground_ohm: float,
    ) -> tuple[PisteCandidate | None, RejectedPisteRecord | None, str | None]:
        raw_weapon = item.get("weapon", "")
        try:
            weapon = normalize_weapon_label(raw_weapon)
        except CtxPrepError as exc:
            return None, RejectedPisteRecord(piste_id, "INVALID_WEAPON", str(exc)), None
        if weapon not in ALLOWED_WEAPONS:
            return None, RejectedPisteRecord(piste_id, "INVALID_WEAPON", f"Piste cannot be {weapon}"), None

        rewrite: str | None = None
        if isinstance(raw_weapon, str) and raw_weapon.strip() != weapon:
            rewrite = f"{raw_weapon.strip()}->{weapon}"

        surface = str(item.get("strip_surface", "woven_inox")).strip().lower()
        if surface not in ALLOWED_SURFACES:
            return None, RejectedPisteRecord(piste_id, "INVALID_SURFACE", f"Unsupported surface {surface!r}"), None

        try:
            cond = _parse_finite_float(item.get("strip_conductivity_ms"), "strip_conductivity_ms")
            ohm = _parse_finite_float(item.get("ground_resistance_ohm"), "ground_resistance_ohm")
            humidity = _parse_finite_float(item.get("ambient_humidity_pct"), "ambient_humidity_pct")
            wait_min = _parse_finite_float(item.get("bout_wait_minutes"), "bout_wait_minutes")
            base_logit = _parse_finite_float(item.get("base_affinity_logit", 0.0), "base_affinity_logit")
        except ValueError as exc:
            return None, RejectedPisteRecord(piste_id, "NONFINITE_METRIC", str(exc)), None

        if cond <= 0.0 or ohm < 0.0 or wait_min < 0.0 or not (0.0 <= humidity <= 100.0):
            return (
                None,
                RejectedPisteRecord(
                    piste_id,
                    "OUT_OF_PHYSICAL_BOUNDS",
                    f"cond={cond}, ohm={ohm}, humidity={humidity}, wait={wait_min}",
                ),
                None,
            )

        if ohm > max_ground_ohm:
            return (
                None,
                RejectedPisteRecord(
                    piste_id,
                    "GROUND_RESISTANCE_BREACH",
                    f"ground_resistance_ohm={ohm} exceeds limit={max_ground_ohm}",
                ),
                None,
            )

        last_calib = self._normalize_optional_ts(item.get("last_calib_utc"), piste_id, "last_calib_utc")
        if isinstance(last_calib, RejectedPisteRecord):
            return None, last_calib, None
        calib_start = self._normalize_optional_ts(item.get("calib_start_utc"), piste_id, "calib_start_utc")
        if isinstance(calib_start, RejectedPisteRecord):
            return None, calib_start, None
        calib_end = self._normalize_optional_ts(item.get("calib_end_utc"), piste_id, "calib_end_utc")
        if isinstance(calib_end, RejectedPisteRecord):
            return None, calib_end, None

        if (calib_start is None) ^ (calib_end is None):
            return (
                None,
                RejectedPisteRecord(
                    piste_id,
                    "HALF_BOUNDED_CALIB_WINDOW",
                    "Both calib_start_utc and calib_end_utc must be provided together",
                ),
                None,
            )

        hall_zone = str(item.get("hall_zone", "MainArena")).strip() or "MainArena"
        scoring_box_id = str(item.get("scoring_box_id", "BOX-UNKNOWN")).strip() or "BOX-UNKNOWN"
        calib_reason = str(item.get("calib_reason", "")).strip()

        candidate = PisteCandidate(
            piste_id=piste_id,
            hall_zone=hall_zone,
            weapon=weapon,
            strip_surface=surface,
            strip_conductivity_ms=cond,
            ground_resistance_ohm=ohm,
            ambient_humidity_pct=humidity,
            bout_wait_minutes=wait_min,
            scoring_box_id=scoring_box_id,
            last_calib_utc=last_calib,
            calib_start_utc=calib_start,
            calib_end_utc=calib_end,
            calib_reason=calib_reason,
            base_affinity_logit=base_logit,
        )
        return candidate, None, rewrite

    def _normalize_optional_ts(
        self, raw: Any, piste_id: str, field_name: str
    ) -> str | None | RejectedPisteRecord:
        if _is_null_sentinel(raw):
            return None
        try:
            dt = parse_utc_timestamp(str(raw))
        except CtxPrepError as exc:
            return RejectedPisteRecord(piste_id, "INVALID_TIMESTAMP", f"{field_name}: {exc}")
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
