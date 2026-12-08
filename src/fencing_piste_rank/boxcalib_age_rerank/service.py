"""Half-open calibration window exclusion and freshness age reranking service."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from typing import Sequence

from fencing_piste_rank.fencer_ctx_prep.contracts import CtxPrepError
from fencing_piste_rank.fencer_ctx_prep.service import parse_utc_timestamp
from fencing_piste_rank.weapon_div_mix.contracts import MixedPisteEntry

from .contracts import (
    BoxCalibError,
    CalibrationWindow,
    ExcludedPisteRecord,
    FinalPisteSlot,
    RerankSlateResult,
)


def _to_utc_datetime(raw_ts: str) -> datetime:
    try:
        return parse_utc_timestamp(raw_ts)
    except CtxPrepError as exc:
        raise BoxCalibError(str(exc)) from exc


def is_within_half_open_window(
    eval_utc: str,
    calib_start_utc: str | None,
    calib_end_utc: str | None,
    grace_seconds: int = 0,
) -> tuple[bool, str]:
    """Check whether eval_utc falls in half-open window [start, end + grace).

    Start boundary is inclusive; end boundary is exclusive so adjacent slots never overlap.
    """
    if grace_seconds < 0:
        raise BoxCalibError(f"grace_seconds must be >= 0, got {grace_seconds}")
    if calib_start_utc is None and calib_end_utc is None:
        return False, "NO_CALIB_WINDOW"
    if calib_start_utc is None or calib_end_utc is None:
        raise BoxCalibError("calib_start_utc and calib_end_utc must both be present or both None")

    eval_dt = _to_utc_datetime(eval_utc)
    start_dt = _to_utc_datetime(calib_start_utc)
    end_dt = _to_utc_datetime(calib_end_utc)
    if end_dt < start_dt:
        raise BoxCalibError(
            f"INVERTED_CALIB_WINDOW: end {calib_end_utc} precedes start {calib_start_utc}"
        )
    effective_end = end_dt + timedelta(seconds=grace_seconds)
    if start_dt <= eval_dt < effective_end:
        if eval_dt == start_dt:
            return True, "EXCLUDED_AT_CLOSED_START"
        return True, "EXCLUDED_IN_HALF_OPEN_WINDOW"
    if eval_dt == effective_end:
        return False, "ALLOWED_AT_OPEN_END"
    return False, "OUTSIDE_WINDOW"


class BoxCalibAgeRerankService:
    """Filters active scoring-box calibration windows and applies freshness decay reranking."""

    def __init__(
        self,
        active_config_hash: str = "init",
        freshness_half_life_hours: float = 12.0,
        calib_grace_seconds: int = 0,
    ) -> None:
        if not math.isfinite(freshness_half_life_hours) or freshness_half_life_hours <= 0.0:
            raise BoxCalibError("freshness_half_life_hours must be positive and finite")
        if calib_grace_seconds < 0:
            raise BoxCalibError("calib_grace_seconds must be >= 0")
        self._active_config_hash = str(active_config_hash)
        self._half_life_hours = float(freshness_half_life_hours)
        self._grace_seconds = int(calib_grace_seconds)
        self._cache: dict[tuple[str, str], RerankSlateResult] = {}
        self._invalidation_count = 0

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def configure_policy(
        self,
        config_hash: str,
        freshness_half_life_hours: float | None = None,
        calib_grace_seconds: int | None = None,
    ) -> None:
        if freshness_half_life_hours is not None:
            if not math.isfinite(freshness_half_life_hours) or freshness_half_life_hours <= 0.0:
                raise BoxCalibError("freshness_half_life_hours must be positive and finite")
            self._half_life_hours = float(freshness_half_life_hours)
        if calib_grace_seconds is not None:
            if calib_grace_seconds < 0:
                raise BoxCalibError("calib_grace_seconds must be >= 0")
            self._grace_seconds = int(calib_grace_seconds)
        if str(config_hash) != self._active_config_hash:
            self.invalidate_for_policy(str(config_hash), reason="policy_reconfigured")

    def invalidate_for_policy(self, new_config_hash: str, reason: str = "policy_update") -> int:
        """Evict cached calibration rerank results upon policy hash change."""
        del reason
        evicted = len(self._cache)
        self._cache.clear()
        self._active_config_hash = str(new_config_hash)
        self._invalidation_count += 1
        return evicted

    def _compute_freshness_factor(self, eval_dt: datetime, last_calib_utc: str | None) -> tuple[float, float]:
        if last_calib_utc is None:
            return 0.85, 24.0
        last_dt = _to_utc_datetime(last_calib_utc)
        delta_hours = max(0.0, (eval_dt - last_dt).total_seconds() / 3600.0)
        decay = math.exp(-delta_hours * math.log(2.0) / self._half_life_hours)
        factor = 0.75 + 0.25 * decay
        return factor, delta_hours

    def _slate_digest(
        self,
        squad_id: str,
        eval_utc: str,
        entries: Sequence[MixedPisteEntry],
        max_consecutive_weapon: int,
    ) -> str:
        payload = {
            "squad_id": squad_id,
            "eval_utc": eval_utc,
            "half_life": self._half_life_hours,
            "grace": self._grace_seconds,
            "max_streak": max_consecutive_weapon,
            "entries": [
                {
                    "piste_id": e.piste.piste_id,
                    "adj": round(e.adjusted_score, 10),
                    "calib_start": e.piste.calib_start_utc,
                    "calib_end": e.piste.calib_end_utc,
                    "last_calib": e.piste.last_calib_utc,
                }
                for e in entries
            ],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def check_windows(
        self,
        windows: Sequence[CalibrationWindow],
        eval_utc: str,
    ) -> tuple[list[CalibrationWindow], list[CalibrationWindow]]:
        """Partition raw CalibrationWindow objects into (blocked, open) at eval_utc."""
        blocked: list[CalibrationWindow] = []
        available: list[CalibrationWindow] = []
        for win in windows:
            hit, _ = is_within_half_open_window(
                eval_utc=eval_utc,
                calib_start_utc=win.start_utc,
                calib_end_utc=win.end_utc,
                grace_seconds=self._grace_seconds,
            )
            if hit:
                blocked.append(win)
            else:
                available.append(win)
        return blocked, available

    def apply_calibration_gate(
        self,
        squad_id: str,
        eval_utc: str,
        mixed_entries: Sequence[MixedPisteEntry],
        max_consecutive_weapon: int = 1,
        config_hash: str | None = None,
    ) -> RerankSlateResult:
        """Exclude pistes inside [calib_start, calib_end) and rerank survivors by freshness."""
        effective_hash = str(config_hash or self._active_config_hash)
        if effective_hash != self._active_config_hash:
            self.invalidate_for_policy(effective_hash, reason="config_hash_mismatch")

        eval_dt = _to_utc_datetime(eval_utc)
        normalized_eval = eval_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        digest = self._slate_digest(squad_id, normalized_eval, mixed_entries, max_consecutive_weapon)
        cache_key = (effective_hash, digest)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return RerankSlateResult(
                squad_id=cached.squad_id,
                eval_utc=cached.eval_utc,
                config_hash=cached.config_hash,
                cache_hit=True,
                final_slots=cached.final_slots,
                excluded_pistes=cached.excluded_pistes,
                weapon_counts=dict(cached.weapon_counts),
                max_consecutive_weapon=cached.max_consecutive_weapon,
            )

        excluded: list[ExcludedPisteRecord] = []
        survivors: list[tuple[MixedPisteEntry, float, float, float]] = []

        for entry in mixed_entries:
            piste = entry.piste
            try:
                blocked, code = is_within_half_open_window(
                    eval_utc=normalized_eval,
                    calib_start_utc=piste.calib_start_utc,
                    calib_end_utc=piste.calib_end_utc,
                    grace_seconds=self._grace_seconds,
                )
            except BoxCalibError as exc:
                excluded.append(
                    ExcludedPisteRecord(
                        piste_id=piste.piste_id,
                        weapon=piste.weapon,
                        scoring_box_id=piste.scoring_box_id,
                        reason_code="INVERTED_CALIB_WINDOW",
                        calib_start_utc=piste.calib_start_utc or "",
                        calib_end_utc=piste.calib_end_utc or "",
                        detail=str(exc),
                    )
                )
                continue

            if blocked:
                reason_code = "GROUNDING_MAINTENANCE" if "ground" in piste.calib_reason.lower() else "SCORING_BOX_CALIBRATING"
                excluded.append(
                    ExcludedPisteRecord(
                        piste_id=piste.piste_id,
                        weapon=piste.weapon,
                        scoring_box_id=piste.scoring_box_id,
                        reason_code=reason_code,
                        calib_start_utc=piste.calib_start_utc or "",
                        calib_end_utc=piste.calib_end_utc or "",
                        detail=f"{code}: {piste.calib_reason or 'scheduled_calibration'}",
                    )
                )
                continue

            freshness, age_hours = self._compute_freshness_factor(eval_dt, piste.last_calib_utc)
            final_score = entry.adjusted_score + 0.35 * (freshness - 0.75)
            survivors.append((entry, freshness, age_hours, final_score))

        # Re-sequence survivors preserving weapon diversity guard after exclusions
        ordered_slots = self._order_with_streak_guard(survivors, max_consecutive_weapon)
        weapon_counts: dict[str, int] = {}
        max_streak = 0
        cur_streak = 0
        prev_weapon: str | None = None
        for slot in ordered_slots:
            weapon_counts[slot.weapon] = weapon_counts.get(slot.weapon, 0) + 1
            if slot.weapon == prev_weapon:
                cur_streak += 1
            else:
                cur_streak = 1
                prev_weapon = slot.weapon
            if cur_streak > max_streak:
                max_streak = cur_streak

        result = RerankSlateResult(
            squad_id=squad_id,
            eval_utc=normalized_eval,
            config_hash=effective_hash,
            cache_hit=False,
            final_slots=tuple(ordered_slots),
            excluded_pistes=tuple(excluded),
            weapon_counts=weapon_counts,
            max_consecutive_weapon=max_streak,
        )
        self._cache[cache_key] = result
        return result

    def _order_with_streak_guard(
        self,
        survivors: Sequence[tuple[MixedPisteEntry, float, float, float]],
        max_consecutive_weapon: int,
    ) -> list[FinalPisteSlot]:
        remaining = list(survivors)
        ordered: list[FinalPisteSlot] = []
        recent_weapons: list[str] = []

        while remaining:
            last_weapon = recent_weapons[-1] if recent_weapons else None
            trailing = 0
            for w in reversed(recent_weapons):
                if w == last_weapon:
                    trailing += 1
                else:
                    break
            compliant = [
                item for item in remaining
                if not (
                    last_weapon is not None
                    and item[0].piste.weapon == last_weapon
                    and trailing >= max_consecutive_weapon
                )
            ]
            pool = compliant if compliant else remaining
            pool.sort(key=lambda item: (-item[3], item[0].mix_rank, item[0].piste.piste_id))
            chosen = pool[0]
            remaining.remove(chosen)
            entry, freshness, age_hours, final_score = chosen
            piste = entry.piste
            recent_weapons.append(piste.weapon)
            ordered.append(
                FinalPisteSlot(
                    final_rank=len(ordered) + 1,
                    piste_id=piste.piste_id,
                    weapon=piste.weapon,
                    hall_zone=piste.hall_zone,
                    scoring_box_id=piste.scoring_box_id,
                    base_adjusted_score=entry.adjusted_score,
                    freshness_factor=freshness,
                    hours_since_last_calib=age_hours,
                    final_score=final_score,
                    ground_margin_ohm=piste.ground_margin_ohm,
                )
            )
        return ordered
