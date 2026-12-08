"""Weapon diversification service using Largest Remainder quotas and sliding-window guards."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from fencing_piste_rank.bout_safety_ranker.contracts import ScoredPiste

from .contracts import (
    CANONICAL_WEAPONS,
    DiversityPolicy,
    MixedPisteEntry,
    MixReport,
    QuotaAllocation,
    WeaponMixError,
)


def allocate_largest_remainder(
    total_slots: int,
    quotas: Mapping[str, float],
    available_counts: Mapping[str, int] | None = None,
) -> QuotaAllocation:
    """Allocate integer weapon slots via Largest Remainder Method with exact sum conservation."""
    if total_slots < 0:
        raise WeaponMixError(f"total_slots must be non-negative, got {total_slots}")

    cleaned: dict[str, float] = {}
    for weapon in CANONICAL_WEAPONS:
        val = float(quotas.get(weapon, 0.0))
        if not math.isfinite(val) or val < 0.0:
            raise WeaponMixError(f"Invalid quota weight for {weapon}: {val!r}")
        cleaned[weapon] = val

    weight_sum = sum(cleaned.values())
    if weight_sum <= 0.0:
        raise WeaponMixError("weapon_quotas sum must be strictly positive")

    normalized = {w: cleaned[w] / weight_sum for w in CANONICAL_WEAPONS}
    avail = {
        w: int(available_counts.get(w, total_slots)) if available_counts is not None else total_slots
        for w in CANONICAL_WEAPONS
    }
    if any(v < 0 for v in avail.values()):
        raise WeaponMixError("available_counts cannot contain negative values")

    effective_total = min(total_slots, sum(avail.values())) if available_counts is not None else total_slots
    ideal = {w: effective_total * normalized[w] for w in CANONICAL_WEAPONS}
    floors = {w: min(avail[w], int(math.floor(ideal[w]))) for w in CANONICAL_WEAPONS}
    remainders = {w: ideal[w] - math.floor(ideal[w]) for w in CANONICAL_WEAPONS}

    allocated = dict(floors)
    remaining = effective_total - sum(allocated.values())

    # First distribute remainder slots strictly by largest fractional remainder (tie-break: weapon name)
    order = sorted(CANONICAL_WEAPONS, key=lambda w: (-remainders[w], w))
    while remaining > 0:
        progressed = False
        for weapon in order:
            if remaining <= 0:
                break
            if allocated[weapon] < avail[weapon]:
                allocated[weapon] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            # Redistribute remaining slots across weapons that still have capacity
            cap_order = sorted(
                CANONICAL_WEAPONS,
                key=lambda w: (-(avail[w] - allocated[w]), -normalized[w], w),
            )
            for weapon in cap_order:
                if remaining <= 0:
                    break
                if allocated[weapon] < avail[weapon]:
                    allocated[weapon] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break

    conserved = sum(allocated.values()) == effective_total
    if not conserved:
        raise WeaponMixError(
            f"Quota conservation failed: allocated={sum(allocated.values())} != target={effective_total}"
        )

    return QuotaAllocation(
        target_total=effective_total,
        ideal_shares=ideal,
        remainders=remainders,
        allocated_slots=allocated,
        available_counts=avail,
        conservation_verified=conserved,
    )


class WeaponDivMixService:
    """Balances foil/epee/sabre quotas and prevents consecutive same-weapon streaks."""

    def __init__(self, default_penalty: float = 0.25, default_window: int = 3) -> None:
        if not math.isfinite(default_penalty) or default_penalty < 0.0:
            raise WeaponMixError("default_penalty must be non-negative and finite")
        if default_window < 1:
            raise WeaponMixError("default_window must be >= 1")
        self._default_penalty = float(default_penalty)
        self._default_window = int(default_window)

    def build_policy(
        self,
        requested_count: int,
        weapon_quotas: Mapping[str, float],
        max_consecutive_weapon: int = 1,
        diversity_penalty: float | None = None,
        window_size: int | None = None,
    ) -> DiversityPolicy:
        if requested_count < 0:
            raise WeaponMixError("requested_count must be >= 0")
        if max_consecutive_weapon < 1:
            raise WeaponMixError("max_consecutive_weapon must be >= 1")
        penalty = self._default_penalty if diversity_penalty is None else float(diversity_penalty)
        window = self._default_window if window_size is None else int(window_size)
        if not math.isfinite(penalty) or penalty < 0.0:
            raise WeaponMixError("diversity_penalty must be non-negative and finite")
        if window < 1:
            raise WeaponMixError("window_size must be >= 1")
        return DiversityPolicy(
            requested_count=requested_count,
            weapon_quotas=dict(weapon_quotas),
            max_consecutive_weapon=max_consecutive_weapon,
            window_size=window,
            diversity_penalty=penalty,
        )

    def diversify_slate(
        self,
        scored_pistes: Sequence[ScoredPiste],
        policy: DiversityPolicy,
    ) -> MixReport:
        """Select and order pistes honoring conserved weapon quotas and streak constraints."""
        by_weapon: dict[str, list[ScoredPiste]] = {w: [] for w in CANONICAL_WEAPONS}
        for piste in scored_pistes:
            if piste.weapon not in by_weapon:
                raise WeaponMixError(f"Unsupported weapon in scored_pistes: {piste.weapon!r}")
            by_weapon[piste.weapon].append(piste)

        for weapon in CANONICAL_WEAPONS:
            by_weapon[weapon].sort(key=lambda item: (-item.calibrated_score, item.piste_id))

        available_counts = {w: len(by_weapon[w]) for w in CANONICAL_WEAPONS}
        allocation = allocate_largest_remainder(
            total_slots=policy.requested_count,
            quotas=policy.weapon_quotas,
            available_counts=available_counts,
        )

        # Build the quota-conserved pool per weapon
        pool: list[ScoredPiste] = []
        shortfall: list[str] = []
        for weapon in CANONICAL_WEAPONS:
            need = allocation.allocated_slots[weapon]
            chosen = by_weapon[weapon][:need]
            pool.extend(chosen)
            ideal_floor = int(math.floor(allocation.ideal_shares[weapon]))
            if available_counts[weapon] < ideal_floor:
                shortfall.append(weapon)

        remaining = list(pool)
        selected_entries: list[MixedPisteEntry] = []
        recent_weapons: list[str] = []

        while remaining:
            trailing_streak = self._trailing_run(recent_weapons)
            last_weapon = recent_weapons[-1] if recent_weapons else None

            # Partition candidates into streak-compliant vs forced-fallback
            compliant = [
                cand for cand in remaining
                if not (
                    last_weapon is not None
                    and cand.weapon == last_weapon
                    and trailing_streak >= policy.max_consecutive_weapon
                )
            ]
            active_pool = compliant if compliant else remaining

            best_cand: ScoredPiste | None = None
            best_adj = -math.inf
            best_penalty = 0.0
            for cand in active_pool:
                win_tail = recent_weapons[-policy.window_size :]
                win_hits = sum(1 for w in win_tail if w == cand.weapon)
                streak_pen = policy.diversity_penalty * win_hits
                if last_weapon == cand.weapon and trailing_streak >= policy.max_consecutive_weapon:
                    streak_pen += policy.diversity_penalty * 2.0
                adj_score = cand.calibrated_score - streak_pen
                if (
                    best_cand is None
                    or adj_score > best_adj + 1e-12
                    or (abs(adj_score - best_adj) <= 1e-12 and cand.piste_id < best_cand.piste_id)
                ):
                    best_cand = cand
                    best_adj = adj_score
                    best_penalty = streak_pen

            assert best_cand is not None
            remaining.remove(best_cand)
            recent_weapons.append(best_cand.weapon)
            run_len = self._trailing_run(recent_weapons)
            selected_entries.append(
                MixedPisteEntry(
                    mix_rank=len(selected_entries) + 1,
                    piste=best_cand,
                    adjusted_score=best_adj,
                    streak_penalty=best_penalty,
                    consecutive_run_length=run_len,
                    quota_bucket_used=best_cand.weapon,
                )
            )

        dist = {w: 0 for w in CANONICAL_WEAPONS}
        max_streak = 0
        for entry in selected_entries:
            dist[entry.piste.weapon] += 1
            if entry.consecutive_run_length > max_streak:
                max_streak = entry.consecutive_run_length

        return MixReport(
            allocation=allocation,
            entries=tuple(selected_entries),
            max_observed_streak=max_streak,
            weapon_distribution=dist,
            quota_shortfall_weapons=tuple(shortfall),
        )

    @staticmethod
    def _trailing_run(weapons: Sequence[str]) -> int:
        if not weapons:
            return 0
        last = weapons[-1]
        run = 0
        for w in reversed(weapons):
            if w == last:
                run += 1
            else:
                break
        return run
