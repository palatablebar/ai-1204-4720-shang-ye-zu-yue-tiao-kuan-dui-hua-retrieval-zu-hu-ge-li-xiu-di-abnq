"""Public contracts for half-open amendment windows, overlap conflicts, and expiry mutations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from lease_rag_broker.section_slicer.contracts import ClauseChunk


@dataclass(frozen=True)
class AmendmentWindowStatus:
    """Evaluated lifecycle status of a lease edition at a specific query timestamp."""

    edition_id: str
    lease_id: str
    edition_type: str
    effective_start: str
    effective_end: str
    stored_status: str
    version: int
    is_effective_at_ts: bool
    exclusion_reason: str = ""
    conflict_flagged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindowOverlapConflict:
    """Detected overlap between two active amendment windows on the same lease."""

    lease_id: str
    edition_a: str
    edition_b: str
    overlap_start: str
    overlap_end: str
    severity: str = "HIGH"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ClauseProvisionStatus:
    """Clause-level temporal and partial-supersession decision for one sliced chunk.

    Edition windows describe revision cycles; this status refines them to the
    individual provision: a clause with no own end date and no later explicit
    rewrite can survive its edition's nominal window end, bounded by the lease
    term, while an explicitly rewritten older clause is suppressed.
    """

    chunk_id: str
    edition_id: str
    lease_id: str
    provision_family: str
    revision_rank: int
    relation: str
    clause_start: str = ""
    clause_end: str = ""
    time_effective_at_ts: bool = False
    retained: bool = False
    exclusion_reason: str = ""
    superseded_by_chunk_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WindowResolutionResult:
    """Filtered active clause chunks and amendment diagnostics for a query timestamp."""

    tenant_id: str
    as_of: str
    amendment_digest: str
    active_chunks: tuple[ClauseChunk, ...]
    active_edition_ids: tuple[str, ...]
    excluded_edition_ids: tuple[str, ...]
    edition_statuses: tuple[AmendmentWindowStatus, ...]
    overlap_conflicts: tuple[WindowOverlapConflict, ...] = field(default_factory=tuple)
    empty_state_code: str = ""
    clause_statuses: tuple[ClauseProvisionStatus, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "as_of": self.as_of,
            "amendment_digest": self.amendment_digest,
            "active_chunk_count": len(self.active_chunks),
            "active_edition_ids": list(self.active_edition_ids),
            "excluded_edition_ids": list(self.excluded_edition_ids),
            "overlap_conflicts": [c.to_dict() for c in self.overlap_conflicts],
            "edition_statuses": [s.to_dict() for s in self.edition_statuses],
            "empty_state_code": self.empty_state_code,
            "clause_statuses": [s.to_dict() for s in self.clause_statuses],
        }


@dataclass(frozen=True)
class ExpiryMutationRequest:
    """Optimistic-lock request to expire or supersede an amendment edition."""

    edition_id: str
    expected_version: int
    reason: str
    superseded_by: str | None = None
    expired_at: str | None = None


@dataclass(frozen=True)
class ExpiryMutationResult:
    """Audit output after persisting an amendment expiry tombstone."""

    edition_id: str
    lease_id: str
    tenant_id: str
    previous_version: int
    new_version: int
    new_status: str
    superseded_by: str | None
    new_amendment_digest: str
    caches_invalidated: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CacheDigestBundle:
    """Composite cache slot and digest key sensitive to tenant ACL, amendment state, and config."""

    query_slot_key: str
    cache_digest_key: str
    acl_digest: str
    amendment_digest: str
    config_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
