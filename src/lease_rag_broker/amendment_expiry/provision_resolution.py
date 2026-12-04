"""Clause-level effectiveness and explicit-rewrite graph (partial edition supersession).

The edition window ledger answers which revision cycle is in force at ``as_of``
(``[effective_start, effective_end)`` plus stored lifecycle status). That
edition-level partition must not erase every clause inside a retired edition:

* A clause whose text states its own validity range (e.g. a 2025-only rent
  discount "自２０２５年１月１日起至２０２５年１２月３１日止") is bounded by
  those dates; an inclusive Chinese end date maps to the next day 00:00 UTC so
  the engine's half-open convention keeps ``2025-12-31T23:59:59Z`` covered and
  ``2026-01-01T00:00:00Z`` excluded.
* A clause with no end date (e.g. the extended rent-free period and the AC
  overtime cap) stays in force beyond its edition's nominal window end, bounded
  by the underlying master lease term.
* Only a later clause in the same provision family that *explicitly rewrites*
  the earlier terms suppresses the old chunk. Cumulative supplements
  ("追加３０日，合计１２０日") coexist with the base clause.
* An edition carrying an explicit tombstone status (``expired`` /
  ``superseded`` / ``revoked`` via the optimistic-lock expiry flow) is still
  hard-excluded as a whole.

The module is pure standard-library logic over sliced :class:`ClauseChunk`
records; it never mutates the SQLite store.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timedelta, timezone
from typing import Any

from lease_rag_broker.amendment_expiry.contracts import ClauseProvisionStatus
from lease_rag_broker.amendment_expiry.window_ledger import format_iso_utc, parse_iso_utc
from lease_rag_broker.section_slicer.contracts import ClauseChunk

#: Stored edition statuses produced by the optimistic-lock expiry/tombstone flow.
HARD_EDITION_STATUSES: frozenset[str] = frozenset({"expired", "superseded", "revoked"})

_CN_DATE_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_CLAUSE_FAMILY_RE = re.compile(
    r"Clause\s+(\d+(?:\.\d+)*)(?:\s*\(([a-z0-9]+)\))?",
    re.IGNORECASE,
)
_CN_NUM_CLAUSE_RE = re.compile(r"第\s*([0-9０-９]+(?:[\.．][0-9０-９]+)*)\s*条")

#: Markers of an explicit value substitution / repeal of earlier terms.
_REPLACE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        r"调整为",
        r"变更为",
        r"修改为",
        r"修订为",
        r"改为",
        r"缩短为",
        r"延长为",
        r"取消",
        r"不再",
        r"废止",
        r"作废",
        r"失效",
        r"取代",
        r"替代",
        r"由[^，。；,;]{0,24}(?:缩短|调整|变更|修改|提高|降低|改写)[为成]",
    )
)

#: Markers of cumulative/additive supplementation that does not replace base terms.
_CUMULATIVE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        r"追加",
        r"合计",
        r"新增",
        r"增补",
        r"增加",
        r"延长",
        r"在原[^。；;\n]{0,16}基础上",
        r"另行约定",
    )
)

#: Temporary value concessions with their own bounded period (displace earlier
#: values only while the clause's own window is in force).
_TEMPORARY_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern) for pattern in (r"暂按", r"临时(?:调整|减免|优惠|执行)")
)


def _nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


def _letter_revision_rank(suffix: str) -> int:
    """Map ``(a)``/``(b)``/``(c)`` revision suffixes to monotonic ranks."""
    token = (suffix or "").strip().lower()
    if not token:
        return 0
    if token[0].isalpha():
        return max(0, ord(token[0]) - ord("a"))
    match = re.match(r"\d+", token)
    return int(match.group(0)) if match else 0


def parse_provision_identity(clause_no: str, chunk_id: str = "") -> tuple[str, int]:
    """Derive the stable provision family key and revision rank from a heading.

    The bilingual headings always carry the canonical English clause number
    (``Clause 3.2(b)``); the parenthetical letter is the within-family revision
    sequence. Chinese-only / unparsed headings fall back to a unique family so
    they can never be wrongly merged with another clause.
    """
    text = _nfkc(clause_no)
    match = _CLAUSE_FAMILY_RE.search(text)
    if match:
        return f"clause:{match.group(1)}", _letter_revision_rank(match.group(2) or "")
    match = _CN_NUM_CLAUSE_RE.search(text)
    if match:
        number = _nfkc(match.group(1)).replace("．", ".").replace("，", ".")
        return f"cn-clause:{number}", 0
    return f"unique:{chunk_id or clause_no}", 0


def parse_clause_time_bounds(raw_text: str) -> tuple[datetime | None, datetime | None]:
    """Parse explicit clause-level ``[start, end)`` bounds from raw clause text.

    Fullwidth calendar digits are normalized via NFKC. An inclusive range end
    ("至２０２５年１２月３１日止") is converted to the exclusive next-day
    boundary. A start-only "自…起" yields ``(start, None)`` (open end).
    """
    text = _nfkc(raw_text)
    dates = list(_CN_DATE_RE.finditer(text))
    if not dates:
        return None, None

    def to_datetime(match: re.Match[str]) -> datetime:
        return datetime(
            int(match.group(1)),
            int(match.group(2)),
            int(match.group(3)),
            tzinfo=timezone.utc,
        )

    start = to_datetime(dates[0])
    end: datetime | None = None
    first = dates[0]
    if len(dates) >= 2:
        second = dates[1]
        between = text[first.end() : second.start()]
        has_start_connector = "起" in between or "起" in text[first.end() : first.end() + 2]
        has_range_connector = bool(re.search(r"[至到]|—|–|～|~", between))
        if has_start_connector and has_range_connector:
            # "至 YYYY年M月D日止" covers that whole day -> exclusive next midnight.
            end = to_datetime(second) + timedelta(days=1)
            return start, end

    before = text[max(0, first.start() - 3) : first.start()]
    after = text[first.end() : first.end() + 3]
    if "自" in before or "起" in after:
        return start, None
    # Bare date mention without a temporal connector: do not invent a window.
    return None, None


def classify_provision_relation(normalized_text: str) -> str:
    """Classify how a later clause relates to earlier clauses of the same family.

    Returns one of ``replace``, ``replace_time_limited``, ``cumulative``,
    ``base``.
    """
    text = _nfkc(normalized_text)
    if any(pattern.search(text) for pattern in _REPLACE_PATTERNS):
        return "replace"
    if any(pattern.search(text) for pattern in _CUMULATIVE_PATTERNS):
        return "cumulative"
    if any(pattern.search(text) for pattern in _TEMPORARY_PATTERNS):
        return "replace_time_limited"
    return "base"


def resolve_clause_provisions(
    *,
    chunks: list[ClauseChunk] | tuple[ClauseChunk, ...],
    editions_by_id: dict[str, dict[str, Any]],
    as_of: str,
) -> tuple[tuple[ClauseChunk, ...], tuple[ClauseProvisionStatus, ...]]:
    """Resolve per-chunk temporal validity and family rewrite suppression.

    Returns ``(active_chunks, clause_statuses)`` where ``active_chunks`` is the
    clause-level candidate set to feed the reranker and ``clause_statuses`` is
    the full audit diagnostic for every input chunk.
    """
    as_of_dt = parse_iso_utc(as_of)

    master_bounds: dict[str, tuple[datetime, datetime]] = {}
    for edition in editions_by_id.values():
        if str(edition.get("edition_type", "amendment")) != "master_lease":
            continue
        lease_id = str(edition["lease_id"])
        if lease_id in master_bounds:
            continue
        try:
            master_bounds[lease_id] = (
                parse_iso_utc(str(edition["effective_start"])),
                parse_iso_utc(str(edition["effective_end"])),
            )
        except (KeyError, ValueError):
            continue

    rows: list[dict[str, Any]] = []
    for chunk in chunks:
        edition = editions_by_id.get(str(chunk.edition_id))
        family, rank = parse_provision_identity(chunk.clause_no, chunk.chunk_id)
        relation = classify_provision_relation(chunk.normalized_text)
        stored_status = str(edition.get("status", "active")) if edition else "active"
        hard_excluded = stored_status in HARD_EDITION_STATUSES

        if edition is not None:
            edition_start = parse_iso_utc(str(edition["effective_start"]))
            edition_end = parse_iso_utc(str(edition["effective_end"]))
        else:
            edition_start = as_of_dt
            edition_end = as_of_dt

        lease_start, lease_end = master_bounds.get(
            str(chunk.lease_id), (edition_start, edition_end)
        )

        clause_start, clause_end = parse_clause_time_bounds(chunk.raw_excerpt)
        # Left bound: a clause cannot predate either its own stated start or its edition.
        lower = edition_start
        if clause_start is not None:
            lower = max(lower, clause_start)
        # Right bound: an explicit clause end wins (capped by the lease term); an
        # open-ended clause survives its edition window end up to the lease term.
        if clause_end is not None:
            upper = min(clause_end, lease_end)
        else:
            upper = lease_end

        window_valid = upper > lower
        time_effective = (
            not hard_excluded
            and window_valid
            and lower <= as_of_dt < upper
        )

        if hard_excluded:
            reason = f"edition_status_{stored_status}"
        elif not window_valid:
            reason = "invalid_clause_window"
        elif as_of_dt < lower:
            reason = "clause_not_yet_effective"
        elif as_of_dt >= upper:
            reason = "clause_window_elapsed"
        else:
            reason = ""

        rows.append(
            {
                "chunk": chunk,
                "family": family,
                "rank": rank,
                "relation": relation,
                "lower": lower,
                "upper": upper,
                "time_effective": time_effective,
                "reason": reason,
            }
        )

    # Build the within-family explicit-rewrite graph among currently effective clauses.
    suppressed_by: dict[str, str] = {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row["time_effective"]:
            key = (str(row["chunk"].lease_id), str(row["family"]))
            groups.setdefault(key, []).append(row)

    for group in groups.values():
        group.sort(
            key=lambda row: (
                int(row["rank"]),
                row["lower"],
                row["chunk"].char_start,
                row["chunk"].chunk_id,
            )
        )
        for index, newer in enumerate(group):
            if str(newer["relation"]) not in ("replace", "replace_time_limited"):
                continue
            for older in group[:index]:
                same_rank_earlier = (
                    int(older["rank"]) == int(newer["rank"])
                    and older["lower"] < newer["lower"]
                )
                if int(older["rank"]) < int(newer["rank"]) or same_rank_earlier:
                    suppressed_by[str(older["chunk"].chunk_id)] = str(
                        newer["chunk"].chunk_id
                    )

    statuses: list[ClauseProvisionStatus] = []
    active_chunks: list[ClauseChunk] = []
    for row in rows:
        chunk: ClauseChunk = row["chunk"]
        suppressor = suppressed_by.get(str(chunk.chunk_id), "")
        retained = bool(row["time_effective"]) and not suppressor
        reason = str(row["reason"])
        if suppressor:
            reason = f"superseded_by_clause:{suppressor}"
        if retained:
            active_chunks.append(chunk)
        statuses.append(
            ClauseProvisionStatus(
                chunk_id=str(chunk.chunk_id),
                edition_id=str(chunk.edition_id),
                lease_id=str(chunk.lease_id),
                provision_family=str(row["family"]),
                revision_rank=int(row["rank"]),
                relation=str(row["relation"]),
                clause_start=format_iso_utc(row["lower"]),
                clause_end=format_iso_utc(row["upper"]),
                time_effective_at_ts=bool(row["time_effective"]),
                retained=retained,
                exclusion_reason=reason,
                superseded_by_chunk_id=suppressor,
            )
        )

    return tuple(active_chunks), tuple(statuses)
