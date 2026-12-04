"""Regression tests for clause-level partial supersession and provision continuation.

Scenario (commercial lease LEASE-A-2024-01, TENANT-AURORA):

* ED-A-AMD-2025 Clause 1.1 / Clause 3.2(b) limits the 2025 rent concession to
  2025-01-01..2025-12-31 -> a 2025 rent query must answer with ￥１２１，０００．００.
* ED-A-AMD-2025 Clause 2.1 / Clause 4.1(b) extends the rent-free period to 120
  days and caps AC overtime at ￥７，８００/month with NO end date and is never
  rewritten by ED-A-AMD-2026 -> it must remain retrievable at the current date
  even though the 2025 edition's revision window ended 2026-01-01.
* ED-A-AMD-2026 Clause 3.1 / Clause 7.3(b) explicitly rewrites early termination
  (90 days / 15% / 2-month deposit) -> the old master Clause 7.3 values must not
  be cited alongside the new ones for a current query.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from lease_rag_broker.amendment_expiry import AmendmentExpiryService
from lease_rag_broker.core import LeaseStore, load_policy_config
from lease_rag_broker.counsel_ledger import CounselLedgerService, CounselQueryRequest
from lease_rag_broker.dialogue_anchor import DialogueTurn
from lease_rag_broker.evidence_binder.calibrator import locate_best_sentence_span
from lease_rag_broker.section_slicer import SectionSlicerService

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "sample_data"
CURRENT_AS_OF = "2026-12-04T00:00:00Z"

RENT_2025_QUESTION = "我们2025年的基准月租金是多少，原来5%递增怎么算？"
BREAK_CURRENT_QUESTION = "当前提前解约通知期和违约金比例是多少？"
FREE_RENT_AC_CURRENT_QUESTION = "免租装修期一共延长了多少天，空调加时费月度封顶多少？"

FREE_RENT_AC_TEXT = (
    "补充条款 2.1 / Clause 4.1(b) 延长免租期与空调加时费封顶\n"
    "双方确认将原９０日免租装修期追加３０日，合计１２０日免租期；"
    "工作日晚间２０：００后空调加时费按每小时￥２６０．００元计费且月度封顶￥７，８００．００元。"
)


class TestClauseLevelProvisionResolution(unittest.TestCase):
    def setUp(self) -> None:
        self.store = LeaseStore(":memory:")
        self.store.load_baseline_dataset(SAMPLES_DIR / "commercial_leases_baseline.json")
        self.policy = load_policy_config()
        self.slicer = SectionSlicerService(self.policy)
        self.expiry = AmendmentExpiryService(self.store, self.policy)
        self.broker = CounselLedgerService(self.store, self.policy)
        eval_data = json.loads((SAMPLES_DIR / "legal_queries_eval.json").read_text(encoding="utf-8"))
        self.broker.calibrate_evidence_temperature(eval_data["calibration_validation_pairs"])
        self.aurora_chunks: list = []
        for ed in self.store.list_all_editions():
            if ed["tenant_id"] == "TENANT-AURORA":
                self.aurora_chunks.extend(self.slicer.slice_edition_record(ed).chunks)

    def tearDown(self) -> None:
        self.store.close()

    def ask(self, as_of: str, question: str, history=()):
        return self.broker.ask(
            CounselQueryRequest(
                session_id="REGRESSION-CLAUSE-LEVEL",
                turn_id=1,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of=as_of,
                question=question,
                history=tuple(history),
            )
        )

    def test_2025_rent_query_uses_2025_amount_and_drops_rewritten_baseline(self) -> None:
        rec = self.ask("2025-06-15T12:00:00Z", RENT_2025_QUESTION)
        self.assertFalse(rec.refused, rec.refusal_reason)
        self.assertEqual(rec.citations[0]["edition_id"], "ED-A-AMD-2025")
        self.assertIn("Clause 3.2(b)", rec.citations[0]["clause_no"])
        for keyword in ("￥１２１，０００．００", "５％", "顺延"):
            self.assertIn(keyword, rec.answer_text, f"missing {keyword} in answer: {rec.answer_text}")
        # The explicitly rewritten baseline value must not be juxtaposed.
        self.assertNotIn("１２８，５００", rec.answer_text)
        self.assertFalse(
            any(
                c["edition_id"] == "ED-A-BASE-V1" and "Clause 3.2(a)" in c["clause_no"]
                for c in rec.citations
            )
        )

    def test_current_termination_uses_2026_conditions_without_old_clause_parallel(self) -> None:
        rec = self.ask(CURRENT_AS_OF, BREAK_CURRENT_QUESTION)
        self.assertFalse(rec.refused, rec.refusal_reason)
        self.assertEqual(rec.citations[0]["edition_id"], "ED-A-AMD-2026")
        self.assertIn("Clause 7.3(b)", rec.citations[0]["clause_no"])
        for keyword in ("９０日", "１５％", "不再没收全部押金", "２个月保证金"):
            self.assertIn(keyword, rec.answer_text, f"missing {keyword}: {rec.answer_text}")
        # Old master Clause 7.3 (180日 / 25% / 没收保证金) is explicitly rewritten.
        self.assertFalse(
            any(
                c["edition_id"] == "ED-A-BASE-V1" and c["clause_no"].endswith("Clause 7.3")
                for c in rec.citations
            ),
            [ (c["edition_id"], c["clause_no"]) for c in rec.citations ],
        )
        self.assertNotIn("２５％", rec.answer_text)
        self.assertNotIn("没收已缴租赁保证金", rec.answer_text)

        window = self.expiry.resolve_active_chunks(
            tenant_id="TENANT-AURORA",
            as_of=CURRENT_AS_OF,
            isolated_chunks=self.aurora_chunks,
        )
        status_by_chunk = {s.chunk_id: s for s in window.clause_statuses}
        old_break = status_by_chunk["ED-A-BASE-V1::C04"]
        new_break = status_by_chunk["ED-A-AMD-2026::C02"]
        self.assertFalse(old_break.retained)
        self.assertEqual(old_break.superseded_by_chunk_id, "ED-A-AMD-2026::C02")
        self.assertTrue(new_break.retained)

    def test_rent_free_and_ac_cap_continue_from_2025_edition_at_current_date(self) -> None:
        rec = self.ask(CURRENT_AS_OF, FREE_RENT_AC_CURRENT_QUESTION)
        self.assertFalse(rec.refused, rec.refusal_reason)
        self.assertEqual(rec.citations[0]["edition_id"], "ED-A-AMD-2025")
        self.assertIn("Clause 4.1(b)", rec.citations[0]["clause_no"])
        top_quote = rec.citations[0]["exact_quote"]
        self.assertIn("１２０日", top_quote)
        self.assertIn("￥７，８００．００", top_quote)
        self.assertTrue(rec.citations[0]["offset_verified"])
        self.assertIn("１２０日", rec.answer_text)
        self.assertIn("￥７，８００．００", rec.answer_text)

        # Edition-level revision-cycle diagnostics are unchanged: the 2025 edition
        # window is elapsed at the current date, yet its clause continues.
        self.assertIn("ED-A-AMD-2025", rec.excluded_edition_ids)
        hop4 = next(h for h in rec.hops if h.stage == "amendment_expiry")
        self.assertGreaterEqual(hop4.metrics["clauses_continued_beyond_edition_window"], 1)

        window = self.expiry.resolve_active_chunks(
            tenant_id="TENANT-AURORA",
            as_of=CURRENT_AS_OF,
            isolated_chunks=self.aurora_chunks,
        )
        status_by_chunk = {s.chunk_id: s for s in window.clause_statuses}
        continued = status_by_chunk["ED-A-AMD-2025::C02"]
        rent_concession = status_by_chunk["ED-A-AMD-2025::C01"]
        self.assertTrue(continued.retained, continued.exclusion_reason)
        self.assertEqual(continued.relation, "cumulative")
        self.assertFalse(rent_concession.retained)
        self.assertEqual(rent_concession.exclusion_reason, "clause_window_elapsed")
        self.assertTrue(any(c.chunk_id == "ED-A-AMD-2025::C02" for c in window.active_chunks))

    def test_anchored_followup_still_answers_rent_free_cap_with_keywords(self) -> None:
        """Eval session SES-AURORA-RENT turn 2 with dialogue history."""
        turn1 = self.ask("2025-06-15T12:00:00Z", RENT_2025_QUESTION)
        history = (
            DialogueTurn(
                turn_id=1,
                question=RENT_2025_QUESTION,
                answer_summary=turn1.answer_text,
                cited_clause_no=turn1.citations[0]["clause_no"],
                cited_edition_id=turn1.citations[0]["edition_id"],
            ),
        )
        rec = self.ask(
            "2025-06-15T12:00:00Z",
            "那份补充协议里免租装修期一共延长了多少天，空调加时费封顶多少？",
            history=history,
        )
        self.assertFalse(rec.refused, rec.refusal_reason)
        self.assertEqual(rec.citations[0]["edition_id"], "ED-A-AMD-2025")
        self.assertIn("１２０日", rec.answer_text)
        self.assertIn("￥７，８００．００", rec.answer_text)

    def test_lease_term_end_still_yields_empty_clause_corpus(self) -> None:
        """At the master lease end boundary every clause (open-ended included) drops."""
        window = self.expiry.resolve_active_chunks(
            tenant_id="TENANT-AURORA",
            as_of="2027-01-01T00:00:00Z",
            isolated_chunks=self.aurora_chunks,
        )
        self.assertEqual(window.active_chunks, ())
        self.assertEqual(window.empty_state_code, "NO_ACTIVE_AMENDMENT_EDITION")
        self.assertTrue(all(not s.retained for s in window.clause_statuses))

    def test_tombstoned_edition_hard_excluded_even_with_open_clauses(self) -> None:
        from lease_rag_broker.amendment_expiry import ExpiryMutationRequest

        self.expiry.expire_amendment(
            ExpiryMutationRequest(
                edition_id="ED-A-AMD-2026",
                expected_version=1,
                reason="regression_whole_edition_void",
            )
        )
        window = self.expiry.resolve_active_chunks(
            tenant_id="TENANT-AURORA",
            as_of="2026-06-01T00:00:00Z",
            isolated_chunks=self.aurora_chunks,
        )
        self.assertTrue(all(c.edition_id != "ED-A-AMD-2026" for c in window.active_chunks))
        status = next(s for s in window.clause_statuses if s.edition_id == "ED-A-AMD-2026")
        self.assertFalse(status.retained)
        self.assertTrue(status.exclusion_reason.startswith("edition_status_"))

    def test_binder_combines_semicolon_facts_into_one_verified_span(self) -> None:
        g_start, g_end, quote, overlap = locate_best_sentence_span(
            FREE_RENT_AC_TEXT,
            chunk_char_start=124,
            query_text="免租装修期一共延长了多少天，空调加时费月度封顶多少？",
        )
        self.assertIn("１２０日", quote)
        self.assertIn("￥７，８００．００", quote)
        self.assertEqual(FREE_RENT_AC_TEXT[g_start - 124 : g_end - 124], quote)
        self.assertGreaterEqual(overlap, 0.5)


if __name__ == "__main__":
    unittest.main()
