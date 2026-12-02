import unittest
from unittest.mock import patch

from google.adk.agents import BaseAgent, LoopAgent, SequentialAgent
from google.adk.events import Event, EventActions
from streamlit.testing.v1 import AppTest
import textstat

from faithfulmed.pipeline_ui import PipelineResult, run_pipeline
from faithfulmed.readability_scores import ReadabilityScores, score_readability


class FixtureAgent(BaseAgent):
    async def _run_async_impl(self, ctx):
        outputs = [
            ("Extractor", "atoms", {"atoms": [{"text": "No nausea."}]}),
            ("Simplifier", "draft", "Initial draft"),
            ("readability", "text", "Readable draft"),
            ("Verifier", "verdict", "First review"),
            ("Refiner", "text", "Revised draft"),
            ("Verifier", "verdict", "Second review"),
            ("Refiner", "text", "Final explanation"),
        ]
        for author, key, value in outputs:
            yield Event(author=author, actions=EventActions(state_delta={key: value}))


class ErrorAgent(BaseAgent):
    async def _run_async_impl(self, ctx):
        yield Event(author="Extractor", actions=EventActions(state_delta={"atoms": []}))
        yield Event(author="Verifier", error_code="TEST_ERROR", error_message="failed")


class MissingFinalAgent(BaseAgent):
    async def _run_async_impl(self, ctx):
        yield Event(author="Extractor", actions=EventActions(state_delta={"atoms": []}))


class EmptyFinalAgent(BaseAgent):
    async def _run_async_impl(self, ctx):
        yield Event(author="readability", actions=EventActions(state_delta={"text": "  "}))


class MissingVerifierAgent(BaseAgent):
    async def _run_async_impl(self, ctx):
        yield Event(author="readability", actions=EventActions(state_delta={"text": "Draft."}))


class FixtureReadability(BaseAgent):
    async def _run_async_impl(self, ctx):
        yield Event(author=self.name, actions=EventActions(state_delta={"text": "Readable draft."}))


class PipelineRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_adk_runner_records_outputs_and_loop_history(self):
        result = PipelineResult()
        updates = []
        await run_pipeline(
            "A sample note",
            result,
            lambda current: updates.append(sum(map(len, current.outputs.values()))),
            agent=FixtureAgent(name="FixturePipeline"),
        )
        self.assertEqual(updates, list(range(1, 8)))
        self.assertEqual(result.outputs["Verifier"], ["First review", "Second review"])
        self.assertEqual(result.outputs["Refiner"], ["Revised draft", "Final explanation"])
        self.assertEqual(result.current_text, "Final explanation")
        self.assertEqual(result.last_verified_text, "Revised draft")

    async def test_adk_error_keeps_partial_outputs_and_raises(self):
        result = PipelineResult()
        with self.assertRaisesRegex(RuntimeError, "TEST_ERROR"):
            await run_pipeline("A sample note", result, lambda _: None, ErrorAgent(name="Error"))
        self.assertEqual(result.outputs["Extractor"], [[]])

    async def test_missing_final_output_is_failure(self):
        result = PipelineResult()
        with self.assertRaisesRegex(RuntimeError, "without a final"):
            await run_pipeline("A sample note", result, lambda _: None, MissingFinalAgent(name="Missing"))

    async def test_empty_final_output_is_failure(self):
        result = PipelineResult()
        with self.assertRaisesRegex(ValueError, "no usable text"):
            await run_pipeline("A sample note", result, lambda _: None, EmptyFinalAgent(name="Empty"))

    async def test_empty_note_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Enter a medical note"):
            await run_pipeline("  ", PipelineResult(), lambda _: None)

    async def test_missing_verifier_is_failure(self):
        with self.assertRaisesRegex(RuntimeError, "without a verifier report"):
            await run_pipeline("A sample note", PipelineResult(), lambda _: None, MissingVerifierAgent(name="Missing"))

    def test_only_expected_author_and_key_are_recorded(self):
        result = PipelineResult()
        self.assertFalse(result.record("Other", {"draft": "ignored"}))
        self.assertFalse(result.record("Verifier", {"draft": "ignored"}))
        self.assertEqual(result.outputs, {})

    async def test_integrated_pipeline_loop_exposes_real_report_and_last_refinement(self):
        from faithfulmed.adk_pipeline import ExtractAtomsStep, RefineStep, SimplifyStep, VerifyStep
        from faithfulmed.agents.extractor import ExtractionRecord, StoredAtom
        from faithfulmed.agents.refiner import Change, RefinedOutput
        from faithfulmed.agents.simplifier import SimplifiedOutput
        from faithfulmed.agents.verifier import ClaimCheck, VerifierJudgment, build_report

        atom = StoredAtom(
            text="No nausea.", source_quote="No nausea.", type="symptom",
            assertion="absent", fact_id="F001", char_start=0, char_end=10,
        )
        extraction = ExtractionRecord(atoms=[atom])
        draft = SimplifiedOutput(simplified_text="No nausea.", source_metadata=[])
        judgment = VerifierJudgment(
            claims=[ClaimCheck(
                claim="No nausea.", label="supported",
                evidence="No nausea.", severity="minor",
            )],
            omissions=[],
        )
        report = build_report(judgment, 1, [])
        report.needs_revision = True
        pipeline = SequentialAgent(name="TestIntegrated", sub_agents=[
            ExtractAtomsStep(name="Extractor"),
            SimplifyStep(name="Simplifier"),
            FixtureReadability(name="readability"),
            LoopAgent(name="RefineLoop", max_iterations=2, sub_agents=[
                VerifyStep(name="Verifier"), RefineStep(name="Refiner"),
            ]),
        ])
        result = PipelineResult()
        active_stages = []
        with (
            patch("faithfulmed.adk_pipeline.extract_atoms", return_value=extraction),
            patch("faithfulmed.adk_pipeline.build_grounding", return_value=[]),
            patch("faithfulmed.adk_pipeline.simplify", return_value=draft),
            patch("faithfulmed.adk_pipeline.verify", return_value=report) as verify,
            patch("faithfulmed.adk_pipeline.refine", side_effect=[
                RefinedOutput(refined_text="First revision.", changes=[
                    Change(problem_id="C1", old_text="Readable draft.", new_text="First revision."),
                ]),
                RefinedOutput(refined_text="Second revision.", changes=[]),
            ]),
        ):
            await run_pipeline(
                "No nausea.", result,
                lambda current: active_stages.append(current.active_stage),
                pipeline,
            )
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(len(result.outputs["Verifier"]), 2)
        self.assertEqual(result.outputs["Verifier"][-1]["total_facts"], 1)
        self.assertEqual(result.last_verified_text, "First revision.")
        self.assertEqual(result.current_text, "Second revision.")
        stage_starts = [stage for i, stage in enumerate(active_stages) if i == 0 or stage != active_stages[i - 1]]
        self.assertEqual(stage_starts, [
            "Extractor", "Simplifier", "readability", "Verifier", "Refiner", "Verifier", "Refiner"
        ])


class StreamlitAppTests(unittest.TestCase):
    def test_initial_screen_and_empty_input(self):
        app = AppTest.from_file("streamlit_app.py").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.metric)
        self.assertIn("prototype", app.warning[0].value.lower())
        app.text_area[0].set_value("  ")
        app.button[0].click().run()
        self.assertIn("Enter a medical note", app.error[0].value)
        self.assertFalse(app.success)

    def test_refiner_is_skipped_when_verifier_does_not_request_revision(self):
        async def successful_run(note, result, on_update):
            result.active_stage = "readability"
            result.record("readability", {"text": "A sample explanation."})
            result.active_stage = "Verifier"
            result.record("Verifier", {"verdict": {"needs_revision": False}})
            on_update(result)

        with patch("faithfulmed.pipeline_ui.run_pipeline", successful_run):
            app = AppTest.from_file("streamlit_app.py").run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            journey = next(
                item.value for item in app.markdown
                if '<div class="fm-journey-grid"' in item.value
            )
            self.assertIn("fm-stage-card stage-5 is-skipped", journey)
            self.assertIn(">Skipped<", journey)
            self.assertIn("No revision requested.", journey)
            # A skipped stage is settled, not outstanding: two done plus the skip.
            self.assertIn("3 of 5", journey)

    def test_failed_stage_and_unreached_refiner_are_not_shown_as_skipped(self):
        async def failed_run(note, result, on_update):
            result.active_stage = "Verifier"
            on_update(result)
            raise RuntimeError("model unavailable")

        with patch("faithfulmed.pipeline_ui.run_pipeline", failed_run):
            app = AppTest.from_file("streamlit_app.py").run()
            app.button[0].click().run()
            journey = next(
                item.value for item in app.markdown
                if '<div class="fm-journey-grid"' in item.value
            )
            self.assertIn("Stopped at Verifier", journey)
            self.assertIn("fm-stage-card stage-4 is-failed", journey)
            # Unreached stages stay waiting; only a completed run can skip the refiner.
            self.assertNotIn("fm-stage-card stage-5 is-skipped", journey)
            self.assertIn("fm-stage-card stage-5 is-waiting", journey)

    def test_success_and_failure_show_actual_outputs(self):
        explanation = (
            "**Problems and Lab Results:**\n"
            "* You have rectal bleeding.\n"
            "* No known allergies.\n\n"
            "**Medical History:**\n"
            "* The patient denies nausea."
        )

        async def successful_run(note, result, on_update):
            result.record("Extractor", {"atoms": {"atoms": [{"source_quote": "No nausea."}]}})
            result.record("readability", {"text": explanation})
            on_update(result)

        with patch("faithfulmed.pipeline_ui.run_pipeline", successful_run):
            app = AppTest.from_file("streamlit_app.py").run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            # The journey marks completion without adding a separate status banner.
            journey = next(
                item.value for item in app.markdown
                if '<div class="fm-journey-grid"' in item.value
            )
            self.assertIn("fm-meter-stage is-live", journey)
            self.assertIn(">Complete<", journey)
            self.assertIn("fm-stage-card stage-1 is-done", journey)
            self.assertIn(explanation, [item.value for item in app.markdown])
            self.assertEqual(app.metric[0].value, f"{textstat.flesch_kincaid_grade(explanation):.2f}")
            self.assertEqual(app.metric[1].value, f"{textstat.flesch_reading_ease(explanation):.2f}")
            self.assertTrue(app.json)

        async def failed_run(note, result, on_update):
            result.record("Extractor", {"atoms": []})
            on_update(result)
            raise RuntimeError("model unavailable")

        with patch("faithfulmed.pipeline_ui.run_pipeline", failed_run):
            app.button[0].click().run()
            self.assertIn("model unavailable", app.error[0].value)
            self.assertFalse(app.success)
            self.assertNotIn(explanation, [item.value for item in app.markdown])
            self.assertFalse(app.metric)

    def test_grade_target_uses_unrounded_score(self):
        async def successful_run(note, result, on_update):
            result.record("readability", {"text": "A sample explanation."})
            on_update(result)

        with patch("faithfulmed.pipeline_ui.run_pipeline", successful_run):
            app = AppTest.from_file("streamlit_app.py").run()
            with patch("faithfulmed.readability_scores.score_readability", return_value=ReadabilityScores(8.0, 6.0)):
                app.button[0].click().run()
                self.assertTrue(any("meets" in item.value for item in app.success))
            with patch("faithfulmed.readability_scores.score_readability", return_value=ReadabilityScores(8.001, 6.0)):
                app.button[0].click().run()
                self.assertTrue(any("above" in item.value for item in app.warning))

    def test_missing_readable_words_does_not_show_a_score(self):
        async def successful_run(note, result, on_update):
            result.record("readability", {"text": "** ### ---"})
            on_update(result)

        with patch("faithfulmed.pipeline_ui.run_pipeline", successful_run):
            app = AppTest.from_file("streamlit_app.py").run()
            app.button[0].click().run()
            self.assertFalse(app.metric)
            self.assertTrue(any("no words" in item.value for item in app.warning))

    def test_verifier_fields_and_unverified_final_text(self):
        report = {
            "faithfulness_score": 0.75,
            "addition_count": 1,
            "omission_count": 2,
            "total_facts": 8,
            "hallucination": False,
            "needs_revision": True,
            "false_coverage": [2, 4],
            "claims": [{"label": "supported"}],
        }

        async def successful_run(note, result, on_update):
            result.record("readability", {"text": "First draft."})
            result.record("Verifier", {"verdict": report})
            result.record("Refiner", {"text": "Revised final explanation."})
            on_update(result)

        with patch("faithfulmed.pipeline_ui.run_pipeline", successful_run):
            app = AppTest.from_file("streamlit_app.py").run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            metrics = {item.label: item.value for item in app.metric}
            self.assertEqual(metrics["Faithfulness"], "75.0%")
            self.assertEqual(metrics["Additions"], "1")
            self.assertEqual(metrics["Omissions"], "2")
            self.assertEqual(metrics["Total facts"], "8")
            self.assertEqual(metrics["Major hallucination flagged"], "No")
            self.assertEqual(metrics["Revision needed"], "Yes")
            self.assertTrue(any("changed after this report" in item.value for item in app.warning))
            self.assertIn("Revised final explanation.", [item.value for item in app.markdown])
            self.assertTrue(any("2, 4" in item.value for item in app.markdown))

    def test_missing_or_invalid_verifier_fields_are_unavailable(self):
        async def successful_run(note, result, on_update):
            result.record("readability", {"text": "First draft."})
            result.record("Verifier", {"verdict": {"addition_count": True, "false_coverage": None}})
            on_update(result)

        with patch("faithfulmed.pipeline_ui.run_pipeline", successful_run):
            app = AppTest.from_file("streamlit_app.py").run()
            app.button[0].click().run()
            metrics = {item.label: item.value for item in app.metric}
            self.assertEqual(metrics["Additions"], "Unavailable")
            self.assertEqual(metrics["Revision needed"], "Unavailable")
            self.assertTrue(any("False coverage: Unavailable" in item.value for item in app.markdown))
            self.assertTrue(any("assessed the current explanation" in item.value for item in app.caption))


class ReadabilityTests(unittest.TestCase):
    def test_calculates_from_exact_final_text(self):
        text = "**Summary:**\n* The patient has a headache.\n* The patient can rest."
        scores = score_readability(text)
        self.assertEqual(scores.grade, textstat.flesch_kincaid_grade(text))
        self.assertEqual(scores.smog, textstat.smog_index(text))

    def test_no_words_is_not_a_zero_score(self):
        with self.assertRaisesRegex(ValueError, "no words"):
            score_readability("** ### ---")


if __name__ == "__main__":
    unittest.main()
