
"""
extractor_ablation.py

Tests the necessity of the Extractor's custom source-validation process.

Conditions:
1. full_pipeline: Extractor with validation -> Simplifier -> Readability -> Verifier -> Refiner
2. extractor_no_validation: Extractor without custom source validation -> Simplifier -> Readability -> Verifier -> Refiner

Run with: python -m experiments.extractor_ablation
"""

import os
import getpass
import asyncio
import time
import uuid
import random
import ssl
from pathlib import Path
from typing import AsyncGenerator
from asyncio import to_thread

import pandas as pd
from textstat import textstat
import nltk

# Bypass macOS Python SSL certificate verification for NLTK downloads
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download("cmudict", quiet=True)

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.agents import SequentialAgent, BaseAgent, LoopAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.genai import types

# Import existing pipeline components
from faithfulmed.adk_pipeline import (
    ExtractAtomsStep,
    SimplifyStep,
    VerifyStep,
    RefineStep,
    ReadabilityStep,
)

# Import the new no-validation extraction function
from faithfulmed.agents.extractor import extract_atoms_no_validation


# --------------------------------------------------
# API configuration
# --------------------------------------------------

if not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = getpass.getpass(
        "Enter your Gemini API key: "
    )

os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "FALSE"

RESULTS_FILE = Path("experiments/extractor_ablation_results.csv")


# --------------------------------------------------
# Ablation Steps
# --------------------------------------------------

class NoValidationExtractorStep(BaseAgent):
    """
    Runs the Extractor without custom source-validation checks,
    correction attempts, or atom dropping.
    """

    async def _run_async_impl(
        self,
        ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:

        note = ctx.session.state.get("source_note", "")

        if not note.strip():
            raise ValueError("Nothing to extract.")

        extraction = await to_thread(
            extract_atoms_no_validation,
            note
        )

        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            actions=EventActions(
                state_delta={
                    "source_note": note,
                    "atoms": [
                        atom.model_dump()
                        for atom in extraction.atoms
                    ],
                }
            ),
        )


# --------------------------------------------------
# Pipeline Builders
# --------------------------------------------------

def build_refine_loop(prefix: str):
    return LoopAgent(
        name=f"{prefix}RefineLoop",
        sub_agents=[
            VerifyStep(name=f"{prefix}Verifier"),
            RefineStep(name=f"{prefix}Refiner"),
        ],
        max_iterations=2,
    )


# Condition 1: Original Extractor with validation
pipeline_full = SequentialAgent(
    name="FullPipeline",
    sub_agents=[
        ExtractAtomsStep(name="FullExtractor"),
        SimplifyStep(name="FullSimplifier"),
        ReadabilityStep(name="FullReadability"),
        build_refine_loop("Full"),
    ],
)


# Condition 2: Extractor without custom validation
pipeline_no_validation = SequentialAgent(
    name="NoValidationPipeline",
    sub_agents=[
        NoValidationExtractorStep(name="NoValidationExtractor"),
        SimplifyStep(name="NoValidationSimplifier"),
        ReadabilityStep(name="NoValidationReadability"),
        build_refine_loop("NoValidation"),
    ],
)


# --------------------------------------------------
# Execution Logic
# --------------------------------------------------

async def run_pipeline(agent, medical_text):
    session_service = InMemorySessionService()
    app_name = "extractor_ablation"
    user_id = "researcher"
    session_id = str(uuid.uuid4())

    await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        state={"source_note": medical_text},
    )

    runner = Runner(
        agent=agent,
        app_name=app_name,
        session_service=session_service,
    )

    message = types.Content(
        role="user",
        parts=[types.Part(text="Start")],
    )

    start = time.perf_counter()

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=message,
    ):
        if event.error_code:
            raise RuntimeError(
                event.error_message or event.error_code
            )

    latency = time.perf_counter() - start

    session = await session_service.get_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
    )

    return {
        "output": session.state.get("text", ""),
        "verdict": session.state.get("verdict", {}),
        "latency_seconds": latency,
    }


# --------------------------------------------------
# Error Handling
# --------------------------------------------------

async def run_with_retries(agent, medical_text, max_attempts=5):
    for attempt in range(1, max_attempts + 1):
        try:
            return await run_pipeline(agent, medical_text)

        except Exception as error:
            error_text = str(error).lower()

            temporary_error = any(
                phrase in error_text
                for phrase in [
                    "503",
                    "unavailable",
                    "high demand",
                    "429",
                    "resource_exhausted",
                    "rate limit",
                ]
            )

            if not temporary_error or attempt == max_attempts:
                raise

            wait_seconds = min(
                70,
                15 * (2 ** (attempt - 1)) + random.uniform(0, 3),
            )

            print(
                f"Temporary API error. Attempt {attempt}/{max_attempts}. "
                f"Retrying in {wait_seconds:.1f}s..."
            )

            await asyncio.sleep(wait_seconds)


# --------------------------------------------------
# Results Saving and Loading
# --------------------------------------------------

def save_results(results):
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)

    temp_file = RESULTS_FILE.with_suffix(".csv.tmp")
    df.to_csv(temp_file, index=False)
    temp_file.replace(RESULTS_FILE)


def load_results():
    if not RESULTS_FILE.exists():
        return []

    try:
        return pd.read_csv(RESULTS_FILE).to_dict("records")
    except pd.errors.EmptyDataError:
        return []


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate_output(case_id, name, source, result):
    output = result["output"] or ""
    verdict = result["verdict"]

    return {
        "case_id": case_id,
        "pipeline": name,
        "source_note": source,
        "output": output,
        "latency_seconds": round(
            result["latency_seconds"], 2
        ),
        "reading_grade": (
            round(textstat.flesch_kincaid_grade(output), 2)
            if output.strip()
            else None
        ),
        "smog_score": (
            round(textstat.smog_index(output), 2)
            if output.strip()
            else None
        ),
        "faithfulness_score": verdict.get(
            "faithfulness_score", None
        ),
        "omission_count": verdict.get(
            "omission_count", None
        ),
        "hallucination": verdict.get(
            "hallucination", None
        ),
    }


# --------------------------------------------------
# Main Loop
# --------------------------------------------------

async def main():

    # Use the same notes as the Simplifier ablation
    medical_notes = [
        {
            "id": "case_1_diabetes",
            "text": (
                "Patient is a 45yo male with a 5-year history "
                "of type 2 diabetes. HbA1c is 8.2%. He was "
                "started on metformin 500mg BID. No complaints "
                "of hypoglycemia."
            ),
        },
        {
            "id": "case_2_cardiac",
            "text": (
                "The patient presents with acute shortness of "
                "breath and bilateral lower extremity edema. "
                "EKG shows atrial fibrillation. BNP is elevated "
                "at 1200. Started on furosemide."
            ),
        },
        {
            "id": "case_3_infection",
            "text": (
                "Patient with a history of COPD presents with "
                "increased sputum production and fever. Chest "
                "X-ray reveals a right lower lobe infiltrate. "
                "Prescribed azithromycin."
            ),
        },
    ]

    pipelines = [
        ("full_pipeline", pipeline_full),
        ("extractor_no_validation", pipeline_no_validation),
    ]

    results = load_results()

    completed = {
        (str(row["case_id"]), str(row["pipeline"]))
        for row in results
        if pd.notna(row.get("output"))
    }

    print(f"\nLoaded {len(completed)} previously completed runs.")

    failures = []

    for case in medical_notes:
        print(f"\n========== {case['id']} ==========")

        for name, agent in pipelines:
            run_key = (case["id"], name)

            if run_key in completed:
                print(
                    f"Skipping completed: {case['id']} / {name}"
                )
                continue

            print(f"Running {name}...", flush=True)

            try:
                result = await run_with_retries(
                    agent,
                    case["text"],
                )

                if not result["output"].strip():
                    raise ValueError(
                        "Pipeline returned an empty output."
                    )

                row = evaluate_output(
                    case["id"],
                    name,
                    case["text"],
                    result,
                )

                # Replace incomplete/previous runs for this key
                results = [
                    r for r in results
                    if (
                        str(r["case_id"]),
                        str(r["pipeline"]),
                    ) != run_key
                ]

                results.append(row)
                save_results(results)
                completed.add(run_key)

                print(
                    f"Latency: {row['latency_seconds']} | "
                    f"FKGL: {row['reading_grade']} | "
                    f"Hallucination: {row['hallucination']}"
                )

            except Exception as error:
                failures.append({
                    "case_id": case["id"],
                    "pipeline": name,
                    "error": str(error),
                })

                print(
                    f"FAILED: {case['id']} / {name}\n"
                    f"Reason: {error}"
                )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    print("\n========== SUMMARY ==========")

    if results:
        df = pd.DataFrame(results)

        summary = df.groupby("pipeline")[
            [
                "latency_seconds",
                "reading_grade",
                "smog_score",
                "faithfulness_score",
                "omission_count",
            ]
        ].mean().round(2)

        print(summary)

    if failures:
        print("\n========== FAILED RUNS ==========")

        for failure in failures:
            print(
                f"{failure['case_id']} / "
                f"{failure['pipeline']}: "
                f"{failure['error']}"
            )


if __name__ == "__main__":
    asyncio.run(main())
