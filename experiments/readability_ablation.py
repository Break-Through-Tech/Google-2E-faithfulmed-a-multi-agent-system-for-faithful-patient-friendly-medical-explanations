"""
readability_ablation.py

Tests the necessity of the Readability agent.
Conditions:
1. full_pipeline: Extractor -> Simplifier -> Readability -> Verifier -> Refiner
2. no_readability: Extractor -> Simplifier -> Verifier -> Refiner

Run with:
    python -m experiments.readability_ablation
"""

import asyncio
import getpass
import os
import random
import time
import uuid
from pathlib import Path

import pandas as pd
from textstat import textstat

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.agents import (
    LoopAgent,
    SequentialAgent,
)
from google.genai import types

from faithfulmed.adk_pipeline import (
    ExtractAtomsStep,
    RefineStep,
    SimplifyStep,
    VerifyStep,
    faithfulmed,
)


# --------------------------------------------------
# API configuration
# --------------------------------------------------

if not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = getpass.getpass(
        "Enter your Gemini API key: "
    )
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "FALSE"

RESULTS_FILE = Path(
    "experiments/readability_ablation_results.csv"
)


# --------------------------------------------------
# Pipeline variant without Readability
# --------------------------------------------------

readability_removed_loop = LoopAgent(
    name="ReadabilityRemovedRefineLoop",
    sub_agents=[
        VerifyStep(name="ReadabilityRemovedVerifier"),
        RefineStep(name="ReadabilityRemovedRefiner"),
    ],
    max_iterations=2,
)

pipeline_no_readability = SequentialAgent(
    name="FaithfulMedNoReadability",
    sub_agents=[
        ExtractAtomsStep(name="NoReadabilityExtractor"),
        SimplifyStep(name="NoReadabilitySimplifier"),
        readability_removed_loop,
    ],
)


# --------------------------------------------------
# Execution logic
# --------------------------------------------------

async def run_pipeline(agent, medical_text):
    session_service = InMemorySessionService()
    app_name = "readability_ablation"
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

    if session is None:
        raise RuntimeError(
            "The session was not found after the run."
        )

    return {
        "output": session.state.get("text", ""),
        "verdict": session.state.get("verdict", {}),
        "latency_seconds": latency,
    }


async def run_with_retries(
    agent,
    medical_text,
    max_attempts=5,
):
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

            if not temporary_error:
                raise

            if attempt == max_attempts:
                raise

            wait_seconds = min(
                70,
                15 * (2 ** (attempt - 1))
                + random.uniform(0, 3),
            )
            print(
                "Temporary API error. "
                f"Attempt {attempt}/{max_attempts}. "
                f"Retrying in {wait_seconds:.1f}s...",
                flush=True,
            )
            await asyncio.sleep(wait_seconds)


# --------------------------------------------------
# Safe result and metric helpers
# --------------------------------------------------

def safe_reading_grade(text):
    if not text or not text.strip():
        return None
    try:
        return round(textstat.flesch_kincaid_grade(text), 2)
    except (AttributeError, ValueError, ZeroDivisionError):
        return None


def safe_smog(text):
    if not text or not text.strip():
        return None
    try:
        return round(textstat.smog_index(text), 2)
    except (AttributeError, ValueError, ZeroDivisionError):
        return None


def save_results(results):
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame(results)
    temporary_file = RESULTS_FILE.with_suffix(".csv.tmp")
    dataframe.to_csv(temporary_file, index=False)
    temporary_file.replace(RESULTS_FILE)


def load_results():
    if not RESULTS_FILE.exists():
        return []

    try:
        return pd.read_csv(
            RESULTS_FILE
        ).to_dict("records")
    except pd.errors.EmptyDataError:
        return []


def evaluate_output(case_id, name, source, result):
    output = result["output"] or ""
    verdict = result["verdict"]

    return {
        "case_id": case_id,
        "pipeline": name,
        "source_note": source,
        "output": output,
        "latency_seconds": round(
            result["latency_seconds"],
            2,
        ),
        "reading_grade": safe_reading_grade(output),
        "smog_score": safe_smog(output),
        "output_word_count": (
            len(output.split()) if output else 0
        ),
        "faithfulness_score": verdict.get(
            "faithfulness_score",
            None,
        ),
        "omission_count": verdict.get(
            "omission_count",
            None,
        ),
        "hallucination": verdict.get(
            "hallucination",
            None,
        ),
    }


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

async def main():
    medical_notes = [
        {
            "id": "case_1",
            "text": (
                "The patient has type 2 diabetes. "
                "Blood glucose was 180 mg/dL. "
                "Metformin 500 mg was prescribed twice daily."
            ),
        },
        {
            "id": "case_2",
            "text": (
                "The patient has hypertension. "
                "Blood pressure was 150/95 mmHg. "
                "Lisinopril 10 mg was prescribed once daily."
            ),
        },
        {
            "id": "case_3",
            "text": (
                "The patient has iron deficiency anemia. "
                "Hemoglobin was 9.5 g/dL. "
                "Ferrous sulfate 325 mg was prescribed once daily."
            ),
        },
        {
            "id": "case_4",
            "text": (
                "The patient has asthma. "
                "An albuterol inhaler was prescribed: "
                "two puffs every four to six hours "
                "as needed for wheezing."
            ),
        },
        {
            "id": "case_5",
            "text": (
                "The patient has hypothyroidism. "
                "TSH was 8.2 mIU/L. "
                "Levothyroxine 50 mcg was prescribed once daily."
            ),
        },
    ]

    pipelines = [
        ("full_pipeline", faithfulmed),
        ("no_readability", pipeline_no_readability),
    ]

    results = load_results()
    completed = {
        (str(row["case_id"]), str(row["pipeline"]))
        for row in results
        if pd.notna(row.get("output"))
        and str(row.get("output", "")).strip()
    }

    print(
        f"\nLoaded {len(completed)} "
        "previously completed runs."
    )

    failures = []

    for case in medical_notes:
        print(f"\n========== {case['id']} ==========")

        for name, agent in pipelines:
            run_key = (case["id"], name)

            if run_key in completed:
                print(
                    f"Skipping completed: "
                    f"{case['id']} / {name}"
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

                results = [
                    existing
                    for existing in results
                    if (
                        str(existing["case_id"]),
                        str(existing["pipeline"]),
                    ) != run_key
                ]
                results.append(row)
                save_results(results)
                completed.add(run_key)

                print(
                    f"Reading grade: "
                    f"{row['reading_grade']}"
                )
                print(
                    f"Latency: "
                    f"{row['latency_seconds']}"
                )
                print("Result saved.")

            except Exception as error:
                import traceback

                traceback.print_exception(
                    type(error),
                    error,
                    error.__traceback__,
                )
                failures.append({
                    "case_id": case["id"],
                    "pipeline": name,
                    "error": str(error),
                })
                print(
                    f"FAILED: "
                    f"{case['id']} / {name}"
                )
                print(f"Reason: {error}")

    print("\n========== SUMMARY ==========")

    if results:
        dataframe = pd.DataFrame(results)
        summary = dataframe.groupby("pipeline")[[
            "latency_seconds",
            "reading_grade",
            "smog_score",
            "output_word_count",
            "faithfulness_score",
            "omission_count",
        ]].mean(numeric_only=True).round(2)
        print(summary)

    expected_runs = (
        len(medical_notes) * len(pipelines)
    )
    valid_keys = {
        (case["id"], name)
        for case in medical_notes
        for name, _ in pipelines
    }
    successful_runs = len(
        completed.intersection(valid_keys)
    )

    print("\n========== COMPLETION ==========")
    print(
        f"Completed: "
        f"{successful_runs}/{expected_runs}"
    )
    print(
        f"Missing: "
        f"{expected_runs - successful_runs}"
    )

    if failures:
        print("\n========== FAILED RUNS ==========")
        for failure in failures:
            print(
                f"{failure['case_id']} / "
                f"{failure['pipeline']}: "
                f"{failure['error']}"
            )

    print(
        f"\nResults saved to: {RESULTS_FILE}"
    )


if __name__ == "__main__":
    asyncio.run(main())
