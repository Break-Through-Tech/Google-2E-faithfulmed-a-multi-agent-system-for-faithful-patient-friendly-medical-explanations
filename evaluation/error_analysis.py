# usage: python error_analysis.py run, then python error_analysis.py analyze
import csv
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NOTES_PATH = Path("../data/baseline_50_full.csv")
BASELINE_PATH = Path("../data/baseline_50_gemini_outputs.csv")
LIMIT = None                 # None for all notes
MODEL = None
USE_RETRIEVAL = True        # needs the MedlinePlus chroma index
SECONDS_BETWEEN_CALLS = 4.5 # free tier is 15 requests per minute
MAX_REFINER_PASSES = 2
HAND_CHECK_SUPPORTED = 40
SEED = 0

OUT = Path("error_analysis_out" if USE_RETRIEVAL else "error_analysis_out_no_rag")
TRACES = OUT / "traces"
STAGES = ["simplifier", "readability", "refiner_1", "refiner_2"]

# same instruction as the Readability agent in adk_pipeline.py
READABILITY_INSTRUCTION = (
    "Rewrite the text to reach a Flesch-Kincaid grade level of 8 or below: shorter sentences, everyday "
    "words, active voice. Keep every fact, number, unit, negation, and uncertainty exactly as written. "
    "Add no clinical content and drop none. Return only the rewritten text."
)

ID_KEYS = ["row_id", "example_id", "id", "note_id", "doc_id", "name", "sample_id"]
NOTE_KEYS = ["source_note", "note", "text", "source", "transcription", "report"]
OUTPUT_KEYS = ["gemini_output", "baseline", "output", "explanation", "simplified_text", "response", "text"]


def load_texts(path, text_keys) -> dict:
    path = Path(path)
    if path.is_dir():
        return {p.stem: p.read_text(encoding="utf-8") for p in sorted(path.glob("*.txt"))}
    if path.suffix == ".csv":
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    elif path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and all(isinstance(v, str) for v in data.values()):
            return dict(data)
        rows = list(data.values()) if isinstance(data, dict) else data
    texts = {}
    for i, row in enumerate(rows):
        id_key = next((k for k in ID_KEYS if row.get(k)), None)
        text_key = next((k for k in text_keys if row.get(k)), None)
        if text_key is None:
            sys.exit(f"Can't find the text in {path}. Keys: {list(row)}. Add the right key to the key lists at the top.")
        texts[str(row[id_key]) if id_key else f"note_{i:03d}"] = row[text_key]
    return texts


def call(fn, *args, **kwargs):
    for attempt in range(5):
        try:
            result = fn(*args, **kwargs)
            time.sleep(SECONDS_BETWEEN_CALLS)
            return result
        except Exception as e:
            msg = f"{e} {e.__cause__}"
            if "validation failed" in msg and attempt < 2:
                print("    bad reply, retrying...")
                continue
            if any(code in msg for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")) and attempt < 4:
                wait = 30 * (attempt + 1)
                print(f"    busy or rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            raise


def readability(text: str) -> str:
    from google import genai
    from google.genai import types
    from faithfulmed.agents.verifier import MODEL as DEFAULT_MODEL

    client = genai.Client()
    response = client.models.generate_content(
        model=MODEL or DEFAULT_MODEL,
        contents=text,
        config=types.GenerateContentConfig(system_instruction=READABILITY_INSTRUCTION, temperature=0),
    )
    return (response.text or "").strip() or text


def run_note(note_id: str, note: str, baseline_text=None):
    from faithfulmed.agents.extractor import extract_atoms
    from faithfulmed.agents.refiner import refine
    from faithfulmed.agents.simplifier import build_grounding, normalize_atoms, simplify
    from faithfulmed.agents.verifier import verify

    path = TRACES / f"{note_id}.json"
    trace = json.loads(path.read_text()) if path.exists() else {"id": note_id, "note": note, "checks": {}}
    model = {"model": MODEL} if MODEL else {}

    def save():
        path.write_text(json.dumps(trace, indent=2), encoding="utf-8")

    def check(stage, text):
        if stage in trace["checks"]:
            return trace["checks"][stage]["verdict"]
        draft = {**trace["draft"], "simplified_text": text}
        report = call(verify, note, trace["atoms"], draft, **model).model_dump()
        trace["checks"][stage] = {"text": text, "verdict": report}
        save()
        print(f"    {stage:<12} hallucination={report['hallucination']!s:<5} "
              f"faithfulness={report['faithfulness_score']:.2f} omissions={report['omission_count']}")
        return report

    if "atoms" not in trace:
        trace["atoms"] = [a.model_dump() for a in call(extract_atoms, note, **model).atoms]
        save()
    if "draft" not in trace:
        if USE_RETRIEVAL:
            grounding = call(build_grounding, trace["atoms"])
        else:
            grounding = {a["fact_id"]: [] for a in normalize_atoms(trace["atoms"])}
        trace["draft"] = call(simplify, trace["atoms"], grounding, **model).model_dump()
        save()

    check("simplifier", trace["draft"]["simplified_text"])

    if "readability_text" not in trace:
        trace["readability_text"] = call(readability, trace["draft"]["simplified_text"])
        save()
    verdict = check("readability", trace["readability_text"])

    text = trace["readability_text"]
    trace.setdefault("refiner", [])
    for n in range(1, MAX_REFINER_PASSES + 1):
        if not verdict["needs_revision"]:
            break
        if len(trace["refiner"]) < n:
            result = call(refine, note, text, verdict, trace["atoms"], **model)
            trace["refiner"].append({"changes": [c.model_dump() for c in result.changes],
                                     "unresolved": result.unresolved, "text": result.refined_text})
            save()
        text = trace["refiner"][n - 1]["text"]
        verdict = check(f"refiner_{n}", text)

    if baseline_text and "baseline" not in trace["checks"]:
        check("baseline", baseline_text)
    trace["done"] = True
    save()


def run():
    TRACES.mkdir(parents=True, exist_ok=True)
    notes = load_texts(NOTES_PATH, NOTE_KEYS)
    baseline = load_texts(BASELINE_PATH, OUTPUT_KEYS) if BASELINE_PATH else {}
    ids = sorted(notes)[:LIMIT] if LIMIT else sorted(notes)
    print(f"{len(notes)} notes found, running {len(ids)}"
          + (f"; baseline outputs for {len(set(ids) & set(baseline))} of them" if baseline else ""))
    for i, note_id in enumerate(ids, 1):
        path = TRACES / f"{note_id}.json"
        if path.exists() and json.loads(path.read_text()).get("done"):
            continue
        print(f"[{i}/{len(ids)}] {note_id}")
        try:
            run_note(note_id, notes[note_id], baseline.get(note_id))
        except Exception as e:
            trace = json.loads(path.read_text()) if path.exists() else {"id": note_id, "note": notes[note_id], "checks": {}}
            trace["failed"] = f"{type(e).__name__}: {str(e)[:300]} | cause: {e.__cause__!r}"[:600]
            path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
            print("    FAILED:", trace["failed"])


STOP = set(("a an the and or of to in on at for with by is are was were be been it its this that "
            "your you he she they his her their has have had no not as from but if then than there which who "
            "will can may also very").split())


def words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if w not in STOP and len(w) > 1}


# match by evidence span first, then by word overlap (at least 30% of the claim's words)
def match_atom(claim: dict, note: str, atoms: list):
    evidence = (claim.get("evidence") or "").strip()
    start = note.find(evidence) if len(evidence) > 3 else -1
    if start >= 0:
        end = start + len(evidence)
        overlaps = [(min(end, a.get("char_end", 0)) - max(start, a.get("char_start", 0)), a) for a in atoms]
        best = max(overlaps, key=lambda x: x[0], default=(0, None))
        if best[0] > 0:
            return best[1], "evidence"
    claim_words = words(claim.get("claim", ""))
    if not claim_words:
        return None, "none"
    scored = [(len(claim_words & words(a["text"])) / len(claim_words), a) for a in atoms]
    score, atom = max(scored, key=lambda x: x[0], default=(0, None))
    return (atom, "words") if score >= 0.3 else (None, "none")


NEGATION = re.compile(r"\b(no|not|without|denies|denied|negative|absent|none|never)\b", re.I)
HEDGE = re.compile(r"\b(possible|possibly|may|might|likely|suspected|suggest\w*|cannot be ruled out|probable|could)\b", re.I)


def distortion_kind(claim: str, atom, note: str) -> str:
    if set(re.findall(r"\d+(?:\.\d+)?", claim)) - set(re.findall(r"\d+(?:\.\d+)?", note)):
        return "number or unit changed"
    if atom is None:
        return "other"
    if bool(NEGATION.search(claim)) != bool(NEGATION.search(atom["text"])):
        return "negation flipped"
    if HEDGE.search(atom["text"]) and not HEDGE.search(claim):
        return "uncertainty dropped"
    if atom.get("assertion") == "family":
        return "who it's about"
    if atom.get("assertion") == "past":
        return "timing"
    return "other"


def error_rows(trace: dict):
    rows = []
    atoms = trace.get("atoms", [])
    for stage, check in trace.get("checks", {}).items():
        verdict = check["verdict"]
        for c in verdict["claims"]:
            atom, how = match_atom(c, trace["note"], atoms)
            rows.append({
                "note": trace["id"], "stage": stage, "kind": c["label"], "severity": c["severity"],
                "text": c["claim"], "evidence": c["evidence"], "matched_by": how,
                "fact_id": atom["fact_id"] if atom else "", "type": atom["type"] if atom else "(no fact)",
                "assertion": atom["assertion"] if atom else "(no fact)",
                "subtype": distortion_kind(c["claim"], atom, trace["note"]) if c["label"] == "distorted" else "",
            })
        for o in verdict["omissions"]:
            atom = atoms[o["fact_number"] - 1] if 0 < o["fact_number"] <= len(atoms) else None
            rows.append({
                "note": trace["id"], "stage": stage, "kind": "omitted", "severity": o["severity"],
                "text": o["fact"], "evidence": "", "matched_by": "fact_number",
                "fact_id": atom["fact_id"] if atom else "", "type": atom["type"] if atom else "?",
                "assertion": atom["assertion"] if atom else "?", "subtype": "",
            })
    return rows


def syllables(word: str) -> int:
    groups = re.findall(r"[aeiouy]+", word.lower())
    return max(1, len(groups) - (1 if word.lower().endswith("e") and len(groups) > 1 else 0))


def fk_grade(text: str) -> float:
    sentences = max(1, len(re.findall(r"[.!?]+", text)))
    ws = re.findall(r"[A-Za-z]+", text)
    if not ws:
        return 0.0
    return 0.39 * len(ws) / sentences + 11.8 * sum(syllables(w) for w in ws) / len(ws) - 15.59


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "-"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(lines)


def is_error(row):
    return row["kind"] in ("unsupported", "distorted", "omitted")


def is_hallucination(row):
    return row["kind"] in ("unsupported", "distorted") and row["severity"] == "major"


def analyze():
    traces = [json.loads(p.read_text()) for p in sorted(TRACES.glob("*.json"))]
    done = [t for t in traces if t.get("done")]
    failed = [t for t in traces if t.get("failed") and not t.get("done")]
    if not done:
        sys.exit("No finished notes yet. Run: python error_analysis.py run")

    final_stage = {t["id"]: [s for s in STAGES if s in t["checks"]][-1] for t in done}
    rows = [r for t in done for r in error_rows(t)]
    for r in rows:
        r["is_final"] = r["stage"] == final_stage[r["note"]]
    final = [r for r in rows if r["is_final"]]
    atoms = [a for t in done for a in t["atoms"]]

    with (OUT / "claims.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    out = [f"# FaithfulMed error analysis\n\n{len(done)} notes finished, {len(failed)} failed, "
           f"{len(atoms)} atoms. Every number below is the Verifier's judgment unless it says hand-checked."]

    def stage_summary(stage):
        checks = [t["checks"][stage] for t in done if stage in t["checks"]]
        if stage == "final":
            checks = [t["checks"][final_stage[t["id"]]] for t in done]
        if not checks:
            return None
        v = [c["verdict"] for c in checks]
        grades = [fk_grade(c["text"]) for c in checks]
        return [stage, len(v), pct(sum(x["hallucination"] for x in v), len(v)),
                f"{sum(x['faithfulness_score'] for x in v) / len(v):.0%}",
                f"{sum(x['omission_count'] for x in v) / len(v):.1f}",
                f"{sum(x['addition_count'] for x in v) / len(v):.1f}",
                pct(sum(g <= 8 for g in grades), len(grades))]
    summary = [s for s in (stage_summary(x) for x in STAGES + ["final", "baseline"]) if s]
    out.append("## 1. Errors at each stage\n\nTargets: hallucination under 10% of outputs; faithfulness 85% or more; "
               "80% of outputs at grade 8 or below. Refiner rows only include notes the Verifier sent back.\n\n"
               + table(["Stage", "Notes", "Hallucination (notes)", "Faithfulness", "Omissions/note",
                        "Additions/note", "Grade <= 8"], summary))

    def by_group(key):
        counts = Counter(a[key] for a in atoms)
        result = []
        for group in sorted(counts, key=lambda g: -counts[g]):
            def rate(rs, test):
                return f"{100 * sum(1 for r in rs if r[key] == group and test(r)) / counts[group]:.0f}"
            draft = [r for r in rows if r["stage"] == "simplifier"]
            result.append([group, counts[group],
                           rate(draft, is_hallucination), rate(final, is_hallucination),
                           rate(final, lambda r: r["kind"] == "distorted"),
                           rate(final, lambda r: r["kind"] == "unsupported"),
                           rate(final, lambda r: r["kind"] == "omitted")])
        return result
    cols = ["Atoms", "Hallucinations at draft", "Hallucinations final", "Distorted final", "Unsupported final", "Omitted final"]
    unmatched = [r for r in final if r["type"] == "(no fact)" and r["kind"] in ("unsupported", "background")]
    out.append("## 2. Which content types produce errors\n\nRates are per 100 atoms of that type, so common types "
               "don't look worse just for being common. With fewer than about 20 atoms in a row, treat it as a hint.\n\n"
               + table(["Type"] + cols, by_group("type"))
               + f"\n\nClaims tied to no fact (additions) in the final texts: "
               f"{sum(r['kind'] == 'unsupported' for r in unmatched)} unsupported, "
               f"{sum(r['kind'] == 'background' for r in unmatched)} background. "
               f"How claims were linked to facts: {dict(Counter(r['matched_by'] for r in rows if r['kind'] != 'omitted'))}.")
    out.append("## 3. Errors by assertion status\n\nNegated, uncertain, past and family facts are where meaning flips most easily.\n\n"
               + table(["Assertion"] + cols, by_group("assertion")))

    # error = one (note, fact, kind), born at the first stage it shows up
    present = defaultdict(set)
    for r in rows:
        if is_error(r) and r["fact_id"] and r["stage"] in STAGES:
            present[(r["note"], r["fact_id"], r["kind"])].add(r["stage"])
    journey = Counter()
    for (note, _, _), stages in present.items():
        born = min(stages, key=STAGES.index)
        fate = "still in final text" if final_stage[note] in stages else "gone by the end"
        journey[(born, fate)] += 1
    out.append("## 4. Where errors are born and whether they get fixed\n\nAn error here is one fact with one problem "
               "(distorted, unsupported or omitted). Born = the first checkpoint where the Verifier reports it.\n\n"
               + table(["Born at", "Gone by the end", "Still in final text"],
                       [[s, journey[(s, "gone by the end")], journey[(s, "still in final text")]] for s in STAGES]))

    ref_rows = []
    for n in range(1, MAX_REFINER_PASSES + 1):
        before = "readability" if n == 1 else f"refiner_{n - 1}"
        pairs = [(t["checks"][before]["verdict"], t["checks"][f"refiner_{n}"]["verdict"])
                 for t in done if f"refiner_{n}" in t["checks"]]
        passes = [t["refiner"][n - 1] for t in done if len(t.get("refiner", [])) >= n]
        ref_rows.append([f"pass {n}", len(pairs),
                         sum(b["hallucination"] and not a["hallucination"] for b, a in pairs),
                         sum(not b["hallucination"] and a["hallucination"] for b, a in pairs),
                         sum(b["hallucination"] and a["hallucination"] for b, a in pairs),
                         sum(len(p["changes"]) for p in passes), sum(len(p["unresolved"]) for p in passes)])
    out.append("## 5. Does the Refiner help?\n\nCounted per note, before and after each pass.\n\n"
               + table(["Pass", "Notes refined", "Hallucination fixed", "Hallucination introduced",
                        "Still hallucinating", "Changes applied", "Problems left unresolved"], ref_rows))

    seen, subtypes = set(), Counter()
    for r in rows:
        if r["kind"] == "distorted" and (r["note"], r["text"]) not in seen:
            seen.add((r["note"], r["text"]))
            subtypes[r["subtype"]] += 1
    out.append("## 6. What kind of distortions\n\nFrom simple text checks, so read the examples in claims.csv before trusting them.\n\n"
               + table(["Subtype", "Count"], subtypes.most_common()))

    worst = [r for r in final if is_hallucination(r)][:10]
    out.append("## 7. Major hallucinations left in final texts (first 10)\n\n"
               + (table(["Note", "Type", "Label", "Claim", "Evidence"],
                        [[r["note"], r["type"], r["kind"], r["text"].replace("|", "/"), r["evidence"].replace("|", "/")[:120]]
                         for r in worst]) if worst else "None."))

    if failed:
        out.append("## 8. Notes that failed\n\n" + table(["Note", "Error"], [[t["id"], t["failed"][:150]] for t in failed]))

    out.append(hand_check(final))
    (OUT / "report.md").write_text("\n\n".join(out) + "\n", encoding="utf-8")
    print("\n\n".join(out))
    print(f"\nSaved {OUT / 'report.md'} and {OUT / 'claims.csv'}")


def hand_check(final) -> str:
    path = OUT / "hand_check.csv"
    fields = ["note", "kind", "severity", "type", "text", "evidence", "human_label", "comment"]
    if not path.exists():
        flagged = [r for r in final if is_hallucination(r)]
        supported = [r for r in final if r["kind"] == "supported"]
        random.Random(SEED).shuffle(supported)
        sample = flagged + supported[:HAND_CHECK_SUPPORTED]
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows({**r, "human_label": "", "comment": ""} for r in sample)
        return (f"## Hand check\n\nWrote {len(sample)} claims to hand_check.csv ({len(flagged)} flagged as major "
                f"hallucinations, {min(len(supported), HAND_CHECK_SUPPORTED)} random supported). Fill human_label with "
                "`ok` (the note backs it) or `error`, then run analyze again.")
    with path.open(encoding="utf-8") as f:
        labelled = [r for r in csv.DictReader(f) if r["human_label"].strip().lower() in ("ok", "error")]
    flags = [r for r in labelled if r["kind"] != "supported"]
    passes = [r for r in labelled if r["kind"] == "supported"]
    real = sum(r["human_label"].strip().lower() == "error" for r in flags)
    missed = sum(r["human_label"].strip().lower() == "error" for r in passes)
    return ("## Hand check\n\n" + table(["Question", "Answer"], [
        ["Of the Verifier's hallucination flags, how many are real?", f"{real}/{len(flags)} ({pct(real, len(flags))})"],
        ["Of the claims it called supported, how many are actually errors?", f"{missed}/{len(passes)} ({pct(missed, len(passes))})"],
    ]) + "\n\nDelete hand_check.csv to draw a new sample after a new run.")


if __name__ == "__main__":
    steps = {"run": run, "analyze": analyze}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        sys.exit("Usage: python error_analysis.py run | analyze")
    OUT.mkdir(exist_ok=True)
    steps[sys.argv[1]]()
