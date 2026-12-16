# FaithfulMed: A Multi-Agent System for Faithful, Patient-Friendly Medical Explanations
## Host company: Google

## Team

| Name             | GitHub handle  | Contribution                                                             |
|------------------|----------------|--------------------------------------------------------------------------|
| Jenna Hunte      | @jehunte       | Break Through Tech Coach                                                 |
| Hoang Ngo        | @hoangngo-sudo | MedlinePlus & MTSamples EDA, Simplifier Agent (LLM), UI                                               |
| Katelyn Louie    | @katelynlouie  | MTSamples EDA, RAG Architecture (ChromaDB/Gemini), Simplifier Agent (Schemas & Ablation)                                               |
| Tionge Kabwe     | @KettyKay      | MedAESQA EDA, Single-Agent Gemini Baseline, Verifier Agent, Ablation|
| Claudia Jimenez  | @cjimenez909   | Success Metrics, Readability Agent, Ablation                                               |
| Milka Zekarias   | @MilkaZek      | Extractor Agent, Ablation                                               |
| Samuel Tuffour   | @samueltuffour | Extractor Agent, Pipeline Configuration, UI, Demo                                                |
| Jaiden Ha        | @jaidenha      | Gemini Baseline, Verifier & Refiner Agent, Evaluation (Error Analysis & Ablation)                                                |

## Project Highlights
* Reduced AI hallucinations from **12%** (single Gemini baseline) to **4%** using a 5-agent pipeline
* Improved patient readability to an 8th-grade level (Flesch-Kincaid 7.87) for **86%** of generated explanations
* Processed and indexed 2,403 MedlinePlus medical passages into ChromaDB for grounded, factual retrieval

## Project Overview

Medical documentation is written by clinicians for other clinicians, not for the patients. When patients leave an appointment with clinical notes filled with dense jargon, they are left to bridge a wide health literacy gap on their own. Too often, that gap leads to misunderstood diagnoses and care plans, missed medications, and worse health outcomes.

LLMs are naturally good at translating complex text into plain English, which makes them an obvious candidate for helping patients understand their own records. The catch is that standard generative models can also tend to hallucinate or invent notes that never existed in the original record. In casual writing, a small hallucination can be an annoyance; in a patient-facing medical tool, an invented symptom can cause real harm.

Instead of asking a single model to do everything at once, FaithfulMed breaks the translation process into five narrow, specialized agents running in a fixed sequence. Because the path never branches unpredictably, every run is deterministic and every transformation can be audited.

Our goal is to produce patient explanations that are:
1. readable at or below an 8th-grade level;
2. faithful to the source note, with no claim the note does not support;
3. better than a single prompted model on both counts.

With FaithfulMed, Google can leverage an agentic system to help close the health literacy gap in the U.S. or even globally, providing millions of patients with medical information that is readable and true to source.

### Core research question

> Does a pipeline of specialized agents produce explanations that are both more readable and more faithful than a single well-prompted LLM, and which agents carry that difference?

## The pipeline

![FaithfulMed pipeline: Extractor, Simplifier with MedlinePlus references, Readability, and a bounded Verifier and Refiner loop.](./flowchart.png)

## What we built

Google's Agent Development Kit runs the Extractor, Simplifier, and Readability steps in a `SequentialAgent`, followed by a `LoopAgent` with up to two iterations. The stages are custom `BaseAgent` implementations. Each loop iteration starts with the Verifier and runs the Refiner only if the report calls for revision. If the second iteration ends with a repair, that text can exit without another Verifier pass.

Before rewriting, the Simplifier pulls reference passages out of a ChromaDB index built from MedlinePlus text and Gemini embeddings. When the note uses a word a patient would not know, the Simplifier has a definition to reach for instead of guessing one.

The Verifier is an LLM judge. The evaluation scripts calibrate it against human-labeled MedAESQA claim/evidence pairs.

## Setup and installation

### Quick start

To run the Streamlit visualizer:

```bash
# 1. Clone the repository
git clone https://github.com/Break-Through-Tech/Google-2E-faithfulmed-a-multi-agent-system-for-faithful-patient-friendly-medical-explanations.git
cd Google-2E-faithfulmed-a-multi-agent-system-for-faithful-patient-friendly-medical-explanations

# 2. Create a virtual environment (Python 3.11 recommended)
py -3.11 -m venv .venv  # Windows PowerShell
# or
python3.11 -m venv .venv  # macOS/Linux

# 3. Activate and install dependencies
# Windows PowerShell:
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

# macOS/Linux:
./.venv/bin/python -m pip install -r requirements.txt

# 4. Create a .env file containing: GEMINI_API_KEY=your_key_here

# 5. Add the prepared Chroma vector database to chroma/

# 6. Run Streamlit
# Windows PowerShell:
& ".\.venv\Scripts\python.exe" -m streamlit run streamlit_app.py

# macOS/Linux:
./.venv/bin/python -m streamlit run streamlit_app.py
```

The full guide, with commands for each platform and a troubleshooting table, is in [DEMO.md](DEMO.md).

### Requirements

- Python 3.11 or newer.
- A Google AI Studio API key, free tier included: https://aistudio.google.com
- The prepared Chroma vector database, which you request from the team.
- The packages in `requirements.txt`: `google-adk`, `google-genai`, `chromadb`, `streamlit`, `pandas`, `textstat`.

### Important notes

- The visualizer is an experimental prototype, not medical advice.
- Use only fictional or approved de-identified notes. Whatever you paste is sent to the configured model provider.
- Do not commit your `.env` file or API keys.

## Data and datasets

These datasets support development and evaluation.

| Dataset | Purpose | Size | Source |
|---------|---------|------|--------|
| **MedAESQA** | Verifier calibration and faithfulness evaluation | 40 questions, 7,651 evidence excerpts | https://osf.io/ydbzq |
| **MTSamples** | Source clinical documents to simplify | ~5,000 de-identified medical reports | https://www.mtsamples.com/ |
| **MedlinePlus Glossary** | Lay-language medical definitions | Public, free-to-use glossary | https://medlineplus.gov/ |

MedAESQA provides human evidence-relation labels for Verifier calibration. MTSamples provides clinical notes for end-to-end simplification experiments.

## Data Exploration & Cleaning

![Histogram showing the frequency distribution of word counts in MTSamples notes](./mtsamples_visual.png)

To understand the input complexity, we analyzed the word counts of the **MTSamples** notes. The distribution is heavily right-skewed, with a median of **397 words** per note. This insight proved that most notes are **too long** to pass entirely into a single LLM context window without losing accuracy, which justified our decision to build the **Extractor** to pull out only the critical clinical facts first.

![Histogram comparing the word counts of the 1,113 English MedlinePlus documents with the 2,403 passages after chunking](./medlineplus_visual.png)

**MedlinePlus** topic summaries also vary widely in length, from short definitions to topics over 1,000 words. We kept the 1,113 English documents and split each one on sentence boundaries into passages of about **193 words**, the median English topic length. This gave the Simplifier **2,403** passages of a similar size to retrieve from.

![Bar chart comparing the share of each human label in the 7,325 MedAESQA labeled pairs with the balanced 400-pair test set](./medaesqa_visual.png)

**MedAESQA** is heavily imbalanced: of 7,325 labeled sentence-citation pairs, 70% are supported and only **100** (1.4%) are contradicted. A Verifier tested on that mix could score well while missing every contradiction, so we sampled a balanced **400-pair** set (150 supported, 100 contradicted, 150 not supported).

![Data cleaning and preparation flow showing raw, cleaned, and used data counts for MTSamples, MedlinePlus, and MedAESQA](./data_cleaning_chart.png)

*   **MTSamples:** Removed 2,661 duplicate rows and dropped notes under 10 words to prevent data leakage into our test set
*   **MedlinePlus:** Filtered out Spanish translations and chunked English topics into ~193-word passages for RAG system
*   **MedAESQA:** Isolated 100 contradicted claims to create a balanced 400-pair evaluation set 

## Architecture and agents

### Agents

| Agent | In | Out | What it does |
|-------|-------|--------|------------------|
| **Extractor** | Clinical note | Clinical atoms: facts, types, source quotes | Pulls the facts out of the note and keeps a quote from the note for each one |
| **Simplifier** | Atoms and note | Plain-language draft, reference passages | Rewrites the note, using the retrieved passages for terms a patient would not know |
| **Readability** | Simplifier draft, source note, atoms, and retrieved passages | Selected text and readability report | Measures grade level and attempts up to two rewrites when needed |
| **Verifier** | Current text, source note, atoms, and draft evidence metadata | Faithfulness report and revision decision | Checks claims against evidence and flags issues for revision |
| **Refiner** | Current text, verification report, source note, and atoms | Selected text, changes, and unresolved issues | Makes targeted repairs and rejects a rewrite that would push previously compliant text above the reading target |

### Stack

- Models: See the individual agent modules for their generation and judging settings.
- Orchestration: Google Agent Development Kit (ADK), using `SequentialAgent`, `LoopAgent`, and custom `BaseAgent` steps.
- Retrieval: ChromaDB with `gemini-embedding-2` as the default query embedding model.
- Measurement: `textstat` for Flesch-Kincaid and SMOG, `scikit-learn` for Cohen's κ.
- Front end: Streamlit.
- Code layout: one file per agent in `faithfulmed/agents/`, shared helpers in `faithfulmed/`.


## Results and evaluation

### Single-Agent Gemini Baseline

To evaluate the effectiveness of FaithfulMed's multi-agent architecture, we developed a single-agent baseline using Gemini. The baseline provides a reference point for determining whether specialized agents offer measurable improvements over a single LLM call.

Unlike FaithfulMed, which separates extraction, simplification, readability assessment, verification, and refinement into specialized stages, the baseline generates a patient-friendly medical explanation through a single model call.

#### Evaluation Approach

- Evaluated the baseline and multi-agent pipeline using the same 50 MTSamples clinical notes.
- Compared outputs using readability, faithfulness, and hallucination metrics.
- Used the Verifier to assess factual consistency and identify unsupported medical claims.
- Analyzed differences between single-agent generation and the specialized multi-agent architecture.

Gemini was selected as the baseline to provide a relevant comparison within the project's Google AI ecosystem and to investigate the benefits of agent specialization.

#### Baseline Findings

| Metric | Single-Agent Gemini | FaithfulMed |
|---|---:|---:|
| Explanations at grade 8 or below | 24% | 86% |
| Notes containing hallucinations | 12% | 4% |
| Faithfulness | 97% | 98% |

The multi-agent pipeline improved readability by 53 percentage points and reduced the proportion of notes containing hallucinations by 11 percentage points. However, both approaches achieved the same measured faithfulness score, indicating that the benefits of the multi-agent architecture were primarily observed in readability and hallucination reduction.

**Implementation:** [Single-Agent Gemini Baseline Notebook](notebooks/final-single-gemini-baseline.ipynb)

### Targets

These targets come from the [success rubric](SUCCESS_RUBRIC.md).

| Criterion | Good | Moderate | Poor |
|-----------|------|----------|------|
| **Readability:** outputs at or below grade 8 (Flesch-Kincaid) | ≥80% | 50–79% | <50% |
| **Faithfulness:** factual fidelity on the human-annotated test set | ≥85% | 70–84% | <70% |
| **Hallucination rate:** outputs with a clinically meaningful unsupported claim | <10% | 10–20% | >20% |
| **Multi-agent vs. single-agent baseline:** absolute gain in faithfulness score | ≥15 percentage points | 7–14.99 percentage points | 0–6.99 percentage points |
| **Verifier agreement:** agreement with human annotators on faithfulness labels | ≥80% | 70–79.99% | <70% |

The Verifier also has a separate target of Cohen's κ ≥ 0.6.

### Findings

We ran FaithfulMed and a single Gemini call on the same 50 MTSamples notes. 46 finished; 4 failed in the Extractor because its source quotes did not match the note exactly. The scores below come from our Verifier unless noted.

| Metric | FaithfulMed | One Gemini call | Target |
|--------|-------------|-----------------|--------|
| Notes with a hallucination | **4%** | 12% | under 10% |
| Explanations at grade 8 or below | **86%** | 24% | 80% or more |
| Faithfulness | **95%** | 95% | 85% or more |

All three targets are met. Faithfulness is the same as the baseline, so the multi-agent gain shows up in hallucinations and readability, not in the faithfulness score.

**Which stage matters.** Hallucination after each stage: 7% after the Simplifier, 17% after Readability, 2% after the Verifier and Refiner. Pushing the text simpler is where most meaning slipped; the Verifier and Refiner loop is what brings it back under target. On its first pass the Refiner fixed the hallucination in 6 of the 10 notes sent back and introduced none.

**Verifier agreement.** Against the human labels in MedAESQA, the Verifier reached a Cohen's κ of 0.37, below our 0.60 target. Its flags still need a human check.

Full tables, by content type and assertion status, are in `evaluation/error_analysis_out/report.md` (produced by `evaluation/error_analysis.py`).

### Known gaps and next steps

- **Readability** sometimes shifts tense or certainty ("I will hold" becomes "was held"). The rewrite needs to keep tense, certainty and severity.
- **Extractor** failed on 4 of 50 notes over near-exact quotes. Mapping close quotes back to the note would let all 50 run.
- **Verifier** κ is 0.37. Next is a hand check of its flags, then a two-agent debate, aiming for 0.60.
- Stretch goals: Spanish explanations, and comparing Gemini with Gemma.


## Getting started

### Layout

The tree below matches the repo. File comments say what each file does, not what it might do later.

```
Google-2E/
├── README.md                     # This file
├── DEMO.md                       # Setup, sample notes, troubleshooting
├── Challenge-Project-Overview.md # Full project scope and stretch goals
├── SUCCESS_RUBRIC.md             # Evaluation criteria
├── requirements.txt              # Python dependencies
├── .env                          # Create locally: add GEMINI_API_KEY
├── streamlit_app.py              # Streamlit visualizer
│
├── faithfulmed/                  # Main package
│   ├── agent.py                  # ADK agent definition
│   ├── adk_pipeline.py           # Pipeline orchestration
│   ├── retrieval_utils.py        # Chroma and embedding helpers
│   ├── readability_scores.py     # Readability metrics
│   ├── pipeline_ui.py            # Streamlit UI helpers
│   ├── app.css                   # Visualizer styles
│   ├── icons.py                  # Inline SVG icons
│   ├── medlineplus_aliases.json  # Lay-language term mappings
│   │
│   └── agents/
│       ├── extractor.py          # Clinical fact extraction
│       ├── simplifier.py         # Plain-language rewriting
│       ├── verifier.py           # Faithfulness scoring
│       ├── refiner.py            # Targeted fixes
│       └── readability.py        # Grade-level rewriting
│
├── notebooks/                    # Development and analysis
│   ├── eval_harness.py           # Evaluation framework
│   ├── eda_medaesqa.ipynb
│   ├── medlineplus_eda.ipynb
│   ├── mt_samples_eda.ipynb
│   ├── final-single-gemini-baseline.ipynb
│   └── ...
│
├── data/                         # Datasets
│   ├── README.md
│   ├── medaesqa_v1.json
│   └── retrieval_docs_medlineplus_chunked.jsonl
│
├── evaluation/                   # Calibration scripts and results
│   └── ...
│
└── chroma/                       # Vector database, provided by the team
    └── chroma.sqlite3
```

### Development setup

1. Clone the repo and install the dependencies.

   ```bash
   git clone ...
   cd Google-2E-...
   py -3.11 -m venv .venv
   & ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
   ```

2. Get an API key. Create one at https://aistudio.google.com and add it to `.env` as `GEMINI_API_KEY=your_key`.

3. Get the Chroma database. Ask the team for the prepared `chroma/` folder and extract it to the repo root. It should contain `chroma.sqlite3` and its companion folders.

4. Run a small test. Start Streamlit with `& ".\.venv\Scripts\python.exe" -m streamlit run streamlit_app.py`, paste the synthetic note from [DEMO.md](DEMO.md#6-try-a-small-test), and check that atoms, grounding, the draft, and a verification report all appear.

5. Watch an agent work in ADK Web.

   ```bash
   & ".\.venv\Scripts\adk.exe" web --host 127.0.0.1 --port 8000
   ```

   Open `http://127.0.0.1:8000` and pick `faithfulmed` from the agent menu.

### Where to read next

[Challenge-Project-Overview.md](Challenge-Project-Overview.md) records the original scope and milestones. [DEMO.md](DEMO.md) covers setup and troubleshooting. [SUCCESS_RUBRIC.md](SUCCESS_RUBRIC.md) lists the project targets.


## License

MIT. See [LICENSE](LICENSE).

## Reading

### Background

- AHRQ and CDC health-literacy material, which is where the 8th-grade target comes from.
- FaithBench and the hallucination-detection work on abstractive summarization.
- The Google ADK docs.
- The MedAESQA, MedQA, and PubMedQA papers, plus anything on Cohen's κ for inter-rater agreement.

### Links

- [Google AI Studio](https://aistudio.google.com): free Gemini API key
- [Google Agent Development Kit](https://google.github.io/adk-docs): ADK Python docs
- [Gemini API docs](https://ai.google.dev): model reference
- [Gemma open models](https://ai.google.dev/gemma): open-weight alternative
- [ChromaDB docs](https://docs.trychroma.com/): the vector store
- [Textstat](https://pypi.org/project/textstat/): readability metrics
- [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces): free demo hosting


## Thanks

Samaneh Kazemi Nafchi, our Challenge Advisor from Google, reviewed the technical work and kept the work pointed at the right problem. Jenna Hunte, our AI Studio Coach at Break Through Tech, mentored the team from the first workplan on.

Google provided the Agent Development Kit, Gemini API access, and the Gemma open models, and framed the challenge around trustworthy AI and equitable access.

Last updated December 2026.
