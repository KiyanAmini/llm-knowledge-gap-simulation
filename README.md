# Simulating Human Knowledge Gaps: LLMs, Theory of Mind, and Science QA

An empirical investigation into whether Large Language Models (LLMs) can faithfully simulate a **naive human answerer** who lacks specific prerequisite scientific concepts. Using **LangChain**, **Google AI Studio (Gemma / Gemini)**, and the **OpenBookQA** dataset, this project operationalizes first-order **Theory of Mind (ToM)** in a structured science QA pipeline and analyzes where and why models leak suppressed knowledge.

---

## Table of Contents

- [Overview](#overview)
- [Key Findings](#key-findings)
- [Pipeline Architecture](#pipeline-architecture)
- [Generated Artifacts](#generated-artifacts)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Tech Stack](#tech-stack)

---

## Overview

Standard QA benchmarks test what an LLM *knows*. Real-world applications such as adaptive tutoring, synthetic student-data generation, and behavioral simulation require something harder: **holding the model's own knowledge in reserve** and reasoning from a more limited belief state.

This project breaks that problem into three core stages:
1. **Concept Decomposition:** Use an LLM to decompose multiple-choice science questions into 3 generalizable prerequisite concepts ranked from hardest (`1`) to easiest (`3`).
2. **Naive-Human Simulation:** Prompt the LLM to answer *as if* it lacks the $k \in \{1, 2, 3\}$ hardest concepts, comparing two prompting strategies (**Persona Suppression** vs. **Reasoning Trace**).
3. **Failure & Leakage Analysis:** Measure how often the model leaks forbidden concepts into its reasoning, classify outcomes (`success`, `leakage-driven`, `off-distribution`), and evaluate confidence calibration.

---

## Key Findings

- **Baseline False-Belief ToM:** The model passed classic first-order false-belief tasks (Sally-Anne, Unexpected Contents) as well as a novel stress test (*Kesh the robot* with a simultaneous object move and label swap).
- **Severe Knowledge Leakage at Scale (Combined Dataset, $n = 114$):**
  - **80.7%** of simulated responses were **leakage-driven** (matching the gold answer despite missing prerequisite concepts).
  - **16.7%** were **successes** (matching the expected naive answer).
  - **2.6%** were **off-distribution** (matching neither).
- **Collapse Beyond $k = 1$:** Success dropped from **36.8%** ($k=1$) to **10.5%** ($k=2$) and **2.6%** ($k=3$), while textual concept leakage rose from **47.4%** ($k=1, 2$) to **68.4%** ($k=3$)—with **54.4%** overall reasoning-text leakage.
- **Difficulty & Subject Effects:** Leakage reached **100%** on difficulty-3 questions and was highest in conceptually entangled subjects (**chemistry: 100%**, **astronomy: 83.3%**) compared to more modular subjects (**earth science: 43.3%**).
- **Confidence Miscalibration:** Reported confidence was uniformly high (**~0.87**) and completely decoupled from ground-truth correctness (`0.871` whether matching gold or not), offering no reliable signal for task success.
- **Best Pilot Configuration:** **Strategy B (Reasoning Trace) at $k = 1$** achieved the highest alignment with expected naive answers (**50.0%** on the pilot set), though both strategies collapsed to **0.0%** at $k \ge 2$.

---

## Pipeline Architecture

1. **LLM & LangChain Fundamentals (Section 1)**
   - Automatic model fallback chain (`gemma-4-31b-it` $\rightarrow$ `gemma-4-26b-a4b-it-maas` $\rightarrow$ `gemini-3.1-flash-lite`) handling rate-limit (`429`) and transient server (`503`) errors.
   - Structured output parsing via `PydanticOutputParser` (`QAResponse`: `answer`, `reasoning`, `confidence`) with `OutputFixingParser` recovery.
   - Reproducible 100-question OpenBookQA sample (`seed=42`) enriched with LLM-generated `subject_area` and `difficulty` (1–5) labels using crash-safe CSV checkpointing.

2. **Theory of Mind Background & Sanity Checks (Section 2)**
   - Evaluation of first-order ToM on classic false-belief tasks and a novel distractor-heavy variant.

3. **Concept Extraction (Section 3)**
   - Stratified 8-question pilot covering $\ge 3$ subject areas and $\ge 3$ difficulty levels.
   - Few-shot vs. zero-shot structured extraction (`ConceptExtraction`) enforcing exactly 3 generalizable, non-leaky concepts ranked hardest to easiest.
   - Manual calibration against human-annotated decompositions, followed by scaling to all 100 questions.

4. **Simulated Naive-Human Generation (Section 4)**
   - **Strategy A (Persona Suppression):** Role-play as someone who has never learned the forbidden concept(s).
   - **Strategy B (Reasoning Trace):** Simulate the step-by-step reasoning of someone missing the forbidden concept(s) before answering.
   - Pilot run ($8 \times 3 \times 2 = 48$ generations) and scaled run with Strategy B on 30 additional questions ($30 \times 3 = 90$ generations), paired with manual and LLM-assisted expected naive answer baselines.

5. **Failure Analysis & Comparative Summary (Sections 5–6)**
   - Two-part leakage detector (case-insensitive concept name match + $\ge 40\%$ content-keyword overlap).
   - Outcome classification, stacked bar charts by $k$ and difficulty, off-distribution error analysis, pilot summary table, and confidence calibration boxplots.

---

## Generated Artifacts

The notebook uses resumable row-by-row checkpointing and produces the following CSV files:

| File | Description |
|---|---|
| `enriched_questions_checkpoint.csv` | 100 sampled OpenBookQA questions with `subject_area`, `difficulty`, and `reasoning` |
| `concepts_pilot.csv` | 3 ranked prerequisite concepts for the 8 pilot questions |
| `concepts_all.csv` | 3 ranked prerequisite concepts for all 100 working questions |
| `simulated_responses_pilot.csv` | 48 pilot simulations (8 questions $\times$ 3 $k$-levels $\times$ 2 strategies) |
| `simulated_responses_scaled.csv` | 90 scaled simulations (30 questions $\times$ 3 $k$-levels, Strategy B) |
| `naive_answer_proposals_checkpoint.csv` | Expected naive answer proposals for the pilot set |
| `expected_naive_answers_scaled.csv` | Expected naive answers for the 30 scaled questions |

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- A free-tier API key from [Google AI Studio](https://aistudio.google.com)

### Install Dependencies

```bash
pip install datasets langchain-google-genai langchain-core langchain-classic pydantic pandas matplotlib tqdm
```

### Configure API Key

Set your Google AI Studio key as an environment variable before launching Jupyter (or enter it interactively when prompted via `getpass`):

```bash
export GOOGLE_API_KEY="your_api_key_here"
```

---

## Usage

1. Launch Jupyter Notebook or JupyterLab:
   ```bash
   jupyter notebook Task3.ipynb
   ```
2. Run the cells sequentially. All LLM generation loops check for existing checkpoint CSVs and resume automatically if interrupted by rate limits.

---

## Tech Stack

- **LLM & Orchestration:** LangChain (`langchain-google-genai`, `PromptTemplate`, `PydanticOutputParser`, `OutputFixingParser`), Google Gemini / Gemma API
- **Data & Validation:** Hugging Face `datasets` (`allenai/openbookqa`), Pydantic, Pandas
- **Visualization:** Matplotlib