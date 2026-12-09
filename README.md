# IntentPlacement

SLO-aware service placement in the cloud continuum from natural-language intents.
The framework chains three components:

```
natural-language intent
   -> Intent Translator        (LLM + RAG)      services + SLOs + SLO profile
   -> Placement Plan Generator (MILP, PuLP/CBC) service-to-node assignment, exclusion causes
   -> Intent Negotiator        (LLM)            bounded SLO relaxation of unplaced intents
```

The MILP is never modified by the Negotiator: relaxation only changes the SLO thresholds
(deterministically, within the intent's profile), and the MILP is run again.

## Repository layout

| Folder | Content |
|---|---|
| `Data/` | Shared inputs: `dataset_4_profiles.json` (network and services, 50 intents), `ground_truth_reformulated.json` (30 reference intents), `slo_profiles.json` (12 SLO profiles), `formatted_gemini_norag_reform_with_profiles.json` (Translator output used end to end) |
| `Translator/` | Intent Translator experiments (Gemini and GPT notebooks, scripts). `Example_output_gemini_no_rag/` shows the produced files (`raw_`, `formatted_`, `report_`, `stats_`) |
| `PlacementPlanGenerator/` | MILP notebook (`new_milp.ipynb`), and the LLM-generated placement prompt/output used for comparison. `Example_output_milp/placement_plan.json` shows a plan |
| `Negotiator/` | Intent Negotiator code and notebooks (Gemini and gpt-oss-120b). `Example_output_gemini_end_to_end/` shows the produced files |

## Intent identifiers

`r1`-`r30`: ground-truth intents. `i1`-`i30`: Translator output (end-to-end run).
`i1`-`i50`: intents of `dataset_4`.

## Installation

```
pip install pulp pandas matplotlib requests
```

Define the API key of the LLM you use (never commit keys):
`GEMINI_API_KEY` (Gemini) or `GROQ_API_KEY` (gpt-oss-120b via Groq).
Translator notebooks may need additional packages (OpenAI or Gemini clients, scikit-learn for
TF-IDF retrieval): see their imports.

## Running the Negotiator

Open `Negotiator/negotiator_gemini.ipynb` or `Negotiator/negotiator_gpt_oss.ipynb`
(identical except for the LLM provider cell). In the configuration cell:

- set the data paths (`DATA_PATH`, `PROFILES_PATH`, `GT_PATH`, `TRANSLATED_PATH`) to the files in `Data/`;
- `INPUT = "ground_truth"` evaluates the Negotiator on the reference intents (30);
  `INPUT = "translated"` runs it on the Translator output, after cleaning (end to end);
- `LAMBDA = 0.5` weights the relaxation penalty in the score.

Three modes are compared: `none` (nominal MILP only), `rule` (all candidate dimensions are relaxed,
no LLM) and `llm` (the LLM selects the dimensions to relax, or refuses).

LLM answers are cached on disk (`llm_cache.json`): a rerun is free and identical. To measure
run-to-run variability, delete the cache file between runs.

Outputs (in the output folder): `main.csv` (one row per mode: intents placed at nominal level and
after negotiation, score S, total latency, LLM calls and refusals, times), `result_{none,rule,llm}.json`
(candidate plans per iteration, relaxed thresholds, per-intent trace with the LLM explanations), and
`llm_cache.json`.

| File | Role |
|---|---|
| `placement_generator.py` | MILP, unchanged |
| `relaxation.py` | Relaxation formulas, thresholds and profile checks |
| `scoring.py` | Score S, total latency, plan selection |
| `negotiator.py` | Generator / Negotiator loop |
| `llm_providers.py` | Gemini and Groq providers (retry, disk cache) |
| `adapters.py` | Input adapters and cleaning of the Translator output |
| `experiments.py` | Isolated upper bound, summaries, lambda study |

## Example outputs

- `Translator/Example_output_gemini_no_rag/`: raw LLM output, formatted intents, validation report and statistics.
- `PlacementPlanGenerator/Example_output_milp/placement_plan.json`: MILP placement plan.
- `Negotiator/Example_output_gemini_end_to_end/`: `main.csv` and `result_{none,rule,llm}.json`
  of the end-to-end run (Translator output, Gemini).

## Notes

- Results reported in the paper use `lambda = 0.5`; LLM runs are repeated with an empty cache.
- LLM-based steps depend on the model version and the provider; keep the model identifier given in the notebooks.
