# Intent Negotiator

See the root `README.md` of the repository for the overview, installation and example outputs.

Files in this folder:

| File | Role |
|---|---|
| `placement_generator.py` | MILP, unchanged (copy needed for imports) |
| `relaxation.py` | Relaxation formulas, thresholds and profile checks |
| `scoring.py` | Score S, total latency, plan selection |
| `negotiator.py` | Generator / Negotiator loop |
| `llm_providers.py` | Gemini and Groq providers (retry, disk cache) |
| `adapters.py` | Input adapters and cleaning of the Translator output |
| `experiments.py` | Isolated upper bound, summaries, lambda study |
| `negotiator_gemini.ipynb`, `negotiator_gpt_oss.ipynb` | Experiments (identical except the LLM provider cell) |
| `tests/` | `PYTHONPATH=. python tests/test_negotiator.py` (with PuLP); `PYTHONPATH=tests/shim:.` without PuLP |

`tests/shim/pulp.py` is only a test stand-in (SciPy): do not use it for real results (CBC).
