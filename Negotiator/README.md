# Intent Negotiator

Placer ce dossier tel quel, puis `pip install pulp pandas matplotlib requests`, définir `GEMINI_API_KEY`
ou `GROQ_API_KEY`, et ouvrir `negotiator_gemini.ipynb` ou `negotiator_gpt_oss.ipynb`
(identiques, sauf la cellule « Fournisseur LLM »).

| Fichier | Rôle |
|---|---|
| `placement_generator.py` | MILP, **inchangé** |
| `slo_profiles.json` | profils v2 : source unique des classes, K_p et SLO nominaux |
| `relaxation.py` | formules du papier : seuils, δ = kα/α_max, vérification du JSON |
| `scoring.py` | S(π), C_lat, sélection (remplace `select_best_plan.py`) |
| `negotiator.py` | boucle Générateur <-> Negotiator |
| `llm_providers.py` | Gemini / Groq : retry, cache disque, clés hors URL |
| `adapters.py` | ground truth -> Formatted Intents ; `clean_output` / `clean_formatted` |
| `experiments.py` | borne isolée, balayage de latence, résumé, étude de λ |
| `tests/` | `PYTHONPATH=. python tests/test_negotiator.py` (avec PuLP) ; `PYTHONPATH=tests/shim:.` sans PuLP |

`tests/shim/pulp.py` n'est qu'un remplaçant de test (SciPy) : ne pas l'utiliser pour les vrais résultats (CBC).
