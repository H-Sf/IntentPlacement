"""
Intent Translator - module d'expérimentation unique (Gemini ET Ollama).

Même prompt, mêmes règles, même validation et mêmes métriques pour les deux backends.
Ce module dépend uniquement de intent_translator_v2.py (à mettre dans le même dossier).

Ce qui varie, par paramètre :
  backend   : "gemini" (API), "ollama" (local) ou "openai" (API compatible OpenAI : Groq, Cerebras,
              OpenRouter, Mistral... -> base_url=..., api_key=... ou variable GROQ_API_KEY)
  retriever : None      -> baseline, tous les profils dans le prompt
              "tfidf"   -> top-k par TF-IDF (celui utilisé jusqu'ici)
              "embed"   -> top-k par embeddings (Ollama, nomic-embed-text)
              "oracle"  -> le bon profil est toujours inclus (limite supérieure du RAG)
  prompt    : "fixed" (exemple JSON neutre, par défaut) ou "original" (ancien exemple 50/20)

Aucune correction a posteriori : les prédictions du modèle sont conservées telles quelles.
"""
import json
import math
import os
import re
import time

import requests

import intent_translator_v2 as v2
from intent_translator_v2 import (
    SYSTEM_TEMPLATE as TEMPLATE_ORIGINAL,
    format_catalog,
    format_profiles,
    _extract_json,
    _is_num,
    check_schema,
    to_formatted_intent,
    expand_intents,
    save_formatted,
    evaluate,
    print_report,
)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")


# ------------------------------------------------------------------ prompt

# L'exemple d'origine (latency 50, bandwidth 20) était recopié par gemma. La version "fixed"
# ne change que cette ligne : catalogue, profils et règles sont identiques.
_EXAMPLE_OLD = ('{{"services": ["s1", "s3"], "latency": 50, "bandwidth": 20, '
                '"profile_id": "P1_realtime_interaction"}}')
_EXAMPLE_NEW = ('{{"services": ["<service id>", "<service id>"], "latency": <number or null>, '
                '"bandwidth": <number or null>, "profile_id": "<profile id or null>"}}')
TEMPLATE_FIXED = TEMPLATE_ORIGINAL.replace(_EXAMPLE_OLD, _EXAMPLE_NEW)
assert TEMPLATE_FIXED != TEMPLATE_ORIGINAL, "exemple du prompt introuvable : v2 a changé ?"


def build_prompt(data, profile_list, template):
    return template.format(catalog=format_catalog(data),
                           profiles=format_profiles({"profiles": profile_list}))


# --------------------------------------------------------------- retrievers

_STOP = set("i a an the to of and or in on at by for with without as is are be it its my me we "
            "when while than that this these those from into over under only even if so can "
            "want prefer would like not do does need".split())


def _tok(text):
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in _STOP]


class TfidfRetriever:
    """Retrieval lexical (le même que dans les expériences précédentes)."""

    def __init__(self, profiles):
        self.profiles = profiles["profiles"]
        self.docs, df = [], {}
        for p in self.profiles:
            toks = _tok(p["profile_id"].replace("_", " ") + " " + p["description"] + " " + " ".join(p["indicators"]))
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self.docs.append({"tf": tf, "ind": [i.lower() for i in p["indicators"]]})
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        n = len(self.profiles)
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1 for t, f in df.items()}

    def prepare(self, texts):
        pass

    def retrieve(self, text, top_k=3):
        q = {}
        for t in _tok(text):
            q[t] = q.get(t, 0) + 1
        low = text.lower()
        scored = []
        for p, d in zip(self.profiles, self.docs):
            common = set(q) & set(d["tf"])
            dot = sum(q[t] * d["tf"][t] * self.idf[t] ** 2 for t in common)
            nq = math.sqrt(sum((c * self.idf.get(t, 1.0)) ** 2 for t, c in q.items())) or 1.0
            nd = math.sqrt(sum((c * self.idf[t]) ** 2 for t, c in d["tf"].items())) or 1.0
            score = dot / (nq * nd) + sum(2.0 for i in d["ind"] if i and i in low)
            scored.append((score, p))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored[:top_k]]

    def last_cost_s(self, text):
        return 0.0


def _ollama_embed(texts, model, url, timeout=600):
    """Embeddings via Ollama. Le modèle d'embedding est déchargé juste après (keep_alive=0)
    pour ne pas occuper la mémoire du modèle de génération."""
    r = requests.post(f"{url}/api/embed",
                      json={"model": model, "input": texts, "keep_alive": 0}, timeout=timeout)
    if r.status_code == 404 and "model" in r.text.lower() and "not found" in r.text.lower():
        raise RuntimeError(f"Modèle d'embedding absent. Lance dans un terminal : ollama pull {model}")
    if r.status_code == 200:
        return r.json()["embeddings"]
    if r.status_code == 404:        # anciennes versions d'Ollama : /api/embeddings, un texte à la fois
        out = []
        for t in texts:
            rr = requests.post(f"{url}/api/embeddings",
                               json={"model": model, "prompt": t, "keep_alive": 0}, timeout=timeout)
            if rr.status_code != 200:
                raise RuntimeError(f"Ollama embeddings HTTP {rr.status_code}: {rr.text[:300]}")
            out.append(rr.json()["embedding"])
        return out
    raise RuntimeError(f"Ollama embeddings HTTP {r.status_code}: {r.text[:300]}")


def _unit(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class EmbeddingRetriever:
    """Top-k par similarité cosinus. Les embeddings de toutes les intents sont calculés AVANT
    la boucle (prepare), pour qu'Ollama ne recharge pas deux modèles en alternance."""

    def __init__(self, profiles, embed_model="nomic-embed-text", ollama_url=OLLAMA_URL, cache_path=None):
        self.profiles = profiles["profiles"]
        self.model, self.url, self.cache_path = embed_model, ollama_url, cache_path
        nomic = "nomic" in embed_model
        self.q_prefix = "search_query: " if nomic else ""
        self.d_prefix = "search_document: " if nomic else ""
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            try:
                self.cache = json.load(open(cache_path, encoding="utf-8"))
            except Exception:
                self.cache = {}
        self.cost = {}
        self.doc_vecs = None

    def _doc_text(self, p):
        # mêmes champs que le TF-IDF : description + indicateurs, pas les valeurs numériques
        return self.d_prefix + p["description"] + ". " + "; ".join(p["indicators"])

    def _embed_cached(self, kind, texts):
        key = lambda t: f"{self.model}|{kind}|{t}"
        todo = [t for t in texts if key(t) not in self.cache]
        t0 = time.perf_counter()
        if todo:
            vecs = _ollama_embed(todo, self.model, self.url)
            for t, v in zip(todo, vecs):
                self.cache[key(t)] = _unit(v)
            if self.cache_path:
                with open(self.cache_path, "w", encoding="utf-8") as f:
                    json.dump(self.cache, f)
        return [self.cache[key(t)] for t in texts], (time.perf_counter() - t0) / max(len(todo), 1) if todo else 0.0

    def prepare(self, texts):
        self.doc_vecs, _ = self._embed_cached("doc", [self._doc_text(p) for p in self.profiles])
        texts = list(dict.fromkeys(texts))
        vecs, per_text = self._embed_cached("query", [self.q_prefix + t for t in texts])
        self._qvecs = dict(zip(texts, vecs))
        self.cost = {t: per_text for t in texts}

    def retrieve(self, text, top_k=3):
        if self.doc_vecs is None or text not in self._qvecs:
            self.prepare([text] + list(getattr(self, "_qvecs", {})))
        q = self._qvecs[text]
        scored = sorted(((sum(a * b for a, b in zip(q, d)), p) for d, p in zip(self.doc_vecs, self.profiles)),
                        key=lambda x: x[0], reverse=True)
        return [p for _, p in scored[:top_k]]

    def last_cost_s(self, text):
        return self.cost.get(text, 0.0)


class OracleRetriever:
    """Limite supérieure du RAG : même prompt qu'avec le TF-IDF, mais le bon profil est
    toujours présent (il remplace le dernier profil récupéré s'il manquait)."""

    def __init__(self, profiles, expected):
        self.base = TfidfRetriever(profiles)
        self.by_id = {p["profile_id"]: p for p in profiles["profiles"]}
        self.expected = expected

    def prepare(self, texts):
        pass

    def retrieve(self, text, top_k=3):
        got = self.base.retrieve(text, top_k)
        exp = self.expected.get(text)
        if exp and exp in self.by_id and exp not in [p["profile_id"] for p in got]:
            got = got[:max(top_k - 1, 0)] + [self.by_id[exp]]
        return got

    def last_cost_s(self, text):
        return 0.0


# --------------------------------------------------------------------- LLM

def list_models(ollama_url=OLLAMA_URL):
    r = requests.get(f"{ollama_url}/api/tags", timeout=30)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


def warmup(model, num_ctx=8192, keep_alive="30m", ollama_url=OLLAMA_URL):
    requests.post(f"{ollama_url}/api/chat", json={
        "model": model, "messages": [{"role": "user", "content": "ok"}], "stream": False,
        "keep_alive": keep_alive, "options": {"num_ctx": num_ctx, "num_predict": 1},
    }, timeout=900)


def _call_ollama(model, system_prompt, user_prompt, num_ctx, ollama_url, timeout=900, keep_alive="30m"):
    payload = {
        "model": model, "stream": False, "format": "json", "keep_alive": keep_alive,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    t = time.perf_counter()
    r = requests.post(f"{ollama_url}/api/chat", json=payload, timeout=timeout)
    call_s = time.perf_counter() - t
    if r.status_code != 200:
        raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:500]}")
    res = r.json()
    text = (res.get("message") or {}).get("content", "")
    meta = {"call_s": call_s, "retries": 0, "wait_s": 0.0,
            "prompt_tokens": res.get("prompt_eval_count", 0), "gen_tokens": res.get("eval_count", 0),
            "load_s": res.get("load_duration", 0) / 1e9, "prompt_eval_s": res.get("prompt_eval_duration", 0) / 1e9,
            "eval_s": res.get("eval_duration", 0) / 1e9}
    return _extract_json(text), text, meta


def _call_gemini(model, system_prompt, user_prompt, max_retries):
    try:
        out, text = v2.call_llm(model, system_prompt, user_prompt, max_retries=max_retries)
    finally:
        m = dict(v2.LAST_CALL_META)
    meta = {"call_s": m.get("call_s", 0.0), "retries": m.get("retries", 0), "wait_s": m.get("wait_s", 0.0),
            "prompt_tokens": 0, "gen_tokens": 0, "load_s": 0.0, "prompt_eval_s": 0.0, "eval_s": 0.0}
    return out, text, meta


GROQ_URL = "https://api.groq.com/openai/v1"


def _call_openai(model, system_prompt, user_prompt, max_retries, base_url, api_key, reasoning_effort, timeout=300):
    """API compatible OpenAI (Groq par défaut). Réessaie sur 429/5xx en respectant Retry-After.
    Un 429 de limite JOURNALIÈRE n'est pas réessayé (inutile d'attendre) : il lève une erreur claire."""
    key = api_key or os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("clé API absente : passe api_key=... ou définis la variable GROQ_API_KEY")
    payload = {
        "model": model, "temperature": 0, "max_completion_tokens": 4096,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "response_format": {"type": "json_object"},
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    retries, waited = 0, 0.0
    while True:
        t = time.perf_counter()
        r = requests.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, headers=headers, timeout=timeout)
        call_s = time.perf_counter() - t
        if r.status_code == 200:
            break
        body = r.text[:500]
        if r.status_code == 400 and "response_format" in body and "response_format" in payload:
            del payload["response_format"]          # modèle sans mode JSON : on s'appuie sur l'extraction du JSON
            continue
        if r.status_code == 400 and "reasoning_effort" in body and "reasoning_effort" in payload:
            del payload["reasoning_effort"]
            continue
        if r.status_code == 429 and ("per day" in body.lower() or "tokens per day" in body.lower() or "TPD" in body):
            raise RuntimeError("Limite JOURNALIÈRE atteinte, reprends demain (le cache garde les intents déjà faites) : " + body)
        if r.status_code in (429, 500, 502, 503, 504) and retries < max_retries:
            try:
                wait = float(r.headers.get("retry-after", ""))
            except ValueError:
                wait = min(10.0 * 2 ** retries, 60.0)
            wait = min(max(wait, 1.0) + 0.5, 120.0)
            print(f"HTTP {r.status_code}. Waiting {wait:.1f}s...")
            time.sleep(wait)
            retries += 1
            waited += wait
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {body}")
    res = r.json()
    text = ((res.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    usage = res.get("usage") or {}
    meta = {"call_s": call_s, "retries": retries, "wait_s": waited,
            "prompt_tokens": usage.get("prompt_tokens", 0), "gen_tokens": usage.get("completion_tokens", 0),
            "load_s": 0.0, "prompt_eval_s": 0.0, "eval_s": 0.0}
    return _extract_json(text), text, meta


# --------------------------------------------------------------------- main

def make_retriever(kind, profiles, expected=None, embed_model="nomic-embed-text",
                   embed_cache_path=None, ollama_url=OLLAMA_URL):
    if kind is None:
        return None
    if kind == "tfidf":
        return TfidfRetriever(profiles)
    if kind == "embed":
        return EmbeddingRetriever(profiles, embed_model, ollama_url, embed_cache_path)
    if kind == "oracle":
        if not expected:
            raise ValueError("retriever='oracle' demande expected={description: profile_id}")
        return OracleRetriever(profiles, expected)
    raise ValueError(f"retriever inconnu : {kind!r} (None, 'tfidf', 'embed', 'oracle')")


def translate(intents, data, profiles, model, backend="gemini", retriever=None, top_k=3, prompt="fixed",
              expected=None, num_ctx=8192, max_retries=8, cache_path=None,
              embed_model="nomic-embed-text", embed_cache_path=None, ollama_url=OLLAMA_URL,
              base_url=GROQ_URL, api_key=None, reasoning_effort=None):
    """Retourne {"formatted": {"intentions": [...]}, "raw": [...], "stats": [...]}."""
    if backend not in ("gemini", "ollama", "openai"):
        raise ValueError("backend : 'gemini', 'ollama' ou 'openai'")
    if prompt not in ("fixed", "original"):
        raise ValueError("prompt : 'fixed' ou 'original'")
    template = TEMPLATE_FIXED if prompt == "fixed" else TEMPLATE_ORIGINAL
    service_ids = {s["id"] for s in data["services"]}
    full_prompt = build_prompt(data, profiles["profiles"], template)
    ret = make_retriever(retriever, profiles, expected, embed_model, embed_cache_path, ollama_url)

    cache = {}
    if cache_path and os.path.exists(cache_path):
        try:
            cache = json.load(open(cache_path, encoding="utf-8"))
        except Exception:
            cache = {}
    ckey = lambda text: "|".join([backend, model, str(retriever), str(top_k if retriever else "-"), prompt, text])

    items = expand_intents(intents)
    todo = [t for _, t in items if not (cache.get(ckey(t)) or {}).get("out")]
    if ret is not None and todo:
        ret.prepare(todo)                       # embeddings calculés avant la boucle
        if backend == "ollama" and retriever == "embed":
            warmup(model, num_ctx, ollama_url=ollama_url)   # recharge gemma si Ollama l'avait déchargé

    formatted, raw, stats = [], [], []
    for intent_id, text in items:
        hit = cache.get(ckey(text))
        if hit and hit.get("out") is not None:
            out, raw_text, err = hit["out"], hit["raw_text"], None
            elapsed, net, retrieval_s, retrieved_ids, meta = hit["elapsed"], hit["net"], hit["retrieval_s"], hit["retrieved_ids"], hit["meta"]
            print(f"[cache] {intent_id} déjà traitée, on la saute")
        else:
            sys_prompt, retrieval_s, retrieved_ids = full_prompt, 0.0, []
            if ret is not None:
                t_r = time.perf_counter()
                got = ret.retrieve(text, top_k)
                retrieval_s = (time.perf_counter() - t_r) + ret.last_cost_s(text)
                retrieved_ids = [p["profile_id"] for p in got]
                sys_prompt = build_prompt(data, got, template)
            t0 = time.perf_counter()
            meta = {"call_s": 0.0, "retries": 0, "wait_s": 0.0, "prompt_tokens": 0, "gen_tokens": 0,
                    "load_s": 0.0, "prompt_eval_s": 0.0, "eval_s": 0.0}
            try:
                if backend == "ollama":
                    out, raw_text, meta = _call_ollama(model, sys_prompt, json.dumps({"intent": text}), num_ctx, ollama_url)
                elif backend == "openai":
                    out, raw_text, meta = _call_openai(model, sys_prompt, json.dumps({"intent": text}), max_retries,
                                                       base_url, api_key, reasoning_effort)
                else:
                    out, raw_text, meta = _call_gemini(model, sys_prompt, json.dumps({"intent": text}), max_retries)
                err = None
            except Exception as e:
                out, raw_text, err = None, "", str(e)
            elapsed = time.perf_counter() - t0
            net = meta["call_s"] if out is not None else 0.0
            if cache_path and out is not None:
                cache[ckey(text)] = {"out": out, "raw_text": raw_text, "elapsed": elapsed, "net": net,
                                     "retrieval_s": retrieval_s, "retrieved_ids": retrieved_ids, "meta": meta}
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False)

        formatted.append(to_formatted_intent(intent_id, text, out))
        if out is None:
            print(f"WARNING: Translation failed for {intent_id}: {err or 'JSON invalide'}")
        raw.append({"id": intent_id, "raw_text": raw_text, "error": err})
        stats.append({
            "id": intent_id, "text": text, "time": elapsed, "time_net": net,
            "retrieval_s": retrieval_s, "retrieved_ids": retrieved_ids,
            "prompt_tokens": meta["prompt_tokens"], "gen_tokens": meta["gen_tokens"],
            "load_s": meta["load_s"], "prompt_eval_s": meta["prompt_eval_s"], "eval_s": meta["eval_s"],
            "retries": meta["retries"], "wait_s": meta["wait_s"],
            "json_ok": out is not None, "schema_ok": check_schema(out, service_ids),
            "pred_services": out["services"] if isinstance(out, dict) and isinstance(out.get("services"), list) else [],
            "profile_id": out.get("profile_id") if isinstance(out, dict) else None,
            "pred_slo": {k: out[k] for k in ("latency", "bandwidth") if isinstance(out, dict) and _is_num(out.get(k))},
        })
    return {"formatted": {"intentions": formatted}, "raw": raw, "stats": stats}


# ------------------------------------------------------------------ rapports

def profile_report(stats, expected):
    """Sépare les erreurs du retrieval de celles du modèle (expected = {description: profile_id})."""
    sub = [(s, expected[s["text"]]) for s in stats if s["text"] in expected]
    n = len(sub)
    if not n:
        print("profile_report : aucune intent trouvée dans `expected`")
        return
    has_ret = any(s.get("retrieved_ids") for s, _ in sub)
    print("-" * 60)
    print("PROFILS (retrieval vs choix du modèle)")
    if has_ret:
        hit = sum(e in (s.get("retrieved_ids") or []) for s, e in sub)
        top1 = sum(bool(s.get("retrieved_ids")) and s["retrieved_ids"][0] == e for s, e in sub)
        print(f"Bon profil récupéré (top-k)   : {hit}/{n}  (en 1ʳᵉ position : {top1}/{n})")
        print(f"Profil choisi ∈ récupérés     : {sum(s['profile_id'] in (s.get('retrieved_ids') or []) for s, _ in sub)}/{n}")
    print(f"Profil choisi = profil attendu : {sum(s['profile_id'] == e for s, e in sub)}/{n}")
    print("-" * 60)


def timing_summary(stats):
    n = len(stats) or 1
    avg = lambda k: sum(s.get(k, 0.0) for s in stats) / n
    return {"avg_prompt_tokens": avg("prompt_tokens"), "avg_gen_tokens": avg("gen_tokens"),
            "avg_retrieval_ms": 1000 * avg("retrieval_s"), "avg_load_s": avg("load_s"),
            "avg_prompt_eval_s": avg("prompt_eval_s"), "avg_eval_s": avg("eval_s")}


def report(result, GT, GT_SLO, title="", expected=None):
    """Rapport complet : métriques habituelles + profils + temps."""
    print_report(evaluate(result["stats"], GT, GT_SLO), title)
    if expected:
        profile_report(result["stats"], expected)
    t = timing_summary(result["stats"])
    if t["avg_prompt_tokens"]:
        print({k: round(v, 3) for k, v in t.items()})


def save_run(result, tag, GT, GT_SLO):
    """Écrit formatted_/raw_/stats_/report_<tag>.json"""
    save_formatted(result, f"formatted_{tag}.json", f"raw_{tag}.json")
    with open(f"stats_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(result["stats"], f, ensure_ascii=False, indent=2)
    with open(f"report_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(evaluate(result["stats"], GT, GT_SLO), f, ensure_ascii=False, indent=2)
    print("écrit :", [f"{p}_{tag}.json" for p in ("formatted", "raw", "stats", "report")])
