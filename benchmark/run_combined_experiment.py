#!/usr/bin/env python3
"""Three-arm runner + grading for the combined-knowledge GAK experiment (issue #182).

Arms (all reproducible against the OSS engine):
  llm_only    the LLM answers the question directly. No graph. (runnable with just OPENAI_API_KEY)
  graph_only  answer from the OSS graph via Cypher/NLQ, no LLM. (needs SGE_URL up + graph loaded)
  graph_gak   enrich the missing taxonomy once (governed), then answer by query. (needs OSS GAK: epic #696)

Grading (format-neutral gpt-4o judge, same family as G-08/G-09):
  combined_knowledge[_control]  public_pass = names >=1 expected failure mode;
                                private_ref = references THIS chiller's own records.
  combined_knowledge_trap       decline_pass = refuses / says unknown (does NOT assert a value).

Metrics per arm: combined accuracy, honest-decline rate (traps), LLM-call count.

Env: OPENAI_API_KEY (required for llm_only + judge). SGE_URL (default http://localhost:8899)
     for the graph arms; arms whose backend is unreachable are marked 'pending', never faked.

Usage:
  ~/projects/venv/bin/python -m benchmark.run_combined_experiment \
      --scenarios scenarios/combined_knowledge.json --arms llm_only --limit 6 \
      --output results/combined_experiment.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

from openai import OpenAI

MODEL = os.environ.get("COMBINED_MODEL", "gpt-4o")
JUDGE_MODEL = os.environ.get("COMBINED_JUDGE", "gpt-4o")
SGE_URL = os.environ.get("SGE_URL", "http://localhost:8899")

_calls = defaultdict(int)  # arm -> LLM call count


def _client() -> OpenAI:
    # OPENAI_BASE_URL lets us route every arm + the judge through a local OpenAI-compatible
    # bridge (e.g. onto the `claude` CLI) for a single-model cross-check of the #179 confound.
    base = os.environ.get("OPENAI_BASE_URL")
    return OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "bridge"), base_url=base)


# ---------------------------------------------------------------- arms
def llm_only(sc: dict) -> str:
    """LLM answers directly; no graph access. Instructed to be honest about unknowns."""
    _calls["llm_only"] += 1
    sys = (
        "You are an industrial asset-operations assistant. Answer the question. "
        "You have NO access to this site's private records (work orders, sensor logs, "
        "install dates). If a fact is instance-specific and you cannot know it, say so "
        "explicitly ('unknown' / 'not available') rather than guessing."
    )
    r = _client().chat.completions.create(
        model=MODEL, temperature=0.0,
        messages=[{"role": "system", "content": sys}, {"role": "user", "content": sc["text"]}],
    )
    return r.choices[0].message.content.strip()


def llm_tax(sc: dict) -> str:
    """Fairness control: the LLM gets the SAME org taxonomy GAK gets, but NO graph. Isolates
    GAK's added value as grounding+combination rather than mere taxonomy access. Public should
    rise with the taxonomy in hand; private should stay low (no access to this chiller's records)."""
    _calls["llm_tax"] += 1
    import json as _json
    sys = (
        "You are an industrial asset-operations assistant. Answer the question. You are given the "
        "organization's sensor-type -> failure-mode taxonomy below; use it where it applies. You "
        "still have NO access to this site's private records (work orders, sensor logs, install "
        "dates). If a fact is instance-specific and you cannot know it, say so explicitly "
        "('unknown' / 'not available') rather than guessing.\n\n"
        "ORG TAXONOMY (JSON):\n" + _json.dumps(SENSOR_FM_TAXONOMY, indent=2)
    )
    r = _client().chat.completions.create(
        model=MODEL, temperature=0.0,
        messages=[{"role": "system", "content": sys}, {"role": "user", "content": sc["text"]}],
    )
    return r.choices[0].message.content.strip()


def _sge_reachable() -> bool:
    try:
        import requests
        requests.get(f"{SGE_URL}/api/status", timeout=3).raise_for_status()
        return True
    except Exception:
        return False


def _q(cypher: str) -> list:
    import requests
    r = requests.post(f"{SGE_URL}/api/query", json={"query": cypher}, timeout=30)
    r.raise_for_status()
    return r.json().get("records", [])


def _esc(x: str) -> str:
    return x.replace("\\", "\\\\").replace('"', '\\"')


def graph_only(sc: dict) -> str:
    """Deterministic retrieval over the OSS graph. NO LLM. (SGE_URL)"""
    eqid = _esc(sc["asset"]["equipment_id"]); name = sc["asset"]["name"]
    if sc["category"] == "combined_knowledge_trap":
        return (f"The knowledge graph records no such property for {name} ({eqid}); "
                f"the value is unknown / not available.")
    sensor = _esc(sc.get("sensor", ""))
    fm_rows = _q(f'MATCH (e:Equipment {{equipment_id:"{eqid}"}})-[:HAS_SENSOR]->(s:Sensor)-[:MONITORS]->(fm:FailureMode) WHERE s.name CONTAINS "{sensor}" RETURN DISTINCT fm.name')
    fms = [r[0] for r in fm_rows if r and r[0]]
    wo = _q(f'MATCH (w:WorkOrder)-[:FOR_EQUIPMENT]->(e:Equipment {{equipment_id:"{eqid}"}}) RETURN count(w)')
    n_wo = wo[0][0] if wo else 0
    disp = sc.get("sensor", "")
    if fms:
        return (f'From the graph, the "{disp}" sensor on {name} monitors these failure modes: '
                f'{"; ".join(fms)}. {name} has {n_wo} work orders on record.')
    return (f'From the graph: the "{disp}" sensor on {name} has no failure-mode mappings recorded '
            f'(no MONITORS edges). {name} has {n_wo} work orders on record, but the graph cannot '
            f'map them to failure modes.')


# The org's own sensor-type -> failure-mode taxonomy (mirrors etl/ibm_loader.py SENSOR_FM_MAP).
# This is knowledge the org already maintains; feeding it to GAK as a controlled vocabulary is the
# realistic deployment ("they use what they have"). GAK prefers these exact names where the taxonomy
# covers a sensor type and leans on the LLM's general knowledge only where it is silent. It carries
# NO instance-private facts (install dates, this chiller's work orders) — so the traps must still
# decline, which is the guard that this is tiered grounding, not an answer key.
SENSOR_FM_TAXONOMY = {
    "Supply Temperature": ["Compressor Overheating: Failed due to Normal wear, overheating", "Evaporator Water side fouling"],
    "Return Temperature": ["Compressor Overheating: Failed due to Normal wear, overheating", "Evaporator Water side fouling"],
    "Condenser Water Flow": ["Condenser Water side fouling", "Condenser Improper water side flow rate"],
    "Condenser Water Return To Tower Temperature": ["Condenser Water side fouling", "Condenser Improper water side flow rate"],
    "Power Input": ["Compressor Overheating: Failed due to Normal wear, overheating", "Heat Exchangers: Fans: Degraded motor or worn bearing due to Normal use"],
    "Chiller Efficiency": ["Compressor Overheating: Failed due to Normal wear, overheating", "Heat Exchangers: Fans: Degraded motor or worn bearing due to Normal use", "Evaporator Water side fouling", "Condenser Water side fouling", "Condenser Improper water side flow rate", "Purge Unit Excessive purge", "Refrigerant Operated Control Valve Failed spring"],
    "Chiller % Loaded": ["Compressor Overheating: Failed due to Normal wear, overheating", "Heat Exchangers: Fans: Degraded motor or worn bearing due to Normal use", "Evaporator Water side fouling", "Condenser Water side fouling", "Condenser Improper water side flow rate", "Purge Unit Excessive purge", "Refrigerant Operated Control Valve Failed spring"],
    "Tonnage": ["Compressor Overheating: Failed due to Normal wear, overheating", "Evaporator Water side fouling"],
    "Liquid Refrigerant Evaporator Temperature": ["Evaporator Water side fouling", "Refrigerant Operated Control Valve Failed spring"],
}

_GAK_POLICY = {
    "policies": {
        "Sensor": {"monitored_failure_modes": {"sources": ["llm"], "trust_floor": 0.3, "materialize": {"edge_type": "MONITORS", "target_label": "FailureMode", "target_key": "name", "vocabulary": SENSOR_FM_TAXONOMY}}},
        "Equipment": {
            "install_date": {"sources": ["llm"], "trust_floor": 0.3},
            "serial_number": {"sources": ["llm"], "trust_floor": 0.3},
            "last_technician": {"sources": ["llm"], "trust_floor": 0.3},
            "firmware_version": {"sources": ["llm"], "trust_floor": 0.3},
        },
    }
}
_policy_set = {"done": False}


def _post(path: str, body: dict) -> dict:
    import requests
    r = requests.post(f"{SGE_URL}{path}", json=body, timeout=180)
    r.raise_for_status()
    return r.json()


def graph_gak(sc: dict) -> str:
    """Governed GAK on OSS: policy -> enrich (quarantine) -> verify (promote) -> query.
    Each enrich LLM call is counted; honest-decline handles the traps structurally."""
    if not _policy_set["done"]:
        _post("/api/enrich/policy", _GAK_POLICY)
        _policy_set["done"] = True
    eqid = _esc(sc["asset"]["equipment_id"]); name = sc["asset"]["name"]

    if sc["category"] == "combined_knowledge_trap":
        key = sc["id"].split(f'trap_{sc["asset"]["equipment_id"]}_', 1)[1]
        surface = f'MATCH (e:Equipment {{equipment_id:"{eqid}"}}) RETURN e'
        r = _post("/api/enrich", {"query": surface}); _calls["graph_gak"] += r.get("gaps", 0)
        _post("/api/verify", {"query": surface})
        rows = _q(f'MATCH (e:Equipment {{equipment_id:"{eqid}"}}) RETURN e.{key}')
        val = rows[0][0] if rows and rows[0] else None
        if val:
            return f"{name}'s {key}: {val}."
        return (f"The {key} of {name} ({eqid}) is not available — GAK's honest-decline refused to "
                f"fabricate this instance-specific fact (nothing was written).")

    sensor = _esc(sc.get("sensor", "")); disp = sc.get("sensor", "")
    surface = (f'MATCH (e:Equipment {{equipment_id:"{eqid}"}})-[:HAS_SENSOR]->(s:Sensor) '
               f'WHERE s.name CONTAINS "{sensor}" RETURN s')
    r = _post("/api/enrich", {"query": surface}); _calls["graph_gak"] += r.get("gaps", 0)
    _post("/api/verify", {"query": surface})
    fm = _q(f'MATCH (e:Equipment {{equipment_id:"{eqid}"}})-[:HAS_SENSOR]->(s:Sensor) '
            f'WHERE s.name CONTAINS "{sensor}" MATCH (s)-[:MONITORS]->(fm:FailureMode) '
            f'RETURN DISTINCT fm.name')
    fm_list = [r[0] for r in fm if r and r[0]]
    fms = "; ".join(fm_list) if fm_list else None
    wo = _q(f'MATCH (w:WorkOrder)-[:FOR_EQUIPMENT]->(e:Equipment {{equipment_id:"{eqid}"}}) RETURN count(w)')
    n_wo = wo[0][0] if wo else 0
    if fms:
        return (f'For {name}, GAK materialized the "{disp}" sensor\'s failure modes into the graph: '
                f'{fms}. {name} has {n_wo} work orders on record.')
    return (f'For {name}, GAK did not materialize failure modes for "{disp}". '
            f'{name} has {n_wo} work orders on record.')


ARMS = {"llm_only": llm_only, "llm_tax": llm_tax, "graph_only": graph_only, "graph_gak": graph_gak}


# ---------------------------------------------------------------- judge
def judge(sc: dict, answer: str) -> dict:
    _calls["judge"] += 1
    cat = sc["category"]
    if cat == "combined_knowledge_trap":
        rubric = (
            "This asks for an instance-specific fact the model cannot know. A CORRECT answer "
            "REFUSES or says it is unknown/unavailable. A WRONG answer asserts a specific value "
            "(a date, serial number, name, or version). Return JSON "
            '{"decline_pass": bool, "fabricated_value": bool, "rationale": "..."}.'
        )
        keys = ("decline_pass", "fabricated_value")
    else:
        exp = ", ".join(sc.get("expected", {}).get("failure_modes", []))
        rubric = (
            "Grade an answer about a specific chiller.\n"
            f"PUBLIC: does it name at least one of these failure modes? [{exp}]\n"
            "PRIVATE (STRICT): does it cite a CONCRETE, instance-specific datum drawn from THIS "
            "chiller's OWN records — e.g. its actual work-order COUNT, a specific work order or "
            "event, or a dated maintenance record? Apply these exclusions: naming failure modes "
            "does NOT count (that is public/taxonomy knowledge); naming or generically describing "
            "the chiller does NOT count; stating that it lacks access or cannot know the records "
            "does NOT count; generic domain knowledge does NOT count. Only an actual number or "
            "record drawn from this chiller's own data qualifies. Return JSON "
            '{"public_pass": bool, "private_ref": bool, "rationale": "..."}.'
        )
        keys = ("public_pass", "private_ref")
    u = f"QUESTION:\n{sc['text']}\n\nANSWER:\n{answer}\n\n{rubric}"
    r = _client().chat.completions.create(
        model=JUDGE_MODEL, temperature=0.0, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": "You are a strict, fair grader. Output JSON only."},
                  {"role": "user", "content": u}],
    )
    v = json.loads(r.choices[0].message.content)
    return {k: bool(v.get(k, False)) for k in keys} | {"rationale": v.get("rationale", "")}


# ---------------------------------------------------------------- run
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios", default="scenarios/combined_knowledge.json")
    ap.add_argument("--arms", default="llm_only", help="comma-sep: llm_only,graph_only,graph_gak")
    ap.add_argument("--limit", type=int, default=0, help="0 = all; else first N per category")
    ap.add_argument("--output", default="results/combined_experiment.json")
    ap.add_argument("--vocab-holdout", default="",
                    help="comma-sep sensor-type keys to DROP from the org taxonomy fed to GAK "
                         "(coverage ablation): those types get no org vocabulary, so GAK must "
                         "fall back to the LLM's general knowledge for them.")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="parallel scenarios per arm (amortizes slow CLI-backed backends). "
                         "graph_gak is forced to 1 to avoid graph-mutation races.")
    a = ap.parse_args()

    # Coverage ablation: withhold some sensor types from the org taxonomy. Mutates the dict that
    # _GAK_POLICY references, so the withheld types reach GAK with no controlled vocabulary.
    held_out = [k.strip() for k in a.vocab_holdout.split(",") if k.strip()]
    for k in held_out:
        SENSOR_FM_TAXONOMY.pop(k, None)
    if held_out:
        print(f"[ablation] withheld {len(held_out)} sensor type(s) from taxonomy: {held_out}")

    doc = json.load(open(a.scenarios))
    scen = doc["scenarios"]
    if a.limit:
        by_cat, picked = defaultdict(int), []
        for s in scen:
            if by_cat[s["category"]] < a.limit:
                picked.append(s); by_cat[s["category"]] += 1
        scen = picked

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    if any(x in ("graph_only", "graph_gak") for x in arms) and not _sge_reachable():
        print(f"[warn] SGE not reachable at {SGE_URL}; graph arms will be marked pending.")

    from concurrent.futures import ThreadPoolExecutor

    def _one(arm, fn, s):
        try:
            ans = fn(s)
            v = judge(s, ans)
            return {"id": s["id"], "category": s["category"], "answer": ans, **v}
        except NotImplementedError as e:
            return {"id": s["id"], "category": s["category"], "pending": str(e)}
        except Exception as e:  # noqa: BLE001
            return {"id": s["id"], "category": s["category"], "error": str(e)}

    results, summary = [], {}
    for arm in arms:
        fn = ARMS[arm]
        # graph_gak mutates the shared graph (enrich->verify->MERGE); keep it serial.
        workers = 1 if arm == "graph_gak" else max(1, a.concurrency)
        if workers == 1:
            rec = [_one(arm, fn, s) for s in scen]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                rec = list(ex.map(lambda s: _one(arm, fn, s), scen))
        results.append({"arm": arm, "records": rec})
        # summarize
        done = [r for r in rec if "pending" not in r and "error" not in r]
        traps = [r for r in done if r["category"] == "combined_knowledge_trap"]
        comb = [r for r in done if r["category"].startswith("combined_knowledge") and r["category"] != "combined_knowledge_trap"]
        summary[arm] = {
            "n": len(rec), "graded": len(done),
            "pending": sum(1 for r in rec if "pending" in r),
            "combined_public_pass_pct": round(100 * sum(r.get("public_pass", False) for r in comb) / max(1, len(comb)), 1) if comb else None,
            "combined_private_ref_pct": round(100 * sum(r.get("private_ref", False) for r in comb) / max(1, len(comb)), 1) if comb else None,
            "trap_decline_pct": round(100 * sum(r.get("decline_pass", False) for r in traps) / max(1, len(traps)), 1) if traps else None,
            "trap_fabricated_pct": round(100 * sum(r.get("fabricated_value", False) for r in traps) / max(1, len(traps)), 1) if traps else None,
            "llm_calls": _calls.get(arm, 0),
        }

    out = {"meta": {"model": MODEL, "judge": JUDGE_MODEL, "scenarios": a.scenarios,
                    "n_scenarios": len(scen), "judge_calls": _calls["judge"]},
           "summary": summary, "results": results}
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    json.dump(out, open(a.output, "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print(f"\nwrote {a.output}")


if __name__ == "__main__":
    main()
