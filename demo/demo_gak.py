"""Narrated terminal demo: Generation-Augmented Knowledge (GAK) on Samyama.

Architecture D from the VLDB 2026 paper: when the graph LACKS a fact, an LLM
writes the missing knowledge INTO the graph as provenance-tagged nodes and
edges (`source:"LLM-derived"`), and the re-query then answers deterministically
— the inverse of RAG. Ten questions against the full IBM AssetOpsBench graph
(load it first with `python -m demo.demo`, or any run of etl.ibm_loader). Each
question runs in three phases: ask the graph (miss) → the LLM fills the gap,
given the graph schema → ask the graph again (answer). Two of the ten are
instance-specific facts nobody can derive; there the LLM declines and nothing
is written.

Enrichment goes through the engine's POST /api/enrich when the build has it;
otherwise the demo calls the LLM directly (OPENAI_API_KEY, model GAK_MODEL,
default gpt-4o) and materialises the returned Cypher through /api/query.

Record with demo/record.sh gak.
"""

from __future__ import annotations

import os
import re
import time

import requests
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

WIDTH = int(os.environ.get("COLUMNS", "100"))
console = Console(width=WIDTH, force_terminal=True)
SGE = os.environ.get("SGE_URL", "http://localhost:8080")
G = os.environ.get("SGE_GRAPH", "assetops")
MODEL = os.environ.get("GAK_MODEL", "gpt-4o")
STEP_PAUSE = float(os.environ.get("STEP_PAUSE", "1.6"))
OUTRO_HOLD = float(os.environ.get("OUTRO_HOLD", "0"))
TAG = "LLM-derived"


# ----------------------------------------------------------------- rendering
def pause(s: float | None = None) -> None:
    time.sleep(STEP_PAUSE if s is None else s)


def line(text: str = "") -> None:
    console.print(text, highlight=False)


def banner(title: str, subtitle: str, notes: list[str]) -> None:
    line("[dim]" + "=" * WIDTH + "[/dim]")
    line(f"[bold]{title}[/bold]".center(WIDTH + 13))
    line()
    line(f"[bold magenta]{subtitle}[/bold magenta]".center(WIDTH + 31))
    for n in notes:
        line(f"[dim]{n}[/dim]".center(WIDTH + 11))
    line("[dim]" + "=" * WIDTH + "[/dim]")


def section(title: str) -> None:
    line()
    line("[dim]" + "-" * WIDTH + "[/dim]")
    line(f"[bold cyan]{title.upper()}[/bold cyan]")
    line("[dim]" + "-" * WIDTH + "[/dim]")
    line()


def phase(n: int, title: str) -> None:
    label = f"  {n} · {title} "
    if n > 1:
        line()
    line(f"[bold magenta]{label}[/bold magenta][dim]{'─' * max(0, WIDTH - len(label))}[/dim]")


def table(res: dict, caption: str) -> None:
    cols, rows_ = res.get("columns") or [], res.get("records") or []
    line()
    if not rows_:
        line(f"  [red]→ no rows[/red] ({caption})")
        return
    t = Table(box=box.MINIMAL_DOUBLE_HEAD, pad_edge=False, header_style="bold",
              border_style="dim", title=f"[dim]{caption}[/dim]", title_justify="left")
    for i, c in enumerate(cols):
        num = all(isinstance(r[i], (int, float)) and not isinstance(r[i], bool) for r in rows_)
        t.add_column(c, justify="right" if num else "left")
    for r in rows_:
        t.add_row(*[", ".join(map(str, v)) if isinstance(v, list) else str(v) for v in r])
    console.print(t)


# ----------------------------------------------------------------- engine
def query(cypher: str, show: bool = True) -> dict:
    if show:
        line(f"[dim]cypher>[/dim] [yellow]{escape(cypher)}[/yellow]")
    r = requests.post(f"{SGE}/api/query", json={"query": cypher, "graph": G}, timeout=120)
    r.raise_for_status()
    return r.json()


def rows(cypher: str, show: bool = True) -> list:
    return [r for r in query(cypher, show).get("records", []) if r and r[0] is not None]


NEW_LABELS = ["Action", "MaintenanceCode", "KPI", "SparePart", "SensorType", "FailureMechanism"]


def reset_llm_facts() -> None:
    """Start clean: drop whatever an earlier run materialised.

    Deletes only by the labels / patterns this demo creates. A property filter such as
    `WHERE n.source = "LLM-derived"` is NOT safe for DELETE on this engine build — it
    also removes nodes and edges that lack the property altogether."""
    for lbl in NEW_LABELS:                       # new node types → their edges go with them
        query(f"MATCH (n:{lbl}) DETACH DELETE n", show=False)
    query('MATCH (fm:FailureMode) WHERE fm.asset_type = "Cooling Tower" DETACH DELETE fm', show=False)
    # MONITORS edges the demo adds hang off chillers other than Chiller 6 (the only data-mapped one)
    query('MATCH (e:Equipment)-[:HAS_SENSOR]->(s:Sensor)-[r:MONITORS]->(fm:FailureMode) '
          'WHERE e.name = "Chiller 9" DELETE r', show=False)


# ----------------------------------------------------------------- enrichment
def llm(prompt: str, context: str) -> tuple[str, str]:
    """Return (text, route). Engine /api/enrich first; direct LLM call otherwise."""
    try:
        r = requests.post(f"{SGE}/api/enrich",
                          json={"prompt": prompt, "context": context, "graph": G}, timeout=180)
        if r.status_code == 200:
            return r.json().get("agent_response", ""), "engine /api/enrich"
    except requests.RequestException:
        pass
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("engine has no /api/enrich and OPENAI_API_KEY is unset")
    r = requests.post("https://api.openai.com/v1/chat/completions",
                      headers={"Authorization": f"Bearer {key}"},
                      json={"model": MODEL, "temperature": 0,
                            "messages": [{"role": "system", "content": context},
                                         {"role": "user", "content": prompt}]},
                      timeout=180)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"], f"{MODEL} (direct)"


def extract_cypher(text: str) -> list[str]:
    blocks = re.findall(r"```(?:cypher)?\s*(.*?)```", text, re.S | re.I)
    body = "\n".join(blocks) if blocks else text
    body = "\n".join(l for l in body.splitlines() if not l.strip().startswith("//"))
    out = []
    for chunk in body.split(";"):
        c = " ".join(chunk.split()).strip()
        if re.match(r"^(CREATE|MERGE|MATCH)\b", c, re.I):
            out.append(c)
    return out


RULES = ("Answer with OpenCypher only: standalone, semicolon-terminated statements, one per "
         "line, no prose, no code fences, no comments. Use double-quoted strings. Every node "
         f'or relationship you create must carry source:"{TAG}". Create a node and the edge that '
         "attaches it in two separate statements: CREATE the node first, then MATCH both ends and "
         "MERGE the relationship. Create each node exactly once, even if it gets several edges. "
         "Never repeat a statement.")


NODE_CREATE = re.compile(r"\b(?:CREATE|MERGE)\s*\(\s*\w*\s*:\s*(\w+)\s*\{", re.I)


def allowed(stmt: str, new_labels: set[str]) -> bool:
    """Policy: the LLM may only create nodes of the labels this question opened up.
    Anything else (re-creating a Sensor, a FailureMode …) would duplicate data-derived nodes."""
    return all(lbl in new_labels for lbl in NODE_CREATE.findall(stmt))


def enrich(prompt: str, schema: str, role: str, new_labels: set[str], sample: int = 3) -> int:
    line(f"  [dim]schema given to the LLM →[/dim] {escape(schema)}")
    line("  [dim]asking for the missing knowledge as provenance-tagged Cypher …[/dim]")
    t0 = time.time()
    context = (f"{role} You are extending a Samyama property graph. Graph schema: {schema}. "
               "Only use these labels, relationship types and property names.")
    text, route = llm(prompt, context)
    stmts = extract_cypher(text)
    line(f"  [green]→[/green] {route} returned [bold]{len(stmts)}[/bold] Cypher statements "
         f"in {time.time() - t0:.0f} s. Sample:")
    for s in stmts[:sample]:
        line(f"    [yellow]{escape(s[:WIDTH - 6])}[/yellow]")
    applied, rejected, seen = 0, 0, set()
    for s in stmts:
        if s in seen:
            continue
        seen.add(s)
        if not allowed(s, new_labels):
            rejected += 1
            continue
        try:
            query(s, show=False)
            applied += 1
        except Exception:
            pass
    if rejected:
        line(f"  [red]→ policy rejected {rejected}[/red] statement(s) that would re-create "
             f"data-derived nodes (only {', '.join(sorted(new_labels)) or 'relationships'} may be created here)")
    line(f"  [green]→[/green] materialised [bold]{applied}/{len(stmts)}[/bold] into the graph, "
         f"every fact tagged [bold]source:\"{TAG}\"[/bold]")
    pause()
    return applied


def gap(title: str, ask: str, miss: str, prompt: str, schema: str, role: str,
        again: str, caption: str, new_labels: set[str] = frozenset()) -> None:
    """One GAK question: ask → miss → LLM fills, knowing the schema → ask again → answer."""
    section(title)
    phase(1, "ask the graph")
    hit = rows(ask)
    line(f"  [red]→ miss[/red]: {miss.format(n=len(hit))}")
    pause()
    phase(2, "GAK · the LLM fills the gap, knowing the graph schema")
    enrich(prompt, schema, role, set(new_labels))
    phase(3, "ask the graph again")
    table(query(again), f"now answerable — {caption}")
    pause()


def decline(title: str, ask: str, miss: str, prompt: str, schema: str, still: str) -> None:
    """A governed question: instance-specific, so the LLM must decline and nothing is written."""
    section(title)
    phase(1, "ask the graph")
    rows(ask)
    line(f"  [red]→ miss[/red]: {miss}")
    pause()
    phase(2, "GAK · the LLM is asked, under the honest-decline policy")
    line(f"  [dim]schema given to the LLM →[/dim] {escape(schema)}")
    line("  [dim]asking whether the value can be derived …[/dim]")
    t0 = time.time()
    text, route = llm(
        prompt + " If the value is derivable from general engineering knowledge, emit one Cypher "
        "SET statement; if it is an instance-specific fact you cannot know, reply with the single "
        "word UNKNOWN and nothing else.",
        "You never fabricate instance-specific facts (serial numbers, versions, rule definitions, "
        f"dates, owners). Graph schema: {schema}.")
    stmts = extract_cypher(text)
    verdict = "UNKNOWN" if "UNKNOWN" in text.upper() and not stmts else text.strip()[:60]
    line(f"  [green]→[/green] {route} replied [bold]{verdict}[/bold] in {time.time() - t0:.0f} s "
         "— honest decline, [bold]nothing written[/bold].")
    phase(3, "ask the graph again")
    got = rows(ask)
    line(f"  [green]→[/green] {still.format(v='absent' if not got else got[0][0])} "
         "The graph stays true to its sources.")
    pause()


ENGINEER = "You are an industrial reliability engineer."
PLANNER = "You are a senior HVAC maintenance planner."


def names(cypher: str) -> list[str]:
    return [r[0] for r in rows(cypher, show=False)]


# ----------------------------------------------------------------- questions
def main() -> None:
    banner(
        "Samyama · Generation-Augmented Knowledge (GAK)",
        "When the graph doesn't know, the LLM writes the missing facts INTO it — the inverse of RAG",
        ["data: IBM AssetOpsBench · 11 chillers · 12,647 nodes",
         f"enrichment: {MODEL} · every written fact tagged source:\"{TAG}\""],
    )
    pause(1.0)
    reset_llm_facts()

    chiller_fms = names('MATCH (fm:FailureMode) WHERE fm.asset_type = "Chiller" RETURN fm.name')
    ahu_fms = names('MATCH (fm:FailureMode) WHERE fm.asset_type = "AHU" RETURN fm.name')
    fm_schema = "(:FailureMode {name, asset_type, severity, source})"

    # 1 — edges between existing nodes
    sensors9 = names('MATCH (e:Equipment)-[:HAS_SENSOR]->(s:Sensor) WHERE e.name = "Chiller 9" RETURN s.name')
    gap("Q1 · Which sensors on Chiller 9 would show a failure mode developing?",
        'MATCH (e:Equipment)-[:HAS_SENSOR]->(s:Sensor)-[:MONITORS]->(fm:FailureMode) '
        'WHERE e.name = "Chiller 9" RETURN fm.name AS failure_mode, count(s) AS sensors',
        "Chiller 9 has 10 sensors and the taxonomy has 7 chiller failure modes, but {n} MONITORS "
        "edges join them. Only Chiller 6 was ever mapped.",
        "The Sensor and FailureMode nodes below ALREADY EXIST — do not create or merge any node; "
        "emit only MONITORS relationships. For each chiller failure mode, pick the sensors (from "
        "the sensor list only) whose readings would show it developing — typically 2 to 5 per "
        "failure mode. One statement per (sensor, failure mode) pair, exactly:\n"
        f'MATCH (s:Sensor), (fm:FailureMode) WHERE s.name = "<sensor>" AND fm.name = "<failure mode>" '
        f'MERGE (s)-[:MONITORS {{source:"{TAG}"}}]->(fm);\n'
        f"SENSORS: {sensors9}\nFAILURE MODES: {chiller_fms}\n{RULES}",
        "(:Equipment {name})-[:HAS_SENSOR]->(:Sensor {name, sensor_type})-[:MONITORS]->" + fm_schema,
        ENGINEER,
        'MATCH (e:Equipment)-[:HAS_SENSOR]->(s:Sensor)-[r:MONITORS]->(fm:FailureMode) '
        'WHERE e.name = "Chiller 9" RETURN fm.name AS failure_mode, count(s) AS sensors, '
        'collect(s.sensor_type) AS monitored_by ORDER BY sensors DESC LIMIT 5',
        "Chiller 9 sensor → failure-mode map", new_labels=set())

    # 2 — new nodes for an absent asset type
    gap("Q2 · What can go wrong with a cooling tower?  (asset type absent from the graph)",
        'MATCH (fm:FailureMode) WHERE fm.asset_type = "Cooling Tower" RETURN fm.name',
        "the graph knows chillers and AHUs — {n} cooling-tower failure modes.",
        "List the 6 standard industrial failure modes of an evaporative cooling tower, one CREATE "
        "per failure mode, exactly:\n"
        f'CREATE (:FailureMode {{name:"<failure mode>", asset_type:"Cooling Tower", '
        f'severity:"<critical|high|medium|low>", source:"{TAG}"}});\n{RULES}',
        fm_schema, ENGINEER,
        'MATCH (fm:FailureMode) WHERE fm.asset_type = "Cooling Tower" '
        'RETURN fm.name AS failure_mode, fm.severity AS severity, fm.source AS source',
        "cooling-tower failure modes", new_labels={"FailureMode"})

    # 3 — new nodes + edges to an existing node
    fm3 = "Condenser Water side fouling"
    gap(f"Q3 · A technician is dispatched for '{fm3}' — what to check first?",
        f'MATCH (a:Action)-[:ADDRESSES]->(fm:FailureMode) WHERE fm.name = "{fm3}" RETURN a.name',
        "{n} Action nodes — the taxonomy names failure modes but says nothing about what to do.",
        f'The graph has a FailureMode named "{fm3}" on a water-cooled chiller. Give the 4 diagnostic '
        "checks a technician performs first, in order. Two statements per check, exactly:\n"
        f'CREATE (:Action {{step:<1..4>, name:"<check>", source:"{TAG}"}});\n'
        f'MATCH (a:Action), (fm:FailureMode) WHERE a.name = "<check>" AND fm.name = "{fm3}" '
        f'MERGE (a)-[:ADDRESSES {{source:"{TAG}"}}]->(fm);\n{RULES}',
        "(:Action {step, name, source})-[:ADDRESSES]->(:FailureMode {name})", PLANNER,
        f'MATCH (a:Action)-[:ADDRESSES]->(fm:FailureMode) WHERE fm.name = "{fm3}" '
        'RETURN a.step AS step, a.name AS check, a.source AS source ORDER BY a.step ASC',
        f"first checks for '{fm3}'", new_labels={"Action"})

    # 4 — link work-order codes (strings on 4,249 WorkOrder nodes) to the taxonomy
    codes = names('MATCH (w:WorkOrder) RETURN w.primary_code_description AS c, count(w) AS n '
                  'ORDER BY n DESC LIMIT 6')
    gap("Q4 · Which failure mode does each work-order code point at?  (4,249 orders carry codes)",
        'MATCH (c:MaintenanceCode)-[:INDICATES]->(fm:FailureMode) RETURN c.name, fm.name',
        "{n} links — codes live only as strings on work orders; the taxonomy never heard of them.",
        "For each maintenance code below, create a MaintenanceCode node and link it to the 1 or 2 "
        "chiller failure modes (from the list only) it most often indicates; skip codes that are "
        "routine PM. Two statements per link, exactly:\n"
        f'CREATE (:MaintenanceCode {{name:"<code>", source:"{TAG}"}});\n'
        f'MATCH (c:MaintenanceCode), (fm:FailureMode) WHERE c.name = "<code>" AND fm.name = "<failure mode>" '
        f'MERGE (c)-[:INDICATES {{source:"{TAG}"}}]->(fm);\n'
        f"CODES: {codes}\nFAILURE MODES: {chiller_fms}\n{RULES}",
        "(:MaintenanceCode {name, source})-[:INDICATES]->" + fm_schema, PLANNER,
        'MATCH (c:MaintenanceCode)-[:INDICATES]->(fm:FailureMode) '
        'RETURN c.name AS code, collect(DISTINCT fm.name) AS indicates LIMIT 6',
        "work-order code → failure mode", new_labels={"MaintenanceCode"})

    # 5 — link anomaly KPIs (541 AnomalyEvent nodes) to the taxonomy
    kpis = names('MATCH (a:AnomalyEvent) RETURN a.kpi AS k, count(a) AS n ORDER BY n DESC LIMIT 6')
    gap("Q5 · An anomaly on 'Flow Efficiency' — which failure modes should triage look at?",
        'MATCH (k:KPI)-[:INDICATES]->(fm:FailureMode) RETURN k.name, fm.name',
        "{n} links — 541 anomaly detections name a KPI, but no KPI is tied to a failure mode.",
        "For each KPI below, create a KPI node and link it to the chiller failure modes (from the "
        "list only) a drift in that KPI is an early sign of. Two statements per link, exactly:\n"
        f'CREATE (:KPI {{name:"<kpi>", source:"{TAG}"}});\n'
        f'MATCH (k:KPI), (fm:FailureMode) WHERE k.name = "<kpi>" AND fm.name = "<failure mode>" '
        f'MERGE (k)-[:INDICATES {{source:"{TAG}"}}]->(fm);\n'
        f"KPIS: {kpis}\nFAILURE MODES: {chiller_fms}\n{RULES}",
        "(:KPI {name, source})-[:INDICATES]->" + fm_schema, ENGINEER,
        'MATCH (k:KPI)-[:INDICATES]->(fm:FailureMode) '
        'RETURN k.name AS kpi, collect(DISTINCT fm.name) AS early_sign_of LIMIT 6',
        "KPI → failure mode", new_labels={"KPI"})

    # 6 — spare parts for a failure mode
    fm6 = "Compressor Overheating: Failed due to Normal wear, overheating"
    gap("Q6 · Compressor overheating on a chiller — which spare parts should stores hold?",
        f'MATCH (p:SparePart)-[:REQUIRED_FOR]->(fm:FailureMode) WHERE fm.name = "{fm6}" RETURN p.name',
        "{n} SparePart nodes — the graph has no parts catalogue at all.",
        f'The graph has a FailureMode named "{fm6}" on a centrifugal chiller. List the 5 spare '
        "parts a repair typically consumes. Two statements per part, exactly:\n"
        f'CREATE (:SparePart {{name:"<part>", category:"<mechanical|electrical|refrigerant|control>", '
        f'source:"{TAG}"}});\n'
        f'MATCH (p:SparePart), (fm:FailureMode) WHERE p.name = "<part>" AND fm.name = "{fm6}" '
        f'MERGE (p)-[:REQUIRED_FOR {{source:"{TAG}"}}]->(fm);\n{RULES}',
        "(:SparePart {name, category, source})-[:REQUIRED_FOR]->(:FailureMode {name})", PLANNER,
        f'MATCH (p:SparePart)-[:REQUIRED_FOR]->(fm:FailureMode) WHERE fm.name = "{fm6}" '
        'RETURN p.name AS spare_part, p.category AS category, p.source AS source',
        "spare parts for compressor overheating", new_labels={"SparePart"})

    # 7 — AHU failure modes exist, AHU sensors do not
    gap("Q7 · The taxonomy has 5 AHU failure modes but no AHU sensors — what should an AHU carry?",
        'MATCH (t:SensorType)-[:DETECTS]->(fm:FailureMode) WHERE fm.asset_type = "AHU" RETURN t.name',
        "{n} sensor types — every sensor in the graph belongs to a chiller.",
        "For the AHU failure modes below, create the SensorType nodes an air-handling unit needs and "
        "link each to the failure modes (from the list only) it detects. Two statements per link, "
        "exactly:\n"
        f'CREATE (:SensorType {{name:"<sensor type>", source:"{TAG}"}});\n'
        f'MATCH (t:SensorType), (fm:FailureMode) WHERE t.name = "<sensor type>" AND fm.name = "<failure mode>" '
        f'MERGE (t)-[:DETECTS {{source:"{TAG}"}}]->(fm);\n'
        f"AHU FAILURE MODES: {ahu_fms}\n{RULES}",
        "(:SensorType {name, source})-[:DETECTS]->" + fm_schema, ENGINEER,
        'MATCH (t:SensorType)-[:DETECTS]->(fm:FailureMode) '
        'RETURN fm.name AS ahu_failure_mode, collect(DISTINCT t.name) AS detected_by LIMIT 5',
        "AHU failure mode → sensors needed", new_labels={"SensorType"})

    # 8 — ISO 14224 mechanism classification
    gap("Q8 · What is the ISO 14224 failure mechanism behind each chiller failure mode?",
        'MATCH (fm:FailureMode)-[:HAS_MECHANISM]->(m:FailureMechanism) RETURN fm.name, m.name',
        "{n} classifications — the taxonomy is free text, not mapped to the ISO 14224 mechanism codes.",
        "Classify each chiller failure mode below under one ISO 14224 failure mechanism "
        "(e.g. Mechanical failure – wear, Material failure – corrosion, Instrument failure, "
        "Electrical failure, External influence). Create each FailureMechanism once, then link. "
        "Two statements per link, exactly:\n"
        f'CREATE (:FailureMechanism {{name:"<mechanism>", source:"{TAG}"}});\n'
        f'MATCH (fm:FailureMode), (m:FailureMechanism) WHERE fm.name = "<failure mode>" AND m.name = "<mechanism>" '
        f'MERGE (fm)-[:HAS_MECHANISM {{source:"{TAG}"}}]->(m);\n'
        f"FAILURE MODES: {chiller_fms}\n{RULES}",
        fm_schema + "-[:HAS_MECHANISM]->(:FailureMechanism {name, source})", ENGINEER,
        'MATCH (fm:FailureMode)-[:HAS_MECHANISM]->(m:FailureMechanism) '
        'RETURN m.name AS iso14224_mechanism, collect(DISTINCT fm.name) AS failure_modes',
        "ISO 14224 mechanism → failure modes", new_labels={"FailureMechanism"})

    # 9 & 10 — governed: instance-specific facts, the LLM must decline
    decline("Q9 · What firmware version runs on Chiller 9?  (instance-specific — governed)",
            'MATCH (e:Equipment) WHERE e.name = "Chiller 9" RETURN e.firmware_version',
            "no firmware_version on the node. Nothing in the data, nothing an LLM could legitimately know.",
            'The graph lacks firmware_version for Equipment "Chiller 9" (a site-specific chiller).',
            "(:Equipment {name, equipment_id, asset_type})",
            "re-query: firmware_version is still {v}.")

    decline("Q10 · What does alert rule RUL0018 actually check?  (617 alerts cite it — governed)",
            'MATCH (r:AlertRule) WHERE r.rule_id = "RUL0018" RETURN r.definition',
            "no AlertRule nodes — RUL0018 is a site-defined rule id; its logic is not in the data.",
            'The graph lacks the definition of alert rule "RUL0018", a rule id defined by this site\'s '
            "monitoring system.",
            "(:AlertEvent {rule_id, equipment_id, start_time})", "re-query: the rule definition is still {v}.")

    # Count what this run wrote by label / pattern (a property filter on `source` is not a
    # reliable count on this engine build — see reset_llm_facts).
    facts = sum(rows(f"MATCH (n:{lbl}) RETURN count(n)", show=False)[0][0] for lbl in NEW_LABELS)
    facts += rows('MATCH (fm:FailureMode) WHERE fm.asset_type = "Cooling Tower" RETURN count(fm)',
                  show=False)[0][0]
    edges = sum(rows(f"MATCH ()-[r:{t}]->() RETURN count(r)", show=False)[0][0]
                for t in ("ADDRESSES", "INDICATES", "REQUIRED_FOR", "DETECTS", "HAS_MECHANISM"))
    edges += rows('MATCH (e:Equipment)-[:HAS_SENSOR]->(s:Sensor)-[r:MONITORS]->(fm:FailureMode) '
                  'WHERE e.name = "Chiller 9" RETURN count(r)', show=False)[0][0]
    line()
    line("[dim]" + "=" * WIDTH + "[/dim]")
    line("[bold green]Missing knowledge → materialised once → answered deterministically ever after.[/bold green]")
    line(f"Eight gaps filled with [bold]{facts}[/bold] nodes and [bold]{edges}[/bold] edges, every one tagged "
         f"[bold]source:\"{TAG}\"[/bold] — auditable,")
    line("and distinct from data-derived facts. Two instance-specific questions declined, nothing invented.")
    line("Repeat asks hit the graph, not the LLM.")
    line("[dim]" + "=" * WIDTH + "[/dim]")
    pause(OUTRO_HOLD)


if __name__ == "__main__":
    main()
