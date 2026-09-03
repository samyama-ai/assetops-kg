"""Narrated terminal demo: IBM AssetOpsBench as a knowledge graph on Samyama.

Runs against a live Samyama Graph engine (SGE_URL, default http://localhost:8080):
loads the full IBM AssetOpsBench dataset (11 chillers, 110 sensors, 4,249 work
orders, 6,256 events, 1,466 alerts, 541 anomalies — 12,647 nodes) into the
`assetops` tenant with etl.ibm_loader, then walks through ten questions a
maintenance team asks of it.

Needs a clone of github.com/IBM/AssetOpsBench at ASSETOPSBENCH_DIR (default
../AssetOpsBench) checked out at the `archive/legacy-tmp` branch — that is where
the CSV exports the loader reads still live. SKIP_LOAD=1 reuses a graph that is
already loaded.

Record with demo/record.sh (tall window so the whole walkthrough stays on one
screen and the GIF can be scrolled; 10 s hold on the last frame before it loops).
"""

from __future__ import annotations

import logging
import os
import time

import requests
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from samyama import SamyamaClient

from etl.ibm_loader import load_ibm_data

WIDTH = int(os.environ.get("COLUMNS", "100"))
console = Console(width=WIDTH, force_terminal=True)
SGE = os.environ.get("SGE_URL", "http://localhost:8080")
G = os.environ.get("SGE_GRAPH", "assetops")
DATA = os.environ.get("ASSETOPSBENCH_DIR", "../AssetOpsBench")
SKIP_LOAD = os.environ.get("SKIP_LOAD", "") == "1"
STEP_PAUSE = float(os.environ.get("STEP_PAUSE", "1.6"))
OUTRO_HOLD = float(os.environ.get("OUTRO_HOLD", "0"))   # live runs: the GIF hold is set in agg


def pause(s: float | None = None) -> None:
    time.sleep(STEP_PAUSE if s is None else s)


def line(text: str = "") -> None:
    console.print(text, highlight=False)


def banner(title: str, subtitle: str, notes: list[str]) -> None:
    line("[dim]" + "=" * WIDTH + "[/dim]")
    line(f"[bold]{title}[/bold]".center(WIDTH + 13))
    line()
    line(f"[bold cyan]{subtitle}[/bold cyan]".center(WIDTH + 25))
    for n in notes:
        line(f"[dim]{n}[/dim]".center(WIDTH + 11))
    line("[dim]" + "=" * WIDTH + "[/dim]")


def section(title: str) -> None:
    line()
    line("[dim]" + "-" * WIDTH + "[/dim]")
    line(f"[bold cyan]{title.upper()}[/bold cyan]")
    line("[dim]" + "-" * WIDTH + "[/dim]")
    line()


def cypher(q: str) -> dict:
    line(f"[dim]cypher>[/dim] [yellow]{escape(q)}[/yellow]")
    r = requests.post(f"{SGE}/api/query", json={"query": q, "graph": G}, timeout=120)
    r.raise_for_status()
    return r.json()


def show(res: dict, caption: str) -> None:
    cols, rows = res.get("columns") or [], res.get("records") or []
    if not rows:
        line("  [red]→ no rows[/red]")
        return
    if len(rows) == 1 and len(rows[0]) == 1:
        line(f"  [green]→[/green] {caption}: [bold]{rows[0][0]}[/bold]")
        return
    line()
    t = Table(box=box.MINIMAL_DOUBLE_HEAD, show_lines=False, pad_edge=False,
              header_style="bold", border_style="dim", title=f"[dim]{caption}[/dim]",
              title_justify="left")
    for i, c in enumerate(cols):
        t.add_column(c, justify="right" if _numeric(rows, i) else "left")
    for r in rows:
        t.add_row(*[_fmt(v) for v in r])
    console.print(t)


def _numeric(rows, i) -> bool:
    return all(isinstance(r[i], (int, float)) and not isinstance(r[i], bool) for r in rows)


def _fmt(v) -> str:
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.0f}"
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    return str(v)


def ask(title: str, q: str, caption: str, note: str | None = None) -> None:
    section(title)
    if note:
        line(f"[dim]{note}[/dim]")
        pause(0.8)
    show(cypher(q), caption)
    pause()


def main() -> None:
    banner(
        "Samyama · AssetOps Knowledge Graph",
        "Failure modes · sensors · work orders · alerts — asked of the graph",
        ["data: IBM AssetOpsBench · 11 chillers · 12,647 nodes · 12,662 edges"],
    )
    pause(1.0)

    section("1 · Load IBM AssetOpsBench into Samyama")
    client = SamyamaClient.connect(SGE)
    requests.post(f"{SGE}/api/tenants", json={"id": G, "name": "AssetOps KG"}, timeout=10)
    if not SKIP_LOAD:
        line("[dim]etl.ibm_loader: site → chillers → sensors → failure modes → work orders, "
             "alerts, anomalies, events …[/dim]")
        logging.disable(logging.WARNING)
        client.query("MATCH (n) DETACH DELETE n", G)
        t0 = time.time()
        load_ibm_data(client, DATA, G)
        line(f"  [green]→[/green] loaded in {time.time() - t0:.0f} s")
    nodes = client.query("MATCH (n) RETURN count(n)", G).records[0][0]
    edges = client.query("MATCH ()-[r]->() RETURN count(r)", G).records[0][0]
    line(f"  [green]→[/green] graph: [bold]{nodes:,}[/bold] nodes · [bold]{edges:,}[/bold] edges")
    show(cypher(
        "MATCH (s:Site)-[:CONTAINS_LOCATION]->(l:Location)-[:CONTAINS_EQUIPMENT]->(e:Equipment) "
        "RETURN s.name AS site, l.name AS location, count(e) AS chillers"), "fleet")
    pause()

    ask("2 · What does one chiller report?  (sensors on Chiller 6)",
        "MATCH (e:Equipment)-[:HAS_SENSOR]->(s:Sensor) WHERE e.name = \"Chiller 6\" "
        "RETURN s.name AS sensor, s.sensor_type AS type LIMIT 10",
        "sensors on Chiller 6")

    ask("3 · What can go wrong?  (failure-mode taxonomy, FMSR)",
        "MATCH (fm:FailureMode) RETURN fm.asset_type AS asset_type, fm.name AS failure_mode, "
        "fm.severity AS severity LIMIT 7",
        "failure modes on record")

    ask("4 · Which sensors would show a failure mode developing?",
        "MATCH (s:Sensor)-[:MONITORS]->(fm:FailureMode) "
        "RETURN fm.name AS failure_mode, count(s) AS sensors, collect(s.sensor_type) AS monitored_by "
        "ORDER BY sensors DESC LIMIT 5",
        "sensor → failure-mode coverage")

    ask("5 · Which chillers have that sensor → failure-mode map at all?",
        "MATCH (e:Equipment)-[:HAS_SENSOR]->(s:Sensor)-[:MONITORS]->(fm:FailureMode) "
        "RETURN e.name AS asset, count(DISTINCT s) AS sensors_mapped, "
        "count(DISTINCT fm) AS failure_modes_covered",
        "chillers with a monitoring map",
        note="one of eleven — the taxonomy gap the GAK demo fills for the other ten")

    ask("6 · Where does maintenance effort go?  (4,249 work orders)",
        "MATCH (w)-[:FOR_EQUIPMENT]->(e:Equipment) WHERE \"WorkOrder\" IN labels(w) "
        "RETURN e.name AS asset, count(w) AS work_orders ORDER BY work_orders DESC LIMIT 5",
        "work orders per chiller")

    ask("7 · What kind of work is it?  (failure codes)",
        "MATCH (w:WorkOrder) RETURN w.primary_code_description AS failure_code, "
        "count(w) AS work_orders ORDER BY work_orders DESC LIMIT 5",
        "most frequent work-order codes")

    ask("8 · Triage: which chillers carry the priority-1 backlog?",
        "MATCH (w)-[:FOR_EQUIPMENT]->(e:Equipment) "
        "WHERE \"WorkOrder\" IN labels(w) AND w.work_priority = \"1\" "
        "RETURN e.name AS asset, count(w) AS priority_1_orders ORDER BY priority_1_orders DESC LIMIT 5",
        "priority-1 work orders per chiller")

    ask("9 · Which chillers trip the most alert rules?  (1,466 alerts)",
        "MATCH (a)-[:FOR_EQUIPMENT]->(e:Equipment) WHERE \"AlertEvent\" IN labels(a) "
        "RETURN e.name AS asset, count(a) AS alerts, count(DISTINCT a.rule_id) AS rules "
        "ORDER BY alerts DESC LIMIT 5",
        "alerts per chiller")

    ask("10 · Which KPIs are drifting?  (541 anomaly detections)",
        "MATCH (a)-[:FOR_EQUIPMENT]->(e:Equipment) WHERE \"AnomalyEvent\" IN labels(a) "
        "RETURN e.name AS asset, a.kpi AS kpi, count(a) AS anomalies ORDER BY anomalies DESC LIMIT 5",
        "anomalies by chiller and KPI")

    line()
    line("[dim]" + "=" * WIDTH + "[/dim]")
    line("[bold green]Taxonomy, coverage, effort, triage, alerts, drift — "
         "ten Cypher queries, zero LLM tokens.[/bold green]")
    line("Same harness, same model (gpt-4o), same grader: swapping flat docs for this graph")
    line("lifts AssetOpsBench pass rate [bold]66.3% → 84.2% (+17.9pp)[/bold]. The win is the data model.")
    line("[dim]" + "=" * WIDTH + "[/dim]")
    pause(OUTRO_HOLD)


if __name__ == "__main__":
    main()
