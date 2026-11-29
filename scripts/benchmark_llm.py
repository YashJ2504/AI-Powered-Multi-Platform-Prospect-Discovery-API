"""Measure latency, token usage and accuracy of candidate OpenAI models for both LLM stages.

Usage: python -m scripts.benchmark_llm [--runs 2] [--models gpt-5.4-mini:low gpt-4.1-mini]
Writes samples/llm_benchmark.json. Only OpenAI is measured (the only key available);
other providers in the README are estimated from their documentation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from openai import AsyncOpenAI

from app.config import get_settings
from app.schemas import QueryIntent, RelevanceBatch
from app.services.query_service import SYSTEM_PROMPT as INTENT_PROMPT
from app.services.relevance_service import SYSTEM_PROMPT as RELEVANCE_PROMPT

# Expected parse for the 5 required queries: (target_type, country_code, city keyword)
INTENT_CASES = [
    ("Football lovers in Washington DC in USA", "individual", "us", "washington"),
    ("Digital marketing agency owners in New York USA", "business", "us", "new york"),
    ("Startup founders in London UK", "business", "gb", "london"),
    ("Cricket lovers in Ahmedabad India", "individual", "in", "ahmedabad"),
    ("Restaurant owners in Dubai UAE", "business", "ae", "dubai"),
]

# Hand-labelled relevance set for "Football lovers in Washington DC" (synthetic benchmark fixtures).
REL_TARGET = {"audience": "Football lovers", "interest": "Football", "target_type": "individual",
              "location": {"city": "Washington DC", "state": "District of Columbia", "country": "USA"}}
REL_ITEMS = [
    ("r1", "LinkedIn", "Sam Lee - Analyst | LinkedIn", "Washington DC · Analyst · Lifelong Commanders fan and season ticket holder", True),
    ("r2", "X", "Commanders win in overtime", "Read the full game recap from the Washington Post sports desk", False),
    ("r3", "Instagram", "Post by @dcgridironmom: Game day!", "1,204 likes - dcgridironmom on Oct 5: Sunday football at Northwest Stadium with the kids #HTTC #DC", True),
    ("r4", "Facebook", "Washington Commanders | Facebook", "Official page of the Washington Commanders NFL team", False),
    ("r5", "LinkedIn", "Priya Nair - Nurse | LinkedIn", "Washington DC · Registered nurse at MedStar", False),
    ("r6", "X", "Tom Ruiz (@tomruizdc) / X", "DC United supporter. Soccer, coffee and the Metro. Washington, DC", True),
    ("r7", "Google", "Top 10 sports bars in DC for football fans", "Our guide to the best bars to watch football in Washington DC", False),
    ("r8", "Threads", "Ana Gomez (@anag) • Threads", "Football is life ⚽ | Madrid → Lisbon", False),
    ("r9", "YouTube", "DMV Gridiron Talk", "Weekly podcast by two Washington DC friends who love NFL football and the Commanders", True),
    ("r10", "LinkedIn", "Mark Chen - Football Coach | LinkedIn", "Washington, District of Columbia, United States · Head Coach · Gonzaga College High School football", True),
]


def _is_reasoning(model: str) -> bool:
    return model.startswith(("gpt-5", "gpt-6", "o"))


async def _call(client: AsyncOpenAI, model: str, effort: str | None, system: str, user: str, schema, max_out: int):
    kwargs = dict(model=model, input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                  text_format=schema, max_output_tokens=max_out)
    if effort and _is_reasoning(model):
        kwargs["reasoning"] = {"effort": effort}
    t = time.perf_counter()
    resp = await client.responses.parse(**kwargs)
    ms = int((time.perf_counter() - t) * 1000)
    return resp.output_parsed, ms, resp.usage.input_tokens, resp.usage.output_tokens


async def bench(client: AsyncOpenAI, spec: str, runs: int) -> dict:
    model, _, effort = spec.partition(":")
    effort = effort or None
    intent_ms, intent_in, intent_out, intent_ok = [], [], [], 0
    rel_ms, rel_in, rel_out, rel_correct, rel_total, errors = [], [], [], 0, 0, []
    for _ in range(runs):
        for q, ttype, cc, city in INTENT_CASES:
            try:
                parsed, ms, i, o = await _call(client, model, effort, INTENT_PROMPT, f"Query: {q}", QueryIntent, 2000)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"intent: {type(exc).__name__}: {str(exc)[:120]}")
                continue
            intent_ms.append(ms); intent_in.append(i); intent_out.append(o)
            loc = parsed.location if parsed else None
            if parsed and parsed.target_type == ttype and (loc.country_code or "").lower() == cc \
                    and city in (loc.city or "").lower():
                intent_ok += 1
        user = f"Target: {json.dumps(REL_TARGET)}\nItems:\n" + "\n".join(
            json.dumps({"id": i, "platform": p, "title": t, "text": s}, ensure_ascii=False) for i, p, t, s, _ in REL_ITEMS)
        try:
            parsed, ms, i, o = await _call(client, model, effort, RELEVANCE_PROMPT, user, RelevanceBatch, 2000)
            rel_ms.append(ms); rel_in.append(i); rel_out.append(o)
            by_id = {j.id: j for j in parsed.judgements} if parsed else {}
            for cid, *_rest, label in REL_ITEMS:
                j = by_id.get(cid)
                pred = bool(j and j.entity_type == "individual" and (j.interest_match or j.audience_match) and j.score >= 50)
                rel_correct += pred == label
                rel_total += 1
        except Exception as exc:  # noqa: BLE001
            errors.append(f"relevance: {type(exc).__name__}: {str(exc)[:120]}")

    def p(vals, q):
        return int(statistics.quantiles(vals, n=20)[18]) if len(vals) >= 2 and q == 95 else (int(statistics.median(vals)) if vals else None)

    return {
        "model": model, "reasoning_effort": effort,
        "intent_accuracy": f"{intent_ok}/{len(intent_ms)}",
        "intent_latency_ms_p50": p(intent_ms, 50), "intent_latency_ms_p95": p(intent_ms, 95),
        "intent_tokens_avg": [int(statistics.mean(intent_in)) if intent_in else None,
                              int(statistics.mean(intent_out)) if intent_out else None],
        "relevance_accuracy": f"{rel_correct}/{rel_total}",
        "relevance_latency_ms_p50": p(rel_ms, 50),
        "relevance_tokens_avg_10_items": [int(statistics.mean(rel_in)) if rel_in else None,
                                          int(statistics.mean(rel_out)) if rel_out else None],
        "errors": errors[:3],
    }


async def main(models: list[str], runs: int) -> None:
    s = get_settings()
    client = AsyncOpenAI(api_key=s.openai_api_key, timeout=60, max_retries=1)
    results = []
    for spec in models:
        r = await bench(client, spec, runs)
        print(json.dumps(r))
        results.append(r)
    out = Path(__file__).resolve().parent.parent / "samples" / "llm_benchmark.json"
    out.write_text(json.dumps({"measured_at": time.strftime("%Y-%m-%d %H:%M"), "runs_per_model": runs,
                               "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--models", nargs="+", default=[
        "gpt-5.4-mini:low", "gpt-5.4-mini:none", "gpt-5.4-nano:low", "gpt-5-mini:minimal",
        "gpt-5-nano:minimal", "gpt-4.1-mini", "gpt-4o-mini",
    ])
    args = ap.parse_args()
    asyncio.run(main(args.models, args.runs))
