"""Run the required practical-test queries live and save JSON responses + run logs to samples/.

Usage: python -m scripts.run_test_queries [--only N]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
from pathlib import Path

import httpx

from app.config import get_settings
from app.logging_config import configure_logging
from app.services.prospect_service import ProspectService

QUERIES = [
    "Football lovers in Washington DC in USA",
    "Digital marketing agency owners in New York USA",
    "Startup founders in London UK",
    "Cricket lovers in Ahmedabad India",
    "Restaurant owners in Dubai UAE",
]
OUT = Path(__file__).resolve().parent.parent / "samples"


def slug(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", q.lower()).strip("-")


async def main(only: int | None) -> None:
    OUT.mkdir(exist_ok=True)
    settings = get_settings()
    summary = []
    async with httpx.AsyncClient(timeout=15) as client:
        service = ProspectService(settings, client)
        for i, q in enumerate(QUERIES, 1):
            if only and i != only:
                continue
            handler = logging.FileHandler(OUT / f"{slug(q)}.log", mode="w", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            logging.getLogger().addHandler(handler)
            try:
                run: dict = {}
                resp = await service.discover(q, run_info=run)
            finally:
                logging.getLogger().removeHandler(handler)
                handler.close()
            data = resp.model_dump(exclude_none=True)
            (OUT / f"{slug(q)}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

            links = sum(len(p["social_link"]) for p in data["prospects"])
            multi = sum(1 for p in data["prospects"] if len({s["platform"] for s in p["social_link"]}) > 1)
            row = {
                "query": q, "prospects": data["total_prospects"], "links": links, "multi_platform_prospects": multi,
                "candidates": run["candidates"], "prefiltered": run["prefiltered"], "relevant": run["relevant"],
                "total_ms": run["total_ms"], "stage_ms": run["timings"],
                "llm_input_tokens": run["usage"].input_tokens, "llm_output_tokens": run["usage"].output_tokens,
                "platforms": {r.platform: f"{r.status}:{len(r.candidates)}" for r in run["platforms"]},
            }
            summary.append(row)
            print(json.dumps(row, ensure_ascii=False))
    path = OUT / "summary.json"
    if only and path.exists():  # replace just the re-run query's row
        existing = json.loads(path.read_text(encoding="utf-8"))
        by_query = {r["query"]: r for r in existing}
        by_query.update({r["query"]: r for r in summary})
        summary = [by_query[q] for q in QUERIES if q in by_query]
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, default=None)
    args = ap.parse_args()
    configure_logging(get_settings().log_level)
    asyncio.run(main(args.only))
