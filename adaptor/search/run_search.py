# Modified By: Callam
# Project: Lotto Generator
# Purpose: Stage 2 kernel — runs the search layer
# Description:
#   - This is the only file main.py calls for Stage 2.
#   - Owns the brief, retrieve, extract, judge loop.
#   - Rewrites the queries if the shortlist is empty. Cap 3.
#   - Draws through progress.py. Does not print paragraphs.
#   - Returns the shortlist. An empty list is a finished state.
#   - Does not edit a project file. Does not start Stage 3.

import ctypes                          # Windows VT enable
import logging                         # Same stamp format. INFO does not draw.
from typing import Any, Dict, List

from adaptor.search.brief import build_brief
from adaptor.search.extract import Extract
from adaptor.search.judge import Judge
from adaptor.search.progress import Progress
from adaptor.search.retrieve import Retrieve

logging.basicConfig(                   # One log format for this module
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

MAX_ROUNDS = 3                         # Cap. Empty after this is finished.


def _enable_vt() -> None:
    """Turn on virtual-terminal processing. No-op if it fails."""
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:
        pass


def _rewrite(scope: Dict[str, Any], previous: List[str]) -> List[str]:
    """Three new queries. Drop the internal key name. Use a real term."""
    key = str(scope.get("output_key") or "")
    term = key.replace("_features", "").replace("_", " ")
    return [
        f"{term} feature extraction",
        f"{term} information theory",
        f"{term} alternatives",
    ]


def run_search(decision: Dict[str, Any], repo_root: str) -> List[Dict[str, Any]]:
    """
    Run the search layer. Return the shortlist.

    decision is the packet the bridge stored. None means the batch improved.
    An empty list is no_viable. Stage 3 does not start on it.
    """
    _enable_vt()
    drawer = Progress()
    for name in (
        "adaptor.search.retrieve",
        "adaptor.search.extract",
        "adaptor.search.judge",
        "arxiv",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger().setLevel(logging.WARNING)

    state = {lane: "waiting" for lane in ("brief", "papers", "docs", "reading", "judge")}

    scope = build_brief(decision, repo_root)  # Local imprint only
    if scope is None:                  # No packet, stack_review, or file not found
        state["brief"] = "failed"
        drawer.draw("Stage 2 search — no scope", state)
        drawer.finish()
        logging.info("Stage 2: no viable scope")
        return []

    title = f"Stage 2 search — {scope.get('target_file', '').split('\\')[-1]}"
    state["brief"] = "done"
    drawer.draw(title, state)

    retriever = Retrieve()
    extractor = Extract()
    judge = Judge()
    seen = set()                       # URLs already judged
    shortlist: List[Dict[str, Any]] = []
    queries = list(scope.get("queries") or [])

    for round_n in range(1, MAX_ROUNDS + 1):
        state["papers"] = "running"
        state["docs"] = "waiting"
        state["reading"] = "waiting"
        state["judge"] = "waiting"
        drawer.draw(title, state)

        scope["queries"] = queries
        hits = retriever.run(scope)    # OpenAlex, arXiv, Exa
        state["papers"] = "done"
        state["docs"] = "done"
        drawer.draw(title, state)

        fresh = [h for h in hits if str(h.get("url") or "").strip() not in seen]
        for h in fresh:
            seen.add(str(h.get("url")).strip())

        state["reading"] = "running"
        drawer.draw(title, state)
        pages = extractor.run(fresh) if fresh else []  # Jina. Allowlist.
        state["reading"] = "done"
        drawer.draw(title, state)

        state["judge"] = "running"
        drawer.draw(title, state)
        shortlist = judge.run(scope, pages) if pages else []
        state["judge"] = "done" if shortlist else "failed"
        drawer.draw(title, state)

        logging.info(f"Stage 2 round {round_n}: {len(shortlist)} method(s)")
        if shortlist:                  # A fit. Stop.
            break
        if round_n < MAX_ROUNDS:       # Rewrite and search again
            queries = _rewrite(scope, queries)

    drawer.finish()
    logging.info(f"Stage 2: {len(shortlist)} method(s)")
    if shortlist:
        print("Stage 2 result:")
        for row in shortlist:
            print(f"  {row['rank']}. {row['method']}")
            print(f"     source: {row['url']}")
    else:
        print("Stage 2 result: no viable method")
    return shortlist                   # [] is no_viable
