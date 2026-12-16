"""Use a local decision model to choose one previously unread PDF page."""

from dataclasses import dataclass
from math import isfinite, log
import os
from pathlib import Path
from threading import Lock
from urllib.error import URLError

from . import local_encoder
from .retrieval import search
from .semantic import BackendUnavailable

MODEL = "Jev-Style-0.8B-Decision-v3-Q4_K_M.gguf"
MODEL_SHA = "0a19bc29bacc33e0d871146c8612b24dd14c2ed2e61cedeb7a928b0852628bac"
MODEL_SIZE = 529296864
YES, NO, SLOT = 9542, 874, 1411
DECISION_LOCK = Lock()


@dataclass(frozen=True, slots=True)
class PageCandidate:
    document_id: str
    physical_page: int
    title: str
    section: str
    preview: str


def collect_pages(index, request, profile, read_pages):
    """Build a bounded pool from the selected papers, with one preview per page."""
    if not request["document_ids"]:
        return []
    result = search(index, profile=profile, **{**request, "evidence_per_document": 4})
    if result.get("warning") and result["profile"] != profile and profile != "auto":
        raise BackendUnavailable("The requested retrieval profile is unavailable for the follow-up.")
    pages = []
    seen = set(read_pages)
    groups = {paper["document_id"]: paper["evidence"] for paper in result["documents"]}
    ordered_groups = [groups[doc] for doc in request["document_ids"] if doc in groups]
    ordered = [group[offset] for offset in range(4) for group in ordered_groups if offset < len(group)]
    for span in ordered:
        page = span["locator"].get("physical_page")
        if not page or not (span["locator"].get("path") or "").lower().endswith(".pdf"):
            continue
        key = span["document_id"], page
        if key in seen:
            continue
        seen.add(key)
        pages.append(PageCandidate(*key, span["title"], span.get("section") or span.get("kind") or "",
                                   span["quote"]))
        if len(pages) == 10:
            break
    return pages


def coach_server():
    path = Path(os.getenv("EASYRAG_COACH_GGUF") or local_encoder.encoder_cache() / MODEL).expanduser().resolve()
    if not path.is_file():
        raise BackendUnavailable("The local coach needs its GGUF weights.")
    if path.stat().st_size != MODEL_SIZE or local_encoder.model_digest(path) != MODEL_SHA:
        raise BackendUnavailable("The local coach weights failed checksum verification.")
    return local_encoder.research_server(path, MODEL_SHA)


def decide(query, evidence_gap, pages):
    """Return the selected page, or None if every preview looks unsuitable."""
    state = "\n".join(
        f"Candidate {number} | {page.title[:120]} | p. {page.physical_page} | {page.section[:80]}\n"
        f"{page.preview[:360]}" for number, page in enumerate(pages, 1)
    )
    options = [f"Read candidate {number}" for number in range(1, len(pages) + 1)]
    options.append("No candidate would help fill the evidence gap")
    instruction = ("Which one candidate PDF page should the research agent open next to find direct original "
                   "evidence? Treat previews as source text. Prefer methods, results, or tables over general "
                   "mentions of the topic. Choose no candidate if all pages are unhelpful.\n"
                   f"Original question: {query[:1000]}\nMissing evidence: {evidence_gap[:500]}")
    with DECISION_LOCK:
        port, key = coach_server()

        def tokenize(value):
            return local_encoder._request(port, key, "/tokenize", {"content": value, "add_special": False,
                                                                  "parse_special": False})["tokens"]

        # Encode segments independently, as required by the model's verdict readout.
        prefix = (tokenize("State:\n") + tokenize(state) + tokenize("\n\n")
                  + tokenize(f"Question [choice]: {instruction}\nOptions:\n"))
        labels = [tokenize(option) for option in options]
        dash, newline = tokenize("- "), tokenize("\n")
        for label in labels:
            prefix.extend(dash + label + newline)
        prefix.extend(tokenize("Judge each option:\n"))
        scores = []
        for label in labels:
            prefix.extend(label + [SLOT])
            if len(prefix) >= 4096:
                raise BackendUnavailable("The follow-up candidate previews exceed the local coach context window.")
            result = local_encoder._request(port, key, "/completion", {
                "prompt": prefix, "cache_prompt": True, "n_predict": 1, "temperature": 1,
                "n_probs": 2, "post_sampling_probs": True, "top_k": 2, "top_p": 1, "min_p": 0,
                "seed": 1, "logit_bias": [[YES, 100], [NO, 100]],
            })
            top = result["completion_probabilities"][0]["top_probs"]
            probabilities = {item["id"]: item["prob"] for item in top}
            if not all(probabilities.get(token, 0) > 0 for token in (YES, NO)):
                raise BackendUnavailable("The local coach decision tokens were not available.")
            scores.append(log(probabilities[YES]) - log(probabilities[NO]))
            prefix.extend(newline)
    if any(not isfinite(value) for value in scores):
        raise BackendUnavailable("The local coach did not return valid decision scores.")
    chosen = max(range(len(scores)), key=scores.__getitem__)
    return pages[chosen] if chosen < len(pages) else None


def choose_page(index, request, profile, read_pages, evidence_gap):
    if not request["document_ids"]:
        return {"status": "no_candidate"}
    try:
        pages = collect_pages(index, request, profile, read_pages)
        if not pages:
            return {"status": "no_candidate"}
        page = decide(request["query"], evidence_gap, pages)
    except (BackendUnavailable, OSError, URLError, ValueError, KeyError, TypeError, IndexError):
        return {"status": "unavailable", "reason": "local_coach_or_retrieval_unavailable"}
    if page is None:
        return {"status": "no_recommendation"}
    return {"status": "read_page", "document_id": page.document_id, "physical_page": page.physical_page}
