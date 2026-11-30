"""Paper-scoped data access for QASPER, backing the Agent loop's search/read
tools (see project1's "Tool Requirements and Action Format v0.1" spec) and
paper/question lookup for baseline testing and training.

Retrieval is deliberately scoped to one paper at a time (not the whole
corpus): the spec restricts the agent to searching within the paper it was
given, so a fresh small BM25 index is built per paper on first use and
cached, rather than reusing backend.retrieval.Corpus's single global index.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from backend.retrieval import tokenize

SEARCH_LIMIT = 3
MAX_PASSAGE_WORDS = 150


class QasperCorpus:
    def __init__(self, directory: Path, search_limit: int = SEARCH_LIMIT):
        self.papers: dict[str, dict] = {}
        self.questions: dict[str, dict] = {}
        self._paper_index: dict[str, tuple] = {}
        self._catalog_index: tuple | None = None
        self.search_limit = search_limit

        for line in (directory / "papers.jsonl").read_text().splitlines():
            if line.strip():
                paper = json.loads(line)
                self.papers[paper["paper_id"]] = paper
        for line in (directory / "questions.jsonl").read_text().splitlines():
            if line.strip():
                question = json.loads(line)
                self.questions[question["question_id"]] = question

    def _index_for(self, paper_id: str):
        if paper_id not in self._paper_index:
            paragraphs = self.papers[paper_id]["paragraphs"]
            tokenized = [tokenize(p["text"]) for p in paragraphs]
            bm25 = BM25Okapi(tokenized) if paragraphs else None
            self._paper_index[paper_id] = (bm25, paragraphs, tokenized)
        return self._paper_index[paper_id]

    def search(self, paper_id: str, query: str, limit: int | None = None) -> str:
        """The <search> tool: up to `limit` passages from this paper only,
        each truncated to ~MAX_PASSAGE_WORDS words, formatted for the
        <information> block as "[para_id] (section) text". `limit` defaults
        to this instance's `search_limit` (itself defaulting to the module
        constant) rather than always to the module constant, so a corpus
        built with a non-default `search_limit` (see R5's top-k ablation)
        is honored by callers like agent_loop.py that don't pass `limit`
        explicitly on every call."""
        if limit is None:
            limit = self.search_limit
        if paper_id not in self.papers:
            return f"[error] {paper_id} not found"
        bm25, paragraphs, tokenized = self._index_for(paper_id)
        tokens = tokenize(query)
        if bm25 is None or not tokens:
            return "[no matching passages found]"
        scores = bm25.get_scores(tokens)
        # A single paper is a tiny BM25 corpus (tens of paragraphs), where IDF
        # can collapse to zero for every term (see backend.retrieval.Corpus for
        # the same issue at corpus scale). A lexical overlap bonus keeps an
        # exact term match searchable even when BM25 alone scores everything 0.
        query_tokens = set(tokens)
        scores = [
            score + 0.5 * len(query_tokens & set(para_tokens))
            for score, para_tokens in zip(scores, tokenized)
        ]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        lines = []
        for i in ranked[:limit]:
            if scores[i] <= 0:
                break
            lines.append(self._format_passage(paragraphs[i]))
        return "\n".join(lines) if lines else "[no matching passages found]"

    def read(self, paper_id: str, para_id: str) -> str:
        """The <read> tool: full text of one paragraph.

        para_id is matched exactly first; real traffic shows the model
        sometimes wraps the id in noise it was never asked to add (e.g.
        "para_id:p_19", "[p_19]", "para_3" instead of "p_19" -- all observed
        in a 2026-11-29 user-simulation pass, see
        docs/USER_SIMULATION_FINDINGS.md). The actual para_id is always just
        a number, so falling back to the first digit run recovers all of
        these without weakening the exact-match case.
        """
        paper = self.papers.get(paper_id)
        if paper is None:
            return f"[error] {paper_id} not found"
        for p in paper["paragraphs"]:
            if p["para_id"] == para_id:
                return self._format_passage(p, truncate=False)
        match = re.search(r"\d+", para_id)
        if match:
            normalized = f"p_{match.group()}"
            for p in paper["paragraphs"]:
                if p["para_id"] == normalized:
                    return self._format_passage(p, truncate=False)
        return f"[error] {para_id} not found"

    def find_paper(self, query: str) -> str | None:
        """Coarse cross-paper lookup: which loaded paper is this query most
        likely about? Used only to pick a paper_id for the web demo's "ask
        anything" box before scoping the real search()/read() tools to it --
        NOT part of the agent's own action space, which stays single-paper
        per project1's spec (see qasper_corpus module docstring). Ranks on
        title + abstract only (cheap: this is a handful of sentences per
        paper, not full text), so it stays fast even over the full corpus."""
        if self._catalog_index is None:
            paper_ids = list(self.papers.keys())
            tokenized = [tokenize(self.papers[pid]["title"] + " " + self.papers[pid]["abstract"]) for pid in paper_ids]
            bm25 = BM25Okapi(tokenized) if paper_ids else None
            self._catalog_index = (paper_ids, bm25, tokenized)
        paper_ids, bm25, tokenized = self._catalog_index
        tokens = tokenize(query)
        if bm25 is None or not tokens:
            return None
        # rank_bm25's get_scores sums one contribution per *occurrence* in the
        # query list, not per unique term (confirmed by reading its source) --
        # passing the raw token list lets a long, repetitive query (e.g. a
        # paragraph of filler text pasted after a correctly-named paper title,
        # or a repeated reminder phrase) drown out the real title/abstract
        # signal purely by repeating common words hundreds of times. Dedup
        # first so a query's score depends on *which* terms it contains, not
        # how many times each one happens to repeat. Confirmed to fix the two
        # misrouted long-input probes in docs/USER_SIMULATION_FINDINGS.md
        # (input_edge-01, input_edge-09) without changing any of the 500
        # single-occurrence-query offline routing-accuracy probes.
        query_tokens = set(tokens)
        scores = bm25.get_scores(list(query_tokens))
        scores = [
            score + 0.5 * len(query_tokens & set(para_tokens))
            for score, para_tokens in zip(scores, tokenized)
        ]
        best = max(range(len(scores)), key=lambda i: scores[i])
        return paper_ids[best] if scores[best] > 0 else None

    def questions_for_split(self, split: str) -> list[dict]:
        """All questions whose paper belongs to `split` ('train'/'validation'/'test')."""
        return [q for q in self.questions.values() if self.papers[q["paper_id"]]["split"] == split]

    @staticmethod
    def _format_passage(paragraph: dict, truncate: bool = True) -> str:
        text = paragraph["text"]
        if truncate:
            words = text.split()
            if len(words) > MAX_PASSAGE_WORDS:
                text = " ".join(words[:MAX_PASSAGE_WORDS]) + " …"
        return f"[{paragraph['para_id']}] ({paragraph['section']}) {text}"
