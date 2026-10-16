from sentence_transformers import SentenceTransformer, util
import torch
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List
import pickle
import os

from load_all_text_concept import load_ontology


# ─────────────────────────────────────────────
# 1. Data Classes
# ─────────────────────────────────────────────

@dataclass
class SearchResult:
    uri:        str
    name:       str
    label:      str
    score:      float                          # best chunk score for this concept
    matched_text: str = ""                     # the chunk that matched
    definition: str = ""
    synonyms:   List[str] = field(default_factory=list)


class ConceptIndex:
    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        print(f"Loading model: {model_name}")
        self.model        = SentenceTransformer(model_name)
        self.concepts     = {}        # uri -> ConceptInfo
        self.chunk_texts  = []        # flat list of all text chunks
        self.chunk_to_uri = []        # parallel: which uri each chunk belongs to
        self.embeddings   = None      # torch.Tensor [total_chunks, D]

    # ─────────────────────────────────────────
    # 2. Build Index — one vector per chunk
    # ─────────────────────────────────────────

    def build(self, concepts: dict, batch_size: int = 64, show_progress: bool = True):
        """
        Embed each text in all_text() independently.
        Store a flat list of chunk embeddings + a mapping chunk → uri.
        """
        self.concepts     = concepts
        self.chunk_texts  = []
        self.chunk_to_uri = []

        # ── Flatten all chunks across all concepts ──
        for uri, concept in concepts.items():
            texts = concept.all_text()      # List[str]
            if not texts:
                texts = [concept.name]      # fallback
            for text in texts:
                if text.strip():
                    self.chunk_texts.append(text)
                    self.chunk_to_uri.append(uri)

        print(f"Embedding {len(self.chunk_texts)} chunks "
              f"from {len(concepts)} concepts ...")

        # ── Embed all chunks in one batched pass ──
        self.embeddings = self.model.encode(
            self.chunk_texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_tensor=True,
            normalize_embeddings=True,      # L2 norm → dot = cosine
        )                                   # [total_chunks, D]

        print(f"Index built. "
              f"Chunks: {self.embeddings.shape[0]}, "
              f"Dim: {self.embeddings.shape[1]}")

    # ─────────────────────────────────────────
    # 3. Save / Load
    # ─────────────────────────────────────────

    def save(self, path: str):
        data = {
            "concepts":     self.concepts,
            "chunk_texts":  self.chunk_texts,
            "chunk_to_uri": self.chunk_to_uri,
            "embeddings":   self.embeddings.cpu(),
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"Index saved → {path}")

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.concepts     = data["concepts"]
        self.chunk_texts  = data["chunk_texts"]
        self.chunk_to_uri = data["chunk_to_uri"]
        self.embeddings   = data["embeddings"]
        print(f"Index loaded ← {path}  "
              f"({len(self.concepts)} concepts, "
              f"{len(self.chunk_texts)} chunks)")

    # ─────────────────────────────────────────
    # 4. Core Search — chunk → concept mapping
    # ─────────────────────────────────────────

    def search(
        self,
        query:        str,
        top_k:        int   = 5,
        threshold:    float = 0.0,
        aggregation:  str   = "max",    # "max" | "mean"
    ) -> List[SearchResult]:
        """
        Search across all chunks, then aggregate scores per concept.

        aggregation:
            "max"  — concept score = best matching chunk  (recommended)
            "mean" — concept score = average of all its chunks
        """
        if self.embeddings is None:
            raise RuntimeError("Index is empty. Call build() or load() first.")

        # ── Embed query ──────────────────────────────
        query_emb = self.model.encode(
            query,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )                                              # [D]

        # ── Score all chunks ─────────────────────────
        chunk_scores = util.dot_score(
            query_emb, self.embeddings
        )[0]                                           # [total_chunks]

        # ── Aggregate scores per concept ─────────────
        uri_scores  = {}    # uri -> best/mean score
        uri_matched = {}    # uri -> best matching chunk text

        for chunk_idx, (score, uri) in enumerate(
            zip(chunk_scores.tolist(), self.chunk_to_uri)
        ):
            if score < threshold:
                continue

            if aggregation == "max":
                if uri not in uri_scores or score > uri_scores[uri]:
                    uri_scores[uri]  = score
                    uri_matched[uri] = self.chunk_texts[chunk_idx]

            elif aggregation == "mean":
                if uri not in uri_scores:
                    uri_scores[uri]  = []
                    uri_matched[uri] = self.chunk_texts[chunk_idx]  # keep best chunk
                uri_scores[uri].append(score)
                # track which chunk was the best match
                if score > chunk_scores[chunk_idx - 1]:
                    uri_matched[uri] = self.chunk_texts[chunk_idx]

        # Finalise mean aggregation
        if aggregation == "mean":
            uri_scores = {
                uri: sum(scores) / len(scores)
                for uri, scores in uri_scores.items()
            }

        # ── Sort and return top-k concepts ───────────
        ranked = sorted(uri_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for uri, score in ranked:
            concept = self.concepts[uri]
            results.append(SearchResult(
                uri          = uri,
                name         = concept.name,
                label        = concept.labels[0] if concept.labels else concept.name,
                score        = round(score, 4),
                matched_text = uri_matched.get(uri, ""),
                definition   = concept.definitions[0] if concept.definitions else "",
                synonyms     = (
                    concept.exact_synonyms +
                    concept.broad_synonyms +
                    concept.has_synonyms
                )[:5],
            ))
        return results

    # ─────────────────────────────────────────
    # 5. Batch Search
    # ─────────────────────────────────────────

    def search_batch(
        self,
        queries:      List[str],
        top_k:        int   = 5,
        threshold:    float = 0.0,
        aggregation:  str   = "max",
    ) -> dict[str, List[SearchResult]]:
        """Batch version — one forward pass for all queries."""

        query_embs = self.model.encode(
            queries,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=len(queries) > 20,
        )                                              # [Q, D]

        all_chunk_scores = util.dot_score(
            query_embs, self.embeddings
        )                                              # [Q, total_chunks]

        results = {}
        for q_idx, query in enumerate(queries):
            chunk_scores = all_chunk_scores[q_idx]    # [total_chunks]

            uri_scores  = {}
            uri_matched = {}

            for chunk_idx, (score, uri) in enumerate(
                zip(chunk_scores.tolist(), self.chunk_to_uri)
            ):
                if score < threshold:
                    continue

                if aggregation == "max":
                    if uri not in uri_scores or score > uri_scores[uri]:
                        uri_scores[uri]  = score
                        uri_matched[uri] = self.chunk_texts[chunk_idx]

                elif aggregation == "mean":
                    if uri not in uri_scores:
                        uri_scores[uri]  = []
                        uri_matched[uri] = self.chunk_texts[chunk_idx]
                    uri_scores[uri].append(score)
                    if score > max(uri_scores[uri], default=0):
                        uri_matched[uri] = self.chunk_texts[chunk_idx]

            if aggregation == "mean":
                uri_scores = {
                    uri: sum(s) / len(s)
                    for uri, s in uri_scores.items()
                }

            ranked = sorted(
                uri_scores.items(), key=lambda x: x[1], reverse=True
            )[:top_k]

            matches = []
            for uri, score in ranked:
                concept = self.concepts[uri]
                matches.append(SearchResult(
                    uri          = uri,
                    name         = concept.name,
                    label        = concept.labels[0] if concept.labels else concept.name,
                    score        = round(score, 4),
                    matched_text = uri_matched.get(uri, ""),
                    definition   = concept.definitions[0] if concept.definitions else "",
                    synonyms     = (
                        concept.exact_synonyms +
                        concept.broad_synonyms +
                        concept.has_synonyms
                    )[:5],
                ))
            results[query] = matches

        return results

    # ─────────────────────────────────────────
    # 6. Pretty Print
    # ─────────────────────────────────────────

    def print_results(self, query: str, results: List[SearchResult]):
        print(f"\n{'═'*60}")
        print(f"  Query : {query}")
        print(f"{'═'*60}")
        if not results:
            print("  No results found.")
            return
        for i, r in enumerate(results, 1):
            print(f"\n  #{i}  [{r.score:.4f}]  {r.label}  ({r.name})")
            print(f"       URI     : {r.uri}")
            print(f"       Matched : {r.matched_text[:80]}"
                  f"{'...' if len(r.matched_text) > 80 else ''}")
            if r.definition:
                print(f"       Def     : {r.definition[:100]}"
                      f"{'...' if len(r.definition) > 100 else ''}")
            if r.synonyms:
                print(f"       Syn     : {', '.join(r.synonyms[:3])}")
        print()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    INDEX_PATH = "ontology_index.pkl"

    concepts = load_ontology("data/foodon.owl")

    index = ConceptIndex(model_name="sentence-transformers/sentence-t5-xxl")


    index.load(INDEX_PATH)

    # index.build(concepts)
    # index.save(INDEX_PATH)

    # Single query
    label = "strobile"
    results = index.search(label, top_k=5, threshold=0.3, aggregation="max")
    index.print_results(label, results)

    # Batch query
    # queries = ["scone", "butchery process", "pepo fruit"]
    # batch_results = index.search_batch(queries, top_k=3, threshold=0.3, aggregation="max")
    # for query, results in batch_results.items():
    #     index.print_results(query, results)