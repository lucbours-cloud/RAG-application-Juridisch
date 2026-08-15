"""
bm25_search.py — Fase 2: de keyword-zoekmachine (BM25).

WAT IS BM25 IN GEWONE TAAL?
Stel je stelt een vraag: "hoe lang mag een bedrijf mijn data bewaren?"
BM25 doorzoekt elk tekst-stukje ("chunk") en telt: welke woorden uit je
vraag staan erin, en hoe vaak? Maar niet elk woord telt even zwaar mee:

  - Een woord dat bijna overal voorkomt (zoals "data" of "personal") is niet
    onderscheidend — als bijna elke chunk het bevat, zegt het weinig over
    welke chunk de beste match is. Zo'n woord telt licht mee.
  - Een zeldzaam woord (zoals "bewaren"/"retention" of "biometric") komt maar
    in een paar chunks voor. Als een chunk dat woord bevat, is dat een sterke
    aanwijzing dat die chunk relevant is. Zo'n woord telt zwaar mee.

Dat "hoe zwaar telt dit woord mee" heet de IDF (Inverse Document Frequency):
hoe zeldzamer het woord in de hele verzameling, hoe hoger het gewicht.

Daarnaast houdt BM25 rekening met hoe vaak het woord in díe ene chunk
voorkomt (Term Frequency) — met een verzadigingseffect: het woord 5x zien
is niet 5x zo sterk een signaal als het 1x zien, want daarna neemt het
extra effect af. En het corrigeert voor de lengte van de chunk: een lange
chunk heeft vanzelf meer kans om toevallig een woord te bevatten, dus die
wordt licht afgestraft ten opzichte van een korte chunk met hetzelfde woord.

We bouwen dit hier zelf na met numpy, precies volgens de standaard BM25-formule
(dezelfde die bijvoorbeeld Elasticsearch gebruikt).
"""

import json
import re
from pathlib import Path

import numpy as np

CHUNKS_FILE = Path(__file__).resolve().parent.parent / "data" / "processed" / "chunks.jsonl"

# BM25-parameters — standaardwaarden die in de praktijk (en in Elasticsearch) goed werken
K1 = 1.5  # hoe snel het "vaker voorkomen"-effect verzadigt
B = 0.75  # hoe zwaar we corrigeren voor de lengte van de chunk


def tokenize(text: str) -> list[str]:
    """Simpele tokenizer: alles lowercase, en knip op woorden (cijfers/letters)."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.tokenized_docs = [tokenize(c["text"]) for c in chunks]
        self.doc_lengths = np.array([len(doc) for doc in self.tokenized_docs])
        self.avg_doc_length = self.doc_lengths.mean()
        self.n_docs = len(chunks)

        # Voor elk woord: in hoeveel chunks komt het (minstens 1x) voor?
        self.doc_freq: dict[str, int] = {}
        for doc in self.tokenized_docs:
            for term in set(doc):
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1

    def _idf(self, term: str) -> float:
        n_containing = self.doc_freq.get(term, 0)
        # standaard BM25 IDF-formule, +1 zodat de score nooit negatief wordt
        return np.log((self.n_docs - n_containing + 0.5) / (n_containing + 0.5) + 1)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_terms = tokenize(query)
        scores = np.zeros(self.n_docs)

        for term in query_terms:
            idf = self._idf(term)
            for i, doc in enumerate(self.tokenized_docs):
                term_freq = doc.count(term)
                if term_freq == 0:
                    continue
                numerator = term_freq * (K1 + 1)
                denominator = term_freq + K1 * (1 - B + B * self.doc_lengths[i] / self.avg_doc_length)
                scores[i] += idf * (numerator / denominator)

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            results.append({**self.chunks[idx], "bm25_score": round(float(scores[idx]), 3)})
        return results


def load_chunks() -> list[dict]:
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    chunks = load_chunks()
    index = BM25Index(chunks)
    print(f"BM25-index gebouwd over {len(chunks)} chunks.\n")

    test_queries = [
        "how long can a company keep my personal data",
        "facial recognition database",
        "fines for violating the AI Act",
    ]

    for query in test_queries:
        print(f"Vraag: {query!r}")
        results = index.search(query, top_k=3)
        for r in results:
            print(f"  [{r['bm25_score']:>6}] {r['chunk_id']} — {r['text'][:100]}...")
        print()


if __name__ == "__main__":
    main()
