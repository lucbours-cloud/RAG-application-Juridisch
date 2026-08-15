"""
hybrid_search.py — Fase 4: BM25 en vector search combineren (hybride retrieval).

WAAROM COMBINEREN WE TWEE ZOEKMETHODES?
BM25 (Fase 2) is sterk bij letterlijke woorden en exacte termen ("Article 6",
"biometric categorisation"), maar snapt geen betekenis. Vector search (Fase 3)
snapt betekenis, maar kan soms minder scherp zijn bij exacte, zeldzame termen
(het model "vervaagt" alles een beetje naar algemene betekenis). Door beide
te gebruiken en de resultaten te combineren, vang je de sterke kant van de
één op de zwakke kant van de ander.

HOE COMBINEER JE TWEE RANGLIJSTEN TOT ÉÉN?
Je zou kunnen denken: tel gewoon de BM25-score en de vector-score bij elkaar
op. Het probleem: die scores zijn niet vergelijkbaar. BM25 geeft bijvoorbeeld
scores tussen 0 en 15, vector search geeft scores tussen -1 en 1. Die zomaar
optellen zou willekeurig zijn welke van de twee de overhand krijgt.

De oplossing heet Reciprocal Rank Fusion (RRF), en die kijkt niet naar de
scores zelf, maar naar de POSITIE (rank) in elk lijstje:
  - Sta je op plek 1 in een lijstje? Dat levert veel punten op.
  - Sta je op plek 20? Dat levert bijna niks op.
  - De formule is: punten = 1 / (k + rank), met een constante k (meestal 60)
    die voorkomt dat plek 1 exponentieel veel zwaarder telt dan plek 2.
We tellen de punten die een chunk uit de BM25-lijst krijgt op bij de punten
die diezelfde chunk uit de vector-lijst krijgt. Een chunk die in BEIDE
lijstjes hoog stond, wint dus overtuigend. Een chunk die maar door één van de
twee methodes gevonden werd, telt nog mee — maar minder zwaar.

Dit is dezelfde techniek die je terugziet in productie-zoeksystemen bij
grote techbedrijven, en de reden dat "hybrid search" zo'n gangbaar patroon is.
"""

from pathlib import Path

from sentence_transformers import SentenceTransformer

from bm25_search import BM25Index, load_chunks
from vector_search import VectorIndex, MODEL_NAME

RRF_K = 60  # standaardwaarde uit de RRF-paper, dempt het effect van plek 1 t.o.v. plek 2
CANDIDATE_POOL = 20  # hoeveel resultaten we per methode ophalen vóór het combineren


def reciprocal_rank_fusion(ranked_lists: list[list[dict]], id_field: str = "chunk_id") -> list[dict]:
    """Combineert meerdere geordende resultatenlijsten tot één ranglijst via RRF."""
    rrf_scores: dict[str, float] = {}
    chunk_lookup: dict[str, dict] = {}

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, start=1):
            chunk_id = item[id_field]
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            chunk_lookup[chunk_id] = item

    sorted_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)
    return [{**chunk_lookup[cid], "rrf_score": round(rrf_scores[cid], 5)} for cid in sorted_ids]


class HybridIndex:
    def __init__(self):
        chunks = load_chunks()
        print(f"BM25-index bouwen over {len(chunks)} chunks...")
        self.bm25_index = BM25Index(chunks)

        print(f"Embedding-model laden ('{MODEL_NAME}')...")
        model = SentenceTransformer(MODEL_NAME)
        self.vector_index = VectorIndex(chunks, model)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        bm25_results = self.bm25_index.search(query, top_k=CANDIDATE_POOL)
        vector_results = self.vector_index.search(query, top_k=CANDIDATE_POOL)
        fused = reciprocal_rank_fusion([bm25_results, vector_results])
        return fused[:top_k]


def main():
    index = HybridIndex()
    print("\nHybride index klaar.\n")

    test_queries = [
        "how long can a company keep my personal data",
        "facial recognition database",
        "fines for violating the AI Act",
        "do I have to tell people they are talking to a chatbot",
    ]

    for query in test_queries:
        print(f"Vraag: {query!r}")
        for r in index.search(query, top_k=3):
            print(f"  [rrf={r['rrf_score']}] {r['chunk_id']} — {r['text'][:100]}...")
        print()


if __name__ == "__main__":
    main()
