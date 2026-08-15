"""
reranker.py — Fase 5: de shortlist herbeoordelen met een cross-encoder.

WAT IS HET VERSCHIL MET VECTOR SEARCH (FASE 3)?
Bij vector search (ook wel een "bi-encoder" genoemd) zet het model de vraag
en elke chunk ELK APART om in een vector, en pas daarna vergelijken we die
vectoren met elkaar. Voordeel: supersnel, want je kan de chunk-vectoren van
tevoren berekenen en opslaan (zoals we deden in embeddings.npy). Nadeel: het
model heeft de vraag en de tekst nooit ECHT samen gezien — het vergelijkt
twee losse samenvattingen.

Een cross-encoder werkt anders: die krijgt de vraag én de chunk-tekst
TEGELIJK te lezen, als één geheel, en geeft daar direct een score aan voor
"hoe goed beantwoordt deze tekst deze vraag". Omdat het model vraag en tekst
echt samen kan afwegen (in plaats van los), is dit veel preciezer. De prijs:
dit kan niet vooraf berekend worden — voor elke nieuwe vraag moet het model
opnieuw door elke kandidaat heen, dus het is te traag om op je hele
verzameling los te laten.

DE OPLOSSING: EEN TWEETRAPS-PIPELINE
1. Snel en breed: de hybride zoekmachine (Fase 4) haalt in een fractie van
   een seconde een shortlist van bijvoorbeeld 15 kandidaten uit alle 94 chunks.
2. Traag maar precies: de cross-encoder herbeoordeelt alleen die 15
   kandidaten, en die herordening bepaalt de uiteindelijke top die we
   aan het taalmodel laten zien.

Dit "retrieve-then-rerank"-patroon is precies hoe de meeste production-grade
RAG-systemen in de praktijk zijn opgebouwd.
"""

from sentence_transformers import CrossEncoder

from hybrid_search import HybridIndex

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
SHORTLIST_SIZE = 15  # hoeveel kandidaten de hybride zoekmachine aanlevert vóór het reranken


class Reranker:
    def __init__(self):
        print(f"Cross-encoder laden ('{RERANKER_MODEL}')...")
        self.model = CrossEncoder(RERANKER_MODEL)

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        # Voor elke kandidaat maken we een (vraag, tekst)-paar dat het model
        # in één keer samen leest.
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)

        for candidate, score in zip(candidates, scores):
            candidate["rerank_score"] = round(float(score), 4)

        reranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
        return reranked[:top_k]


class RetrieveAndRerankPipeline:
    """De volledige Fase 1-5 pipeline: hybride zoeken, dan herordenen."""

    def __init__(self):
        self.hybrid_index = HybridIndex()
        self.reranker = Reranker()

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        candidates = self.hybrid_index.search(query, top_k=SHORTLIST_SIZE)
        return self.reranker.rerank(query, candidates, top_k=top_k)


def main():
    pipeline = RetrieveAndRerankPipeline()
    print("\nPipeline klaar (hybride zoeken + reranking).\n")

    test_queries = [
        "how long can a company keep my personal data",
        "facial recognition database",
        "fines for violating the AI Act",
        "do I have to tell people they are talking to a chatbot",
    ]

    for query in test_queries:
        print(f"Vraag: {query!r}")
        for r in pipeline.search(query, top_k=3):
            print(f"  [rerank={r['rerank_score']:>7}] (rrf was {r['rrf_score']}) "
                  f"{r['chunk_id']} — {r['text'][:90]}...")
        print()


if __name__ == "__main__":
    main()
