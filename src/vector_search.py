"""
vector_search.py — Fase 3: de semantische zoekmachine (vector search).

WAT IS EEN "VECTOR" EN WAAROM HELPT DAT?
BM25 (Fase 2) zoekt op letterlijke woorden. Het probleem: als je vraagt
"hoe lang mag een bedrijf mijn data bewaren?" en het artikel gebruikt het
woord "retention" in plaats van "bewaren", mist BM25 die match compleet.

Een embedding-model lost dit op door tekst om te zetten in een lijst van
getallen (een "vector", hier 384 getallen lang) die de BETEKENIS van de
tekst vastlegt, niet de exacte woorden. Twee teksten met een vergelijkbare
betekenis krijgen vectoren die dicht bij elkaar liggen in deze "betekenis-
ruimte" — ook al gebruiken ze compleet andere woorden.

We gebruiken hier het model "all-MiniLM-L6-v2": een klein, snel, veelgebruikt
model dat specifiek getraind is om zinnen met vergelijkbare betekenis dicht
bij elkaar te plaatsen. Het draait prima op een laptop-CPU, geen zware
videokaart nodig.

HOE VERGELIJKEN WE TWEE VECTOREN?
Met "cosine similarity": we kijken naar de hoek tussen twee vectoren, niet
naar hun exacte lengte. Twee vectoren die (bijna) dezelfde richting op wijzen
krijgen een score dicht bij 1 (heel gelijkend), vectoren die loodrecht op
elkaar staan krijgen een score rond 0 (niks met elkaar te maken), en
tegenovergestelde vectoren krijgen een score richting -1.

WAAROM SLAAN WE DE VECTOREN OP (CACHEN)?
Het omzetten van tekst naar een vector kost even rekentijd. Onze 94 chunks
hoeven we maar één keer om te zetten — daarna bewaren we die vectoren in een
bestand (embeddings.npy) en hergebruiken we ze bij elke volgende zoekopdracht.
Alleen de vraag zelf (kort) zetten we live om.
"""

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.jsonl"
EMBEDDINGS_FILE = BASE_DIR / "data" / "processed" / "embeddings.npy"

MODEL_NAME = "all-MiniLM-L6-v2"


def load_chunks() -> list[dict]:
    with CHUNKS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def cosine_similarity(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """Berekent de cosine similarity tussen 1 vraag-vector en alle document-vectoren."""
    query_norm = query_vec / np.linalg.norm(query_vec)
    doc_norms = doc_vecs / np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    return doc_norms @ query_norm  # dot product = cosine similarity (want beide zijn genormaliseerd)


class VectorIndex:
    def __init__(self, chunks: list[dict], model: SentenceTransformer):
        self.chunks = chunks
        self.model = model
        self.embeddings = self._load_or_build_embeddings()

    def _load_or_build_embeddings(self) -> np.ndarray:
        if EMBEDDINGS_FILE.exists():
            print(f"Bestaande embeddings gevonden, ({EMBEDDINGS_FILE.name}) — hergebruiken.")
            cached = np.load(EMBEDDINGS_FILE)
            if len(cached) == len(self.chunks):
                return cached
            print("Aantal chunks is veranderd sinds de cache gemaakt is, opnieuw berekenen...")

        print(f"Vectoren berekenen voor {len(self.chunks)} chunks met model '{MODEL_NAME}'...")
        texts = [c["text"] for c in self.chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        EMBEDDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        np.save(EMBEDDINGS_FILE, embeddings)
        return embeddings

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        query_vec = self.model.encode(query, convert_to_numpy=True)
        scores = cosine_similarity(query_vec, self.embeddings)

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            results.append({**self.chunks[idx], "vector_score": round(float(scores[idx]), 3)})
        return results


class VectorOnlyPipeline:
    """Het 'productie'-zoekpad: alléén vector search, geen BM25 of reranking.

    Waarom? Fase 7 (de evaluatiepijplijn, zie eval/run_eval.py) heeft objectief
    gemeten dat vector search alleen, voor déze verzameling documenten, zowel
    beter als sneller scoort dan de hybride combinatie of hybride + reranking.
    BM25 en de reranker blijven in dit project staan (zie bm25_search.py,
    hybrid_search.py, reranker.py) als bewijs van wat we uitgeprobeerd en
    gemeten hebben — maar voor het daadwerkelijk beantwoorden van vragen
    gebruiken we de aanpak die de cijfers het beste ondersteunen.
    """

    def __init__(self):
        chunks = load_chunks()
        model = SentenceTransformer(MODEL_NAME)
        self.index = VectorIndex(chunks, model)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        return self.index.search(query, top_k=top_k)


def main():
    chunks = load_chunks()
    print(f"Model laden ('{MODEL_NAME}')... dit duurt de eerste keer wat langer (download).")
    model = SentenceTransformer(MODEL_NAME)
    index = VectorIndex(chunks, model)
    print(f"\nVector-index klaar over {len(chunks)} chunks.\n")

    # Dezelfde 3 testvragen als bij BM25, zodat we goed kunnen vergelijken
    test_queries = [
        "how long can a company keep my personal data",
        "facial recognition database",
        "fines for violating the AI Act",
    ]

    for query in test_queries:
        print(f"Vraag: {query!r}")
        results = index.search(query, top_k=3)
        for r in results:
            print(f"  [{r['vector_score']:>6}] {r['chunk_id']} — {r['text'][:100]}...")
        print()


if __name__ == "__main__":
    main()
