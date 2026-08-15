"""
run_eval.py — Fase 7: het "proefwerk" automatisch afnemen en nakijken.

WAT DOET DIT SCRIPT?
We laden golden_set.jsonl: 22 vragen waarvan we zelf al hebben opgeschreven
in welk artikel het juiste antwoord staat. Voor elke vraag laten we vier
verschillende zoekmethodes hun beste gok doen (BM25 alleen, vector search
alleen, de hybride combinatie, en hybride + reranking), en we vergelijken
zelf, met code, of het juiste artikel erbij zat.

WELKE METRICS GEBRUIKEN WE, EN WAT BETEKENEN ZE?

  Hit@1: staat het juiste artikel op plek 1? (percentage vragen waarbij dat zo is)
         Dit is de strengste meetlat — belangrijk omdat het antwoord straks
         vooral gebaseerd wordt op de bovenste paar resultaten.

  Hit@3: staat het juiste artikel ergens in de top 3? Een soepelere meetlat —
         ook nuttig, want het antwoord-model krijgt meerdere bronnen te zien,
         niet alleen de nummer 1.

  MRR (Mean Reciprocal Rank): in plaats van alleen "goed/fout" te kijken,
         kijkt deze metric HOE VER het juiste antwoord van plek 1 af stond.
         Reciprocal rank van 1 resultaat = 1 / positie. Stond het juiste
         antwoord op plek 1? Dat telt voor 1.0 punt. Op plek 2? 0.5 punt.
         Op plek 4? 0.25 punt. Helemaal niet gevonden in de top 5? 0 punt.
         We middelen dat over alle 22 vragen. Dit is genuanceerder dan
         Hit@1/Hit@3 omdat het ook beloont als iets "bijna goed" stond.

WAAROM VERGELIJKEN WE VIER METHODES NAAST ELKAAR?
Tot nu toe hebben we alleen met het blote oog naar een paar voorbeelden
gekeken en gedacht "ja, dit lijkt beter". Dit script maakt dat hard: levert
de hybride combinatie ECHT betere cijfers op dan BM25 of vector search
alleen? Helpt de reranker ECHT? Dat weten we na dit script objectief,
in plaats van op gevoel.
"""

import json
import sys
from pathlib import Path

# Python zoekt bij een 'import' standaard alleen in de map van het script zelf.
# Onze zoekmachine-code staat in ../src, dus die map voegen we hier expliciet
# toe aan het zoekpad, vóórdat we er iets uit importeren.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sentence_transformers import CrossEncoder, SentenceTransformer

from bm25_search import BM25Index, load_chunks
from hybrid_search import HybridIndex, reciprocal_rank_fusion
from reranker import Reranker, SHORTLIST_SIZE
from vector_search import VectorIndex, MODEL_NAME

GOLDEN_SET_FILE = Path(__file__).resolve().parent / "golden_set.jsonl"
EVAL_TOP_K = 5


def load_golden_set() -> list[dict]:
    with GOLDEN_SET_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def is_correct(chunk: dict, expected: dict) -> bool:
    return (
        chunk["regulation"] == expected["expected_regulation"]
        and chunk["article_number"] == expected["expected_article"]
    )


def rank_of_correct_answer(results: list[dict], expected: dict) -> int | None:
    """Geeft de positie (1-indexed) van het eerste juiste resultaat, of None als het er niet in staat."""
    for i, chunk in enumerate(results, start=1):
        if is_correct(chunk, expected):
            return i
    return None


def score_method(name: str, search_fn, golden_set: list[dict]) -> dict:
    hits_at_1 = 0
    hits_at_3 = 0
    reciprocal_ranks = []
    misses = []

    for item in golden_set:
        results = search_fn(item["question"])
        rank = rank_of_correct_answer(results, item)

        if rank == 1:
            hits_at_1 += 1
        if rank is not None and rank <= 3:
            hits_at_3 += 1
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        if rank is None or rank > 3:
            misses.append((item["question"], item["expected_regulation"], item["expected_article"], rank))

    n = len(golden_set)
    return {
        "name": name,
        "hit@1": hits_at_1 / n,
        "hit@3": hits_at_3 / n,
        "mrr": sum(reciprocal_ranks) / n,
        "misses": misses,
    }


def print_report(scores: list[dict]):
    print(f"\n{'Methode':<20}{'Hit@1':>10}{'Hit@3':>10}{'MRR':>10}")
    print("-" * 50)
    for s in scores:
        print(f"{s['name']:<20}{s['hit@1']:>10.0%}{s['hit@3']:>10.0%}{s['mrr']:>10.2f}")

    print("\nGemiste vragen per methode (niet in top 3):")
    for s in scores:
        if s["misses"]:
            print(f"\n  {s['name']}:")
            for question, reg, art, rank in s["misses"]:
                found_at = f"gevonden op plek {rank}" if rank else "helemaal niet gevonden (top 5)"
                print(f"    - \"{question}\" (verwacht: {reg} art {art}, {found_at})")


def main():
    golden_set = load_golden_set()
    chunks = load_chunks()

    print("Indexen bouwen (dit gebeurt eenmalig)...")
    bm25_index = BM25Index(chunks)
    embed_model = SentenceTransformer(MODEL_NAME)
    vector_index = VectorIndex(chunks, embed_model)
    hybrid_index = HybridIndex.__new__(HybridIndex)  # indexen hergebruiken i.p.v. opnieuw laden
    hybrid_index.bm25_index = bm25_index
    hybrid_index.vector_index = vector_index
    reranker = Reranker()

    def bm25_search(q):
        return bm25_index.search(q, top_k=EVAL_TOP_K)

    def vector_search(q):
        return vector_index.search(q, top_k=EVAL_TOP_K)

    def hybrid_search(q):
        return hybrid_index.search(q, top_k=EVAL_TOP_K)

    def hybrid_rerank_search(q):
        candidates = hybrid_index.search(q, top_k=SHORTLIST_SIZE)
        return reranker.rerank(q, candidates, top_k=EVAL_TOP_K)

    print(f"\n{len(golden_set)} vragen doorlopen voor elke methode...\n")
    scores = [
        score_method("BM25 alleen", bm25_search, golden_set),
        score_method("Vector alleen", vector_search, golden_set),
        score_method("Hybride", hybrid_search, golden_set),
        score_method("Hybride + rerank", hybrid_rerank_search, golden_set),
    ]

    print_report(scores)


if __name__ == "__main__":
    main()
