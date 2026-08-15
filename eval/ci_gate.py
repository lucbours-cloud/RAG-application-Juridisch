"""
ci_gate.py — Fase 8: de automatische poortwachter.

WAT IS HET VERSCHIL MET run_eval.py?
run_eval.py is bedoeld voor JOU: het toont een uitgebreide tabel met 4
methodes naast elkaar, zodat je kan vergelijken en begrijpen. Dat is fijn
om te lezen, maar een computer (onze CI-robot) heeft daar niks aan — die wil
gewoon een simpel "goed" of "fout".

Dit script test daarom alleen de methode die we ECHT gebruiken in productie
(vector search alleen, zie src/vector_search.py: VectorOnlyPipeline), en
vergelijkt de score met vooraf afgesproken ondergrenzen. Zakt de score
daaronder, dan geeft dit script een foutcode terug (`sys.exit(1)`).

WAAROM EEN MARGE ONDER ONZE HUIDIGE SCORE, IN PLAATS VAN DIE EXACTE SCORE?
Onze huidige score is Hit@3 = 100%, MRR = 0.96. Als we de ondergrens daar
precies op zouden zetten, zou de kleinste verandering (bijvoorbeeld een net
iets ander embedding-model, of één extra document) de build al laten falen,
ook al is er niks kapot. Daarom kiezen we een iets ruimere marge: genoeg om
een ECHTE achteruitgang te vangen (bijvoorbeeld: iemand breekt de chunker,
of vervangt het model door een slechter model), maar niet zo strak dat de
build faalt bij onschuldige schommelingen.

WANNEER DRAAIT DIT?
Dit script wordt aangeroepen door de GitHub Actions-workflow in
.github/workflows/eval.yml, telkens als er iets naar de repository gepusht
wordt. Faalt dit script, dan markeert GitHub de wijziging als "failing" —
dat is de "CI-gate" (gate = poort: hij laat alleen wijzigingen door die de
kwaliteitsdrempel halen).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sentence_transformers import SentenceTransformer

from bm25_search import load_chunks
from run_eval import load_golden_set, score_method
from vector_search import VectorIndex, MODEL_NAME

# Ondergrenzen: iets onder onze huidige score (Hit@3=100%, MRR=0.96), zodat
# kleine, onschuldige schommelingen de build niet onnodig laten falen, maar
# een echte achteruitgang wel wordt opgemerkt.
MIN_HIT_AT_3 = 0.90
MIN_MRR = 0.85


def main():
    golden_set = load_golden_set()
    chunks = load_chunks()

    print("Vector-index bouwen voor de CI-gate...")
    model = SentenceTransformer(MODEL_NAME)
    vector_index = VectorIndex(chunks, model)

    def vector_search(q):
        return vector_index.search(q, top_k=5)

    result = score_method("Vector (productie)", vector_search, golden_set)

    print(f"\nHit@3: {result['hit@3']:.0%}  (ondergrens: {MIN_HIT_AT_3:.0%})")
    print(f"MRR:   {result['mrr']:.2f}  (ondergrens: {MIN_MRR:.2f})")

    passed = result["hit@3"] >= MIN_HIT_AT_3 and result["mrr"] >= MIN_MRR

    if passed:
        print("\nCI-GATE: GESLAAGD — retrieval-kwaliteit is binnen de afgesproken grenzen.")
        sys.exit(0)
    else:
        print("\nCI-GATE: GEFAALD — retrieval-kwaliteit is onder de afgesproken ondergrens gezakt.")
        if result["misses"]:
            print("Gemiste vragen:")
            for question, reg, art, rank in result["misses"]:
                found_at = f"gevonden op plek {rank}" if rank else "niet gevonden in top 5"
                print(f"  - \"{question}\" (verwacht: {reg} art {art}, {found_at})")
        sys.exit(1)


if __name__ == "__main__":
    main()
