"""
generate_answer.py — Fase 6: antwoord genereren met verplichte, gecontroleerde citaten.

HOE WERKT DIT SCRIPT?
1. We halen met vector search (Fase 3) de beste paar tekststukjes op voor de
   vraag van de gebruiker. We gebruiken hier bewust NIET de hybride/rerank-
   pipeline uit Fase 4/5: het proefwerk in Fase 7 heeft objectief gemeten dat
   vector search alleen, voor déze verzameling documenten, beter én sneller
   scoort. Zie eval/run_eval.py en de README voor de cijfers erachter.
2. We geven die tekststukjes, genummerd als [1], [2], [3]..., aan het lokale
   taalmodel (via Ollama) en instrueren het: "beantwoord de vraag ALLEEN op
   basis van deze stukjes, en zet bij elke bewering het bijbehorende nummer."
3. We lezen het antwoord van het model, en checken zelf welke nummers het
   gebruikt heeft. Komt een nummer niet voor in wat we hem gegeven hebben
   (bijv. het model verzint "[5]" terwijl er maar 4 stukjes waren), dan
   weten we dat er iets mis is — het model "hallucineerde" een bron.

WAAROM VERTROUWEN WE NIET GEWOON OP DE INSTRUCTIE ALLEEN?
Een taalmodel volgt instructies meestal goed, maar niet gegarandeerd. Het kan
per ongeluk feiten toevoegen die het "toevallig weet" van buiten onze
documenten, of citaten door elkaar husselen. Daarom checken we het antwoord
zelf, in code, in plaats van te vertrouwen op wat het model beweert te doen.
Dat noemen we "citation enforcement": niet alleen vrágen om bronvermelding,
maar ook verifiëren dat die bronvermelding klopt.

WAAROM OLLAMA EN GEEN BETAALDE API?
Ollama draait het taalmodel lokaal op jouw laptop, via een eigen servertje
dat luistert op http://localhost:11434. Dat betekent: gratis, privé (niks
verlaat je laptop) en het werkt zelfs zonder internet zodra het model
gedownload is. We praten ermee via een simpel HTTP-verzoek — geen extra
Python-pakket nodig, dat zit al ingebouwd in Python (urllib).
"""

import json
import re
import urllib.request

from vector_search import VectorOnlyPipeline

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3"
TOP_K_CONTEXT = 4  # hoeveel tekststukjes we uiteindelijk aan het taalmodel geven

SYSTEM_INSTRUCTIONS = """Je bent een assistent die vragen beantwoordt over de GDPR en de EU AI Act.

REGELS, STRIKT VOLGEN:
1. Gebruik ALLEEN de informatie in de genummerde bronnen hieronder. Gebruik geen kennis van buitenaf.
2. Zet bij elke bewering het bijbehorende bronnummer erbij, in de vorm [1], [2], enzovoort.
3. Als het antwoord niet in de gegeven bronnen staat, zeg dan expliciet: "De gegeven documenten bevatten hierover geen informatie." Verzin niets.
4. Wees kort en to-the-point.
"""


def build_prompt(query: str, chunks: list[dict]) -> str:
    sources_text = "\n\n".join(
        f"[{i}] ({c['regulation'].upper()} Artikel {c['article_number']}): {c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"BRONNEN:\n{sources_text}\n\n"
        f"VRAAG: {query}\n\n"
        f"ANTWOORD (met citaten zoals [1]):"
    )


def call_ollama(prompt: str) -> str:
    payload = json.dumps({"model": MODEL_NAME, "prompt": prompt, "stream": False}).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read())
    return result["response"]


def verify_citations(answer: str, chunks: list[dict]) -> dict:
    """Checkt of elk citaat in het antwoord ([1], [2], ...) ook echt bestaat."""
    cited_numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    valid_numbers = set(range(1, len(chunks) + 1))

    hallucinated = cited_numbers - valid_numbers
    used_sources = cited_numbers & valid_numbers

    return {
        "has_citations": len(cited_numbers) > 0,
        "hallucinated_citation_numbers": sorted(hallucinated),
        "used_source_count": len(used_sources),
        "total_sources_given": len(chunks),
    }


def ask(query: str, pipeline: VectorOnlyPipeline) -> None:
    chunks = pipeline.search(query, top_k=TOP_K_CONTEXT)
    prompt = build_prompt(query, chunks)
    answer = call_ollama(prompt)
    check = verify_citations(answer, chunks)

    print(f"\nVRAAG: {query}")
    print(f"\nANTWOORD:\n{answer.strip()}")

    print("\n--- Citation check ---")
    if not check["has_citations"]:
        print("WAARSCHUWING: het antwoord bevat helemaal geen citaten [n].")
    elif check["hallucinated_citation_numbers"]:
        print(f"WAARSCHUWING: het antwoord verwijst naar bron(nen) die niet bestaan: "
              f"{check['hallucinated_citation_numbers']}")
    else:
        print(f"OK: {check['used_source_count']}/{check['total_sources_given']} "
              f"gegeven bronnen gebruikt, alle citaten kloppen.")

    print("\nGebruikte bronnen:")
    for i, c in enumerate(chunks, start=1):
        print(f"  [{i}] {c['regulation'].upper()} Artikel {c['article_number']} "
              f"({c['chunk_id']})")
    print("=" * 80)


def main():
    pipeline = VectorOnlyPipeline()
    print("\nPipeline + Ollama klaar.\n")

    test_queries = [
        "How long can a company keep my personal data?",
        "Do I have to tell people they are talking to a chatbot?",
        "Can my employer read my mind?",  # expres een vraag die NIET in onze documenten beantwoord wordt
    ]

    for query in test_queries:
        ask(query, pipeline)


if __name__ == "__main__":
    main()
