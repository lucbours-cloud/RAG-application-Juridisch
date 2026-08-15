"""
chunker.py — Fase 1: documenten opdelen in doorzoekbare stukjes ("chunks").

WAT DOET DIT SCRIPT?
Het leest alle .md bestanden uit data/raw/ (onze GDPR- en AI Act-artikelen),
en knipt elk artikel op in kleinere stukjes tekst. Waarom knippen we ze op?
Omdat we straks niet een heel artikel van 500 woorden willen laten zien aan
het taalmodel als iemand een heel specifieke vraag stelt over 1 zinnetje
daarin — dat kost onnodig veel tokens en verwatert de relevantie.

WELKE KNIP-STRATEGIE GEBRUIKEN WE?
Er zijn twee gangbare manieren:
  1. "Fixed-size chunking": knip gewoon elke N woorden af, met een beetje
     overlap tussen chunks zodat je geen context verliest op de knip-grens.
     Snel en simpel, maar kan een lopende zin/gedachte in tweeën hakken.
  2. "Structure-aware chunking": knip op basis van de natuurlijke structuur
     van het document (koppen, alinea's, lijst-items).
Onze brondocumenten zijn wetsartikelen die al opgebouwd zijn uit genummerde
alinea's/leden, en elke alinea is al een zelfstandig, samenhangend stukje
tekst (bijv. "lid 1(a): personal data moet rechtmatig verwerkt worden...").
Daarom kiezen we hier voor structure-aware chunking: we knippen op alinea's
(lege regel = nieuwe alinea). Dat is preciezer dan blind op woorden knippen.

We voegen wel een kleine regel toe: als een alinea heel kort is (bijv. een
losse titelregel), plakken we hem aan de volgende alinea vast. Anders krijgen
we chunks die te weinig context bevatten om nuttig te zijn bij het zoeken.
"""

import json
import re
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_FILE = Path(__file__).resolve().parent.parent / "data" / "processed" / "chunks.jsonl"

MIN_WORDS_STANDALONE = 15  # alinea's korter dan dit plakken we aan de volgende vast


def parse_document(md_text: str):
    """Haalt de titel (eerste regel, '# ...') en de alinea's uit een markdown-bestand.

    De regel die begint met 'Source:' is metadata over de bron, geen inhoud van
    het artikel zelf — die halen we er apart uit zodat hij niet als losse
    (of aan een andere alinea vastgeplakte) chunk in onze zoek-index belandt.
    """
    lines = md_text.strip().split("\n")
    title_line = lines[0].lstrip("# ").strip()
    body = "\n".join(lines[1:]).strip()

    # Alinea's zijn gescheiden door een lege regel
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    raw_paragraphs = [p for p in raw_paragraphs if not p.startswith("Source:")]
    return title_line, raw_paragraphs


def merge_short_paragraphs(paragraphs: list[str]) -> list[str]:
    """Plakt te korte alinea's aan de volgende vast, zodat elke chunk genoeg context heeft."""
    merged = []
    buffer = ""
    for p in paragraphs:
        buffer = f"{buffer} {p}".strip() if buffer else p
        if len(buffer.split()) >= MIN_WORDS_STANDALONE:
            merged.append(buffer)
            buffer = ""
    if buffer:
        # Wat overblijft plakken we aan de laatste chunk, of als eigen chunk als er nog niks was
        if merged:
            merged[-1] = f"{merged[-1]} {buffer}"
        else:
            merged.append(buffer)
    return merged


def chunk_all_documents():
    chunks = []
    md_files = sorted(RAW_DIR.rglob("*.md"))

    for path in md_files:
        regulation = path.parent.name  # "gdpr" of "ai_act", want dat is de mapnaam
        md_text = path.read_text(encoding="utf-8")
        title, paragraphs = parse_document(md_text)
        paragraphs = merge_short_paragraphs(paragraphs)

        # Haal het artikelnummer uit de titel, bijv. "Article 5 GDPR — ..." -> "5"
        match = re.search(r"Article (\d+)", title)
        article_number = match.group(1) if match else "?"

        for i, paragraph in enumerate(paragraphs):
            chunk_id = f"{regulation}_art{article_number}_chunk{i}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "regulation": regulation,
                    "article_number": article_number,
                    "article_title": title,
                    "source_file": str(path.relative_to(RAW_DIR.parent.parent)),
                    "text": paragraph,
                    "word_count": len(paragraph.split()),
                }
            )

    return chunks


def main():
    chunks = chunk_all_documents()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    word_counts = [c["word_count"] for c in chunks]
    print(f"{len(chunks)} chunks geschreven naar {OUT_FILE}")
    print(f"Gemiddeld {sum(word_counts) / len(word_counts):.0f} woorden per chunk "
          f"(min {min(word_counts)}, max {max(word_counts)})")


if __name__ == "__main__":
    main()
