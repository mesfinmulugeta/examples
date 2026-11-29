"""Shared data-preparation helpers for the two RAG notebooks.

The raw corpus (``data/test.jsonl`` from ``jinaai/cities_wiki_clustering``) is a
single JSON line::

    {"labels": ["United Kingdom", ...], "sentences": ["Peterborough () is ...", ...]}

``sentences[i]`` is a full Wikipedia article about a city and ``labels[i]`` is
the country it belongs to. To make it useful for RAG we turn every article into
many *enriched chunks*, one row per chunk:

=================  ==========================================================
chunk_id           primary key (Milvus PK / Feast entity)
doc_id             index of the source article (groups chunks of one city)
chunk_index        position of the chunk inside its article
city               city name, parsed from the first words of the article
country            the dataset label (the analogue of ``state`` in Feast's demo)
section            Wikipedia section the chunk came from ("Lead", "History"...)
sentence_chunks    the chunk text itself: the unit we embed and retrieve
wiki_summary       the article's lead paragraph(s): the "parent" context
=================  ==========================================================
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration defaults
# --------------------------------------------------------------------------- #
DATA_PATH = Path(__file__).parent / "data" / "test.jsonl"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# ~400 characters is roughly 80-100 tokens: well inside all-MiniLM-L6-v2's
# 256-token window. It also fits the VARCHAR(512) limit that Feast's Milvus
# online store applies to every non-vector feature (see notebook 02).
CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
SUMMARY_MAX_CHARS = 1500

# Sections that are navigation/boilerplate rather than content. Everything from
# the first of these headings to the end of the article is dropped.
STOP_SECTIONS = {
    "references", "external links", "see also", "notes", "bibliography",
    "further reading", "sources", "gallery", "footnotes", "citations",
}

_HTML_TAG = re.compile(r"<[^>]+>")
_EMPTY_PARENS = re.compile(r"\(\s*[,;]*\s*\)")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


# --------------------------------------------------------------------------- #
# Loading & cleaning
# --------------------------------------------------------------------------- #
def load_articles(path: str | Path = DATA_PATH, max_docs: int | None = None) -> pd.DataFrame:
    """Load the raw corpus into a DataFrame with columns ``doc_id, country, text``."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Download it first with: pipenv run python download_data.py"
        )
    with open(path, encoding="utf-8") as f:
        raw = json.loads(f.readline())
    df = pd.DataFrame({"country": raw["labels"], "text": raw["sentences"]})
    df.insert(0, "doc_id", range(len(df)))
    if max_docs is not None:
        df = df.head(max_docs)
    return df.reset_index(drop=True)


def clean_text(text: str) -> str:
    """Remove HTML remnants, empty pronunciation parentheses and extra spaces."""
    text = _HTML_TAG.sub("", text)
    text = _EMPTY_PARENS.sub("", text)
    text = _MULTI_SPACE.sub(" ", text)
    return text


def _is_heading(line: str) -> bool:
    """Heuristic: Wikipedia section headings are short lines with no final punctuation."""
    line = line.strip()
    return (
        0 < len(line) <= 60
        and len(line.split()) <= 8
        and line[0].isupper()
        and line[-1] not in ".,:;!?)\""
    )


def _is_markup(line: str) -> bool:
    """Leftover wiki-template / JSON lines such as ``{{Infobox settlement`` or ``| name = X``."""
    return line[:1] in set('{}|[]<"')


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split an article into ``(section_title, section_text)`` pairs.

    The first block (before any heading) is called ``"Lead"``. Parsing stops at
    the first boilerplate heading such as *References* or *External links*.
    """
    lines = [ln.strip() for ln in clean_text(text).split("\n")]
    lines = [ln for ln in lines if ln and not _is_markup(ln)]
    sections: list[tuple[str, list[str]]] = [("Lead", [])]
    for i, line in enumerate(lines):
        next_line = lines[i + 1] if i + 1 < len(lines) else ""
        if _is_heading(line):
            if line.lower() in STOP_SECTIONS:
                break
            # A heading must be followed by real prose; this skips list items.
            if next_line and not _is_heading(next_line):
                sections.append((line, []))
                continue
        sections[-1][1].append(line)
    return [(title, "\n".join(body)) for title, body in sections if body]


_INFOBOX_NAME = re.compile(r"^\|\s*(?:official_)?name\s*=\s*(.+)$", re.M)
_NAME_IS = re.compile(r"\b(?!It\b|This\b|The\b)([A-Z][\w'\-]+) (?:is|was)\b")


def extract_city(text: str) -> str:
    """Parse the city name from the article's opening words.

    Articles start like ``"Peterborough () is a cathedral city..."`` or
    ``"Karbala or Kerbala ( , ...) is a city..."``. We take the text before the
    first ``(``, ``,`` or `` is `` / `` or ``. A few articles start with an
    infobox (we use its ``name`` field) or have the name stripped (we fall back
    to the first "<Name> is ..." phrase).
    """
    if m := _INFOBOX_NAME.search(text[:3000]):
        return m.group(1).strip()
    first = next((ln.strip() for ln in text.split("\n") if ln.strip() and not _is_markup(ln.strip())), "")
    head = first[:200]
    cut = len(head)
    for sep in (" (", "(", ",", " is ", " or ", " – ", " - "):
        idx = head.find(sep)
        if 0 <= idx < cut:
            cut = idx
    name = head[:cut].strip().strip("\"'")
    if name and name[0].isalpha():
        return name
    if m := _NAME_IS.search(first[:1000]):
        return m.group(1)
    return "Unknown"


def extract_summary(sections: list[tuple[str, str]], max_chars: int = SUMMARY_MAX_CHARS) -> str:
    """Return the lead section (Wikipedia's summary), trimmed to ``max_chars``."""
    lead = next((body for title, body in sections if title == "Lead"), "")
    if not lead and sections:
        lead = sections[0][1]
    if len(lead) <= max_chars:
        return lead
    cut = lead.rfind(". ", 0, max_chars)
    return lead[: cut + 1] if cut > 0 else lead[:max_chars]


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Pack sentences into chunks of at most ``size`` characters.

    Chunks never split a sentence (unless one sentence is longer than ``size``).
    Up to ``overlap`` characters of trailing sentences are repeated at the start
    of the next chunk, so facts on a boundary stay retrievable.
    """
    sentences = [s for s in _SENTENCE_END.split(text.replace("\n", " ")) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for sent in sentences:
        while len(sent) > size:  # pathological long "sentence" (tables, lists)
            if current:
                chunks.append(" ".join(current))
                current, length = [], 0
            chunks.append(sent[:size])
            sent = sent[size - overlap:]
        if length + len(sent) > size and current:
            chunks.append(" ".join(current))
            tail, tail_len = [], 0
            for prev in reversed(current):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            current, length = tail, tail_len
        current.append(sent)
        length += len(sent) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(
    path: str | Path = DATA_PATH,
    max_docs: int | None = 100,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    min_chunk_chars: int = 50,
) -> pd.DataFrame:
    """Turn raw articles into the enriched chunk table described in the module docstring."""
    articles = load_articles(path, max_docs)
    rows = []
    for doc in articles.itertuples(index=False):
        sections = split_sections(doc.text)
        city = extract_city(doc.text)
        summary = extract_summary(sections)
        chunk_index = 0
        for section, body in sections:
            for chunk in chunk_text(body, chunk_size, overlap):
                if len(chunk) < min_chunk_chars:
                    continue
                rows.append(
                    {
                        "doc_id": doc.doc_id,
                        "chunk_index": chunk_index,
                        "city": city,
                        "country": doc.country,
                        "section": section,
                        "sentence_chunks": chunk,
                        "wiki_summary": summary,
                    }
                )
                chunk_index += 1
    df = pd.DataFrame(rows)
    df.insert(0, "chunk_id", range(len(df)))
    return df


def truncate_utf8(text: str, max_bytes: int = 512) -> str:
    """Cut ``text`` so its UTF-8 encoding fits in ``max_bytes``.

    Milvus VARCHAR lengths are measured in bytes, so "Łódź" (4 chars) takes 7.
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def text_for_embedding(row) -> str:
    """Prefix the chunk with its metadata so short chunks stay unambiguous.

    "It has a humid continental climate." means little on its own.
    "Tuszyn, Poland | Climate: It has a humid continental climate." is
    findable for a question about Tuszyn's weather.
    """
    return f"{row['city']}, {row['country']} | {row['section']}: {row['sentence_chunks']}"


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
_model = None


def get_embedding_model(model_name: str = EMBEDDING_MODEL):
    """Load (once) the sentence-transformers model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(model_name, device="cpu")
    return _model


def embed(texts: list[str], batch_size: int = 64, show_progress: bool = False) -> list[list[float]]:
    """Embed texts into L2-normalized 384-dim vectors (COSINE == inner product)."""
    model = get_embedding_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
    )
    return vectors.tolist()


CACHE_DIR = Path(__file__).parent / "data" / "cache"


def load_or_build_embedded_chunks(max_docs: int | None = 100, rebuild: bool = False) -> pd.DataFrame:
    """Build enriched chunks *with* a ``vector`` column, caching the result as parquet.

    Embedding on a laptop CPU is the slowest step, so both notebooks share one
    cache file per corpus size and chunk size
    (``data/cache/chunks_<max_docs>_<chunk_size>.parquet``).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"chunks_{max_docs or 'all'}_{CHUNK_SIZE}.parquet"
    if cache.exists() and not rebuild:
        df = pd.read_parquet(cache)
        df["vector"] = df["vector"].apply(list)
        print(f"Loaded {len(df):,} cached chunks from {cache.relative_to(Path(__file__).parent)}")
        return df
    df = build_chunks(max_docs=max_docs)
    print(f"Embedding {len(df):,} chunks with {EMBEDDING_MODEL} (one-time, cached afterwards)...")
    df["vector"] = embed([text_for_embedding(r) for _, r in df.iterrows()], show_progress=True)
    df.to_parquet(cache, index=False)
    return df


# --------------------------------------------------------------------------- #
# Generation (Gemini)
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = (
    "You are an assistant that answers questions about cities using ONLY the "
    "provided Wikipedia excerpts. Cite the city names you used. If the excerpts "
    "do not contain the answer, say \"I do not know.\" Do not make up facts."
)


def build_prompt(question: str, context: str) -> str:
    return f"Context documents:\n{context}\n\nQuestion: {question}\nAnswer:"


def generate(question: str, context: str, model: str = GEMINI_MODEL) -> str | None:
    """Answer ``question`` from ``context`` with Gemini.

    Needs ``GEMINI_API_KEY`` (free tier at https://aistudio.google.com/apikey).
    Without a key it prints a notice and returns ``None``, so the rest of the
    notebook (retrieval) still runs.
    """
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY is not set: skipping generation. "
              "The prompt that would be sent is shown above.")
        return None
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=build_prompt(question, context),
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2),
    )
    return response.text
