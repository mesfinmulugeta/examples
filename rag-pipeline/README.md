# RAG pipeline examples: Milvus, and Milvus + Feast

Two notebooks that build the same Retrieval-Augmented Generation (RAG) pipeline over a "private" corpus: 3,531 Wikipedia
articles about cities from [`jinaai/cities_wiki_clustering`](https://huggingface.co/datasets/jinaai/cities_wiki_clustering)
(`data/test.jsonl`). The first notebook uses Milvus directly. The second serves the data through the Feast feature store,
with Milvus behind it.

| Notebook | What it shows | Based on |
|---|---|---|
| [`01_rag_with_milvus.ipynb`](01_rag_with_milvus.ipynb) | pymilvus `MilvusClient` on Milvus Lite: explicit schema, vector and scalar indexes, plain, **filtered** and **grouped** search, neighbour expansion with `query`, then generation | [Build RAG with Milvus](https://milvus.io/docs/build-rag-with-milvus.md) |
| [`02_rag_with_milvus_and_feast.ipynb`](02_rag_with_milvus_and_feast.ipynb) | A Feast feature repo (`feature_repo/`) with Milvus as the online store: `feast apply`, `write_to_online_store`, `retrieve_online_documents_v2`, `get_online_features`, `get_historical_features`, then generation | [Build RAG with Milvus and Feast](https://milvus.io/docs/build_RAG_with_milvus_and_feast.md) |

Both notebooks share `rag_data.py`, which cleans the articles, chunks them, adds metadata, embeds them and calls the LLM. Both index
the exact same chunks, so you can compare the two approaches side by side.

## Stack

- **Vector DB:** Milvus Lite (an embedded local file). Point `MILVUS_URI` / `feature_store.yaml` at a Milvus server to scale.
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, runs locally on CPU).
- **LLM:** Gemini via the `google-genai` SDK. A Gemini Pro *consumer* subscription doesn't include API access, but
  [Google AI Studio](https://aistudio.google.com/apikey) gives you a **free-tier API key**. Without a key, the notebooks still run
  retrieval end-to-end and print the prompt they would send.

## Setup

```bash
pipenv install                     # Python 3.12; see "Version pins" below
pipenv run python download_data.py # fetches data/test.jsonl (~32 MB) from Hugging Face
cp .env.example .env               # then paste your GEMINI_API_KEY into .env
pipenv run jupyter lab
```

Run notebook 01 first. It embeds the corpus once (about 3 minutes for the default 100 articles on a laptop CPU) and caches the
result in `data/cache/`, which notebook 02 reuses. Set `MAX_DOCS` in the environment (or in the first cell) to index more
articles. The full corpus is about 60k chunks.

**Versions:** the `Pipfile` targets current releases: PyTorch 2.15, Feast 0.68, pymilvus 3.0 (Milvus Lite 3.2), NumPy 2.5,
transformers 5 and sentence-transformers 6. PyTorch publishes no x86-64 macOS wheels after 2.2.2, so these versions need
Apple Silicon, Linux or Windows. On an Intel Mac, use the earlier `Pipfile` pins (`torch==2.2.2`, `numpy<2`,
`transformers<4.50`, `sentence-transformers<4`), which resolve Feast 0.49 and pymilvus 2.4.9.

## The data model: why `state`, `sentence_chunks`, `wiki_summary`...?

The raw data is just *(article text, country)*. A whole article is a poor retrieval unit: it's too long to embed well, and it
mixes topics. So every article becomes many **chunks**, each carrying metadata. Feast's demo data has the same shape
(`state`, `sentence_chunks`, `wiki_summary`), and here is what each kind of field is for in a RAG pipeline:

| Field (here) | Feast demo | Purpose | Use it when... |
|---|---|---|---|
| `sentence_chunks` | `sentence_chunks` | **The retrieval unit.** Small chunks (~400 chars on sentence boundaries) give sharp embeddings. | Always. |
| `vector` | `vector` | Embedding of `"{city}, {country} \| {section}: {chunk}"`. The metadata prefix keeps short chunks unambiguous. | Always. |
| `wiki_summary` | `wiki_summary` | **Parent / small-to-big context**: search on the precise chunk, but give the LLM the article summary too. | Chunks are too narrow to answer on their own, or answers need the "who/what is this" framing. |
| `country` | `state` | **Metadata filter** (`country == "Finland"`). It also suits partitioning, multi-tenancy or access control. | The user, a UI facet or a router knows the scope, or look-alike documents from other scopes pollute results. |
| `city` | (in `state`) | Citations, display, exact-match filters. | You show sources, or users name the entity. |
| `section` | | Topic-scoped search (`section like "Climate%"`) and extra prompt signal. | Documents have a consistent structure (sections, headings, doc types). |
| `doc_id`, `chunk_index` | | Deduplication or grouping per document, neighbour-chunk expansion, re-indexing or deleting one document. | Long documents dominate top-k, facts cross chunk boundaries, or documents change. |
| `chunk_id` | `item_id` | Primary key / Feast entity key. | Always: upserts and lookups need a stable id. |

The rule of thumb: start with `id + text + vector`. Add **metadata** when you need filters, citations or document lifecycle, and a
**parent field** (summary or full section) when chunks alone lack context.

## Which approach when?

**Milvus directly (notebook 01)** suits you when retrieval quality and control matter most:
- You get the full search API: boolean filters, `group_by_field`, hybrid dense + BM25 search, rerankers, partitions, and index
  and parameter tuning.
- You choose your own schema and types (e.g. `VARCHAR(8192)` for summaries).
- There are the fewest moving parts. It suits a single application or team, prototypes, and search-heavy products.

**Feast + Milvus (notebook 02)** suits you when the RAG data is a shared, governed asset:
- Documents and features are **declared in code** and registered for discovery and reuse across teams (`feast apply`, `feast ui`).
- **The same definitions serve online and offline.** You get low-latency retrieval for the app, and point-in-time-correct
  historical reads (`get_historical_features`) for evaluation sets and fine-tuning data.
- You can **mix documents with structured features** (user profile, account state, entity attributes) in the same prompt,
  fetched through the same API.
- **The online store is swappable** (Milvus, pgvector, Elasticsearch, Qdrant...) via `feature_store.yaml`, with no changes to
  application code.
- The costs are an extra abstraction layer and a narrower vector API. `retrieve_online_documents_v2` supports metadata
  `filters` (`ComparisonFilter` / `CompoundFilter`, run inside Milvus), but has no grouping or hybrid search, so notebook 02
  still over-fetches and de-duplicates per article in pandas. Feast stores every scalar feature as a Milvus `VARCHAR` (length set by
  `varchar_max_length`), so numeric range filters compare text. In Feast 0.68 the `chunk_id` entity column of a multi-row
  search result is not aligned with the feature columns, so notebook 02 rebuilds it from `doc_id` and `chunk_index`.

Many teams start with Milvus directly, then add Feast when several models or teams need the same data, or when offline
evaluation and serving must stay consistent.

## Layout

```
download_data.py                 fetches the corpus from Hugging Face into data/test.jsonl
data/test.jsonl                  source corpus (downloaded, not committed)
data/cache/                      cached chunk embeddings (generated)
rag_data.py                      shared cleaning / chunking / metadata / embedding / Gemini helpers
01_rag_with_milvus.ipynb
02_rag_with_milvus_and_feast.ipynb
feature_repo/feature_store.yaml  Feast config (offline = parquet, online = Milvus Lite)
feature_repo/city_chunks.py      Entity + FeatureView definitions
milvus_rag.db, feature_repo/data/   Milvus Lite / Feast files (generated)
```

## Notes

- The Feast project is named `rag`. With a project named `city_rag`, Milvus Lite 2.4.12 consistently failed to create the
  vector index on the resulting collection (`city_rag_city_chunks`), with an opaque "internal error". If you rename the
  project and `feast apply` fails at "Deploying infrastructure", try a different name.
- A few source articles begin with wiki markup (infoboxes, one JSON blob). `rag_data.py` skips those lines and falls back to the
  infobox `name` for the city.
