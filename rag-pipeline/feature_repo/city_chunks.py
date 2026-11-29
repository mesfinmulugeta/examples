"""Feast definitions for the city-wiki RAG corpus.

Each row of ``data/city_chunks.parquet`` is one enriched chunk produced by
``rag_data.build_chunks`` (see that module for how every field is derived).
"""

from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource
from feast.data_format import ParquetFormat
from feast.types import Array, Float32, Int64, String
from feast.value_type import ValueType

REPO_DIR = Path(__file__).parent

# The entity is the "primary key" Feast uses to look features up.
chunk = Entity(
    name="chunk_id",
    description="One retrievable chunk of a city's Wikipedia article",
    value_type=ValueType.INT64,
)

city_chunks_source = FileSource(
    name="city_chunks_source",
    file_format=ParquetFormat(),
    path=str(REPO_DIR / "data" / "city_chunks.parquet"),
    timestamp_field="event_timestamp",
)

city_chunks = FeatureView(
    name="city_chunks",
    entities=[chunk],
    schema=[
        # The embedding: Feast creates a Milvus vector index on this field.
        Field(
            name="vector",
            dtype=Array(Float32),
            vector_index=True,
            vector_search_metric="COSINE",
        ),
        # Structured context that travels with each vector.
        Field(name="doc_id", dtype=Int64),
        Field(name="chunk_index", dtype=Int64),
        Field(name="city", dtype=String),
        Field(name="country", dtype=String),
        Field(name="section", dtype=String),
        Field(name="sentence_chunks", dtype=String),
        Field(name="wiki_summary", dtype=String),
    ],
    source=city_chunks_source,
    # Rows older than the TTL are ignored by point-in-time (historical) reads.
    ttl=timedelta(days=365),
    tags={"team": "rag-examples", "corpus": "jinaai/cities_wiki_clustering"},
)
