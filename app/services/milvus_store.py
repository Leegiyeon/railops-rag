from typing import List

from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

from app.config import settings
from app.services.pdf_parser import ParsedChunk


class MilvusStore:
    def __init__(self, vector_dim: int) -> None:
        self.vector_dim = vector_dim
        connections.connect(alias="default", host=settings.milvus_host, port=settings.milvus_port)
        self.collection = self._ensure_collection()

    def _ensure_collection(self) -> Collection:
        name = settings.milvus_collection
        if utility.has_collection(name):
            col = Collection(name)
            col.load()
            return col

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="section", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="page", dtype=DataType.INT64),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=8192),
            FieldSchema(name="keywords", dtype=DataType.VARCHAR, max_length=1024),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.vector_dim),
        ]
        schema = CollectionSchema(fields=fields, description="PDF chunks for RAG")
        col = Collection(name=name, schema=schema)

        index_params = {
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "params": {"M": 16, "efConstruction": 200},
        }
        col.create_index(field_name="embedding", index_params=index_params)
        col.load()
        return col

    def insert_chunks(self, chunks: List[ParsedChunk], vectors: List[List[float]]) -> int:
        data = [
            [c.doc_id for c in chunks],
            [c.chunk_id for c in chunks],
            [c.section for c in chunks],
            [int(c.page) for c in chunks],
            [c.text for c in chunks],
            [", ".join(c.keywords) for c in chunks],
            vectors,
        ]
        self.collection.insert(data)
        self.collection.flush()
        return len(chunks)

    def search(self, query_vector: List[float], top_k: int):
        self.collection.load()
        params = {"metric_type": "COSINE", "params": {"ef": 100}}
        results = self.collection.search(
            data=[query_vector],
            anns_field="embedding",
            param=params,
            limit=top_k,
            output_fields=["doc_id", "chunk_id", "section", "page", "text", "keywords"],
        )
        return results[0]
