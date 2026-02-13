from typing import List

from sentence_transformers import SentenceTransformer

from app.config import settings


class EmbeddingService:
    def __init__(self) -> None:
        self.model = SentenceTransformer(settings.embedding_model, device=settings.embedding_device)
        self.dimension = int(self.model.get_sentence_embedding_dimension())

    def embed_query(self, text: str) -> List[float]:
        vector = self.model.encode(text, normalize_embeddings=True)
        return vector.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors = self.model.encode(texts, batch_size=16, normalize_embeddings=True)
        return vectors.tolist()
