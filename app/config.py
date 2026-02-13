from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "railops-rag-service"

    milvus_host: str = Field(default="milvus", alias="MILVUS_HOST")
    milvus_port: str = Field(default="19530", alias="MILVUS_PORT")
    milvus_collection: str = Field(default="pdf_rag_chunks", alias="MILVUS_COLLECTION")

    embedding_model: str = Field(default="nlpai-lab/KURE-v1", alias="EMBEDDING_MODEL")
    embedding_device: str = Field(default="cpu", alias="EMBEDDING_DEVICE")

    llama_base_url: str = Field(default="http://llama-cpp:8080", alias="LLAMA_BASE_URL")
    llama_model_name: str = Field(default="qwen2.5-3b-instruct", alias="LLAMA_MODEL_NAME")

    top_k: int = Field(default=4, alias="TOP_K")
    chunk_size: int = Field(default=750, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")
    ingest_batch_size: int = Field(default=32, alias="INGEST_BATCH_SIZE")

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
