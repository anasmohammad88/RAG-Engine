class Config:
    LLM_MODEL = "llama3.1:8b"
    EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
    RERANKER_MODEL = "BAAI/bge-reranker-large"
    CHUNK_SIZE = 1024
    CHUNK_OVERLAP = 150
    TOP_K = 10
    RERANK_TOP_K = 3
    CHROMA_DB_PATH = "./data/chroma_db"
    PDF_PATH = "./data/raw"
    