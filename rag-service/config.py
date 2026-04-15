import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    chroma_host: str = "chromadb"
    chroma_port: int = 8000
    ollama_host: str = "ollama"
    ollama_port: int = 11434
    embed_model: str = "nomic-embed-text"
    llm_model: str = "llama3"
    docs_path: str = "/docs"
    chroma_collection: str = "techsales_rag"

    @property
    def ollama_base_url(self) -> str:
        return f"http://{self.ollama_host}:{self.ollama_port}"

    @property
    def chroma_url(self) -> str:
        return f"http://{self.chroma_host}:{self.chroma_port}"

    class Config:
        env_file = ".env"

settings = Settings()
