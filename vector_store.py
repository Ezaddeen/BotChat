#name: vector_store.py
from typing import List
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from document_loader import process_documents
import shutil
import os

class MiniLMEmbedding(Embeddings):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = HuggingFaceEmbeddings(model_name=model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return self.model.embed_query(text)

def build_vector_store(
    folder_path: str = "documents",
    persist_directory: str = "embeddings",
    reset: bool = True
) -> Chroma:
    chunks = process_documents(folder_path)
    if not chunks:
        raise ValueError("❌ لم يتم العثور على أي مستندات بعد المعالجة!")

    if reset and os.path.exists(persist_directory):
        shutil.rmtree(persist_directory)

    embedding_model = MiniLMEmbedding()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory
    )
    vectorstore.persist()
    return vectorstore
