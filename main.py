from fastapi import FastAPI
from pydantic import BaseModel
from legal_agent import retrieve_answer
from document_loader import process_documents
from langchain_community.vectorstores import Chroma
from vector_store import MiniLMEmbedding
import os
import json

app = FastAPI(title="الوكيل القانوني الذكي")

vectorstore = Chroma(
    persist_directory="embeddings",
    embedding_function=MiniLMEmbedding()
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 7})

PROCESSED_FILE_PATH = "processed_files.json"

def load_processed_files():
    if os.path.exists(PROCESSED_FILE_PATH):
        with open(PROCESSED_FILE_PATH, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()

def save_processed_files(file_set):
    with open(PROCESSED_FILE_PATH, "w", encoding="utf-8") as f:
        json.dump(list(file_set), f, ensure_ascii=False, indent=2)

@app.on_event("startup")
def startup_event():
    processed_files = load_processed_files()
    current_files = set(os.listdir("documents"))
    new_files = current_files - processed_files

    if not new_files:
        print("[ℹ️ لا توجد ملفات جديدة عند بدء التشغيل]")
        return

    print(f"[📄 ملفات جديدة عند بدء التشغيل]: {new_files}")
    chunks = process_documents("documents", file_filter=new_files)

    if not chunks:
        print("[⚠️ لم يتم استخراج أي محتوى من الملفات الجديدة]")
        return

    vectorstore.add_documents(chunks)
    vectorstore.persist()
    print("[✅ تم تحديث قاعدة المتجهات مع الملفات الجديدة]")

    save_processed_files(processed_files | new_files)

@app.get("/")
def root():
    return {"status": "ok", "message": "🚀 Legal Agent API is running"}

class QuestionRequest(BaseModel):
    q: str

@app.post("/ask")
def ask(request: QuestionRequest):
    try:
        answer = retrieve_answer(request.q, retriever)
        return {"question": request.q, "answer": answer}
    except Exception as e:
        return {"question": request.q, "answer": None, "error": str(e)}
