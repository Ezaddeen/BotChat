# document_loader.py
import os
import re
from typing import Optional, Set
from langchain_community.document_loaders import TextLoader, PyPDFLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pdf2image import convert_from_path
import pytesseract
from textblob import TextBlob

def clean_text(text: str) -> str:
    text = re.sub(r"\bصفحة\s*\d+\b", " ", text)
    text = re.sub(r"\bPage\s*\d+\b", " ", text)
    text = re.sub(r"[^\w\s\u0600-\u06FF\.\،\-\:\(\)\?]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def correct_arabic_spelling(text: str) -> str:
    corrections = {
        "الذيي": "الذي",
        "الذى": "الذي",
        "الان": "الآن",
        "مسؤلية": "مسؤولية",
        "إلتزام": "التزام",
        "إستحقاق": "استحقاق",
        "مسئولية": "مسؤولية",
        "لاأ": "لا أ",
        "هنالك": "هناك"
    }
    for wrong, right in corrections.items():
        text = re.sub(rf"\b{wrong}\b", right, text)
    return text

def normalize_arabic_text(text: str) -> str:
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"[ى]", "ي", text)
    text = re.sub(r"[ًٌٍَُِّْ]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_text_from_scanned_pdf(pdf_path: str) -> str:
    images = convert_from_path(pdf_path)
    text = ""
    for img in images:
        text += pytesseract.image_to_string(img, lang="ara")
    return text

def process_documents(folder_path: str = "documents", file_filter: Optional[Set[str]] = None) -> list[Document]:
    all_files = os.listdir(folder_path)
    target_files = file_filter if file_filter else set(all_files)
    documents = []

    for filename in target_files:
        full_path = os.path.join(folder_path, filename)
        raw_text = ""

        try:
            if filename.endswith(".txt"):
                docs = TextLoader(full_path, encoding="utf-8").load()
                raw_text = "\n".join(doc.page_content for doc in docs)
            elif filename.endswith(".pdf"):
                try:
                    docs = PyPDFLoader(full_path).load()
                    raw_text = "\n".join(doc.page_content for doc in docs)
                except Exception:
                    raw_text = extract_text_from_scanned_pdf(full_path)
            elif filename.endswith(".docx"):
                docs = UnstructuredWordDocumentLoader(full_path).load()
                raw_text = "\n".join(doc.page_content for doc in docs)
        except Exception:
            continue

        if raw_text:
            cleaned = normalize_arabic_text(correct_arabic_spelling(clean_text(raw_text)))
            documents.append(Document(page_content=cleaned, metadata={"source": filename}))

    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter( 
        chunk_size=5000,
        chunk_overlap=400,
        separators=["\n\n", "\n", ".", "؟", "!", "،"]
    )
    chunks = splitter.split_documents(documents)

    return chunks
