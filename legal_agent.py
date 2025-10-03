from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_cohere import ChatCohere
from dotenv import load_dotenv
import os
import traceback
from functools import lru_cache
from textblob import TextBlob
from rapidfuzz import fuzz
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

date="لم يتم  التحديد بعد "
# تحميل المفاتيح من ملف .env
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

# قائمة النماذج
llm_models = [
    ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GEMINI_API_KEY,
        temperature=0
    ),
    ChatCohere(
        model="command-r-plus",
        cohere_api_key=COHERE_API_KEY,
        temperature=0
    ),
]

# قالب البرومبت المبسط
template = """
أنت مستشار قانوني تجيب على الأسئلة القانونية بلغة ودودة وواضحة وكأنك تشرح للعميل. 
اعتمد فقط على النصوص أو القوانين المتاحة في {context}، واذكر رقم المادة أو اسم القانون إن وُجد، 
مع إعادة الصياغة بأسلوب استشاري واضح دون نسخ حرفي   .  

إذا كان النص القانوني غامضًا، يمكنك توضيحه وشرحه للعميل بما لا يخرج عن السياق.  

إذا لم توجد معلومات كافية، أجب: "للأسف، لا أستطيع تقديم إجابة دقيقة بناءً على المعلومات المتوفرة."  

إذا سُئلت عن هويتك، أجب: "أنا مستشار قانوني تم تدريبي بواسطة شركة ستار كود."  
إذا سُئلت عن موعد أو تاريخ الجلسة، أجب: "لم يتم التحديد بعد."  

السؤال:
{question}
"""




prompt_template = PromptTemplate.from_template(template)

def compute_tfidf_similarity(question: str, all_docs: tuple) -> list:
    """
    حساب التشابه النصي باستخدام TF-IDF بدون تخزين مؤقت.
    """
    tfidf_vectorizer = TfidfVectorizer()
    tfidf_matrix = tfidf_vectorizer.fit_transform([question] + list(all_docs))
    cosine_similarities = (tfidf_matrix[0] * tfidf_matrix[1:].T).toarray()[0]
    return [(doc, score) for doc, score in zip(all_docs, cosine_similarities)]

def compute_semantic_similarity(question: str, all_docs: tuple) -> list:
    """
    حساب التشابه الدلالي باستخدام نماذج أكثر دقة بدون تخزين مؤقت.
    """
    from sentence_transformers import SentenceTransformer
    import numpy as np
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    q_emb = embedding_model.encode(question)
    doc_embs = embedding_model.encode(list(all_docs))
    def cosine_sim(a, b):
        a = np.array(a)
        b = np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
    return [(doc, cosine_sim(q_emb, doc_emb)) for doc, doc_emb in zip(all_docs, doc_embs)]

def retrieve_answer(question: str, retriever, debug: bool = True) -> str:
    """
    توليد الإجابة القانونية من النماذج، مع تحسين دقة الاسترجاع حتى مع قصر السؤال.
    الآن: يستمر في البحث عن التشابه النصي والدلالي حتى إذا تم العثور على تطابق بالكلمات المفتاحية.
    """
    try:
        # تصحيح الأخطاء الإملائية في السؤال
        ps = PorterStemmer()
        question_words = [ps.stem(word) for word in word_tokenize(question.lower())]
        stemmed_question = " ".join(question_words)
        if debug:
            print(f"[ℹ️ السؤال بعد التجذير]: {stemmed_question}")

        # --- استرجاع جميع القطع من قاعدة المتجهات ---
        from langchain_community.vectorstores import Chroma
        from vector_store import MiniLMEmbedding
        vectorstore = Chroma(persist_directory="embeddings", embedding_function=MiniLMEmbedding())
        all_docs = vectorstore.get()['documents']

        if debug:
            print(f"[ℹ️ عدد المستندات المسترجعة]: {len(all_docs)}")

        # تحسين التشابه النصي باستخدام TF-IDF
        try:
            tfidf_vectorizer = TfidfVectorizer()
            tfidf_matrix = tfidf_vectorizer.fit_transform([stemmed_question] + all_docs)
            text_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
        except Exception as e:
            if debug:
                print(f"[⚠️ خطأ في حساب TF-IDF]: {e}")
            text_scores = [0.0] * len(all_docs)

        # تحسين التشابه الدلالي باستخدام نماذج أكثر دقة
        try:
            semantic_scores = compute_semantic_similarity(question, tuple(all_docs))
        except Exception as e:
            if debug:
                print(f"[⚠️ خطأ في حساب التشابه الدلالي]: {e}")
            semantic_scores = [(doc, 0.0) for doc in all_docs]

        # دمج النتائج بوزن مخصص
        combined = []
        for i, doc in enumerate(all_docs):
            combined.append((
                doc,
                0.5 * text_scores[i] + 0.5 * semantic_scores[i][1]  # ضبط الأوزان لتحسين الدقة
            ))

        # اختيار القطعة ذات أعلى درجة
        combined.sort(key=lambda x: x[1], reverse=True)
        best_doc = combined[0][0] if combined else ""
        if debug:
            print(f"[🔎 أعلى تطابق]: {combined[0][1]}")

        context = best_doc
        prompt = prompt_template.format(context=context, question=question)
        for model in llm_models:
            try:
                response = model.invoke(prompt)
                model_name = type(model).__name__
                if debug:
                    print(f"[✅ النموذج المستخدم]: {model_name}")
                answer = response.content if hasattr(response, "content") else str(response)
                return answer
            except Exception as e:
                if debug:
                    print(f"[⚠️ فشل النموذج {type(model).__name__}]: {e}")
                    traceback.print_exc()
                continue

        return "❌ جميع النماذج فشلت في توليد الإجابة. تحقق من المفاتيح أو الحصص المتاحة."

    except Exception as e:
        if debug:
            print(f"[🔥 خطأ عام]: {e}")
            traceback.print_exc()
        return "❌ حدث خطأ غير متوقع. يرجى مراجعة السجلات."

