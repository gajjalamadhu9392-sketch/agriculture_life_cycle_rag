import os
import pickle
import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from pypdf import PdfReader

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

DATA_DIR = "data"
VECTOR_DIR = "vector_store"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

def load_documents():
    documents = []
    for filename in os.listdir(DATA_DIR):
        filepath = os.path.join(DATA_DIR, filename)
        if filename.endswith(".txt"):
            with open(filepath, "r", encoding="utf-8") as f:
                documents.append({"source": filename, "text": f.read()})
        elif filename.endswith(".pdf"):
            reader = PdfReader(filepath)
            text = "\n".join([page.extract_text() or "" for page in reader.pages])
            documents.append({"source": filename, "text": text})
    return documents

def chunk_text(text, source):
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({"source": source, "content": chunk})
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

def get_embedding(text):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
    )
    return response.embeddings[0].values

def build_vector_store():
    os.makedirs(VECTOR_DIR, exist_ok=True)
    docs = load_documents()
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_text(doc["text"], doc["source"]))

    print(f"Embedding {len(all_chunks)} chunks...")
    embeddings = [get_embedding(c["content"]) for c in all_chunks]
    embeddings_np = np.array(embeddings, dtype="float32")

    dimension = embeddings_np.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings_np)

    faiss.write_index(index, os.path.join(VECTOR_DIR, "index.faiss"))
    with open(os.path.join(VECTOR_DIR, "chunks.pkl"), "wb") as f:
        pickle.dump(all_chunks, f)

    print("Vector store built successfully!")

if __name__ == "__main__":
    build_vector_store()