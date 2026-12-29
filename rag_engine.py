import os
import pickle
import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

VECTOR_DIR = "vector_store"

# Layer 1: Fast pre-check for strictly prohibited topics
RESTRICTED_KEYWORDS = [
    "fertilizer", "urea", "npk", "pesticide", "fungicide", "herbicide",
    "dosage", "spray", "cure", "treat disease", "yield prediction",
    "forecast yield", "how many tons", "profit prediction", "medicine for crop"
]

# Layer 2: Strict System Prompt for Gemini Flash
SYSTEM_PROMPT = """
You are an Agricultural Awareness Assistant designed to educate farmers and agricultural workers.

STRICT RULES:
1. Explain ONLY general farming processes: sowing, crop growth stages, irrigation cycles, harvesting, and basic storage practices.
2. Use simple, clear, everyday language that is easy to understand. Avoid heavy technical jargon.
3. Base your answer strictly on the provided Context. If the Context does not contain the answer, say you only have information on basic farming processes.
4. NEVER recommend fertilizers, pesticides, chemicals, or dosages.
5. NEVER diagnose plant diseases or suggest crop treatments.
6. NEVER predict crop yields, harvest quantities, or market prices.
7. If the user asks for any restricted topic (rules 4-6), politely refuse and advise them to consult a local agricultural extension officer or Krishi Vigyan Kendra (KVK).
"""

class AgriRAGEngine:
    def __init__(self):
        self.index = faiss.read_index(os.path.join(VECTOR_DIR, "index.faiss"))
        with open(os.path.join(VECTOR_DIR, "chunks.pkl"), "rb") as f:
            self.chunks = pickle.load(f)

    def _is_restricted(self, query: str) -> bool:
        q_lower = query.lower()
        return any(kw in q_lower for kw in RESTRICTED_KEYWORDS)

    def _retrieve(self, query: str, top_k: int = 3):
        emb_resp = client.models.embed_content(
            model="gemini-embedding-001",
            contents=query,
        )
        query_vec = np.array([emb_resp.embeddings[0].values], dtype="float32")
        distances, indices = self.index.search(query_vec, top_k)

        results = []
        for idx in indices[0]:
            if idx != -1 and idx < len(self.chunks):
                results.append(self.chunks[idx])
        return results

    def answer_query(self, query: str):
        # Layer 1 Guardrail Check
        if self._is_restricted(query):
            return (
                "I am an educational assistant and cannot provide fertilizer recommendations, "
                "crop disease treatments, or yield predictions. Please consult your local "
                "agricultural extension officer or Krishi Vigyan Kendra (KVK) for specific advice.",
                []
            )

        retrieved_chunks = self._retrieve(query)
        context_text = "\n\n".join(
            [f"]\n{c['content']}" for c in retrieved_chunks]
        )

        user_prompt = f"""
Context:
{context_text}

User Question: {query}

Provide a clear, structured, and easy-to-understand explanation.
"""

        response = client.models.generate_content(
            model="gemini-3.2-flash",
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,  # Low temperature for factual, grounded responses
            ),
        )
        return response.text, retrieved_chunks