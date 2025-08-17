import glob
import os

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# -----------------------------
# Helper functions
# -----------------------------
def load_corpus(path="data/corpus/*.txt"):
    docs = []
    for file in glob.glob(path):
        with open(file, "r", encoding="utf-8") as f:
            docs.append(f.read())
    return docs


def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
    return chunks


def embed_texts(texts, model="text-embedding-3-small"):
    embeddings = []
    for text in texts:
        resp = client.embeddings.create(input=text, model=model)
        embeddings.append(resp.data[0].embedding)
    return np.array(embeddings).astype("float32")


# -----------------------------
# RAG Pipeline class
# -----------------------------
class RAGPipeline:
    def __init__(self):
        self.corpus = load_corpus()
        self.chunks = []
        self.index = None
        self.text_map = {}

    def build_index(self):
        # Chunka alla dokument
        idx = 0
        all_chunks = []
        for doc in self.corpus:
            doc_chunks = chunk_text(doc)
            for chunk in doc_chunks:
                all_chunks.append(chunk)
                self.text_map[idx] = chunk
                idx += 1
        self.chunks = all_chunks

        # Embedding
        embeddings = embed_texts(self.chunks)
        # FAISS index
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

    def retrieve(self, query, k=3):
        query_emb = embed_texts([query])
        distances, indices = self.index.search(query_emb, k)
        return [self.text_map[i] for i in indices[0]]

    def answer(self, query, k=3):
        retrieved_chunks = self.retrieve(query, k)
        context = "\n\n".join([f"> {c}" for c in retrieved_chunks])
        prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        resp = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content
