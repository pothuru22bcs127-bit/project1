import numpy as np
import pickle
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

# Load embeddings
with open("embeddings.pkl", "rb") as f:
    documents, doc_embeddings = pickle.load(f)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(query, top_k=3):
    query_embedding = model.encode(query)

    scores = [
        cosine_similarity(query_embedding, doc_emb)
        for doc_emb in doc_embeddings
    ]

    top_indices = np.argsort(scores)[-top_k:][::-1]

    return [documents[i] for i in top_indices]
