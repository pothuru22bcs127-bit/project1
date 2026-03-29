import pickle
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

# Load data
with open("data/gat_refined.txt", "r", encoding="utf-8") as f:
    docs = [line.strip() for line in f if line.strip()]

# Generate embeddings
embeddings = model.encode(docs)

# Save
with open("embeddings.pkl", "wb") as f:
    pickle.dump((docs, embeddings), f)

print("✅ Embeddings saved!")
