from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load a semantic embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

def semantic_similarity(text1, text2):
    embeddings = model.encode([text1, text2], normalize_embeddings=True)
    return float(embeddings[0] @ embeddings[1])

text1 = "has leaf"
text2 = "has root"

score = semantic_similarity(text1, text2)

print(f"Cosine similarity: {score:.3f}")