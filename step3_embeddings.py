from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Same 3 sentences as before
sentences = [
    "How do I reset my password?",
    "Steps to change account login credentials",
    "The weather is sunny today",
]

# Load the meaning-understanding model (downloads ~90 MB the first time)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Turn sentences into vectors
vectors = model.encode(sentences)

print("Shape:", vectors.shape)      # (3, 384) = 3 sentences, 384 numbers each
print(cosine_similarity(vectors).round(2))