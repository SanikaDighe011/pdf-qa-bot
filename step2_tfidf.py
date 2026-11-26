from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Three sentences. The first two mean the SAME thing.
sentences = [
    "How do I reset my password?",
    "Steps to change account login credentials",
    "The weather is sunny today",
]

tfidf = TfidfVectorizer()
matrix = tfidf.fit_transform(sentences)

# cosine_similarity tells us how similar every pair is (0 to 1)
print(cosine_similarity(matrix).round(2))