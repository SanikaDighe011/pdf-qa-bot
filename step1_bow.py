# Import the tool that counts words
from sklearn.feature_extraction.text import CountVectorizer

# Our 3 small example sentences
docs = [
    "I love machine learning",
    "Machine learning is fun",
    "I enjoy cooking pasta",
]

# Create the counter
bow = CountVectorizer()

# Learn the word list, then turn each sentence into numbers
matrix = bow.fit_transform(docs)

# Show the word list (these are the columns)
print(bow.get_feature_names_out())

# Show the numbers (each row = one sentence)
print(matrix.toarray())