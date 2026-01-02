import pandas as pd
import pickle
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Load dataset
data = pd.read_csv("dataset.csv")

# Safety check
print(data.head())
print(data['sentiment'].value_counts())


# Split data
X = data["text"]
y = data["sentiment"]

# Convert text to numbers
vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1,2),
    min_df=1
)

X_vectorized = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Train model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Calculate accuracy
print("Model trained and saved successfully")



# Save model and vectorizer
with open("sentiment.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model trained and saved successfully")
