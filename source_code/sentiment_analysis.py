
import pandas as pd
import os

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("dataset/twitter_sentiment_data.csv")

# Remove missing messages and labels
df = df.dropna(subset=["message", "sentiment"])

# -------------------------------
# 1. VADER SENTIMENT ANALYSIS
# -------------------------------

analyzer = SentimentIntensityAnalyzer()

def vader_sentiment(text):
    score = analyzer.polarity_scores(str(text))["compound"]

    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"

df["vader_sentiment"] = df["message"].apply(vader_sentiment)

print("\nVADER Sentiment Results:")
print(df["vader_sentiment"].value_counts())

# -------------------------------
# 2. MACHINE LEARNING
# -------------------------------

# Use cleaned tweets created during preprocessing
clean_df = pd.read_csv("outputs/cleaned_tweets.csv")

X = clean_df["cleaned_message"].fillna("")
y = clean_df["sentiment"]

# Convert text into numerical features
vectorizer = TfidfVectorizer(max_features=5000)
X_tfidf = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict sentiment
y_pred = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nMachine Learning Results:")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -------------------------------
# 3. SAVE RESULTS
# -------------------------------

df["ml_sentiment"] = model.predict(
    vectorizer.transform(
        clean_df["cleaned_message"].fillna("")
    )
)

os.makedirs("outputs", exist_ok=True)

df.to_csv("outputs/sentiment_results.csv", index=False)

print("\nSentiment analysis completed!")
print("Results saved in outputs/sentiment_results.csv")
