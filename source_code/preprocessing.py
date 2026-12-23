
import pandas as pd
import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK stopwords
nltk.download("stopwords")

# Initialize tools
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Load dataset
df = pd.read_csv("dataset/twitter_sentiment_data.csv")

# Display dataset information
print("Dataset loaded successfully!")
print("Total tweets:", len(df))
print(df.head())

# Clean tweet text
def clean_tweet(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)

    words = text.split()

    # Preserve negation words for sentiment analysis
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words or word in {"not", "no", "nor"}
    ]

    return " ".join(words)

# Apply preprocessing
df["cleaned_message"] = df["message"].apply(clean_tweet)

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Save cleaned dataset
df.to_csv("outputs/cleaned_tweets.csv", index=False)

print("\nPreprocessing completed!")
print(df[["message", "cleaned_message"]].head())