
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load sentiment results
df = pd.read_csv("outputs/sentiment_results.csv")

sns.set_style("whitegrid")

# 1. VADER Sentiment Distribution
plt.figure(figsize=(8, 5))
sns.countplot(
    data=df,
    x="vader_sentiment",
    order=["Positive", "Negative", "Neutral"]
)
plt.title("Climate Change - VADER Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")
plt.tight_layout()
plt.savefig("outputs/vader_sentiment.png")
plt.show()

# 2. Machine Learning Sentiment Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="ml_sentiment")
plt.title("Machine Learning Sentiment Distribution")
plt.xlabel("Sentiment Label")
plt.ylabel("Number of Tweets")
plt.tight_layout()
plt.savefig("outputs/ml_sentiment.png")
plt.show()

# 3. Sentiment Comparison Heatmap

comparison = pd.crosstab(
    df["vader_sentiment"],
    df["ml_sentiment"]
)

plt.figure(figsize=(10, 6))

sns.heatmap(
    comparison,
    annot=True,
    fmt="d",
    cmap="YlGnBu",
    linewidths=0.5
)

plt.title("VADER vs Machine Learning Sentiment Comparison")
plt.xlabel("Machine Learning Sentiment")
plt.ylabel("VADER Sentiment")

plt.tight_layout()

plt.savefig(
    "outputs/sentiment_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show(block=True)

print("Sentiment Comparison Heatmap saved successfully!")