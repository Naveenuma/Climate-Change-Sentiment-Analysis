
import pandas as pd
import matplotlib.pyplot as plt
import os

print("Starting trend analysis...")

os.makedirs("outputs", exist_ok=True)

# Load sentiment results
df = pd.read_csv("outputs/sentiment_results.csv")

print("Dataset loaded:", len(df), "tweets")

# Decode Twitter tweet IDs into dates
df["tweetid"] = pd.to_numeric(df["tweetid"], errors="coerce")
df = df.dropna(subset=["tweetid", "vader_sentiment"])
df["tweetid"] = df["tweetid"].astype("int64")

df["tweet_date"] = pd.to_datetime(
    df["tweetid"].map(lambda v: (v >> 22) + 1288834974657),
    unit="ms",
    utc=True
)

df["month"] = df["tweet_date"].dt.strftime("%Y-%m")

# Count monthly sentiments
monthly = pd.crosstab(df["month"], df["vader_sentiment"])

# Select last six months
monthly = monthly.tail(6)

# Ensure all sentiment columns exist
for col in ["Negative", "Neutral", "Positive"]:
    if col not in monthly.columns:
        monthly[col] = 0

monthly = monthly[["Negative", "Neutral", "Positive"]]

# Add total
monthly["Total"] = monthly.sum(axis=1)

# Display counts
print("\nMONTHLY SENTIMENT COUNTS")
print(monthly.to_string())

# Save CSV
csv_path = "outputs/six_month_sentiment.csv"
monthly.to_csv(csv_path)
print("\nCSV saved:", os.path.abspath(csv_path))

# Plot graph
plot_data = monthly[["Negative", "Neutral", "Positive"]]
plot_percent = plot_data.div(plot_data.sum(axis=1), axis=0) * 100

plt.figure(figsize=(10, 6))

for sentiment in ["Negative", "Neutral", "Positive"]:
    plt.plot(
        plot_percent.index,
        plot_percent[sentiment],
        marker="o",
        label=sentiment
    )

plt.title("Climate Change Sentiment Trend - Six Months")
plt.xlabel("Month")
plt.ylabel("Sentiment Percentage (%)")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()

image_path = "outputs/six_month_sentiment_trend.png"
plt.savefig(image_path, dpi=300)
plt.close()

print("Graph saved:", os.path.abspath(image_path))
print("\nTREND ANALYSIS COMPLETED!")
