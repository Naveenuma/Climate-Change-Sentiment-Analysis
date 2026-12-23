
import pandas as pd

file_path = r"C:\Users\NAVEEN KUMAR V\Downloads\The Climate Change Twitter Dataset.csv"

minimum = float("inf")
maximum = float("-inf")
total = 0

for chunk in pd.read_csv(
    file_path,
    usecols=["sentiment"],
    chunksize=200000
):
    scores = pd.to_numeric(chunk["sentiment"], errors="coerce").dropna()

    if len(scores):
        minimum = min(minimum, scores.min())
        maximum = max(maximum, scores.max())
        total += len(scores)

print("Valid sentiment scores:", total)
print("Minimum sentiment score:", minimum)
print("Maximum sentiment score:", maximum)
