
import pandas as pd

file_path = r"C:\Users\NAVEEN KUMAR V\Downloads\The Climate Change Twitter Dataset.csv"

total = 0
valid = 0

print("Checking dataset...")

for chunk in pd.read_csv(
    file_path,
    usecols=["lat", "lng"],
    chunksize=200000
):
    total += len(chunk)

    valid += (
        chunk["lat"].notna() &
        chunk["lng"].notna()
    ).sum()

print("\nDATASET COORDINATE REPORT")
print("Total tweets:", total)
print("Tweets with coordinates:", valid)
print("Tweets without coordinates:", total - valid)
print("Percentage with coordinates:", round(valid / total * 100, 2), "%")
