
import os
import urllib.request
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

# Dataset location
FILE_PATH = r"C:\Users\NAVEEN KUMAR V\Downloads\The Climate Change Twitter Dataset.csv"

# Output folder
os.makedirs("outputs", exist_ok=True)

# Natural Earth country boundaries
URL = (
    "https://raw.githubusercontent.com/nvkelso/"
    "natural-earth-vector/master/geojson/"
    "ne_110m_admin_0_countries.geojson"
)
BOUNDARY_FILE = "outputs/countries.geojson"

print("Loading country boundaries...")

if not os.path.exists(BOUNDARY_FILE):
    urllib.request.urlretrieve(URL, BOUNDARY_FILE)

world = gpd.read_file(BOUNDARY_FILE)
world = world[["ADMIN", "geometry"]].rename(
    columns={"ADMIN": "country"}
)

# Prepare totals
country_sentiments = {}
country_scores = {}
total_rows = 0
valid_coordinates = 0
matched_rows = 0

print("Starting country-wise sentiment analysis...")

# Process the large CSV in batches
for chunk_number, chunk in enumerate(
    pd.read_csv(
        FILE_PATH,
        usecols=["lat", "lng", "sentiment"],
        chunksize=200000
    ),
    start=1
):
    total_rows += len(chunk)

    # Convert columns to numeric
    chunk["lat"] = pd.to_numeric(chunk["lat"], errors="coerce")
    chunk["lng"] = pd.to_numeric(chunk["lng"], errors="coerce")
    chunk["sentiment"] = pd.to_numeric(
        chunk["sentiment"], errors="coerce"
    )

    # Keep valid coordinates and sentiment scores
    chunk = chunk.dropna(subset=["lat", "lng", "sentiment"])

    chunk = chunk[
        chunk["lat"].between(-90, 90) &
        chunk["lng"].between(-180, 180)
    ]

    valid_coordinates += len(chunk)

    if chunk.empty:
        continue

    # Classify sentiment
    chunk["sentiment_label"] = "Neutral"
    chunk.loc[
        chunk["sentiment"] < -0.05, "sentiment_label"
    ] = "Negative"
    chunk.loc[
        chunk["sentiment"] > 0.05, "sentiment_label"
    ] = "Positive"

    # Convert coordinates into geographic points
    points = gpd.GeoDataFrame(
        chunk,
        geometry=gpd.points_from_xy(
            chunk["lng"], chunk["lat"]
        ),
        crs="EPSG:4326"
    )

    # Find the country containing each point
    joined = gpd.sjoin(
        points,
        world,
        how="inner",
        predicate="within"
    )

    matched_rows += len(joined)

    # Count sentiment categories by country
    counts = joined.groupby(
        ["country", "sentiment_label"]
    ).size().unstack(fill_value=0)

    for country, row in counts.iterrows():
        if country not in country_sentiments:
            country_sentiments[country] = {
                "Negative": 0,
                "Neutral": 0,
                "Positive": 0
            }

        for sentiment in ["Negative", "Neutral", "Positive"]:
            country_sentiments[country][sentiment] += int(
                row.get(sentiment, 0)
            )

    # Sum scores and count observations for country averages
    score_stats = joined.groupby("country")["sentiment"].agg(
        ["sum", "count"]
    )

    for country, row in score_stats.iterrows():
        if country not in country_scores:
            country_scores[country] = [0.0, 0]

        country_scores[country][0] += float(row["sum"])
        country_scores[country][1] += int(row["count"])

    print(
        f"Processed batch {chunk_number} | "
        f"Rows checked: {total_rows:,} | "
        f"Country-matched tweets: {matched_rows:,}"
    )

# Create final country report
records = []

for country, counts in country_sentiments.items():
    total = sum(counts.values())

    if total == 0:
        continue

    score_sum, score_count = country_scores[country]

    records.append({
        "Country": country,
        "Negative": counts["Negative"],
        "Neutral": counts["Neutral"],
        "Positive": counts["Positive"],
        "Total_Tweets": total,
        "Negative_Percent": counts["Negative"] / total * 100,
        "Neutral_Percent": counts["Neutral"] / total * 100,
        "Positive_Percent": counts["Positive"] / total * 100,
        "Average_Sentiment_Score": score_sum / score_count
    })

result = pd.DataFrame(records)
result = result.sort_values(
    "Total_Tweets", ascending=False
).reset_index(drop=True)

# Save country-wise CSV
csv_file = "outputs/country_wise_sentiment.csv"
result.to_csv(csv_file, index=False)

print("\nCOUNTRY-WISE SENTIMENT RESULTS")
print(result.head(20).to_string(index=False))

print("\nDATA PROCESSING SUMMARY")
print("Total rows:", f"{total_rows:,}")
print("Rows with valid coordinates and sentiment:", f"{valid_coordinates:,}")
print("Rows matched to a country:", f"{matched_rows:,}")
print("Countries identified:", len(result))

# Bar chart: Top 15 countries by tweet count
top_countries = result.head(15)

plt.figure(figsize=(12, 7))
plt.barh(
    top_countries["Country"][::-1],
    top_countries["Total_Tweets"][::-1]
)
plt.title("Top 15 Countries by Climate Change Tweets")
plt.xlabel("Number of Tweets")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig(
    "outputs/country_tweet_comparison.png",
    dpi=300
)
plt.close()

# Stacked bar chart: Sentiment percentages
plt.figure(figsize=(13, 7))

plot_data = top_countries.set_index("Country")[
    ["Negative_Percent", "Neutral_Percent", "Positive_Percent"]
]

plot_data.plot(
    kind="bar",
    stacked=True,
    figsize=(13, 7)
)

plt.title("Country-wise Climate Change Sentiment Comparison")
plt.xlabel("Country")
plt.ylabel("Sentiment Percentage (%)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Sentiment")
plt.tight_layout()
plt.savefig(
    "outputs/country_sentiment_comparison.png",
    dpi=300
)
plt.close()

# World map: Average sentiment score
world_results = world.merge(
    result,
    left_on="country",
    right_on="Country",
    how="left"
)

fig, ax = plt.subplots(figsize=(16, 9))

world_results.plot(
    column="Average_Sentiment_Score",
    cmap="RdYlGn",
    legend=True,
    ax=ax,
    missing_kwds={"color": "lightgrey", "label": "No data"}
)

ax.set_title("World Map - Average Climate Change Sentiment")
ax.set_axis_off()

plt.tight_layout()
plt.savefig(
    "outputs/country_sentiment_world_map.png",
    dpi=300
)
plt.close()

print("\nCOUNTRY ANALYSIS COMPLETED SUCCESSFULLY!")
print("CSV:", csv_file)
print("Graph 1: outputs/country_tweet_comparison.png")
print("Graph 2: outputs/country_sentiment_comparison.png")
print("Map: outputs/country_sentiment_world_map.png")
