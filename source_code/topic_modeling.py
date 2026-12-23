
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from wordcloud import WordCloud
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load cleaned tweets
df = pd.read_csv("outputs/cleaned_tweets.csv")

texts = df["cleaned_message"].fillna("")

# Convert text into word frequency matrix
vectorizer = CountVectorizer(
    max_features=5000,
    min_df=5,
    max_df=0.90
)

X = vectorizer.fit_transform(texts)

# Train LDA model with 6 topics
lda = LatentDirichletAllocation(
    n_components=6,
    random_state=42,
    max_iter=10,
    learning_method="batch"
)

lda.fit(X)

# Display topics
words = vectorizer.get_feature_names_out()

print("\nCLIMATE CHANGE - LDA TOPICS\n")

for topic_index, topic in enumerate(lda.components_):
    top_indices = topic.argsort()[-10:][::-1]
    top_words = [words[i] for i in top_indices]

    print(f"Topic {topic_index + 1}: {', '.join(top_words)}")

# Create word clouds
for topic_index, topic in enumerate(lda.components_):
    top_indices = topic.argsort()[-30:][::-1]

    topic_words = {
        words[i]: topic[i]
        for i in top_indices
    }

    wordcloud = WordCloud(
        width=1000,
        height=600,
        background_color="white"
    ).generate_from_frequencies(topic_words)

    plt.figure(figsize=(10, 6))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"Climate Change - Topic {topic_index + 1}")

    plt.savefig(
        f"outputs/topic_{topic_index + 1}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

print("\nLDA Topic Modeling Completed!")
print("Topic word clouds saved in outputs folder.")

