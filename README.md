# Climate Change Sentiment Analysis Using Twitter Data

## 1. Project Overview

This project analyzes public discussions about climate change using Twitter data. It applies Natural Language Processing (NLP), Machine Learning, sentiment analysis, topic modelling, trend analysis and geographical analysis to understand public opinions and discussion patterns.

## 2. Project Objectives

- Clean and preprocess Twitter text data.
- Classify tweets into positive, negative and neutral sentiment.
- Apply Machine Learning for sentiment classification.
- Identify major discussion topics using Latent Dirichlet Allocation (LDA).
- Analyze sentiment trends over six months.
- Compare climate change sentiment across different countries.
- Visualize the analysis results using graphs and maps.

## 3. Technologies Used

- Python
- Pandas and NumPy
- NLTK
- Scikit-learn
- VADER Sentiment
- Matplotlib
- Seaborn
- WordCloud
- GeoPandas

## 4. Project Structure

```text
Climate Change Sentiment Analysis/
│
├── dataset/
├── outputs/
├── source_code/
│   ├── main.py
│   ├── preprocessing.py
│   ├── sentiment_analysis.py
│   ├── visualization.py
│   ├── topic_modeling.py
│   ├── trend_analysis.py
│   ├── country_analysis.py
│   ├── check_coordinates.py
│   └── check_sentiment.py
│
├── requirements.txt
└── README.md
```

## 5. Analysis Modules

1. Data Preprocessing
2. Sentiment Analysis using VADER
3. Machine Learning Sentiment Classification
4. Data Visualization
5. Topic Modelling using LDA
6. Six-Month Sentiment Trend Analysis
7. Country-Wise Sentiment Analysis

## 6. Installation

Install Python and create a virtual environment.

Install the required libraries:

```bash
pip install -r requirements.txt
```

## 7. Execution

Run the Python scripts from the project root directory using:

```bash
python source_code/preprocessing.py
python source_code/sentiment_analysis.py
python source_code/visualization.py
python source_code/topic_modeling.py
python source_code/trend_analysis.py
python source_code/country_analysis.py
```

The dataset files must be placed in the appropriate dataset folder, and the scripts must use the correct dataset paths.

## 8. Output

The project generates:

- Cleaned tweet data
- Sentiment analysis results
- Sentiment comparison graphs
- Topic modelling visualizations
- Six-month sentiment trend graph
- Country-wise sentiment results
- Country comparison graphs
- World sentiment map

## 9. Conclusion

This project demonstrates how Natural Language Processing and Machine Learning techniques can be applied to analyze climate change discussions on Twitter. It provides insights into sentiment patterns, major discussion topics, changes over time and geographical variations in climate change discussions.