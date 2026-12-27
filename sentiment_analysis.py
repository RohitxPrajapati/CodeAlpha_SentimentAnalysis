import re
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

DATA_PATH = Path("data/Womens Clothing E-Commerce Reviews.csv")
Path("data").mkdir(exist_ok=True)
Path("visuals").mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def rating_to_label(rating: int) -> str:
    if rating >= 4:
        return "Positive"
    return "Neutral" if rating == 3 else "Negative"


def vader_label(score: float) -> str:
    if score >= 0.05:
        return "Positive"
    return "Negative" if score <= -0.05 else "Neutral"


def main() -> None:
    df = pd.read_csv(DATA_PATH, index_col=0).drop_duplicates().copy()
    df["Title"] = df["Title"].fillna("")
    df["Review Text"] = df["Review Text"].fillna("")
    df["Department Name"] = df["Department Name"].fillna("Unknown")
    df["full_text"] = (df["Title"] + " " + df["Review Text"]).str.strip()
    df = df[df["full_text"].str.len() > 0].copy()
    df["clean_text"] = df["full_text"].apply(clean_text)

    analyzer = SentimentIntensityAnalyzer()
    df["vader_compound"] = df["full_text"].apply(lambda x: analyzer.polarity_scores(x)["compound"])
    df["vader_sentiment"] = df["vader_compound"].apply(vader_label)
    df["rating_sentiment"] = df["Rating"].apply(rating_to_label)

    print("VADER Sentiment (%):\n", df["vader_sentiment"].value_counts(normalize=True).mul(100).round(2))
    print("\nRating vs VADER (%):\n", pd.crosstab(df["rating_sentiment"], df["vader_sentiment"], normalize="index").mul(100).round(1))
    mismatches = df[(df["Rating"] <= 2) & (df["vader_compound"] >= 0.5)]
    print(f"\nLow-rating (1-2 star) reviews with high VADER score (>=0.5): {len(mismatches)}")
    df.to_csv("data/sentiment_results.csv", index=False)

    order = ["Positive", "Neutral", "Negative"]
    plt.figure(figsize=(7, 4.5))
    sns.countplot(data=df, x="vader_sentiment", order=order, palette=["#2f855a", "#a0aec0", "#c53030"])
    plt.title("VADER Sentiment Distribution")
    plt.tight_layout()
    plt.savefig("visuals/sentiment_distribution.png", dpi=200)
    plt.close()

    dept_df = df[df["Department Name"] != "Unknown"]
    dept_pct = pd.crosstab(dept_df["Department Name"], dept_df["vader_sentiment"], normalize="index") * 100
    dept_pct[order].plot(kind="barh", stacked=True, color=["#2f855a", "#cbd5e0", "#c53030"], figsize=(9, 4.8))
    plt.title("Sentiment Share by Product Department (%)")
    plt.tight_layout()
    plt.savefig("visuals/department_sentiment.png", dpi=200)
    plt.close()

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["rating_sentiment"], test_size=0.2, random_state=42, stratify=df["rating_sentiment"]
    )
    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(vec.fit_transform(X_train), y_train)
    y_pred = clf.predict(vec.transform(X_test))

    print("\nTF-IDF + Logistic Regression Report:\n", classification_report(y_test, y_pred, digits=3))
    cm = confusion_matrix(y_test, y_pred, labels=order)
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=order).plot(cmap="Blues")
    plt.title("TF-IDF + Logistic Regression Confusion Matrix")
    plt.tight_layout()
    plt.savefig("visuals/confusion_matrix.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
