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


def label_vader(score: float) -> str:
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def label_rating(rating: int) -> str:
    if rating >= 4:
        return "Positive"
    if rating <= 2:
        return "Negative"
    return "Neutral"


def main() -> None:
    df = pd.read_csv(DATA_PATH, index_col=0).drop_duplicates().copy()
    df["Title"] = df["Title"].fillna("")
    df["Review Text"] = df["Review Text"].fillna("")
    df["Department Name"] = df["Department Name"].fillna("Unknown")
    df["full_text"] = (df["Title"] + " " + df["Review Text"]).str.strip()
    df["clean_text"] = df["full_text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].copy()

    analyzer = SentimentIntensityAnalyzer()
    df["vader_compound"] = df["full_text"].apply(lambda x: analyzer.polarity_scores(x)["compound"])
    df["vader_sentiment"] = df["vader_compound"].apply(label_vader)
    df["rating_sentiment"] = df["Rating"].apply(label_rating)
    df.to_csv("data/sentiment_results.csv", index=False)

    print("VADER Sentiment Distribution (%):\n", (df["vader_sentiment"].value_counts(normalize=True) * 100).round(2))
    mismatch = df[(df["Rating"] <= 2) & (df["vader_compound"] >= 0.5)]
    print(f"Low-rating (<=2) with high positive VADER (>=0.5): {len(mismatch)}")

    order = ["Positive", "Neutral", "Negative"]
    palette = {"Positive": "#2f855a", "Neutral": "#a0aec0", "Negative": "#c53030"}
    plt.figure(figsize=(7, 4.5))
    sns.countplot(data=df, x="vader_sentiment", hue="vader_sentiment", order=order, palette=palette, legend=False)
    plt.title("VADER Sentiment Distribution")
    plt.xlabel("VADER Sentiment")
    plt.ylabel("Review Count")
    plt.tight_layout()
    plt.savefig("visuals/sentiment_distribution.png", dpi=200)
    plt.close()

    dept_df = df[df["Department Name"] != "Unknown"]
    dept_pct = pd.crosstab(dept_df["Department Name"], dept_df["vader_sentiment"], normalize="index") * 100
    dept_pct = dept_pct.reindex(columns=order, fill_value=0)
    dept_pct.plot(kind="barh", stacked=True, color=["#2f855a", "#cbd5e0", "#c53030"], figsize=(9, 4.8))
    plt.title("Sentiment Share by Product Department (%)")
    plt.xlabel("Share (%)")
    plt.ylabel("Department Name")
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
