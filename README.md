# CodeAlpha_SentimentAnalysis - NLP Sentiment Analysis

CodeAlpha Data Analytics Internship (M1) | Task 4  
Author: Rohit Prajapati (RohitxPrajapati) | B.Tech CSE (Data Science & AI)

## Overview
Sentiment Analysis on Women's E-Commerce Clothing Reviews (Kaggle: nicapotato/womens-ecommerce-clothing-reviews) combining:
1. Lexicon scoring with VADER (Positive, Neutral, Negative polarity).
2. Rating vs. sentiment mismatch checks (flagging 1-2 star reviews with high positive compound score).
3. Supervised ML baseline using TF-IDF + Logistic Regression evaluated with classification report and confusion matrix.

## How to Run
1. Place `Womens Clothing E-Commerce Reviews.csv` in `data/`.
2. Run: `pip install -r requirements.txt` and `python sentiment_analysis.py`.

Outputs are saved to `data/sentiment_results.csv` and `visuals/`.
