import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # aman dijalankan dari mana pun
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

train = pd.read_csv("data/processed/train.csv")
valid = pd.read_csv("data/processed/valid.csv")
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
clf = LogisticRegression(max_iter=1000)
clf.fit(vec.fit_transform(train["text"]), train["HS"])
print("F1 validation baseline:",
      f1_score(valid["HS"], clf.predict(vec.transform(valid["text"]))))
