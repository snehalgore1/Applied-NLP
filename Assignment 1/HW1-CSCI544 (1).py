import pandas as pd
import numpy as np
import nltk
nltk.download('wordnet')
nltk.download('stopwords')
import re
from bs4 import BeautifulSoup
import warnings
from bs4 import MarkupResemblesLocatorWarning

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)
pd.set_option('display.max_colwidth', None)

df = pd.read_csv("data.tsv", sep="\t", on_bad_lines="skip")

df["star_rating"] = pd.to_numeric(df["star_rating"], errors="coerce")
df = df.dropna(subset=["star_rating"])
df["star_rating"] = df["star_rating"].astype(int)

df = df[['review_body', 'star_rating']]

df[['review_body', 'star_rating']].sample(3, random_state=42)

 # Create sentiment labels
def sentiment(rating):
    if rating > 3:
        return 1      # Positive
    elif rating <= 2:
        return 0      # Negative
    else:
        return -1     # Neutral

df["sentiment"] = df["star_rating"].apply(sentiment)

# Count each class
positive_reviews = (df["sentiment"] == 1).sum()
negative_reviews = (df["sentiment"] == 0).sum()
neutral_reviews  = (df["sentiment"] == -1).sum()

print(f"Positive reviews: {positive_reviews}")
print(f"Negative reviews: {negative_reviews}")
print(f"Neutral reviews: {neutral_reviews}")

df_binary = df[df["sentiment"] != -1]

positive_df = df_binary[df_binary["sentiment"] == 1].sample(n=100000, random_state=42)
negative_df = df_binary[df_binary["sentiment"] == 0].sample(n=100000, random_state=42)

df_sampled = pd.concat([positive_df, negative_df])

df_sampled["sentiment"] = df_sampled["sentiment"].astype(int)

df_sampled["review_body"] = df_sampled["review_body"].fillna("")
avg_len_before_clean = df_sampled["review_body"].str.len().mean()
print(f"Average length before cleaning: {avg_len_before_clean:.2f}")

# !pip install contractions

import re
import pandas as pd
from bs4 import BeautifulSoup

def expand_contractions(text):
    contractions_dict = {
        "can't": "cannot", "won't": "will not", "don't": "do not",
        "didn't": "did not", "isn't": "is not", "aren't": "are not",
        "wasn't": "was not", "weren't": "were not", "hasn't": "has not",
        "haven't": "have not", "hadn't": "had not", "couldn't": "could not",
        "shouldn't": "should not", "wouldn't": "would not", "i'm": "i am",
        "they're": "they are", "it's": "it is", "that's": "that is",
        "there's": "there is", "what's": "what is"
    }

    for contraction, expanded in contractions_dict.items():
        text = re.sub(r"\b" + contraction + r"\b", expanded, text)
    return text

def clean_df(text):
    if pd.isna(text):
        return ""

    # lowercase
    text = text.lower()
    # remove HTML
    text = BeautifulSoup(text, "html.parser").get_text()
    # remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    # remove non-alphabetical characters
    text = re.sub(r"[^a-z\s]", " ", text)
    # remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    text = expand_contractions(text)
    return text

df_sampled["clean_review_body"] = df_sampled["review_body"].apply(clean_df)

avg_len_after_clean = df_sampled["clean_review_body"].str.len().mean()
print(f"Average length after cleaning: {avg_len_after_clean:.4f}")

from nltk.corpus import stopwords

avg_len_before_prep = df_sampled["clean_review_body"].str.len().mean()
print(f"Average length before preprocessing: {avg_len_before_prep:.4f}")

stop_words = set(stopwords.words('english'))
def remove_stopwords(text):
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)
df_sampled["processed_review_body"] = df_sampled["clean_review_body"].apply(remove_stopwords)

from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()

def lemmatize_text(text):
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

df_sampled["processed_review_body"] = df_sampled["processed_review_body"].apply(lemmatize_text)

avg_len_after_prep = df_sampled["processed_review_body"].str.len().mean()

print(f"Average length after preprocessing: {avg_len_after_prep:.4f}")

from sklearn.feature_extraction.text import CountVectorizer

X = df_sampled["processed_review_body"]
y = df_sampled["sentiment"]

vectorizer = CountVectorizer(ngram_range=(2, 2))
X_bigram = vectorizer.fit_transform(X)

from sklearn.model_selection import train_test_split

X_train_bigrams, X_test_bigrams, y_train, y_test = train_test_split(
    X_bigram, y, test_size=0.2, random_state=42
)

from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

perceptron = Perceptron(random_state=42)
perceptron.fit(X_train_bigrams, y_train)
y_train_pred = perceptron.predict(X_train_bigrams)
y_test_pred  = perceptron.predict(X_test_bigrams)

# Training metrics
train_acc = accuracy_score(y_train, y_train_pred)
train_prec = precision_score(y_train, y_train_pred)
train_rec = recall_score(y_train, y_train_pred)
train_f1 = f1_score(y_train, y_train_pred)

# Testing metrics
test_acc = accuracy_score(y_test, y_test_pred)
test_prec = precision_score(y_test, y_test_pred)
test_rec = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)

print(f"Perceptron Training Accuracy: {train_acc:.4f}")
print(f"Perceptron Training Precision: {train_prec:.4f}")
print(f"Perceptron Training Recall: {train_rec:.4f}")
print(f"Perceptron Training F1-score: {train_f1:.4f}")

print(f"Perceptron Testing Accuracy: {test_acc:.4f}")
print(f"Perceptron Testing Precision: {test_prec:.4f}")
print(f"Perceptron Testing Recall: {test_rec:.4f}")
print(f"Perceptron Testing F1-score: {test_f1:.4f}")

from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

svm_model = LinearSVC(random_state=42)
svm_model.fit(X_train_bigrams, y_train)

y_train_pred_svm = svm_model.predict(X_train_bigrams)
y_test_pred_svm  = svm_model.predict(X_test_bigrams)

# Training metrics
train_acc = accuracy_score(y_train, y_train_pred_svm)
train_prec = precision_score(y_train, y_train_pred_svm)
train_rec = recall_score(y_train, y_train_pred_svm)
train_f1 = f1_score(y_train, y_train_pred_svm)

# Testing metrics
test_acc = accuracy_score(y_test, y_test_pred_svm)
test_prec = precision_score(y_test, y_test_pred_svm)
test_rec = recall_score(y_test, y_test_pred_svm)
test_f1 = f1_score(y_test, y_test_pred_svm)

print(f"SVM Training Accuracy: {train_acc:.4f}")
print(f"SVM Training Precision: {train_prec:.4f}")
print(f"SVM Training Recall: {train_rec:.4f}")
print(f"SVM Training F1-score: {train_f1:.4f}")

print(f"SVM Testing Accuracy: {test_acc:.4f}")
print(f"SVM Testing Precision: {test_prec:.4f}")
print(f"SVM Testing Recall: {test_rec:.4f}")
print(f"SVM Testing F1-score: {test_f1:.4f}")

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

logreg = LogisticRegression(
    random_state=42,
    max_iter=1000,
    n_jobs=-1
)

logreg.fit(X_train_bigrams, y_train)

y_train_pred = logreg.predict(X_train_bigrams)
y_test_pred  = logreg.predict(X_test_bigrams)

# Training metrics
train_acc = accuracy_score(y_train, y_train_pred)
train_prec = precision_score(y_train, y_train_pred)
train_rec = recall_score(y_train, y_train_pred)
train_f1 = f1_score(y_train, y_train_pred)

# Testing metrics
test_acc = accuracy_score(y_test, y_test_pred)
test_prec = precision_score(y_test, y_test_pred)
test_rec = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)

print(f"Logistic Regression Training Accuracy: {train_acc:.4f}")
print(f"Logistic Regression Training Precision: {train_prec:.4f}")
print(f"Logistic Regression Training Recall: {train_rec:.4f}")
print(f"Logistic Regression Training F1-score: {train_f1:.4f}")

print(f"Logistic Regression Testing Accuracy: {test_acc:.4f}")
print(f"Logistic Regression Testing Precision: {test_prec:.4f}")
print(f"Logistic Regression Testing Recall: {test_rec:.4f}")
print(f"Logistic Regression Testing F1-score: {test_f1:.4f}")

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

nb_model = MultinomialNB()
nb_model.fit(X_train_bigrams, y_train)

y_train_pred = nb_model.predict(X_train_bigrams)
y_test_pred  = nb_model.predict(X_test_bigrams)

# Training metrics
train_acc = accuracy_score(y_train, y_train_pred)
train_prec = precision_score(y_train, y_train_pred)
train_rec = recall_score(y_train, y_train_pred)
train_f1 = f1_score(y_train, y_train_pred)

# Testing metrics
test_acc = accuracy_score(y_test, y_test_pred)
test_prec = precision_score(y_test, y_test_pred)
test_rec = recall_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred)

print(f"Naive Bayes Training Accuracy: {train_acc:.4f}")
print(f"Naive Bayes Training Precision: {train_prec:.4f}")
print(f"Naive Bayes Training Recall: {train_rec:.4f}")
print(f"Naive Bayes Training F1-score: {train_f1:.4f}")

print(f"Naive Bayes Testing Accuracy: {test_acc:.4f}")
print(f"Naive Bayes Testing Precision: {test_prec:.4f}")
print(f"Naive Bayes Testing Recall: {test_rec:.4f}")
print(f"Naive Bayes Testing F1-score: {test_f1:.4f}")