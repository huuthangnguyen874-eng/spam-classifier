import pandas as pd
import joblib
from preprocess import clean_text
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# Load model + vectorizer
model = joblib.load("../models/model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

# Load data
df = pd.read_csv("../data/spam.csv", encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'text']

# Clean text
df['text'] = df['text'].apply(clean_text)

# Transform
X = vectorizer.transform(df['text'])
y = df['label']

# CHIA TRAIN / TEST (QUAN TRỌNG)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Predict trên TEST thôi
y_pred = model.predict(X_test)

# Evaluate
print(classification_report(y_test, y_pred))