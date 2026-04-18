import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
from preprocess import clean_text

# Load data
df = pd.read_csv("../data/spam.csv", encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'text']

# Clean text
df['text'] = df['text'].apply(clean_text)

# Vectorize (NÂNG CẤP)
vectorizer = TfidfVectorizer(
    ngram_range=(1,2),      # hiểu cụm từ
    min_df=2,               # bỏ từ hiếm
    stop_words='english'    # bỏ từ vô nghĩa
)

X = vectorizer.fit_transform(df['text'])
y = df['label']

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model (FIX LỖI + NÂNG CẤP)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate (THÊM)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model (SỬA PATH CHO ĐÚNG)
joblib.dump(model, "../models/model.pkl")
joblib.dump(vectorizer, "../models/vectorizer.pkl")

print("Training completed!")