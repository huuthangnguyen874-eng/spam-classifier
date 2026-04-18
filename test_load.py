import pandas as pd

df = pd.read_csv("data/spam.csv", encoding='latin-1')

# Giữ lại 2 cột cần thiết
df = df[['v1', 'v2']]

# Đổi tên cột cho dễ hiểu
df.columns = ['label', 'text']

print(df.head())