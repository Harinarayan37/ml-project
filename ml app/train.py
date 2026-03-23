import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# dummy dataset
data = {
    "area": [1000, 1500, 2000, 2500],
    "price": [200000, 300000, 400000, 500000]
}

df = pd.DataFrame(data)

X = df[["area"]]
y = df["price"]

model = LinearRegression()
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved!")