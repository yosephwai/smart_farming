import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# load data
data = pd.read_csv("data/dataset.csv")

# pisah fitur & target
X = data[['soil_moisture', 'temperature', 'humidity']]
y = data['need_water']

# train model
model = DecisionTreeClassifier()
model.fit(X, y)

# test prediksi
hasil = model.predict([[30, 32, 70]])
print("Hasil:", hasil)

import pickle 

# Simpan Model
with open ("model/model.pkl", "wb") as f:
    pickle.dump(model, f)