import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load dataset
data = pd.read_csv("dataset.csv")

# Encode categorical data
le_item = LabelEncoder()
le_color = LabelEncoder()
le_location = LabelEncoder()

data["item_type"] = le_item.fit_transform(data["item_type"])
data["color"] = le_color.fit_transform(data["color"])
data["location"] = le_location.fit_transform(data["location"])

X = data[["item_type","color","location"]]
y = data["label"]

# Train model
model = DecisionTreeClassifier()
model.fit(X,y)

# Save model
pickle.dump((model,le_item,le_color,le_location),open("model.pkl","wb"))

print("Model trained and saved!")