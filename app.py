from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model,le_item,le_color,le_location = pickle.load(open("model.pkl","rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict",methods=["POST"])
def predict():

    item = request.form["item"]
    color = request.form["color"]
    location = request.form["location"]

    item = le_item.transform([item])[0]
    color = le_color.transform([color])[0]
    location = le_location.transform([location])[0]

    prediction = model.predict([[item,color,location]])

    if prediction[0] == 1:
        result = "Possible Match Found!"
    else:
        result = "No Match Found"

    return render_template("index.html",prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)