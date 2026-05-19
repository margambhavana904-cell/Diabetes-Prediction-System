from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load dataset
data = pd.read_csv("static/diabetes.csv")

# Features and target
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Create Graph
plt.figure(figsize=(6,4))
data["Outcome"].value_counts().plot(kind='bar')
plt.title("Diabetes Prediction Count")
plt.xlabel("Outcome")
plt.ylabel("Count")
plt.savefig("static/graph.png")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    values = [
        float(request.form['pregnancies']),
        float(request.form['glucose']),
        float(request.form['bp']),
        float(request.form['skin']),
        float(request.form['insulin']),
        float(request.form['bmi']),
        float(request.form['dpf']),
        float(request.form['age'])
    ]

    prediction = model.predict([values])

    if prediction[0] == 1:
        result = "Patient is Likely to Have Diabetes"
    else:
        result = "Patient is NOT Likely to Have Diabetes"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)