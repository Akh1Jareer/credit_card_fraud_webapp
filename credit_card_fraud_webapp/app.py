from flask import Flask, render_template, request
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

app = Flask(__name__)

data = {
    "Amount": [120,450,75,900,60,1500,200,80,2500,100,700,50,1800,300,90,2200,130,600,70,3500],
    "Transaction_Hour": [14,16,10,13,11,2,15,9,3,12,18,10,1,17,8,4,13,15,11,2],
    "Previous_Transactions": [10,15,8,12,20,2,14,18,1,16,10,22,3,13,19,2,17,11,21,1],
    "Fraud": [0,0,0,0,0,1,0,0,1,0,0,0,1,0,0,1,0,0,0,1]
}
df = pd.DataFrame(data)

X = df[["Amount", "Transaction_Hour", "Previous_Transactions"]]
y = df["Fraud"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))

@app.route("/", methods=["GET", "POST"])
def home():
    values = {"amount":"1800", "hour":"2", "previous":"2"}
    prediction = None
    confidence = None
    error = None

    if request.method == "POST":
        values = {
            "amount": request.form.get("amount",""),
            "hour": request.form.get("hour",""),
            "previous": request.form.get("previous","")
        }
        try:
            transaction = pd.DataFrame({
                "Amount": [float(values["amount"])],
                "Transaction_Hour": [float(values["hour"])],
                "Previous_Transactions": [float(values["previous"])]
            })
            prediction = int(model.predict(transaction)[0])
            confidence = float(model.predict_proba(transaction)[0][prediction]) * 100
        except (ValueError, TypeError):
            error = "Please enter valid numeric values."

    return render_template("index.html", values=values, prediction=prediction,
                           confidence=confidence, accuracy=accuracy, error=error)

if __name__ == "__main__":
    app.run(debug=True)
