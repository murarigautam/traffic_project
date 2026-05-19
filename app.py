from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load('traffic_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    hour = int(request.form['hour'])
    vehicle_count = int(request.form['vehicle_count'])
    weather = int(request.form['weather'])

    features = np.array([[hour, vehicle_count, weather]])

    prediction = model.predict(features)[0]

    if prediction == 0:
        result = "Low Traffic"

    elif prediction == 1:
        result = "Medium Traffic"

    else:
        result = "Heavy Traffic"

    return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)