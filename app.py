from flask import Flask, render_template, request, redirect, url_for, session
import joblib
import numpy as np
import tensorflow as tf
from tensorflow import keras
import json
import pandas as pd
from PIL import Image
import csv
import os
import re


app = Flask(__name__)
app.secret_key = 'secret123'
crop_model = joblib.load(r"C:\Users\manisha dhangar\OneDrive\Desktop\AgroAI\model\crop_rf_model.joblib")

@app.route('/')
def home():
    return render_template('dashboard.html', lang=session.get('lang', 'en'))


@app.route('/crop', methods=['GET', 'POST'])
def crop_recommendation():
    prediction = None
    if request.method == 'POST':
        try:
            N = float(request.form['N'])
            P = float(request.form['P'])
            K = float(request.form['K'])
            temperature = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            ph = float(request.form['ph'])
            rainfall = float(request.form['rainfall'])

            # ✅ make sure it’s 2D array
            input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

            # ✅ predict
            prediction = crop_model.predict(input_data)[0]  
            print("✅ Crop Prediction:", prediction)

        except Exception as e:
            import traceback
            print("❌ Error:", e)
            traceback.print_exc()
            prediction = "Invalid input"

    return render_template('crop_recommendation.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
