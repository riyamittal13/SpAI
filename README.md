🛰 SpAI - Satellite Performance & Anomaly Intelligence System

A *Deep Learning-based system* designed to detect anomalies from satellite telemetry communication logs, helping monitor satellite health and predict faults.

---

🚀 Project Overview

SpAI analyzes satellite telemetry data features to predict if the communication signals indicate *normal* operation or an *anomaly*. The system uses a deep learning model trained on real telemetry logs and provides helpful precaution suggestions for detected anomalies.

---

🛠 Tech Stack

- Python  
- Streamlit (for interactive web app UI)  
- TensorFlow / Keras (Deep Learning model)  
- scikit-learn (preprocessing & label encoding)  
- pandas (data handling)  
- joblib (model and scaler persistence)  

---

⚙ Setup Instructions (Local)

1. *Clone the repo:*  
   ```bash
   git clone https://github.com/riyamittal13/SpAI.git
   cd SpAI

2. Install dependencies
   ```bash
   pip install -r requirements.txt

3. Run the Streamlit app:
   streamlit run app.py

---

🖥 Usage

Enter the 19 telemetry feature values in the input fields on the app UI.

Click Predict to get the model's classification result:

normal or anomaly

If anomaly detected, recommended precautions will be displayed for further action.

---

📊 Model Performance Visualizations

Training & Validation Loss Curve
training_curves.png

Confusion Matrix Heatmap
confusion_matrix.png

---

⚠ Precautions

When anomalies are detected, the app provides domain-specific suggestions like:

Check for signal bias or offset mean too high/low.

High variance investigate possible instability or outliers.

Signal standard deviation too high inspect for noise spikes.

Data skew detected distribution shifts. check for

Run satellite diagnostics or health checks.

---

🌐 Deployment

The app is deployed and live here:

SpAl Live App

---

👩🏻‍💻 Author

Riya Mittal

GitHub: riyamittal13

Email: your-email@example.com

---

Built with by ❤ Riya Mittal