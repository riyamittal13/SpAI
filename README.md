SpAI – Satellite Performance & Anomaly Intelligence

🚀 Deep learning-based NLP system to detect anomalies in satellite telemetry communication logs.

🔧 Tech Stack
- Python, TensorFlow, Keras, NLTK, Pandas, Matplotlib

📁 Project Structure
- spaiapp.py: Final app script (runs locally or can be deployed)
- spai_model.keras: Trained LSTM model
- label_encoder.pkl, scaler.pkl: Preprocessing encoders
- training_curves.png, confusion_matrix.png: Visual performance
- SpAI.ipynb: Full development + experiments
- requirements.txt: All dependencies

💡 Problem Statement
To build a deep learning solution capable of detecting anomalies from structured telemetry communication logs to aid satellite monitoring systems.

📊 Model Details
- Model: LSTM-based binary classifier
- Optimizer: Adam | Loss: Binary Crossentropy
- Accuracy: 95%+ on validation set

🚀 How to Run
```bash
pip install -r requirements.txt
python spaiapp.py