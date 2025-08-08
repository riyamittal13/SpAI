# import streamlit as st
# import numpy as np
# import joblib
# from tensorflow.keras.models import load_model

# # Load saved model and tools
# model = load_model("spai_model.keras")
# scaler = joblib.load("scaler.pkl")
# label_encoder = joblib.load("label_encoder.pkl")

# # Streamlit UI
# st.set_page_config(page_title="SpAI – Satellite Anomaly Detector", layout="centered")
# st.title("🛰 SpAI – Satellite Performance & Anomaly Intelligence")
# st.markdown("This app predicts whether a satellite telemetry log is *Normal* or *Anomaly* using a deep learning model.")

# st.subheader("📥 Enter Telemetry Data")

# # Example: 10 input features (adjust as per your real data)
# # feature_names = [f"Feature {i+1}" for i in range(scaler.mean_.shape[0])]
# # Use actual telemetry feature names (must match training data)
# feature_names = [
#     "Battery_Voltage", "Solar_Panel_Current", "Power_Temperature", 
#     "Transmitter_Power", "Attitude_Control", "Gyroscope_X", 
#     "Gyroscope_Y", "Gyroscope_Z", "Magnetometer_X", "Magnetometer_Y"
# ]

# user_input = []
# for fname in feature_names:
#     val = st.number_input(fname, format="%.4f")
#     user_input.append(val)

# # Predict button
# if st.button("🚀 Predict"):
#     # Preprocess input
#     input_array = np.array(user_input).reshape(1, -1)
#     scaled_input = scaler.transform(input_array)

#     # Predict
#     prediction_probs = model.predict(scaled_input)
#     predicted_class = np.argmax(prediction_probs, axis=1)[0]
#     predicted_label = label_encoder.inverse_transform([predicted_class])[0]
#     confidence = prediction_probs[0][predicted_class]

#     # Display results
#     # if predicted_label == "Anomaly" or predicted_class == 1:
#     #     st.error(f"❗ Predicted: Anomaly (Confidence: {confidence:.2f})")
#     if predicted_label == "Anomaly" or predicted_class == 1:
#         st.error(f"❗ Predicted: Anomaly (Confidence: {confidence:.2f})")

#         # Precaution suggestions based on statistical clues
#         st.warning("🛠 Suggested Precautions:")
#         st.markdown("""
#         - 🔍 *Check for signal bias or offset* — input mean might be unusually high or low.
#         - 📈 *High variance* — inspect for instability or sensor malfunction.
#         - 📉 *Standard deviation too high* — noise spikes or external interference possible.
#         - ↔ *Skewed data distribution* — may indicate telemetry corruption or drift.
#         - 🧪 *Cross-check sensors* — run diagnostics on related subsystems.
#         """)
#     else:
#         st.success(f"✅ Predicted: Normal (Confidence: {confidence:.2f})")

# st.markdown("---")
# st.markdown("Built with ❤ by Riya Mittal")

# import streamlit as st
# import numpy as np
# import joblib
# from tensorflow import keras

# # Load your Keras model
# model = keras.models.load_model("spai_model.keras")

# # Load your scaler and label encoder
# scaler = joblib.load("scaler.pkl")
# label_encoder = joblib.load("label_encoder.pkl")

# st.set_page_config(page_title="SPAI - Satellite Performance & Anomaly Intelligence", layout="centered")
# st.title("🚀 SPAI - Satellite Performance & Anomaly Intelligence System")
# st.markdown("Enter telemetry log features to detect anomalies:")

# # # Collect inputs for 19 features with stable state
# # input_data = {}
# # for i in range(1, 20):
# #     input_data[f"Feature_{i}"] = st.number_input(f"Feature {i}", key=f"feature_{i}")

# # # Convert to array and reshape
# # input_values = list(input_data.values())
# # input_array = np.array(input_values).reshape(1, -1)

# # # Predict
# # if st.button("Detect Anomaly"):
# #     # Apply scaling
# #     scaled_input = scaler.transform(input_array)

# #     # Predict
# #     prediction_encoded = model.predict(scaled_input)
# #     prediction_label = label_encoder.inverse_transform([np.argmax(prediction_encoded)])[0]

# #     st.success(f"🛰 Predicted Log Type: *{prediction_label}*")
    
# #     # Precaution suggestion (optional logic)
# #     if prediction_label.lower() == "anomaly":
# #         st.markdown("### ⚠ Suggested Precautions:")
# #         st.markdown("""
# #         - 🔍 Check for signal bias or offset — mean too high/low.  
# #         - 📈 High variance — investigate possible instability or outliers.  
# #         - 📉 Signal standard deviation too high — inspect for noise spikes.  
# #         - ↔ Data skew detected — check for distribution shifts.  
# #         - 🛠 Run satellite diagnostics or health checks.
# #         """)

# # Initialize default values in session_state
# for i in range(1, 20):
#     key = f"feature_{i}"
#     if key not in st.session_state:
#         st.session_state[key] = 0.0

# # Form for stable input collection
# with st.form("input_form"):
#     input_data = {}
#     for i in range(1, 20):
#         key = f"feature_{i}"
#         input_data[f"Feature_{i}"] = st.number_input(
#             f"Feature {i}",
#             value=st.session_state[key],
#             key=key
#         )
    
#     submitted = st.form_submit_button("Detect Anomaly")

# if submitted:
#     # Convert to array and reshape
#     input_values = list(input_data.values())
#     input_array = np.array(input_values).reshape(1, -1)

#     # Apply scaling
#     scaled_input = scaler.transform(input_array)

#     # Predict
#     prediction_encoded = model.predict(scaled_input)
#     prediction_label = label_encoder.inverse_transform([np.argmax(prediction_encoded)])[0]

#     st.success(f"🛰 Predicted Log Type: {prediction_label}")
    
#     # Precaution suggestion
#     if prediction_label.lower() == "anomaly":
#         st.markdown("### ⚠ Suggested Precautions:")
#         st.markdown("""
#         - 🔍 Check for signal bias or offset — mean too high/low.  
#         - 📈 High variance — investigate possible instability or outliers.  
#         - 📉 Signal standard deviation too high — inspect for noise spikes.  
#         - ↔ Data skew detected — check for distribution shifts.  
#         - 🛠 Run satellite diagnostics or health checks.
#         """)

# st.markdown("---")
# st.markdown("Built with ❤ by Riya Mittal")




# new
# import streamlit as st
# import numpy as np
# import joblib
# from tensorflow import keras

# st.set_page_config(page_title="SPAI - Satellite Performance & Anomaly Intelligence", layout="centered")

# # --- Cache heavy resources ---
# @st.cache_resource
# def load_model():
#     return keras.models.load_model("spai_model.keras")

# @st.cache_resource
# def load_scaler():
#     return joblib.load("scaler.pkl")

# @st.cache_resource
# def load_encoder():
#     return joblib.load("label_encoder.pkl")

# model = load_model()
# scaler = load_scaler()
# label_encoder = load_encoder()

# st.title("🚀 SPAI - Satellite Performance & Anomaly Intelligence System")
# st.markdown("Enter telemetry log features to detect anomalies:")

# # --- Initialize only once ---
# if "input_values" not in st.session_state:
#     st.session_state.input_values = [0.0] * 19  # store all features in one list

# # --- Stable form ---
# with st.form("input_form"):
#     input_data = []
#     for i in range(19):
#         value = st.number_input(
#             f"Feature {i+1}",
#             value=st.session_state.input_values[i],
#             key=f"input_feature_{i+1}"  # unique key
#         )
#         st.session_state.input_values[i] = value
#         input_data.append(value)

#     submitted = st.form_submit_button("Detect Anomaly")

# # --- Prediction ---
# if submitted:
#     input_array = np.array(input_data).reshape(1, -1)
#     scaled_input = scaler.transform(input_array)
#     prediction_encoded = model.predict(scaled_input)
#     prediction_label = label_encoder.inverse_transform([np.argmax(prediction_encoded)])[0]

#     st.success(f"🛰 Predicted Log Type: {prediction_label}")

#     if prediction_label.lower() == "anomaly":
#         st.markdown("### ⚠ Suggested Precautions:")
#         st.markdown("""
#         - 🔍 Check for signal bias or offset — mean too high/low.  
#         - 📈 High variance — investigate possible instability or outliers.  
#         - 📉 Signal standard deviation too high — inspect for noise spikes.  
#         - ↔ Data skew detected — check for distribution shifts.  
#         - 🛠 Run satellite diagnostics or health checks.
#         """)

# st.markdown("---")
# st.markdown("Built with ❤ by Riya Mittal")



# LAST
# import streamlit as st
# import numpy as np
# import joblib
# from tensorflow.keras.models import load_model

# # ------------------- PAGE CONFIG -------------------
# st.set_page_config(
#     page_title="SpAI - Satellite Performance & Anomaly Intelligence",
#     page_icon="🛰",
#     layout="centered"
# )

# st.title("🛰 SpAI - Satellite Performance & Anomaly Intelligence System")
# st.write("A Deep Learning-based NLP system for detecting anomalies from satellite telemetry communication logs.")

# # ------------------- LOAD MODEL & PREPROCESSORS -------------------
# @st.cache_resource
# def load_resources():
#     model = load_model("spai_model.keras")
#     scaler = joblib.load("scaler.pkl")
#     label_encoder = joblib.load("label_encoder.pkl")
#     return model, scaler, label_encoder

# model, scaler, label_encoder = load_resources()

# # ------------------- MULTI-STEP FORM -------------------
# steps = [
#     "Telemetry Feature 1",
#     "Telemetry Feature 2",
#     "Telemetry Feature 3",
#     "Telemetry Feature 4",
#     "Telemetry Feature 5",
#     "Telemetry Feature 6",
#     "Telemetry Feature 7",
#     "Telemetry Feature 8",
#     "Telemetry Feature 9"
# ]

# if "step" not in st.session_state:
#     st.session_state.step = 0
# if "inputs" not in st.session_state:
#     st.session_state.inputs = [""] * len(steps)

# st.subheader(f"Step {st.session_state.step + 1} of {len(steps)}")
# st.session_state.inputs[st.session_state.step] = st.text_input(
#     steps[st.session_state.step],
#     st.session_state.inputs[st.session_state.step]
# )

# col1, col2, col3 = st.columns(3)

# with col1:
#     if st.button("⬅ Previous") and st.session_state.step > 0:
#         st.session_state.step -= 1

# with col2:
#     if st.button("➡ Next") and st.session_state.step < len(steps) - 1:
#         st.session_state.step += 1

# with col3:
#     if st.button("🚀 Predict"):
#         try:
#             # Convert inputs to float
#             input_data = np.array(st.session_state.inputs, dtype=float).reshape(1, -1)

#             # Preprocess
#             scaled_data = scaler.transform(input_data)

#             # Predict
#             prediction = model.predict(scaled_data)
#             predicted_class = np.argmax(prediction, axis=1)
#             anomaly_label = label_encoder.inverse_transform(predicted_class)[0]

#             st.success(f"🛡 Prediction: *{anomaly_label}*")
#         except Exception as e:
#             st.error(f"Error: {e}")


# lasttttttttttttttttttt
# import streamlit as st
# import numpy as np
# import joblib
# from tensorflow.keras.models import load_model

# # ------------------- PAGE CONFIG -------------------
# st.set_page_config(
#     page_title="SpAI - Satellite Performance & Anomaly Intelligence",
#     page_icon="🛰",
#     layout="centered"
# )

# st.title("🛰 SpAI - Satellite Performance & Anomaly Intelligence System")
# st.write("A Deep Learning-based system for detecting anomalies from satellite telemetry communication logs.")

# # ------------------- LOAD MODEL & PREPROCESSORS -------------------
# @st.cache_resource
# def load_resources():
#     model = load_model("spai_model.keras")
#     scaler = joblib.load("scaler.pkl")
#     label_encoder = joblib.load("label_encoder.pkl")
#     return model, scaler, label_encoder

# model, scaler, label_encoder = load_resources()

# # ------------------- FEATURE NAMES -------------------
# steps = [
#     "Sampling",
#     "Duration",
#     "Len",
#     "Mean",
#     "Variance (var)",
#     "Standard Deviation (std)",
#     "Kurtosis",
#     "Skewness",
#     "Number of Peaks (n_peaks)",
#     "Smooth10_n_peaks",
#     "Smooth20_n_peaks",
#     "Diff_peaks",
#     "Diff2_peaks",
#     "Diff_var",
#     "Diff2_var",
#     "Gaps_squared",
#     "Len_weighted",
#     "Var_div_duration",
#     "Var_div_len"
# ]

# # ------------------- SESSION STATE INIT -------------------
# if "step" not in st.session_state:
#     st.session_state.step = 0
# if "inputs" not in st.session_state:
#     st.session_state.inputs = [""] * len(steps)

# # ------------------- FORM DISPLAY -------------------
# st.subheader(f"Step {st.session_state.step + 1} of {len(steps)}")
# st.session_state.inputs[st.session_state.step] = st.text_input(
#     steps[st.session_state.step],
#     st.session_state.inputs[st.session_state.step]
# )

# # ------------------- NAVIGATION BUTTONS -------------------
# col1, col2, col3 = st.columns(3)

# with col1:
#     if st.button("⬅ Previous") and st.session_state.step > 0:
#         st.session_state.step -= 1

# with col2:
#     if st.button("➡ Next") and st.session_state.step < len(steps) - 1:
#         st.session_state.step += 1

# with col3:
#     if st.button("🚀 Predict"):
#         try:
#             # Convert inputs to float
#             input_data = np.array(st.session_state.inputs, dtype=float).reshape(1, -1)

#             # Preprocess
#             scaled_data = scaler.transform(input_data)

#             # Predict
#             prediction = model.predict(scaled_data)
#             predicted_class = np.argmax(prediction, axis=1)
#             anomaly_label = label_encoder.inverse_transform(predicted_class)[0]

#             st.success(f"🛡 Prediction: {anomaly_label}")
#         except Exception as e:
#             st.error(f"Error: {e}")


# import streamlit as st
# import numpy as np
# import joblib
# from tensorflow.keras.models import load_model

# # ------------------- PAGE CONFIG -------------------
# st.set_page_config(
#     page_title="SpAI - Satellite Performance & Anomaly Intelligence",
#     page_icon="🛰",
#     layout="centered"
# )

# st.title("🛰 SpAI - Satellite Performance & Anomaly Intelligence System")
# st.write("A Deep Learning-based system for detecting anomalies from satellite telemetry communication logs.")

# # ------------------- LOAD MODEL & PREPROCESSORS -------------------
# @st.cache_resource
# def load_resources():
#     model = load_model("spai_model.keras")
#     scaler = joblib.load("scaler.pkl")
#     label_encoder = joblib.load("label_encoder.pkl")
#     return model, scaler, label_encoder

# model, scaler, label_encoder = load_resources()

# # ------------------- FEATURE NAMES -------------------
# features = [
#     "Sampling",
#     "Duration",
#     "Len",
#     "Mean",
#     "Variance (var)",
#     "Standard Deviation (std)",
#     "Kurtosis",
#     "Skewness",
#     "Number of Peaks (n_peaks)",
#     "Smooth10_n_peaks",
#     "Smooth20_n_peaks",
#     "Diff_peaks",
#     "Diff2_peaks",
#     "Diff_var",
#     "Diff2_var",
#     "Gaps_squared",
#     "Len_weighted",
#     "Var_div_duration",
#     "Var_div_len"
# ]

# # ------------------- INPUT FORM -------------------
# st.subheader("Enter all telemetry features:")

# input_values = []
# for feature in features:
#     val = st.text_input(feature, value="")
#     input_values.append(val)

# # if st.button("🚀 Predict"):
# #     if "" in input_values:
# #         st.error("⚠ Please fill all fields before predicting.")
# #     else:
# #         try:
# #             input_floats = [float(v) for v in input_values]
# #             input_array = np.array(input_floats).reshape(1, -1)
# #             scaled_data = scaler.transform(input_array)

# #             prediction = model.predict(scaled_data)
# #             predicted_class = np.argmax(prediction, axis=1)
# #             anomaly_label = label_encoder.inverse_transform(predicted_class.astype(int))[0]

# #             st.success(f"🛡 Prediction: {anomaly_label}")
# #         except ValueError:
# #             st.error("⚠ All inputs must be numeric.")
# #         except Exception as e:
# #             st.error(f"Error: {e}")

# if st.button("🚀 Predict"):
#     if "" in input_values:
#         st.error("⚠ Please fill all fields before predicting.")
#     else:
#         try:
#             input_floats = [float(v) for v in input_values]
#             input_array = np.array(input_floats).reshape(1, -1)
#             scaled_data = scaler.transform(input_array)

#             prediction = model.predict(scaled_data)
#             predicted_class = np.argmax(prediction, axis=1)

#             class_labels = {0: "normal", 1: "anomaly"}  # <-- manual mapping
#             predicted_class_int = int(predicted_class[0])
#             anomaly_label = class_labels.get(predicted_class_int, "Unknown")

#             st.success(f"🛡 Prediction: {anomaly_label}")
#         except ValueError:
#             st.error("⚠ All inputs must be numeric.")
#         except Exception as e:
#             st.error(f"Error: {e}")


# PERFECT
# import streamlit as st
# import numpy as np
# import joblib
# import pandas as pd
# from tensorflow.keras.models import load_model

# # ------------------- PAGE CONFIG -------------------
# st.set_page_config(
#     page_title="SpAI - Satellite Performance & Anomaly Intelligence",
#     page_icon="🛰",
#     layout="centered"
# )

# st.title("🛰 SpAI - Satellite Performance & Anomaly Intelligence System")
# st.write("A Deep Learning-based system for detecting anomalies from satellite telemetry communication logs.")

# # ------------------- LOAD MODEL & PREPROCESSORS -------------------
# @st.cache_resource
# def load_resources():
#     model = load_model("spai_model.keras")
#     scaler = joblib.load("scaler.pkl")
#     label_encoder = joblib.load("label_encoder.pkl")
#     precautions_df = pd.read_csv("precautions.csv")  # Load precautions CSV
#     return model, scaler, label_encoder, precautions_df

# model, scaler, label_encoder, precautions_df = load_resources()

# # Show classes neatly once at top
# st.markdown("### Label Encoder Classes:")
# mapping = {0: "normal", 1: "anomaly"}
# classes_mapped = [mapping[int(cls)] for cls in label_encoder.classes_]
# st.write(", ".join(classes_mapped))
# st.markdown("---")

# # ------------------- FEATURE NAMES -------------------
# features = [
#     "Sampling",
#     "Duration",
#     "Len",
#     "Mean",
#     "Variance (var)",
#     "Standard Deviation (std)",
#     "Kurtosis",
#     "Skewness",
#     "Number of Peaks (n_peaks)",
#     "Smooth10_n_peaks",
#     "Smooth20_n_peaks",
#     "Diff_peaks",
#     "Diff2_peaks",
#     "Diff_var",
#     "Diff2_var",
#     "Gaps_squared",
#     "Len_weighted",
#     "Var_div_duration",
#     "Var_div_len"
# ]

# # ------------------- INPUT FORM -------------------
# st.subheader("Enter all telemetry features:")

# input_values = []
# for feature in features:
#     val = st.text_input(feature, value="")
#     input_values.append(val)

# if st.button("🚀 Predict"):
#     if "" in input_values:
#         st.error("⚠ Please fill all fields before predicting.")
#     else:
#         try:
#             input_floats = [float(v) for v in input_values]
#             input_array = np.array(input_floats).reshape(1, -1)
#             scaled_data = scaler.transform(input_array)

#             # prediction = model.predict(scaled_data)
#             # predicted_class = np.argmax(prediction, axis=1)
#             # anomaly_label = label_encoder.inverse_transform(predicted_class)[0]

#             # st.success(f"🛡 Prediction: {anomaly_label}")

#             prediction = model.predict(scaled_data)
#             predicted_class = np.argmax(prediction, axis=1)[0]  # scalar 0 or 1

#             mapping = {0: "normal", 1: "anomaly"}  # map prediction number to label
#             anomaly_label = mapping[predicted_class]

#             st.success(f"🛡 Prediction: {anomaly_label}")

#             # Show precautions if available
#             precaution_text = precautions_df.loc[precautions_df['label'] == anomaly_label, 'precautions'].values
#             if precaution_text.size > 0:
#                 st.markdown("### ⚠ Suggested Precautions:")
#                 st.markdown(precaution_text[0].replace("\\n", "\n"))

#         except ValueError:
#             st.error("⚠ All inputs must be numeric.")
#         except Exception as e:
#             st.error(f"Error: {e}")

# st.markdown("---")
# st.markdown("Built with ❤ by Riya Mittal")





import streamlit as st
import numpy as np
import joblib
import pandas as pd
from tensorflow.keras.models import load_model

# ------------------- PAGE CONFIG -------------------
st.set_page_config(
    page_title="SpAI - Satellite Performance & Anomaly Intelligence",
    page_icon="🛰",
    layout="centered"
)

st.title("🛰 SpAI - Satellite Performance & Anomaly Intelligence System")
st.write("A Deep Learning-based system for detecting anomalies from satellite telemetry communication logs.")

# ------------------- LOAD MODEL & PREPROCESSORS -------------------
@st.cache_resource
def load_resources():
    model = load_model("spai_model.keras")
    scaler = joblib.load("scaler.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    precautions_df = pd.read_csv("precautions.csv")  # Load precautions CSV
    return model, scaler, label_encoder, precautions_df

model, scaler, label_encoder, precautions_df = load_resources()

# ------------------- LABEL ENCODER INFO -------------------
st.markdown("### Label Encoder Classes:")
mapping = {0: "normal", 1: "anomaly"}
classes_mapped = [mapping[int(cls)] for cls in label_encoder.classes_]
st.write(", ".join(classes_mapped))
st.markdown("---")

# ------------------- FEATURE NAMES -------------------
features = [
    "Sampling",
    "Duration",
    "Len",
    "Mean",
    "Variance (var)",
    "Standard Deviation (std)",
    "Kurtosis",
    "Skewness",
    "Number of Peaks (n_peaks)",
    "Smooth10_n_peaks",
    "Smooth20_n_peaks",
    "Diff_peaks",
    "Diff2_peaks",
    "Diff_var",
    "Diff2_var",
    "Gaps_squared",
    "Len_weighted",
    "Var_div_duration",
    "Var_div_len"
]

# ------------------- INPUT FORM -------------------
st.subheader("Enter all telemetry features:")

input_values = []
for feature in features:
    val = st.text_input(feature, value="")
    input_values.append(val)

st.markdown("")  # Add a little spacing before the button

if st.button("🚀 Predict"):
    if "" in input_values:
        st.error("⚠ Please fill all fields before predicting.")
    else:
        try:
            input_floats = [float(v) for v in input_values]
            input_array = np.array(input_floats).reshape(1, -1)
            scaled_data = scaler.transform(input_array)

            prediction = model.predict(scaled_data)
            predicted_class = np.argmax(prediction, axis=1)[0]  # scalar 0 or 1

            anomaly_label = mapping[predicted_class]

            st.success(f"🛡 Prediction: {anomaly_label}")

            # Show precautions if available
            precaution_text = precautions_df.loc[
                precautions_df['label'] == anomaly_label, 'precautions'
            ].values

            # if precaution_text.size > 0:
            #     st.markdown("### ⚠ Suggested Precautions:")
            #     # Replace literal \n with actual new lines
            #     formatted_precautions = precaution_text[0].replace("\\n", "\n")
            #     st.markdown(f"<pre style='white-space: pre-wrap;'>{formatted_precautions}</pre>", unsafe_allow_html=True)

            if precaution_text.size > 0:
                st.markdown("### ⚠ Suggested Precautions:")
                clean_text = precaution_text[0].replace("\\n", "\n\n")
                st.markdown(clean_text)


        except ValueError:
            st.error("⚠ All inputs must be numeric.")
        except Exception as e:
            st.error(f"Error: {e}")

st.markdown("---")
st.markdown("Built with ❤ by Riya Mittal")