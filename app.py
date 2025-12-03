import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score

from groq import Groq
from sklearn.preprocessing import StandardScaler

# Page Configuration
st.set_page_config(
    page_title="FarmFlow AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .stHeader {
        color: #2E7D32;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Data & Model Loading (Cached) ---
@st.cache_resource
def load_data_and_model():
    # Load Dataset
    df = pd.read_csv('dataset.csv')
    
    # Preprocessing
    X = df[['nitrogen', 'phosphorus', 'potassium', 'temperature', 'humidity', 'ph', 'rainfall']]
    y = df['label']
    
    # Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
    
    # Train Model
    X_train, X_test, y_train, y_test = train_test_split(X_scaled_df, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Calculate Accuracy
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    return df, model, X_scaled_df, y, acc, scaler

@st.cache_data
def get_images():
    return pd.read_csv('images.csv')

try:
    df, model, X_scaled, y, model_accuracy, scaler = load_data_and_model()
    images_df = get_images()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# --- Helper Functions ---
def get_image_url(label):
    row = images_df[images_df['label'] == label]
    if not row.empty:
        return row['image_url'].iloc[0]
    return "https://via.placeholder.com/150?text=No+Image"

def predict_crop(n, p, k, temp, hum, ph, rain):
    # Create DataFrame for input
    input_data = pd.DataFrame([[n, p, k, temp, hum, ph, rain]],
                            columns=['nitrogen', 'phosphorus', 'potassium', 'temperature', 'humidity', 'ph', 'rainfall'])
    
    # Scale the input
    input_scaled = scaler.transform(input_data)
    input_scaled_df = pd.DataFrame(input_scaled, columns=input_data.columns)
    
    # Predict
    prediction = model.predict(input_scaled_df)[0]
    
    # Find Neighbors (Alternatives) using scaled data
    neighbors = NearestNeighbors(n_neighbors=10).fit(X_scaled)
    distances, indices = neighbors.kneighbors(input_scaled_df)
    
    nearest_labels = y.iloc[indices[0]]
    alternatives = []
    seen = set([prediction])
    
    for label in nearest_labels:
        if label not in seen:
            alternatives.append(label)
            seen.add(label)
            if len(alternatives) >= 2:
                break
                
    return prediction, alternatives

# --- Sidebar Navigation ---
# --- Sidebar (Static Info) ---
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/tractor.png", width=80)
    st.title("FarmFlow AI")
    st.markdown("### Smart Farming Solutions")
    st.info(f"Model Accuracy: {model_accuracy:.2%}")
    st.markdown("---")
    st.markdown("© 2025 FarmFlow AI")

# --- Main Navigation ---
tab1, tab2 = st.tabs(["🏠 Home", "🌾 Crop Recommendation"])

# --- Tab: Home ---
with tab1:
    st.title("🌱 Welcome to FarmFlow AI")
    st.markdown("### Empowering Agriculture with Artificial Intelligence")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.write("""
        FarmFlow AI helps farmers make informed decisions by analyzing soil and weather conditions 
        to recommend the most suitable crops. Our advanced machine learning models and AI assistant 
        are here to guide you through every step of the farming process.
        
        **Key Features:**
        - 🌾 **Precision Crop Recommendation**: Based on N, P, K, pH, and weather data.
        - 🤖 **AI Agronomist**: Instant advice on how to grow the recommended crop.
        """)
        st.success("Navigate to the 'Crop Recommendation' tab to get started!")
        
    with col2:
        st.image("https://images.unsplash.com/photo-1500937386664-56d1dfef3854?q=80&w=1000&auto=format&fit=crop", caption="Smart Farming")

# --- Tab: Crop Recommendation ---
with tab2:
    st.title("🌾 Crop Recommendation System")
    st.markdown("Enter the soil and weather conditions to get the best crop recommendation.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Soil Conditions")
        n = st.number_input("Nitrogen (N)", 0, 140, 50)
        p = st.number_input("Phosphorus (P)", 0, 145, 50)
        k = st.number_input("Potassium (K)", 0, 205, 50)
        ph = st.slider("pH Level", 0.0, 14.0, 6.5)
        
    with col2:
        st.subheader("Weather Conditions")
        temp = st.number_input("Temperature (°C)", 0.0, 50.0, 25.0)
        hum = st.number_input("Humidity (%)", 0.0, 100.0, 70.0)
        rain = st.number_input("Rainfall (mm)", 0.0, 300.0, 100.0)
        
    if st.button("Predict Best Crop"):
        try:
            with st.spinner("Analyzing data..."):
                prediction, alternatives = predict_crop(n, p, k, temp, hum, ph, rain)
                
                st.markdown("---")
                st.subheader("🎉 Recommendation Result")
                
                # Create two columns for the result layout
                res_col1, res_col2 = st.columns([1, 1])
                
                # --- Left Column: Prediction & Alternatives ---
                with res_col1:
                    st.markdown(f"### Best Crop: **{prediction.upper()}**")
                    st.image(get_image_url(prediction), use_container_width=True)
                    st.success(f"Confidence based on similar historical data.")
                    
                    if alternatives:
                        st.markdown("#### Alternative Options:")
                        alt_cols = st.columns(len(alternatives))
                        for idx, alt in enumerate(alternatives):
                            with alt_cols[idx]:
                                st.image(get_image_url(alt), width=100, caption=alt.upper())

                # --- Right Column: AI Agronomist Advice ---
                with res_col2:
                    st.markdown("### 🤖 AI Agronomist's Advice")
                    
                    prompt = f"""
                    The user has the following soil and weather conditions:
                    - Nitrogen: {n}
                    - Phosphorus: {p}
                    - Potassium: {k}
                    - Temperature: {temp}°C
                    - Humidity: {hum}%
                    - pH: {ph}
                    - Rainfall: {rain}mm
                    
                    The predicted best crop is '{prediction}'.
                    
                    Please provide a concise but helpful guide on:
                    1. Why this crop is suitable for these conditions.
                    2. Key tips for successful cultivation (sowing, watering, harvesting).
                    """
                    
                    chat_box = st.container(height=400, border=True)
                    with chat_box:
                        try:
                            client = Groq(api_key=st.secrets["GROQ_API_KEY"])
                            completion = client.chat.completions.create(
                                model="moonshotai/kimi-k2-instruct-0905",
                                messages=[
                                    {"role": "user", "content": prompt}
                                ],
                                temperature=0.6,
                                max_completion_tokens=2048,
                                top_p=1,
                                stream=True,
                                stop=None
                            )
                            
                            st.write_stream(chunk.choices[0].delta.content or "" for chunk in completion)
                            
                        except Exception as e:
                            st.error(f"Could not fetch AI advice: {e}")
                    
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
