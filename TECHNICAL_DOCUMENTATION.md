# FarmFlow AI - Technical Documentation

## 1. System Overview

FarmFlow AI is a web-based agricultural decision support system. It leverages Machine Learning (ML) for predictive analytics and Large Language Models (LLM) for generative advice.

### Architecture
The application follows a monolithic architecture built on **Streamlit**, which handles both the frontend UI and the backend logic.

*   **Frontend**: Streamlit (Python-based reactive UI).
*   **ML Engine**: Scikit-learn (Random Forest, Nearest Neighbors).
*   **AI Engine**: Groq API (serving the `moonshotai/kimi-k2-instruct-0905` model).
*   **Data Layer**: CSV-based storage (`dataset.csv`, `images.csv`).

---

## 2. Data Pipeline & Machine Learning

### 2.1 Dataset
The system uses a labeled dataset (`dataset.csv`) containing agricultural data with the following features:
*   **Nitrogen (N)**: Ratio of Nitrogen content in soil.
*   **Phosphorus (P)**: Ratio of Phosphorus content in soil.
*   **Potassium (K)**: Ratio of Potassium content in soil.
*   **Temperature**: Temperature in degrees Celsius.
*   **Humidity**: Relative humidity in %.
*   **pH**: pH value of the soil.
*   **Rainfall**: Rainfall in mm.
*   **Label**: The target variable (Crop Name).

### 2.2 Preprocessing
To ensure fair contribution of all features to distance-based calculations (like Nearest Neighbors), we implement **Feature Scaling**.

*   **Technique**: `StandardScaler` (Z-score normalization).
*   **Formula**: $z = (x - u) / s$
    *   Where $u$ is the mean and $s$ is the standard deviation.
*   **Why**: Features like Rainfall (0-300) have a much larger range than pH (0-14). Without scaling, distance algorithms would be biased towards Rainfall.

### 2.3 Models

#### Primary Prediction: Random Forest Classifier
*   **Purpose**: Predict the single best crop for the given conditions.
*   **Configuration**: `n_estimators=100`, `random_state=42`.
*   **Training**: The model is retrained on application startup using `st.cache_resource` to ensure performance.
*   **Accuracy**: Calculated on a 20% test split.

#### Alternative Recommendations: K-Nearest Neighbors (KNN)
*   **Purpose**: Suggest alternative crops that grow in similar conditions.
*   **Algorithm**: `NearestNeighbors`.
*   **Logic**:
    1.  The user's input vector is scaled using the fitted `StandardScaler`.
    2.  The model finds the $k=10$ nearest data points in the training set.
    3.  The labels of these neighbors are retrieved.
    4.  The system filters out the primary prediction and returns the next 2 unique crop types.

---

## 3. Application Logic (`app.py`)

### 3.1 Key Functions

*   `load_data_and_model()`:
    *   Decorated with `@st.cache_resource` to run only once.
    *   Loads CSV, fits StandardScaler, trains Random Forest, and calculates accuracy.
    *   Returns the trained artifacts for use in the session.

*   `predict_crop(n, p, k, temp, hum, ph, rain)`:
    *   Accepts raw user input.
    *   Transforms input using the global `scaler`.
    *   Queries the Random Forest model for the primary prediction.
    *   Queries the KNN model for alternatives.

*   `get_image_url(label)`:
    *   Lookups the crop image URL from `images.csv`.

### 3.2 AI Integration (Groq)
The application integrates with the Groq API to provide qualitative advice.

*   **Trigger**: Occurs immediately after a successful crop prediction.
*   **Prompt Engineering**: A dynamic prompt is constructed injecting the specific soil/weather conditions and the predicted crop.
*   **Streaming**: The response is streamed to the UI using `st.write_stream` for a responsive user experience.
*   **Error Handling**: Wrapped in `try-except` blocks to ensure the app remains functional even if the API call fails.

---

## 4. Dependencies

| Library | Purpose |
| :--- | :--- |
| `streamlit` | Web framework for the application UI. |
| `pandas` | Data manipulation and CSV I/O. |
| `scikit-learn` | ML algorithms (RandomForest, KNN) and preprocessing. |
| `groq` | Client library for accessing the Groq LLM API. |
| `plotly` | (Optional) Library for interactive data visualizations. |

## 5. Future Improvements

*   **Persistent Model Storage**: Save the trained model to a `.pkl` file to reduce startup time.
*   **Database Integration**: Migrate from CSV to a SQL database for larger datasets.
*   **User Feedback Loop**: Allow farmers to rate the accuracy of predictions to retrain the model.
