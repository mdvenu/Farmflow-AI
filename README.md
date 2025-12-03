# 🌱 FarmFlow AI

FarmFlow AI is an intelligent agricultural assistant designed to help farmers make data-driven decisions. By analyzing soil and weather conditions, it recommends the most suitable crops and provides AI-powered cultivation advice.

## 🚀 Features

-   **Precision Crop Recommendation**: Uses a Random Forest Machine Learning model to predict the best crop based on:
    -   Nitrogen (N), Phosphorus (P), Potassium (K) levels
    -   Temperature, Humidity, pH, and Rainfall
-   **Alternative Options**: Suggests alternative suitable crops using a Nearest Neighbors algorithm, ensuring farmers have options.
-   **🤖 AI Agronomist**: Integrated with **Groq (Moonshot AI)** to provide instant, context-aware advice on how to grow the recommended crop (sowing, watering, harvesting tips).
-   **Interactive UI**: Built with **Streamlit**, featuring a modern, responsive design with tabbed navigation.
-   **Data Scaling**: Implements `StandardScaler` to ensure accurate comparisons between different soil and weather features.

## 🛠️ Tech Stack

-   **Frontend**: [Streamlit](https://streamlit.io/)
-   **Machine Learning**: [Scikit-learn](https://scikit-learn.org/) (Random Forest, Nearest Neighbors, StandardScaler)
-   **LLM Integration**: [Groq](https://groq.com/) (Model: `moonshotai/kimi-k2-instruct-0905`)
-   **Data Handling**: [Pandas](https://pandas.pydata.org/)
-   **Visualization**: [Plotly](https://plotly.com/) (Ready for future expansion)

## 📂 Project Structure

```
FarmFlow-AI-main/
├── app.py              # Main Streamlit application
├── dataset.csv         # Agricultural dataset for training
├── images.csv          # Mapping of crop labels to image URLs
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## ⚙️ Installation

1.  **Clone the repository** (if applicable) or download the source code.

2.  **Install Dependencies**:
    Ensure you have Python installed, then run:
    ```bash
    pip install -r requirements.txt
    ```

3.  **API Key Configuration**:
    The application is pre-configured with a Groq API key. If you wish to use your own, update the `api_key` in `app.py`.

## ▶️ Usage

Run the application using Streamlit:

```bash
streamlit run app.py
```

The app will open in your default web browser (usually at `http://localhost:8501`).

1.  Navigate to the **"Crop Recommendation"** tab.
2.  Enter your soil and weather details using the sliders and input fields.
3.  Click **"Predict Best Crop"**.
4.  View the recommended crop, alternatives, and read the **AI Agronomist's** detailed advice!

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---
© 2025 FarmFlow AI
