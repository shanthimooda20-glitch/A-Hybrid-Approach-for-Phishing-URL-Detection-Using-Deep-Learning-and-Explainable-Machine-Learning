🛡️ Hybrid Phishing URL Detection System

AI-Powered Phishing Detection Using Deep Learning and Explainable Machine Learning

📌 Overview

The Hybrid Phishing URL Detection System is an intelligent cybersecurity application designed to identify malicious and legitimate URLs using Machine Learning, Deep Learning, and Explainable AI.

The system combines Random Forest and LSTM models with Logistic Regression stacking to analyze URL structures and character-level patterns. It also integrates SHAP explainability to identify important features influencing predictions.

Users can enter a URL through a web-based interface and receive its classification, phishing probability, risk information, and feature explanations.

✨ Key Features

* Hybrid AI Architecture: Combines Random Forest and LSTM models.
* URL Feature Extraction: Analyzes URL length, subdomains, special characters, HTTPS usage, and IP-address presence.
* Deep Learning: Uses LSTM to identify suspicious character-level URL patterns.
* Stacking Ensemble: Logistic Regression combines predictions from both models.
* Explainable AI: SHAP explains the contribution of Random Forest features.
* Web Interface: Provides an interactive interface for URL analysis.
* Risk Classification: Identifies legitimate, suspicious, and phishing URLs.
* Prediction History: Supports tracking previous URL analyses.

🧠 System Architecture

1. URL Input: User submits a URL.
2. Preprocessing: Validates and prepares the URL.
3. Feature Extraction: Extracts handcrafted URL features.
4. Random Forest: Analyzes structural URL characteristics.
5. LSTM Model: Learns sequential character-level patterns.
6. Logistic Regression: Combines model probabilities using stacking.
7. SHAP Explainability: Highlights important Random Forest features.
8. Final Prediction: Displays the classification and risk information.

🛠️ Technologies Used

Category	Technologies
Programming Language	Python
Machine Learning	Scikit-learn
Deep Learning	TensorFlow / Keras
Algorithms	Random Forest, LSTM, Logistic Regression
Explainable AI	SHAP
Backend	Flask
Data Processing	Pandas, NumPy
Frontend	HTML, CSS, JavaScript
Database	PostgreSQL
Testing	Pytest
Tools	VS Code, Git, GitHub

📊 Model Performance

Evaluation Metric	Score
Accuracy	91.40%
Precision	91.79%
Recall	90.93%
F1-Score	91.36%
ROC-AUC	97.31%

Dataset Information

* Training Records: 140,878
* Model Features: 27
* Suspicious Threshold: 0.35
* Phishing Threshold: 0.70

Performance figures are based on the project’s reported evaluation results.

📂 Project Modules

* URL Feature Extraction
* Random Forest Classification
* LSTM-Based URL Sequence Analysis
* Hybrid Prediction Fusion
* SHAP-Based Feature Explanation
* Flask Web Application
* URL Prediction History

🚀 Installation and Setup

Prerequisites

* Python 3.x
* Git
* pip
* VS Code or any Python IDE

1. Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate to the Project Directory

cd phishing-url-detection

3. Create a Virtual Environment

python -m venv venv

4. Activate the Virtual Environment

Windows:

venv\Scripts\activate

Linux / macOS:

source venv/bin/activate

5. Install Dependencies

pip install -r requirements.txt

6. Run the Application

python app.py

7. Open the Application

Open your browser and visit the Flask local URL displayed in the terminal, usually:

http://127.0.0.1:5000

Note: Make sure the required trained model files, dataset, dependencies, and application configuration are available before running the application. The repository URL and directory name should match your actual GitHub repository.

🔮 Future Enhancements

* Improve detection of zero-day phishing URLs.
* Extend explainability to the LSTM model.
* Develop a browser extension for real-time URL checking.
* Evaluate performance on larger and more diverse datasets.
* Continuously update models to recognize emerging phishing techniques.

🎯 Applications

* Cybersecurity monitoring
* Phishing website identification
* Safe web browsing
* URL threat analysis
* Online fraud prevention

📜 License

This project is developed for academic and educational purposes. Add an appropriate open-source license if you intend to distribute the source code publicly.

⸻

⭐ If you find this project interesting, consider giving the repository a star!
