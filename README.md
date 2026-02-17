# Sentiment Analysis Model Deployment using Flask

## 📌 Project Overview
This project demonstrates deployment of a Machine Learning model using Flask. 
The model predicts whether a text sentiment is Positive or Negative.

## 🛠 Technologies Used
- Python
- Flask
- Scikit-learn
- Pandas
- NumPy

## ⚙️ Model Details
- Algorithm: Logistic Regression
- Vectorization: CountVectorizer
- Model saved using Pickle (.pkl files)

## 🚀 How to Run the Project

1. Install dependencies:
   pip install -r requirements.txt

2. Train the model:
   python model.py

3. Run Flask app:
   python app.py

4. Open in browser:
   http://127.0.0.1:5000/

5. Use POST request to:
   http://127.0.0.1:5000/predict

## 📬 Example JSON Request

{
  "text": "I love this product"
}

## 📊 Output
{
  "prediction": "Positive"
}

---
Author: Parth Ghodke
Course: B.E. CSE (AIML)
