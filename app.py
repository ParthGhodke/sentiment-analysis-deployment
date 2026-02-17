from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Sentiment Analysis API is Running!"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        text = data["text"]

        transformed_text = vectorizer.transform([text])
        prediction = model.predict(transformed_text)[0]

        result = "Positive" if prediction == 1 else "Negative"

        return jsonify({
            "input_text": text,
            "prediction": result
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
