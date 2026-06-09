from flask import Flask, render_template, request, jsonify
from chatbot import predict_intent, get_response

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():

    message = request.json["message"]

    tag, confidence = predict_intent(message)

    response = get_response(tag)

    return jsonify({
        "response": response,
        "intent": tag,
        "confidence": float(confidence)
    })

if __name__ == "__main__":
    app.run(debug=True)