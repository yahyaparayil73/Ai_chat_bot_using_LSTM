import json
import pickle
import random
import numpy as np
import nltk
import os

from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model
model = load_model(
    os.path.join(BASE_DIR, "chatbot_model.h5")
)

# Load tokenizer
tokenizer = pickle.load(
    open(
        os.path.join(BASE_DIR, "words.pkl"),
        "rb"
    )
)

# Load classes
classes = pickle.load(
    open(
        os.path.join(BASE_DIR, "classes.pkl"),
        "rb"
    )
)

# Load intents
with open(
    os.path.join(BASE_DIR, "casual_chatbot_intents.json"),
    "r",
    encoding="utf-8"
) as file:
    intents = json.load(file)

MAX_LENGTH = 20

def preprocess(sentence):

    words = nltk.word_tokenize(sentence)

    words = [
        lemmatizer.lemmatize(word.lower())
        for word in words
    ]

    sentence = " ".join(words)

    sequence = tokenizer.texts_to_sequences(
        [sentence]
    )

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    return padded

def predict_intent(sentence):

    padded = preprocess(sentence)

    prediction = model.predict(
        padded,
        verbose=0
    )[0]

    index = np.argmax(prediction)

    tag = classes[index]

    confidence = prediction[index]

    return tag, confidence

def get_response(tag):

    for intent in intents["intents"]:

        if intent["tag"] == tag:

            return random.choice(
                intent["responses"]
            )

    return "I don't understand."

print("\n🤖 AI Chatbot Started")
print("Type 'quit' to exit\n")

message = " "
if __name__ == "__main__":

    while True:

        message = input("You: ")

        if message.lower() == "quit":
            break

        tag, confidence = predict_intent(message)

        response = get_response(tag)

        print(response)

tag, confidence = predict_intent(message)

if confidence < 0.70:
    print("Bot: Sorry, I don't understand that yet.")
else:
    response = get_response(tag)
    print(f"Bot: {response}")

print(f"(Intent: {tag} | Confidence: {confidence:.2f})\n")