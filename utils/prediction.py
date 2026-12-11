
import tensorflow as tf
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "Sentiment_rnn.keras"


def load_model():
    """Load the existing trained sentiment model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at: {MODEL_PATH}"
        )

    model = tf.keras.models.load_model(
        str(MODEL_PATH)
    )

    return model


def predict_sentiment(model, review):
    """Predict positive or negative sentiment."""

    # Convert text into TensorFlow string tensor
    input_text = tf.constant(
        [review],
        dtype=tf.string
    )

    # Predict without retraining
    prediction = model(
        input_text,
        training=False
    )

    score = float(
        prediction.numpy().reshape(-1)[0]
    )

    # Classification
    if score >= 0.5:
        sentiment = "Positive"
        confidence = score * 100

    else:
        sentiment = "Negative"
        confidence = (1 - score) * 100

    return sentiment, confidence
