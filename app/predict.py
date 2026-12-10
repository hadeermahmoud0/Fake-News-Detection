import json
import os
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

# الفولدرات في جذر المشروع (فوق app/)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEXT_DIR = os.path.join(ROOT, "text_model_outputs")
IMG_DIR = os.path.join(ROOT, "image_model_outputs")
FUSION_DIR = os.path.join(ROOT, "multimodel")

with open(os.path.join(TEXT_DIR, "config.json"), "r", encoding="utf-8") as f:
    CFG = json.load(f)
with open(os.path.join(TEXT_DIR, "tokenizer.json"), "r", encoding="utf-8") as f:
    TOKENIZER = tokenizer_from_json(f.read())

TEXT_EXTRACTOR = load_model(os.path.join(TEXT_DIR, "text_feature_extractor.keras"), compile=False)
IMAGE_EXTRACTOR = load_model(os.path.join(IMG_DIR, "image_feature_extractor.keras"), compile=False)
FUSION_MODEL = load_model(os.path.join(FUSION_DIR, "early_fusion_mlp.keras"), compile=False)


def _text_features(text):
    seq = TOKENIZER.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=CFG["max_len"], padding="post", truncating="post")
    return TEXT_EXTRACTOR.predict(padded, verbose=0)


def _image_features(image):
    if isinstance(image, str):
        image = Image.open(image)
    elif not isinstance(image, Image.Image):
        image = Image.open(image)
    image = image.convert("RGB").resize((224, 224))
    arr = np.asarray(image, dtype="float32") / 255.0
    return IMAGE_EXTRACTOR.predict(np.expand_dims(arr, axis=0), verbose=0)


def predict(text, image):
    t = _text_features(text)
    i = _image_features(image)
    p_real = float(FUSION_MODEL.predict([t, i], verbose=0)[0][0])

    if p_real >= 0.5:
        return {"label": "Real", "confidence": p_real}
    return {"label": "Fake", "confidence": 1.0 - p_real}
