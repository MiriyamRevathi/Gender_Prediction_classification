"""
Flask app for Gender Prediction from Name.

Run:
    python app.py

Open http://127.0.0.1:5000
"""
from flask import Flask, render_template, request
import pickle
import numpy as np
import os
import pandas as pd


# Helper classes used when the vectorizer was saved (required for unpickling)
from sklearn.base import BaseEstimator, TransformerMixin


class TextSelector(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if hasattr(X, 'get') and 'name' in X:
            return X['name'].astype(str).values
        if isinstance(X, pd.Series):
            return X.astype(str).values
        return np.asarray(X).astype(str)


class NameFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if hasattr(X, 'get') and 'name' in X:
            names = X['name'].astype(str).values
        else:
            names = np.asarray(X).astype(str)

        feats = []
        for n in names:
            n_low = n.strip().lower()
            if not n_low:
                feats.append({'first': '', 'last': '', 'length': 0})
                continue
            feats.append({
                'first': n_low[0],
                'last': n_low[-1],
                'length': len(n_low),
            })
        return feats

app = Flask(__name__)
app.config['SECRET_KEY'] = 'change-me'

# Load model and vectorizer
MODEL_PATH = 'gender_model.pkl'
VECT_PATH = 'vectorizer.pkl'

if not os.path.exists(MODEL_PATH) or not os.path.exists(VECT_PATH):
    print('Model or vectorizer not found. Please run `python train_model.py` first.')
    model_info = None
    vectorizer = None
else:
    with open(MODEL_PATH, 'rb') as f:
        model_info = pickle.load(f)
    with open(VECT_PATH, 'rb') as f:
        # allow pickled objects that reference TextSelector/NameFeatures
        vectorizer = pickle.load(f)


@app.route('/', methods=['GET'])
def index():
    accuracy = None
    model_name = None
    if model_info:
        accuracy = model_info.get('accuracy')
        model_name = model_info.get('model_name')
    return render_template('index.html', result=None, confidence=None,
                           accuracy=accuracy, model_name=model_name)


@app.route('/predict', methods=['POST'])
def predict():
    name = request.form.get('name', '').strip()
    if not name:
        return render_template('index.html', result=None, confidence=None,
                               accuracy=(model_info.get('accuracy') if model_info else None),
                               model_name=(model_info.get('model_name') if model_info else None),
                               message='Please enter a name.')

    if model_info is None or vectorizer is None:
        return render_template('index.html', result=None, confidence=None,
                               accuracy=None, model_name=None,
                               message='Model not trained. Run train_model.py first.')

    # Preprocess name: lowercase
    name_clean = name.lower()

    # Transform
    X = vectorizer.transform([name_clean])

    model = model_info['model']
    # Some classifiers have predict_proba
    try:
        proba = model.predict_proba(X)[0]
        idx = int(np.argmax(proba))
        confidence = float(proba[idx])
        pred = model.classes_[idx]
    except Exception:
        # fallback to predict
        pred = model.predict(X)[0]
        confidence = None

    return render_template('index.html', result=pred, confidence=confidence,
                           accuracy=model_info.get('accuracy'), model_name=model_info.get('model_name'),
                           input_value=name)


if __name__ == '__main__':
    app.run(debug=True)
