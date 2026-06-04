"""
Train gender prediction models from `dataset.csv`.

Creates and saves:
- vectorizer.pkl : the feature transformer (char n-grams + handcrafted features)
- gender_model.pkl : dict with keys `model`, `accuracy`, `model_name`

Run:
    python train_model.py

"""
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


class TextSelector(BaseEstimator, TransformerMixin):
    """Selects the `name` field from input and returns a list of strings.
    Works with pandas DataFrame/Series or list-like inputs.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # X can be DataFrame-like or list of strings
        if hasattr(X, 'get') and 'name' in X:
            return X['name'].astype(str).values
        if isinstance(X, pd.Series):
            return X.astype(str).values
        return np.asarray(X).astype(str)


class NameFeatures(BaseEstimator, TransformerMixin):
    """Extract simple handcrafted features from names as dicts.
    Features: first_letter, last_letter, length
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # accept DataFrame/Series or list of strings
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


def load_data(path='dataset.csv'):
    df = pd.read_csv(path)
    # Basic cleaning
    df['name'] = df['name'].astype(str).str.strip().str.lower()
    df = df.dropna(subset=['name', 'gender'])
    df = df.drop_duplicates(subset=['name', 'gender'])
    df = df[df['name'] != '']
    df['gender'] = df['gender'].astype(str).str.title()
    return df


def build_vectorizer():
    # Combine char n-gram TF-IDF with handcrafted features
    char_pipeline = Pipeline([
        ('selector', TextSelector()),
        ('tfidf', TfidfVectorizer(analyzer='char', ngram_range=(1, 3)))
    ])

    hand_pipeline = Pipeline([
        ('feats', NameFeatures()),
        ('dv', DictVectorizer())
    ])

    union = FeatureUnion([
        ('char', char_pipeline),
        ('hand', hand_pipeline)
    ])
    return union


def main():
    print('Loading data...')
    df = load_data('dataset.csv')

    X = df['name']
    y = df['gender']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print('Building feature transformer...')
    vectorizer = build_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = {
        'Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(max_iter=400),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }

    results = {}
    for name, model in models.items():
        print(f'Training {name}...')
        try:
            model.fit(X_train_vec, y_train)
        except Exception:
            # Some models (NB) expect non-negative features; TF-IDF is fine.
            model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)
        acc = accuracy_score(y_test, preds)
        results[name] = (model, acc)
        print(f'{name} accuracy: {acc:.4f}')

    # Select best model
    best_name, (best_model, best_acc) = max(results.items(), key=lambda x: x[1][1])
    print(f'Best model: {best_name} with accuracy {best_acc:.4f}')

    # Save vectorizer and model
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)

    model_info = {
        'model': best_model,
        'accuracy': float(best_acc),
        'model_name': best_name
    }
    with open('gender_model.pkl', 'wb') as f:
        pickle.dump(model_info, f)

    print('Saved vectorizer.pkl and gender_model.pkl')


if __name__ == '__main__':
    main()
