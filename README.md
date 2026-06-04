# Gender Prediction from Name

Simple end-to-end ML demo that predicts whether a given first name is Male or Female.

Files
- `dataset.csv` - names and genders (sample dataset)
- `train_model.py` - training script; creates `vectorizer.pkl` and `gender_model.pkl`
- `app.py` - Flask web app
- `templates/index.html` - frontend
- `static/style.css` - frontend styles
- `requirements.txt` - Python dependencies

Quick start

1. Create a virtual environment and install dependencies:

```bash
python -m venv venv
venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

2. Train the model (this creates `vectorizer.pkl` and `gender_model.pkl`):

```bash
python train_model.py
```

3. Run the Flask app:

```bash
python app.py
```

4. Open the app in your browser:

    http://127.0.0.1:5000

Notes
- The `train_model.py` script prints accuracy for Naive Bayes, Logistic Regression, and Random Forest, selects the best model and saves it.
- The frontend shows prediction, confidence (if available), and the model accuracy.

If you want the dataset regenerated or expanded, edit `dataset.csv` and re-run `train_model.py`.
