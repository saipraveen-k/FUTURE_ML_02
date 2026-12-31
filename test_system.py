"""
Checks the whole pipeline: clean the text, train, save, load and predict.

Run with: python -m pytest test_system.py

The tests write only to a temporary folder, so the models in outputs/ stay as they are.
"""

import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from predict import TicketPredictor
from preprocess import load_and_preprocess_data
from train_model import ModelTrainer
from vectorize import prepare_data_splits, vectorize_data

EXAMPLES = {
    'Billing inquiry': 'I was charged twice and need my invoice corrected on card number {}',
    'Technical issue': 'The application crashes when opening screen number {}',
    'Refund request': 'Please return my money for the damaged parcel from order {}',
}


@pytest.fixture(scope='module')
def pipeline(tmp_path_factory):
    """Train on tickets whose category is clear from the words, then load the saved model."""
    folder = tmp_path_factory.mktemp('pipeline')
    rows = [
        {'Ticket Description': text.format(number), 'Ticket Type': category}
        for category, text in EXAMPLES.items()
        for number in range(40)
    ]
    csv_path = folder / 'tickets.csv'
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    df, _ = load_and_preprocess_data(str(csv_path))
    X_train, X_test, y_train, y_test = prepare_data_splits(df)
    X_train_vec, X_test_vec, vectorizer = vectorize_data(X_train, X_test, vectorizer_type='tfidf')

    trainer = ModelTrainer()
    trainer.train_model('naive_bayes', X_train_vec, y_train)
    scores = trainer.evaluate_model('naive_bayes', X_test_vec, y_test)

    model_path, vectorizer_path = str(folder / 'model.pkl'), str(folder / 'vectorizer.pkl')
    trainer.save_model('naive_bayes', model_path)
    vectorizer.save_vectorizer(vectorizer_path)
    return scores, TicketPredictor(model_path=model_path, vectorizer_path=vectorizer_path)


def test_learns_categories_that_the_text_reveals(pipeline):
    scores, _ = pipeline
    assert scores['accuracy'] > 0.95


@pytest.mark.parametrize('category, text', EXAMPLES.items())
def test_saved_model_predicts_after_loading(pipeline, category, text):
    _, predictor = pipeline
    result = predictor.predict_complete(text.format(999))
    assert result['predicted_category'] == category
    assert 0 <= result['confidence'] <= 1
    assert result['predicted_priority'] in {'High', 'Medium', 'Low'}


@pytest.mark.parametrize('text, priority', [
    ('URGENT: the payment gateway is down', 'High'),
    ('The app crashed twice today', 'High'),
    ('I need this immediately', 'High'),
    ('The page is slow to open', 'Medium'),
    ('I have a suggestion for the menu', 'Low'),
    # Words that only contain a keyword must not count.
    ('Where do I download my invoice?', 'Low'),
])
def test_priority_rules(text, priority):
    assert TicketPredictor().predict_priority(text) == priority


def test_sample_data_can_be_read():
    df, _ = load_and_preprocess_data(os.path.join(ROOT, 'data', 'tickets.csv'))
    assert len(df) > 0
    assert df['processed_text'].str.len().gt(0).all()
    assert df['Ticket Type'].nunique() > 1
