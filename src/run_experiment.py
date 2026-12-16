"""
Experiment Runner for Support Ticket Classification

Trains every model on a chosen dataset, compares each one against a
majority-class baseline, and writes the measured results to `outputs/`.

Every number published about this project comes from this script. Run it to
reproduce them:

    python src/run_experiment.py --dataset tickets
    python src/run_experiment.py --dataset banking77

The baseline matters: with five roughly balanced classes, always guessing the
most common class already scores about 20%. A model only earns its place when
it beats that.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocess import TicketPreprocessor, NLTK_CORPORA_AVAILABLE  # noqa: E402
from train_model import ModelTrainer  # noqa: E402
from vectorize import prepare_data_splits, vectorize_data  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASETS = {
    # The bundled Kaggle-style dataset. Its descriptions are generated from a
    # handful of templates, so they carry almost no information about the
    # category. Kept because the measured result is itself the finding.
    'tickets': {
        'path': os.path.join(PROJECT_ROOT, 'data', 'tickets.csv'),
        'text_column': 'Ticket Description',
        'label_column': 'Ticket Type',
    },
    # Banking77: real customer queries labelled with their intent.
    # CC-BY 4.0, from PolyAI's task-specific-datasets repository.
    'banking77': {
        'path': os.path.join(PROJECT_ROOT, 'data', 'banking77.csv'),
        'text_column': 'text',
        'label_column': 'category',
    },
}


def load_dataset(name: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Load a dataset by name and preprocess its text column."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(DATASETS)}")

    spec = DATASETS[name]
    if not os.path.exists(spec['path']):
        raise FileNotFoundError(
            f"Dataset file not found: {spec['path']}\n"
            "See the Datasets section of README.md for how to obtain it."
        )

    df = pd.read_csv(spec['path'])
    preprocessor = TicketPreprocessor()
    df = preprocessor.preprocess_dataframe(df, text_column=spec['text_column'])
    return df, spec


def evaluate_baseline(y_train: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """Score a majority-class baseline: the bar any model has to clear."""
    dummy = DummyClassifier(strategy='most_frequent')
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    y_pred = dummy.predict(np.zeros((len(y_test), 1)))
    return {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'f1_weighted': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
    }


def run(dataset: str = 'tickets', test_size: float = 0.2, random_state: int = 42) -> Dict[str, Any]:
    """Run the full experiment and return the measured results."""
    print(f"Dataset: {dataset}")
    print(f"NLTK corpora available: {NLTK_CORPORA_AVAILABLE}")

    df, spec = load_dataset(dataset)
    n_classes = df[spec['label_column']].nunique()
    print(f"Loaded {len(df)} rows across {n_classes} classes")

    X_train, X_test, y_train, y_test = prepare_data_splits(
        df,
        label_column=spec['label_column'],
        test_size=test_size,
        random_state=random_state,
    )
    X_train_vec, X_test_vec, vectorizer = vectorize_data(X_train, X_test)

    baseline = evaluate_baseline(y_train, y_test)
    print(f"\nMajority-class baseline: accuracy {baseline['accuracy']:.4f}")

    trainer = ModelTrainer(random_state=random_state)

    # Probability calibration multiplies SVC training time several times over
    # and none of the metrics below need it, so turn it off for this run.
    svm = trainer.models.get('svm')
    if svm is not None and hasattr(svm, 'probability'):
        svm.probability = False

    results: Dict[str, Any] = {}

    for model_name in trainer.models:
        start = time.time()
        try:
            trainer.train_model(model_name, X_train_vec, y_train)
            metrics = trainer.evaluate_model(model_name, X_test_vec, y_test)
        except Exception as exc:  # a failed model is reported, never silently skipped
            print(f"  {model_name}: FAILED ({exc})")
            results[model_name] = {'status': 'failed', 'error': str(exc)}
            continue

        elapsed = time.time() - start
        results[model_name] = {
            'accuracy': float(metrics['accuracy']),
            'precision_weighted': float(metrics['precision']),
            'recall_weighted': float(metrics['recall']),
            'f1_weighted': float(metrics['f1_score']),
            'train_and_eval_seconds': round(elapsed, 2),
            'lift_over_baseline': round(float(metrics['accuracy']) - baseline['accuracy'], 4),
        }
        print(
            f"  {model_name}: accuracy {metrics['accuracy']:.4f}, "
            f"F1 {metrics['f1_score']:.4f}, "
            f"lift {results[model_name]['lift_over_baseline']:+.4f} ({elapsed:.1f}s)"
        )

    scored = {k: v for k, v in results.items() if 'f1_weighted' in v}
    best_model = max(scored, key=lambda k: scored[k]['f1_weighted']) if scored else None

    report = {
        'dataset': dataset,
        'rows': int(len(df)),
        'classes': int(n_classes),
        'test_size': test_size,
        'random_state': random_state,
        'features': int(len(vectorizer.get_feature_names())),
        'majority_class_baseline': baseline,
        'models': results,
        'best_model': best_model,
        'beats_baseline': bool(
            best_model and scored[best_model]['accuracy'] > baseline['accuracy'] + 0.02
        ),
    }

    outputs_dir = os.path.join(PROJECT_ROOT, 'outputs')
    os.makedirs(outputs_dir, exist_ok=True)
    out_path = os.path.join(outputs_dir, f'results_{dataset}.json')
    with open(out_path, 'w') as handle:
        json.dump(report, handle, indent=2)
    print(f"\nWrote {out_path}")

    if best_model:
        print(f"Best model: {best_model} (F1 {scored[best_model]['f1_weighted']:.4f})")
        if not report['beats_baseline']:
            print(
                "This model does NOT beat the majority-class baseline by a "
                "meaningful margin: the text carries little signal about the label."
            )
        model_path = os.path.join(outputs_dir, f'best_model_{dataset}.pkl')
        trainer.save_model(best_model, model_path)
        vectorizer.save_vectorizer(os.path.join(outputs_dir, f'vectorizer_{dataset}.pkl'))

    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='tickets', choices=sorted(DATASETS))
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--random-state', type=int, default=42)
    args = parser.parse_args()

    run(dataset=args.dataset, test_size=args.test_size, random_state=args.random_state)
