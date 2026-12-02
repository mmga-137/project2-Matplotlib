"""Verify generated artifacts, model geometry, class semantics and saved history."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline import fit_binary, fit_classifiers, prepare_data, probe_grid
from tasks import boundary_mesh, probability_probes

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs')
    args = parser.parse_args()
    pngs = ('logistic_regions', 'logistic_probabilities', 'forest_regions',
            'forest_probabilities', 'boundary_3d', 'probability_3d',
            'classifier_comparison', 'learning_snapshots', 'learning_accuracy')
    for filename in pngs:
        with Image.open(args.out / (filename + '.png')) as image:
            image.verify()
        with Image.open(args.out / (filename + '.png')) as image:
            assert min(image.size) >= 600, (filename, image.size)
            pixels = np.asarray(image.convert('RGB'))
            assert pixels.std() > 15, filename + ': blank or nearly blank figure'
    with Image.open(args.out / 'learning_replay.gif') as image:
        assert image.n_frames == 61, image.n_frames
        image.seek(0)
        first = np.asarray(image.convert('RGB')).copy()
        image.seek(image.n_frames - 1)
        assert np.count_nonzero(first != np.asarray(image.convert('RGB'))) > 1000
    print('PASS: nine PNGs and a 61-frame GIF exist and contain visible content')

    iris, X, y, train, val, scaler = prepare_data()
    models = fit_classifiers(X, y, train, scaler)
    grid = probe_grid(scaler)
    metrics = json.loads((args.out / 'metrics.json').read_text(encoding='utf-8'))
    assert metrics['split']['train_indices'] == train.tolist()
    assert metrics['split']['validation_indices'] == val.tolist()
    np.testing.assert_allclose(metrics['split']['scaler_mean'], X[train].mean(axis=0))
    rows = list(csv.DictReader((args.out / 'validation_predictions.csv').open(encoding='utf-8')))
    assert len(rows) == 90
    for name, model in models.items():
        expected = model.predict(scaler.transform(X[val]))
        correct = int((expected == y[val]).sum())
        record = metrics['classifiers'][name]
        assert record['correct'] == correct
        np.testing.assert_allclose(record['accuracy'], correct / 45)
        predicted = [row for row in rows if row['model'] == name]
        assert [int(row['iris_index']) for row in predicted] == val.tolist()
        assert [row['predicted'] for row in predicted] == iris.target_names[expected].tolist()
        probabilities = model.predict_proba(grid['standardized'])
        assert probabilities.shape == (19200, 3)
        assert np.isfinite(probabilities).all()
        np.testing.assert_allclose(probabilities.sum(-1), 1, atol=1e-12)
    print('PASS: same 105/45 split, training-only scaler, class probabilities and CSV predictions')

    binary, X3, y3 = fit_binary(iris)
    plane = boundary_mesh(binary, X3)
    points = np.column_stack([axis.ravel() for axis in plane])
    np.testing.assert_allclose(binary.decision_function(points), 0, atol=1e-12)
    np.testing.assert_allclose(binary.predict_proba(points), 0.5, atol=1e-12)
    probes, values = probability_probes(binary, X3)
    assert len(probes) == 1815
    column = list(binary.classes_).index(2)
    np.testing.assert_array_equal(values, binary.predict_proba(probes)[:, column])
    print('PASS: 3D plane has probability 0.5; probe colors use the virginica column')

    with np.load(ROOT / 'data/learning_states.npz', allow_pickle=False) as saved:
        predicted = (np.einsum('nd,edc->enc', scaler.transform(X), saved['weights'])
                     + saved['biases'][:, None, :]).argmax(-1)
    history = np.genfromtxt(ROOT / 'data/learning_history.csv', delimiter=',', names=True)
    np.testing.assert_allclose((predicted[:, train] == y[train]).mean(1), history['train_accuracy'], atol=1e-12)
    np.testing.assert_allclose((predicted[:, val] == y[val]).mean(1), history['val_accuracy'], atol=1e-12)
    assert metrics['saved_state_extension']['all_history_rows_match'] is True
    print('PASS: all 301 saved states reproduce the supplied accuracy history')
    print('All checks passed. Plot labels, readability and interpretation also need visual review.')


if __name__ == '__main__':
    main()
