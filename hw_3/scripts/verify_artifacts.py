"""Recompute HW3 tables from saved predictions; no model training or inference."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import nbformat
from sklearn.metrics import precision_recall_fscore_support, average_precision_score, confusion_matrix
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CLASSES = ["CBB", "CBSD", "CGM", "CMD", "Healthy"]


def main():
    cfg = json.loads((ROOT / "configs/analysis.json").read_text())
    training = json.loads((ROOT / "configs/training_hw2.json").read_text())
    manifest_path = ROOT / "data/subset_and_split.csv"
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == cfg["manifest_sha256"] == training["manifest_sha256"]
    checkpoint = (ROOT / cfg["checkpoint"]).resolve()
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == cfg["checkpoint_sha256"]
    manifest = pd.read_csv(manifest_path)
    train = manifest[manifest.split == "train"]
    val = manifest[manifest.split == "val"]
    assert len(train) == 4000 and len(val) == 1000 and manifest.image_id.is_unique
    assert set(train.image_id).isdisjoint(val.image_id)
    clean = pd.read_csv(REPORTS / "predictions/clean.csv")
    assert set(clean.image_id) == set(val.image_id)
    expected_labels = val.set_index("image_id").loc[clean.image_id, "label"].to_numpy()
    assert np.array_equal(expected_labels, clean.label)
    y = clean.label.to_numpy()
    clean_pred = clean.prediction.to_numpy()
    robustness = pd.read_csv(REPORTS / "robustness.csv").set_index("condition")
    expected_conditions = {"clean"} | {f"brightness_{x:g}" for x in cfg["brightness_factors"]} | {f"noise_{x:g}" for x in cfg["noise_sigmas"]}
    assert set(robustness.index) == expected_conditions
    for condition, row in robustness.iterrows():
        table = pd.read_csv(REPORTS / f"predictions/{condition}.csv")
        assert table[["image_id", "label"]].equals(clean[["image_id", "label"]])
        prob = table[[f"prob_{c}" for c in CLASSES]].to_numpy()
        assert np.isfinite(prob).all() and (prob >= 0).all() and (prob <= 1).all()
        assert np.allclose(prob.sum(1), 1, atol=1e-6)
        pred = prob.argmax(1)
        assert np.array_equal(pred, table.prediction)
        p, r, f1, _ = precision_recall_fscore_support(y, pred, labels=range(5), average="macro", zero_division=0)
        pc_f1 = precision_recall_fscore_support(y, pred, labels=range(5), zero_division=0)[2]
        expected = dict(n=len(y), precision_macro=p, recall_macro=r, f1_macro=f1,
                        accuracy=(pred == y).mean(), f1_healthy=pc_f1[4],
                        healthy_to_disease_rate=(pred[y == 4] != 4).mean(),
                        average_precision_macro=average_precision_score(label_binarize(y, classes=range(5)), prob, average="macro"),
                        prediction_change_rate=(pred != clean_pred).mean())
        for key, value in expected.items():
            assert np.isclose(row[key], value, atol=1e-10), (condition, key)
        assert np.isclose(row.delta_f1, f1 - robustness.loc["clean", "f1_macro"], atol=1e-10)
        assert (condition == "clean") or (row.brightness == 1 or row.noise_sigma == 0)
    reference = pd.read_csv(REPORTS / "reference/hw2_experiments.csv").set_index("name")
    assert reference.f1_macro.idxmax() == cfg["model_name"] == "ablation_h1"
    assert np.isclose(robustness.loc["clean", "f1_macro"], reference.loc["ablation_h1", "f1_macro"], atol=1e-10)
    clean_metrics = pd.read_csv(REPORTS / "clean_metrics.csv").iloc[0]
    for key in ["f1_macro", "precision_macro", "recall_macro", "average_precision_macro", "accuracy", "f1_healthy", "healthy_to_disease_rate"]:
        assert np.isclose(clean_metrics[key], robustness.loc["clean", key], atol=1e-10)
    p, r, f1, n = precision_recall_fscore_support(y, clean_pred, labels=range(5), zero_division=0)
    per_class = pd.read_csv(REPORTS / "per_class.csv", index_col=0).loc[CLASSES]
    assert np.allclose(per_class[["precision", "recall", "f1", "n"]], np.array([p, r, f1, n]).T)
    reference_pc = pd.read_csv(REPORTS / "reference/hw2_per_class_f1.csv", index_col=0)
    assert np.allclose(f1, reference_pc.loc[CLASSES, "ablation_h1"], atol=1e-10)
    cm = pd.read_csv(REPORTS / "confusion_matrix.csv", index_col=0).to_numpy()
    assert np.array_equal(cm, confusion_matrix(y, clean_pred, labels=range(5)))
    train_stats = pd.read_csv(REPORTS / "train_image_stats.csv")
    val_stats = pd.read_csv(REPORTS / "val_image_stats.csv")
    assert set(train_stats.image_id) == set(train.image_id)
    assert val_stats.image_id.equals(clean.image_id)
    thresholds = json.loads((REPORTS / "slice_thresholds.json").read_text())
    slices = pd.read_csv(REPORTS / "slices.csv")
    counts = pd.read_csv(REPORTS / "slice_class_counts.csv")
    assert set(slices["slice"]) == {"brightness", "contrast"} and len(slices) == 6
    for feature, labels in [("brightness", ["низкая", "средняя", "высокая"]), ("contrast", ["низкий", "средний", "высокий"])]:
        cuts = train_stats[feature].quantile([1/3, 2/3]).to_numpy()
        assert np.allclose(cuts, thresholds[feature])
        groups = pd.cut(val_stats[feature], [-np.inf, *cuts, np.inf], labels=labels)
        assert slices.loc[slices["slice"] == feature, "n"].sum() == 1000
        for label in labels:
            mask = (groups == label).to_numpy()
            row = slices[(slices["slice"] == feature) & (slices.group == label)].iloc[0]
            assert row.n == mask.sum()
            f1 = precision_recall_fscore_support(y[mask], clean_pred[mask], labels=range(5), average="macro", zero_division=0)[2]
            assert np.isclose(row.f1_macro, f1)
            composition = counts[(counts["slice"] == feature) & (counts.group == label)].iloc[0]
            assert all(composition[c] == ((y == i) & mask).sum() for i, c in enumerate(CLASSES))
    examples = pd.read_csv(REPORTS / "error_examples.csv")
    assert 3 <= len(examples) <= 5 and examples.image_id.is_unique
    for row in examples.itertuples():
        obj = clean.set_index("image_id").loc[row.image_id]
        assert obj.label != obj.prediction
        assert row.true_class == CLASSES[int(obj.label)] and row.predicted_class == CLASSES[int(obj.prediction)]
        assert "Гипотеза:" in row.explanation and "Требуется" not in row.explanation
    all_errors = pd.read_csv(REPORTS / "all_errors.csv")
    assert set(all_errors.image_id) == set(clean.loc[clean.label != clean.prediction, "image_id"])
    nb = nbformat.read(ROOT / "notebooks/hw3_analysis.ipynb", as_version=4)
    nbformat.validate(nb)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert all(c.execution_count is not None for c in code_cells)
    assert not any(o.output_type == "error" for c in code_cells for o in c.outputs)
    figures = ["confusion_matrix.png", "error_examples.png", "slices.png", "robustness.png", "perturbation_examples.png"]
    assert all((REPORTS / "figures" / f).is_file() for f in figures)
    result = dict(model=cfg["model_name"], notebook_cells=len(nb.cells), executed_code_cells=len(code_cells),
                  execution_errors=0, prediction_conditions=len(robustness), validation_objects_per_condition=1000,
                  metrics_recomputed=True, split_matches_checkpoint=True, macro_and_class_f1_match_hw2=True,
                  slice_thresholds_from_train=True, slice_metrics_recomputed=True, figure_files=len(figures), error_examples=len(examples))
    (REPORTS / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("OK: checkpoint/split hashes, 5 prediction conditions, metrics, 6 slice groups, 5 errors, notebook outputs.")


if __name__ == "__main__":
    main()
