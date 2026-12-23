import os
import torch
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from transformers import AutoTokenizer
from classifier.model import RadBertClassifier


BINARY_COLUMNS = [
    'Medical material',
    'Arterial wall calcification',
    'Cardiomegaly',
    'Pericardial effusion',
    'Coronary artery wall calcification',
    'Hiatal hernia',
    'Lymphadenopathy',
    'Emphysema',
    'Atelectasis',
    'Lung nodule',
    'Lung opacity',
    'Pulmonary fibrotic sequela',
    'Pleural effusion',
    'Mosaic attenuation pattern',
    'Peribronchial thickening',
    'Consolidation',
    'Bronchiectasis',
    'Interlobular septal thickening'
]


def load_classifier(model_path):
    """
    Load classifier model from path

    :param model_path: str -> path to pretrained classification model
    """
    # init model and load checkpoint
    model = RadBertClassifier(18)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    state_dict.pop("model.embeddings.position_ids", None)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    print(f"Missing keys: {missing_keys}, Unexpected keys: {unexpected_keys}")
    assert len(missing_keys) == 0 and len(unexpected_keys) == 0, f"Missing keys: {missing_keys}, Unexpected keys: {unexpected_keys}"
    return model.cuda()


def multilabel_classification_metrics(y_true, y_pred, epsilon=1e-12):
    """
    Compute macro-averaged metrics for multilabel binary classification

    :param y_true:   array [n, 18] -> ground truth binary anomaly labels
    :param y_pred:   array [n, 18] -> predicted binary anomaly labels
    :param epsilon:  float         -> smoothing constant
    """

    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    # Confusion components per class
    TP = np.sum((y_true == 1) & (y_pred == 1), axis=0)
    FP = np.sum((y_true == 0) & (y_pred == 1), axis=0)
    FN = np.sum((y_true == 1) & (y_pred == 0), axis=0)
    TN = np.sum((y_true == 0) & (y_pred == 0), axis=0)

    # Per-class metrics
    precision = TP / (TP + FP + epsilon)
    recall    = TP / (TP + FN + epsilon)
    f1        = 2 * precision * recall / (precision + recall + epsilon)

    tpr = recall
    tnr = TN / (TN + FP + epsilon)
    balanced_acc = (tpr + tnr) / 2

    # Macro averages: unweighted mean across classes
    macro_precision    = np.mean(precision)
    macro_recall       = np.mean(recall)
    macro_f1           = np.mean(f1)
    macro_balanced_acc = np.mean(balanced_acc)

    return {
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "macro_balanced_accuracy": macro_balanced_acc
        }


def compute_statistics(values):
    """
    Compute percentiles from a list of values

    :param values: list[float]
    """
    lower_bound = np.percentile(values, 100 * (0.05 / 2))
    upper_bound = np.percentile(values, 100 * (1 - 0.05 / 2))
    return round(lower_bound, 4), round(upper_bound, 4)


def bootstrap(gt, pred, niter=10000):
    """
    Computes 95% confidence intervals for clinical efficacy metrics

    :param gt:    array [n, 18] -> ground truth binary anomaly labels
    :param pred:  array [n, 18] -> predicted binary anomaly labels
    :param niter: int -> number of sampling iterations for bootstrapping
    """
    rng = np.random.default_rng(seed=2422103)
    numel = gt.shape[0]
    assert gt.shape == pred.shape

    # compute means
    means = multilabel_classification_metrics(gt, pred)

    # bootstrapping to get intervals
    prec, rec, f1, bal_acc = [], [], [], []
    for _ in tqdm(range(niter)):
        # sample data
        sample_indices = rng.choice(numel, size=numel, replace=True)
        sample_gt = gt[sample_indices]
        sample_pred = pred[sample_indices]

        # compute metrics
        metrics = multilabel_classification_metrics(sample_gt, sample_pred)
        prec.append(metrics['macro_precision'])
        rec.append(metrics['macro_recall'])
        f1.append(metrics['macro_f1'])
        bal_acc.append(metrics['macro_balanced_accuracy'])
    
    results = [
        ('precision', means['macro_precision'], *compute_statistics(prec)),
        ('recall', means['macro_recall'], *compute_statistics(rec)),
        ('f1 score', means['macro_f1'], *compute_statistics(f1)),
        ('balanced accuracy', means['macro_balanced_accuracy'], *compute_statistics(bal_acc))
    ]
    return pd.DataFrame(results, columns=['Metric', 'Mean', 'Lower bound', 'Upper bound'])



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reports-pred", 
        type=Path,
        required=True
    )
    parser.add_argument(
        "--labels-gt",
        type=Path,
        required=True
    )
    parser.add_argument(
        "--output",
        type=Path,
        default="./results_ce/",
        help="Output directory"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./classifier/RadBertClassifier.pth"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
    )
    args = parser.parse_args()

    # load files
    Path(args.output).mkdir(parents=True, exist_ok=True)
    assert os.path.exists(args.reports_pred), f'{args.reports_pred} does not exist'
    assert os.path.exists(args.labels_gt), f'{args.labels_gt} does not exist'
    reports_pred = pd.read_csv(args.reports_pred)
    labels_true = pd.read_csv(args.labels_gt)

    # sanity checks
    assert reports_pred['id'].is_unique, f'Duplicate volume names in {args.reports_pred}'
    assert labels_true['id'].is_unique, f'Duplicate volume names in {args.labels_gt}'
    assert set(reports_pred['id'].tolist()) == set(labels_true['id'].tolist())
    assert list(labels_true.columns[1:]) == BINARY_COLUMNS, f'Expected columns: {BINARY_COLUMNS}, found: {labels_true.columns[1:]}'

    # merge dataframes on column id, surfaces missing entries on either side
    df = reports_pred[["id", "report"]].merge(labels_true, on="id")
    assert df[BINARY_COLUMNS].isin([0, 1]).all().all()
    assert len(df) == len(reports_pred), f'Merged samples: {len(df)} | Reports: {len(reports_pred)}'
    assert len(df) == len(labels_true), f'Merged samples: {len(df)} | GT labels: {len(labels_true)}'
    print(f"Running evaluation for [{len(df)}] volumes.")

    print('Loading RoBERTa model...')
    tokenizer = AutoTokenizer.from_pretrained('zzxslp/RadBERT-RoBERTa-4m', do_lower_case=True)
    model = load_classifier(args.model_path)
    model.eval()

    
    ### CE METRICS ###
    # run inference
    predictions = df['report'].to_list()
    predictions = ["" if pd.isna(x) else str(x) for x in predictions]

    all_outputs = []
    with torch.no_grad():
        for i in tqdm(range(0, len(predictions), args.batch_size)):
            batch_texts = predictions[i:i+args.batch_size]

            encoded = tokenizer(
                batch_texts,
                return_tensors='pt',
                padding='max_length',
                truncation=True,
                max_length=512
            )

            input_ids = encoded["input_ids"].cuda()
            attention_mask = encoded["attention_mask"].cuda()
            logits = model(input_ids, attention_mask)
            probs = torch.sigmoid(logits).cpu()
            all_outputs.append(probs)

    # binarize predictions to get predicted labels
    pred_labels = torch.cat(all_outputs, dim=0).numpy()
    pred_labels = (pred_labels >= args.threshold).astype(int)
    # get true labels, already aligned to df row order after merging
    gt_labels = df[BINARY_COLUMNS].to_numpy()
    print(f'Shape predictions: {pred_labels.shape} | Shape ground truth: {gt_labels.shape}')
    assert pred_labels.shape == gt_labels.shape

    # compute metrics
    print(f'Computing clinical efficacy metrics...')
    results = bootstrap(gt_labels, pred_labels)
    results.to_csv(Path(args.output) / Path(args.reports_pred).name, index=False)
