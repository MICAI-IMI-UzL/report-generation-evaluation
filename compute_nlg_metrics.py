import os
import random
import argparse
import evaluate
import numpy as np
import pandas as pd
from pathlib import Path


def compute_scores(gts: dict, res: dict) -> dict:
    """
    Compute NLG evaluation metrics over all prediction–reference pairs.

    :param gts: dict mapping id -> list[str] of reference captions
    :param res: dict mapping id -> list[str] with one generated caption per id
    """
    assert set(gts.keys()) == set(res.keys()), "gts and res must share the same keys"

    ids          = list(gts.keys())
    predictions  = [res[i][0] for i in ids]   # str per sample
    references   = [gts[i]    for i in ids]   # list[str] per sample (≥1 reference)

    eval_res = {}

    # ── BLEU-1 … BLEU-4 ──────────────────────────────────────────────────────
    # computing per-pair and taking the mean gives the sentence-BLEU macro-average
    bleu_metric = evaluate.load("bleu")
    print(f'Computing BLEU...')
    for n in range(1, 5):
        per_pair = [
            bleu_metric.compute(
                predictions=[pred],
                references=[refs],   # refs already list[str]
                max_order=n,
                smooth=True
            )["bleu"]
            for pred, refs in zip(predictions, references)
        ]
        eval_res[f"BLEU_{n}"] = per_pair

    # ── METEOR ────────────────────────────────────────────────────────────────
    meteor_metric = evaluate.load("meteor")
    print(f'Computing METEOR...')
    per_pair = [
        meteor_metric.compute(
            predictions=[pred],
            references=[refs],
        )["meteor"]
        for pred, refs in zip(predictions, references)
    ]
    eval_res["METEOR"] = per_pair

    # ── ROUGE-L ───────────────────────────────────────────────────────────────
    # use_aggregator=False returns a per-sample list; np.mean gives the macro avg.
    rouge_metric = evaluate.load("rouge")
    print(f'Computing Rouge...')
    rouge_result = rouge_metric.compute(
        predictions=predictions,
        references=references,      # list[list[str]] — multiple refs supported
        use_aggregator=False,
    )
    eval_res["ROUGE_L"] = rouge_result["rougeL"]

    return eval_res


def bootstrap(values, niter=10000):
    """
    Compute 95% confidence intervals for a list of values

    :param values: list[float] -> values for confidence interval computation
    :param niter:  int -> number of iterations for confidence interval computation
    """
    # fix seed
    random.seed(598729)
    # perform bootstrapping
    sample_means = []
    for _ in range(niter):
        sample = random.choices(values, k=len(values))
        sample_means.append(float(np.mean(sample)))

    # compute statistics
    lower_bound = np.percentile(sample_means, 100 * (0.05 / 2))
    upper_bound = np.percentile(sample_means, 100 * (1 - 0.05 / 2))
    mean = float(np.mean(values))
    std = np.std(values)

    return round(lower_bound, 4), round(mean, 4), round(upper_bound, 4), round(std, 4)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reports-pred",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--reports-gt",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default="./results_nlg/",
        help="Output directory"
    )
    args = parser.parse_args()


    # load files
    Path(args.output).mkdir(parents=True, exist_ok=True)
    assert os.path.exists(args.reports_pred), f'{args.reports_pred} does not exist'
    assert os.path.exists(args.reports_gt), f'{args.reports_gt} does not exist'
    reports_pred = pd.read_csv(args.reports_pred)[["id", "report"]]
    reports_true = pd.read_csv(args.reports_gt)[["id", "report"]]

    # sanity checks
    assert reports_pred['id'].is_unique, f'Duplicate volume names in {args.reports_pred}'
    assert reports_true['id'].is_unique, f'Duplicate volume names in {args.reports_gt}'
    assert set(reports_pred['id'].tolist()) == set(reports_true['id'].tolist())

    # merge dataframes on id, surfaces missing entries on either side
    df = reports_pred.merge(reports_true, on="id", suffixes=("_pred", "_true"))
    assert len(df) == len(reports_pred), f'Merged samples: {len(df)} | Predicted reports: {len(reports_pred)}'
    assert len(df) == len(reports_true), f'Merged samples: {len(df)} | GT reports: {len(reports_true)}'
    print(f"Running evaluation for [{len(df)}] volumes.")


    ### NLG METRICS ###
    print('Computing natural language generation metrics...')
    df["report_pred"] = df["report_pred"].fillna("<EMPTY>")
    assert df["report_true"].notna().all()
    
    dict_pred, dict_true = dict(), dict()
    for sample in df.itertuples():
        dict_pred.update({sample.id: [sample.report_pred]})
        dict_true.update({sample.id: [sample.report_true]})
    assert len(dict_pred) == len(dict_true), f'Mismatch: {len(dict_pred)} vs {len(dict_true)}'
    assert set(dict_pred.keys()) == set(dict_true.keys())
    print(f'Reports predicted: {len(dict_pred)} | Reports ground truth: {len(dict_true)}')

    # compute metrics
    res = compute_scores(dict_true, dict_pred)
    # calculate confidence intervals
    results = []
    for key in res.keys():
        values = res[key]
        assert type(values) == list
        assert len(values) == len(df)
        low, mean, high, std = bootstrap(values)
        results.append((key, low, mean, high, std))

    # save as dataframe
    results = pd.DataFrame(results, columns=['Metric', 'Lower bound', 'Mean', 'Upper bound', 'Std. deviation'])
    results.to_csv(Path(args.output) / Path(args.reports_pred).name, index=False)
