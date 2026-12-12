# NLP Food Reviews

Predicting whether an Amazon Fine Food review is **helpful**, comparing three approaches:

1. **Logistic regression** on TF-IDF text features plus the star rating
2. **Rule-based** scoring from hand-picked features (length, specificity, comparisons, readability, word lists)
3. **LLM** (Claude) as a zero-shot, few-shot and rubric-guided classifier

A review counts as helpful when more than half of the people who voted on it found it helpful.

All three methods use the same cleaned data and the same train/dev/test split, so their scores can be compared directly.

## Setup

```bash
conda create -n nlp python=3.12
conda activate nlp
pip install -r requirements.txt
```

`textstat` (used by `rules.py`) downloads NLTK's `cmudict` the first time it runs, so that first run needs internet. To fetch it ahead of time: `python -c "import nltk; nltk.download('cmudict')"`.

The data is the [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) dataset. The full `Reviews.csv` is too large for GitHub, so the repo has the compressed `Reviews.csv.xz`, which pandas reads directly.

Run everything (scripts and notebooks) from the repo root, since paths are relative to it.

## Shared preprocessing: `clean.py`

`load_clean()` is the single source of the data for every method:

1. Keep reviews with at least 5 helpfulness votes (`MIN_VOTES`)
2. Drop corrupt rows where helpful votes exceed total votes
3. Drop duplicate reviews (the dataset repeats the same review across product variants; left in, copies end up in both train and test)
4. Remove HTML tags and decode entities in `Text` and `Summary`
5. Label: `helpful = 1` if `helpful_ratio > 0.5` (a ratio of exactly 0.5 is not helpful)

This leaves **47,871 reviews, 80.6% helpful**. Text processing that belongs to one method (lowercasing, stop words, tokenizing) stays inside that method.

`check_clean()` fails loudly if the cleaned data stops matching what the saved splits expect. `python clean.py` prints a summary and runs those checks.

## Shared splits: `make_split.py`

The split is saved in `splits/` as lists of review Ids, so it never changes between runs. All splits are stratified on the label, with `SEED = 42`.

| Split | Reviews | Use |
|---|---|---|
| train | 32,551 | fitting |
| dev | 5,745 | tuning cutoffs and hyperparameters |
| test | 9,575 | final scores only |
| llm_sample | 600 | subset of test (stratified on label × star rating) that the LLM is scored on, to keep API cost down |

```python
from make_split import get_splits
s = get_splits()   # dict of DataFrames: train, dev, test, llm_sample
```

`get_splits()["train"]` excludes the dev rows, so train, dev and test never overlap.

`python make_split.py` writes any missing split files and checks that the existing ones still match. **Don't run it with `--force`** unless you mean to rebuild the splits: that makes the saved LLM results, which were paid for, no longer line up with the test set.

## Running the methods

Each method writes its predictions (`Id`, `pred`) to `results/` for the comparison notebook.

| Method | Run | Predictions |
|---|---|---|
| Logistic regression | `logistic_regression.ipynb` | `results/logreg/test_predictions.csv` |
| Rule-based | `python rules.py` | `results/rules/test_predictions.csv` |
| LLM | `python llm_classify.py run --strategy zero_shot` (also `few_shot`, `rubric`, `--no-score`) | `results/llm/<run>.jsonl` |

The LLM runs need `ANTHROPIC_API_KEY` set; never commit it. Runs resume where they left off, so an interrupted run doesn't pay twice. Try `--limit 20` first. All four scored runs are committed, so **`python llm_classify.py eval` works without an API key** and prints per-run metrics and bias checks by star rating and review length.

`logistic_regression.ipynb` and `rules.py` also write `results/<method>/timing.json` (training and prediction time) for the cost comparison. To measure LLM latency without touching the scored runs: `python llm_classify.py run --strategy zero_shot --limit 50 --timing` (and the same for the other strategies), which writes to `results/llm/timing/`.

## Comparing results: `compare_results.ipynb`

Loads every method's saved predictions and compares them on four axes:

1. **Performance**: accuracy, F1 on the helpful class, and macro F1, next to an "always predict helpful" baseline
2. **Cost**: labeled examples needed, setup time, time and dollars per 1,000 reviews (`results/comparison_cost.csv`, `.png`)
3. **Agreement**: share of reviews where each pair of methods gives the same label, and Cohen's kappa (`results/comparison_agreement.csv`, `comparison_kappa.csv`, `comparison_agreement.png`)
4. **Bias**: predicted vs actual helpful rate, and accuracy, by star rating and review length (`results/comparison_bias.csv`, `.png`)

- On `llm_sample`, the only set every method was run on, all methods are compared.
- On the full test set, logistic regression and rule-based are compared.

Because about 81% of reviews are helpful, always guessing "helpful" scores high on accuracy and helpful-class F1. **Macro F1**, which weights the not-helpful class equally, is the fairer ranking.

The notebook saves this chart to `results/comparison_llm_sample.png`:

![Method comparison on llm_sample](results/comparison_llm_sample.png)

## Repo layout

| Path | What it is |
|---|---|
| `eda.ipynb` | Exploratory analysis of the raw dataset |
| `clean.py` | Shared filtering, de-duplication, text cleaning and labels |
| `make_split.py` | Shared train/dev/test/llm_sample split |
| `logistic_regression.ipynb` | Method 1 |
| `rules.py` | Method 2 |
| `llm_classify.py` | Method 3 |
| `compare_results.ipynb` | Scores and charts all methods side by side |
| `splits/` | Saved split Ids |
| `results/` | Saved predictions, LLM run logs and the comparison chart |
