"""
Shared train/dev/test split for all three methods.

Everyone (LogReg, rule-based, LLM) scores on the SAME test set, so the split is
saved to splits/ as lists of review Ids. Methods load it with get_splits():

    from make_split import get_splits
    s = get_splits()
    s["train"], s["dev"], s["test"], s["llm_sample"]   # DataFrames from load_clean()

    python make_split.py           # write any missing split files, verify the rest
    python make_split.py --force   # overwrite (invalidates saved LLM results!)

Split layout (all stratified, SEED=42):
    all cleaned reviews
    ├── train (80%)  -> train_ids.csv
    │   └── dev (15% of train) -> dev_ids.csv   tune cutoffs / hyperparameters here
    └── test  (20%)  -> test_ids.csv            final scores only
        └── llm_sample (600, stratified on label x star rating) -> llm_sample_ids.csv

get_splits()["train"] EXCLUDES the dev rows, so train/dev/test never overlap.
"""
import argparse

import pandas as pd
from sklearn.model_selection import train_test_split

from clean import DATA, SPLIT_DIR, check_clean, load_clean

SEED = 42
TEST_FRAC = 0.2
DEV_FRAC = 0.15         # fraction of train held out as dev
LLM_SAMPLE_SIZE = 600   # LLM is scored on a stratified subset of the test set (cost)

FILES = {
    "train": "train_ids.csv",
    "dev": "dev_ids.csv",
    "test": "test_ids.csv",
    "llm_sample": "llm_sample_ids.csv",
}


def load_labeled(path: str = DATA) -> pd.DataFrame:
    """Kept so existing callers (llm_classify.py) still work: same as load_clean()."""
    return load_clean(path)


def make_splits(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute the split Ids. Deterministic given df (row order matters)."""
    train, test = train_test_split(
        df, test_size=TEST_FRAC, stratify=df.helpful, random_state=SEED
    )

    # LLM subset: stratify on label x star rating so the sample keeps the
    # test set's mix (also needed for the bias-by-star-rating analysis).
    strata = test.helpful.astype(str) + "_" + test.Score.astype(str)
    _, llm_sample = train_test_split(
        test, test_size=LLM_SAMPLE_SIZE, stratify=strata, random_state=SEED
    )

    # Dev comes out of train, so test and llm_sample are unaffected by it.
    _, dev = train_test_split(
        train, test_size=DEV_FRAC, stratify=train.helpful, random_state=SEED
    )

    return {"train": train.Id, "dev": dev.Id, "test": test.Id, "llm_sample": llm_sample.Id}


def get_splits(df: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Load the saved splits as DataFrames of cleaned reviews.

    Keys: train (excluding dev), dev, test, llm_sample. Pass df to reuse an
    already loaded load_clean() result.
    """
    df = load_clean() if df is None else df
    check_clean(df)
    by_id = df.set_index("Id", drop=False)

    ids = {k: pd.read_csv(SPLIT_DIR / f).Id for k, f in FILES.items()}
    ids["train"] = ids["train"][~ids["train"].isin(ids["dev"])]

    assert not set(ids["train"]) & set(ids["dev"]), "train/dev overlap"
    assert not set(ids["train"]) & set(ids["test"]), "train/test overlap"
    assert not set(ids["dev"]) & set(ids["test"]), "dev/test overlap"
    assert set(ids["llm_sample"]) <= set(ids["test"]), "llm_sample not inside test"

    return {k: by_id.loc[v].reset_index(drop=True) for k, v in ids.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing split files (invalidates saved LLM results)")
    args = ap.parse_args()

    df = load_clean()
    check_clean(df)
    print(f"{len(df):,} reviews  |  helpful rate {df.helpful.mean():.3f}")

    SPLIT_DIR.mkdir(exist_ok=True)
    for name, ids in make_splits(df).items():
        path = SPLIT_DIR / FILES[name]
        if path.exists() and not args.force:
            saved = pd.read_csv(path).Id
            if not saved.reset_index(drop=True).equals(ids.reset_index(drop=True)):
                raise SystemExit(
                    f"{path} differs from a fresh split. The cleaning or row order has "
                    f"changed; rerun with --force only if you mean to rebuild the splits."
                )
            print(f"  {FILES[name]:<20} {len(ids):>6,}  (unchanged)")
        else:
            ids.to_frame("Id").to_csv(path, index=False)
            print(f"  {FILES[name]:<20} {len(ids):>6,}  (written)")


if __name__ == "__main__":
    main()
