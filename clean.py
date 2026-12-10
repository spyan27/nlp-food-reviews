"""
Shared data cleaning for all three methods (logistic regression, rules, LLM).

Every method should get its data from load_clean() so they train and test on
exactly the same reviews with the same labels. Method-specific text processing
(lowercasing, stop words, tokenizing) stays inside each method.

    from clean import load_clean
    df = load_clean()

    python clean.py     # print a summary and run the sanity checks
"""
import html
import re
from pathlib import Path

import pandas as pd

DATA = "Reviews.csv.xz"
SPLIT_DIR = Path("splits")

MIN_VOTES = 5             # keep reviews with at least this many helpfulness votes
HELPFUL_THRESHOLD = 0.5   # helpful if ratio > this; reviews at exactly 0.5 are NOT helpful

# Expected output of load_clean() on the current data. If a cleaning change moves
# these, the saved splits/ and the paid LLM results no longer line up.
EXPECTED_ROWS = 47_871
EXPECTED_HELPFUL_RATE = 0.806

COLUMNS = [
    "Id", "ProductId", "UserId", "Score", "Time",
    "Summary", "Text",
    "HelpfulnessNumerator", "HelpfulnessDenominator",
    "helpful_ratio", "helpful",
]

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def clean_text(s) -> str:
    """Remove HTML tags, decode entities (&amp; -> &), collapse whitespace."""
    s = _TAG.sub(" ", str(s))
    s = html.unescape(s)
    return _SPACE.sub(" ", s).strip()


def load_clean(path: str = DATA) -> pd.DataFrame:
    """Load reviews, filter, dedupe, clean text, and add the binary label.

    Steps, in order:
      1. Keep reviews with >= MIN_VOTES helpfulness votes.
      2. Drop corrupt rows where helpful votes > total votes.
      3. Drop duplicate reviews. The dataset repeats the same review across
         product variants; left in, copies land in both train and test.
         Done on the RAW text, before cleaning, so the row set matches the
         saved splits/ (cleaning first would merge ~55 more near-copies).
      4. Clean Text and Summary (HTML tags, entities, whitespace).
      5. Label: helpful = 1 if helpful_ratio > HELPFUL_THRESHOLD.
    """
    df = pd.read_csv(path)  # pandas reads .xz directly

    df = df[df.HelpfulnessDenominator >= MIN_VOTES]
    df = df[df.HelpfulnessNumerator <= df.HelpfulnessDenominator]
    df = df.dropna(subset=["Text"])
    df = df.drop_duplicates(subset=["Text"], keep="first").copy()

    df["Text"] = df.Text.map(clean_text)
    df["Summary"] = df.Summary.fillna("").map(clean_text)

    df["helpful_ratio"] = df.HelpfulnessNumerator / df.HelpfulnessDenominator
    df["helpful"] = (df.helpful_ratio > HELPFUL_THRESHOLD).astype(int)

    return df[COLUMNS].reset_index(drop=True)


def check_clean(df: pd.DataFrame, split_dir: Path = SPLIT_DIR) -> None:
    """Fail loudly if the cleaned data no longer matches what the splits expect."""
    assert len(df) == EXPECTED_ROWS, f"expected {EXPECTED_ROWS:,} rows, got {len(df):,}"
    rate = df.helpful.mean()
    assert abs(rate - EXPECTED_HELPFUL_RATE) < 0.001, f"helpful rate {rate:.4f}, expected ~{EXPECTED_HELPFUL_RATE}"
    assert df.Id.is_unique, "duplicate Ids"
    assert (df.Text.str.len() > 0).all(), "empty Text after cleaning"
    # Only real HTML tags: reviewers also type things like "<g>" or "<<UPDATE>>",
    # stored escaped (&lt;g>) in the raw data, which unescaping correctly restores.
    assert not df.Text.str.contains(r"</?(?:a|br|p|span|div|i|b)\b[^>]*>").any(), "HTML tags left in Text"

    if split_dir.exists():
        ids = set(df.Id)
        for f in sorted(split_dir.glob("*_ids.csv")):
            missing = set(pd.read_csv(f).Id) - ids
            assert not missing, f"{f.name}: {len(missing)} Ids not in cleaned data"


if __name__ == "__main__":
    df = load_clean()
    print(f"{len(df):,} reviews  |  helpful rate {df.helpful.mean():.3f}")
    print(f"ties at exactly {HELPFUL_THRESHOLD} (labeled not helpful): {(df.helpful_ratio == HELPFUL_THRESHOLD).sum():,}")
    print(f"empty summaries: {(df.Summary == '').sum()}")
    check_clean(df)
    print("all checks passed")
