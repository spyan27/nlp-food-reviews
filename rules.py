import json
import time
from pathlib import Path

import re
import numpy as np
import pandas as pd
import textstat
from sklearn.metrics import accuracy_score, f1_score, classification_report

from make_split import get_splits

# 1-2. Shared cleaning + splits (clean.py, make_split.py): >=5 votes, corrupt rows
# and duplicate reviews dropped, HTML removed, helpful = >50% of voters.
# train excludes dev; dev picks the cutoff; test is the shared test set.
splits = get_splits()
train, dev, test = splits["train"], splits["dev"], splits["test"]

# 3. Features
TOK  = re.compile(r"[a-z']+")
SPEC = re.compile(r'\$\s?\d+|\b\d+(?:\.\d+)?\s?(?:%|oz|lbs?|g|mg|grams?|calories|cups?|pack|count)?\b', re.I)
COMP = re.compile(r'\b(?:than|compared (?:to|with)|instead of|similar to|unlike|better|worse|prefer)\b', re.I)

# Can play around with these (placeholders)
HELPFUL_WORDS = {'ingredients', 'texture', 'sodium', 'sugar', 'protein', 'expiration',
                 'shipping', 'package', 'brand', 'aftertaste', 'calories'}
VAGUE_WORDS   = {'yummy', 'awesome', 'love', 'amazing', 'best', 'great', 'delicious'}

def featurize(texts):
    rows = []
    for t in texts:
        clean = str(t)
        toks = TOK.findall(clean.lower())
        n = max(len(toks), 1)
        rows.append({
            'length':      len(toks),
            'lexicon':     (sum(w in HELPFUL_WORDS for w in toks) - sum(w in VAGUE_WORDS for w in toks)) / n,
            'specificity': len(SPEC.findall(clean)) / n * 100,
            'comparison':  len(COMP.findall(clean)) / n * 100,
            'readability': np.clip(textstat.flesch_reading_ease(clean), 0, 100),
        })
    return pd.DataFrame(rows)

# Timing for the cost comparison in compare_results.ipynb:
# "fit" = everything that uses train/dev (features, scaling, cutoff search),
# "predict" = featurizing and scoring the test set.
t_fit = time.perf_counter()
X_tr, X_dv = featurize(train['Text']), featurize(dev['Text'])

# 4. Scale to [0, 1]: clip at 5th/95th percentile of train
lo, hi = X_tr.quantile(0.05), X_tr.quantile(0.95)
scale = lambda X: (X.clip(lo, hi, axis=1) - lo) / (hi - lo + 1e-9)

# 5. Hand-set weights (placeholders)
WEIGHTS = {'length': 2.0, 'lexicon': 1.0, 'specificity': 1.0, 'comparison': 0.5, 'readability': -0.5}
score = lambda X: sum(w * scale(X)[c] for c, w in WEIGHTS.items())

# 6. Cutoff that maximizes macro-F1 on dev
s_dv = score(X_dv)
grid = np.quantile(s_dv, np.linspace(0.01, 0.99, 99))
cutoff = grid[np.argmax([f1_score(dev['helpful'], s_dv >= t, average='macro') for t in grid])]
fit_seconds = time.perf_counter() - t_fit

# 7. Evaluate
t_pred = time.perf_counter()
X_te = featurize(test['Text'])
pred = (score(X_te) >= cutoff).astype(int)
predict_seconds = time.perf_counter() - t_pred
print(f"train={len(train)}  dev={len(dev)}  test={len(test)}  helpful rate={test['helpful'].mean():.3f}")
print(f"majority baseline acc={test['helpful'].mean():.3f}  macro-F1={f1_score(test['helpful'], np.ones(len(test)), average='macro'):.3f}")
print(f"rules test acc={accuracy_score(test['helpful'], pred):.3f}  macro-F1={f1_score(test['helpful'], pred, average='macro'):.3f}")
print(classification_report(test['helpful'], pred, target_names=['not helpful', 'helpful']))

# 8. Save test-set predictions for compare_results.ipynb
out_dir = Path('results/rules')
out_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame({'Id': test['Id'], 'pred': pred}).to_csv(out_dir / 'test_predictions.csv', index=False)

# 9. Save timing for the cost comparison in compare_results.ipynb
(out_dir / 'timing.json').write_text(json.dumps({
    'fit_seconds': fit_seconds,
    'predict_seconds': predict_seconds,
    'n_predicted': len(test),
}, indent=2))