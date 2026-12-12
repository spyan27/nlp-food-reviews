import json
import time
from pathlib import Path

import re
import numpy as np
import pandas as pd
import textstat
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

from make_split import get_splits

splits = get_splits()
train, dev, test = splits["train"], splits["dev"], splits["test"]

TOK  = re.compile(r"[a-z']+")
SPEC = re.compile(r'\$\s?\d+|\b\d+(?:\.\d+)?\s?(?:%|oz|lbs?|g|mg|grams?|calories|cups?|pack|count)?\b', re.I)
COMP = re.compile(r'\b(?:than|compared (?:to|with)|instead of|similar to|unlike|better|worse|prefer)\b', re.I)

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

# timing for compare_results.ipynb
t_fit = time.perf_counter()
X_tr, X_dv = featurize(train['Text']), featurize(dev['Text'])

# Scale to [0, 1]: clip at 5th/95th percentile of train
lo, hi = X_tr.quantile(0.05), X_tr.quantile(0.95)
scale = lambda X: (X.clip(lo, hi, axis=1) - lo) / (hi - lo + 1e-9)
S_tr, S_dv = scale(X_tr), scale(X_dv)

# weight = 2(AUC - 0.5)
AUC = {c: roc_auc_score(train['helpful'], S_tr[c]) for c in S_tr}
WEIGHTS = {c: 2 * (a - 0.5) for c, a in AUC.items()}
FEATS = list(WEIGHTS)

def score(S, feats):
    return sum(WEIGHTS[c] * S[c] for c in feats)

# find cutoff that maximizes macro-f1 on dev, use that as fixed for test
def best_cutoff(s, y):
    best_t, best_f1 = None, -1
    for t in np.unique(s):
        f = f1_score(y, s >= t, average='macro')
        if f > best_f1:
            best_t, best_f1 = t, f
    return best_t, best_f1

cutoff, dev_f1 = best_cutoff(score(S_dv, FEATS), dev['helpful'])
fit_seconds = time.perf_counter() - t_fit

print("per feature AUC on train, weight")
for c in FEATS:
    print(f"  {c:<12} AUC={AUC[c]:.3f}  w={WEIGHTS[c]:+.3f}")

t_pred = time.perf_counter()
S_te = scale(featurize(test['Text']))
pred = (score(S_te, FEATS) >= cutoff).astype(int)
predict_seconds = time.perf_counter() - t_pred

y = test['helpful']
print(f"train={len(train)}  dev={len(dev)}  test={len(test)}  helpful rate={test['helpful'].mean():.3f}")
print(f"majority baseline acc={test['helpful'].mean():.3f}  macro-F1={f1_score(test['helpful'], np.ones(len(test)), average='macro'):.3f}")
print(f"rules dev macro-F1={dev_f1:.3f}  test acc={accuracy_score(y, pred):.3f}  macro-F1={f1_score(y, pred, average='macro'):.3f}")
print(classification_report(test['helpful'], pred, target_names=['not helpful', 'helpful']))

# drop-one ablation for analysis
configs = {'none': FEATS}
for c in FEATS:
    configs[c] = [f for f in FEATS if f != c]
configs['length only'] = ['length']

abl = []
for name, keep in configs.items():
    t, f = best_cutoff(score(S_dv, keep), dev['helpful'])
    abl.append({
        'dropped': name,
        'dev_macro_f1': f,
        'test_macro_f1': f1_score(y, score(S_te, keep) >= t, average='macro'),
    })
abl = pd.DataFrame(abl).round(3)
print("drop-one ablation:")
print(abl.to_string(index=False))

out_dir = Path('results/rules')
out_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame({'Id': test['Id'], 'pred': pred}).to_csv(out_dir / 'test_predictions.csv', index=False)
abl.to_csv(out_dir / 'ablation.csv', index=False)
(out_dir / 'weights.json').write_text(json.dumps({
    'auc': AUC, 'weights': WEIGHTS, 'cutoff': float(cutoff),
}, indent=2))
(out_dir / 'timing.json').write_text(json.dumps({
    'fit_seconds': fit_seconds,
    'predict_seconds': predict_seconds,
    'n_predicted': len(test),
}, indent=2))