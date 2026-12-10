import json, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
warnings.filterwarnings("ignore")
SEED = 42
csv, out = sys.argv[1], sys.argv[2]
raw = pd.read_csv(csv)
D = {}
D["raw_n"] = len(raw); D["dups"] = int(raw.duplicated().sum())
ct = pd.crosstab(raw.quality_raw, raw.qualitary_binary)
D["leak"] = [[int(q), int(ct.loc[q, 0]), int(ct.loc[q, 1])] for q in ct.index]
df = raw.drop_duplicates()
D["n"] = len(df)
X = df.drop(columns=["quality_raw", "qualitary_binary", "red_white"]); y = df.qualitary_binary
D["pos_rate"] = float(y.mean()); D["features"] = list(X.columns)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
D["n_train"], D["n_test"] = len(X_tr), len(X_te); D["baseline"] = float(1 - y_te.mean())

# histogram alcohol
bins = np.arange(8, 14.6, 0.5)
D["hist"] = {"bins": [float(b) for b in bins[:-1]],
             "bad": np.histogram(df[y == 0].alcohol, bins)[0].tolist(),
             "good": np.histogram(df[y == 1].alcohol, bins)[0].tolist()}

def mk(name, p):
    m = {"KNN": lambda: KNeighborsClassifier(n_neighbors=p, weights="distance"),
         "SVM": lambda: SVC(C=p, gamma=0.3, random_state=SEED),
         "MLP": lambda: MLPClassifier(hidden_layer_sizes=(p, max(p // 2, 4)), alpha=1e-4, max_iter=800, early_stopping=True, random_state=SEED)}[name]()
    return Pipeline([("sc", StandardScaler()), ("m", m)])
def sc(m, X): return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)
def r3(v): return round(float(v), 4)

SWEEP = {"KNN": [1, 3, 5, 9, 15, 25, 41], "SVM": [0.5, 1, 5, 20, 50], "MLP": [8, 16, 32, 64, 128]}
DEFAULT = {"KNN": 3, "SVM": 20, "MLP": 64}
D["sweep"], best = {}, {}
for name, vals in SWEEP.items():
    D["sweep"][name] = []
    for p in vals:
        m = mk(name, p); t = time.time(); m.fit(X_tr, y_tr); ft = time.time() - t
        pred = m.predict(X_te); s = sc(m, X_te)
        fpr, tpr, _ = roc_curve(y_te, s)
        idx = np.unique(np.linspace(0, len(fpr) - 1, 50).astype(int))
        D["sweep"][name].append(dict(p=p, acc=r3(accuracy_score(y_te, pred)), prec=r3(precision_score(y_te, pred, zero_division=0)),
            rec=r3(recall_score(y_te, pred)), f1=r3(f1_score(y_te, pred)), auc=r3(roc_auc_score(y_te, s)),
            cm=confusion_matrix(y_te, pred).tolist(), time=r3(ft), roc=[[r3(fpr[i]), r3(tpr[i])] for i in idx]))
        if p == DEFAULT[name]: best[name] = m
D["default"] = DEFAULT
thr = X_tr.alcohol.median(); rule = (X_te.alcohol > thr).astype(int)
D["rule"] = dict(acc=r3(accuracy_score(y_te, rule)), f1=r3(f1_score(y_te, rule)), auc=r3(roc_auc_score(y_te, X_te.alcohol)), thr=float(thr))

# scaling
raw_m = {"KNN": KNeighborsClassifier(), "SVM": SVC(), "MLP": MLPClassifier(max_iter=800, random_state=SEED)}
D["scaling"] = {n: [r3(f1_score(y_te, clone(m).fit(X_tr, y_tr).predict(X_te))),
                    r3(f1_score(y_te, Pipeline([("sc", StandardScaler()), ("m", clone(m))]).fit(X_tr, y_tr).predict(X_te)))] for n, m in raw_m.items()}

# decision boundaries (2 features)
f2 = ["alcohol", "volatile acidity"]
A = X_tr[f2]; G = 70
xs = np.linspace(8, 14.2, G); ys = np.linspace(0.08, 0.8, G)
gx, gy = np.meshgrid(xs, ys); grid = pd.DataFrame({f2[0]: gx.ravel(), f2[1]: gy.ravel()})
D["boundary"] = {"x": [8, 14.2], "y": [0.08, 0.8], "G": G, "maps": {}}
for name in ["KNN", "SVM", "MLP"]:
    m = mk(name, {"KNN": 15, "SVM": 5, "MLP": 32}[name]).fit(A, y_tr)
    s = sc(m, grid)
    if name == "SVM": s = 1 / (1 + np.exp(-2 * s))
    D["boundary"]["maps"][name] = [round(float(v), 3) for v in s]
rng = np.random.RandomState(1); pi = rng.choice(len(X_te), 450, replace=False)
D["boundary"]["pts"] = [[r3(X_te.iloc[i].alcohol), r3(X_te.iloc[i]["volatile acidity"]), int(y_te.iloc[i])] for i in pi]

# challenge rounds
D["rounds"] = []
show = ["alcohol", "volatile acidity", "residual sugar", "density", "pH", "sulphates"]
for r in range(3):
    rg = np.random.RandomState(10 + r)
    idx = rg.permutation(np.r_[rg.choice(X_te[y_te == 1].index, 5, replace=False), rg.choice(X_te[y_te == 0].index, 5, replace=False)])
    sub = X_te.loc[idx]
    D["rounds"].append([dict(f={k: r3(sub.loc[i, k]) for k in show}, truth=int(y_te.loc[i]),
                             **{n: int(best[n].predict(sub.loc[[i]])[0]) for n in best}) for i in idx])
D["show"] = show

# stress
sds = X_tr.std().values; S = {}
S["noise"] = {"levels": [0, 0.25, 0.5, 0.75, 1.0], **{n: [] for n in best}}
for lv in S["noise"]["levels"]:
    for n, m in best.items():
        S["noise"][n].append(r3(np.mean([f1_score(y_te, m.predict(X_te + np.random.RandomState(s).normal(0, lv, X_te.shape) * sds)) for s in range(3)])))
S["data"] = {"levels": [5, 10, 25, 50, 100], **{n: [] for n in best}}
for fr in S["data"]["levels"]:
    for n, m in best.items():
        v = []
        for s in range(3):
            if fr < 100: Xs, _, ys_, _ = train_test_split(X_tr, y_tr, train_size=fr / 100, stratify=y_tr, random_state=s)
            else: Xs, ys_ = X_tr, y_tr
            v.append(roc_auc_score(y_te, sc(clone(m).fit(Xs, ys_), X_te)))
        S["data"][n].append(r3(np.mean(v)))
S["imb"] = {"levels": [21, 10, 5, 2], **{n: [] for n in best}}
pos_i, neg_i = y_tr[y_tr == 1].index, y_tr[y_tr == 0].index
for r in S["imb"]["levels"]:
    npos = len(pos_i) if r == 21 else int(len(neg_i) * r / 100 / (1 - r / 100))
    for n, m in best.items():
        v = []
        for s in range(3):
            sel = np.r_[np.random.RandomState(s).choice(pos_i, min(npos, len(pos_i)), replace=False), neg_i]
            v.append(recall_score(y_te, clone(m).fit(X_tr.loc[sel], y_tr.loc[sel]).predict(X_te)))
        S["imb"][n].append(r3(np.mean(v)))
S["speed"] = {}
for n, m in best.items():
    t = time.time(); clone(m).fit(X_tr, y_tr); ft = time.time() - t
    t = time.time(); m.predict(X_te); pt = time.time() - t
    S["speed"][n] = [r3(ft), r3(pt / len(X_te) * 1e6)]
D["stress"] = S
json.dump(D, open(out, "w"), ensure_ascii=False, separators=(",", ":"))
print("ok", len(json.dumps(D)) // 1024, "KB")
for n in best: print(n, [ (d["p"], d["f1"], d["auc"]) for d in D["sweep"][n]])
print(S)
print(D["scaling"], D["rule"])
