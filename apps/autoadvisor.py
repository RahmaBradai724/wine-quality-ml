"""Auto-Advisor : donne-lui un CSV, il compare KNN / SVM / MLP tout seul.
Lancer :  streamlit run autoadvisor.py
"""
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "data" / "jusquality.csv"
import base64
import html as _html
import io
import re
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
SEED = 42
COLORS = {"KNN": "#e07b39", "SVM": "#3b7dd8", "MLP": "#2a9d6f"}
NAMES = ["KNN", "SVM", "MLP"]

st.set_page_config(page_title="Auto-Advisor", page_icon="🤖", layout="wide")


# =====================================================================
# 1. Diagnostic et préparation
# =====================================================================
def prepare(df, target, thr=None, max_rows=6000):
    """Nettoie les données et renvoie X, y, infos (journal des corrections)."""
    log = []   # (niveau, texte) ; niveau : fix | warn | ok
    df = df.copy()
    n0 = len(df)
    df = df.dropna(subset=[target])
    if len(df) < n0:
        log.append(("fix", f"{n0 - len(df)} lignes sans valeur cible supprimées."))

    dups = int(df.duplicated().sum())
    if dups:
        log.append(("fix", f"**{dups} doublons** ({dups / len(df):.1%}) supprimés : ils pouvaient se retrouver à la fois dans le train et le test."))
        df = df.drop_duplicates()
    else:
        log.append(("ok", "Aucun doublon."))

    # --- cible ---
    y_raw = df[target]
    if thr is not None:
        y_codes = (pd.to_numeric(y_raw) >= thr).astype(int).values
        uniques = np.array([f"< {thr:g}", f">= {thr:g}"])
        log.append(("fix", f"Cible continue binarisée : « bon » = valeur ≥ {thr:g}."))
    else:
        y_codes, uniques = pd.factorize(y_raw, sort=True)
        uniques = np.array([str(u) for u in uniques])
    X = df.drop(columns=[target]).reset_index(drop=True)
    y = pd.Series(y_codes).reset_index(drop=True)

    counts = y.value_counts()
    small = counts[counts < 10].index
    if len(small):
        keep = ~y.isin(small)
        log.append(("fix", f"{int((~keep).sum())} lignes de classes trop rares (< 10 exemples) supprimées."))
        X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
        remap = {c: i for i, c in enumerate(sorted(y.unique()))}
        uniques = uniques[sorted(remap)]
        y = y.map(remap)
    if y.nunique() < 2:
        raise ValueError("La cible n'a qu'une seule classe exploitable.")
    if y.nunique() == 2 and y.mean() > 0.5:      # classe minoritaire = 1
        y = 1 - y
        uniques = uniques[::-1]

    # --- colonnes inutiles ---
    for c in list(X.columns):
        n_u = X[c].nunique(dropna=True)
        if n_u <= 1:
            X = X.drop(columns=c); log.append(("fix", f"Colonne **{c}** constante : supprimée."))
        elif re.search(r"(^id$|_id$|^index$|^unnamed)", str(c), re.I):
            X = X.drop(columns=c); log.append(("fix", f"Colonne **{c}** ressemble à un identifiant : supprimée."))
        elif X[c].dtype == object and (n_u > 50 or n_u / len(X) > 0.5):
            X = X.drop(columns=c); log.append(("fix", f"Colonne texte **{c}** ({n_u} valeurs distinctes) : supprimée."))

    # --- fuite de données ---
    leaks = []
    idx = np.random.RandomState(SEED).choice(len(X), min(len(X), 3000), replace=False)
    Xs, ys = X.iloc[idx], y.iloc[idx]
    base = ys.value_counts(normalize=True).max()
    for c in X.columns:
        try:
            if pd.api.types.is_numeric_dtype(X[c]):
                col = Xs[[c]].fillna(Xs[c].median())
                sc = cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=SEED), col, ys,
                                     cv=3, scoring="balanced_accuracy").mean()
                flag = sc >= 0.97
            else:
                g = pd.crosstab(Xs[c].fillna("NA"), ys)
                purity = g.max(axis=1).sum() / g.values.sum()
                sc, flag = purity, (purity >= 0.99 and purity - base > 0.1)
            if flag:
                leaks.append((c, float(sc)))
        except Exception:
            pass
    if leaks:
        for c, sc in leaks:
            log.append(("fix", f"🚨 **Fuite de données probable : {c}** (une seule colonne prédit la cible à {sc:.0%}). Supprimée."))
        X = X.drop(columns=[c for c, _ in leaks])
    else:
        log.append(("ok", "Aucune fuite de données évidente détectée."))
    if X.shape[1] == 0:
        raise ValueError("Plus aucune colonne exploitable après nettoyage.")

    # --- manquants ---
    miss = X.isna().mean()
    if (miss > 0).any():
        worst = miss.idxmax()
        log.append(("fix", f"Valeurs manquantes dans {(miss > 0).sum()} colonne(s) (max : {worst}, {miss.max():.0%}) : imputées (médiane ou valeur la plus fréquente)."))
    else:
        log.append(("ok", "Aucune valeur manquante."))

    # --- déséquilibre ---
    shares = y.value_counts(normalize=True).sort_index()
    minority = float(shares.min())
    if minority < 0.30:
        log.append(("warn", f"**Classes déséquilibrées** : la plus rare ne pèse que {minority:.0%}. L'accuracy seule est trompeuse : on juge au F1 et à l'AUC."))
    else:
        log.append(("ok", f"Classes plutôt équilibrées (la plus rare : {minority:.0%})."))

    # --- taille ---
    sampled = False
    if len(X) > max_rows:
        X, _, y, _ = train_test_split(X, y, train_size=max_rows, stratify=y, random_state=SEED)
        X, y = X.reset_index(drop=True), y.reset_index(drop=True)
        sampled = True
        log.append(("warn", f"Jeu de données volumineux : échantillon stratifié de {max_rows} lignes utilisé pour rester rapide."))

    info = dict(log=log, classes=list(uniques), minority=minority, leaks=leaks, dups=dups,
                n_rows=len(X), n_features=X.shape[1], sampled=sampled, binary=(y.nunique() == 2),
                baseline_acc=float(shares.max()))
    return X, y, info


# =====================================================================
# 2. Modèles
# =====================================================================
def build_search(X, binary):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    parts = []
    if num:
        parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num))
    if cat:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat))
    pre = ColumnTransformer(parts)
    svm = SVC(kernel="rbf", probability=not binary, random_state=SEED)
    return num, {
        "KNN": (Pipeline([("pre", clone(pre)), ("m", KNeighborsClassifier())]),
                {"m__n_neighbors": [3, 7, 15, 25], "m__weights": ["uniform", "distance"]}),
        "SVM": (Pipeline([("pre", clone(pre)), ("m", svm)]),
                {"m__C": [1, 10], "m__gamma": ["scale", 0.1]}),
        "MLP": (Pipeline([("pre", clone(pre)), ("m", MLPClassifier(max_iter=600, early_stopping=True, random_state=SEED))]),
                {"m__hidden_layer_sizes": [(32,), (64, 32)], "m__alpha": [1e-4, 1e-2]}),
    }


def get_score(model, X, binary):
    if binary:
        return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)
    return model.predict_proba(X)


def evaluate(model, X, y, binary):
    avg = "binary" if binary else "macro"
    pred = model.predict(X)
    try:
        sc = get_score(model, X, binary)
        auc = roc_auc_score(y, sc) if binary else roc_auc_score(y, sc, multi_class="ovr", average="macro")
    except Exception:
        auc = np.nan
    return dict(Accuracy=accuracy_score(y, pred),
                F1=f1_score(y, pred, average=avg, zero_division=0),
                Precision=precision_score(y, pred, average=avg, zero_division=0),
                Recall=recall_score(y, pred, average=avg, zero_division=0),
                AUC=auc)


def main_f1(model, X, y, binary):
    return f1_score(y, model.predict(X), average="binary" if binary else "macro", zero_division=0)


# =====================================================================
# 3. Analyse complète
# =====================================================================
def analyze(X, y, info, progress):
    binary = info["binary"]
    scoring = "f1" if binary else "f1_macro"
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    num, searches = build_search(X, binary)
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    best, params, cv_scores = {}, {}, {}
    for i, (name, (pipe, grid)) in enumerate(searches.items()):
        progress(0.05 + 0.25 * i, f"Entraînement et réglage de {name} (GridSearchCV)…")
        gs = GridSearchCV(pipe, grid, scoring=scoring, cv=cv, n_jobs=1).fit(X_tr, y_tr)
        best[name] = gs.best_estimator_
        params[name] = {k.replace("m__", ""): v for k, v in gs.best_params_.items()}
        cv_scores[name] = gs.best_score_

    progress(0.82, "Évaluation sur le jeu de test…")
    rows, times = [], {}
    for n, m in best.items():
        r = evaluate(m, X_te, y_te, binary)
        t = time.time(); clone(m).fit(X_tr, y_tr); ft = time.time() - t
        t = time.time(); m.predict(X_te); pt = time.time() - t
        r.update({"Entraînement (s)": ft, "Prédiction (ms/1000)": pt / len(X_te) * 1e6})
        rows.append(pd.Series(r, name=n))
    results = pd.DataFrame(rows)

    # référence : meilleure variable seule (binaire)
    single = None
    if binary and num:
        aucs = {c: roc_auc_score(y_tr, X_tr[c].fillna(X_tr[c].median())) for c in num}
        c = max(aucs, key=lambda k: abs(aucs[k] - 0.5))
        s = 1 if aucs[c] >= 0.5 else -1
        single = (c, roc_auc_score(y_te, s * X_te[c].fillna(X_tr[c].median())))

    # --- stress tests ---
    sds = X_tr[num].std().replace(0, 1) if num else None
    stress = {}
    progress(0.86, "Stress test : bruit…")
    if num:
        noise = {n: {} for n in NAMES}
        for lv in [0.0, 0.5, 1.0]:
            for n in NAMES:
                vals = []
                for s in range(2):
                    Xn = X_te.copy()
                    Xn[num] = Xn[num] + np.random.RandomState(s).normal(0, lv, (len(Xn), len(num))) * sds.values
                    vals.append(main_f1(best[n], Xn, y_te, binary))
                noise[n][lv] = float(np.mean(vals))
        stress["noise"] = pd.DataFrame(noise)

    progress(0.92, "Stress test : peu de données…")
    frac = {n: {} for n in NAMES}
    for fr in [0.1, 0.25, 1.0]:
        for n in NAMES:
            vals = []
            for s in range(2):
                if fr < 1:
                    Xs, _, ys, _ = train_test_split(X_tr, y_tr, train_size=fr, stratify=y_tr, random_state=s)
                else:
                    Xs, ys = X_tr, y_tr
                try:
                    mm = clone(best[n]).fit(Xs, ys)
                    if binary:
                        vals.append(roc_auc_score(y_te, get_score(mm, X_te, binary)))
                    else:
                        vals.append(main_f1(mm, X_te, y_te, binary))
                except Exception:
                    vals.append(np.nan)
            frac[n][fr] = float(np.nanmean(vals))
    stress["fraction"] = pd.DataFrame(frac)
    stress["fraction_metric"] = "AUC" if binary else "F1 macro"

    if binary and info["minority"] > 0.08:
        progress(0.97, "Stress test : déséquilibre extrême…")
        pos_i, neg_i = y_tr[y_tr == 1].index, y_tr[y_tr == 0].index
        n_pos = max(3, int(len(neg_i) * 0.05 / 0.95))
        imb = {}
        for n in NAMES:
            vals = []
            for s in range(2):
                sel = np.r_[np.random.RandomState(s).choice(pos_i, min(n_pos, len(pos_i)), replace=False), neg_i]
                mm = clone(best[n]).fit(X_tr.loc[sel], y_tr.loc[sel])
                vals.append(recall_score(y_te, mm.predict(X_te), zero_division=0))
            imb[n] = float(np.mean(vals))
        stress["imbalance"] = pd.Series(imb)

    roc = {}
    if binary:
        for n, m in best.items():
            fpr, tpr, _ = roc_curve(y_te, get_score(m, X_te, binary))
            roc[n] = (fpr, tpr)
    progress(1.0, "Terminé.")
    return dict(results=results, params=params, cv=cv_scores, stress=stress, single=single, roc=roc,
                n_train=len(X_tr), n_test=len(X_te), binary=binary, info=info)


# =====================================================================
# 4. Verdict automatique
# =====================================================================
def f(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def verdict(res):
    R, S, info = res["results"], res["stress"], res["info"]
    out, rec = [], {}
    key = "AUC" if R["AUC"].notna().all() else "F1"
    ranked = R.sort_values([key, "F1"], ascending=False)
    top = ranked.index[0]
    f1_spread = R["F1"].max() - R["F1"].min()
    auc_gap = ranked[key].iloc[0] - ranked[key].iloc[1]
    rec["global"] = top
    out.append(f"🏆 **Meilleur modèle global : {top}** ({key} {f(ranked[key].iloc[0], 3)}, F1 {f(ranked.loc[top, 'F1'], 3)}).")
    if f1_spread < 0.02 and auc_gap < 0.02:
        out.append("⚠️ Les trois modèles sont **quasi à égalité** (écarts < 0,02) : sur un seul split, la différence n'est pas significative. Choisissez selon vos contraintes (vitesse, données, bruit).")
    elif auc_gap >= 0.02:
        out.append(f"{top} se détache nettement sur le {key} (+{f(auc_gap, 3)} sur le second).")

    base = info["baseline_acc"]
    best_acc = R["Accuracy"].max()
    out.append(f"📏 Référence « toujours la classe majoritaire » : accuracy {f(base * 100, 1)} %. Le meilleur modèle atteint {f(best_acc * 100, 1)} %"
               + (" : **gain faible**, l'accuracy est trompeuse ici." if best_acc - base < 0.05 else "."))
    if res["single"]:
        c, a = res["single"]
        msg = f"🔎 La seule variable **{c}** donne déjà une AUC de {f(a, 3)}."
        if key == "AUC" and R["AUC"].max() - a < 0.08:
            msg += " Les modèles n'apportent qu'un gain modeste par rapport à cette règle simple : les variables disponibles portent peu d'information supplémentaire."
        out.append(msg)

    if "noise" in S:
        nz = S["noise"]
        n_best = nz.loc[1.0].idxmax()
        drop = (nz.loc[0.0] - nz.loc[1.0]) / nz.loc[0.0].replace(0, np.nan)
        worst = drop.idxmax()
        rec["noise"] = n_best
        t = f"📡 **Bruit** : à bruit fort (1 écart-type), {n_best} résiste le mieux (F1 {f(nz.loc[1.0, n_best])})."
        if drop[worst] > 0.5:
            t += f" **{worst}** perd {drop[worst]:.0%} de son F1 : fragile."
        out.append(t)
    fr = S["fraction"]
    n_low = fr.loc[0.1].idxmax()
    rec["low"] = n_low
    m = S["fraction_metric"]
    out.append(f"📉 **Peu de données** (10 % du train) : {n_low} est le meilleur ({m} {f(fr.loc[0.1, n_low])}), "
               f"contre {f(fr.loc[0.1].min())} pour le plus faible. Avec 100 % : {fr.loc[1.0].idxmax()} ({f(fr.loc[1.0].max())}).")
    if "imbalance" in S:
        im = S["imbalance"]
        rec["imb"] = im.idxmax()
        t = f"⚖️ **Classe rare** (5 % dans le train) : meilleur recall sur la classe minoritaire = {im.idxmax()} ({f(im.max())})."
        if im.max() < 0.3:
            t += " Aucun modèle ne tient sans correction : essayez `class_weight`, SMOTE ou un seuil de décision ajusté."
        out.append(t)
    fast = R["Prédiction (ms/1000)"].idxmin()
    rec["fast"] = fast
    out.append(f"⚡ **Vitesse** : prédiction la plus rapide = {fast} ({f(R.loc[fast, 'Prédiction (ms/1000)'], 1)} ms / 1000 lignes) ; "
               f"entraînement le plus rapide = {R['Entraînement (s)'].idxmin()} ({f(R['Entraînement (s)'].min(), 3)} s).")

    table = pd.DataFrame({
        "Situation": ["Meilleur classement global", "Peu de données", "Mesures bruitées", "Prédiction rapide"]
                     + (["Classe rare"] if "imbalance" in S else []),
        "Modèle conseillé": [rec["global"], rec["low"], rec.get("noise", "-"), rec["fast"]]
                            + ([rec["imb"] + " (avec correction)"] if "imbalance" in S else []),
    })
    return out, table


# =====================================================================
# 5. Graphiques et rapport
# =====================================================================
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def make_figures(res):
    R, S = res["results"], res["stress"]
    figs = {}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    cols = [c for c in ["Accuracy", "F1", "Recall", "AUC"] if R[c].notna().all()]
    R[cols].T.plot(kind="bar", ax=ax, rot=0, width=0.8, color=[COLORS[m] for m in R.index])
    ax.axhline(res["info"]["baseline_acc"], ls="--", c="gray", lw=1)
    ax.set_ylim(0, 1.05); ax.set_title("Métriques sur le jeu de test (pointillé = classe majoritaire)"); style(ax)
    figs["Métriques"] = fig
    if res["roc"]:
        fig, ax = plt.subplots(figsize=(5, 3.8))
        for n, (fpr, tpr) in res["roc"].items():
            ax.plot(fpr, tpr, color=COLORS[n], lw=2, label=f"{n} (AUC {R.loc[n, 'AUC']:.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=1); ax.legend(loc="lower right"); ax.set_title("Courbes ROC"); style(ax)
        figs["ROC"] = fig
    if "noise" in S:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        S["noise"].plot(marker="o", ax=ax, lw=2, color=[COLORS[c] for c in S["noise"]])
        ax.set_xlabel("Niveau de bruit (× écart-type)"); ax.set_ylabel("F1"); ax.set_title("Robustesse au bruit"); style(ax)
        figs["Bruit"] = fig
    fig, ax = plt.subplots(figsize=(5, 3.6))
    fr = S["fraction"].copy(); fr.index = [f"{int(i * 100)} %" for i in fr.index]
    fr.plot(marker="o", ax=ax, lw=2, color=[COLORS[c] for c in fr])
    ax.set_xlabel("Part des données d'entraînement"); ax.set_ylabel(S["fraction_metric"]); ax.set_title("Besoin en données"); style(ax)
    figs["Données"] = fig
    if "imbalance" in S:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        S["imbalance"].plot(kind="bar", ax=ax, rot=0, color=[COLORS[c] for c in S["imbalance"].index])
        ax.set_ylim(0, 1); ax.set_title("Recall de la classe rare (5 % dans le train)"); style(ax)
        figs["Déséquilibre"] = fig
    return figs


def fig_b64(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode()


def report_html(res, bullets, table, figs, dataset_name, target):
    info = res["info"]
    def md(s): return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", _html.escape(s).replace("`", ""))
    imgs = "".join(f'<div class="fig"><img src="data:image/png;base64,{fig_b64(fg)}"></div>' for fg in figs.values())
    log = "".join(f"<li>{md(t)}</li>" for _, t in info["log"])
    return f"""<!doctype html><html lang="fr"><meta charset="utf-8"><title>Rapport Auto-Advisor</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:980px;margin:32px auto;padding:0 20px;color:#2A0F1A}}
h1{{color:#B3394C}} h2{{border-bottom:2px solid #B3394C;padding-bottom:4px;margin-top:36px}}
table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:6px 12px;text-align:right}} th{{background:#f1e6dc}}
.fig{{display:inline-block;vertical-align:top;margin:8px}} img{{max-width:460px}} li{{margin:6px 0}}</style>
<h1>Rapport Auto-Advisor</h1>
<p>Jeu de données : <b>{_html.escape(dataset_name)}</b> · cible : <b>{_html.escape(str(target))}</b> · {info['n_rows']} lignes · {info['n_features']} variables · train {res['n_train']} / test {res['n_test']}</p>
<h2>Diagnostic des données</h2><ul>{log}</ul>
<h2>Verdict</h2><ul>{''.join(f'<li>{md(b)}</li>' for b in bullets)}</ul>
{table.to_html(index=False)}
<h2>Résultats détaillés</h2>{res['results'].round(3).to_html()}
<p>Hyperparamètres retenus : {_html.escape('; '.join(f'{k} = {v}' for k, v in res['params'].items()))}</p>
<h2>Graphiques</h2>{imgs}
<p style="color:#888;margin-top:40px">Un seul découpage train/test : les petits écarts ne sont pas significatifs.</p></html>"""


# =====================================================================
# 6. Interface
# =====================================================================
st.title("🤖 Auto-Advisor")
st.caption("Importe un CSV : l'application nettoie les données, détecte les pièges, entraîne KNN, SVM et MLP, les met sous stress et te dit lequel choisir.")

with st.sidebar:
    st.header("1. Données")
    src = st.radio("Source", ["Exemple : vin (jusquality.csv)", "Importer un CSV"])
    df, name = None, ""
    if src.startswith("Exemple"):
        try:
            df, name = pd.read_csv(DATA), "jusquality.csv (vin)"
        except FileNotFoundError:
            st.error("data/jusquality.csv introuvable.")
    else:
        up = st.file_uploader("Fichier CSV", type=["csv"])
        if up is not None:
            try:
                df, name = pd.read_csv(up, sep=None, engine="python"), up.name
            except Exception as e:
                st.error(f"Lecture impossible : {e}")

    target, thr = None, None
    if df is not None:
        st.header("2. Cible")
        default = list(df.columns).index("qualitary_binary") if "qualitary_binary" in df.columns else len(df.columns) - 1
        target = st.selectbox("Colonne à prédire", list(df.columns), index=default)
        s = df[target]
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
            st.info("Cible numérique continue : on la transforme en « bon / pas bon ».")
            thr = st.number_input("Seuil (valeur ≥ seuil = classe positive)", value=float(s.median()))
        st.header("3. Lancer")
        go = st.button("🚀 Lancer l'analyse", type="primary")
    else:
        go = False

if df is None:
    st.info("👈 Choisis un jeu de données dans la barre latérale pour commencer.")
    st.stop()

if go:
    box = st.status("Analyse en cours…", expanded=True)
    bar = st.progress(0.0)
    def progress(p, msg):
        bar.progress(min(p, 1.0)); box.write(msg)
    try:
        progress(0.02, "Diagnostic et nettoyage des données…")
        Xc, yc, info = prepare(df, target, thr)
        res = analyze(Xc, yc, info, progress)
        bullets, table = verdict(res)
        figs = make_figures(res)
        st.session_state["out"] = dict(res=res, bullets=bullets, table=table, figs=figs, name=name, target=target)
        box.update(label="Analyse terminée ✅", state="complete", expanded=False)
        bar.empty()
    except Exception as e:
        box.update(label="Échec de l'analyse", state="error")
        st.session_state.pop("out", None)
        st.error(f"{e}")

out = st.session_state.get("out")
if out is None:
    st.subheader("Aperçu des données")
    st.dataframe(df.head(50), width="stretch")
    st.caption(f"{df.shape[0]} lignes · {df.shape[1]} colonnes. Clique sur « Lancer l'analyse ».")
    st.stop()

res, bullets, table, figs = out["res"], out["bullets"], out["table"], out["figs"]
info, R = res["info"], res["results"]
t1, t2, t3, t4 = st.tabs(["🩺 Diagnostic", "📊 Résultats", "🔥 Stress tests", "🏆 Verdict et rapport"])

with t1:
    st.subheader("Ce que l'application a trouvé et corrigé")
    icon = {"fix": "🛠️", "warn": "⚠️", "ok": "✅"}
    for lvl, txt in info["log"]:
        st.markdown(f"{icon[lvl]} {txt}")
    c = st.columns(4)
    c[0].metric("Lignes utilisées", info["n_rows"]); c[1].metric("Variables", info["n_features"])
    c[2].metric("Classes", len(info["classes"])); c[3].metric("Classe la plus rare", f"{info['minority']:.0%}")

with t2:
    st.subheader(f"Performance sur {res['n_test']} exemples jamais vus")
    st.dataframe(R.round(3).style.background_gradient(cmap="Greens", subset=["Accuracy", "F1", "Recall", "AUC"], axis=0),
                 width="stretch")
    st.caption("Hyperparamètres retenus : " + " · ".join(f"**{k}** {v}" for k, v in res["params"].items()))
    c1, c2 = st.columns([3, 2])
    c1.pyplot(figs["Métriques"])
    if "ROC" in figs:
        c2.pyplot(figs["ROC"])

with t3:
    st.subheader("Que se passe-t-il quand les conditions se dégradent ?")
    cols = st.columns(3)
    k = 0
    for nm in ["Bruit", "Données", "Déséquilibre"]:
        if nm in figs:
            cols[k % 3].pyplot(figs[nm]); k += 1
    if "noise" not in res["stress"]:
        st.caption("Pas de variable numérique : test de bruit ignoré.")

with t4:
    st.subheader("Verdict automatique")
    for b in bullets:
        st.markdown(f"- {b}")
    st.markdown("#### Quel modèle selon la situation ?")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("⚠️ Un seul découpage train/test : les petits écarts ne sont pas significatifs.")
    rep = report_html(res, bullets, table, figs, out["name"], out["target"])
    st.download_button("📥 Télécharger le rapport (HTML)", rep, file_name="rapport_auto_advisor.html", mime="text/html")
