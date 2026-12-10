"""Interface simple : 3 boutons (KNN, SVM, MLP) + comparaison automatique.
Lancer :  streamlit run interface.py
"""
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "data" / "jusquality.csv"
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
COLOR = {"KNN": "#e07b39", "SVM": "#3b7dd8", "MLP": "#2a9d6f"}
INFO = {"KNN": ("Les voisins", "Regarde les vins les plus proches et vote."),
        "SVM": ("La frontière", "Trace la meilleure frontière entre bons et mauvais vins."),
        "MLP": ("Le réseau", "Réseau de neurones qui apprend des combinaisons de mesures.")}

st.set_page_config(page_title="Wine Quality", page_icon="🍷", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.card {border-radius: 16px; padding: 18px 20px 6px; color: white; margin-bottom: 8px;}
.card h3 {margin: 0; font-size: 1.6rem; color: white;} .card p {margin: 4px 0 10px; opacity: .92;}
.winner {background: #2A0F1A; color: #F7F1EA; border-radius: 16px; padding: 22px 26px; font-size: 1.15rem;}
.winner b {color: #E3B15A;}
div.stButton > button {width: 100%; font-weight: 600; border-radius: 10px;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load():
    df = pd.read_csv(DATA).drop_duplicates()
    X = df.drop(columns=["quality_raw", "qualitary_binary", "red_white"])
    y = df["qualitary_binary"]
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED), len(df)


(X_tr, X_te, y_tr, y_te), n_clean = load()


def make(name, p):
    clf = {"KNN": lambda: KNeighborsClassifier(n_neighbors=p, weights="distance"),
           "SVM": lambda: SVC(C=p, gamma=0.3, random_state=SEED),
           "MLP": lambda: MLPClassifier(hidden_layer_sizes=(p, p // 2), alpha=1e-4, max_iter=800,
                                         early_stopping=True, random_state=SEED)}[name]()
    return Pipeline([("sc", StandardScaler()), ("m", clf)])


def run(name, p):
    m = make(name, p)
    t = time.time(); m.fit(X_tr, y_tr); fit_t = time.time() - t
    pred = m.predict(X_te)
    s = m.predict_proba(X_te)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X_te)
    fpr, tpr, _ = roc_curve(y_te, s)
    st.session_state.setdefault("res", {})[name] = dict(
        param=p, model=m, pred=pred, fpr=fpr, tpr=tpr, time=fit_t,
        Accuracy=accuracy_score(y_te, pred), Precision=precision_score(y_te, pred, zero_division=0),
        Recall=recall_score(y_te, pred), F1=f1_score(y_te, pred), AUC=roc_auc_score(y_te, s))


# ------------------------------------------------------------ en-tête
st.title("🍷 Wine Quality : KNN, SVM ou MLP ?")
st.caption(f"{n_clean} vins (doublons supprimés) · {X_tr.shape[1]} mesures chimiques · "
           f"{y_te.mean():.0%} de bons vins · 75 % apprentissage / 25 % test")

# ------------------------------------------------------------ 3 cartes
PARAM = {"KNN": ("Nombre de voisins (k)", 1, 30, 3, 1),
         "SVM": ("Pénalité C", 1, 50, 20, 1),
         "MLP": ("Neurones (couche 1)", 8, 128, 64, 8)}
cols = st.columns(3)
for col, name in zip(cols, ["KNN", "SVM", "MLP"]):
    with col:
        t, d = INFO[name]
        st.markdown(f'<div class="card" style="background:{COLOR[name]}"><h3>{name} · {t}</h3><p>{d}</p></div>',
                    unsafe_allow_html=True)
        lab, lo, hi, dv, stp = PARAM[name]
        p = st.slider(lab, lo, hi, dv, stp, key=f"p_{name}")
        if st.button(f"▶ Lancer {name}", key=f"b_{name}"):
            with st.spinner(f"Entraînement de {name}…"):
                run(name, p)
        if name in st.session_state.get("res", {}):
            r = st.session_state["res"][name]
            st.success(f"F1 = {r['F1']:.3f} · AUC = {r['AUC']:.3f}")

if st.button("⚡ Tout lancer et comparer", type="primary"):
    with st.spinner("Entraînement des 3 modèles…"):
        for n in ["KNN", "SVM", "MLP"]:
            run(n, st.session_state[f"p_{n}"])

res = st.session_state.get("res", {})
if not res:
    st.info("Choisis un modèle et clique sur **Lancer**, ou lance les trois d'un coup.")
    st.stop()

# ------------------------------------------------------------ résultats
tab1, tab2 = st.tabs(["📋 Résultat par modèle", "🏆 Comparaison"])

with tab1:
    for name, r in res.items():
        st.markdown(f"#### {name}  <span style='color:#888;font-size:.9rem'>({PARAM[name][0]} = {r['param']}, entraîné en {r['time']:.2f} s)</span>",
                    unsafe_allow_html=True)
        c = st.columns([1, 1, 1, 1, 1, 2])
        for ci, k in zip(c, ["Accuracy", "Precision", "Recall", "F1", "AUC"]):
            ci.metric(k, f"{r[k]:.3f}")
        fig, ax = plt.subplots(figsize=(2.6, 2.4))
        ConfusionMatrixDisplay.from_predictions(y_te, r["pred"], ax=ax, cmap="Blues", colorbar=False,
                                                display_labels=["mauvais", "bon"])
        ax.set_title("Matrice de confusion", fontsize=9)
        c[5].pyplot(fig, width="content")
        plt.close(fig)

with tab2:
    if len(res) < 2:
        st.info("Lance au moins deux modèles pour les comparer.")
    else:
        df = pd.DataFrame({n: {k: r[k] for k in ["Accuracy", "Precision", "Recall", "F1", "AUC"]} | {"Temps (s)": r["time"]}
                           for n, r in res.items()}).T
        win = df["AUC"].idxmax()
        base = 1 - y_te.mean()
        second = df["AUC"].drop(win).max()
        close = df["AUC"].max() - second < 0.02
        txt = (f"🏆 Meilleur modèle : <b>{win}</b> (AUC {df.loc[win, 'AUC']:.3f}, F1 {df.loc[win, 'F1']:.3f}).<br>"
               + ("Les modèles sont <b>très proches</b> (écart d'AUC &lt; 0,02) : la différence n'est pas significative."
                  if close else f"Il devance le second de {df['AUC'].max() - second:.3f} points d'AUC.")
               + f"<br><span style='opacity:.8;font-size:.95rem'>Repère : toujours répondre « mauvais » donne déjà {base:.1%} d'accuracy, d'où l'intérêt du F1 et de l'AUC.</span>")
        st.markdown(f'<div class="winner">{txt}</div>', unsafe_allow_html=True)
        st.write("")
        c1, c2 = st.columns([3, 2])
        with c1:
            st.dataframe(df.round(3).style.highlight_max(axis=0, color="#cfe8d5", subset=["Accuracy", "Precision", "Recall", "F1", "AUC"])
                         .highlight_min(axis=0, color="#cfe8d5", subset=["Temps (s)"]), width="stretch")
            fig, ax = plt.subplots(figsize=(6.4, 3.2))
            df[["Accuracy", "F1", "AUC"]].T.plot(kind="bar", ax=ax, rot=0, width=0.8, color=[COLOR[n] for n in df.index])
            ax.set_ylim(0, 1.05); ax.spines[["top", "right"]].set_visible(False)
            for cont in ax.containers:
                ax.bar_label(cont, fmt="%.2f", fontsize=8)
            st.pyplot(fig); plt.close(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(4.4, 4))
            for n, r in res.items():
                ax.plot(r["fpr"], r["tpr"], color=COLOR[n], lw=2, label=f"{n} (AUC {r['AUC']:.3f})")
            ax.plot([0, 1], [0, 1], "k:", lw=1); ax.legend(loc="lower right"); ax.set_title("Courbes ROC")
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig); plt.close(fig)
