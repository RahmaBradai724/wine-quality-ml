"""Mini-app Streamlit : Wine Quality — Humain vs IA + Stress Test.
Lancer :  streamlit run app.py
"""
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "data" / "jusquality.csv"
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
COLORS = {"KNN": "#e07b39", "SVM": "#3b7dd8", "MLP": "#2a9d6f", "Humains": "#8c2f39"}
SHOW_COLS = ["alcohol", "volatile acidity", "residual sugar", "density", "pH",
             "sulphates", "chlorides", "total sulfur dioxide"]

st.set_page_config(page_title="Wine Quality : Humain vs IA", page_icon="🍷", layout="wide")


# ---------- données & modèles ----------
@st.cache_data
def load():
    df = pd.read_csv(DATA).drop_duplicates()
    X = df.drop(columns=["quality_raw", "qualitary_binary", "red_white"])  # quality_raw = fuite de données
    y = df["qualitary_binary"]
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)


def make_models():
    # hyperparamètres trouvés par GridSearchCV dans le notebook
    return {
        "KNN": Pipeline([("sc", StandardScaler()), ("m", KNeighborsClassifier(n_neighbors=3, weights="distance", p=2))]),
        "SVM": Pipeline([("sc", StandardScaler()), ("m", SVC(C=20, gamma=0.3, random_state=SEED))]),
        "MLP": Pipeline([("sc", StandardScaler()), ("m", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4,
                         max_iter=800, early_stopping=True, random_state=SEED))]),
    }


@st.cache_resource
def trained():
    X_tr, X_te, y_tr, y_te = load()
    return {n: m.fit(X_tr, y_tr) for n, m in make_models().items()}


def score(m, X):
    return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)


X_train, X_test, y_train, y_test = load()
models = trained()

st.title("🍷 Wine Quality : Humain vs IA")
page = st.sidebar.radio("Navigation", ["🎮 Challenge", "🔥 Stress Test", "🏆 Comparaison"])
st.sidebar.caption(f"{len(X_train)} vins d'entraînement · {len(X_test)} de test · {y_test.mean():.0%} de bons vins")


# ---------- 1. Challenge ----------
def new_round(seed):
    rng = np.random.RandomState(seed)
    pos = rng.choice(X_test[y_test == 1].index, 5, replace=False)
    neg = rng.choice(X_test[y_test == 0].index, 5, replace=False)
    st.session_state.idx = list(rng.permutation(np.r_[pos, neg]))
    st.session_state.revealed = False
    st.session_state.round = seed
    for i in range(10):
        st.session_state.pop(f"vote{i}", None)


if page == "🎮 Challenge":
    if "idx" not in st.session_state:
        new_round(1)
    c1, c2 = st.columns([4, 1])
    c1.subheader("Qui devine le mieux la qualité du vin : le public ou les modèles ?")
    if c2.button("🔄 Nouvelle partie"):
        new_round(st.session_state.round + 1)
        st.rerun()

    idx = st.session_state.idx
    wines = X_test.loc[idx, SHOW_COLS].copy()
    wines.index = [f"Vin {i + 1}" for i in range(10)]
    st.dataframe(wines.round(3), width="stretch")
    st.caption("5 bons et 5 mauvais vins, mélangés. Votez à la majorité de la salle pour chaque vin.")

    cols = st.columns(5)
    votes = []
    for i in range(10):
        with cols[i % 5]:
            v = st.radio(f"Vin {i + 1}", ["Bon", "Mauvais"], index=None, key=f"vote{i}", horizontal=True,
                         disabled=st.session_state.revealed)
            votes.append(v)

    if not st.session_state.revealed:
        if st.button("🎬 Révéler", type="primary", disabled=any(v is None for v in votes)):
            st.session_state.revealed = True
            st.rerun()
        if any(v is None for v in votes):
            st.info(f"{sum(v is not None for v in votes)}/10 votes enregistrés.")
    else:
        truth = y_test.loc[idx].values
        res = pd.DataFrame({"Vérité": truth}, index=wines.index)
        res["Humains"] = [1 if v == "Bon" else 0 for v in votes]
        for n, m in models.items():
            res[n] = m.predict(X_test.loc[idx])
        acc = {c: float((res[c] == res["Vérité"]).mean()) for c in ["Humains", "KNN", "SVM", "MLP"]}
        left, right = st.columns([3, 2])
        with left:
            show = res.map(lambda v: "🟢 bon" if v == 1 else "🔴 mauvais")
            for c in ["Humains", "KNN", "SVM", "MLP"]:
                show[c] = [("✅ " if res[c].iloc[k] == res["Vérité"].iloc[k] else "❌ ") + show[c].iloc[k] for k in range(10)]
            st.dataframe(show, width="stretch")
        with right:
            fig, ax = plt.subplots(figsize=(5, 3.2))
            ax.bar(acc.keys(), acc.values(), color=[COLORS[k] for k in acc]); ax.set_ylim(0, 1.1)
            for i, v in enumerate(acc.values()):
                ax.text(i, v + 0.02, f"{v:.0%}", ha="center")
            ax.spines[["top", "right"]].set_visible(False); ax.set_title("Score sur 10 vins")
            st.pyplot(fig)
        best_name = max(acc, key=acc.get)
        st.success(f"🏆 Meilleur sur cette partie : **{best_name}** ({acc[best_name]:.0%}). "
                   "Attention : 10 vins, c'est peu. Jouez plusieurs parties, puis regardez la page Comparaison.")


# ---------- 2. Stress test ----------
elif page == "🔥 Stress Test":
    st.subheader("Dégradons les conditions : qui résiste ?")
    c1, c2, c3 = st.columns(3)
    noise = c1.slider("📡 Bruit sur les mesures (× écart-type)", 0.0, 1.0, 0.0, 0.05)
    frac = c2.slider("📉 % des données d'entraînement utilisées", 5, 100, 100, 5)
    ratio = c3.slider("⚖️ % de bons vins dans l'entraînement", 2, 22, 22, 1)
    st.caption("Chaque modèle est ré-entraîné dans ces conditions (moyenne sur 3 tirages).")

    rows = {n: {"F1": [], "ROC-AUC": [], "Recall (bons)": []} for n in models}
    sds = X_train.std().values
    for seed in range(3):
        rng = np.random.RandomState(seed)
        Xs, ys = X_train, y_train
        if frac < 100:
            Xs, _, ys, _ = train_test_split(Xs, ys, train_size=frac / 100, stratify=ys, random_state=seed)
        pos_i, neg_i = ys[ys == 1].index, ys[ys == 0].index
        if ratio < 22:
            n_pos = max(2, int(len(neg_i) * (ratio / 100) / (1 - ratio / 100)))
            sel = np.r_[rng.choice(pos_i, min(n_pos, len(pos_i)), replace=False), neg_i]
            Xs, ys = Xs.loc[sel], ys.loc[sel]
        Xn = X_test + rng.normal(0, noise, X_test.shape) * sds
        for n, m in make_models().items():
            fit = m.fit(Xs, ys)
            p = fit.predict(Xn)
            rows[n]["F1"].append(f1_score(y_test, p))
            rows[n]["Recall (bons)"].append(recall_score(y_test, p))
            rows[n]["ROC-AUC"].append(roc_auc_score(y_test, score(fit, Xn)))
    out = pd.DataFrame({n: {k: np.mean(v) for k, v in d.items()} for n, d in rows.items()})

    fig, ax = plt.subplots(figsize=(9, 3.6))
    out.T.plot(kind="bar", ax=ax, rot=0, width=0.75, color=["#3b7dd8", "#2a9d6f", "#8c2f39"])
    ax.set_ylim(0, 1); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", ncol=3)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.2f", fontsize=8)
    st.pyplot(fig)
    st.dataframe(out.round(3).style.background_gradient(cmap="RdYlGn", axis=1), width="stretch")
    st.info("💡 À essayer : bruit = 1 (le SVM s'effondre) · données = 5 % (le MLP souffre) · "
            "bons vins = 2 % (tous ratent la classe rare).")


# ---------- 3. Comparaison ----------
else:
    st.subheader("Performance sur le jeu de test (conditions normales)")
    rows = []
    for n, m in models.items():
        p = m.predict(X_test)
        rows.append({"Modèle": n, "Accuracy": accuracy_score(y_test, p), "F1": f1_score(y_test, p),
                     "Recall (bons)": recall_score(y_test, p), "ROC-AUC": roc_auc_score(y_test, score(m, X_test))})
    res = pd.DataFrame(rows).set_index("Modèle")
    thr = X_train["alcohol"].median()
    rule = (X_test["alcohol"] > thr).astype(int)
    res.loc["Règle « alcool élevé »"] = [accuracy_score(y_test, rule), f1_score(y_test, rule),
                                          recall_score(y_test, rule), roc_auc_score(y_test, X_test["alcohol"])]
    c1, c2 = st.columns([3, 2])
    c1.dataframe(res.round(3).style.background_gradient(cmap="Greens", axis=0), width="stretch")
    c1.caption(f"Référence « toujours mauvais » : accuracy = {1 - y_test.mean():.1%}, F1 = 0.")
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for n, m in models.items():
        fpr, tpr, _ = roc_curve(y_test, score(m, X_test))
        ax.plot(fpr, tpr, color=COLORS[n], lw=2, label=f"{n} ({res.loc[n, 'ROC-AUC']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1); ax.legend(loc="lower right"); ax.set_title("Courbes ROC")
    ax.spines[["top", "right"]].set_visible(False)
    c2.pyplot(fig)
    st.markdown("""
**À retenir** : le MLP classe le mieux (ROC-AUC), KNN est le plus à l'aise avec peu de données, le SVM est le plus fragile au bruit.
Une simple règle sur l'alcool reste étonnamment compétitive : les mesures chimiques ne disent pas tout de la qualité.
""")
