"""Reconhecimento de Atividades Humanas (UCI HAR) - estudo comparativo.
Modelos: Arvore de Decisao, KNN, Random Forest, MLP (scikit-learn).
Uso: python har_experimentos.py [caminho/UCI_HAR]
"""
import sys, time, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

from pathlib import Path
AQUI = Path(__file__).resolve().parent
ROOT = AQUI.parent

def achar_base():
    """Procura a pasta da base (que contem train/X_train.txt) automaticamente."""
    def valida(p):
        return (p / "train" / "X_train.txt").exists() and (p / "features.txt").exists()
    cands = []
    if len(sys.argv) > 1:
        cands.append(Path(sys.argv[1]).expanduser())
    # raizes de busca: raiz do projeto, pasta do script e pasta atual
    raizes = [ROOT, AQUI, Path.cwd()] + list(ROOT.parents)[:2]
    cands.extend([ROOT, ROOT / "data" / "raw" / "UCI HAR Dataset"])
    for r in raizes:
        for nome in ("UCI HAR Dataset", "UCI_HAR", "UCI HAR Dataset (1)"):
            cands.append(r / nome)
            cands.append(r / nome / nome)  # zip extraido com pasta duplicada
    for c in cands:
        if valida(c):
            return c
    # ultimo recurso: varre as pastas vizinhas (ate 3 niveis) procurando features.txt
    for r in raizes:
        for f in r.glob("*/features.txt"):
            if valida(f.parent): return f.parent
        for f in r.glob("*/*/features.txt"):
            if valida(f.parent): return f.parent
    sys.exit("Base nao encontrada. Coloque a pasta 'UCI HAR Dataset' ao lado deste "
             "arquivo ou rode: python trabalhofinalSI.py \"CAMINHO\\UCI HAR Dataset\"")

DIR = achar_base()
print("Base encontrada em:", DIR)
D = str(DIR) + "/"
OUT = str(ROOT / "results") + "/"
import os; os.makedirs(OUT, exist_ok=True)

# ---------- dados ----------
X_tr = np.loadtxt(D + "train/X_train.txt"); y_tr = np.loadtxt(D + "train/y_train.txt").astype(int)
X_te = np.loadtxt(D + "test/X_test.txt");  y_te = np.loadtxt(D + "test/y_test.txt").astype(int)
g_tr = np.loadtxt(D + "train/subject_train.txt").astype(int)
feats = pd.read_csv(D + "features.txt", sep=r"\s+", header=None)[1].tolist()
labels = ["Caminhar", "Subir escada", "Descer escada", "Sentado", "Em pé", "Deitado"]
print("treino", X_tr.shape, "teste", X_te.shape)

# ---------- modelos e grades de hiperparametros ----------
# Padronizacao dentro do pipeline: o scaler e ajustado so no treino de cada fold.
cfg = {
    "Árvore de Decisão": (DecisionTreeClassifier(random_state=0),
                          {"decisiontreeclassifier__max_depth": [5, 10, 20, None],
                           "decisiontreeclassifier__min_samples_leaf": [1, 5, 10]}),
    "KNN": (KNeighborsClassifier(),
            {"kneighborsclassifier__n_neighbors": [3, 5, 7, 11],
             "kneighborsclassifier__weights": ["uniform", "distance"]}),
    "Random Forest": (RandomForestClassifier(random_state=0, n_jobs=-1),
                      {"randomforestclassifier__n_estimators": [100, 200]}),
    "MLP": (MLPClassifier(max_iter=400, early_stopping=True, random_state=0),
            {"mlpclassifier__hidden_layer_sizes": [(100,), (200,)],
             "mlpclassifier__alpha": [1e-4, 1e-2]}),
}

cv = GroupKFold(n_splits=5)  # folds por voluntario: evita vazamento entre pessoas
rows, best_models, preds = [], {}, {}
for nome, (est, grade) in cfg.items():
    pipe = make_pipeline(StandardScaler(), est)
    gs = GridSearchCV(pipe, grade, cv=cv, scoring="f1_macro", n_jobs=-1)
    gs.fit(X_tr, y_tr, groups=g_tr)
    best_params = {k.split("__")[1]: v for k, v in gs.best_params_.items()}
    # Tempo de treino medido ao reajustar o melhor modelo no treino completo
    tempos, accs, f1s = [], [], []
    seeds = [0] if nome == "KNN" else [0, 1, 2]
    for s in seeds:
        m = make_pipeline(StandardScaler(), est.__class__(**{**est.get_params(), **best_params,
                         **({"random_state": s} if "random_state" in est.get_params() else {})}))
        t0 = time.perf_counter(); m.fit(X_tr, y_tr); tempos.append(time.perf_counter() - t0)
        p = m.predict(X_te)
        accs.append(accuracy_score(y_te, p)); f1s.append(f1_score(y_te, p, average="macro"))
        if s == 0: best_models[nome] = m; preds[nome] = p
    rows.append({"Modelo": nome, "Melhores hiperparâmetros": str(best_params),
                 "F1 CV (treino)": round(gs.best_score_, 4),
                 "Acurácia": np.mean(accs), "Acurácia dp": np.std(accs),
                 "F1-macro": np.mean(f1s), "F1 dp": np.std(f1s),
                 "Tempo de treino (s)": np.mean(tempos), "Tempo dp": np.std(tempos)})
    print(nome, best_params, f"acc={np.mean(accs):.4f} f1={np.mean(f1s):.4f} t={np.mean(tempos):.2f}s", flush=True)

df = pd.DataFrame(rows); df.to_csv(OUT + "comparacao_modelos.csv", index=False)
print(df.drop(columns=["Melhores hiperparâmetros"]).round(4).to_string())

# ---------- melhor modelo: matriz de confusao ----------
melhor = df.sort_values("F1-macro", ascending=False).iloc[0]["Modelo"]
print("Melhor:", melhor)
cm = confusion_matrix(y_te, preds[melhor])
np.savetxt(OUT + "matriz_confusao.csv", cm, fmt="%d", delimiter=",")
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=35)
ax.set_title(f"Matriz de confusão – {melhor} (teste)"); plt.tight_layout()
plt.savefig(OUT + "matriz_confusao.png", dpi=200); plt.close()
print(classification_report(y_te, preds[melhor], target_names=labels, digits=4))
with open(OUT + "relatorio_classes.txt", "w") as f:
    f.write(classification_report(y_te, preds[melhor], target_names=labels, digits=4))

# todas as matrizes (apendice)
fig, axs = plt.subplots(2, 2, figsize=(11, 10))
for ax, (n, p) in zip(axs.ravel(), preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_te, p), display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=40)
    ax.set_title(n)
plt.tight_layout(); plt.savefig(OUT + "matrizes_todas.png", dpi=150); plt.close()

# ---------- importancia dos atributos (Random Forest) ----------
rf = best_models["Random Forest"][-1]
imp = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False)
imp.head(20).to_csv(OUT + "top20_importancias.csv", header=["importancia"])
top = imp.head(15)[::-1]
plt.figure(figsize=(8, 6)); plt.barh(top.index, top.values, color="#2b6cb0")
plt.xlabel("Importância (Gini)"); plt.title("Top 15 atributos – Random Forest"); plt.tight_layout()
plt.savefig(OUT + "importancia_atributos.png", dpi=200); plt.close()
print(imp.head(15))

# agregacao por tipo de sinal (prefixo ate o primeiro '-')
base = imp.groupby(lambda n: n.split("-")[0]).sum().sort_values(ascending=False)
base.head(10).to_csv(OUT + "importancia_por_sinal.csv", header=["importancia"])
print(base.head(10))

# grafico comparativo
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(df["Modelo"], df["F1-macro"], yerr=df["F1 dp"], color="#2b6cb0", capsize=3)
ax[0].set_ylim(0.8, 1); ax[0].set_ylabel("F1-macro (teste)"); ax[0].tick_params(axis="x", rotation=20)
ax[1].bar(df["Modelo"], df["Tempo de treino (s)"], yerr=df["Tempo dp"], color="#dd6b20", capsize=3)
ax[1].set_ylabel("Tempo de treino (s)"); ax[1].tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(OUT + "comparacao.png", dpi=200); plt.close()
