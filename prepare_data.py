"""
Prepara os dados do dashboard a partir da base FITPED (ai_literacy_data.csv).

Reproduz o pipeline do notebook EDA_e_Preprocessamento_IA_Ansiedade e grava os
resultados em data/. O dashboard (app.py) só lê esses arquivos, então não
precisa de scikit-learn, XGBoost nem SHAP para rodar.

Uso:
    python prepare_data.py caminho/para/ai_literacy_data.csv

Dependências (só para este script):
    pip install pandas numpy scipy scikit-learn xgboost shap
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, auc, classification_report,
                             confusion_matrix, f1_score, roc_curve, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
RS = 42
RAW = sys.argv[1] if len(sys.argv) > 1 else "ai_literacy_data.csv"
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

CONSTRUCTS = {
    "L": ["L1", "L2", "L3", "L4", "L5"],
    "RE": ["RE1", "RE2", "RE3", "RE4", "RE5", "RE6"],
    "R": ["R1", "R2", "R3", "R4", "R5", "R6"],
    "SG": ["SG1", "SG2", "SG3", "SG4", "SG5"],
    "CM": ["CM1", "CM2", "CM3", "CM4"],
    "A": ["A1", "A2", "A3", "A4", "A5"],
    "IM": ["IM1", "IM2", "IM3", "IM4"],
    "S": ["S1", "S2", "S3", "S4", "S5"],
    "C": ["C1", "C2", "C3", "C4", "C5"],
    "BI": ["BI1", "BI2", "BI3", "BI4", "BI5"],
}
STRUCT_NA = ["IM", "S", "C", "BI"]  # zero = "não se aplica"
CURSOS = {"it": "TI", "education": "Educação", "management": "Gestão", "language": "Línguas",
          "it education": "Educação em TI", "stem education": "Educação STEM", "other": "Outros"}


def jdump(obj, name):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ 1. dados e escores
df = pd.read_csv(RAW, encoding="utf-8-sig").rename(columns={
    "Grade (year of study):": "Grade", "Study programme:": "Study_programme",
    "How many hours of AI-related courses have you taken (from 0 to many, not per week, summary in your study):": "AI_hours"})

scores = pd.DataFrame({"user_id": df["user_id"]})
for name, items in CONSTRUCTS.items():
    if name in STRUCT_NA:
        tmp = df[items].replace(0, np.nan)
        scores[name] = tmp.mean(axis=1)
        scores[f"{name}_na"] = tmp.isna().all(axis=1).astype(int)
    else:
        scores[name] = df[items].mean(axis=1)

t1, t2 = scores["A"].quantile([1 / 3, 2 / 3])
scores["Anxiety_class"] = scores["A"].apply(lambda x: "Baixa" if x <= t1 else ("Média" if x <= t2 else "Alta"))
scores["Age"] = df["Age"].values
scores["Grade"] = df["Grade"].values
scores["AI_hours"] = df["AI_hours"].values
scores["Gender"] = df["Gender"].values
scores["Country"] = df["Country"].values
scores["year"] = df["year"].values
scores["Study_programme"] = df["Study_programme"].str.strip().str.lower().values
scores["Age_capped"] = scores["Age"].clip(upper=45)
scores["AI_hours_log"] = np.log1p(scores["AI_hours"].clip(upper=300))
scores["Country_grp"] = scores["Country"].apply(lambda c: "Other_small" if c in ["TR", "FR", "UA"] else c)

rep_class = scores.groupby("user_id")["Anxiety_class"].agg(lambda x: x.mode().iloc[0])
train_users, _ = train_test_split(rep_class.index.values, test_size=0.2, random_state=RS, stratify=rep_class.values)
scores["split"] = np.where(scores["user_id"].isin(train_users), "train", "test")

# ------------------------------------------------------------------ 2. registros (EDA)
reg = scores[["user_id", "year", "Country", "Gender", "Study_programme", "Grade", "Age", "AI_hours",
              "L", "RE", "R", "SG", "CM", "A", "IM", "S", "C", "BI", "Anxiety_class", "split"]].copy()
reg["Curso"] = reg["Study_programme"].map(CURSOS).fillna("Outros")
reg.to_csv(OUT / "registros.csv", index=False)


def cronbach(d):
    d = d.dropna()
    k = d.shape[1]
    return (k / (k - 1)) * (1 - d.var(axis=0, ddof=1).sum() / d.sum(axis=1).var(ddof=1))


rows = []
for name, items in CONSTRUCTS.items():
    sub = df[items].replace(0, np.nan) if name in STRUCT_NA else df[items]
    s = scores[name]
    rows.append({"construto": name, "n_itens": len(items), "n_valido": int(s.notna().sum()), "media": s.mean(),
                 "dp": s.std(), "mediana": s.median(), "pct_ausente": s.isna().mean() * 100, "alfa": cronbach(sub)})
pd.DataFrame(rows).to_csv(OUT / "descritiva.csv", index=False)

zrows = [{"item": it, "construto": n, "pct_zero": (df[it] == 0).mean() * 100} for n, its in CONSTRUCTS.items() for it in its]
pd.DataFrame(zrows).to_csv(OUT / "zeros_por_item.csv", index=False)
im_zero = (df[CONSTRUCTS["IM"]] == 0).all(axis=1)
blocos = {n: int((df[CONSTRUCTS[n]] == 0).all(axis=1).sum()) for n in STRUCT_NA}
jdump({"blocos_zerados": blocos, "n_registros": int(len(df)),
       "horas_ia_media_bloco_IM_zerado": float(df.loc[im_zero, "AI_hours"].mean()),
       "horas_ia_media_demais": float(df.loc[~im_zero, "AI_hours"].mean()),
       "n_bloco_IM_zerado": int(im_zero.sum())}, "ausentes.json")

# ------------------------------------------------------------------ 3. variável-alvo e divisão
cls_order = ["Baixa", "Média", "Alta"]
cnt = scores["Anxiety_class"].value_counts().reindex(cls_order)
split_tbl = (pd.crosstab(scores["split"], scores["Anxiety_class"], normalize="index")[cls_order] * 100)
jdump({"corte_1": float(t1), "corte_2": float(t2), "contagem": cnt.to_dict(),
       "assimetria": float(stats.skew(scores["A"])),
       "shapiro_p": float(stats.shapiro(scores["A"].sample(min(500, len(scores)), random_state=RS))[1]),
       "split_n": scores["split"].value_counts().to_dict(),
       "split_pct": {k: {c: float(v) for c, v in r.items()} for k, r in split_tbl.iterrows()}}, "alvo.json")

# ------------------------------------------------------------------ 4. matrizes de modelagem (iguais às do notebook)
cat_cols = ["Gender", "Country_grp", "Study_programme"]
enc = pd.get_dummies(scores, columns=cat_cols, drop_first=False)
pred_constructs = ["L", "RE", "R", "SG", "CM", "IM", "S", "C", "BI"]
na_flags = [f"{c}_na" for c in STRUCT_NA]
numeric_ctx = ["Age_capped", "Grade", "AI_hours_log"]
dummy_cols = [c for c in enc.columns if c.startswith(("Gender_", "Country_grp_", "Study_programme_"))]
feat = pred_constructs + na_flags + numeric_ctx + dummy_cols

native = enc[["user_id", "split", "Anxiety_class"] + feat].copy()
imp = native.copy()
trm = imp["split"] == "train"
for c in pred_constructs:
    imp[c] = imp[c].fillna(imp.loc[trm, c].median())
cols_scale = pred_constructs + numeric_ctx
sc = StandardScaler().fit(imp.loc[trm, cols_scale])
imp[cols_scale] = sc.transform(imp[cols_scale])

le = LabelEncoder()
y_all = le.fit_transform(scores["Anxiety_class"])
classes = list(le.classes_)  # ['Alta','Baixa','Média']
tr, te = (native["split"] == "train").values, (native["split"] == "test").values
Xtr_i, Xte_i = imp.loc[tr, feat], imp.loc[te, feat]
Xtr_n, Xte_n = native.loc[tr, feat], native.loc[te, feat]
ytr, yte = y_all[tr], y_all[te]

import xgboost as xgb  # noqa: E402
import shap  # noqa: E402

models = {
    "Regressão Logística": LogisticRegression(max_iter=1000, random_state=RS),
    "k-NN": KNeighborsClassifier(n_neighbors=15),
    "SVM": SVC(kernel="rbf", C=1.0, probability=True, random_state=RS),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=RS),
    "XGBoost": xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, objective="multi:softprob",
                                 num_class=3, random_state=RS, eval_metric="mlogloss"),
}
test_rows, cms, reports, rocs, preds = [], {}, {}, {}, {}
for n, m in models.items():
    Xa, Xb = (Xtr_n, Xte_n) if n == "XGBoost" else (Xtr_i, Xte_i)
    m.fit(Xa, ytr)
    p = m.predict(Xb)
    pr = m.predict_proba(Xb)
    preds[n] = p
    test_rows.append({"modelo": n, "acuracia": accuracy_score(yte, p), "f1_macro": f1_score(yte, p, average="macro")})
    cms[n] = confusion_matrix(yte, p, labels=[0, 1, 2]).tolist()
    rep = classification_report(yte, p, target_names=classes, output_dict=True, zero_division=0)
    reports[n] = {c: {k: float(v) for k, v in rep[c].items()} for c in classes + ["macro avg"]}
    yb = label_binarize(yte, classes=[0, 1, 2])
    rocs[n] = {}
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(yb[:, i], pr[:, i])
        rocs[n][c] = {"fpr": np.round(fpr, 4).tolist(), "tpr": np.round(tpr, 4).tolist(), "auc": float(auc(fpr, tpr))}
tm = pd.DataFrame(test_rows).sort_values("f1_macro", ascending=False)
tm.to_csv(OUT / "teste_modelos.csv", index=False)
jdump({"classes": classes, "confusao": cms, "relatorio": reports, "roc": rocs}, "teste_detalhes.json")
print("Teste (reproduzido):\n", tm.round(4).to_string(index=False))

# ------------------------------------------------------------------ 5. validação cruzada e Wilcoxon: valores do notebook (Colab)
# Fonte: saídas das células 45 a 47 do notebook executado no Google Colab. Não são recalculados aqui,
# porque os folds de StratifiedGroupKFold variam entre versões do scikit-learn.
cv_cols = ["Regressão Logística", "k-NN", "SVM", "Random Forest", "XGBoost"]
cv_folds = [
    [0.374016, 0.370979, 0.379036, 0.400016, 0.397613],
    [0.378087, 0.427784, 0.391655, 0.400239, 0.362675],
    [0.352653, 0.308792, 0.355595, 0.345649, 0.340988],
    [0.472011, 0.425172, 0.428287, 0.442375, 0.457010],
    [0.422494, 0.400709, 0.412958, 0.446398, 0.431568],
]
cv_df = pd.DataFrame(cv_folds, columns=cv_cols)
cv_df.insert(0, "fold", range(1, 6))
cv_df.to_csv(OUT / "cv_folds.csv", index=False)
jdump({"fonte": "Notebook (Colab), células 45 a 47",
       "wilcoxon": [{"modelo": "Regressão Logística", "W": 6.0, "p": 0.8125},
                    {"modelo": "k-NN", "W": 2.0, "p": 0.1875},
                    {"modelo": "SVM", "W": 2.0, "p": 0.1875},
                    {"modelo": "XGBoost", "W": 3.0, "p": 0.3125}],
       "p_minimo_possivel": 2 / 2 ** 5}, "wilcoxon.json")

# ------------------------------------------------------------------ 6. subgrupos com IC por bootstrap
def macro_f1(y, p, k=3):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm)
    d = cm.sum(0) + cm.sum(1)
    present = d > 0
    f1 = np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0)
    return f1[present].mean()


test_meta = native.loc[te, ["user_id"]].reset_index(drop=True).merge(
    scores[["user_id", "Country_grp", "Study_programme"]].drop_duplicates("user_id"), on="user_id", how="left")
rng = np.random.default_rng(RS)
sg_rows = []
for n in models:
    p = preds[n]
    sg_rows.append({"modelo": n, "tipo": "Geral", "grupo": "Geral", "n": len(yte), "acuracia": accuracy_score(yte, p),
                    "f1": macro_f1(yte, p), "ic_inf": np.nan, "ic_sup": np.nan})
    for col, tipo in [("Country_grp", "País"), ("Study_programme", "Curso")]:
        for g, idx in test_meta.groupby(col).groups.items():
            pos = np.array(list(idx))
            if len(pos) < 5:
                continue
            yy, pp = yte[pos], p[pos]
            boot = [macro_f1(yy[b], pp[b]) for b in (rng.integers(0, len(pos), len(pos)) for _ in range(1000))]
            sg_rows.append({"modelo": n, "tipo": tipo, "grupo": g, "n": len(pos), "acuracia": accuracy_score(yy, pp),
                            "f1": macro_f1(yy, pp), "ic_inf": np.percentile(boot, 2.5), "ic_sup": np.percentile(boot, 97.5)})
pd.DataFrame(sg_rows).to_csv(OUT / "subgrupos.csv", index=False)

# ------------------------------------------------------------------ 7. SHAP
def to3d(sv):
    return np.stack(sv, axis=-1) if isinstance(sv, list) else np.asarray(sv)


sv_x = to3d(shap.TreeExplainer(models["XGBoost"]).shap_values(Xte_n))
sv_r = to3d(shap.TreeExplainer(models["Random Forest"]).shap_values(Xte_i))
np.savez_compressed(OUT / "shap_xgb.npz", shap=sv_x.astype("float32"), X=Xte_n.values.astype("float32"),
                    features=np.array(feat), classes=np.array(classes))
gi = pd.DataFrame({"variavel": feat, "xgboost": np.abs(sv_x).mean(axis=(0, 2)), "random_forest": np.abs(sv_r).mean(axis=(0, 2))})
gi["pos_xgboost"] = gi["xgboost"].rank(ascending=False, method="first").astype(int)
gi["pos_random_forest"] = gi["random_forest"].rank(ascending=False, method="first").astype(int)
gi.to_csv(OUT / "shap_importancia.csv", index=False)
# SVM: posições obtidas na apresentação (KernelExplainer, 50 registros de fundo e 100 de teste; aproximado)
svm_pos = {"RE": 1, "SG": 3, "C": 2, "IM": 8, "R": 4, "BI": 12, "L": 6, "CM": 5, "S": 13}
cons = gi[gi["variavel"].isin(pred_constructs)].copy()
cons["pos_svm"] = cons["variavel"].map(svm_pos)
cons.to_csv(OUT / "shap_consistencia.csv", index=False)

# ------------------------------------------------------------------ 8. clusterização (nível de estudante)
ccols = ["L", "RE", "R", "SG", "CM", "A", "IM", "S", "C", "BI"]
person = scores.groupby("user_id")[ccols].mean().reset_index()
for c in STRUCT_NA:
    person[c] = person[c].fillna(person[c].median())
person["classe"] = scores.groupby("user_id")["Anxiety_class"].agg(lambda x: x.mode().iloc[0]).reindex(person["user_id"]).values
person["Country"] = scores.groupby("user_id")["Country"].first().reindex(person["user_id"]).values
X10 = StandardScaler().fit_transform(person[ccols])

sil = {k: silhouette_score(X10, KMeans(k, random_state=RS, n_init=10).fit_predict(X10)) for k in range(2, 9)}
pd.DataFrame({"k": list(sil), "silhueta": list(sil.values())}).to_csv(OUT / "silhueta.csv", index=False)

NAMES3 = ["Confiantes e Engajados", "Moderados", "Ansiosos e Resistentes"]
pos_cols = [c for c in ccols if c != "A"]
prof_all = []
for k in range(2, 7):
    lab = KMeans(k, random_state=RS, n_init=10).fit_predict(X10)
    tmp = person.copy()
    tmp["lab"] = lab
    order = tmp.groupby("lab")["A"].mean().sort_values().index.tolist()
    nm = {o: (NAMES3[i] if k == 3 else f"Perfil {i + 1}") for i, o in enumerate(order)}
    tmp["perfil"] = tmp["lab"].map(nm)
    person[f"perfil_k{k}"] = tmp["perfil"].values
    g = tmp.groupby("perfil")[ccols].mean()
    g["n"] = tmp["perfil"].value_counts()
    g["pct"] = g["n"] / len(tmp) * 100
    g["pct_alta"] = tmp.groupby("perfil")["classe"].apply(lambda s: (s == "Alta").mean() * 100)
    g["media_positivos"] = g[pos_cols].mean(axis=1)
    g.insert(0, "k", k)
    g = g.reset_index().sort_values("A")
    prof_all.append(g)
pd.concat(prof_all).to_csv(OUT / "perfis.csv", index=False)
person.to_csv(OUT / "perfis_estudantes.csv", index=False)

# verificação sem o construto A
X9 = StandardScaler().fit_transform(person[pos_cols])
c10 = KMeans(3, random_state=RS, n_init=10).fit_predict(X10)
c9 = KMeans(3, random_state=RS, n_init=10).fit_predict(X9)
tmp = person.copy()
tmp["c9"] = c9
ord9 = tmp.groupby("c9")[pos_cols].mean().mean(axis=1).sort_values(ascending=False).index.tolist()
nm9 = dict(zip(ord9, ["Maior engajamento", "Engajamento intermediário", "Menor engajamento"]))
tmp["g9"] = tmp["c9"].map(nm9)
tabela9 = tmp.groupby("g9").agg(n=("A", "size"), A_media=("A", "mean"), pct_alta=("classe", lambda s: (s == "Alta").mean() * 100))
tabela9 = tabela9.loc[["Maior engajamento", "Engajamento intermediário", "Menor engajamento"]]
kw = kruskal(*[g["A"].values for _, g in tmp.groupby("g9")])
jdump({"ari": float(adjusted_rand_score(c10, c9)), "kruskal_estatistica": float(kw.statistic), "kruskal_p": float(kw.pvalue),
       "grupos": tabela9.reset_index().to_dict(orient="records")}, "verificacao_sem_A.json")

print("Dados gravados em", OUT)
