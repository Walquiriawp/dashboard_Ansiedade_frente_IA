"""
Dashboard: ansiedade e prontidão de estudantes frente à IA (base FITPED).

Lê os artefatos gerados por prepare_data.py (pasta data/) e não treina nada em tempo de execução.
Execução local:   python app.py      ->  http://127.0.0.1:8050
Produção:         gunicorn app:server
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

DATA = Path(__file__).parent / "data"

# ----------------------------------------------------------------------------- tema
PAL = dict(ink="#1B2A4A", paper="#F7F9FC", surface="#FFFFFF", teal="#2E9CAF", orange="#F2A541",
           slate="#5B6B82", mist="#9AAAC2", line="#E3E8F0", navy2="#26385F")
FONT = 'Calibri, Carlito, "Segoe UI", Arial, sans-serif'
CLS_COLOR = {"Baixa": PAL["teal"], "Média": PAL["mist"], "Alta": PAL["orange"]}
CLS_ORDER = ["Baixa", "Média", "Alta"]
GRAPH_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}

PAISES = {"SK": "Eslováquia", "PL": "Polônia", "CZ": "Rep. Tcheca", "ID": "Indonésia", "LT": "Lituânia",
          "TR": "Turquia", "FR": "França", "UA": "Ucrânia", "Other_small": "TR, FR e UA"}
GENEROS = {"male": "Masculino", "female": "Feminino", "other": "Outro"}
CURSOS = {"it": "TI", "education": "Educação", "management": "Gestão", "language": "Línguas",
          "it education": "Educação em TI", "stem education": "Educação STEM", "other": "Outros"}
CONSTRUTOS = {"L": "Alfabetização", "RE": "Prontidão", "R": "Relevância", "SG": "Bem Social",
              "CM": "Motivação de Carreira", "A": "Ansiedade", "IM": "Motivação Intrínseca",
              "S": "Satisfação", "C": "Confiança", "BI": "Intenção Comportamental"}
POSITIVOS = [c for c in CONSTRUTOS if c != "A"]


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_int(x):
    return f"{int(x):,}".replace(",", ".")


def pct(x, d=1):
    return fmt(x, d) + "%"


def var_label(v):
    if v in CONSTRUTOS:
        return f"{v} {CONSTRUTOS[v]}"
    if v.endswith("_na"):
        return f"Ausência em {v[:-3]}"
    if v.startswith("Gender_"):
        return f"Gênero: {GENEROS.get(v[7:], v[7:]).lower()}"
    if v.startswith("Country_grp_"):
        return f"País: {PAISES.get(v[12:], v[12:])}"
    if v.startswith("Study_programme_"):
        return f"Curso: {CURSOS.get(v[16:], v[16:])}"
    return {"Age_capped": "Idade (limitada)", "Grade": "Ano de curso", "AI_hours_log": "Horas de IA (log)"}.get(v, v)


# ----------------------------------------------------------------------------- dados
reg = pd.read_csv(DATA / "registros.csv")
desc = pd.read_csv(DATA / "descritiva.csv").set_index("construto")
zeros = pd.read_csv(DATA / "zeros_por_item.csv")
aus = json.loads((DATA / "ausentes.json").read_text(encoding="utf-8"))
alvo = json.loads((DATA / "alvo.json").read_text(encoding="utf-8"))
cv = pd.read_csv(DATA / "cv_folds.csv")
wil = json.loads((DATA / "wilcoxon.json").read_text(encoding="utf-8"))
teste = pd.read_csv(DATA / "teste_modelos.csv")
det = json.loads((DATA / "teste_detalhes.json").read_text(encoding="utf-8"))
sub = pd.read_csv(DATA / "subgrupos.csv")
gimp = pd.read_csv(DATA / "shap_importancia.csv")
gcons = pd.read_csv(DATA / "shap_consistencia.csv")
_npz = np.load(DATA / "shap_xgb.npz", allow_pickle=False)
SHAP_V, SHAP_X = _npz["shap"], _npz["X"]
SHAP_F, SHAP_C = list(_npz["features"]), list(_npz["classes"])
sil = pd.read_csv(DATA / "silhueta.csv")
perfis = pd.read_csv(DATA / "perfis.csv")
pessoas = pd.read_csv(DATA / "perfis_estudantes.csv")
sem_a = json.loads((DATA / "verificacao_sem_A.json").read_text(encoding="utf-8"))
CC = list(CONSTRUTOS)
P_MEAN, P_STD = pessoas[CC].mean(), pessoas[CC].std()
MODELOS = ["Random Forest", "XGBoost", "SVM", "k-NN", "Regressão Logística"]
N_REG, N_EST = len(reg), reg["user_id"].nunique()
best_cv = cv.drop(columns="fold").mean().sort_values(ascending=False)


# ----------------------------------------------------------------------------- componentes
def style(fig, h=360, legend=False, **kw):
    layout = dict(height=h, margin=dict(l=8, r=8, t=8, b=8), font=dict(family=FONT, size=13, color=PAL["ink"]),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", separators=",.",
                  showlegend=bool(legend), hoverlabel=dict(font_family=FONT, bgcolor="white"))
    if isinstance(legend, dict):
        layout["legend"] = legend
    layout.update(kw)
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor=PAL["line"], zeroline=False, linecolor=PAL["line"], ticks="outside", tickcolor=PAL["line"])
    fig.update_yaxes(gridcolor=PAL["line"], zeroline=False, linecolor=PAL["line"], ticks="outside", tickcolor=PAL["line"])
    return fig


def graph(id_, h=360):
    return dcc.Graph(id=id_, config=GRAPH_CFG, style={"height": f"{h}px"})


def static_graph(fig, h=360):
    return dcc.Graph(figure=fig, config=GRAPH_CFG, style={"height": f"{h}px"})


def panel(title, body, note=None, hint=None):
    kids = [html.H3(title)]
    if hint:
        kids.append(html.P(hint, className="hint"))
    kids.append(body)
    if note:
        kids.append(html.P(note, className="note"))
    return html.Section(kids, className="panel")


def table(df, bold_rows=(), num_cols=None):
    num_cols = set(num_cols if num_cols is not None else df.columns[1:])
    head = html.Thead(html.Tr([html.Th(c, className="num" if c in num_cols else "") for c in df.columns]))
    body = html.Tbody([html.Tr([html.Td(v, className="num" if c in num_cols else "") for c, v in zip(df.columns, row)],
                               className="strong" if i in bold_rows else "") for i, row in enumerate(df.itertuples(index=False))])
    return html.Div(html.Table([head, body]), className="table-wrap")


def kpis(items):
    return html.Div([html.Div([html.Span(v, className="kpi-v"), html.Span(l, className="kpi-l")], className="kpi")
                     for v, l in items], className="kpis")


def header(title, lead):
    return html.Header([html.H1(title), html.P(lead, className="lead")], className="page-head")


def grid(children, cols=2):
    return html.Div(children, className=f"grid g{cols}")


# ----------------------------------------------------------------------------- figuras
def fig_zeros():
    d = zeros[zeros["construto"].isin(["IM", "S", "C", "BI"])]
    cmap = {"IM": PAL["ink"], "S": PAL["teal"], "C": PAL["orange"], "BI": PAL["mist"]}
    f = go.Figure(go.Bar(x=d["item"], y=d["pct_zero"], marker_color=[cmap[c] for c in d["construto"]],
                         text=[fmt(v, 0) for v in d["pct_zero"]], textposition="outside",
                         hovertemplate="%{x}: %{y:.1f}% de zeros<extra></extra>"))
    f.update_yaxes(title="% de respostas iguais a 0", range=[0, 52])
    return style(f, 330)


def fig_alvo():
    a = reg["A"].round(1).value_counts().sort_index()
    col = [CLS_COLOR["Baixa"] if v <= alvo["corte_1"] else (CLS_COLOR["Média"] if v <= alvo["corte_2"] else CLS_COLOR["Alta"]) for v in a.index]
    f = go.Figure(go.Bar(x=a.index, y=a.values, marker_color=col, hovertemplate="Escore %{x}: %{y} registros<extra></extra>"))
    for c in (alvo["corte_1"], alvo["corte_2"]):
        f.add_vline(x=c + 0.1, line_dash="dash", line_color=PAL["ink"], line_width=1)
    f.update_xaxes(title="Escore de Ansiedade (média de 5 itens)", dtick=0.5)
    f.update_yaxes(title="Registros")
    return style(f, 340)


def fig_split():
    f = go.Figure()
    for c in CLS_ORDER:
        f.add_bar(name=c, x=["Treino", "Teste"], y=[alvo["split_pct"]["train"][c], alvo["split_pct"]["test"][c]],
                  marker_color=CLS_COLOR[c], text=[pct(alvo["split_pct"]["train"][c]), pct(alvo["split_pct"]["test"][c])],
                  textposition="inside", textfont_color="white" if c != "Média" else PAL["ink"])
    f.update_layout(barmode="stack")
    f.update_yaxes(title="% dos registros", range=[0, 100])
    return style(f, 320, legend=dict(orientation="h", y=-0.15, traceorder="normal"))


def fig_cv():
    d = cv.drop(columns="fold")
    m, s = d.mean().sort_values(), d.std().reindex(d.mean().sort_values().index)
    f = go.Figure(go.Bar(y=m.index, x=m.values, orientation="h", error_x=dict(type="data", array=s.values, color=PAL["slate"]),
                         marker_color=[PAL["teal"] if i == m.index[-1] else PAL["mist"] for i in m.index],
                         text=[fmt(v, 3) for v in m.values], textposition="inside", insidetextanchor="start",
                         hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    f.add_vline(x=1 / 3, line_dash="dot", line_color=PAL["orange"])
    f.add_annotation(x=1 / 3, y=1.02, yref="paper", text="acaso ≈ 0,33", showarrow=False, xanchor="left", xshift=6, font=dict(color=PAL["slate"], size=12))
    f.update_xaxes(title="F1-macro médio (barras de erro: desvio-padrão dos 5 folds)", range=[0, 0.55])
    return style(f, 345, margin=dict(l=8, r=8, t=30, b=8))


def fig_cm(model, mode):
    idx = [det["classes"].index(c) for c in CLS_ORDER]
    cm = np.array(det["confusao"][model])[np.ix_(idx, idx)]
    rate = cm / cm.sum(axis=1, keepdims=True)
    z, txt = (cm, [[str(v) for v in r] for r in cm]) if mode == "n" else (rate, [[f"{v:.0%}" for v in r] for r in rate])
    f = go.Figure(go.Heatmap(z=rate, x=CLS_ORDER, y=CLS_ORDER, text=txt, texttemplate="%{text}", textfont=dict(size=16),
                             colorscale=[[0, "#FFFFFF"], [1, PAL["teal"]]], showscale=False, zmin=0, zmax=1,
                             hovertemplate="Real %{y}, previsto %{x}<extra></extra>"))
    f.update_xaxes(title="Classe prevista", side="bottom")
    f.update_yaxes(title="Classe real", autorange="reversed")
    return style(f, 340)


def fig_roc(model):
    f = go.Figure()
    for c in CLS_ORDER:
        r = det["roc"][model][c]
        f.add_scatter(x=r["fpr"], y=r["tpr"], mode="lines", name=f"{c} (AUC {fmt(r['auc'], 2)})",
                      line=dict(color=CLS_COLOR[c], width=2.5, shape="hv"))
    f.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=PAL["slate"], dash="dash", width=1), showlegend=False, hoverinfo="skip")
    f.update_xaxes(title="Taxa de falsos positivos", range=[0, 1])
    f.update_yaxes(title="Taxa de verdadeiros positivos (revocação)", range=[0, 1.02])
    return style(f, 340, legend=dict(x=0.55, y=0.08, bgcolor="rgba(255,255,255,.8)"))


def fig_importance(model, topn):
    col = "xgboost" if model == "XGBoost" else "random_forest"
    d = gimp.sort_values(col, ascending=False).head(topn).iloc[::-1]
    f = go.Figure(go.Bar(y=[var_label(v) for v in d["variavel"]], x=d[col], orientation="h",
                         marker_color=[PAL["teal"] if v in CONSTRUTOS else PAL["mist"] for v in d["variavel"]],
                         text=[fmt(v, 3) for v in d[col]], textposition="outside", hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    f.update_xaxes(title="Importância média |SHAP| (média das três classes)", range=[0, d[col].max() * 1.15])
    return style(f, max(320, 24 * topn + 70))


def _norm(v):
    ok = ~np.isnan(v)
    if not ok.any():
        return np.full(len(v), np.nan)
    lo, hi = np.nanpercentile(v, [5, 95])
    if hi == lo:
        lo, hi = np.nanmin(v), np.nanmax(v)
    return np.clip((v - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros(len(v))


VALUE_SCALE = [[0, "#2F6FDE"], [0.5, "#8B5CC8"], [1, "#E11D48"]]


def fig_beeswarm(cls, nvars):
    k = SHAP_C.index(cls)
    sv = SHAP_V[:, :, k]
    order = np.argsort(-np.abs(sv).mean(axis=0))[:nvars]
    rng = np.random.default_rng(1)
    f = go.Figure()
    first = True
    for row, j in enumerate(order):
        x, v = sv[:, j], SHAP_X[:, j]
        bins = np.digitize(x, np.linspace(x.min(), x.max(), 31)[1:-1])
        off = np.zeros(len(x))
        mx = np.bincount(bins).max()
        for b in np.unique(bins):
            mem = rng.permutation(np.where(bins == b)[0])
            off[mem] = (np.arange(len(mem)) - (len(mem) - 1) / 2) / mx * 0.9
        y = row + off
        nz = _norm(v)
        miss = np.isnan(v)
        txt = [f"{var_label(SHAP_F[j])}<br>valor: {fmt(vv, 2) if not np.isnan(vv) else 'ausente'}<br>SHAP: {fmt(xx, 2)}" for vv, xx in zip(v, x)]
        if (~miss).any():
            f.add_scatter(x=x[~miss], y=y[~miss], mode="markers", showlegend=False, text=np.array(txt)[~miss], hoverinfo="text",
                          marker=dict(size=6, color=nz[~miss], colorscale=VALUE_SCALE, cmin=0, cmax=1, opacity=0.85,
                                      showscale=first, colorbar=dict(title="Valor", tickvals=[0, 1], ticktext=["baixo", "alto"], len=0.5, thickness=10)))
            first = False
        if miss.any():
            f.add_scatter(x=x[miss], y=y[miss], mode="markers", showlegend=False, text=np.array(txt)[miss], hoverinfo="text",
                          marker=dict(size=6, color="#9aa0a6", opacity=0.8))
    f.add_vline(x=0, line_color=PAL["slate"], line_width=1)
    f.update_yaxes(tickvals=list(range(len(order))), ticktext=[var_label(SHAP_F[j]) for j in order], autorange="reversed", gridcolor="rgba(0,0,0,0)")
    f.update_xaxes(title=f"Valor SHAP (impacto na previsão de ansiedade {cls}; à direita aumenta a chance)")
    return style(f, max(380, 34 * nvars + 90))


def fig_dependence(feat, colorby, cls):
    k = SHAP_C.index(cls)
    j, c = SHAP_F.index(feat), SHAP_F.index(colorby)
    x, y, cv_ = SHAP_X[:, j], SHAP_V[:, j, k], SHAP_X[:, c]
    rng = np.random.default_rng(2)
    span = np.nanmax(x) - np.nanmin(x) if np.isfinite(x).any() else 1
    xj = x + rng.uniform(-0.012, 0.012, len(x)) * span
    ok = ~np.isnan(x)
    f = go.Figure()
    nz = _norm(cv_)
    txt = [f"{var_label(feat)}: {fmt(a, 2)}<br>{var_label(colorby)}: {fmt(b, 2)}<br>SHAP: {fmt(s, 2)}" for a, b, s in zip(x, cv_, y)]
    f.add_scatter(x=xj[ok], y=y[ok], mode="markers", text=np.array(txt)[ok], hoverinfo="text",
                  marker=dict(size=8, color=np.where(np.isnan(nz), 0.5, nz)[ok], colorscale=VALUE_SCALE, cmin=0, cmax=1, opacity=0.85,
                              showscale=True, colorbar=dict(title=var_label(colorby), tickvals=[0, 1], ticktext=["baixo", "alto"], len=0.6, thickness=10)))
    f.add_hline(y=0, line_color=PAL["slate"], line_width=1)
    f.update_xaxes(title=var_label(feat))
    f.update_yaxes(title=f"Valor SHAP para ansiedade {cls}")
    return style(f, 400)


def fig_bump():
    d = gcons.copy()
    f = go.Figure()
    for _, r in d.iterrows():
        v = r["variavel"]
        top = v in ("RE", "SG")
        col, w = (PAL["orange"] if v == "RE" else PAL["teal"]) if top else PAL["mist"], 4 if top else 2
        ys = [r["pos_xgboost"], r["pos_random_forest"], r["pos_svm"]]
        f.add_scatter(x=["XGBoost", "Random Forest", "SVM"], y=ys, mode="lines+markers", line=dict(color=col, width=w),
                      marker=dict(size=9 if top else 7), name=var_label(v), showlegend=False,
                      hovertemplate=var_label(v) + "<br>%{x}: posição %{y}<extra></extra>")
        f.add_annotation(x=0, y=ys[0], text=v, xref="x", xanchor="right", xshift=-12, showarrow=False, font=dict(size=12, color=PAL["ink"]))
        f.add_annotation(x=2, y=ys[2], text=v, xref="x", xanchor="left", xshift=12, showarrow=False, font=dict(size=12, color=PAL["ink"]))
    f.update_yaxes(autorange="reversed", dtick=1, title="Posição na importância global (entre os 32 atributos)", range=[13.6, 0.4])
    f.update_xaxes(showgrid=False, range=[-0.35, 2.35])
    return style(f, 460)


def fig_sub(model, tipo):
    d = sub[(sub["modelo"] == model) & (sub["tipo"] == tipo)].sort_values("f1")
    geral = sub[(sub["modelo"] == model) & (sub["tipo"] == "Geral")]["f1"].iloc[0]
    lab = [f"{(PAISES if tipo == 'País' else CURSOS).get(g, g)} (N = {n})<br>F1-macro {fmt(v, 3)}" for g, n, v in zip(d["grupo"], d["n"], d["f1"])]
    f = go.Figure(go.Bar(y=lab, x=d["f1"], orientation="h", marker_color=[PAL["teal"] if n >= 30 else PAL["mist"] for n in d["n"]],
                         error_x=dict(type="data", symmetric=False, array=(d["ic_sup"] - d["f1"]).values, arrayminus=(d["f1"] - d["ic_inf"]).values, color=PAL["slate"]),
                         hovertemplate="%{y}<br>%{x:.3f}<extra></extra>"))
    f.add_vline(x=geral, line_dash="dash", line_color=PAL["orange"])
    f.add_annotation(x=geral, y=1.03, yref="paper", text=f"geral {fmt(geral, 3)}", showarrow=False, xanchor="left", xshift=6, font=dict(color=PAL["slate"], size=12))
    f.update_xaxes(title="F1-macro no teste (barras: IC de 95% por bootstrap)", range=[0, 1])
    return style(f, max(300, 58 * len(d) + 90), margin=dict(l=8, r=8, t=30, b=8))


def fig_sil():
    f = go.Figure(go.Scatter(x=sil["k"], y=sil["silhueta"], mode="lines+markers+text", text=[fmt(v, 3) for v in sil["silhueta"]],
                             textposition="top center", line=dict(color=PAL["teal"], width=3), marker=dict(size=9, color=[PAL["orange"] if k == 3 else PAL["teal"] for k in sil["k"]]),
                             hovertemplate="k = %{x}: %{y:.3f}<extra></extra>"))
    f.add_hrect(y0=0, y1=0.25, fillcolor=PAL["mist"], opacity=0.15, line_width=0)
    f.add_annotation(x=8, y=0.015, text="até 0,25: sem estrutura substancial (Kaufman e Rousseeuw, 1990)", showarrow=False, xanchor="right", font=dict(size=12, color=PAL["slate"]))
    f.update_xaxes(title="Número de clusters (k)", dtick=1)
    f.update_yaxes(title="Coeficiente de Silhueta médio", range=[0, 0.3])
    return style(f, 320)


def fig_heat(k):
    d = perfis[perfis["k"] == k].sort_values("A")
    z = ((d[CC].values - P_MEAN.values) / P_STD.values)
    f = go.Figure(go.Heatmap(z=z, x=[f"{c}" for c in CC], y=[f"{p} (N = {int(n)})" for p, n in zip(d["perfil"], d["n"])],
                             text=[[fmt(v, 2) for v in r] for r in d[CC].values], texttemplate="%{text}",
                             colorscale=[[0, PAL["orange"]], [0.5, "#FFFFFF"], [1, PAL["teal"]]], zmid=0, zmin=-1.8, zmax=1.8,
                             colorbar=dict(title="vs. média", thickness=10, len=0.8),
                             hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>"))
    f.update_yaxes(autorange="reversed", ticks="")
    f.update_xaxes(side="top", ticks="")
    return style(f, 90 + 62 * k)


def fig_perfil_classe(k):
    col = f"perfil_k{k}"
    ct = pd.crosstab(pessoas[col], pessoas["classe"], normalize="index") * 100
    ordem = perfis[perfis["k"] == k].sort_values("A")["perfil"].tolist()
    f = go.Figure()
    for c in CLS_ORDER:
        f.add_bar(name=c, y=ordem, x=[ct.loc[o, c] if c in ct.columns else 0 for o in ordem], orientation="h", marker_color=CLS_COLOR[c],
                  text=[pct(ct.loc[o, c], 0) for o in ordem], textposition="inside", textfont_color="white" if c != "Média" else PAL["ink"])
    f.update_layout(barmode="stack")
    f.update_xaxes(title="% de estudantes do perfil em cada classe de ansiedade", range=[0, 100])
    f.update_yaxes(autorange="reversed")
    return style(f, 90 + 50 * k, legend=dict(orientation="h", y=-0.3, traceorder="normal"))


def fig_perfil_pais(k):
    col = f"perfil_k{k}"
    n = pessoas["Country"].value_counts()
    ct = pd.crosstab(pessoas["Country"], pessoas[col], normalize="index") * 100
    ordem = perfis[perfis["k"] == k].sort_values("A")["perfil"].tolist()
    pal = [PAL["teal"], PAL["mist"], PAL["orange"], PAL["navy2"], PAL["slate"], PAL["line"]]
    f = go.Figure()
    paises = n.index.tolist()
    for i, o in enumerate(ordem):
        f.add_bar(name=o, x=[f"{PAISES.get(p, p)} (N = {n[p]})" for p in paises], y=[ct.loc[p, o] if o in ct.columns else 0 for p in paises], marker_color=pal[i % len(pal)])
    f.update_layout(barmode="stack")
    f.update_yaxes(title="% dos estudantes do país", range=[0, 100])
    return style(f, 380, legend=dict(orientation="h", y=-0.35, traceorder="normal"))


# ----------------------------------------------------------------------------- páginas
def page_home():
    best = best_cv.index[0]
    p3 = perfis[perfis["k"] == 3].sort_values("A")
    return html.Div([
        header("A ansiedade frente à IA é predizível de forma moderada, e a Prontidão é o sinal mais forte.",
               "Resultados de aprendizado de máquina sobre a base FITPED: 1.146 estudantes universitários de oito países, coletados entre 2022 e 2024."),
        kpis([(fmt_int(N_REG), "registros"), (fmt_int(N_EST), "estudantes únicos"), ("8", "países"),
              (fmt(best_cv.iloc[0], 2), f"F1-macro na validação cruzada ({best})"),
              (fmt(teste.set_index("modelo").loc[best, "f1_macro"], 2), f"F1-macro no teste ({best})"),
              (pct(p3["pct"].iloc[-1], 0), "dos estudantes no perfil mais ansioso")]),
        grid([
            html.Section([html.H2("Pergunta 1: o que prediz a ansiedade?"),
                          html.P("Os cinco algoritmos ficaram entre 0,39 e 0,41 de F1-macro na validação cruzada, sem diferença estatisticamente significativa. "
                                 "A classe Alta é a mais difícil de identificar. Prontidão e Bem Social lideram a importância nos três modelos examinados, "
                                 "e valores baixos de Prontidão empurram a previsão para ansiedade alta."),
                          html.P([dcc.Link("Ver modelos", href="/modelos"), " e ", dcc.Link("interpretabilidade", href="/interpretabilidade"), "."])], className="answer"),
            html.Section([html.H2("Pergunta 2: existem perfis de estudantes?"),
                          html.P("Três perfis organizam os estudantes: Confiantes e Engajados (39,5%), Moderados (49,5%) e Ansiosos e Resistentes (11,0%). "
                                 "A silhueta baixa indica que eles recortam um contínuo, e não grupos naturalmente separados. "
                                 "Sem usar o construto de ansiedade, os grupos mudam pouco."),
                          html.P([dcc.Link("Ver perfis", href="/perfis"), "."])], className="answer"),
        ]),
        html.P([html.Strong("Como ler: "), "os resultados descrevem associações em dados transversais e autorrelatados, de uma amostra de conveniência concentrada na "
                "Eslováquia (57% dos registros) e em cursos de TI (69%). O modelo não serve como instrumento de decisão individual."], className="note wide"),
    ])


def eda_filters():
    def dd(id_, label, options):
        return html.Div([html.Label(label, htmlFor=id_), dcc.Dropdown(id=id_, options=options, multi=True, placeholder="Todos")], className="filter")
    por_freq = lambda col: reg[col].value_counts().index
    return html.Div([
        dd("f-pais", "País", [{"label": PAISES.get(v, v), "value": v} for v in por_freq("Country")]),
        dd("f-curso", "Curso", [{"label": v, "value": v} for v in por_freq("Curso")]),
        dd("f-genero", "Gênero", [{"label": GENEROS.get(v, v), "value": v} for v in por_freq("Gender")]),
        dd("f-ano", "Ano de coleta", [{"label": str(a), "value": int(a)} for a in sorted(reg["year"].unique())]),
    ], className="filters")


def page_eda():
    return html.Div([
        header("Uma amostra desbalanceada, com ansiedade abaixo do centro e correlações fracas com os demais construtos.",
               "Use os filtros para explorar subgrupos. As estatísticas abaixo se recalculam; o alfa de Cronbach vem da base completa."),
        eda_filters(),
        html.Div(id="eda-kpis"),
        html.P(id="eda-aviso", className="note wide"),
        grid([panel("Registros por país", graph("g-pais", 320)),
              panel("Distribuição dos escores por construto", graph("g-box", 320), note="Escala de 1 a 5. Ansiedade em laranja.")]),
        grid([panel("Correlação entre construtos", graph("g-corr", 420), note="Correlação de Pearson por pares. A ansiedade é a única com correlações negativas, de magnitude baixa."),
              html.Div([panel("Ansiedade média por ano de coleta", graph("g-ano", 200),
                              note="Barras: intervalo de confiança de 95% da média. A onda de 2023 reúne países que só participaram nela."),
                        panel("Ansiedade por país", graph("g-anx-pais", 200))])]),
        panel("Estatística descritiva e confiabilidade", html.Div(id="eda-tabela"),
              note="DP: desvio-padrão. α de Cronbach calculado na base completa; Alfabetização (α = 0,688) é o único construto abaixo de 0,70."),
        html.H2("Ausências estruturais", className="section-title"),
        grid([panel("Respostas iguais a 0 por item", static_graph(fig_zeros(), 330),
                    note="Os 31 itens de L, RE, R, SG, CM e A não têm nenhum zero. Nos quatro construtos mostrados, o 0 indica que o item não se aplica."),
              panel("O que isso significa", html.Div([
                  table(pd.DataFrame({"Construto": [f"{k} {CONSTRUTOS[k]}" for k in aus["blocos_zerados"]], "Estudantes com o bloco inteiro zerado": [fmt_int(v) for v in aus["blocos_zerados"].values()],
                                      "% dos registros": [pct(v / aus["n_registros"] * 100) for v in aus["blocos_zerados"].values()]})),
                  html.P([html.Strong(f"{fmt(aus['horas_ia_media_bloco_IM_zerado'], 1)} h contra {fmt(aus['horas_ia_media_demais'], 1)} h: "),
                          "horas médias de curso de IA de quem zerou o bloco IM e dos demais. O zero reflete falta de experiência prévia, e por isso foi tratado como ausente, com uma flag binária por construto."], className="callout")]))]),
    ])


def page_prep():
    d = alvo["contagem"]
    return html.Div([
        header("A ansiedade foi dividida em três classes por tercis, e a base foi preparada sem vazamento entre treino e teste.",
               "Variável-alvo, tratamento dos dados e partição usados nos modelos."),
        kpis([(fmt(alvo["corte_1"], 2) + " e " + fmt(alvo["corte_2"], 2), "cortes do escore (tercis)"), (fmt(alvo["assimetria"], 2), "assimetria do escore"),
              ("< 0,001", "p do Shapiro-Wilk (não normal)"), ("32", "atributos preditores")]),
        grid([panel("Escore de Ansiedade e classes", static_graph(fig_alvo(), 340),
                    note="Linhas tracejadas: cortes em 2,00 e 3,00. Como o escore é a média de 5 respostas inteiras, muitos registros caem exatamente nos cortes; a regra 'até 2,00' os coloca na classe de baixo."),
              panel("Registros por classe", html.Div([table(pd.DataFrame({"Classe": CLS_ORDER, "Regra": ["até 2,00", "de 2,00 a 3,00", "acima de 3,00"],
                                                                         "Registros": [fmt_int(d[c]) for c in CLS_ORDER], "%": [pct(d[c] / sum(d.values()) * 100) for c in CLS_ORDER]})),
                                                      html.P("Cortes por percentis, e não por média e desvio-padrão, porque o escore não segue a distribuição normal. "
                                                             "A alternativa de cortes fixos na escala gerou classes desbalanceadas em um teste complementar fora do notebook.", className="note")]))]),
        grid([panel("Divisão treino e teste", html.Div([static_graph(fig_split(), 300)]),
                    note=f"Treino: {alvo['split_n']['train']} registros. Teste: {alvo['split_n']['test']}. A divisão é por estudante: as duas ondas dos 59 estudantes longitudinais ficam na mesma partição."),
              panel("Decisões de pré-processamento", html.Dl([
                  html.Dt("Ausentes estruturais"), html.Dd("Zeros de IM, S, C e BI viram ausentes, com flags binárias. XGBoost usa a base com ausentes; os demais algoritmos usam a base imputada pela mediana do treino e padronizada."),
                  html.Dt("Valores extremos"), html.Dd("Horas de curso de IA: limite de 300 h e transformação log1p (afetou 4 registros). Idade: limite de 45 anos (afetou 24 registros)."),
                  html.Dt("Variáveis categóricas"), html.Dd("Gênero, país e curso em one-hot. Turquia, França e Ucrânia (N ≤ 6) agrupadas em uma categoria."),
                  html.Dt("Prevenção de vazamento"), html.Dd("O escore de Ansiedade não entra como preditor, pois define a variável-alvo. Mediana e padronização calculadas só no treino."),
                  html.Dt("Atributos (32)"), html.Dd("9 escores de construtos, 4 flags de ausência, 3 contextuais (idade, ano de curso, horas de IA) e 16 variáveis dummy (gênero 3, país 6, curso 7)."),
              ], className="deflist"))]),
    ])


def page_models():
    best = best_cv.index[0]
    cvt = cv.copy()
    cols = ["Regressão Logística", "k-NN", "SVM", "Random Forest", "XGBoost"]
    rows = [[str(int(r["fold"]))] + [fmt(r[c], 3) for c in cols] for _, r in cv.iterrows()]
    rows.append(["Média"] + [fmt(cv[c].mean(), 3) for c in cols])
    rows.append(["DP"] + [fmt(cv[c].std(), 3) for c in cols])
    cvtab = pd.DataFrame(rows, columns=["Fold"] + cols)
    wt = pd.DataFrame([[f"Random Forest contra {w['modelo']}", fmt(w["W"], 1), fmt(w["p"], 4), "sem diferença significativa"] for w in wil["wilcoxon"]],
                      columns=["Comparação", "Estatística W", "p-valor", "Resultado"])
    tt = teste.copy()
    tt = pd.DataFrame({"Modelo": tt["modelo"], "Acurácia": [fmt(v, 3) for v in tt["acuracia"]], "F1-macro": [fmt(v, 3) for v in tt["f1_macro"]]})
    return html.Div([
        header("Os cinco algoritmos têm desempenho moderado e estatisticamente indistinguível.",
               "Comparação por validação cruzada (apenas no treino) e avaliação final no conjunto de teste de 236 registros."),
        html.H2("Validação cruzada", className="section-title"),
        grid([panel("F1-macro médio por modelo", static_graph(fig_cv(), 330),
                    note="5 folds estratificados por grupo (StratifiedGroupKFold), com os registros de cada estudante no mesmo fold. Valores do notebook executado no Colab."),
              panel("F1-macro em cada fold", table(cvtab, bold_rows=(5, 6)),
                    note="A variação entre folds (DP de 0,03 a 0,05) é maior que a diferença entre o melhor e o pior modelo (0,02).")]),
        panel("Teste de Wilcoxon pareado por fold", table(wt, num_cols=["Estatística W", "p-valor"]),
              note=f"Nenhum p-valor chega a 0,05. Com 5 pares, o menor p-valor possível é {fmt(wil['p_minimo_possivel'], 4)}, então o teste não poderia declarar significância. "
                   "Ausência de significância não prova equivalência."),
        html.H2("Conjunto de teste", className="section-title"),
        html.Div([html.Div([html.Label("Modelo", htmlFor="m-modelo"), dcc.Dropdown(id="m-modelo", options=[{"label": m, "value": m} for m in MODELOS], value="Random Forest", clearable=False)], className="filter"),
                  html.Div([html.Label("Matriz de confusão", htmlFor="m-modo"), dcc.RadioItems(id="m-modo", options=[{"label": "contagens", "value": "n"}, {"label": "% por classe real", "value": "p"}], value="n", inline=True)], className="filter")],
                 className="filters"),
        html.P(id="m-texto", className="callout wide"),
        grid([panel("Matriz de confusão", graph("g-cm", 340), note="Linhas: classe real. Colunas: classe prevista. A cor mostra a taxa por classe real."),
              panel("Curvas ROC (um contra todos)", graph("g-roc", 340), note="A diagonal é o acaso (AUC 0,50). Cada curva trata uma classe contra as outras duas.")]),
        grid([panel("Relatório por classe", html.Div(id="m-relatorio")),
              panel("Desempenho de todos os modelos no teste", table(tt), note="F1-macro no teste (0,50) é maior que na validação cruzada (0,41): a partição de teste é pequena e pode ter sido favorável.")]),
    ])


def page_shap():
    return html.Div([
        header("Prontidão e Bem Social dominam a previsão, e valores baixos empurram para ansiedade alta.",
               "Interpretabilidade com valores SHAP, calculados no conjunto de teste. Mostram o que o modelo usa, não o que causa a ansiedade."),
        html.H2("Importância global", className="section-title"),
        html.Div([html.Div([html.Label("Modelo", htmlFor="s-modelo"), dcc.Dropdown(id="s-modelo", options=[{"label": m, "value": m} for m in ("XGBoost", "Random Forest")], value="XGBoost", clearable=False)], className="filter"),
                  html.Div([html.Label("Variáveis exibidas", htmlFor="s-topn"), dcc.Slider(id="s-topn", min=5, max=20, step=1, value=15, marks={5: "5", 10: "10", 15: "15", 20: "20"}, tooltip={"placement": "bottom"})], className="filter wide-filter")], className="filters"),
        panel("Importância média |SHAP|", graph("g-imp", 420),
              note="Turquesa: construtos. Cinza: demais variáveis. As escalas de XGBoost e Random Forest não são comparáveis; compare as posições. Os construtos do meio do ranking têm importâncias quase iguais, então sua ordem não é interpretável."),
        html.H2("Direção do efeito", className="section-title"),
        html.Div([html.Div([html.Label("Classe", htmlFor="b-classe"), dcc.RadioItems(id="b-classe", options=[{"label": c, "value": c} for c in ("Alta", "Média", "Baixa")], value="Alta", inline=True)], className="filter"),
                  html.Div([html.Label("Variáveis exibidas", htmlFor="b-n"), dcc.Slider(id="b-n", min=5, max=15, step=1, value=12, marks={5: "5", 10: "10", 15: "15"}, tooltip={"placement": "bottom"})], className="filter wide-filter")], className="filters"),
        panel("Cada ponto é um estudante do teste (XGBoost)", graph("g-bee", 520), hint="Cor: valor da variável no estudante (azul baixo, vermelho alto, cinza ausente). Posição horizontal: o quanto a variável deslocou a previsão.",
              note="Para Prontidão, Bem Social, Alfabetização e Intenção Comportamental, valores baixos tendem a aumentar a previsão de ansiedade Alta. Motivação Intrínseca e Relevância têm efeito menos uniforme."),
        html.H2("Efeito de uma variável", className="section-title"),
        html.Div([html.Div([html.Label("Variável (eixo x)", htmlFor="d-x"), dcc.Dropdown(id="d-x", options=[{"label": var_label(v), "value": v} for v in SHAP_F], value="RE", clearable=False)], className="filter"),
                  html.Div([html.Label("Cor", htmlFor="d-c"), dcc.Dropdown(id="d-c", options=[{"label": var_label(v), "value": v} for v in SHAP_F], value="L", clearable=False)], className="filter"),
                  html.Div([html.Label("Classe", htmlFor="d-k"), dcc.RadioItems(id="d-k", options=[{"label": c, "value": c} for c in ("Alta", "Média", "Baixa")], value="Alta", inline=True)], className="filter")], className="filters"),
        panel("Gráfico de dependência", graph("g-dep", 400),
              note="Com Prontidão, o efeito sobre a classe Alta é positivo até cerca de 3, perto de zero entre 3,2 e 4,2 e negativo acima de 4,3, com dispersão em 5,0. "
                   "A cor sugere, sem provar, uma interação com a variável escolhida."),
        html.H2("Consistência entre modelos", className="section-title"),
        grid([panel("Posição de cada construto em três modelos", static_graph(fig_bump(), 460),
                    note="Posições do XGBoost e do Random Forest vêm de SHAP com TreeExplainer. As do SVM vêm da apresentação (KernelExplainer com 50 registros de fundo e 100 de teste, estimativa aproximada)."),
              panel("Leitura", html.Div([html.P("A Prontidão é a primeira nos três modelos, e o Bem Social está sempre entre os três primeiros."),
                                         html.P("A ordem do miolo muda bastante: Motivação Intrínseca vai de 4º (XGBoost) a 10º (Random Forest), e Intenção Comportamental de 5º (Random Forest) a 12º (SVM)."),
                                         html.P("Concordância não é correção: modelos diferentes podem compartilhar o mesmo viés, por exemplo por causa das correlações entre construtos.")], className="prose"))]),
    ])


def page_sub():
    return html.Div([
        header("O desempenho varia entre países e cursos, mas as estimativas são instáveis.",
               "O modelo foi avaliado separadamente em cada subgrupo do conjunto de teste, com intervalos de confiança por bootstrap."),
        html.Div([html.Div([html.Label("Modelo", htmlFor="u-modelo"), dcc.Dropdown(id="u-modelo", options=[{"label": m, "value": m} for m in MODELOS], value="Random Forest", clearable=False)], className="filter"),
                  html.Div([html.Label("Agrupar por", htmlFor="u-tipo"), dcc.RadioItems(id="u-tipo", options=[{"label": "País", "value": "País"}, {"label": "Curso", "value": "Curso"}], value="País", inline=True)], className="filter")], className="filters"),
        grid([panel("F1-macro por subgrupo", graph("g-sub", 340), note="Barras claras: subgrupos com menos de 30 estudantes. IC de 95% por bootstrap (1.000 reamostragens), calculado para este dashboard e ausente do notebook."),
              panel("Detalhes", html.Div(id="u-tabela"))]),
        html.P([html.Strong("Atenção: "), "os intervalos são muito largos e se sobrepõem, então não há base para afirmar que o modelo é pior em um país ou curso específico. "
                "O resultado mais seguro é que o desempenho pode variar e que um modelo treinado nesta amostra não deve ser presumido igualmente confiável para outras populações. "
                "Esta análise mostra desempenho por subgrupo, e não generalização para países novos."], className="callout wide"),
    ])


def page_perfis():
    v = sem_a
    g = pd.DataFrame(v["grupos"])
    t = pd.DataFrame({"Grupo (sem o construto A)": g["g9"], "Estudantes": [fmt_int(x) for x in g["n"]], "Ansiedade média": [fmt(x, 2) for x in g["A_media"]], "% na classe Alta": [pct(x, 0) for x in g["pct_alta"]]})
    return html.Div([
        header("Três perfis organizam os estudantes ao longo de um gradiente de engajamento e ansiedade.",
               "K-Means em nível de estudante (N = 1.146), com os dez construtos padronizados. Os perfis recortam um contínuo, não grupos naturais."),
        grid([panel("Número de clusters", static_graph(fig_sil(), 320), note="O maior valor é k = 2 (0,243), seguido de k = 3 (0,203, em laranja). Adotou-se k = 3 por interpretabilidade: isola um subgrupo de alta ansiedade que k = 2 mistura ao grupo intermediário."),
              html.Div([html.Div([html.Label("Número de perfis (k)", htmlFor="p-k"), dcc.RadioItems(id="p-k", options=[{"label": str(k), "value": k} for k in range(2, 7)], value=3, inline=True)], className="filter"),
                        html.Div(id="p-nota", className="callout")])]),
        panel("Perfil médio em cada construto", graph("g-heat", 340), note="Cor: desvio em relação à média geral (turquesa acima, laranja abaixo). Números: escore médio de 1 a 5. A cor indica acima ou abaixo da média, não bom ou ruim."),
        html.Div(id="p-tabela"),
        grid([panel("Perfis e classe de ansiedade", graph("g-pclasse", 280), note="Percentuais por perfil. Como a ansiedade entra no agrupamento e também define a classe, parte dessa convergência é esperada por construção."),
              panel("Perfis por país", graph("g-ppais", 380), note="Turquia, França e Ucrânia têm N ≤ 6 e não são interpretáveis. As diferenças entre países refletem uma amostra de conveniência, e não padrões culturais.")]),
        html.H2("Verificação sem o construto de ansiedade", className="section-title"),
        kpis([(fmt(v["ari"], 2), "índice de Rand ajustado entre as soluções com e sem A"), ("< 0,001", f"p do Kruskal-Wallis para a ansiedade entre os grupos (H = {fmt(v['kruskal_estatistica'], 1)})")]),
        grid([panel("Grupos formados só com os nove construtos positivos", table(t)),
              panel("Leitura", html.Div([html.P("Refazer o K-Means sem o construto A produz grupos praticamente idênticos, e a ansiedade, que não participou da formação, continua diferindo entre eles."),
                                         html.P("O p-valor mostra que a diferença não é acaso, não que ela é grande: 47% dos estudantes do grupo de menor engajamento estão na classe Alta, contra 22% no de maior engajamento."),
                                         html.P("É uma checagem nos mesmos dados; a estabilidade dos grupos por reamostragem não foi testada.")], className="prose"))]),
    ])


def page_about():
    return html.Div([
        header("Fonte dos dados, método e limites deste dashboard.", "Para quem for citar ou reproduzir os resultados."),
        grid([
            panel("Dados", html.Div([html.P("Base do consórcio FITPED (Skalka et al., 2025, Data in Brief): 1.205 registros de 1.146 estudantes de oito países, coletados entre 2022 e 2024, "
                                            "com 50 itens Likert em dez construtos (instrumento de Dai et al., 2020)."),
                                     html.P("Três países têm menos de 7 respondentes (Turquia, França e Ucrânia). A amostra é de conveniência.")], className="prose")),
            panel("Método", html.Div([html.P("Regressão Logística, k-NN, SVM, Random Forest e XGBoost classificam a ansiedade em três classes (tercis). Validação cruzada estratificada por grupo (5 folds), "
                                             "teste de Wilcoxon, SHAP e K-Means com Coeficiente de Silhueta."),
                                      html.P("Os valores de validação cruzada e Wilcoxon são os do notebook executado no Colab. O restante foi reproduzido com o mesmo pipeline, "
                                             "e as métricas de teste coincidem com as do notebook.")], className="prose")),
        ]),
        panel("Origem de cada resultado", table(pd.DataFrame({
            "Resultado": ["Validação cruzada e Wilcoxon", "Métricas de teste, matriz de confusão e ROC", "Subgrupos (F1 por país e curso)", "Intervalos de confiança por bootstrap",
                          "SHAP do XGBoost e do Random Forest", "SHAP do SVM", "Perfis, silhueta e verificação sem A"],
            "Origem": ["Saídas do notebook (Colab)", "Reproduzido com o pipeline do notebook; coincide com o notebook", "Reproduzido; coincide com o notebook",
                       "Calculado para este dashboard", "Reproduzido; coincide com o notebook", "Posições da apresentação (aproximado)", "Código do notebook; saídas reproduzidas"]}), num_cols=[])),
        panel("Glossário", html.Dl([
            html.Dt("F1-macro"), html.Dd("Média do F1 das três classes, com o mesmo peso para cada uma. O F1 combina precisão e revocação."),
            html.Dt("AUC"), html.Dd("Probabilidade de o modelo dar escore maior a um estudante da classe do que a um de fora. 0,5 é o acaso."),
            html.Dt("Valor SHAP"), html.Dd("Contribuição de uma variável para a previsão de um estudante, na escala bruta do modelo. Positivo aumenta a chance da classe."),
            html.Dt("Coeficiente de Silhueta"), html.Dd("Mede o quanto cada estudante se parece com o próprio grupo e se afasta do vizinho. Até 0,25 indica ausência de estrutura substancial."),
            html.Dt("Índice de Rand ajustado"), html.Dd("Concordância entre dois agrupamentos, descontado o acaso: 1 é idêntico e 0 é sem relação."),
            html.Dt("Alfa de Cronbach"), html.Dd("Consistência interna dos itens de um construto. A partir de 0,70 é considerado aceitável."),
        ], className="deflist")),
        panel("Limitações", html.Ul([html.Li("Dados transversais e autorrelatados: associações, não causas."), html.Li("Amostra de conveniência: 57% da Eslováquia e 69% de cursos de TI."),
                                     html.Li("Conjunto de teste com 236 registros; hiperparâmetros não ajustados."), html.Li("Alfabetização com confiabilidade abaixo do convencional (α = 0,688)."),
                                     html.Li("Quatro construtos com ausência estrutural, tratada por imputação pela mediana.")], className="prose")),
    ])


PAGES = {"/": ("Visão geral", page_home), "/amostra": ("Amostra e exploração", page_eda), "/preparacao": ("Preparação dos dados", page_prep),
         "/modelos": ("Modelos", page_models), "/interpretabilidade": ("Interpretabilidade", page_shap), "/subgrupos": ("Subgrupos", page_sub),
         "/perfis": ("Perfis de estudantes", page_perfis), "/sobre": ("Sobre os dados e o método", page_about)}

# ----------------------------------------------------------------------------- aplicativo
app = Dash(__name__, suppress_callback_exceptions=True, title="Ansiedade e prontidão frente à IA")
server = app.server

app.layout = html.Div([
    dcc.Location(id="url"),
    html.A("Ir para o conteúdo", href="#conteudo", className="skip"),
    html.Aside([html.Div([html.H2("Ansiedade e prontidão frente à IA"), html.P("PPGIA, Aprendizado de Máquina", className="brand-sub")], className="brand"),
                html.Nav(id="nav", **{"aria-label": "Seções"}),
                html.P("Dados: FITPED (Skalka et al., 2025)", className="side-foot")], className="sidebar"),
    html.Main(id="conteudo", tabIndex=-1),
])


@app.callback(Output("nav", "children"), Output("conteudo", "children"), Input("url", "pathname"))
def render(path):
    path = (path or "/").rstrip("/") or "/"
    path = path if path in PAGES else "/"
    nav = [dcc.Link(lbl, href=p, className="navlink active" if p == path else "navlink") for p, (lbl, _) in PAGES.items()]
    return nav, PAGES[path][1]()


# ---- amostra e exploração
def filtrar(paises, cursos, generos, anos):
    d = reg
    if paises: d = d[d["Country"].isin(paises)]
    if cursos: d = d[d["Curso"].isin(cursos)]
    if generos: d = d[d["Gender"].isin(generos)]
    if anos: d = d[d["year"].isin(anos)]
    return d


def eda_outputs(paises, cursos, generos, anos):
    d = filtrar(paises, cursos, generos, anos)
    n = len(d)
    if n == 0:
        empty = style(go.Figure(), 200)
        return (html.Div("Nenhum registro com esses filtros."), "Ajuste os filtros para ver os gráficos.", empty, empty, empty, empty, empty, html.Div())
    aviso = "Poucos registros: as estatísticas são instáveis." if n < 30 else ""
    k = kpis([(fmt_int(n), "registros"), (fmt_int(d["user_id"].nunique()), "estudantes únicos"), (fmt(d["A"].mean(), 2), "ansiedade média"), (pct((d["Anxiety_class"] == "Alta").mean() * 100), "na classe Alta")])
    c = d["Country"].value_counts().iloc[::-1]
    f1 = go.Figure(go.Bar(y=[PAISES.get(x, x) for x in c.index], x=c.values, orientation="h", marker_color=PAL["teal"], text=[fmt_int(v) for v in c.values], textposition="outside",
                          hovertemplate="%{y}: %{x} registros<extra></extra>"))
    f1.update_xaxes(range=[0, c.max() * 1.15], title="Registros")
    f2 = go.Figure()
    for col in sorted(CC, key=lambda x: -d[x].mean()):
        f2.add_box(y=d[col].dropna(), name=col, marker_color=PAL["orange"] if col == "A" else PAL["teal"], line_width=1.5, boxpoints="outliers", showlegend=False,
                   hovertemplate=f"{col} {CONSTRUTOS[col]}<br>%{{y:.2f}}<extra></extra>")
    f2.update_yaxes(title="Escore (1 a 5)", range=[0.8, 5.2])
    if n >= 3:
        cr = d[CC].corr()
        f3 = go.Figure(go.Heatmap(z=cr.values, x=CC, y=CC, text=[[fmt(v, 2) for v in r] for r in cr.values], texttemplate="%{text}", textfont=dict(size=11),
                                  colorscale=[[0, PAL["orange"]], [0.5, "#FFFFFF"], [1, PAL["teal"]]], zmin=-1, zmax=1, colorbar=dict(thickness=10, len=0.8),
                                  hovertemplate="%{y} × %{x}: %{text}<extra></extra>"))
        f3.update_yaxes(autorange="reversed")
    else:
        f3 = go.Figure()
    g = d.groupby("year")["A"].agg(["mean", "std", "count"]).reset_index()
    ci = 1.96 * g["std"].fillna(0) / np.sqrt(g["count"])
    f4 = go.Figure(go.Bar(x=[f"{int(y)} (N = {int(c)})" for y, c in zip(g["year"], g["count"])], y=g["mean"], marker_color=PAL["teal"], error_y=dict(type="data", array=ci, color=PAL["slate"]),
                          text=[fmt(v, 2) for v in g["mean"]], textposition="inside", textfont_color="white", hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    f4.update_yaxes(range=[1, 4], title="Ansiedade média")
    f5 = go.Figure()
    for p in d["Country"].value_counts().index:
        f5.add_box(y=d.loc[d["Country"] == p, "A"], name=PAISES.get(p, p), marker_color=PAL["orange"], showlegend=False, line_width=1.2)
    f5.update_yaxes(title="Ansiedade", range=[0.8, 5.2])
    rows = []
    for col in CC:
        s = d[col]
        rows.append([f"{col} {CONSTRUTOS[col]}", fmt_int(s.notna().sum()), fmt(s.mean(), 2), fmt(s.std(), 2), fmt(s.median(), 2), pct(s.isna().mean() * 100), fmt(desc.loc[col, "alfa"], 3)])
    tb = table(pd.DataFrame(rows, columns=["Construto", "N válido", "Média", "DP", "Mediana", "% ausente", "α (base completa)"]), bold_rows=(5,))
    return k, aviso, style(f1, 320), style(f2, 320), style(f3, 420, margin=dict(l=8, r=8, t=8, b=8)), style(f4, 200), style(f5, 200), tb


@app.callback(Output("eda-kpis", "children"), Output("eda-aviso", "children"), Output("g-pais", "figure"), Output("g-box", "figure"), Output("g-corr", "figure"),
              Output("g-ano", "figure"), Output("g-anx-pais", "figure"), Output("eda-tabela", "children"),
              Input("f-pais", "value"), Input("f-curso", "value"), Input("f-genero", "value"), Input("f-ano", "value"))
def eda_cb(paises, cursos, generos, anos):
    return eda_outputs(paises, cursos, generos, anos)


# ---- modelos
def model_outputs(model, mode):
    rep = det["relatorio"][model]
    rows = [[c, fmt(rep[c]["precision"], 2), fmt(rep[c]["recall"], 2), fmt(rep[c]["f1-score"], 2), fmt_int(rep[c]["support"])] for c in CLS_ORDER]
    rows.append(["Média macro", fmt(rep["macro avg"]["precision"], 2), fmt(rep["macro avg"]["recall"], 2), fmt(rep["macro avg"]["f1-score"], 2), fmt_int(rep["macro avg"]["support"])])
    tb = table(pd.DataFrame(rows, columns=["Classe", "Precisão", "Revocação", "F1", "Suporte"]), bold_rows=(3,))
    r = teste.set_index("modelo").loc[model]
    txt = (f"{model}: acurácia {fmt(r['acuracia'], 3)} e F1-macro {fmt(r['f1_macro'], 3)}. Revocação da classe Alta: {fmt(rep['Alta']['recall'], 2)} "
           f"(só {fmt(rep['Alta']['recall'] * rep['Alta']['support'], 0)} dos {fmt(rep['Alta']['support'], 0)} estudantes com ansiedade alta foram identificados).")
    return fig_cm(model, mode), fig_roc(model), tb, txt


@app.callback(Output("g-cm", "figure"), Output("g-roc", "figure"), Output("m-relatorio", "children"), Output("m-texto", "children"), Input("m-modelo", "value"), Input("m-modo", "value"))
def model_cb(model, mode):
    return model_outputs(model, mode)


# ---- interpretabilidade
@app.callback(Output("g-imp", "figure"), Input("s-modelo", "value"), Input("s-topn", "value"))
def imp_cb(model, topn):
    return fig_importance(model, topn)


@app.callback(Output("g-bee", "figure"), Input("b-classe", "value"), Input("b-n", "value"))
def bee_cb(cls, n):
    return fig_beeswarm(cls, n)


@app.callback(Output("g-dep", "figure"), Input("d-x", "value"), Input("d-c", "value"), Input("d-k", "value"))
def dep_cb(x, c, k):
    return fig_dependence(x, c, k)


# ---- subgrupos
def sub_outputs(model, tipo):
    d = sub[(sub["modelo"] == model) & (sub["tipo"] == tipo)].sort_values("f1", ascending=False)
    names = PAISES if tipo == "País" else CURSOS
    rows = [[names.get(g, g), fmt_int(n), fmt(a, 3), fmt(f, 3), f"{fmt(lo, 2)} a {fmt(hi, 2)}", "N pequeno" if n < 30 else ""] for g, n, a, f, lo, hi in zip(d["grupo"], d["n"], d["acuracia"], d["f1"], d["ic_inf"], d["ic_sup"])]
    return fig_sub(model, tipo), table(pd.DataFrame(rows, columns=[tipo, "N", "Acurácia", "F1-macro", "IC de 95%", "Nota"]), num_cols=["N", "Acurácia", "F1-macro", "IC de 95%"])


@app.callback(Output("g-sub", "figure"), Output("u-tabela", "children"), Input("u-modelo", "value"), Input("u-tipo", "value"))
def sub_cb(model, tipo):
    return sub_outputs(model, tipo)


# ---- perfis
def perfis_outputs(k):
    d = perfis[perfis["k"] == k].sort_values("A")
    t = pd.DataFrame({"Perfil": d["perfil"], "Estudantes": [fmt_int(x) for x in d["n"]], "%": [pct(x) for x in d["pct"]], "Ansiedade média": [fmt(x, 2) for x in d["A"]],
                      "Média dos nove construtos positivos": [fmt(x, 2) for x in d["media_positivos"]], "% na classe Alta": [pct(x, 0) for x in d["pct_alta"]]})
    if k == 3:
        nota = "Confiantes e Engajados têm a menor ansiedade (2,39), Moderados ficam no meio (2,61) e Ansiosos e Resistentes têm a maior (3,12) e os menores escores nos construtos positivos. O nome 'Resistentes' é uma interpretação: os dados mostram baixa motivação e baixa intenção de uso."
    elif k == 5:
        top = d.sort_values("A").iloc[-1]
        nota = (f"Com k = 5 surge o {top['perfil']}: {pct(top['pct'], 0)} dos estudantes com construtos positivos altos (média {fmt(top['media_positivos'], 2)}) e a maior ansiedade "
                f"({fmt(top['A'], 2)}), compatível com um perfil 'ansiosos engajados'. Análise exploratória: a silhueta cai e a estabilidade não foi testada.")
    elif k == 2:
        nota = "Com k = 2 há a maior silhueta (0,243), mas o grupo de alta ansiedade fica misturado ao grupo intermediário."
    else:
        nota = f"Com k = {k}, os perfis continuam ordenados por ansiedade. A silhueta cai para {fmt(sil.set_index('k').loc[k, 'silhueta'], 3)}."
    tb = panel(f"Resumo dos {k} perfis", table(t))
    return fig_heat(k), tb, nota, fig_perfil_classe(k), fig_perfil_pais(k)


@app.callback(Output("g-heat", "figure"), Output("p-tabela", "children"), Output("p-nota", "children"), Output("g-pclasse", "figure"), Output("g-ppais", "figure"), Input("p-k", "value"))
def perfis_cb(k):
    return perfis_outputs(k)


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=int(os.environ.get("PORT", 8050)))
