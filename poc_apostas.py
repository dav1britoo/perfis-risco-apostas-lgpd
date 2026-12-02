# -*- coding: utf-8 -*-
"""
Prova de Conceito (PoC) - Clusterização e classificação de perfis de risco
em apostadores online sob a ótica da LGPD.

TCC - Engenharia da Computação - UNIFOR - Antonio Davi de Brito Oliveira (2026)

Etapas:
  1. Geração de base SINTÉTICA (N = 1.500, semente 42). Nenhum dado pessoal real
     é tratado. Os parâmetros do gerador são PREMISSAS declaradas (dicionário
     PARAMS), escolhidas para reproduzir a DIREÇÃO das associações relatadas na
     literatura (Heirene et al., 2026), e não as magnitudes do estudo original.
  2. Pré-processamento: imputação por mediana, log1p em variáveis assimétricas,
     padronização Z-score.
  3. Clusterização não supervisionada (K-Means; k por cotovelo + silhueta).
  4. Classificação supervisionada (XGBoost x Random Forest), SMOTE aplicado
     apenas dentro do treino (pipeline imblearn), validação cruzada estratificada
     10-fold repetida 5 vezes e avaliação final em conjunto de teste (30%).
  5. Explicabilidade com SHAP (global e individual) - base técnica do art. 20.
  6. Análise de sensibilidade: o ganho dos dados autodeclarados é recalculado
     variando o tamanho de efeito assumido no gerador.

Uso:  python poc_apostas.py          (gera ./resultados e ./figuras)
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
import re

from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier
import shap

warnings.filterwarnings("ignore")

SEED = 42
N = 1500
OUT = Path(__file__).resolve().parent
RES = OUT / "resultados"
FIG = OUT / "figuras"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Paleta (validada para daltonismo; ver skill de visualização) e estilo
# ---------------------------------------------------------------------------
AZUL, LARANJA, AQUA, AMARELO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
CINZA_TXT, CINZA_GRID = "#52514e", "#d9d8d4"
DIVERGENTE = LinearSegmentedColormap.from_list(
    "div", ["#1c5cab", "#86b6ef", "#f0efec", "#f19a96", "#c42f2f"])
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": CINZA_TXT, "axes.labelcolor": "#0b0b0b",
    "xtick.color": CINZA_TXT, "ytick.color": CINZA_TXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": CINZA_GRID, "grid.linewidth": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "figure.dpi": 100,
})

# ---------------------------------------------------------------------------
# 1. GERADOR SINTÉTICO
# ---------------------------------------------------------------------------
# Premissas do gerador (coeficientes sobre o fator latente de vulnerabilidade v).
# Sinal: + aumenta com o risco; - diminui com o risco.
PARAMS = {
    "pgsi_intercepto": 1.20,     # controla a prevalência de PGSI >= 8 (~13%)
    "pgsi_v": 0.75,              # PGSI depende fortemente do fator latente
    "idade_v": -4.0,             # mais jovens -> mais risco
    "deposito_v": 0.45,          # intensidade de depósitos
    "aposta_media_v": 0.35,      # valor médio por aposta
    "dias_ativos_v": 0.50,       # proporção de dias com aposta
    "recencia_v": -0.45,         # menos dias desde a última aposta
    "madrugada_v": 0.40,         # % de apostas entre 0h e 6h
    "saque_cancelado_v": 0.50,   # saques cancelados
    "satisfacao_v": -1.30,       # menor satisfação com o jogo -> mais risco
    "contas_v": 0.70,            # mais contas em outras operadoras
    "faltantes_autodeclarados": 0.04,  # não resposta no questionário
}


VIRGULA = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−"))
TRADUCOES = {"Feature value": "Valor do atributo", "Low": "Baixo", "High": "Alto"}


def salvar(fig, nome):
    """Padroniza decimais com vírgula (ABNT) e traduz rótulos do SHAP."""
    fig.canvas.draw()
    for ax in fig.axes:
        for eixo in (ax.xaxis, ax.yaxis):
            fmt = eixo.get_major_formatter()
            if isinstance(fmt, matplotlib.ticker.FixedFormatter):
                fmt.seq = [TRADUCOES.get(str(x), re.sub(r"(?<=\d)\.(?=\d)", ",", str(x))) for x in fmt.seq]
            elif isinstance(fmt, matplotlib.ticker.ScalarFormatter):
                eixo.set_major_formatter(VIRGULA)
    fig.canvas.draw()
    for t in fig.findobj(matplotlib.text.Text):
        txt = t.get_text()
        novo = TRADUCOES.get(txt, re.sub(r"(?<=\d)\.(?=\d)", ",", txt))
        if novo != txt:
            t.set_text(novo)
    fig.savefig(FIG / nome)
    plt.close(fig)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def gerar_base(n=N, seed=SEED, p=PARAMS, efeito_autodecl=1.0):
    """Gera a base sintética. `efeito_autodecl` multiplica os coeficientes dos
    dois itens autodeclarados (usado na análise de sensibilidade)."""
    rng = np.random.default_rng(seed)
    v = rng.normal(0, 1, n)  # fator latente (não observado)

    pgsi = np.exp(p["pgsi_intercepto"] + p["pgsi_v"] * v + rng.normal(0, 0.45, n)) - 1
    pgsi = np.clip(np.round(pgsi), 0, 27).astype(int)

    df = pd.DataFrame({"user_id": np.arange(1, n + 1)})
    df["age"] = np.clip(np.round(38 + p["idade_v"] * v + rng.normal(0, 11, n)), 18, 75).astype(int)
    df["days_registered"] = np.clip(np.round(np.exp(6.0 + 0.10 * v + rng.normal(0, 0.8, n))), 31, 3650).astype(int)

    # Componentes persistentes (comuns às janelas de 30 dias e 6 meses)
    dep = p["deposito_v"] * v + rng.normal(0, 0.6, n)
    stk = p["aposta_media_v"] * v + rng.normal(0, 0.6, n)
    atv = p["dias_ativos_v"] * v + rng.normal(0, 0.5, n)
    ntt = p["madrugada_v"] * v + rng.normal(0, 0.5, n)
    cwd = p["saque_cancelado_v"] * v + rng.normal(0, 0.4, n)

    for janela, dias, ruido in (("30d", 30, 0.50), ("6m", 180, 0.35)):
        df[f"deposit_intensity_{janela}"] = np.round(np.exp(3.4 + dep + rng.normal(0, ruido, n)), 2)
        df[f"mean_stake_{janela}"] = np.round(np.exp(2.8 + stk + rng.normal(0, ruido, n)), 2)
        prob_ativo = sigmoid(-1.2 + atv + rng.normal(0, ruido, n))
        df[f"active_days_{janela}"] = rng.binomial(dias, prob_ativo)
        media_noite = sigmoid(-2.3 + ntt + rng.normal(0, ruido, n))
        df[f"pct_bets_midnight_6am_{janela}"] = np.round(
            100 * rng.beta(20 * media_noite + 0.5, 20 * (1 - media_noite) + 0.5), 1)
        taxa = np.exp(-1.5 + cwd + rng.normal(0, ruido, n)) * (dias / 30) ** 0.8
        df[f"cancelled_withdrawals_{janela}"] = rng.poisson(taxa)

    lam = np.exp(1.6 + p["recencia_v"] * v + rng.normal(0, 0.5, n))
    df["days_since_last_bet"] = np.clip(rng.poisson(lam), 0, 30)

    k = efeito_autodecl
    df["gambling_satisfaction"] = np.clip(np.round(6.5 + k * p["satisfacao_v"] * v + rng.normal(0, 1.6, n)), 0, 10)
    df["no_wagering_accounts"] = np.clip(np.round(1.6 + k * p["contas_v"] * v + rng.normal(0, 0.9, n)), 1, 5)
    for col in ("gambling_satisfaction", "no_wagering_accounts"):
        falt = rng.random(n) < p["faltantes_autodeclarados"]
        df.loc[falt, col] = np.nan

    df["PGSI_score"] = pgsi
    df["PGSI_risk_group"] = (pgsi >= 8).astype(int)
    return df


# Conjuntos de atributos (configurações experimentais)
CONTA_30D = ["age", "days_registered", "deposit_intensity_30d", "mean_stake_30d",
             "active_days_30d", "days_since_last_bet", "pct_bets_midnight_6am_30d",
             "cancelled_withdrawals_30d"]
CONTA_6M = ["age", "days_registered", "deposit_intensity_6m", "mean_stake_6m",
            "active_days_6m", "days_since_last_bet", "pct_bets_midnight_6am_6m",
            "cancelled_withdrawals_6m"]
AUTODECL = ["gambling_satisfaction", "no_wagering_accounts"]
CONFIGS = {
    "C1: 30 dias (conta)": CONTA_30D,
    "C2: 6 meses (conta)": CONTA_6M,
    "C3: 30 dias (conta + autodeclarados)": CONTA_30D + AUTODECL,
    "C4: 6 meses (conta + autodeclarados)": CONTA_6M + AUTODECL,
}
LOG_COLS = [c for c in CONTA_30D + CONTA_6M if c.startswith(
    ("deposit_intensity", "mean_stake", "cancelled_withdrawals", "days_registered"))]

ROTULOS = {
    "age": "Idade", "days_registered": "Tempo de conta",
    "deposit_intensity_30d": "Intensidade de depósitos (30d)",
    "deposit_intensity_6m": "Intensidade de depósitos (6m)",
    "mean_stake_30d": "Valor médio da aposta (30d)", "mean_stake_6m": "Valor médio da aposta (6m)",
    "active_days_30d": "Dias ativos (30d)", "active_days_6m": "Dias ativos (6m)",
    "days_since_last_bet": "Dias desde a última aposta",
    "pct_bets_midnight_6am_30d": "% apostas 0h-6h (30d)", "pct_bets_midnight_6am_6m": "% apostas 0h-6h (6m)",
    "cancelled_withdrawals_30d": "Saques cancelados (30d)", "cancelled_withdrawals_6m": "Saques cancelados (6m)",
    "gambling_satisfaction": "Satisfação com o jogo (0-10)",
    "no_wagering_accounts": "Nº de contas em operadoras (1-5)",
}


def preparar(X):
    """Engenharia de atributos determinística (sem vazamento): log1p em
    variáveis monetárias/contagens assimétricas."""
    X = X.copy()
    for c in X.columns:
        if c in LOG_COLS:
            X[c] = np.log1p(X[c])
    return X


def pipeline(modelo):
    if modelo == "XGBoost":
        clf = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                            random_state=SEED, n_jobs=2)
    else:
        clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                     random_state=SEED, n_jobs=2)
    return Pipeline([
        ("imputacao", SimpleImputer(strategy="median")),
        ("padronizacao", StandardScaler()),
        ("smote", SMOTE(random_state=SEED, k_neighbors=5)),  # só atua no fit (treino)
        ("modelo", clf),
    ])


def metricas(y, prob, limiar=0.5):
    pred = (prob >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    sens, esp = tp / (tp + fn), tn / (tn + fp)
    return {
        "AUROC": roc_auc_score(y, prob), "AUPRC": average_precision_score(y, prob),
        "Sensibilidade": sens, "Especificidade": esp,
        "Precisao": tp / (tp + fp) if (tp + fp) else np.nan,
        "Acuracia": (tp + tn) / len(y), "Acuracia_balanceada": (sens + esp) / 2,
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


def ic_bootstrap_auc(y, prob, b=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, prob = np.asarray(y), np.asarray(prob)
    aucs = []
    for _ in range(b):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], prob[idx]))
    return np.percentile(aucs, [2.5, 97.5])


def dif_auc_pareada(y, p1, p2, b=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    difs = []
    for _ in range(b):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        difs.append(roc_auc_score(y[idx], p2[idx]) - roc_auc_score(y[idx], p1[idx]))
    difs = np.array(difs)
    return roc_auc_score(y, p2) - roc_auc_score(y, p1), np.percentile(difs, [2.5, 97.5])


# ---------------------------------------------------------------------------
# Figura 1 - arquitetura do pipeline
# ---------------------------------------------------------------------------
def figura_arquitetura():
    camadas = [
        ("1. Síntese de dados", "Gerador Python (NumPy) com premissas declaradas\nN = 1.500 | semente 42 | sem dados pessoais reais"),
        ("2. Pré-processamento e privacidade", "Minimização (art. 6º, III) | imputação por mediana\nlog1p | Z-score | SMOTE apenas no treino"),
        ("3. Modelagem", "K-Means (cotovelo + silhueta)  →  XGBoost × Random Forest\nvalidação cruzada 10-fold × 5 | teste 30%"),
        ("4. Explicabilidade e governança", "SHAP global e individual  →  relatório auditável\nsubsídio ao RIPD e ao art. 20 da LGPD"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    alturas = [8.3, 6.0, 3.7, 1.4]
    for (tit, desc), y in zip(camadas, alturas):
        ax.add_patch(FancyBboxPatch((0.4, y - 0.85), 9.2, 1.7, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    linewidth=1.2, edgecolor=AZUL, facecolor="#eef4fc"))
        ax.text(5, y + 0.38, tit, ha="center", va="center", fontsize=11, fontweight="bold", color="#0b0b0b")
        ax.text(5, y - 0.32, desc, ha="center", va="center", fontsize=9, color="#2b2b2b", linespacing=1.4)
    for y1, y2 in zip(alturas[:-1], alturas[1:]):
        ax.annotate("", xy=(5, y2 + 0.88), xytext=(5, y1 - 0.88),
                    arrowprops=dict(arrowstyle="-|>", color=CINZA_TXT, lw=1.4))
    salvar(fig, "fig1_arquitetura_pipeline.png")


def _valor(c, v):
    if pd.isna(v):
        return "ausente"
    if c.startswith(("deposit_intensity", "mean_stake")):
        return "R$ " + f"{v:.2f}".replace(".", ",")
    if float(v).is_integer():
        return f"{int(v)}"
    return f"{v:.1f}".replace(".", ",")


def figura_waterfall(valores, base, dados, cols, n_top=7):
    """Explicação individual (SHAP) em formato cascata, com rótulos em português."""
    ordem = np.argsort(-np.abs(valores))
    itens = [(f"{_valor(cols[i], dados[cols[i]])} = {ROTULOS[cols[i]]}", valores[i]) for i in ordem[:n_top]]
    resto = ordem[n_top:]
    if len(resto):
        itens.append((f"Demais {len(resto)} atributos", valores[resto].sum()))
    itens = itens[::-1]  # de baixo (menor) para cima (maior)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    atual = base
    for y, (rot, v) in enumerate(itens):
        cor = "#c42f2f" if v > 0 else AZUL
        ax.barh(y, v, left=atual, color=cor, height=0.62)
        ax.text(atual + v + (0.02 if v > 0 else -0.02), y, f"{v:+.3f}".replace(".", ",").replace("-", "−"),
                va="center", ha="left" if v > 0 else "right", fontsize=8.5, color="#0b0b0b")
        atual += v
    fx = atual
    ax.set_yticks(range(len(itens)))
    ax.set_yticklabels([r for r, _ in itens], fontsize=9)
    ax.grid(axis="y", visible=False)
    for xv, rot in ((base, "E[f(X)]"), (fx, "f(x)")):
        ax.axvline(xv, color=CINZA_TXT, lw=0.9, ls="--")
    prob = lambda z: 100 / (1 + np.exp(-z))
    vg = lambda z, nd: f"{z:.{nd}f}".replace(".", ",").replace("-", "−")
    ax.text(base - 0.02, len(itens) - 0.35, f"E[f(X)] = {vg(base, 3)}\n(prob. {vg(prob(base), 1)}%)",
            ha="right", va="bottom", fontsize=8, color=CINZA_TXT)
    ax.text(fx + 0.02, len(itens) - 0.35, f"f(x) = {vg(fx, 3)}\n(prob. {vg(prob(fx), 1)}%)",
            ha="left", va="bottom", fontsize=8, color=CINZA_TXT)
    cum = np.cumsum([base] + [v for _, v in itens])
    ax.set_xlim(cum.min() - 0.5, cum.max() + 0.2)
    ax.set_ylim(-0.6, len(itens) + 0.6)
    ax.set_xlabel("Contribuição SHAP (log-odds de alto risco)")
    salvar(fig, "fig6_shap_individual.png")


# ---------------------------------------------------------------------------
# Execução principal
# ---------------------------------------------------------------------------
def main():
    resumo = {"parametros_gerador": PARAMS, "N": N, "semente": SEED}
    figura_arquitetura()

    # ---------------- 1. Base sintética ----------------
    df = gerar_base()
    df.to_csv(RES / "base_sintetica.csv", index=False)
    y = df["PGSI_risk_group"].values
    resumo["prevalencia_alto_risco"] = float(y.mean())
    resumo["n_alto_risco"] = int(y.sum())
    resumo["pgsi_mediana"] = float(np.median(df["PGSI_score"]))
    resumo["pgsi_iqr"] = [float(np.percentile(df["PGSI_score"], 25)), float(np.percentile(df["PGSI_score"], 75))]
    resumo["faltantes"] = {c: int(df[c].isna().sum()) for c in AUTODECL}

    desc = df.drop(columns=["user_id"]).describe().T
    desc.to_csv(RES / "estatistica_descritiva.csv")
    desc_grupo = df.groupby("PGSI_risk_group")[CONTA_30D + AUTODECL].median().T
    desc_grupo.columns = ["Mediana PGSI<8", "Mediana PGSI>=8"]
    desc_grupo.to_csv(RES / "medianas_por_grupo.csv")

    # ---------------- 2/3. Clusterização ----------------
    feats_cluster = CONTA_30D + AUTODECL
    Xc = preparar(df[feats_cluster])
    Xc = SimpleImputer(strategy="median").fit_transform(Xc)
    Xc = StandardScaler().fit_transform(Xc)
    ks = list(range(2, 9))
    wcss, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Xc)
        wcss.append(float(km.inertia_))
        sil.append(float(silhouette_score(Xc, km.labels_)))
    k_sil = ks[int(np.argmax(sil))]
    resumo["kmeans"] = {"k": ks, "wcss": wcss, "silhueta": sil, "k_maior_silhueta": k_sil}

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
    axs[0].plot(ks, wcss, color=AZUL, lw=2, marker="o", ms=6)
    axs[0].set_xlabel("Número de clusters (k)")
    axs[0].set_ylabel("WCSS")
    axs[0].set_title("(a) Método do cotovelo", loc="left")
    axs[1].plot(ks, sil, color=AZUL, lw=2, marker="o", ms=6)
    axs[1].set_xlabel("Número de clusters (k)")
    axs[1].set_ylabel("Silhueta média")
    axs[1].set_title("(b) Largura média da silhueta", loc="left")
    for ax in axs:
        ax.set_xticks(ks)
    fig.tight_layout()
    salvar(fig, "fig2_cotovelo_silhueta.png")

    km2 = KMeans(n_clusters=2, n_init=20, random_state=SEED).fit(Xc)
    k2 = pd.Series(y).groupby(km2.labels_).agg(["size", "mean", "sum"])
    resumo["kmeans_k2"] = {"tamanhos": k2["size"].tolist(), "prevalencia": k2["mean"].tolist(),
                            "captura": (k2["sum"] / y.sum()).tolist()}

    # k operacional: 3 perfis (baixo, moderado, alto) - justificado no texto
    K_OP = 3
    km = KMeans(n_clusters=K_OP, n_init=20, random_state=SEED).fit(Xc)
    df["cluster"] = km.labels_
    centroides = pd.DataFrame(km.cluster_centers_, columns=feats_cluster)
    prev = df.groupby("cluster")["PGSI_risk_group"].mean()
    ordem = prev.sort_values().index.tolist()  # do menor para o maior risco
    nomes = {ordem[0]: "Perfil A", ordem[1]: "Perfil B", ordem[2]: "Perfil C"}
    df["perfil"] = df["cluster"].map(nomes)
    perfil_tab = df.groupby("perfil").agg(
        n=("user_id", "size"), prevalencia_pgsi8=("PGSI_risk_group", "mean"),
        pgsi_medio=("PGSI_score", "mean"), idade_mediana=("age", "median"),
        deposito_mediano=("deposit_intensity_30d", "median"), aposta_mediana=("mean_stake_30d", "median"),
        dias_ativos_mediana=("active_days_30d", "median"), satisfacao_mediana=("gambling_satisfaction", "median"),
        contas_mediana=("no_wagering_accounts", "median"), pct_madrugada_mediana=("pct_bets_midnight_6am_30d", "median"))
    perfil_tab["captura_alto_risco"] = df.groupby("perfil")["PGSI_risk_group"].sum() / y.sum()
    perfil_tab.to_csv(RES / "perfis_kmeans.csv")
    resumo["kmeans_k3"] = {"silhueta": float(silhouette_score(Xc, km.labels_)),
                            "perfis": perfil_tab.reset_index().to_dict(orient="records")}

    cent = centroides.loc[ordem].copy()
    cent.index = [nomes[i] for i in ordem]
    M = cent.values.T  # linhas = atributos, colunas = perfis
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    lim = np.abs(M).max()
    im = ax.imshow(M, cmap=DIVERGENTE, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(K_OP))
    ax.set_xticklabels([f"{i}\nn = {int(perfil_tab.loc[i, 'n'])}\nPGSI≥8: {perfil_tab.loc[i, 'prevalencia_pgsi8']*100:.1f}%".replace(".", ",")
                        for i in cent.index], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(feats_cluster)))
    ax.set_yticklabels([ROTULOS[c] for c in feats_cluster], fontsize=9)
    ax.grid(False)
    ax.tick_params(length=0)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            val = M[i, j]
            ax.text(j, i, f"{val:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=9,
                    color="#ffffff" if abs(val) > 0.65 * lim else "#0b0b0b")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Centroide (desvios-padrão)", fontsize=9)
    salvar(fig, "fig3_perfis_kmeans.png")

    # ---------------- 4. Classificação ----------------
    idx = np.arange(N)
    i_tr, i_te = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    y_tr, y_te = y[i_tr], y[i_te]
    resumo["split"] = {"treino": len(i_tr), "teste": len(i_te),
                       "alto_risco_treino": int(y_tr.sum()), "alto_risco_teste": int(y_te.sum())}
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=SEED)

    linhas, probs, limiares = [], {}, {}
    for nome_cfg, cols in CONFIGS.items():
        X = preparar(df[cols])
        X_tr, X_te = X.iloc[i_tr], X.iloc[i_te]
        for modelo in ("XGBoost", "Random Forest"):
            pipe = pipeline(modelo)
            cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=1)
            # Limiar de decisão pelo índice J de Youden, estimado SÓ no treino (predições out-of-fold)
            oof = cross_val_predict(pipe, X_tr, y_tr, method="predict_proba",
                                    cv=StratifiedKFold(10, shuffle=True, random_state=SEED))[:, 1]
            fpr_o, tpr_o, thr_o = roc_curve(y_tr, oof)
            limiar = float(thr_o[np.argmax(tpr_o - fpr_o)])
            limiares[(nome_cfg, modelo)] = limiar
            pipe.fit(X_tr, y_tr)
            prob = pipe.predict_proba(X_te)[:, 1]
            probs[(nome_cfg, modelo)] = prob
            m = metricas(y_te, prob, limiar)
            ic = ic_bootstrap_auc(y_te, prob)
            linhas.append({"Configuracao": nome_cfg, "Modelo": modelo, "N_atributos": len(cols), "Limiar_Youden": limiar,
                           "AUROC_CV_media": cv_auc.mean(), "AUROC_CV_dp": cv_auc.std(),
                           "AUROC_teste": m["AUROC"], "IC95_inf": ic[0], "IC95_sup": ic[1],
                           **{k: v for k, v in m.items() if k != "AUROC"}})
            print(f"{nome_cfg:40s} {modelo:13s} CV={cv_auc.mean():.3f}±{cv_auc.std():.3f} "
                  f"teste={m['AUROC']:.3f} [{ic[0]:.3f};{ic[1]:.3f}] AUPRC={m['AUPRC']:.3f} "
                  f"S={m['Sensibilidade']:.3f} E={m['Especificidade']:.3f} P={m['Precisao']:.3f}")
    tab = pd.DataFrame(linhas)
    tab.to_csv(RES / "metricas_classificacao.csv", index=False)
    resumo["classificacao"] = tab.to_dict(orient="records")

    # Comparações pareadas (XGBoost): ganho dos autodeclarados e efeito da janela
    comps = {}
    nomes_cfg = list(CONFIGS)
    for a, b in ((0, 2), (1, 3), (0, 1), (2, 3)):
        d, ic = dif_auc_pareada(y_te, probs[(nomes_cfg[a], "XGBoost")], probs[(nomes_cfg[b], "XGBoost")])
        comps[f"{nomes_cfg[b][:2]} - {nomes_cfg[a][:2]}"] = {"dif": float(d), "ic95": [float(ic[0]), float(ic[1])]}
    resumo["comparacoes_auc_xgb"] = comps

    # Figura - curvas ROC e PR (XGBoost)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.5))
    estilos = [(AZUL, "-"), (LARANJA, "--"), (AQUA, "-"), (AMARELO, "--")]
    for (nome_cfg, cols), (cor, ls) in zip(CONFIGS.items(), estilos):
        p = probs[(nome_cfg, "XGBoost")]
        fpr, tpr, _ = roc_curve(y_te, p)
        auc = roc_auc_score(y_te, p)
        axs[0].plot(fpr, tpr, color=cor, ls=ls, lw=2, label=f"{nome_cfg.split(':')[0]} (AUROC {auc:.3f})")
        from sklearn.metrics import precision_recall_curve
        pr, rc, _ = precision_recall_curve(y_te, p)
        ap = average_precision_score(y_te, p)
        axs[1].plot(rc, pr, color=cor, ls=ls, lw=2, label=f"{nome_cfg.split(':')[0]} (AUPRC {ap:.3f})")
    axs[0].plot([0, 1], [0, 1], color=CINZA_TXT, lw=1, ls=":")
    axs[1].axhline(y_te.mean(), color=CINZA_TXT, lw=1, ls=":")
    axs[1].text(0.02, y_te.mean() + 0.02, f"prevalência = {y_te.mean():.3f}", fontsize=8, color=CINZA_TXT)
    axs[0].set_xlabel("1 − Especificidade")
    axs[0].set_ylabel("Sensibilidade")
    axs[0].set_title("(a) Curva ROC", loc="left")
    axs[1].set_xlabel("Sensibilidade (recall)")
    axs[1].set_ylabel("Precisão")
    axs[1].set_title("(b) Curva precisão-recall", loc="left")
    for ax in axs:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right" if ax is axs[0] else "upper right")
    fig.tight_layout()
    salvar(fig, "fig4_roc_pr_xgboost.png")

    # ---------------- 5. SHAP (modelo C3, XGBoost) ----------------
    cfg = "C3: 30 dias (conta + autodeclarados)"
    cols = CONFIGS[cfg]
    X = preparar(df[cols])
    pipe = pipeline("XGBoost").fit(X.iloc[i_tr], y_tr)
    Xte_t = pipe.named_steps["padronizacao"].transform(pipe.named_steps["imputacao"].transform(X.iloc[i_te]))
    explainer = shap.TreeExplainer(pipe.named_steps["modelo"])
    sv = explainer(Xte_t)
    bruto_te = df[cols].iloc[i_te].reset_index(drop=True)
    sv.data = bruto_te.values  # exibir valores originais (não padronizados)
    sv.feature_names = [ROTULOS[c] for c in cols]
    imp = pd.Series(np.abs(sv.values).mean(0), index=cols).sort_values(ascending=False)
    imp_rel = (imp / imp.sum() * 100).round(1)
    pd.DataFrame({"mean_abs_shap": imp, "importancia_relativa_pct": imp_rel}).to_csv(RES / "importancia_shap_C3.csv")
    resumo["shap_C3_importancia_pct"] = imp_rel.to_dict()

    plt.figure()
    shap.plots.beeswarm(sv, max_display=10, show=False, color=DIVERGENTE, plot_size=(7.0, 4.4))
    plt.xlabel("Valor SHAP (impacto no log-odds de alto risco)")
    cbax = plt.gcf().axes[-1]
    cbax.set_yticks(cbax.get_yticks())
    cbax.set_yticklabels(["Baixo", "Alto"])
    salvar(plt.gcf(), "fig5_shap_beeswarm.png")
    plt.close("all")

    # Explicação individual: verdadeiro positivo com maior probabilidade
    prob_c3 = pipe.predict_proba(X.iloc[i_te])[:, 1]
    lim_c3 = limiares[(cfg, "XGBoost")]
    resumo["limiar_C3_xgb"] = lim_c3
    tp_idx = np.where((y_te == 1) & (prob_c3 >= lim_c3))[0]
    escolhido = int(tp_idx[np.argsort(prob_c3[tp_idx])[len(tp_idx) // 2]])  # caso típico (mediana dos TP)
    figura_waterfall(sv.values[escolhido], float(sv.base_values[escolhido]), bruto_te.iloc[escolhido], cols)
    contrib = pd.Series(sv.values[escolhido], index=cols).sort_values(ascending=False)
    resumo["caso_individual"] = {
        "user_id": int(df["user_id"].iloc[i_te[escolhido]]),
        "prob_alto_risco": float(prob_c3[escolhido]),
        "pgsi_real": int(df["PGSI_score"].iloc[i_te[escolhido]]),
        "base_value_logodds": float(sv.base_values[escolhido]),
        "valores": {c: (None if pd.isna(v) else float(v)) for c, v in bruto_te.iloc[escolhido].items()},
        "contribuicoes_shap": contrib.round(3).to_dict(),
    }

    # ---------------- 6. Sensibilidade ----------------
    sens_linhas = []
    for k_ef in (0.0, 0.5, 1.0):
        d = gerar_base(efeito_autodecl=k_ef)
        yy = d["PGSI_risk_group"].values
        for nome_cfg in (nomes_cfg[0], nomes_cfg[2]):
            X = preparar(d[CONFIGS[nome_cfg]])
            pp = pipeline("XGBoost").fit(X.iloc[i_tr], yy[i_tr])
            pr = pp.predict_proba(X.iloc[i_te])[:, 1]
            sens_linhas.append({"efeito_autodeclarados": k_ef, "Configuracao": nome_cfg,
                                "AUROC_teste": roc_auc_score(yy[i_te], pr),
                                "AUPRC_teste": average_precision_score(yy[i_te], pr)})
    sens = pd.DataFrame(sens_linhas)
    sens.to_csv(RES / "sensibilidade_autodeclarados.csv", index=False)
    resumo["sensibilidade"] = sens.to_dict(orient="records")

    with open(RES / "resumo.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2, default=float)
    print("\nPrevalência PGSI>=8:", round(y.mean(), 4), "| k maior silhueta:", k_sil)
    print(perfil_tab.round(3).to_string())
    print(imp_rel.to_string())
    print(sens.round(3).to_string())
    print(json.dumps(comps, indent=1))


if __name__ == "__main__":
    main()
