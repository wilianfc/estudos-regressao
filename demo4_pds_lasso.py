# =============================================================================
# DEMONSTRAÇÃO 4: Inferência Causal com PDS-LASSO
# (Post-Double-Selection LASSO — Belloni, Chernozhukov & Hansen, 2014)
# =============================================================================
# Objetivo: Recuperar o efeito causal de um tratamento D sobre Y, mesmo quando
# há centenas de fatores de confusão (confounders), usando a dupla seleção.
#
# Algoritmo PDS-LASSO (3 passos):
#   Passo 1: LASSO(Y ~ controles) → seleciona controles relevantes para Y
#   Passo 2: LASSO(D ~ controles) → seleciona controles relevantes para D
#   Passo 3: OLS(Y ~ D + união_dos_controles_selecionados) → β_D sem viés
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings("ignore")

# ── Reprodutibilidade ──────────────────────────────────────────────────────────
np.random.seed(2024)

# ── 1. Geração do dataset simulado ────────────────────────────────────────────
n        = 500     # observações
p        = 200     # variáveis de controle (confounders)
p_ativo  = 15      # apenas 15 são verdadeiramente relevantes

# Variáveis de controle (matriz de covariadas / confounders)
W = np.random.randn(n, p)

# Coeficientes reais: somente os primeiros p_ativo são não-zero
gamma_real = np.zeros(p)   # efeito dos controles sobre D
delta_real = np.zeros(p)   # efeito dos controles sobre Y
gamma_real[:p_ativo] = np.random.uniform(0.5, 1.5, p_ativo)
delta_real[:p_ativo] = np.random.uniform(0.5, 1.5, p_ativo)

# Variável de tratamento D (correlacionada com os controles → confounding!)
# Se não controlarmos W, o efeito de D sobre Y ficará contaminado.
D = W @ gamma_real + np.random.randn(n) * 1.0

# EFEITO CAUSAL VERDADEIRO de D sobre Y = 2.5 (este é o número que queremos recuperar)
BETA_VERDADEIRO = 2.5

Y = BETA_VERDADEIRO * D + W @ delta_real + np.random.randn(n) * 1.5

print("=" * 65)
print("DESIGN DO EXPERIMENTO")
print(f"  Observações (n): {n}")
print(f"  Controles (p): {p}  (apenas {p_ativo} são ativos)")
print(f"  Efeito causal verdadeiro de D sobre Y: β = {BETA_VERDADEIRO}")
print("=" * 65)

# Padronizar os controles (OBRIGATÓRIO para LASSO)
scaler_W = StandardScaler()
W_scaled = scaler_W.fit_transform(W)

cv = KFold(n_splits=5, shuffle=True, random_state=2024)

# ── 2. Estimativa INGÊNUA: OLS sem controles ──────────────────────────────────
ols_ingenuo = LinearRegression()
ols_ingenuo.fit(D.reshape(-1, 1), Y)
beta_ingenuo = ols_ingenuo.coef_[0]

print(f"\n[OLS ingênuo, sem controles] β_D estimado = {beta_ingenuo:.4f}")
print("  → Viés de variável omitida: D está correlacionado com W,")
print("    que também afeta Y → estimativa contaminada.")

# ── 3. Estimativa LASSO DIRETO: penaliza D junto com tudo (viés de atenuação) ─
from sklearn.linear_model import LassoCV as LC
XD = np.column_stack([D, W_scaled])
lasso_direto = LC(cv=cv, max_iter=20_000, n_jobs=-1)
lasso_direto.fit(XD, Y)
beta_lasso_direto = lasso_direto.coef_[0]  # coef. de D no modelo regularizado

print(f"\n[Lasso direto, D+controles] β_D estimado = {beta_lasso_direto:.4f}")
print("  → Viés de atenuação (shrinkage): a penalidade L1 encolhe β_D")
print("    em direção a zero, mesmo que D seja variável de interesse.")

# ── 4. PDS-LASSO ───────────────────────────────────────────────────────────────

# ── Passo 1: LASSO prevendo Y com os controles (W) ────────────────────────────
print("\n── PASSO 1: LASSO(Y ~ W) ──")
lasso_y = LassoCV(cv=cv, max_iter=20_000, n_alphas=100, n_jobs=-1)
lasso_y.fit(W_scaled, Y)
coefs_passo1     = lasso_y.coef_
sel_passo1       = np.where(np.abs(coefs_passo1) > 1e-8)[0]
print(f"  alpha ótimo: {lasso_y.alpha_:.5f}")
print(f"  Controles selecionados: {len(sel_passo1)} "
      f"(verdadeiros: índices 0–{p_ativo-1})")
print(f"  Índices selecionados: {sel_passo1[:20]} ...")

# ── Passo 2: LASSO prevendo D com os controles (W) ────────────────────────────
print("\n── PASSO 2: LASSO(D ~ W) ──")
lasso_d = LassoCV(cv=cv, max_iter=20_000, n_alphas=100, n_jobs=-1)
lasso_d.fit(W_scaled, D)
coefs_passo2     = lasso_d.coef_
sel_passo2       = np.where(np.abs(coefs_passo2) > 1e-8)[0]
print(f"  alpha ótimo: {lasso_d.alpha_:.5f}")
print(f"  Controles selecionados: {len(sel_passo2)} "
      f"(verdadeiros: índices 0–{p_ativo-1})")
print(f"  Índices selecionados: {sel_passo2[:20]} ...")

# ── Passo 3: OLS com D + UNIÃO dos controles selecionados ─────────────────────
print("\n── PASSO 3: OLS(Y ~ D + união(sel_passo1, sel_passo2)) ──")
uniao = np.union1d(sel_passo1, sel_passo2)
print(f"  União: {len(uniao)} controles incluídos na regressão final")

# Montar a matriz final: coluna D + colunas dos controles selecionados
X_final = np.column_stack([D, W_scaled[:, uniao]])

ols_pds = LinearRegression()
ols_pds.fit(X_final, Y)
beta_pds = ols_pds.coef_[0]   # 1º coeficiente = β_D

print(f"\n[PDS-LASSO] β_D estimado = {beta_pds:.4f}")
print(f"  Efeito verdadeiro:       β_D = {BETA_VERDADEIRO:.4f}")
print(f"  Erro absoluto PDS:       {abs(beta_pds - BETA_VERDADEIRO):.4f}")
print(f"  Erro absoluto ingênuo:   {abs(beta_ingenuo - BETA_VERDADEIRO):.4f}")
print(f"  Erro absoluto Lasso dir: {abs(beta_lasso_direto - BETA_VERDADEIRO):.4f}")

# ── 5. Gráfico de comparação ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
fig.suptitle(
    "PDS-LASSO: Comparação de Estimativas do Efeito Causal de D → Y\n"
    f"(valor verdadeiro β = {BETA_VERDADEIRO})",
    fontsize=12, fontweight="bold"
)

estimativas = {
    "OLS sem\ncontroles\n(ingênuo)":        beta_ingenuo,
    "Lasso direto\n(D + controles)\n[viés de atenuação]": beta_lasso_direto,
    "PDS-LASSO\n(3 passos)\n[sem viés]":   beta_pds,
}
cores = ["crimson", "darkorange", "forestgreen"]
labels = list(estimativas.keys())
valores = list(estimativas.values())

bars = ax.barh(labels, valores, color=cores, height=0.5, edgecolor="white")
ax.axvline(BETA_VERDADEIRO, color="navy", lw=2.5, linestyle="--",
           label=f"Valor verdadeiro β = {BETA_VERDADEIRO}")

# Anotações com os valores
for bar, val in zip(bars, valores):
    ax.text(val + 0.03, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=11, fontweight="bold")

ax.set_xlabel("Estimativa de β_D", fontsize=11)
ax.legend(fontsize=10)
ax.grid(axis="x", alpha=0.3)
ax.set_xlim(0, max(valores) * 1.25)

# ── 6. Diagrama textual do algoritmo ──────────────────────────────────────────
print("\n" + "=" * 65)
print("FLUXOGRAMA DO ALGORITMO PDS-LASSO:")
print()
print("  Controles (W)")
print("       │")
print("  ┌────┴────────────────────────┐")
print("  │                             │")
print("  ▼                             ▼")
print("LASSO(Y~W)                LASSO(D~W)")
print("Seleciona Ŵ_Y              Seleciona Ŵ_D")
print("  │                             │")
print("  └────────────┬────────────────┘")
print("               │  União: Ŵ_Y ∪ Ŵ_D")
print("               ▼")
print("       OLS(Y ~ D + Ŵ_Y ∪ Ŵ_D)")
print("               │")
print("               ▼")
print("         β_D sem viés ✓")
print()
print("POR QUE FUNCIONA?")
print("  Passo 1 garante que confounders que afetam Y estão controlados.")
print("  Passo 2 garante que confounders que afetam D estão controlados.")
print("  Passo 3 usa OLS (sem penalidade) → β_D não sofre atenuação!")
print("=" * 65)

plt.tight_layout()
plt.savefig("c:/Users/wilia.DESKTOP-1O14NGD/estudos-regressão/demo4_pds_lasso.png",
            dpi=150, bbox_inches="tight")
plt.show()
print("\nGráfico salvo em demo4_pds_lasso.png")
