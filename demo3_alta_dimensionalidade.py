# =============================================================================
# DEMONSTRAÇÃO 3: Maldição da Dimensionalidade e Seleção de Variáveis (p >> n)
# =============================================================================
# Objetivo: Simular um cenário genômico (p=2000 genes, n=100 pacientes) e mostrar:
#   • LassoCV: busca automática do melhor alpha via validação cruzada
#   • ElasticNet + GridSearchCV: seleção com busca em grade de hiperparâmetros
#   • "Efeito de Agrupamento": Lasso escolhe 1 variável do grupo correlacionado,
#     Elastic Net mantém o grupo inteiro.
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LassoCV, ElasticNet
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler

# ── Reprodutibilidade ──────────────────────────────────────────────────────────
np.random.seed(7)

# ── 1. Geração do dataset sintético estilo genômico ───────────────────────────
n_samples  = 100      # pacientes
n_features = 2000     # genes (p >> n)
n_true     = 10       # genes verdadeiramente associados ao desfecho
n_group    = 5        # tamanho do grupo de genes fortemente correlacionados

# 1a. Coeficientes reais (esparsos)
beta_real = np.zeros(n_features)
beta_real[:n_true] = np.random.uniform(2, 5, size=n_true)   # sinais fortes

# 1b. Matriz X com genes independentes
X = np.random.randn(n_samples, n_features)

# 1c. Criar grupo de genes correlacionados (genes índices 0..n_group-1)
#     Todos derivados de um fator latente comum + ruído pequeno
fator_latente = np.random.randn(n_samples)
for j in range(n_group):
    X[:, j] = fator_latente + 0.2 * np.random.randn(n_samples)

# 1d. Variável resposta
y = X @ beta_real + np.random.randn(n_samples) * 2.0

# Padronização obrigatória
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("=" * 60)
print(f"Dataset: {n_samples} amostras × {n_features} features")
print(f"Features verdadeiramente ativas: índices 0–{n_true-1}")
print(f"Grupo correlacionado: índices 0–{n_group-1}")
print("=" * 60)

# ── 2. LassoCV — seleção automática de alpha ───────────────────────────────────
cv_strategy = KFold(n_splits=5, shuffle=True, random_state=7)

lasso_cv = LassoCV(
    cv=cv_strategy,
    max_iter=10_000,
    n_alphas=100,
    random_state=7,
    n_jobs=-1,          # usa todos os núcleos disponíveis
)
lasso_cv.fit(X_scaled, y)

alpha_lasso_otimo = lasso_cv.alpha_
coefs_lasso       = lasso_cv.coef_
selecionadas_lasso = np.where(np.abs(coefs_lasso) > 1e-6)[0]

print(f"\n[LassoCV] Melhor alpha = {alpha_lasso_otimo:.5f}")
print(f"[LassoCV] Features selecionadas: {len(selecionadas_lasso)}")
print(f"[LassoCV] Índices selecionados (primeiros 20): {selecionadas_lasso[:20]}")
print(f"[LassoCV] Do grupo correlacionado (0-{n_group-1}): "
      f"{[i for i in selecionadas_lasso if i < n_group]}")

# ── 3. ElasticNet + GridSearchCV ───────────────────────────────────────────────
param_grid = {
    "alpha":    [0.001, 0.01, 0.05, 0.1, 0.5, 1.0],
    "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],   # 0=Ridge puro, 1=Lasso puro
}

enet = ElasticNet(max_iter=10_000)
grid_search = GridSearchCV(
    estimator=enet,
    param_grid=param_grid,
    cv=cv_strategy,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
)
grid_search.fit(X_scaled, y)

melhores_params    = grid_search.best_params_
coefs_enet         = grid_search.best_estimator_.coef_
selecionadas_enet  = np.where(np.abs(coefs_enet) > 1e-6)[0]

print(f"\n[ElasticNet+GridSearchCV] Melhores parâmetros: {melhores_params}")
print(f"[ElasticNet] Features selecionadas: {len(selecionadas_enet)}")
print(f"[ElasticNet] Índices selecionados (primeiros 20): {selecionadas_enet[:20]}")
print(f"[ElasticNet] Do grupo correlacionado (0-{n_group-1}): "
      f"{[i for i in selecionadas_enet if i < n_group]}")

# ── 4. Visualização: Efeito de Agrupamento ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(
    "Efeito de Agrupamento — Lasso vs Elastic Net\n"
    f"(grupo correlacionado: genes 0–{n_group-1}; "
    f"genes ativos: 0–{n_true-1})",
    fontsize=12, fontweight="bold"
)

# Mostrar apenas os primeiros 30 genes para legibilidade
N_VIS = 30
indices_vis = np.arange(N_VIS)
cores_vis = [
    "crimson"  if i < n_group else   # grupo correlacionado
    "royalblue" if i < n_true else   # outros ativos
    "lightgray"                       # ruído
    for i in indices_vis
]

for ax, coefs, titulo in [
    (axes[0], coefs_lasso[:N_VIS],
     f"LASSO (alpha={alpha_lasso_otimo:.4f})\n"
     "→ Escolhe apenas 1 variável do grupo"),
    (axes[1], coefs_enet[:N_VIS],
     f"ELASTIC NET (alpha={melhores_params['alpha']}, "
     f"l1_ratio={melhores_params['l1_ratio']})\n"
     "→ Mantém o grupo inteiro (grouping effect)"),
]:
    bars = ax.bar(indices_vis, coefs, color=cores_vis, edgecolor="white", width=0.8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Índice do gene (feature)", fontsize=10)
    ax.set_ylabel("Coeficiente estimado", fontsize=10)
    ax.set_title(titulo, fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Legenda manual
    from matplotlib.patches import Patch
    legenda = [
        Patch(color="crimson",    label=f"Grupo correlacionado (0–{n_group-1})"),
        Patch(color="royalblue",  label=f"Outros ativos ({n_group}–{n_true-1})"),
        Patch(color="lightgray",  label="Ruído (coef. real = 0)"),
    ]
    ax.legend(handles=legenda, fontsize=8, loc="upper right")

# ── 5. Resumo ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("CONCLUSÃO — EFEITO DE AGRUPAMENTO:")
print()
print("  LASSO:")
print(f"    • Genes do grupo (0-{n_group-1}) selecionados: "
      f"{[i for i in selecionadas_lasso if i < n_group]}")
print("    • Quando há correlação forte, Lasso escolhe arbitrariamente")
print("      apenas 1 representante do grupo e zera os demais.")
print()
print("  ELASTIC NET:")
print(f"    • Genes do grupo (0-{n_group-1}) selecionados: "
      f"{[i for i in selecionadas_enet if i < n_group]}")
print("    • O termo L2 'une' as variáveis correlacionadas,")
print("      selecionando o grupo inteiro — muito mais útil em genômica!")
print("=" * 60)

plt.tight_layout()
plt.savefig("c:/Users/wilia.DESKTOP-1O14NGD/estudos-regressão/demo3_alta_dimensionalidade.png",
            dpi=150, bbox_inches="tight")
plt.show()
print("\nGráfico salvo em demo3_alta_dimensionalidade.png")
