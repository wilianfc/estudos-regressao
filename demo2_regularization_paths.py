# =============================================================================
# DEMONSTRAÇÃO 2: Caminhos de Regularização (Regularization Paths)
# =============================================================================
# Objetivo: Mostrar como os coeficientes do Lasso caem exatamente para zero
# à medida que a penalidade (alpha) aumenta — propriedade de esparsidade.
# Comparar com o Ridge, que encolhe mas nunca zera os coeficientes.
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import lasso_path, ridge_regression
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_regression

# ── Reprodutibilidade ──────────────────────────────────────────────────────────
np.random.seed(0)

# ── 1. Dataset sintético ───────────────────────────────────────────────────────
# 10 features, mas apenas 5 são verdadeiramente informativas
X, y, coef_verdadeiro = make_regression(
    n_samples=100,
    n_features=10,
    n_informative=5,
    noise=10,
    coef=True,   # retorna os coeficientes reais para referência
    random_state=0,
)

# Padronização obrigatória antes de calcular os caminhos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
y_centered = y - y.mean()   # centralizar Y é boa prática para Lasso

# ── 2. Caminho do Lasso ────────────────────────────────────────────────────────
# lasso_path retorna: alphas testados, coeficientes para cada alpha, gaps de dualidade
alphas_lasso, coefs_lasso, _ = lasso_path(X_scaled, y_centered, eps=5e-4)

# ── 3. Caminho do Ridge (manual — ridge_regression para cada alpha) ────────────
alphas_ridge = np.logspace(-2, 5, 100)
coefs_ridge = np.array([
    ridge_regression(X_scaled, y_centered, alpha=a)
    for a in alphas_ridge
]).T   # shape (n_features, n_alphas)

# ── 4. Plotagem lado a lado ────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(
    "Caminhos de Regularização: Lasso vs Ridge\n"
    "(cada linha colorida = um coeficiente; eixo X: força da penalidade)",
    fontsize=13, fontweight="bold"
)

# ── Painel esquerdo: Lasso ─────────────────────────────────────────────────────
for i in range(coefs_lasso.shape[0]):
    ax1.plot(np.log10(alphas_lasso), coefs_lasso[i], lw=2,
             label=f"β{i+1}" + (" ★" if coef_verdadeiro[i] != 0 else ""))

ax1.axhline(0, color="black", lw=0.8, linestyle="--")
ax1.set_xlabel("log₁₀(alpha)  ← fraca   |   forte →", fontsize=11)
ax1.set_ylabel("Valor do coeficiente", fontsize=11)
ax1.set_title("LASSO — Coeficientes vão exatamente a ZERO\n(★ = variável verdadeiramente ativa)", fontsize=10)
ax1.legend(fontsize=8, ncol=2, loc="upper right")
ax1.grid(alpha=0.3)

# Anotação explicativa
ax1.annotate(
    "← coefs zeram\num a um",
    xy=(1.5, 0), xytext=(0.5, 80),
    arrowprops=dict(arrowstyle="->", color="dimgray"),
    fontsize=9, color="dimgray"
)

# ── Painel direito: Ridge ──────────────────────────────────────────────────────
for i in range(coefs_ridge.shape[0]):
    ax2.plot(np.log10(alphas_ridge), coefs_ridge[i], lw=2,
             label=f"β{i+1}" + (" ★" if coef_verdadeiro[i] != 0 else ""))

ax2.axhline(0, color="black", lw=0.8, linestyle="--")
ax2.set_xlabel("log₁₀(alpha)  ← fraca   |   forte →", fontsize=11)
ax2.set_ylabel("Valor do coeficiente", fontsize=11)
ax2.set_title("RIDGE — Coeficientes ENCOLHEM mas NUNCA chegam a zero\n(★ = variável verdadeiramente ativa)", fontsize=10)
ax2.legend(fontsize=8, ncol=2, loc="upper right")
ax2.grid(alpha=0.3)

# ── Interpretação no console ───────────────────────────────────────────────────
print("=" * 60)
print("PROPRIEDADE-CHAVE visualizada nos gráficos:")
print()
print("LASSO (L1):")
print("  • Penalidade proporcional a |β| → cria um 'canto' na solução")
print("  • Coeficientes chegam EXATAMENTE a zero → seleção de variáveis")
print("  • Com alpha grande, apenas as features mais fortes sobrevivem")
print()
print("RIDGE (L2):")
print("  • Penalidade proporcional a β² → encolhimento suave e uniforme")
print("  • Coeficientes se aproximam de zero, mas NUNCA o tocam")
print("  • Bom para multicolinearidade; ruim para esparsidade")
print("=" * 60)

plt.tight_layout()
plt.savefig("c:/Users/wilia.DESKTOP-1O14NGD/estudos-regressão/demo2_regularization_paths.png",
            dpi=150, bbox_inches="tight")
plt.show()
print("\nGráfico salvo em demo2_regularization_paths.png")
