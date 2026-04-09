# -*- coding: utf-8 -*-
# =============================================================================
# DEMONSTRACAO 1: Curva Seno - Overfitting e o Dilema Vies-Variancia
# =============================================================================
# Objetivo: Mostrar visualmente como a regularizacao suaviza modelos overfittados
# gerados por regressao polinomial de grau elevado.
# =============================================================================

# %% Imports
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Pipeline é uma classe do scikit-learn que encadeia etapas de pré-processamento
# e modelagem em um único objeto. Em vez de chamar cada passo manualmente
# (transformar, depois ajustar, depois prever), o Pipeline faz tudo isso de
# forma automática e segura — especialmente importante na validação cruzada,
# onde cada fold deve aplicar o scaler separadamente para evitar data leakage.
from sklearn.pipeline import Pipeline

# %% 1. Geração dos dados
# Fixar a semente garante que os números aleatórios sejam os mesmos em toda
# execução, tornando os resultados reproduzíveis.
np.random.seed(42)

# Ângulos entre 60° e 300°: 30 pontos igualmente espaçados
angulos_graus = np.linspace(60, 300, 30)

# reshape(-1, 1) transforma o array de shape (30,) em (30, 1).
# O scikit-learn exige que X seja 2D: linhas = amostras, colunas = features.
X_raw = angulos_graus.reshape(-1, 1)

# y = seno verdadeiro + ruído gaussiano (média 0, desvio 0.15)
# Isso simula dados reais com medições imperfeitas.
y = np.sin(np.radians(angulos_graus)) + np.random.normal(0, 0.15, size=30)

# Grade densa de 300 pontos só para plotar curvas suaves (não é usado no treino)
X_plot = np.linspace(60, 300, 300).reshape(-1, 1)
y_true = np.sin(np.radians(X_plot.ravel()))   # curva real, sem ruído

print("Dados gerados:")
print(f"  X_raw shape : {X_raw.shape}  (30 amostras, 1 feature)")
print(f"  y shape     : {y.shape}")
print(f"  X_plot shape: {X_plot.shape}  (grade para plotagem)")

# %% 2. Configuração dos modelos via Pipeline
GRAU = 12   # grau polinomial elevado → risco alto de overfitting

# O que é um Pipeline?
# -----------------------------------------------------------------
# Pipeline([("nome_passo1", objeto1), ("nome_passo2", objeto2), ...])
#
# Cada tupla tem:
#   • uma string com o nome do passo (você escolhe; serve para acessá-lo depois)
#   • o objeto transformador ou modelo que será aplicado naquele passo
#
# Ao chamar pipe.fit(X, y), o Pipeline executa internamente:
#   1. objeto1.fit_transform(X)        → resultado vira o novo X
#   2. objeto2.fit_transform(novo_X)   → resultado vira o novo X de novo
#   3. ...
#   4. último objeto.fit(X_transformado, y)  → ajusta o modelo final
#
# Ao chamar pipe.predict(X), ele aplica todos os transform() em sequência
# antes de chamar predict() no modelo final. Tudo automaticamente.
# -----------------------------------------------------------------
#
# Neste caso, cada pipeline tem 3 passos:
#   "poly"   → PolynomialFeatures: cria x, x², x³, ..., x^GRAU a partir do x original
#   "scaler" → StandardScaler: padroniza cada coluna para média 0 e desvio 1
#   "model"  → o modelo de regressão em si
#
# Por que StandardScaler é OBRIGATÓRIO antes de Ridge/Lasso/Elastic Net?
# Ridge, Lasso e Elastic Net aplicam penalidades sobre os COEFICIENTES.
# Se as features tiverem escalas diferentes (x varia de 60 a 300, x^12 varia
# de bilhões a trilhões), os coeficientes terão magnitudes muito distintas e
# a penalidade vai afetar cada um de forma desproporcional — distorcendo o
# resultado. Após o StandardScaler, todas as features ficam na mesma escala
# e a penalidade é aplicada de forma justa e uniforme.

modelos = {
    "OLS (sem regularização)": Pipeline([
        ("poly",   PolynomialFeatures(degree=GRAU, include_bias=False)),
        # include_bias=False: não cria a coluna de 1s (o modelo já tem intercepto)
        ("scaler", StandardScaler()),
        ("model",  LinearRegression()),
        # LinearRegression: Mínimos Quadrados Ordinários (MQO), sem penalidade
    ]),

    "Ridge (L2)": Pipeline([
        ("poly",   PolynomialFeatures(degree=GRAU, include_bias=False)),
        ("scaler", StandardScaler()),
        ("model",  Ridge(alpha=1.0)),
        # alpha: força da penalidade. alpha=0 → igual ao OLS.
        # Penalidade L2: soma dos quadrados dos coeficientes.
        # Efeito: encolhe todos os coeficientes, mas nunca os zera.
    ]),

    "Lasso (L1)": Pipeline([
        ("poly",   PolynomialFeatures(degree=GRAU, include_bias=False)),
        ("scaler", StandardScaler()),
        ("model",  Lasso(alpha=0.01, max_iter=10_000)),
        # Penalidade L1: soma dos valores absolutos dos coeficientes.
        # Efeito: zera coeficientes menos importantes → seleção de variáveis.
        # max_iter: número máximo de iterações do algoritmo de otimização
        # (aumentar se aparecer aviso de convergência).
    ]),

    "Elastic Net (L1+L2)": Pipeline([
        ("poly",   PolynomialFeatures(degree=GRAU, include_bias=False)),
        ("scaler", StandardScaler()),
        ("model",  ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10_000)),
        # l1_ratio: quanto da penalidade é L1 vs L2.
        #   l1_ratio=1 → igual ao Lasso
        #   l1_ratio=0 → igual ao Ridge
        #   l1_ratio=0.5 → metade de cada (usado aqui)
    ]),
}

cores = {
    "OLS (sem regularização)": "crimson",
    "Ridge (L2)":              "royalblue",
    "Lasso (L1)":              "darkorange",
    "Elastic Net (L1+L2)":    "forestgreen",
}

print(f"Pipelines configurados com polinômio de grau {GRAU}.")
print(f"Modelos definidos: {list(modelos.keys())}")

# %% 3. Ajuste dos modelos e inspeção dos coeficientes
fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey=True)
fig.suptitle(
    f"Overfitting vs. Regularização — Polinômio de Grau {GRAU}\n"
    "(dados: seno com ruído gaussiano, 30 amostras)",
    fontsize=13, fontweight="bold"
)
# ravel() transforma a grade 2×2 de eixos em uma lista plana [ax0, ax1, ax2, ax3]
# para poder iterar com um único loop
axes = axes.ravel()

print("=" * 65)
print(f"{'MODELO':<28} {'No. coef. != 0':>14} {'Maior |coef|':>14}")
print("=" * 65)

for ax, (nome, pipe) in zip(axes, modelos.items()):

    # pipe.fit(X_raw, y) executa a cadeia completa:
    #   1. poly.fit_transform(X_raw)       → cria as colunas x, x², ..., x^12
    #   2. scaler.fit_transform(resultado) → padroniza as colunas
    #   3. model.fit(resultado, y)         → ajusta os coeficientes
    pipe.fit(X_raw, y)

    # pipe.named_steps["model"] acessa o objeto do passo pelo nome que demos.
    # Aqui recuperamos os coeficientes do modelo já ajustado.
    coefs = pipe.named_steps["model"].coef_

    nao_zero = np.sum(np.abs(coefs) > 1e-6)   # conta coeficientes não-nulos
    maior    = np.max(np.abs(coefs))
    print(f"{nome:<28} {nao_zero:>14} {maior:>14.2f}")

    # pipe.predict(X_plot) aplica os transforms (poly → scaler) e depois prediz.
    # Nunca chama fit de novo — usa os parâmetros aprendidos no treino.
    y_pred_plot = pipe.predict(X_plot)

    ax.plot(X_plot, y_true, "k--", lw=1.5, label="Seno verdadeiro", alpha=0.6)
    ax.scatter(X_raw, y, color="gray", s=25, zorder=5, label="Amostras (com ruído)")
    ax.plot(X_plot, y_pred_plot, color=cores[nome], lw=2.5, label=nome)

    ax.set_ylim(-2.5, 2.5)
    ax.set_title(nome, fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel("Ângulo (graus)")
    ax.set_ylabel("Seno(ângulo)")
    ax.grid(alpha=0.3)

print("=" * 65)
print("\nInterpretação:")
print("  • OLS: coeficientes enormes → curva oscila violentamente (overfitting)")
print("  • Ridge: coeficientes ENCOLHIDOS, mas NENHUM vai a zero")
print("  • Lasso: muitos coeficientes EXATAMENTE zero (esparsidade)")
print("  • Elastic Net: combinação — esparsidade + estabilidade numérica")

# %% 4. Exibição e salvamento do gráfico
plt.tight_layout()
plt.savefig("c:/Users/wilia.DESKTOP-1O14NGD/estudos-regressão/demo1_overfitting_seno.png",
            dpi=150, bbox_inches="tight")
plt.show()
print("\nGráfico salvo em demo1_overfitting_seno.png")
