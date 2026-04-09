# -*- coding: utf-8 -*-
"""
Executa as 4 demonstracoes em sequencia.
Use este arquivo para rodar tudo de uma vez:
    python rodar_tudo.py
"""
import subprocess
import sys
import os

scripts = [
    "demo1_overfitting_seno.py",
    "demo2_regularization_paths.py",
    "demo3_alta_dimensionalidade.py",
    "demo4_pds_lasso.py",
]

env = os.environ.copy()
env["PYTHONUTF8"]  = "1"
env["MPLBACKEND"]  = "Agg"   # gera PNG sem abrir janelas; remova para ver os graficos

base = os.path.dirname(os.path.abspath(__file__))

for script in scripts:
    print(f"\n{'='*60}")
    print(f"  Rodando: {script}")
    print(f"{'='*60}\n")
    result = subprocess.run(
        [sys.executable, os.path.join(base, script)],
        env=env,
    )
    if result.returncode != 0:
        print(f"ERRO em {script} — abortando.")
        sys.exit(1)

print("\nTodas as demonstracoes concluidas. PNGs salvos na pasta.")
