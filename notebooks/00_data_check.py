# %% [markdown]
# # 00 - Vérification de l'infrastructure de données
# Dans Positron, chaque `# %%` est une cellule (Run Cell). Lancer depuis la racine du projet.

# %%
import subprocess, sys
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "pipeline").exists() else Path.cwd().parent
print("Racine du projet :", ROOT)

# %% [markdown]
# ## 1) Tout lancer : tests, vérification des sources, rendements, macro, stress
# Le journal est écrit dans `logs/` : c'est lui qu'il faut m'envoyer.

# %%
subprocess.run([sys.executable, str(ROOT / "pipeline" / "run_checks.py")], cwd=ROOT, check=False)

# %% [markdown]
# ## 2) Coup d'oeil aux données produites

# %%
import pandas as pd
P = ROOT / "data" / "processed"
y = pd.read_csv(P / "yields_monthly.csv", index_col=0, parse_dates=True)
m = pd.read_csv(P / "macro_monthly.csv", index_col=0, parse_dates=True)
s = pd.read_csv(P / "stress_monthly.csv", index_col=0, parse_dates=True)
print(y.tail(3).round(2)); print(m.filter(like="d_").tail(2).round(2).T); print(s.tail(3).round(3))

# %%
y[["s_FR", "s_IT", "s_ES"]].plot(title="Spreads 10 ans vs Bund (bp)", figsize=(10, 4))
s[["stress_exsov_corr", "stress_full_corr"]].plot(title="Indice de stress (mensuel)", figsize=(10, 3))
