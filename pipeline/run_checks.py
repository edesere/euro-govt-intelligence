"""
Lanceur unique : exécute les tests hors ligne, la vérification des sources, puis les trois étapes du pipeline,
et écrit TOUT l'affichage dans logs/run_AAAAMMJJ_HHMM.log.

Usage (depuis la racine du projet) :  python pipeline/run_checks.py
Ensuite : colle-moi le contenu du fichier .log (ou envoie-le en pièce jointe).
Chaque étape tourne même si une précédente échoue : un ECHEC est une information, pas une panne du projet.
"""
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)
log_path = LOG_DIR / f"run_{datetime.now():%Y%m%d_%H%M}.log"

STEPS = [
    ("tests rendements (hors ligne)", ["tests/test_yields.py"]),
    ("tests macro et stress (hors ligne)", ["tests/test_macro_stress.py"]),
    ("verification de toutes les sources", ["pipeline/verify_all.py"]),
    ("etape 1 : rendements et spreads", ["pipeline/fetch_yields.py"]),
    ("etape 2 : macro avec decalages de publication", ["pipeline/fetch_macro.py"]),
    ("etape 3 : indice de stress", ["pipeline/fetch_stress.py"]),
    ("tests lexique BCE (hors ligne)", ["tests/test_ecb_lexicon.py"]),
    ("etape 3b : indice hawkish/dovish des discours BCE", ["pipeline/fetch_speeches.py"]),
    ("tests politique (hors ligne)", ["tests/test_politics.py"]),
    ("etape 3c : incertitude politique par pays (EPU)", ["pipeline/fetch_politics.py"]),
    ("tests modeles (hors ligne)", ["tests/test_models.py"]),
    ("etape 4 : modeles walk-forward", ["models/walkforward.py"]),
    ("etape 5 : SHAP et coefficients", ["models/explain.py"]),
    ("etape 6 : tests BCE (variable du modele / residu)", ["models/ecb_test.py"]),
    ("etape 7 : politique (EPU, elections)", ["models/politics_test.py"]),
    ("tests variantes de l'indice BCE (hors ligne)", ["tests/test_ecb_variants.py"]),
    ("etape 8 : variantes de l'indice BCE, tour 2 (direction, sujet, orateur) + etude d'evenements", ["models/ecb_variants_test.py", "--round2"], 2700),
]

env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
results = []
with open(log_path, "w", encoding="utf-8") as log:
    def out(text=""):
        print(text)
        log.write(text + "\n")
        log.flush()

    out(f"Execution du {datetime.now():%d/%m/%Y %H:%M} - python {sys.version.split()[0]}")
    for title, args, *opt in STEPS:
        out("\n" + "=" * 78 + f"\n{title.upper()}   ({' '.join(args)})\n" + "=" * 78)
        try:
            p = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=(opt[0] if opt else 900))
            out(p.stdout.rstrip())
            if p.stderr.strip():
                out("--- erreurs ---\n" + p.stderr.rstrip())
            results.append((title, p.returncode))
        except subprocess.TimeoutExpired:
            out(f"ARRET : plus de {(opt[0] if opt else 900) // 60} minutes.")
            results.append((title, "timeout"))
    out("\n" + "=" * 78 + "\nRESUME\n" + "=" * 78)
    for title, rc in results:
        out(f"  [{'OK' if rc == 0 else 'ECHEC'}] {title}  (code {rc})")
    out(f"\nJournal : {log_path}")

(LOG_DIR / "last_run.log").write_text(log_path.read_text(encoding="utf-8"), encoding="utf-8")
