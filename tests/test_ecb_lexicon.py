"""Tests hors ligne du lexique hawkish/dovish (negation, ponctuation, mots d'humeur)."""
import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import ecb_lexicon as L

ok = True
def check(c, msg):
    global ok
    print(("ok  - " if c else "ECHEC - ") + msg); ok &= bool(c)

def hd(t):
    h, d, _, _ = L.score_text(t); return h, d

check(hd("I am not happy with this outcome") == (0, 0), "'I am not happy' : aucun terme compte (humeur ignoree)")
check(hd("We will raise interest rates") == (1, 0), "'raise interest rates' = faucon")
check(hd("Downside risks have increased") == (0, 1), "'downside risks' = colombe")
check(hd("Monetary policy is not accommodative") == (1, 0), "negation : 'not accommodative' = faucon")
check(hd("There are no downside risks to growth") == (1, 0), "negation : 'no downside risks' = faucon")
check(hd("We do not see any upside risks to inflation") == (0, 1), "negation : 'not see any upside risks to inflation' = colombe")
check(hd("This is not the case. Downside risks remain") == (0, 1), "la ponctuation coupe la negation")
check(hd("The Governing Council will tighten policy") == (1, 0) and hd("tightening and tightened") == (2, 0), "prefixes : tighten*")
h, d, net, f = L.score_text("raise interest rates, tightening, inflationary pressures and downside risks")
check((h, d) == (3, 1) and abs(net - 0.5) < 1e-9, f"score net = (H-D)/(H+D) = {net:.2f}")
check(math.isnan(L.score_text("accommodative stance")[2]), "moins de 3 expressions -> pas de score (NaN)")
check(hd("quantitative easing and asset purchases") == (0, 2), "expressions longues sans double comptage")
print("\nTous les tests passent." if ok else "\nDES TESTS ECHOUENT.")
sys.exit(0 if ok else 1)
