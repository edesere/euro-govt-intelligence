"""Regles de DIRECTION pour le ton de la BCE (fonctions pures, sans reseau).

Le lexique d'expressions (ecb_lexicon.py) rate beaucoup de phrases ordinaires : "inflation has risen", "growth is slowing".
Ici, on repere un SUJET economique (inflation, prix, salaires / croissance, activite, demande, emploi) et un mot de DIRECTION
tout proche (<= 4 mots apres, <= 3 mots avant, sans ponctuation entre les deux) :
  inflation / prix / salaires  + hausse  -> faucon     ;  + baisse -> colombe
  croissance / activite / demande + hausse -> faucon   ;  + baisse -> colombe   (economie forte = moins de soutien necessaire)
Une negation juste avant le mot de direction inverse le sens ("inflation is not rising").
Les endroits deja comptes par le lexique d'expressions ne sont pas recomptes.

Aussi : pertinence du sujet (part du discours qui parle de politique monetaire) et detection de la langue (anglais).
"""
from __future__ import annotations

import re

try:
    import ecb_lexicon as lex
except ImportError:
    from pipeline import ecb_lexicon as lex

TOPIC_INFL = ("inflation", "prices", "price", "wages", "wage", "inflationary")
TOPIC_ACT = ("growth", "activity", "demand", "employment", "economy", "recovery", "output")
UP = ("rise", "rises", "rising", "rose", "risen", "increase", "increases", "increasing", "increased", "higher", "elevated",
      "high", "accelerate", "accelerates", "accelerating", "accelerated", "surge", "surged", "surging", "strong", "stronger",
      "strengthen", "strengthening", "strengthened", "robust", "resilient", "persistent", "persists", "picked", "buoyant")
DOWN = ("fall", "falls", "falling", "fell", "fallen", "decline", "declines", "declining", "declined", "decrease",
        "decreasing", "decreased", "lower", "low", "subdued", "weak", "weaker", "weakening", "weakened", "moderate",
        "moderates", "moderating", "moderated", "ease", "eases", "easing", "eased", "slow", "slows", "slowing", "slowed",
        "slowdown", "soften", "softening", "softened", "muted", "sluggish", "contract", "contracting", "contracted")
BEFORE, AFTER = 3, 4

MP_KEYWORDS = re.compile(r"\b(?:monetary policy|interest rates?|inflation|price stability|governing council|key ecb interest|"
                         r"asset purchases?|policy rates?|financing conditions|monetary stance|deposit facility)\b")
_EN_STOP = {"the", "of", "and", "to", "in", "a", "is", "that", "for", "are", "on", "as", "with", "by", "be", "this", "it"}


def is_english(text: str, thr: float = 0.12) -> bool:
    tk = str(text).lower().split()[:600]
    return bool(tk) and sum(t in _EN_STOP for t in tk) / len(tk) >= thr


def mp_density(text: str) -> float:
    """Occurrences de vocabulaire de politique monetaire pour 1000 mots (mesure la pertinence du discours)."""
    t = str(text).lower()
    return len(MP_KEYWORDS.findall(t)) / max(len(t.split()), 1) * 1000


def _lexicon_spans(tk):
    """Positions (debut, fin) des expressions du lexique, pour ne pas les recompter."""
    spans, i = [], 0
    while i < len(tk):
        hit = None
        for pat, _s in lex.ALL:
            if lex._match_at(tk, i, pat):
                hit = pat
                break
        if hit is None:
            i += 1
        else:
            spans.append((i, i + len(hit)))
            i += len(hit)
    return spans


def score_direction(text: str):
    """Retourne (n_faucon, n_colombe) issus des regles sujet + direction."""
    tk = lex.tokenize(text)
    spans = _lexicon_spans(tk)
    covered = set()
    for a, b in spans:
        covered.update(range(a, b))
    h = d = 0
    n = len(tk)
    for i, w in enumerate(tk):
        if w in TOPIC_INFL:
            pass
        elif w in TOPIC_ACT:
            pass
        else:
            continue
        if i in covered:
            continue
        lo, hi = max(0, i - BEFORE), min(n, i + AFTER + 1)
        best = None
        for j in range(lo, hi):
            if j == i or j in covered:
                continue
            # pas de ponctuation entre le sujet et la direction
            seg = tk[min(i, j) + 1:max(i, j)]
            if any(x in lex.BREAKS for x in seg):
                continue
            if tk[j] in UP or tk[j] in DOWN:
                dist = abs(j - i)
                if best is None or dist < best[0]:
                    best = (dist, j, +1 if tk[j] in UP else -1)
        if best is None:
            continue
        _, j, sign = best
        neg = any(tk[k] in lex.NEGATORS for k in range(max(0, j - 3), j) if not any(x in lex.BREAKS for x in tk[k + 1:j]))
        eff = -sign if neg else sign
        if eff > 0:
            h += 1
        else:
            d += 1
    return h, d
