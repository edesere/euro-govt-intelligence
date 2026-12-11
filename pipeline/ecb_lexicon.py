"""Lexique hawkish / dovish pour les discours de la BCE (fonctions pures, sans reseau).

Principe : on ne compte PAS des mots d'humeur ('happy', 'good') mais des EXPRESSIONS de politique monetaire
('raise interest rates', 'downside risks'). Une negation dans les 3 mots qui precedent inverse le signe
('not accommodative' -> faucon ; 'no downside risks' -> moins colombe, donc faucon).
La ponctuation (. , ; : ? !) coupe la fenetre de negation.
Score d'un texte = (H - D) / (H + D) dans [-1, +1] : +1 = tout faucon (resserrement), -1 = tout colombe (soutien).
Un token finissant par '*' est un prefixe (tighten* = tighten, tightening, tightened...)."""
from __future__ import annotations

import re

HAWKISH = [
    "raise interest rates", "raising interest rates", "increase interest rates", "increasing interest rates",
    "increase in interest rates", "increases in interest rates", "rate hike*", "hike* in rates", "further increase*",
    "tighten*", "tighter monetary policy", "restrictive", "upside risk* to inflation", "upside risk* to price stability",
    "upside risk* to the inflation outlook", "inflationary pressure*", "price pressure*", "wage pressure*",
    "second-round effect*", "de-anchor*", "quantitative tightening", "reduce* the balance sheet", "balance sheet reduction",
    "normalis*", "normaliz*", "phas* out", "reduce* asset purchases", "taper*", "overheat*", "persistent inflation",
    "elevated inflation", "high inflation", "inflation remain* too high", "bring* inflation back", "strong vigilance",
    "vigilan*", "firmly committed", "sufficiently restrictive", "hawkish", "price stability is at risk",
]
DOVISH = [
    "accommodative", "accommodation", "easing", "monetary easing", "ease monetary", "lower interest rates",
    "lowering interest rates", "cut* interest rates", "cut* in interest rates", "rate cut*", "reduce* interest rates",
    "negative interest rate*", "asset purchase*", "quantitative easing", "stimulus", "support the economy",
    "support economic activity", "support growth", "downside risk*", "weak growth", "weak demand", "weak economic",
    "subdued inflation", "low inflation", "inflation below", "deflation*", "disinflation*", "undershoot*", "sluggish",
    "slowdown", "recession", "fragmentation", "impaired transmission", "monetary policy transmission",
    "liquidity provision", "forward guidance", "extended period", "whatever it takes", "unconventional",
    "additional measure*", "further easing", "lower for longer", "slack", "headwind*", "dovish", "weak recovery",
    "fragile recovery", "financial stability risk*",
]
NEGATORS = {"not", "no", "never", "without", "hardly", "barely", "unlikely", "cannot", "neither", "nor", "nothing",
            "n't", "don't", "doesn't", "didn't", "won't", "isn't", "aren't", "wasn't", "weren't", "can't", "couldn't",
            "wouldn't", "shouldn't", "hasn't", "haven't", "hadn't"}
BREAKS = {".", ",", ";", ":", "?", "!", "(", ")", "—", "–"}
WINDOW = 3

_TOKEN = re.compile(r"[a-z]+(?:[-'][a-z]+)*|[.,;:?!()—–]")


def tokenize(text: str):
    return _TOKEN.findall(str(text).lower().replace("’", "'"))


def _compile(phrases):
    return [tuple(p.split()) for p in phrases]


H_PAT, D_PAT = _compile(HAWKISH), _compile(DOVISH)
ALL = [(p, +1) for p in H_PAT] + [(p, -1) for p in D_PAT]
ALL.sort(key=lambda x: -len(x[0]))          # expressions les plus longues d'abord


def _match_at(tokens, i, pat):
    if i + len(pat) > len(tokens):
        return False
    for k, w in enumerate(pat):
        tk = tokens[i + k]
        if w.endswith("*"):
            if not tk.startswith(w[:-1]):
                return False
        elif tk != w:
            return False
    return True


def score_text(text: str):
    """Retourne (n_faucon, n_colombe, net, termes) ; net = NaN si moins de 3 expressions trouvees."""
    tk = tokenize(text)
    h = d = 0
    found = []
    i = 0
    while i < len(tk):
        hit = None
        for pat, sign in ALL:
            if _match_at(tk, i, pat):
                hit = (pat, sign)
                break
        if hit is None:
            i += 1
            continue
        pat, sign = hit
        # negation dans les WINDOW tokens precedents, sans coupure de ponctuation
        neg = False
        for j in range(i - 1, max(-1, i - 1 - WINDOW), -1):
            if tk[j] in BREAKS:
                break
            if tk[j] in NEGATORS:
                neg = True
                break
        eff = -sign if neg else sign
        if eff > 0:
            h += 1
        else:
            d += 1
        found.append((" ".join(tk[i:i + len(pat)]), eff, neg))
        i += len(pat)
    tot = h + d
    net = (h - d) / tot if tot >= 3 else float("nan")
    return h, d, net, found
