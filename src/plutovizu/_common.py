"""Fonctions et constantes partagées par Chart et ses mixins (usage interne)."""
from typing import Any, Dict, List, Tuple

import matplotlib
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd


FIGSIZE = (16 / 2.54, 10 / 2.54)  # taille par défaut : 16 × 10 cm (en pouces)


def cm(width: float, height: float) -> Tuple[float, float]:
    """Taille en centimètres → pouces, pour figsize : Chart(df, figsize=cm(20, 12))."""
    return width / 2.54, height / 2.54


class _TranslatedFormatter(matplotlib.ticker.Formatter):
    """Graduations traduites : le formateur d'origine, puis la traduction (Chart.translate)."""

    def __init__(self, inner, tr):
        self.inner, self.tr = inner, tr

    def __call__(self, x, pos=None):
        return self.tr(self.inner(x, pos))

    def set_locs(self, locs):
        self.inner.set_locs(locs)

    def get_offset(self):
        return self.inner.get_offset()


def _opts(**kwargs) -> Dict[str, Any]:
    """Garde seulement les options fournies : les autres suivent le thème actif (rcParams)."""
    return {k: v for k, v in kwargs.items() if v is not None}


def _tukey_letters(samples: List[pd.Series], alpha: float = 0.05) -> List[str]:
    """Lettres de comparaison d'un test de Tukey HSD (compact letter display).

    Algorithme « insérer puis absorber » (Piepho, 2004) : deux groupes partagent une
    lettre s'ils ne diffèrent pas significativement. 'a' = plus forte moyenne.
    """
    from scipy.stats import tukey_hsd
    n = len(samples)
    if n < 2:
        return ['a'] * n
    if any(len(s) < 2 for s in samples):
        raise ValueError("Le test de Tukey demande au moins 2 observations par groupe")
    p = tukey_hsd(*samples).pvalue
    cols = [set(range(n))]
    for i in range(n):
        for j in range(i + 1, n):
            if p[i, j] >= alpha:
                continue
            split = []
            for col in cols:  # insérer : on sépare i et j dans chaque colonne qui les réunit
                split += [col - {i}, col - {j}] if {i, j} <= col else [col]
            cols = []
            for col in split:  # absorber : on retire les colonnes incluses dans une autre
                if not any(col <= kept for kept in cols):
                    cols = [kept for kept in cols if not kept < col] + [col]
    rank = {g: r for r, g in enumerate(np.argsort([-np.mean(s) for s in samples]))}
    cols.sort(key=lambda col: sorted(rank[g] for g in col))
    letters = 'abcdefghijklmnopqrstuvwxyz'
    return [''.join(letters[k] for k, col in enumerate(cols) if g in col) for g in range(n)]


def get_fonts(pattern: str = None, sort: bool = True) -> List[str]:
    """
    EN: Return the list of all font names available on the system.
        Optionally filter by a substring pattern and sort alphabetically.
    FR: Retourne la liste de toutes les polices disponibles sur le système.
        Filtrage optionnel par sous-chaîne, tri alphabétique optionnel.

    Args / Paramètres:
        pattern (str, optional):
            EN: Case-insensitive substring to filter font names (e.g. 'Arial').
            FR: Sous-chaîne (insensible à la casse) pour filtrer les polices.
        sort (bool):
            EN: Whether to sort the result alphabetically. Default True.
            FR: Trier le résultat alphabétiquement. Défaut True.

    Returns / Retourne:
        List[str]:
            EN: Sorted (or unsorted) list of font family names.
            FR: Liste (triée ou non) des noms de familles de polices.

    Example / Exemple:
        get_fonts()                        # toutes les polices / all fonts
        get_fonts(pattern='Times')         # polices contenant 'Times'
        get_fonts(pattern='Arial', sort=False)
    """
    fonts = [f.name for f in fm.fontManager.ttflist]
    fonts = list(set(fonts))
    if pattern:
        fonts = [font for font in fonts if pattern.lower() in font.lower()]
    if sort:
        fonts.sort()
    return fonts



def _round_path(path, r: float, min_angle: float = 25.0):
    """Arrondit les coins vifs (> min_angle degrés) d'un chemin fermé, en pixels.

    Chaque coin est remplacé par une courbe de Bézier quadratique entre les points situés
    à r le long du contour de part et d'autre (r réduit si les coins sont proches).
    Retourne None s'il n'y a aucun coin à arrondir.
    """
    from matplotlib.path import Path
    verts, codes, changed = [], [], False
    for P in path.to_polygons(closed_only=True):
        if len(P) > 1 and np.allclose(P[0], P[-1]):
            P = P[:-1]
        P = P[np.r_[True, np.any(np.abs(np.diff(P, axis=0)) > 1e-9, axis=1)]]
        n = len(P)
        if n < 3:
            continue
        nxt = np.roll(P, -1, axis=0) - P
        seg = np.linalg.norm(nxt, axis=1)
        prev = np.roll(nxt, 1, axis=0)
        cosang = (prev * nxt).sum(1) / np.maximum(np.roll(seg, 1) * seg, 1e-12)
        sharp = np.where(np.degrees(np.arccos(np.clip(cosang, -1, 1))) > min_angle)[0]
        s = np.r_[0, np.cumsum(seg)[:-1]]
        L = seg.sum()
        if len(sharp) == 0 or L <= 0:
            verts += [*P, P[0]]
            codes += [Path.MOVETO] + [Path.LINETO] * (n - 1) + [Path.CLOSEPOLY]
            continue
        ss = s[sharp]
        gaps = np.diff(np.r_[ss, ss[0] + L])
        rr = min(r, 0.45 * gaps.min())

        def at(t):
            t %= L
            k = min(np.searchsorted(s, t, side='right') - 1, n - 1)
            return P[k] + nxt[k] * (t - s[k]) / max(seg[k], 1e-12)

        start = ss[0] + gaps[0] / 2                      # entre deux coins : hors arrondi
        sharp_set = set(sharp.tolist())
        items = []
        for j in range(n):
            d = (s[j] - start) % L
            if j in sharp_set:
                items += [(d - rr, Path.LINETO, at(s[j] - rr)), (d, Path.CURVE3, P[j]),
                          (d + rr, Path.CURVE3, at(s[j] + rr))]
            elif not any(abs(((s[j] - c + L / 2) % L) - L / 2) < rr for c in ss):
                items.append((d, Path.LINETO, P[j]))
        items.sort(key=lambda it: it[0])
        verts += [at(start)] + [v for _, _, v in items] + [at(start)]
        codes += [Path.MOVETO] + [c for _, c, _ in items] + [Path.CLOSEPOLY]
        changed = True
    return Path(np.array(verts), codes) if changed else None
