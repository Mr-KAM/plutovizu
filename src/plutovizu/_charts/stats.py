"""Sciences et analyse de données : méthodes de Chart réunies dans StatsMixin.

EN: Sciences & data analysis — StatsMixin, mixed into Chart.
"""
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .._common import _tukey_letters

if TYPE_CHECKING:
    from ..chart import Chart


class StatsMixin:
    """Sciences et analyse de données / Sciences & data analysis."""

    def dendrogram(self, labels: Optional[str] = None, columns: Optional[List[str]] = None,
                   method: str = 'ward', metric: str = 'euclidean',
                   color_threshold: Optional[float] = None, standardize: bool = True,
                   orientation: str = 'top', leaf_rotation: float = 90) -> 'Chart':
        """
        EN: Hierarchical clustering dendrogram (scipy). Branches below
            color_threshold share a color; a dashed line marks the cut.
        FR: Dendrogramme de classification hiérarchique (scipy). Les branches sous
            color_threshold partagent une couleur ; une ligne pointillée marque la coupe.

        Args / Paramètres:
            labels (str, optional): EN: Column naming the leaves. / FR: Colonne nommant les feuilles.
            columns (List[str], optional): EN: Numeric columns used (default: all).
                / FR: Colonnes numériques utilisées (défaut : toutes).
            method (str): EN/FR: 'ward', 'average', 'complete', 'single'…
            metric (str): EN/FR: Distance ('euclidean', 'cityblock', 'correlation'…).
            color_threshold (float, optional): EN: Cut height. / FR: Hauteur de coupe.
            standardize (bool): EN: Z-score columns first (mixed units). Default True.
                / FR: Centre-réduit les colonnes (unités différentes). Défaut True.
            orientation (str): 'top', 'bottom', 'left', 'right'.
            leaf_rotation (float): EN/FR: Rotation des étiquettes des feuilles.

        Example / Exemple:
            chart.dendrogram(labels='variete', color_threshold=4)
        """
        from scipy.cluster.hierarchy import dendrogram, linkage, set_link_color_palette
        self.chart_type = 'dendrogram'
        cols = columns or [c for c in self.data.select_dtypes('number').columns if c != labels]
        X = self.data[cols].to_numpy(dtype=float)
        if standardize:
            X = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
        leaf_labels = (self.data[labels] if labels else self.data.index).astype(str).tolist()
        Z = linkage(X, method=method, metric=metric)
        set_link_color_palette([mcolors.to_hex(c) for c in self._palette()])
        try:
            dendrogram(Z, labels=leaf_labels, ax=self.ax, orientation=orientation,
                       color_threshold=color_threshold,
                       above_threshold_color=plt.rcParams['axes.labelcolor'],
                       leaf_rotation=leaf_rotation)
        finally:
            set_link_color_palette(None)  # palette scipy globale : on la restaure
        self.ax.grid(False)
        vertical = orientation in ('top', 'bottom')
        (self.ax.set_ylabel if vertical else self.ax.set_xlabel)('Distance')
        if color_threshold is not None:
            line = self.ax.axhline if vertical else self.ax.axvline
            line(color_threshold, color=plt.rcParams['axes.labelcolor'], linestyle='--', linewidth=1)
        self.linkage = Z
        return self

    def regression(self, x: str, y: str, order: int = 1, ci: bool = True,
                   show_equation: bool = True, color: Optional[str] = None,
                   alpha: float = 0.7) -> 'Chart':
        """
        EN: Scatter plot with a polynomial fit, its 95% confidence band and the
            equation, R² (and p-value for a linear fit). Results in self.regression_stats.
        FR: Nuage de points avec ajustement polynomial, bande de confiance à 95 %,
            équation, R² (et p-value si linéaire). Résultats dans self.regression_stats.

        Args / Paramètres:
            x, y (str): EN/FR: Colonnes explicative et réponse.
            order (int): EN: Polynomial degree (1 = linear, 2 = quadratic…).
                / FR: Degré du polynôme (1 = linéaire, 2 = quadratique…).
            ci (bool): EN/FR: Bande de confiance à 95 %. Défaut True.
            show_equation (bool): EN/FR: Affiche équation et R². Défaut True.

        Example / Exemple:
            chart.regression('azote', 'rendement', order=2)   # courbe de réponse
        """
        from scipy import stats
        self.chart_type = 'regression'
        d = self.data[[x, y]].dropna()
        xv, yv = d[x].to_numpy(float), d[y].to_numpy(float)
        n = len(xv)
        if n <= order + 1:
            raise ValueError(f"Il faut plus de {order + 1} points pour un polynôme de degré {order}")
        coefs = np.polyfit(xv, yv, order)
        residuals = yv - np.polyval(coefs, xv)
        r2 = 1 - (residuals ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
        p = stats.linregress(xv, yv).pvalue if order == 1 else None
        c = color or self._palette()[0]
        self.ax.scatter(xv, yv, color=c, alpha=alpha, label=y)
        xs = np.linspace(xv.min(), xv.max(), 200)
        fit = np.polyval(coefs, xs)
        self.ax.plot(xs, fit, color=c, label='Ajustement')
        if ci:
            # Bande de confiance de la moyenne : se = sqrt(v' (X'X)^-1 v) * s
            Xd = np.vander(xv, order + 1)
            s2 = (residuals ** 2).sum() / (n - order - 1)
            cov = s2 * np.linalg.pinv(Xd.T @ Xd)
            V = np.vander(xs, order + 1)
            half = stats.t.ppf(0.975, n - order - 1) * np.sqrt(np.einsum('ij,jk,ik->i', V, cov, V))
            self.ax.fill_between(xs, fit - half, fit + half, color=c, alpha=0.18, linewidth=0)
        if show_equation:
            terms = []
            for power, coef in zip(range(order, -1, -1), coefs):
                var = '' if power == 0 else ('x' if power == 1 else f'x$^{power}$')
                terms.append(f'{coef:+.3g}{var}')
            eq = 'y = ' + ' '.join(terms).lstrip('+')
            text = f'{eq}\n$R^2$ = {r2:.3f}' + (f'   p = {p:.2g}' if p is not None else '')
            self.ax.text(0.02, 0.97, text, transform=self.ax.transAxes, va='top', fontsize=9,
                         bbox=dict(boxstyle='round,pad=0.4', fc=plt.rcParams['axes.facecolor'],
                                   ec=plt.rcParams['grid.color'], alpha=0.9))
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        self.regression_stats = {'coefs': coefs, 'r2': r2, 'p': p, 'n': n}
        return self

    def pca_biplot(self, columns: Optional[List[str]] = None, group: Optional[str] = None,
                   scale: bool = True, arrows: bool = True, alpha: float = 0.8) -> 'Chart':
        """
        EN: Principal component analysis biplot: individuals on PC1/PC2 (colored by
            group) and variable loadings as arrows. Results in self.pca.
        FR: Biplot d'analyse en composantes principales : individus sur CP1/CP2
            (colorés par groupe) et variables en flèches. Résultats dans self.pca.

        Args / Paramètres:
            columns (List[str], optional): EN/FR: Variables numériques (défaut : toutes).
            group (str, optional): EN/FR: Colonne de groupe (couleurs + légende).
            scale (bool): EN: Standardize variables (normed PCA). Default True.
                / FR: Centre-réduit les variables (ACP normée). Défaut True.
            arrows (bool): EN/FR: Affiche les flèches des variables. Défaut True.

        Example / Exemple:
            chart.pca_biplot(group='espece')
        """
        self.chart_type = 'pca_biplot'
        cols = columns or [c for c in self.data.select_dtypes('number').columns if c != group]
        if len(cols) < 2:
            raise ValueError("L'ACP demande au moins deux variables numériques")
        d = self.data.dropna(subset=cols)
        X = d[cols].to_numpy(float)
        X = X - X.mean(axis=0)
        if scale:
            X = X / X.std(axis=0, ddof=1)
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        scores = U * S
        explained = S ** 2 / (S ** 2).sum()
        loadings = Vt.T * S / np.sqrt(len(X) - 1)  # corrélations variable/composante si normée
        groups = d[group] if group else pd.Series('', index=d.index)
        for color, (name, idx) in zip(self._palette() * 10, groups.groupby(groups).groups.items()):
            pos = d.index.get_indexer(idx)
            self.ax.scatter(scores[pos, 0], scores[pos, 1], color=color, alpha=alpha,
                            label=name if group else None)
        if arrows:
            k = 0.85 * np.abs(scores[:, :2]).max() / np.abs(loadings[:, :2]).max()
            ink = plt.rcParams['text.color']
            tips = loadings[:, :2] * k
            for name, (lx, ly) in zip(cols, tips):
                self.ax.annotate('', xy=(lx, ly), xytext=(0, 0),
                                 arrowprops=dict(arrowstyle='->', color=ink, lw=1.2))
                self.ax.text(lx * 1.08, ly * 1.08, name, color=ink, fontsize=9,
                             ha='center', va='center')
            # annotate() n'agrandit pas les axes : on y inclut les pointes et étiquettes
            self.ax.update_datalim(tips * 1.2)
            self.ax.autoscale_view()
        for line in (self.ax.axhline, self.ax.axvline):
            line(0, color=plt.rcParams['grid.color'], linewidth=1, zorder=0)
        self.ax.set_xlabel(f'CP1 ({explained[0]:.1%})')
        self.ax.set_ylabel(f'CP2 ({explained[1]:.1%})')
        if group:
            self.ax.legend()
        pcs = [f'CP{i + 1}' for i in range(len(S))]
        self.pca = {'explained_variance_ratio': explained,
                    'scores': pd.DataFrame(scores, index=d.index, columns=pcs),
                    'loadings': pd.DataFrame(loadings, index=cols, columns=pcs)}
        return self

    def mean_bar(self, x: str, y: str, hue: Optional[str] = None, error: str = 'se',
                 points: bool = False, letters: bool = False, alpha_test: float = 0.05,
                 capsize: float = 4, alpha: float = 0.85) -> 'Chart':
        """
        EN: Bar chart of group means with error bars — the classic display of
            field-trial treatment means. Optional second factor (hue), raw points and
            Tukey HSD compact letters (same letter = not significantly different).
        FR: Barres des moyennes par groupe avec barres d'erreur — l'affichage classique
            des moyennes de traitements d'un essai. Second facteur (hue), points bruts et
            lettres du test de Tukey (même lettre = pas de différence significative).

        Args / Paramètres:
            x (str): EN/FR: Facteur (traitement, variété…).
            y (str): EN/FR: Variable réponse.
            hue (str, optional): EN/FR: Second facteur → barres groupées.
            error (str): 'se' (erreur type, défaut), 'sd' (écart-type) ou 'ci95'.
            points (bool): EN/FR: Superpose les observations individuelles.
            letters (bool): EN: Tukey HSD letters — between x levels, or between hue
                groups within each x level when hue is given.
                FR: Lettres de Tukey — entre niveaux de x, ou entre groupes hue à
                l'intérieur de chaque niveau de x si hue est fourni.
            alpha_test (float): EN/FR: Seuil de significativité du test. Défaut 0.05.

        Example / Exemple:
            chart.mean_bar('traitement', 'rendement', letters=True)
        """
        self.chart_type = 'mean_bar'
        # valeurs Python natives (0 plutôt que np.int64(0)) : clés lisibles dans tukey_letters
        native = lambda v: v.item() if isinstance(v, np.generic) else v  # noqa: E731
        levels = [native(v) for v in pd.unique(self.data[x])]
        hues = [native(v) for v in pd.unique(self.data[hue])] if hue else [None]
        width = 0.8 / len(hues)
        pos = np.arange(len(levels))
        tops = {}  # (niveau x, groupe hue) -> (abscisse, haut de la barre d'erreur)
        for j, (h, color) in enumerate(zip(hues, self._palette() * 10)):
            sub = self.data if h is None else self.data[self.data[hue] == h]
            g = sub.groupby(x)[y]
            means = g.mean().reindex(levels)
            errs = [self._error(sub.loc[sub[x] == lv, y], error) for lv in levels]
            offs = pos - 0.4 + width * (j + 0.5)
            self.ax.bar(offs, means, width=width * 0.92, yerr=errs, capsize=capsize,
                        color=color, alpha=alpha, label=None if h is None else str(h),
                        error_kw={'ecolor': plt.rcParams['axes.labelcolor'], 'elinewidth': 1})
            for k, lv in enumerate(levels):
                tops[(lv, h)] = (offs[k], means[lv] + errs[k])
            if points:
                rng = np.random.default_rng(0)
                for k, lv in enumerate(levels):
                    vals = sub.loc[sub[x] == lv, y].dropna()
                    jitter = rng.uniform(-width * 0.25, width * 0.25, len(vals))
                    self.ax.scatter(offs[k] + jitter, vals, s=12, zorder=3,
                                    color=plt.rcParams['text.color'], alpha=0.6)
                    if len(vals):
                        tops[(lv, h)] = (tops[(lv, h)][0], max(tops[(lv, h)][1], vals.max()))
        if letters:
            # Familles comparées : les niveaux de x, ou les groupes hue dans chaque niveau de x
            families = ([[(lv, None) for lv in levels]] if hue is None
                        else [[(lv, h) for h in hues] for lv in levels])
            self.tukey_letters = {}
            span = np.nanmax([t for _, t in tops.values()]) or 1
            for family in families:
                samples = [self.data.loc[(self.data[x] == lv) &
                                         (True if h is None else self.data[hue] == h), y].dropna()
                           for lv, h in family]
                labels = _tukey_letters(samples, alpha_test)
                for key, lab in zip(family, labels):
                    self.tukey_letters[key[0] if hue is None else key] = lab
                    xpos, top = tops[key]
                    self.ax.text(xpos, top + 0.04 * span, lab, ha='center', va='bottom',
                                 fontsize=9, fontweight='bold', color=plt.rcParams['text.color'])
            self.ax.margins(y=0.08)
        self.ax.set_xticks(pos)
        self.ax.set_xticklabels([str(v) for v in levels])
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(f'{y} (moyenne ± {error.upper()})')
        if hue:
            self.ax.legend(title=hue)
        return self

    def interaction(self, x: str, trace: str, response: str, error: Optional[str] = 'se',
                    marker: str = 'o') -> 'Chart':
        """
        EN: Interaction plot: mean response along factor x, one line per level of
            trace. Non-parallel lines suggest an interaction (two-way ANOVA).
        FR: Graphique d'interaction : réponse moyenne selon le facteur x, une ligne par
            niveau de trace. Des lignes non parallèles suggèrent une interaction (ANOVA à 2 facteurs).

        Args / Paramètres:
            x (str): EN/FR: Facteur en abscisse (ex. dose d'azote).
            trace (str): EN/FR: Facteur tracé en lignes (ex. variété).
            response (str): EN/FR: Variable réponse (ex. rendement).
            error (str, optional): 'se', 'sd', 'ci95' ou None (sans barres).

        Example / Exemple:
            chart.interaction('dose', 'variete', 'rendement')
        """
        self.chart_type = 'interaction'
        levels = list(pd.unique(self.data[x]))
        pos = np.arange(len(levels))
        for t, color in zip(pd.unique(self.data[trace]), self._palette() * 10):
            sub = self.data[self.data[trace] == t]
            means = sub.groupby(x)[response].mean().reindex(levels)
            errs = ([self._error(sub.loc[sub[x] == lv, response], error) for lv in levels]
                    if error else None)
            self.ax.errorbar(pos, means, yerr=errs, color=color, marker=marker,
                             capsize=3, label=str(t))
        self.ax.set_xticks(pos)
        self.ax.set_xticklabels([str(v) for v in levels])
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(f'{response} (moyenne)')
        self.ax.legend(title=trace)
        return self

    def qqplot(self, column: str, color: Optional[str] = None) -> 'Chart':
        """
        EN: Normal quantile-quantile plot: points close to the line indicate
            normally distributed data (e.g. ANOVA residuals).
        FR: Diagramme quantile-quantile normal : des points proches de la droite
            indiquent une distribution normale (ex. résidus d'ANOVA).

        Example / Exemple:
            chart.qqplot('residus')
        """
        from scipy import stats
        self.chart_type = 'qqplot'
        (osm, osr), (slope, intercept, r) = stats.probplot(self.data[column].dropna(), dist='norm')
        c = color or self._palette()[0]
        self.ax.scatter(osm, osr, color=c, alpha=0.8)
        line_x = np.array([osm.min(), osm.max()])
        self.ax.plot(line_x, slope * line_x + intercept, color=plt.rcParams['axes.labelcolor'],
                     linestyle='--', linewidth=1.2)
        self.ax.set_xlabel('Quantiles théoriques (loi normale)')
        self.ax.set_ylabel(f'Quantiles observés — {column}')
        self.ax.text(0.02, 0.97, f'r = {r:.3f}', transform=self.ax.transAxes, va='top', fontsize=9)
        return self

    def ternary(self, a: str, b: str, c: str, group: Optional[str] = None,
                grid_step: float = 0.1, alpha: float = 0.85, size: float = 40) -> 'Chart':
        """
        EN: Ternary diagram for three-part compositions summing to a constant
            (e.g. soil texture sand / silt / clay). Values may be fractions or percents.
            Corners: a bottom-left, b bottom-right, c top.
        FR: Diagramme ternaire pour des compositions en trois parts de somme constante
            (ex. texture du sol sable / limon / argile). Fractions ou pourcentages.
            Sommets : a en bas à gauche, b en bas à droite, c en haut.

        Example / Exemple:
            chart.ternary('sable', 'limon', 'argile', group='parcelle')
        """
        self.chart_type = 'ternary'
        h = np.sqrt(3) / 2

        def xy(fa, fb, fc):
            return fb + fc / 2, fc * h

        ink = plt.rcParams['axes.labelcolor']
        grid_color = plt.rcParams['grid.color']
        self.ax.plot([0, 1, 0.5, 0], [0, 0, h, 0], color=ink, linewidth=1.2)
        for f in np.arange(grid_step, 1, grid_step):
            for p1, p2 in (((1 - f, 0, f), (0, 1 - f, f)),     # c constant
                           ((f, 1 - f, 0), (f, 0, 1 - f)),     # a constant
                           ((1 - f, f, 0), (0, f, 1 - f))):    # b constant
                (x1, y1), (x2, y2) = xy(*p1), xy(*p2)
                self.ax.plot([x1, x2], [y1, y2], color=grid_color, linewidth=0.7, zorder=0)
            # Convention du triangle USDA : c lu sur le bord gauche (lignes horizontales),
            # b sur le bord droit, a sur le bord inférieur.
            pct = f'{f * 100:.0f}'
            cx, cy = xy(1 - f, 0, f)                       # graduations de c (gauche)
            self.ax.text(cx - 0.03, cy, pct, ha='right', va='center', fontsize=8, color=ink)
            bx, by = xy(0, f, 1 - f)                       # graduations de b (droite)
            self.ax.text(bx + 0.03, by, pct, ha='left', va='center', fontsize=8, color=ink)
            ax_, ay_ = xy(f, 1 - f, 0)                     # graduations de a (bas)
            self.ax.text(ax_, ay_ - 0.035, pct, ha='center', va='top', fontsize=8, color=ink)
        for (px, py), name, ha, va in ((xy(1, 0, 0), a, 'right', 'top'),
                                       (xy(0, 1, 0), b, 'left', 'top'),
                                       (xy(0, 0, 1), c, 'center', 'bottom')):
            self.ax.text(px + {'right': -0.04, 'left': 0.04, 'center': 0}[ha],
                         py + (0.04 if va == 'bottom' else -0.07), name,
                         ha=ha, va=va, fontweight='bold', color=plt.rcParams['text.color'])
        comp = self.data[[a, b, c]].to_numpy(float)
        comp = comp / comp.sum(axis=1, keepdims=True)
        px, py = xy(comp[:, 0], comp[:, 1], comp[:, 2])
        groups = self.data[group] if group else pd.Series('', index=self.data.index)
        for color, (name, idx) in zip(self._palette() * 10, groups.groupby(groups).groups.items()):
            pos = self.data.index.get_indexer(idx)
            self.ax.scatter(px[pos], py[pos], s=size, color=color, alpha=alpha, zorder=3,
                            label=name if group else None)
        self.ax.set_aspect('equal')
        self.ax.set_xlim(-0.12, 1.12)
        self.ax.set_ylim(-0.12, h + 0.08)
        self.ax.axis('off')
        if group:
            self.ax.legend(loc='upper right')
        return self

    def circle_packing(self, values: str, labels: Optional[str] = None,
                       group: Optional[Union[str, List[str]]] = None,
                       show_labels: bool = True, show_values: bool = False,
                       alpha: float = 0.85, min_label_radius: float = 0.05) -> 'Chart':
        """
        EN: Circle packing (circlify): one circle per row, area proportional to the
            value. With group (one column or a list = several levels), circles are
            nested inside their group's circle. Circles are in self.circles.
        FR: Cercles imbriqués (circlify) : un cercle par ligne, d'aire proportionnelle
            à la valeur. Avec group (une colonne ou une liste = plusieurs niveaux), les
            cercles sont regroupés dans le cercle de leur groupe. Cercles dans self.circles.

        Args / Paramètres:
            values (str): EN/FR: Colonne numérique (valeurs positives).
            labels (str, optional): EN/FR: Colonne des étiquettes (défaut : l'index).
            group (str | List[str], optional): EN/FR: Niveau(x) de regroupement.
            show_labels (bool): EN/FR: Affiche les étiquettes. Défaut True.
            show_values (bool): EN/FR: Ajoute la valeur sous l'étiquette. Défaut False.
            min_label_radius (float): EN: Smaller circles get no label (radius, 0–1).
                FR: Pas d'étiquette sous ce rayon (0–1). Défaut 0.05.

        Example / Exemple:
            chart.circle_packing('surface', labels='culture', group='famille')
        """
        import circlify
        self.chart_type = 'circle_packing'
        levels = [group] if isinstance(group, str) else list(group or [])
        d = self.data.dropna(subset=[values])
        if (d[values] < 0).any():
            raise ValueError("circle_packing demande des valeurs positives (l'aire d'un cercle)")
        names = (d[labels] if labels else d.index.to_series()).astype(str)
        palette = self._palette()
        meta = {}  # id unique -> étiquette et couleur (circlify n'accepte que id/datum/children)

        def build(frame, depth, path, color):
            if depth == len(levels):
                nodes = []
                for k, (i, v) in enumerate(frame[values].items()):
                    if v > 0:
                        uid = f'{path}/{i}'
                        meta[uid] = {'label': names[i],
                                     'color': color or palette[k % len(palette)]}
                        nodes.append({'id': uid, 'datum': float(v)})
                return nodes
            nodes = []
            for k, (key, sub) in enumerate(frame.groupby(levels[depth], sort=False)):
                c = palette[k % len(palette)] if depth == 0 else color
                children = build(sub, depth + 1, f'{path}/{key}', c)
                if children:
                    uid = f'{path}/{key}'
                    meta[uid] = {'label': str(key), 'color': c}
                    nodes.append({'id': uid, 'datum': sum(ch['datum'] for ch in children),
                                  'children': children})
            return nodes

        self.circles = circlify.circlify(build(d, 0, '', None), show_enclosure=False)
        leaf_level = len(levels) + 1
        bg = plt.rcParams['axes.facecolor']
        for circle in self.circles:
            x, y, r = circle.x, circle.y, circle.r
            info = {**meta[circle.ex['id']], 'datum': circle.ex['datum']}
            circle.ex.update(meta[circle.ex['id']])  # étiquette et couleur lisibles dans self.circles
            if circle.level < leaf_level:   # cercle de groupe : contour + fond léger
                self.ax.add_patch(plt.Circle((x, y), r, facecolor=mcolors.to_rgba(info['color'], 0.10),
                                             edgecolor=info['color'], linewidth=1.5))
                if show_labels:  # étiquette posée sur le bord haut du cercle de groupe
                    self.ax.text(x, y + r, info['label'], ha='center', va='center', zorder=5,
                                 fontsize=10 if circle.level == 1 else 8.5, fontweight='bold',
                                 color=plt.rcParams['text.color'],
                                 bbox=dict(boxstyle='round,pad=0.25', fc=bg,
                                           ec=info['color'], lw=1))
                continue
            face = mcolors.to_rgba(info['color'], alpha)
            self.ax.add_patch(plt.Circle((x, y), r, facecolor=face, edgecolor=bg, linewidth=1))
            if show_labels and r >= min_label_radius:
                lum = 0.2126 * face[0] + 0.7152 * face[1] + 0.0722 * face[2]  # texte lisible
                text = info['label'] + (f"\n{info['datum']:,.4g}" if show_values else '')
                self.ax.text(x, y, text, ha='center', va='center', linespacing=1.1,
                             fontsize=max(6.5, min(12, r * 45)),
                             color='#111111' if lum > 0.55 else 'white')
        self.ax.set_xlim(-1.03, 1.03)
        self.ax.set_ylim(-1.03, 1.03)
        self.ax.set_aspect('equal')
        self.ax.axis('off')
        return self

    def clustermap(self, columns: Optional[List[str]] = None, labels: Optional[str] = None,
                   standardize: bool = True, cmap: Optional[str] = None,
                   method: str = 'ward', figsize: Optional[Tuple[float, float]] = None,
                   **kwargs) -> 'Chart':
        """
        EN: Heatmap with hierarchical clustering dendrograms on rows and columns
            (seaborn.clustermap). Creates its own figure.
        FR: Carte de chaleur avec dendrogrammes de classification sur les lignes et les
            colonnes (seaborn.clustermap). Crée sa propre figure.

        Args / Paramètres:
            columns (List[str], optional): EN/FR: Variables numériques (défaut : toutes).
            labels (str, optional): EN/FR: Colonne nommant les lignes.
            standardize (bool): EN: Z-score each column (mixed units). Default True.
                / FR: Centre-réduit chaque colonne (unités différentes). Défaut True.
            cmap (str, optional): EN/FR: Défaut 'vlag' si standardisé, sinon celle du thème.
            method (str): EN/FR: Méthode de liaison ('ward', 'average'…).

        Example / Exemple:
            chart.clustermap(labels='variete')
        """
        cols = columns or [c for c in self.data.select_dtypes('number').columns if c != labels]
        mat = (self.data.set_index(labels) if labels else self.data)[cols]
        return self.seaborn('clustermap', data=mat, method=method,
                            z_score=1 if standardize else None,
                            cmap=cmap or ('vlag' if standardize else None),
                            center=0 if standardize else None,
                            figsize=figsize or self.fig.get_size_inches(), **kwargs)
