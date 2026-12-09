"""Écologie : méthodes de Chart réunies dans EcologyMixin.

EN: Ecology — EcologyMixin, mixed into Chart.
"""
from typing import TYPE_CHECKING, List, Optional, Tuple

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


if TYPE_CHECKING:
    from ..chart import Chart


class EcologyMixin:
    """Écologie / Ecology."""

    @staticmethod
    def _plain_log_axis(axis) -> None:
        """Axe logarithmique en nombres simples (0.5, 1, 2, 5, 10…) au lieu de 5×10⁻¹."""
        axis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    def glm_curve(self, x: str, y: str, family: str = 'binomial', degree: int = 1,
                  ci: bool = True, jitter: float = 0.03, color: Optional[str] = None,
                  show_stats: bool = True) -> 'Chart':
        """
        EN: GLM response curve with its 95 % confidence band: 'binomial' (presence /
            absence → sigmoid probability) or 'poisson' (counts). degree=2 fits a bell-shaped
            (unimodal) response and marks its optimum. Results in self.glm.
        FR: Courbe de réponse d'un GLM avec sa bande de confiance à 95 % : 'binomial'
            (présence / absence → probabilité en sigmoïde) ou 'poisson' (comptages).
            degree=2 ajuste une réponse en cloche (unimodale) et marque son optimum.
            Résultats dans self.glm.

        Example / Exemple:
            chart.glm_curve('nitrates', 'presence')                    # régression logistique
            chart.glm_curve('ph', 'presence', degree=2)                # niche : optimum de pH
            chart.glm_curve('conductivite', 'abondance', family='poisson')
        """
        from ..ecology import _inv_link, glm_fit
        self.chart_type = 'glm_curve'
        d = self.data[[x, y]].dropna()
        xv, yv = d[x].to_numpy(float), d[y].to_numpy(float)
        m, s = xv.mean(), xv.std() or 1.0
        design = lambda v: np.vander((np.asarray(v, float) - m) / s, degree + 1, increasing=True)  # noqa: E731
        fit = glm_fit(design(xv), yv, family)
        c = color or self._palette()[0]
        jit = np.random.default_rng(0).uniform(-jitter, jitter, len(yv)) if family == 'binomial' else 0
        self.ax.scatter(xv, yv + jit, s=18, color=plt.rcParams['text.color'], alpha=0.35,
                        linewidth=0, label='Observations')
        xs = np.linspace(xv.min(), xv.max(), 300)
        G = design(xs)
        eta = G @ fit['coefs']
        self.ax.plot(xs, _inv_link(eta, family), color=c, linewidth=2.4, label='Modèle')
        if ci:
            se = np.sqrt(np.einsum('ij,jk,ik->i', G, fit['cov'], G))
            self.ax.fill_between(xs, _inv_link(eta - 1.96 * se, family),
                                 _inv_link(eta + 1.96 * se, family), color=c, alpha=0.2,
                                 linewidth=0, label='IC 95 %')
        fit['optimum'] = None
        if degree == 2 and fit['coefs'][2] < 0:
            opt = m + s * (-fit['coefs'][1] / (2 * fit['coefs'][2]))
            if xv.min() <= opt <= xv.max():
                fit['optimum'] = float(opt)
                self.ax.axvline(opt, color=c, linestyle='--', linewidth=1)
                self.ax.annotate(f'Optimum ≈ {opt:.3g}', (opt, 0.86),
                                 xycoords=('data', 'axes fraction'), xytext=(5, 0),
                                 textcoords='offset points', fontsize=8.5, color=c,
                                 path_effects=self._halo())
        if degree == 1:   # coefficients sur l'échelle d'origine de x
            fit['coefs_original'] = np.array([fit['coefs'][0] - fit['coefs'][1] * m / s,
                                              fit['coefs'][1] / s])
        if show_stats:
            self.ax.text(0.02, 0.97, f"D² = {fit['d2']:.2f}   p = {fit['p_value']:.2g}\n"
                         f"AIC = {fit['aic']:.1f}   n = {fit['n']}", transform=self.ax.transAxes,
                         va='top', fontsize=8.5, bbox=dict(boxstyle='round,pad=0.35',
                         fc=plt.rcParams['axes.facecolor'], ec=plt.rcParams['grid.color'], alpha=0.9))
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(f'Probabilité de {y}' if family == 'binomial' else y)
        self.ax.legend(loc='center right' if family == 'binomial' else 'upper left', fontsize=8)
        self.glm = fit
        return self

    def response_curve(self, x: str, y: str, frac: float = 0.5, ci: bool = True,
                       n_boot: int = 200, color: Optional[str] = None,
                       show_optimum: bool = True, random_state: int = 0) -> 'Chart':
        """
        EN: Smoothed response of a species (or any variable) along a gradient — local
            regression (LOWESS, GAM-like) with a bootstrap 95 % band; the ecological
            optimum (maximum of the curve) is marked. Results in self.response.
        FR: Réponse lissée d'une espèce (ou de toute variable) le long d'un gradient —
            régression locale (LOWESS, dans l'esprit d'un GAM) avec bande à 95 % par
            bootstrap ; l'optimum écologique (maximum de la courbe) est marqué.
            Résultats dans self.response.

        Args / Paramètres:
            frac (float): EN/FR: Part des points utilisée pour chaque estimation locale
                (plus grand = plus lisse). Défaut 0.5.

        Example / Exemple:
            chart.response_curve('altitude', 'abondance')
        """
        from ..ecology import lowess
        self.chart_type = 'response_curve'
        d = self.data[[x, y]].dropna()
        xv, yv = d[x].to_numpy(float), d[y].to_numpy(float)
        xs = np.linspace(xv.min(), xv.max(), 200)
        smooth = lowess(xv, yv, xs, frac)
        c = color or self._palette()[0]
        self.ax.scatter(xv, yv, s=18, color=plt.rcParams['text.color'], alpha=0.35, linewidth=0)
        if ci:
            rng = np.random.default_rng(random_state)
            boots = np.array([lowess(xv[i], yv[i], xs, frac)
                              for i in (rng.integers(0, len(xv), len(xv)) for _ in range(n_boot))])
            lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
            self.ax.fill_between(xs, lo, hi, color=c, alpha=0.2, linewidth=0, label='IC 95 % (bootstrap)')
        self.ax.plot(xs, smooth, color=c, linewidth=2.4, label='Réponse lissée')
        opt = float(xs[np.argmax(smooth)])
        if show_optimum:
            self.ax.axvline(opt, color=c, linestyle='--', linewidth=1)
            self.ax.annotate(f'Optimum ≈ {opt:.3g}', (opt, smooth.max()), xytext=(6, 6),
                             textcoords='offset points', fontsize=8, color=c)
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        self.ax.legend(fontsize=8)
        self.response = {'x': xs, 'smooth': smooth, 'optimum': opt, 'max': float(smooth.max())}
        return self

    def count_distribution(self, column: str, max_count: Optional[int] = None,
                           color: Optional[str] = None) -> 'Chart':
        """
        EN: Observed count frequencies against those expected under a Poisson law and a
            negative binomial law (method of moments): reveals excess zeros and
            overdispersion (variance > mean). Statistics in self.count_stats.
        FR: Fréquences des comptages observés face à celles attendues sous une loi de
            Poisson et une loi binomiale négative (méthode des moments) : révèle l'excès de
            zéros et la surdispersion (variance > moyenne). Statistiques dans self.count_stats.

        Example / Exemple:
            chart.count_distribution('nb_individus')
        """
        from scipy import stats
        self.chart_type = 'count_distribution'
        v = self.data[column].dropna().to_numpy()
        if (v < 0).any() or not np.allclose(v, np.round(v)):
            raise ValueError("count_distribution attend des comptages entiers positifs ou nuls")
        v = v.astype(int)
        mean, var = v.mean(), v.var(ddof=1)
        top = max_count if max_count is not None else int(np.percentile(v, 99)) + 1
        k = np.arange(top + 1)
        observed = np.array([(v == i).sum() for i in k]) / len(v)
        poisson = stats.poisson.pmf(k, mean)
        palette = self._palette()
        self.ax.bar(k, observed, color=color or palette[0], alpha=0.75, label='Observé')
        self.ax.plot(k, poisson, 'o-', color=palette[1 % len(palette)], markersize=4,
                     label=f'Poisson (moyenne {mean:.2g})')
        negbin = None
        if var > mean:
            r_, p_ = mean ** 2 / (var - mean), mean / var
            negbin = stats.nbinom.pmf(k, r_, p_)
            self.ax.plot(k, negbin, 's--', color=palette[2 % len(palette)], markersize=4,
                         label='Binomiale négative')
        self.ax.set_xlabel(column)
        self.ax.set_ylabel('Fréquence')
        self.ax.legend(fontsize=8)
        self.count_stats = {'moyenne': float(mean), 'variance': float(var),
                            'dispersion': float(var / mean) if mean > 0 else np.nan,
                            'zeros_observes': float(observed[0]),
                            'zeros_poisson': float(poisson[0]),
                            'zeros_binneg': float(negbin[0]) if negbin is not None else None}
        st = self.count_stats
        self.ax.text(0.98, 0.97, f"Variance / moyenne = {st['dispersion']:.2f}\n"
                     f"Zéros : {st['zeros_observes']:.0%} observés, {st['zeros_poisson']:.0%} attendus (Poisson)",
                     transform=self.ax.transAxes, ha='right', va='top', fontsize=8.5,
                     bbox=dict(boxstyle='round,pad=0.35', fc=plt.rcParams['axes.facecolor'],
                               ec=plt.rcParams['grid.color'], alpha=0.9))
        return self

    def forest_plot(self, label: str, estimate: str, lower: Optional[str] = None,
                    upper: Optional[str] = None, se: Optional[str] = None,
                    group: Optional[str] = None, ref: float = 0.0, log: bool = False,
                    sort: bool = False) -> 'Chart':
        """
        EN: Forest plot of estimates with their intervals (model coefficients, random
            effects "caterpillar", odds ratios, Bayesian credible intervals…). Give lower and
            upper, or se (95 % interval = estimate ± 1.96 se). Intervals that exclude `ref`
            are highlighted. log=True for ratios (ref=1).
        FR: Forest plot d'estimations avec leurs intervalles (coefficients d'un modèle,
            effets aléatoires en « chenille », odds ratios, intervalles crédibles bayésiens…).
            Donner lower et upper, ou se (intervalle à 95 % = estimation ± 1,96 se). Les
            intervalles qui excluent `ref` sont mis en évidence. log=True pour des rapports (ref=1).

        Example / Exemple:
            chart.forest_plot('variable', 'odds_ratio', 'ic_bas', 'ic_haut', ref=1, log=True)
        """
        self.chart_type = 'forest_plot'
        d = self.data.copy()
        if lower is None or upper is None:
            if se is None:
                raise ValueError("Donner lower et upper, ou se")
            d['_lo'], d['_hi'] = d[estimate] - 1.96 * d[se], d[estimate] + 1.96 * d[se]
            lower, upper = '_lo', '_hi'
        if sort:
            d = d.sort_values(estimate)
        d = d.iloc[::-1]                           # premier élément en haut
        pos = np.arange(len(d))
        significant = (d[lower] > ref) | (d[upper] < ref)
        muted = mcolors.to_rgba(plt.rcParams['axes.labelcolor'], 0.55)
        palette = self._palette()
        if group:
            levels = list(pd.unique(self.data[group]))
            colors = [palette[levels.index(g) % len(palette)] for g in d[group]]
        else:
            colors = [palette[0] if s else muted for s in significant]
        self.ax.hlines(pos, d[lower], d[upper], colors=colors, linewidth=2)
        self.ax.scatter(d[estimate], pos, color=colors, s=45, zorder=3, edgecolor=plt.rcParams['axes.facecolor'])
        self.ax.axvline(ref, color=plt.rcParams['axes.labelcolor'], linestyle='--', linewidth=1)
        if log:
            self.ax.set_xscale('log')
            self._plain_log_axis(self.ax.xaxis)
        self.ax.set_yticks(pos, d[label].astype(str).tolist())
        self.ax.set_xlabel(estimate)
        self.ax.grid(False, axis='y')
        if group:
            self.ax.legend([plt.Line2D([], [], color=palette[i % len(palette)], marker='o', linewidth=2)
                            for i in range(len(levels))], levels, title=group, fontsize=8)
        self.forest_table = d.iloc[::-1].assign(significatif=significant.iloc[::-1].to_numpy())
        return self

    def ordination(self, species: List[str], env: Optional[List[str]] = None, method: str = 'ca',
                   labels: Optional[str] = None, group: Optional[str] = None,
                   show_species: bool = True, axes: Tuple[int, int] = (1, 2),
                   scale: bool = False) -> 'Chart':
        """
        EN: Community ordination triplot: sites (points), species (+) and environmental
            variables (arrows). 'ca' (correspondence analysis), 'cca' (canonical
            correspondence, unimodal responses), 'pca', 'rda' (redundancy, linear
            responses). Axis labels give the % of total inertia. Results in self.ord.
        FR: Triplot d'ordination de communautés : sites (points), espèces (+) et variables
            environnementales (flèches). 'ca' (AFC), 'cca' (analyse canonique des
            correspondances, réponses unimodales), 'pca', 'rda' (analyse de redondance,
            réponses linéaires). Les axes indiquent le % d'inertie totale. Résultats dans self.ord.

        Args / Paramètres:
            species (List[str]): EN/FR: Colonnes d'abondance (une par espèce, une ligne par site).
            env (List[str], optional): EN/FR: Variables environnementales (obligatoires pour cca, rda).
            labels / group (str, optional): EN/FR: Nom des sites / groupe (couleurs).
            scale (bool): EN/FR: pca/rda : centre-réduit les espèces. Défaut False.

        Example / Exemple:
            chart.ordination(especes, env=['humidite', 'ph'], method='cca', group='zone')
        """
        from ..ecology import ordinate
        self.chart_type = 'ordination'
        res = ordinate(self.data[species].to_numpy(float),
                       self.data[env].to_numpy(float) if env else None, method, scale)
        a, b = axes[0] - 1, axes[1] - 1
        if res['sites'].shape[1] <= b:
            raise ValueError("Pas assez d'axes : ajouter des variables (env) ou des espèces")
        S = res['sites'][:, [a, b]]
        palette = self._palette()
        edge = plt.rcParams['axes.facecolor']
        if group:
            for (name, idx), c in zip(self.data.groupby(group, sort=False).groups.items(), palette * 10):
                pos = self.data.index.get_indexer(idx)
                self.ax.scatter(S[pos, 0], S[pos, 1], s=40, color=c, edgecolor=edge, label=name, zorder=3)
            self.ax.legend(title=group, fontsize=8)
        else:
            self.ax.scatter(S[:, 0], S[:, 1], s=40, color=palette[0], edgecolor=edge, zorder=3)
        if labels:
            for (xx, yy), t in zip(S, self.data[labels]):
                self.ax.annotate(str(t), (xx, yy), xytext=(3, 3), textcoords='offset points', fontsize=7,
                                 color=plt.rcParams['axes.labelcolor'])
        reach = np.abs(S).max() or 1
        if show_species:
            sp = res['species'][:, [a, b]]
            sp = sp * (0.9 * reach / (np.abs(sp).max() or 1))
            col = palette[1 % len(palette)]
            self.ax.scatter(sp[:, 0], sp[:, 1], marker='+', s=60, color=col, zorder=4)
            for (xx, yy), t in zip(sp, species):
                self.ax.annotate(t, (xx, yy), xytext=(3, -3), textcoords='offset points',
                                 fontsize=7.5, fontstyle='italic', color=col, va='top', zorder=4)
        if res['env'] is not None:
            ev = res['env'][:, [a, b]] * 0.95 * reach
            ink = plt.rcParams['text.color']
            for (xx, yy), t in zip(ev, env):
                self.ax.annotate('', xy=(xx, yy), xytext=(0, 0),
                                 arrowprops=dict(arrowstyle='->', color=ink, lw=1.4), zorder=5)
                self.ax.annotate(t, (xx * 1.08, yy * 1.08), ha='center', va='center', fontsize=8.5,
                                 fontweight='bold', color=ink, path_effects=self._halo(), zorder=5)
        for line in (self.ax.axhline, self.ax.axvline):
            line(0, color=plt.rcParams['grid.color'], linewidth=1, zorder=0)
        name = method.upper()
        ex = res['explained']
        self.ax.set_xlabel(f'{name}{axes[0]} ({ex[a]:.1%})')
        self.ax.set_ylabel(f'{name}{axes[1]} ({ex[b]:.1%})')
        if method in ('cca', 'rda'):
            self.ax.text(0.02, 0.02, f"Inertie contrainte : {res['constrained']:.1%}",
                         transform=self.ax.transAxes, fontsize=8.5, va='bottom',
                         color=plt.rcParams['text.color'])
        self.ax.margins(0.12)
        self.ord = res
        return self

    def rank_abundance(self, species: List[str], labels: Optional[str] = None,
                       pooled: bool = False, log: bool = True, marker: str = 'o') -> 'Chart':
        """
        EN: Rank-abundance (Whittaker) curve: relative abundance of each species against its
            rank, one curve per site (or all sites pooled). A steep curve = a few dominant
            species; a flat curve = an even community.
        FR: Courbe rang-abondance (diagramme de Whittaker) : abondance relative de chaque
            espèce selon son rang, une courbe par site (ou sites regroupés). Courbe raide =
            quelques espèces dominantes ; courbe plate = communauté équilibrée.

        Example / Exemple:
            chart.rank_abundance(especes, labels='site')
        """
        self.chart_type = 'rank_abundance'
        A = self.data[species]
        rows = [('Tous les sites', A.sum())] if pooled else \
            [((self.data[labels].iloc[i] if labels else A.index[i]), A.iloc[i]) for i in range(len(A))]
        for (name, ab), c in zip(rows, self._palette() * 10):
            ab = ab[ab > 0].sort_values(ascending=False)
            rel = 100 * ab / ab.sum()
            self.ax.plot(np.arange(1, len(rel) + 1), rel.to_numpy(), marker=marker, markersize=4,
                         color=c, label=str(name))
        if log:
            self.ax.set_yscale('log')
            self._plain_log_axis(self.ax.yaxis)
        self.ax.set_xlabel("Rang de l'espèce")
        self.ax.set_ylabel('Abondance relative (%)')
        if len(rows) <= 12:
            self.ax.legend(fontsize=8)
        return self

    def accumulation(self, species: List[str], kind: str = 'sites', labels: Optional[str] = None,
                     n_perm: int = 100, color: Optional[str] = None) -> 'Chart':
        """
        EN: Species accumulation: kind='sites' — richness as sites are added (random order,
            mean ± sd over permutations) with the Chao2 estimate of total richness;
            kind='individuals' — rarefaction curve of each site (expected richness for n
            individuals). A curve reaching a plateau means sampling is sufficient.
        FR: Accumulation des espèces : kind='sites' — richesse quand on ajoute des sites (ordre
            aléatoire, moyenne ± écart-type sur des permutations) avec l'estimateur Chao2 de la
            richesse totale ; kind='individuals' — courbe de raréfaction de chaque site
            (richesse attendue pour n individus). Un plateau = échantillonnage suffisant.

        Example / Exemple:
            chart.accumulation(especes)                              # effort d'échantillonnage
            chart.accumulation(especes, kind='individuals', labels='site')
        """
        from ..ecology import accumulation as accumulate, rarefaction
        self.chart_type = 'accumulation'
        A = self.data[species]
        palette = self._palette()
        if kind == 'sites':
            mean, sd, info = accumulate(A.to_numpy(), n_perm=n_perm)
            n = np.arange(1, len(mean) + 1)
            c = color or palette[0]
            self.ax.fill_between(n, mean - sd, mean + sd, color=c, alpha=0.2, linewidth=0, label='± écart-type')
            self.ax.plot(n, mean, color=c, marker='o', markersize=4, label='Richesse cumulée')
            self.ax.axhline(info['chao2'], color=plt.rcParams['axes.labelcolor'], linestyle='--', linewidth=1,
                            label=f"Chao2 ≈ {info['chao2']:.1f} espèces")
            self.ax.set_xlabel('Nombre de sites')
            self.accumulation_stats = info
        elif kind == 'individuals':
            for i, c in zip(range(len(A)), palette * 10):
                counts = A.iloc[i].to_numpy(float)
                N = int(counts.sum())
                sizes = np.unique(np.linspace(1, N, min(N, 60)).astype(int))
                self.ax.plot(sizes, rarefaction(counts, sizes), color=c,
                             label=str(self.data[labels].iloc[i] if labels else A.index[i]))
            self.ax.set_xlabel("Nombre d'individus")
        else:
            raise ValueError("kind doit valoir 'sites' ou 'individuals'")
        self.ax.set_ylabel("Nombre d'espèces")
        if kind == 'sites' or len(A) <= 12:
            self.ax.legend(fontsize=8)
        return self

    def diversity(self, species: List[str], index: str = 'shannon', labels: Optional[str] = None,
                  group: Optional[str] = None, letters: bool = False,
                  color: Optional[str] = None) -> 'Chart':
        """
        EN: Diversity index per site — 'richesse', 'shannon', 'simpson', 'inv_simpson' or
            'pielou' — as bars; with group, mean ± SE per group (Tukey letters optional).
            All indices for all sites in self.diversity_table.
        FR: Indice de diversité par site — 'richesse', 'shannon', 'simpson', 'inv_simpson' ou
            'pielou' — en barres ; avec group, moyenne ± erreur type par groupe (lettres de
            Tukey en option). Tous les indices de tous les sites dans self.diversity_table.

        Example / Exemple:
            chart.diversity(especes, index='shannon', group='zone', letters=True)
        """
        from ..ecology import diversity_indices
        self.chart_type = 'diversity'
        table = diversity_indices(self.data[species])
        if index not in table.columns:
            raise ValueError(f"index doit valoir {list(table.columns)}")
        if labels:
            table.insert(0, labels, self.data[labels].to_numpy())
        if group:
            table[group] = self.data[group].to_numpy()
            original, self.data = self.data, table
            try:
                self.mean_bar(group, index, letters=letters)
            finally:
                self.data = original
        else:
            names = table[labels].astype(str) if labels else table.index.astype(str)
            self.ax.bar(names, table[index], color=color or self._palette()[0], alpha=0.85)
            self.ax.set_xlabel(labels or 'site')
            self.ax.tick_params(axis='x', rotation=45)
        nice = {'richesse': 'Richesse spécifique', 'shannon': "Indice de Shannon H'",
                'simpson': 'Indice de Simpson (1 − D)', 'inv_simpson': 'Inverse de Simpson (1/D)',
                'pielou': 'Équitabilité de Pielou J'}
        self.ax.set_ylabel(nice[index])
        self.diversity_table = table
        return self
