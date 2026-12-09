"""Graphiques seaborn : méthodes de Chart réunies dans SeabornMixin.

EN: Seaborn charts — SeabornMixin, mixed into Chart.
"""
from typing import TYPE_CHECKING, List, Optional

import matplotlib.pyplot as plt
import seaborn as sns


if TYPE_CHECKING:
    from ..chart import Chart


class SeabornMixin:
    """Graphiques seaborn / Seaborn charts."""

    # Fonctions seaborn qui créent leur propre figure (une grille de panneaux)
    _SNS_FIGURE_LEVEL = {'relplot', 'displot', 'catplot', 'lmplot',
                         'jointplot', 'pairplot', 'clustermap'}

    def seaborn(self, name: str, /, **kwargs) -> 'Chart':
        """
        EN: Draw any seaborn chart with this Chart's data, theme and chaining.
            Axes-level functions draw on the chart; figure-level ones (pairplot,
            jointplot, relplot, displot, catplot, lmplot, clustermap) replace the
            figure — the seaborn grid is then in self.sns_grid.
        FR: Trace n'importe quel graphique seaborn avec les données, le thème et le
            chaînage de ce Chart. Les fonctions « axes » dessinent sur le graphique ;
            les fonctions « figure » (pairplot, jointplot, relplot, displot, catplot,
            lmplot, clustermap) remplacent la figure — la grille seaborn est dans self.sns_grid.

        Args / Paramètres:
            name (str): EN/FR: Nom de la fonction seaborn ('violinplot', 'kdeplot'…).
            **kwargs: EN/FR: Arguments de la fonction seaborn (x, y, hue, palette…).

        Example / Exemple:
            Chart(df).seaborn('violinplot', x='variete', y='rendement', inner='quart')
            Chart(df).seaborn('relplot', x='dose', y='rendement', col='site', kind='line')
        """
        func = getattr(sns, name, None)
        if name.startswith('_') or not callable(func):
            raise ValueError(f"'{name}' n'est pas une fonction de tracé seaborn")
        self.chart_type = f'seaborn.{name}'
        kwargs.setdefault('data', self.data)
        if name in self._SNS_FIGURE_LEVEL:
            self._no_panel(name)
            # Taille : un figsize explicite (méthode, sinon Chart) l'emporte sur height/aspect
            if name == 'clustermap':
                size = None
                if self._figsize is not None:
                    kwargs.setdefault('figsize', self._figsize)
            else:
                size = kwargs.pop('figsize', None) or self._figsize
            plt.close(self.fig)
            self.sns_grid = func(**kwargs)
            self.fig = self.sns_grid.figure
            self.ax = (getattr(self.sns_grid, 'ax_heatmap', None) or getattr(self.sns_grid, 'ax_joint', None)
                       or self.sns_grid.axes.flat[0])
            if self._dpi:
                self.fig.set_dpi(self._dpi)
            if size is not None:
                self.fig.set_size_inches(size)
                self.tight_layout()   # la grille a été mise en page pour l'ancienne taille
        else:
            func(ax=self.ax, **kwargs)
        return self

    def kde(self, x: str, hue: Optional[str] = None, fill: bool = True, **kwargs) -> 'Chart':
        """EN: Kernel density estimate (seaborn.kdeplot). / FR: Densité lissée (kdeplot)."""
        return self.seaborn('kdeplot', x=x, hue=hue, fill=fill, **kwargs)

    def ecdf(self, x: str, hue: Optional[str] = None, **kwargs) -> 'Chart':
        """EN: Empirical cumulative distribution (seaborn.ecdfplot).
        FR: Fonction de répartition empirique (ecdfplot)."""
        return self.seaborn('ecdfplot', x=x, hue=hue, **kwargs)

    def strip(self, x: str, y: str, hue: Optional[str] = None, **kwargs) -> 'Chart':
        """EN: Jittered points per category (seaborn.stripplot).
        FR: Points dispersés par catégorie (stripplot)."""
        return self.seaborn('stripplot', x=x, y=y, hue=hue, **kwargs)

    def swarm(self, x: str, y: str, hue: Optional[str] = None, **kwargs) -> 'Chart':
        """EN: Non-overlapping points per category (seaborn.swarmplot).
        FR: Points sans chevauchement par catégorie (swarmplot)."""
        return self.seaborn('swarmplot', x=x, y=y, hue=hue, **kwargs)

    def boxen(self, x: str, y: str, hue: Optional[str] = None, **kwargs) -> 'Chart':
        """EN: Letter-value plot for large samples (seaborn.boxenplot).
        FR: Boîte à moustaches étendue, pour grands échantillons (boxenplot)."""
        return self.seaborn('boxenplot', x=x, y=y, hue=hue, **kwargs)

    def pointplot(self, x: str, y: str, hue: Optional[str] = None, **kwargs) -> 'Chart':
        """EN: Means with confidence intervals joined by lines (seaborn.pointplot).
        FR: Moyennes et intervalles de confiance reliés (pointplot)."""
        return self.seaborn('pointplot', x=x, y=y, hue=hue, **kwargs)

    def countplot(self, x: str, hue: Optional[str] = None, **kwargs) -> 'Chart':
        """EN: Count of observations per category (seaborn.countplot).
        FR: Effectifs par catégorie (countplot)."""
        return self.seaborn('countplot', x=x, hue=hue, **kwargs)

    def residplot(self, x: str, y: str, order: int = 1, **kwargs) -> 'Chart':
        """EN: Residuals of a polynomial regression (seaborn.residplot).
        FR: Résidus d'une régression polynomiale (residplot)."""
        return self.seaborn('residplot', x=x, y=y, order=order, **kwargs)

    def pairplot(self, vars: Optional[List[str]] = None, hue: Optional[str] = None,
                 corner: bool = False, **kwargs) -> 'Chart':
        """EN: Matrix of pairwise scatter plots and distributions (seaborn.pairplot).
        FR: Matrice de nuages de points deux à deux et distributions (pairplot)."""
        return self.seaborn('pairplot', vars=vars, hue=hue, corner=corner, **kwargs)

    def jointplot(self, x: str, y: str, hue: Optional[str] = None, kind: str = 'scatter',
                  **kwargs) -> 'Chart':
        """EN: Bivariate plot with marginal distributions (seaborn.jointplot).
        FR: Graphique bivarié avec distributions marginales (jointplot)."""
        return self.seaborn('jointplot', x=x, y=y, hue=hue, kind=kind, **kwargs)

    def relplot(self, x: str, y: str, hue: Optional[str] = None, col: Optional[str] = None,
                row: Optional[str] = None, kind: str = 'scatter', **kwargs) -> 'Chart':
        """
        EN: Grid of scatter or line plots, one panel per value of `col` / `row`
            (seaborn.relplot). Creates its own figure.
        FR: Grille de nuages de points ou de courbes, un panneau par modalité de `col` /
            `row` (seaborn.relplot). Crée sa propre figure.

        Args / Paramètres:
            col (str, optional): EN/FR: Colonne qui sépare les panneaux en colonnes.
            row (str, optional): EN/FR: Colonne qui sépare les panneaux en lignes.
            kind (str): EN/FR: 'scatter' (nuage) ou 'line' (courbe moyenne et intervalle de confiance).

        Example / Exemple:
            chart.relplot('dose', 'rendement', col='variete', kind='line')
        """
        return self.seaborn('relplot', x=x, y=y, hue=hue, col=col, row=row, kind=kind, **kwargs)

    def displot(self, x: str, hue: Optional[str] = None, col: Optional[str] = None,
                row: Optional[str] = None, kind: str = 'hist', **kwargs) -> 'Chart':
        """
        EN: Grid of distributions (histogram, density or ECDF), one panel per value of
            `col` / `row` (seaborn.displot). Creates its own figure.
        FR: Grille de distributions (histogramme, densité ou répartition), un panneau par
            modalité de `col` / `row` (seaborn.displot). Crée sa propre figure.

        Args / Paramètres:
            col (str, optional): EN/FR: Colonne qui sépare les panneaux en colonnes.
            row (str, optional): EN/FR: Colonne qui sépare les panneaux en lignes.
            kind (str): EN/FR: 'hist' (histogramme), 'kde' (densité) ou 'ecdf' (répartition).

        Example / Exemple:
            chart.displot('rendement', col='variete', kind='hist', kde=True)
        """
        return self.seaborn('displot', x=x, hue=hue, col=col, row=row, kind=kind, **kwargs)

    def catplot(self, x: str, y: Optional[str] = None, hue: Optional[str] = None,
                col: Optional[str] = None, row: Optional[str] = None, kind: str = 'strip',
                **kwargs) -> 'Chart':
        """
        EN: Grid of categorical plots (strip, swarm, box, violin, boxen, point, bar, count),
            one panel per value of `col` / `row` (seaborn.catplot). Creates its own figure.
        FR: Grille de graphiques par catégorie (points, essaim, boîtes, violons, boxen,
            moyennes, barres, effectifs), un panneau par modalité de `col` / `row`
            (seaborn.catplot). Crée sa propre figure.

        Args / Paramètres:
            col (str, optional): EN/FR: Colonne qui sépare les panneaux en colonnes.
            row (str, optional): EN/FR: Colonne qui sépare les panneaux en lignes.
            kind (str): EN/FR: 'strip', 'swarm', 'box', 'violin', 'boxen', 'point', 'bar' ou 'count'.

        Example / Exemple:
            chart.catplot('variete', 'rendement', col='bloc', kind='box')
        """
        return self.seaborn('catplot', x=x, y=y, hue=hue, col=col, row=row, kind=kind, **kwargs)

    def lmplot(self, x: str, y: str, hue: Optional[str] = None, col: Optional[str] = None,
               row: Optional[str] = None, order: int = 1, **kwargs) -> 'Chart':
        """
        EN: Grid of regressions with confidence band, one per group or panel
            (seaborn.lmplot). Creates its own figure.
        FR: Grille de régressions avec bande de confiance, une par groupe ou par panneau
            (seaborn.lmplot). Crée sa propre figure.

        Args / Paramètres:
            col (str, optional): EN/FR: Colonne qui sépare les panneaux en colonnes.
            row (str, optional): EN/FR: Colonne qui sépare les panneaux en lignes.
            order (int): EN/FR: Degré du polynôme ajusté (1 : droite, 2 : parabole).

        Example / Exemple:
            chart.lmplot('dose', 'rendement', hue='variete', order=2)
        """
        return self.seaborn('lmplot', x=x, y=y, hue=hue, col=col, row=row, order=order, **kwargs)
