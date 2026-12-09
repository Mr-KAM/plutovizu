"""Graphiques usuels : méthodes de Chart réunies dans BasicChartsMixin.

EN: Common charts — BasicChartsMixin, mixed into Chart.
"""
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..diagrams import _fit

if TYPE_CHECKING:
    from ..chart import Chart


class BasicChartsMixin:
    """Graphiques usuels / Common charts."""

    def line(self, x: str, y: Union[str, List[str]],
             marker: str = 'o', linewidth: float = 2,
             markersize: float = 6, alpha: float = 1.0,
             direct_labels: Union[bool, str] = False, value_format: str = '{:g}') -> 'Chart':
        """
        EN: Draw one or more line series against a common x-axis.
            Multiple y columns produce multiple lines, each labelled automatically.
        FR: Trace une ou plusieurs séries de lignes sur un axe x commun.
            Plusieurs colonnes y produisent plusieurs lignes, chacune étiquetée automatiquement.
            direct_labels=True : nom de chaque série dans une pastille posée sur sa courbe ;
            'end' : point et dernière valeur (value_format) au bout de chaque courbe.

        Args / Paramètres:
            x (str):
                EN: Column for the x-axis (dates, categories, numeric).
                FR: Colonne pour l'axe x (dates, catégories, numérique).
            y (Union[str, List[str]]):
                EN: One column name or a list of column names for the y-axis.
                FR: Un nom de colonne ou une liste de noms pour l'axe y.
            marker (str):
                EN: Marker symbol ('o', 's', '^', 'None'…). Default 'o'.
                FR: Symbole de marqueur ('o', 's', '^', 'None'…). Défaut 'o'.
            linewidth (float):
                EN: Stroke width. Default 2.
                FR: Épaisseur du trait. Défaut 2.
            markersize (float):
                EN: Marker diameter. Default 6.
                FR: Diamètre du marqueur. Défaut 6.
            alpha (float):
                EN: Opacity, 0–1. Default 1.0.
                FR: Opacité, 0–1. Défaut 1.0.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.line('date', ['ventes', 'profit'], marker='s', linewidth=1.5)
        """
        self.chart_type = 'line'
        if isinstance(y, str):
            y = [y]
        ends = []
        for i, col in enumerate(y):
            line, = self.ax.plot(self.data[x], self.data[col], marker=marker,
                                 linewidth=linewidth, markersize=markersize,
                                 alpha=alpha, label=col)
            s, c = self.data[[x, col]].dropna(), line.get_color()
            if direct_labels == 'end':
                self.ax.plot(*s.iloc[-1], 'o', color=c, markersize=6, zorder=4)
                ends.append([s[col].iloc[-1], s[x].iloc[-1], s[col].iloc[-1], c])
            elif direct_labels:          # ponytail: pastille à 55 %, 65 %… de la courbe
                px, py = s.iloc[min(int(len(s) * (0.55 + 0.1 * i)), len(s) - 1)]
                self.ax.text(px, py, col, color='white', fontweight='bold', ha='center',
                             va='center', zorder=5,
                             bbox=dict(boxstyle='round,pad=0.4', facecolor=c, edgecolor='none'))
        if ends:                         # valeurs finales écartées d'au moins une ligne de texte
            ends.sort(key=lambda e: e[0])
            y0, y1 = self.ax.get_ylim()
            sep = plt.rcParams['font.size'] * 1.3 * self.fig.dpi / 72 * (y1 - y0) \
                / (self.ax.get_window_extent().height * 0.8)
            for j in range(1, len(ends)):
                ends[j][0] = max(ends[j][0], ends[j - 1][0] + sep)
            for yy, xx, last, c in ends:
                text = value_format(last) if callable(value_format) else value_format.format(last)
                self.ax.annotate(text, (xx, yy), xytext=(8, 0),
                                 textcoords='offset points', va='center', color=c,
                                 fontweight='bold', annotation_clip=False)
        self._concise_dates(x)
        return self

    def bar(self, x: str, y: Union[str, List[str]], horizontal: bool = False,
            width: float = 0.8, alpha: float = 0.8,
            color: Optional[str] = None, stacked: bool = False,
            show_values: bool = False, value_format: str = '{:,.0f}') -> 'Chart':
        """
        EN: Draw a bar chart, vertical (default) or horizontal.
        FR: Trace un graphique en barres, vertical (défaut) ou horizontal.

        Args / Paramètres:
            x (str):
                EN: Column for bar labels (vertical) or values (horizontal).
                FR: Colonne des étiquettes (vertical) ou des valeurs (horizontal).
            y (str):
                EN: Column for bar heights (vertical) or labels (horizontal).
                FR: Colonne des hauteurs (vertical) ou des étiquettes (horizontal).
            horizontal (bool):
                EN: Draw bars horizontally (barh). Default False.
                FR: Tracer les barres horizontalement (barh). Défaut False.
            width (float):
                EN: Bar width fraction, 0–1. Default 0.8.
                FR: Largeur des barres en fraction, 0–1. Défaut 0.8.
            alpha (float):
                EN: Opacity, 0–1. Default 0.8.
                FR: Opacité, 0–1. Défaut 0.8.
            color (str, optional):
                EN: Bar fill color, or a list (one colour per bar).
                FR: Couleur de remplissage, ou une liste (une couleur par barre).

        Returns / Retourne:
            Chart: self

            stacked (bool):
                EN: With several y columns: stack them instead of grouping side by side.
                FR: Avec plusieurs colonnes y : les empiler au lieu de les grouper.
            show_values (bool):
                EN: Write each value on its bar. / FR: Écrit la valeur sur chaque barre.
            value_format (str):
                EN/FR: Format des valeurs affichées. Défaut '{:,.0f}'.

        Example / Exemple:
            chart.bar('categorie', 'ventes', color='steelblue', show_values=True)
            chart.bar('categorie', 'ventes', horizontal=True)
            chart.bar('annee', ['usa', 'chine', 'japon'], stacked=True)   # barres empilées
            chart.bar('mois', ['usa', 'chine'])                           # barres groupées
        """
        self.chart_type = 'bar'
        ys = [y] if isinstance(y, str) else list(y)
        draw = self.ax.barh if horizontal else self.ax.bar
        if len(ys) == 1:  # une série : positions d'origine (catégories, nombres, dates)
            bars = draw(self.data[x], self.data[ys[0]], width, alpha=alpha,
                        color=color or self._palette()[0])
            if show_values:
                self.ax.bar_label(bars, fmt=value_format, padding=3, fontsize=9)
            return self
        pos = np.arange(len(self.data))
        bottom = np.zeros(len(self.data))
        for j, (col, c) in enumerate(zip(ys, self._palette() * 10)):
            vals = self.data[col].to_numpy(dtype=float)
            if stacked:
                offs, w = pos, width
                extra = {'left' if horizontal else 'bottom': bottom.copy()}
            else:
                w = width / len(ys)
                offs, extra = pos - width / 2 + w * (j + 0.5), {}
            bars = draw(offs, vals, w, alpha=alpha, color=c, label=col, **extra)
            if show_values:
                self.ax.bar_label(bars, fmt=value_format, fontsize=8,
                                  label_type='center' if stacked else 'edge',
                                  padding=0 if stacked else 2)
            bottom += np.nan_to_num(vals)
        (self.ax.set_yticks if horizontal else self.ax.set_xticks)(
            pos, self.data[x].astype(str).tolist())
        self.ax.legend()
        return self

    def scatter(self, x: str, y: str, size: Union[str, float] = 50,
                color: Optional[str] = None, alpha: float = 0.7,
                marker: str = 'o') -> 'Chart':
        """
        EN: Draw a scatter plot with optional bubble sizing and color encoding.
        FR: Trace un nuage de points avec dimensionnement et encodage couleur optionnels.

        Args / Paramètres:
            x (str):
                EN: Column for x-axis positions.
                FR: Colonne pour les positions sur l'axe x.
            y (str):
                EN: Column for y-axis positions.
                FR: Colonne pour les positions sur l'axe y.
            size (Union[str, float]):
                EN: Column name to size bubbles by, or a fixed numeric size. Default 50.
                FR: Nom de colonne pour dimensionner les bulles, ou taille numérique fixe. Défaut 50.
            color (str, optional):
                EN: Column name for color encoding, or a fixed color string.
                FR: Nom de colonne pour l'encodage couleur, ou chaîne de couleur fixe.
            alpha (float):
                EN: Opacity, 0–1. Default 0.7.
                FR: Opacité, 0–1. Défaut 0.7.
            marker (str):
                EN: Marker symbol. Default 'o'.
                FR: Symbole de marqueur. Défaut 'o'.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.scatter('temperature', 'visiteurs', size='ventes', alpha=0.6)
        """
        self.chart_type = 'scatter'
        sizes = self.data[size] if isinstance(size, str) else size
        colors = self.data[color] if isinstance(color, str) else color
        self.ax.scatter(self.data[x], self.data[y], s=sizes, c=colors,
                        alpha=alpha, marker=marker)
        return self

    def histogram(self, column: str, bins: Union[int, str] = 30,
                  alpha: float = 0.7, color: str = None,
                  density: bool = False, edgecolor: Optional[str] = None,
                  hue: Optional[str] = None, order: Optional[List] = None, log: bool = False,
                  smooth: bool = False) -> 'Chart':
        """
        EN: Draw a histogram of the distribution of a single column.
        FR: Trace un histogramme de la distribution d'une seule colonne.
            hue : barres empilées par groupe (couleurs du thème ou set_colors, ordre `order`) ;
            log : classes de largeur égale en échelle logarithmique (prix, surfaces…) ;
            smooth : courbe lissée (densité à noyau) à l'échelle des effectifs.

        Args / Paramètres:
            column (str):
                EN: Column whose values are binned.
                FR: Colonne dont les valeurs sont regroupées en classes.
            bins (Union[int, str]):
                EN: Number of bins or binning strategy ('auto', 'fd', 'scott'…). Default 30.
                FR: Nombre de classes ou stratégie de regroupement. Défaut 30.
            alpha (float):
                EN: Opacity. Default 0.7.
                FR: Opacité. Défaut 0.7.
            color (str, optional):
                EN: Bar fill color.
                FR: Couleur de remplissage.
            density (bool):
                EN: Normalize so the area sums to 1. Default False.
                FR: Normalise pour que l'aire totale vaille 1. Défaut False.
            edgecolor (str):
                EN: Bar border color. Default: theme.
                FR: Couleur des bordures de barres. Défaut : thème.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.histogram('salaire', bins=50, density=True, color='steelblue')
            chart.histogram('prix', bins=40, log=True, hue='classe', smooth=True)
        """
        self.chart_type = 'histogram'
        values = self.data[column].dropna()
        t = np.log10 if log else (lambda v: v)              # espace où les classes sont égales
        edges = np.histogram_bin_edges(t(values), bins)
        edges = 10 ** edges if log else edges
        if hue:
            groups = order or list(dict.fromkeys(self.data[hue].dropna()))
            sets = [self.data.loc[self.data[hue] == g, column].dropna() for g in groups]
            self.ax.hist(sets, bins=edges, stacked=True, label=[str(g) for g in groups],
                         color=color or self._palette()[:len(groups)], alpha=alpha,
                         density=density, edgecolor=edgecolor)
        else:
            self.ax.hist(values, bins=edges, alpha=alpha, color=color, density=density,
                         edgecolor=edgecolor)
        if log:
            self.ax.set_xscale('log')
        if smooth:
            from scipy.stats import gaussian_kde
            v = t(values.to_numpy(float))
            grid = np.linspace(v.min(), v.max(), 400)
            # ponytail: density + log donne une échelle approchée (densité par décade)
            scale = 1 if density else len(v) * (t(edges[1]) - t(edges[0]))
            self.ax.plot(10 ** grid if log else grid, gaussian_kde(v)(grid) * scale,
                         color=plt.rcParams['text.color'], lw=1.5, zorder=3)
        return self

    def boxplot(self, columns: Union[str, List[str]],
                vert: bool = True, patch_artist: bool = True) -> 'Chart':
        """
        EN: Draw a box-and-whisker plot for one or more numeric columns.
            Shows median, IQR, and outliers.
        FR: Trace un diagramme en boîte pour une ou plusieurs colonnes numériques.
            Affiche la médiane, l'IQR et les valeurs aberrantes.

        Args / Paramètres:
            columns (Union[str, List[str]]):
                EN: Column name or list of column names to plot.
                FR: Nom de colonne ou liste de noms de colonnes à tracer.
            vert (bool):
                EN: Vertical orientation. Default True.
                FR: Orientation verticale. Défaut True.
            patch_artist (bool):
                EN: Fill boxes with color. Default True.
                FR: Remplir les boîtes avec une couleur. Défaut True.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.boxplot(['ventes', 'profit', 'coût'], vert=False)
        """
        self.chart_type = 'boxplot'
        if isinstance(columns, str):
            columns = [columns]
        data_to_plot = [self.data[col].dropna() for col in columns]
        orientation = 'vertical' if vert else 'horizontal'
        self.ax.boxplot(data_to_plot, tick_labels=columns,
                        orientation=orientation, patch_artist=patch_artist)
        return self

    def pie(self, column: str, labels: Optional[str] = None,
            autopct: str = '%1.1f%%', startangle: float = 90,
            explode: Optional[List[float]] = None) -> 'Chart':
        """
        EN: Draw a pie chart showing proportional composition.
        FR: Trace un graphique circulaire (camembert) montrant la composition proportionnelle.

        Args / Paramètres:
            column (str):
                EN: Column with numeric slice sizes.
                FR: Colonne contenant les tailles de secteurs (numériques).
            labels (str, optional):
                EN: Column to use as slice labels. Falls back to DataFrame index.
                FR: Colonne utilisée comme étiquettes. Utilise l'index par défaut.
            autopct (str):
                EN: Printf-style format string for percentage labels. Default '%1.1f%%'.
                FR: Format de chaîne de style printf pour les pourcentages. Défaut '%1.1f%%'.
            startangle (float):
                EN: Angle in degrees for the first slice. Default 90 (12 o'clock).
                FR: Angle en degrés pour le premier secteur. Défaut 90 (12 heures).
            explode (List[float], optional):
                EN: Fractional offset to pull each slice outward (0 = no offset).
                FR: Décalage fractionnaire pour extraire chaque secteur (0 = pas de décalage).

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.pie('part', labels='region', explode=[0.05, 0, 0, 0])
        """
        self.chart_type = 'pie'
        labels_data = self.data[labels] if labels else self.data.index
        self.ax.pie(self.data[column], labels=labels_data, autopct=autopct,
                    startangle=startangle, explode=explode)
        self.ax.axis('equal')
        return self

    def heatmap(self, annot: bool = True, cmap: Optional[str] = None,
                fmt: str = '.2f', cbar: bool = True) -> 'Chart':
        """
        EN: Draw a correlation heatmap from all numeric columns in the DataFrame.
            Cells are coloured by Pearson correlation coefficient (–1 to +1).
        FR: Trace une carte de chaleur des corrélations à partir de toutes les colonnes
            numériques du DataFrame. Les cellules sont colorées selon le coefficient de
            corrélation de Pearson (–1 à +1).

        Args / Paramètres:
            annot (bool):
                EN: Annotate each cell with its numeric value. Default True.
                FR: Annoter chaque cellule avec sa valeur numérique. Défaut True.
            cmap (str):
                EN: Colormap name. Default 'viridis'.
                FR: Nom du colormap. Défaut 'viridis'.
            fmt (str):
                EN: Python format string for cell values. Default '.2f'.
                FR: Chaîne de format pour les valeurs des cellules. Défaut '.2f'.
            cbar (bool):
                EN: Show the colorbar scale. Default True.
                FR: Afficher l'échelle de couleur. Défaut True.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.heatmap(cmap='coolwarm', fmt='.1f')
        """
        self.chart_type = 'heatmap'
        corr = self.data.select_dtypes(include=[np.number]).corr()
        # Défaut : échelle divergente tirée du thème (2e couleur ← fond → 1re couleur), centrée sur 0
        im = self.ax.imshow(corr, cmap=cmap or self._diverging_cmap(), vmin=-1, vmax=1,
                            aspect='auto')
        if annot:
            for i in range(len(corr)):
                for j in range(len(corr)):
                    value = corr.iloc[i, j]
                    self.ax.text(j, i, format(value, fmt), ha='center', va='center',
                                 fontsize=9, color=self._ink_on(im.cmap(im.norm(value))))
        self.ax.set_xticks(range(len(corr)), corr.columns, rotation=30, ha='right')
        self.ax.set_yticks(range(len(corr)), corr.columns)
        self.ax.grid(False)
        if cbar:
            self._colorbar(im, 'Corrélation (r)')
        return self

    def area(self, x: str, y: Union[str, List[str]],
             alpha: float = 0.7, stacked: bool = False) -> 'Chart':
        """
        EN: Draw an area chart — optionally stacked.
            Stacked mode uses ax.stackplot; non-stacked fills each series independently.
        FR: Trace un graphique en aire — optionnellement empilé.
            Le mode empilé utilise ax.stackplot; sinon chaque série est remplie indépendamment.

        Args / Paramètres:
            x (str):
                EN: Column for the x-axis.
                FR: Colonne pour l'axe x.
            y (Union[str, List[str]]):
                EN: One or more columns to fill.
                FR: Une ou plusieurs colonnes à remplir.
            alpha (float):
                EN: Fill opacity. Default 0.7.
                FR: Opacité du remplissage. Défaut 0.7.
            stacked (bool):
                EN: Stack areas cumulatively. Default False.
                FR: Empiler les aires cumulativement. Défaut False.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.area('année', ['rock', 'pop', 'jazz'], stacked=True)
        """
        self.chart_type = 'area'
        if isinstance(y, str):
            y = [y]
        if stacked:
            self.ax.stackplot(self.data[x], *[self.data[col] for col in y],
                              labels=y, alpha=alpha)
        else:
            for col in y:
                self.ax.fill_between(self.data[x], self.data[col], alpha=alpha, label=col)
        self._concise_dates(x)
        return self

    def violin(self, columns: Union[str, List[str]]) -> 'Chart':
        """
        EN: Draw violin plots showing the KDE-estimated distribution of one or more columns.
            Wider sections indicate higher data density.
        FR: Trace des graphiques en violon montrant la distribution estimée par KDE
            d'une ou plusieurs colonnes. Les sections plus larges indiquent une densité plus élevée.

        Args / Paramètres:
            columns (Union[str, List[str]]):
                EN: Column name or list of column names.
                FR: Nom de colonne ou liste de noms de colonnes.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.violin(['notes_maths', 'notes_sciences', 'notes_arts'])
        """
        self.chart_type = 'violin'
        if isinstance(columns, str):
            columns = [columns]
        data_to_plot = [self.data[col].dropna() for col in columns]
        self.ax.violinplot(data_to_plot, positions=range(1, len(columns) + 1))
        self.ax.set_xticks(range(1, len(columns) + 1))
        self.ax.set_xticklabels(columns)
        return self

    def lollipop(self, x: str, y: str, group: str,
                 colors: Dict[str, str], order: Optional[List[str]] = None,
                 shift_step: float = 0.2) -> 'Chart':
        """
        EN: Draw a grouped lollipop (bubble + stem) chart.
            Aggregates y (sum) per (x, group) pair, then draws a sized bubble
            and a dashed vertical stem for each group, offset horizontally
            so groups side-by-side don't overlap.
        FR: Trace un graphique lollipop groupé (bulle + tige).
            Agrège y (somme) par paire (x, groupe), puis trace une bulle dimensionnée
            et une tige verticale pointillée par groupe, décalées horizontalement
            pour que les groupes adjacents ne se chevauchent pas.

        Args / Paramètres:
            x (str):
                EN: Column for the x-axis (e.g. year).
                FR: Colonne pour l'axe x (ex. année).
            y (str):
                EN: Column to aggregate by sum (used for bubble height and size).
                FR: Colonne à agréger par somme (utilisée pour la hauteur et la taille de la bulle).
            group (str):
                EN: Column defining the groups (one bubble series per value).
                FR: Colonne définissant les groupes (une série de bulles par valeur).
            colors (Dict[str, str]):
                EN: Mapping {group_value: color_string}.
                FR: Correspondance {valeur_groupe: chaîne_couleur}.
            order (List[str], optional):
                EN: Display order of group values.
                FR: Ordre d'affichage des valeurs de groupe.
            shift_step (float):
                EN: Horizontal offset between consecutive groups. Default 0.2.
                FR: Décalage horizontal entre groupes consécutifs. Défaut 0.2.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            couleurs = {'hurricane': '#fcbf49', 'tropical storm': '#d62828'}
            chart.lollipop('year', 'n', 'status', colors=couleurs,
                           order=['tropical storm', 'hurricane'])
        """
        self.chart_type = 'lollipop'
        x_vals = np.sort(self.data[x].unique())
        groups = [g for g in order if g in self.data[group].unique()] \
            if order else list(self.data[group].unique())
        shift_start = -(len(groups) - 1) * shift_step / 2
        for i, g in enumerate(groups):
            offset = shift_start + i * shift_step
            counts = [self.data[(self.data[x] == xv) & (self.data[group] == g)][y].sum()
                      for xv in x_vals]
            counts = np.array(counts)
            color = colors.get(g)
            self.ax.scatter(x_vals + offset, counts, s=counts, color=color, label=g)
            self.ax.vlines(x_vals + offset, ymin=0, ymax=counts,
                           linestyle='--', linewidth=1, color=color)
        return self

    def radar(self, columns: List[str], group: Optional[str] = None,
              alpha: float = 0.25) -> 'Chart':
        """
        EN: Draw a spider/radar chart to compare multivariate profiles.
            Each column becomes one spoke; values are plotted on a polar axis.
            When a group column is provided, one filled polygon is drawn per group
            using the mean of each metric within that group.
        FR: Trace un graphique radar (toile d'araignée) pour comparer des profils multivariés.
            Chaque colonne devient un rayon; les valeurs sont tracées sur un axe polaire.
            Quand une colonne de groupe est fournie, un polygone rempli est tracé par groupe
            en utilisant la moyenne de chaque métrique au sein du groupe.

        Args / Paramètres:
            columns (List[str]):
                EN: Numeric columns to use as radar spokes.
                FR: Colonnes numériques utilisées comme rayons du radar.
            group (str, optional):
                EN: Column for grouping rows into separate polygons.
                FR: Colonne pour regrouper les lignes en polygones séparés.
            alpha (float):
                EN: Fill opacity. Default 0.25.
                FR: Opacité du remplissage. Défaut 0.25.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.radar(['vitesse', 'endurance', 'force', 'agilité'], group='equipe')
        """
        self.chart_type = 'radar'
        self.fig.clear()
        self.ax = self.fig.add_subplot(111, polar=True)
        n = len(columns)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
        angles += angles[:1]
        groups = self.data[group].unique() if group else [None]
        for g in groups:
            subset = self.data[self.data[group] == g] if g is not None else self.data
            values = subset[columns].mean().tolist()
            values += values[:1]
            self.ax.plot(angles, values, linewidth=2,
                         label=str(g) if g is not None else None)
            self.ax.fill(angles, values, alpha=alpha)
        self.ax.set_xticks(angles[:-1])
        self.ax.set_xticklabels(columns)
        return self

    def waterfall(self, x: str, y: str,
                  positive_color: Optional[str] = None,
                  negative_color: Optional[str] = None) -> 'Chart':
        """
        EN: Draw a waterfall chart showing the cumulative effect of sequential values.
            Bars are stacked from the running total: positive values extend upward,
            negative values extend downward. A zero baseline is drawn for reference.
        FR: Trace un graphique en cascade montrant l'effet cumulatif de valeurs séquentielles.
            Les barres s'empilent à partir du total courant : les valeurs positives s'étendent
            vers le haut, les valeurs négatives vers le bas. Une ligne de base zéro est tracée.

        Args / Paramètres:
            x (str):
                EN: Column with category or period labels.
                FR: Colonne avec les étiquettes de catégories ou de périodes.
            y (str):
                EN: Column with incremental values (positive or negative).
                FR: Colonne avec les valeurs incrémentielles (positives ou négatives).
            positive_color (str):
                EN: Bar color for positive increments. Default 'steelblue'.
                FR: Couleur des barres pour les incréments positifs. Défaut 'steelblue'.
            negative_color (str):
                EN: Bar color for negative increments. Default 'salmon'.
                FR: Couleur des barres pour les incréments négatifs. Défaut 'salmon'.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.waterfall('mois', 'delta_revenu', positive_color='green',
                            negative_color='crimson')
        """
        self.chart_type = 'waterfall'
        palette = self._palette()  # défaut : 1re couleur du thème = hausse, 2e = baisse
        positive_color = positive_color or palette[0]
        negative_color = negative_color or palette[1 % len(palette)]
        values = self.data[y].tolist()
        running = 0
        bottoms, heights, colors = [], [], []
        for v in values:
            bottoms.append(running if v >= 0 else running + v)
            heights.append(abs(v))
            colors.append(positive_color if v >= 0 else negative_color)
            running += v
        self.ax.bar(self.data[x].tolist(), heights, bottom=bottoms, color=colors)
        self.ax.axhline(0, color=plt.rcParams['axes.labelcolor'], linewidth=0.8)
        return self

    def bump(self, x: str, y: str, group: str, linewidth: float = 2.5, markersize: float = 8,
             values: bool = False, curve_force: float = 0.5,
             highlight: Optional[List] = None, end_labels: bool = True,
             ordinal: bool = False) -> 'Chart':
        """
        EN: Bump chart (bumplot): evolution of rankings over time with smooth Bézier curves;
            rank 1 at the top. `y` holds ranks (1 = best), or raw values with values=True
            (highest value = rank 1, computed at each x). `highlight` emphasises some groups
            (others greyed), `end_labels` writes the names at the end of the lines.
            Ranks in `chart.ranks` (one row per x, one column per group).
        FR: Graphique de classement (bump chart, avec bumplot) : évolution des rangs dans le
            temps en courbes de Bézier lissées ; rang 1 en haut. `y` contient des rangs
            (1 = premier), ou des valeurs brutes avec values=True (plus forte valeur = rang 1,
            calculé à chaque x). `highlight` met en avant certains groupes (les autres en
            gris), `end_labels` écrit les noms au bout des lignes. Rangs dans `chart.ranks`
            (une ligne par x, une colonne par groupe).

        Args / Paramètres:
            x (str): EN/FR: Colonne des périodes (années, saisons, journées…).
            y (str): EN/FR: Colonne des rangs (1 = premier), ou des valeurs avec values=True.
            group (str): EN/FR: Colonne des éléments classés (une ligne par élément).
            linewidth (float): EN/FR: Épaisseur des courbes.
            markersize (float): EN/FR: Diamètre des points (points).
            values (bool): EN/FR: `y` contient des valeurs : le rang est calculé à chaque x (plus forte = 1).
            curve_force (float): EN/FR: Courbure des liaisons, de 0 (segments droits) à 1 (paliers plats et transitions raides) ; 0.5 = sigmoïde douce.
            highlight (list, optional): EN/FR: Groupes mis en couleur ; les autres passent en gris clair.
            end_labels (bool): EN/FR: Écrit le nom de chaque groupe au bout de sa ligne (à la place de la légende).
            ordinal (bool): EN/FR: Rangs écrits « 1er, 2e, 3e… » sur l'axe vertical.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.bump('saison', 'classement', 'equipe')
            chart.bump('annee', 'production', 'pays', values=True, highlight=['Sénégal'])
        """
        from bumplot import bumplot
        if not 0 <= curve_force <= 1:
            raise ValueError('curve_force doit être compris entre 0 et 1 (au-delà, les courbes font des boucles)')
        self.chart_type = 'bump'
        wide = self.data.pivot_table(index=x, columns=group, values=y, aggfunc='first', sort=True)
        if wide.isna().any().any():
            missing = wide.columns[wide.isna().any()].tolist()
            raise ValueError(f'Valeur manquante pour certaines périodes : {missing} '
                             '(un bump chart demande une valeur par groupe et par période)')
        names = [str(c) for c in wide.columns]
        wide.columns = names
        # bumplot classe par valeurs décroissantes : pour des rangs (1 = premier), on inverse
        table = (wide if values else -wide).reset_index()
        palette = self._palette()
        muted = mcolors.to_hex(mcolors.to_rgba(plt.rcParams['axes.labelcolor'], 0.35), keep_alpha=True)
        if highlight is not None:
            unknown = set(map(str, highlight)) - set(names)
            if unknown:
                raise ValueError(f'highlight : groupes inconnus {sorted(unknown)}')
            focus = [n for n in names if n in set(map(str, highlight))]
            colors = [palette[focus.index(n) % len(palette)] if n in focus else muted for n in names]
            columns = [(n, {'zorder': 3 if n in focus else 2}) for n in names]
        else:
            focus, colors, columns = names, [palette[k % len(palette)] for k in range(len(names))], names
        _, artists = bumplot(x, columns, table, curve_force=curve_force, colors=colors, ax=self.ax,
                             plot_kwargs={'linewidth': linewidth},
                             scatter_kwargs={'s': markersize ** 2, 'zorder': 4,
                                             'edgecolor': plt.rcParams['axes.facecolor'],
                                             'linewidth': 1.2})
        self.ranks = wide.rank(axis=1, ascending=False, method='first').astype(int) if values \
            else wide.astype(int)
        if ordinal:
            ticks = self.ax.get_yticks()
            self.ax.set_yticks(ticks, [f'{int(t)}{"er" if int(t) == 1 else "e"}' for t in ticks])
        self.ax.grid(False)
        if end_labels:
            ink = plt.rcParams['axes.labelcolor']
            for name, color in zip(names, colors):
                px, py = artists[name][1].get_offsets()[-1]
                self.ax.annotate(name, (px, py), xytext=(10, 0), textcoords='offset points',
                                 va='center', fontsize=9, color=color if name in focus else ink,
                                 fontweight='bold' if highlight is not None and name in focus
                                 else 'normal', annotation_clip=False)
            self.ax.margins(x=0.04)
            for side in ('top', 'right'):
                self.ax.spines[side].set_visible(False)
        else:
            self.ax.legend(title=group, loc='center left', bbox_to_anchor=(1.01, 0.5))
        return self

    def ridgeline(self, value_col: str, group_col: str,
                  overlap: float = 1.5, alpha: float = 0.7) -> 'Chart':
        """
        EN: Draw a ridgeline (Joy) plot — overlapping KDE distributions, one per group.
            Groups are stacked vertically with a configurable overlap. Requires scipy.
        FR: Trace un graphique à crêtes (Joy plot) — distributions KDE superposées, une par groupe.
            Les groupes sont empilés verticalement avec un chevauchement configurable. Nécessite scipy.

        Args / Paramètres:
            value_col (str):
                EN: Numeric column whose distribution is estimated per group.
                FR: Colonne numérique dont la distribution est estimée par groupe.
            group_col (str):
                EN: Categorical column defining groups (one ridge per unique value).
                FR: Colonne catégorielle définissant les groupes (une crête par valeur unique).
            overlap (float):
                EN: Height of the tallest ridge, in rows (1 = touches the row above).
                    Densities share one scale, whatever the units of value_col. Default 1.5.
                FR: Hauteur de la plus haute crête, en lignes (1 = touche la ligne du dessus).
                    Toutes les densités partagent une échelle, quelles que soient les unités. Défaut 1.5.
            alpha (float):
                EN: Fill opacity. Default 0.7.
                FR: Opacité du remplissage. Défaut 0.7.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.ridgeline('salaire', 'secteur', overlap=2.0, alpha=0.6)
        """
        from scipy.stats import gaussian_kde
        self.chart_type = 'ridgeline'
        groups = list(self.data[group_col].dropna().unique())
        values = self.data[value_col].dropna()
        pad = 0.05 * (values.max() - values.min())
        x_range = np.linspace(values.min() - pad, values.max() + pad, 300)
        densities = {}
        for g in groups:
            vals = self.data.loc[self.data[group_col] == g, value_col].dropna().values
            if len(vals) >= 2 and np.ptp(vals) > 0:
                densities[g] = gaussian_kde(vals)(x_range)
        if not densities:
            raise ValueError("ridgeline demande au moins un groupe d'au moins 2 valeurs distinctes")
        # Densités brutes en unités de value_col (ex. 4e-5 par € pour des salaires) :
        # même échelle pour toutes, la plus haute crête montant à `overlap` lignes.
        scale = overlap / max(d.max() for d in densities.values())
        palette = self._palette()
        edge = plt.rcParams['axes.facecolor']
        n = len(groups)
        for i, g in enumerate(groups):
            if g not in densities:
                continue
            offset = n - 1 - i                      # premier groupe en haut
            curve = densities[g] * scale + offset
            z = 2 * i                               # chaque crête passe devant celle du dessus
            self.ax.fill_between(x_range, offset, curve, alpha=alpha, linewidth=0,
                                 color=palette[i % len(palette)], label=str(g), zorder=z)
            self.ax.plot(x_range, curve, color=edge, linewidth=1, zorder=z + 1)
        self.ax.set_yticks(np.arange(n)[::-1], [str(g) for g in groups])
        self.ax.set_ylim(-0.2, n - 1 + overlap + 0.2)
        self.ax.set_xlabel(value_col)
        self.ax.grid(False, axis='y')
        return self

    def waffle(self, group: str, value: Optional[str] = None, x: Optional[str] = None,
               unit: float = 1, columns: int = 10, order: Optional[List[str]] = None,
               colors: Optional[Dict[str, str]] = None, gap: float = 0.12,
               rounding: float = 0.12, totals: bool = True,
               direct_labels: bool = False) -> 'Chart':
        """
        EN: Waffle chart: one square per `unit`, coloured by group. Without `x`, a single grid
            (part of a whole); with `x` (years, sites…), one column of squares per value of
            x, groups stacked — the y-axis then reads in the data's units. Table in
            self.waffle_table.
        FR: Graphique en gaufre : un carré par `unit`, coloré par groupe. Sans `x`, une seule
            grille (part d'un tout) ; avec `x` (années, sites…), une colonne de carrés par
            modalité de x, groupes empilés — l'axe y se lit alors dans l'unité des données.
            Tableau dans self.waffle_table.

        Args / Paramètres:
            group (str): EN/FR: Colonne des groupes (couleurs).
            value (str, optional): EN/FR: Quantités ; sans elle, chaque ligne compte 1.
            x (str, optional): EN/FR: Une colonne de carrés par modalité (années…).
            unit (float): EN/FR: Valeur d'un carré. Défaut 1.
            columns (int): EN/FR: Carrés par rangée. Défaut 10.
            order (list, optional): EN/FR: Ordre des groupes, du bas vers le haut (défaut : du
                plus grand au plus petit).
            colors (dict, optional): EN/FR: {groupe: couleur}.
            gap (float): EN/FR: Espace entre carrés (fraction d'un carré). Défaut 0.12.
            rounding (float): EN/FR: Arrondi des coins (fraction d'un carré) ; 0 : carrés vifs.
            totals (bool): EN/FR: Total au-dessus de chaque colonne (avec x).
            direct_labels (bool): EN/FR: Noms des groupes à droite de la dernière colonne,
                à la place de la légende.

        Example / Exemple:
            Chart(df).waffle('culture', 'surface', unit=10)
            Chart(adoptions).waffle('animal', 'n', x='annee', unit=5, direct_labels=True)
        """
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import FancyBboxPatch, Rectangle
        self.chart_type = 'waffle'
        d = self.data
        v = d[value].astype(float).to_numpy() if value else np.ones(len(d))
        keys = d[x].to_numpy() if x else np.full(len(d), '')
        table = (pd.DataFrame({'x': keys, 'g': d[group].astype(str).to_numpy(), 'v': v})
                 .groupby(['x', 'g'])['v'].sum())
        groups = order or table.groupby(level='g').sum().sort_values(ascending=False).index.tolist()
        xs = list(dict.fromkeys(table.index.get_level_values('x')))
        palette = self._palette()
        color = {g: (colors or {}).get(g, palette[i % len(palette)]) for i, g in enumerate(groups)}
        h = columns * unit if x else 1.0          # hauteur d'une rangée (unités des données)
        step = columns + max(2, columns // 4)      # d'une colonne de carrés à la suivante
        sign = 1 if x else -1                      # gaufre seule : remplie de haut en bas
        cells = {g: [] for g in groups}
        rows, mid, max_cells = [], {}, 0
        for i, k in enumerate(xs):
            n0 = 0
            for g in groups:
                val = float(table.get((k, g), 0.0))
                n = int(round(val / unit))
                for c in range(n0, n0 + n):
                    r, col = divmod(c, columns)
                    cells[g].append((i * step + col, sign * r * h))
                if i == len(xs) - 1 and n:
                    mid[g] = ((n0 + n0 + n - 1) / 2) // columns
                rows.append({x or 'x': k, group: g, 'valeur': val, 'cases': n})
                n0 += n
            max_cells = max(max_cells, n0)
            if x and totals:
                tot = table[k].sum()
                self.ax.text(i * step, (np.ceil(n0 / columns) + 0.6) * h,
                             f'{tot:.0f}' if float(tot).is_integer() else f'{tot:g}',
                             ha='left', va='bottom', fontweight='bold', fontstyle='italic')
        for g in groups:
            patches = [FancyBboxPatch((cx + gap / 2, cy + gap * h / 2), 1 - gap, h * (1 - gap),
                                      boxstyle=f'round,pad=0,rounding_size={rounding}',
                                      mutation_aspect=h) if rounding else
                       Rectangle((cx + gap / 2, cy + gap * h / 2), 1 - gap, h * (1 - gap))
                       for cx, cy in cells[g]]
            self.ax.add_collection(PatchCollection(patches, facecolor=color[g], edgecolor='none'))
            if not direct_labels:                  # pastille de légende de la couleur du groupe
                self.ax.add_patch(Rectangle((0, 0), 0, 0, color=color[g], label=g))
        n_rows = max_cells / columns
        right = (len(xs) - 1) * step + columns
        if x:
            # ponytail: aspect 'box' ici (datalim élargirait y sous 0) : la hauteur suit les cases
            self.ax.set_xlim(-0.5, right + 0.5)
            self.ax.set_ylim(0, (np.ceil(n_rows) + 2.2) * h)
            self.ax.set_aspect(1 / h)
            self.ax.set_xticks([i * step + columns / 2 for i in range(len(xs))],
                               [str(k) for k in xs])
            self.ax.tick_params(axis='x', length=0)
            self.ax.grid(False)
        else:
            _fit(self.ax, -0.5, right + 0.5, -np.ceil(n_rows) * h, h, 1 / h)
            self.ax.set_axis_off()
        if direct_labels:
            self.ax.apply_aspect()                 # limites finales (élargies selon figsize)
            y = sorted(((mid[g] + 0.5) * h * sign, g) for g in groups if g in mid)
            # Écart minimal : une ligne de texte, convertie en unités de l'axe y
            px = plt.rcParams['font.size'] * 1.5 * self.fig.dpi / 72
            sep = px * np.ptp(self.ax.get_ylim()) / (self.ax.get_window_extent().height * 0.8)
            for j in range(1, len(y)):             # étiquettes sans chevauchement
                if y[j][0] - y[j - 1][0] < sep:
                    y[j] = (y[j - 1][0] + sep, y[j][1])
            for yy, g in y:
                self.ax.text(right + 0.8, yy, g, color=color[g], va='center', ha='left',
                             fontweight='bold')
        elif len(groups) > 1:
            self.ax.legend()
        self.waffle_table = pd.DataFrame(rows)
        return self

    def treemap(self, values: str, labels: Optional[str] = None,
                alpha: float = 0.9, show_values: bool = True,
                value_format: str = '{:,.0f}') -> 'Chart':
        """
        EN: Draw a treemap — nested rectangles sized by a numeric column.
            Requires the ``squarify`` package (installed automatically with uv).
        FR: Trace une carte arborescente (treemap) — rectangles imbriqués dimensionnés
            par une colonne numérique. Nécessite le paquet ``squarify``.

        Args / Paramètres:
            values (str):
                EN: Column with positive numeric sizes (determines rectangle area).
                FR: Colonne avec des tailles numériques positives (détermine l'aire du rectangle).
            labels (str, optional):
                EN: Column for text labels inside each rectangle.
                FR: Colonne pour les étiquettes textuelles à l'intérieur de chaque rectangle.
            alpha (float):
                EN: Fill opacity. Default 0.8.
                FR: Opacité du remplissage. Défaut 0.8.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.treemap('chiffre_affaires', labels='departement')
        """
        try:
            import squarify
        except ImportError:
            raise ImportError("treemap requires squarify: uv add squarify")
        self.chart_type = 'treemap'
        d = self.data[self.data[values] > 0].sort_values(values, ascending=False)
        names = d[labels].astype(str).tolist() if labels else [''] * len(d)
        W, H = 100.0, 100.0
        rects = squarify.squarify(squarify.normalize_sizes(d[values].tolist(), W, H), 0, 0, W, H)
        palette = self._palette()
        # Couleurs du thème, séparateurs de la couleur du fond, étiquette en haut à gauche
        for k, (r, name, v) in enumerate(zip(rects, names, d[values])):
            face = mcolors.to_rgba(palette[k % len(palette)], alpha)
            self.ax.add_patch(plt.Rectangle((r['x'], r['y']), r['dx'], r['dy'], facecolor=face,
                                            edgecolor=plt.rcParams['axes.facecolor'], linewidth=2))
            if min(r['dx'], r['dy']) < 6:  # bloc trop petit pour une étiquette lisible
                continue
            lum = 0.2126 * face[0] + 0.7152 * face[1] + 0.0722 * face[2]
            ink = '#111111' if lum > 0.62 else 'white'
            size = max(7, min(16, np.sqrt(r['dx'] * r['dy']) / 3.2))
            text = name + (f'\n{value_format.format(v)}' if show_values else '')
            self.ax.text(r['x'] + 1.2, r['y'] + r['dy'] - 1.2, text, ha='left', va='top',
                         color=ink, fontsize=size, linespacing=1.25, wrap=True)
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.axis('off')
        return self

    def hexbin(self, x: str, y: str, gridsize: int = 30,
               cmap: Optional[str] = None, mincnt: int = 1) -> 'Chart':
        """
        EN: Draw a hexagonal binning plot — the recommended scatter replacement
            when the dataset is too large for individual points to be readable.
            Each hexagon is coloured by the number of data points it contains.
        FR: Trace un graphique à pavage hexagonal — remplaçant recommandé du nuage de points
            quand le jeu de données est trop grand pour que les points individuels soient lisibles.
            Chaque hexagone est coloré par le nombre de points de données qu'il contient.

        Args / Paramètres:
            x (str):
                EN: Column for x-axis values.
                FR: Colonne pour les valeurs de l'axe x.
            y (str):
                EN: Column for y-axis values.
                FR: Colonne pour les valeurs de l'axe y.
            gridsize (int):
                EN: Number of hexagons along the x-direction. Default 30.
                FR: Nombre d'hexagones dans la direction x. Défaut 30.
            cmap (str):
                EN: Colormap for count encoding. Default 'YlOrRd'.
                FR: Colormap pour l'encodage du compte. Défaut 'YlOrRd'.
            mincnt (int):
                EN: Minimum count to render a hexagon (hides empty bins). Default 1.
                FR: Compte minimum pour afficher un hexagone (masque les cases vides). Défaut 1.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.hexbin('age', 'revenu', gridsize=50, cmap='Blues')
        """
        self.chart_type = 'hexbin'
        hb = self.ax.hexbin(self.data[x], self.data[y], gridsize=gridsize,
                            cmap=cmap or plt.rcParams['image.cmap'], mincnt=mincnt,
                            linewidths=0.2, edgecolors=plt.rcParams['axes.facecolor'])
        self._colorbar(hb, 'Effectif')
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        return self

    def parallel_coordinates(self, columns: List[str],
                              group: Optional[str] = None,
                              alpha: float = 0.4) -> 'Chart':
        """
        EN: Draw a parallel coordinates plot — a multivariate visualisation where
            each column becomes a vertical normalised axis and each row is a polyline.
            Lines are coloured by group when a group column is supplied.
        FR: Trace un graphique à coordonnées parallèles — une visualisation multivariée
            où chaque colonne devient un axe vertical normalisé et chaque ligne est une polyligne.
            Les lignes sont colorées par groupe si une colonne de groupe est fournie.

        Args / Paramètres:
            columns (List[str]):
                EN: Numeric columns to use as parallel axes (each normalised to [0, 1]).
                FR: Colonnes numériques utilisées comme axes parallèles (normalisées vers [0, 1]).
            group (str, optional):
                EN: Column for colour-coding lines by category.
                FR: Colonne pour colorier les lignes par catégorie.
            alpha (float):
                EN: Line opacity (lower = less cluttered with many rows). Default 0.4.
                FR: Opacité des lignes (plus bas = moins encombré avec beaucoup de lignes). Défaut 0.4.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.parallel_coordinates(['vitesse', 'puissance', 'économie'],
                                        group='constructeur', alpha=0.3)
        """
        self.chart_type = 'parallel_coordinates'
        n = len(columns)
        norm = self.data[columns].copy().astype(float)
        for col in columns:
            lo, hi = norm[col].min(), norm[col].max()
            if hi > lo:
                norm[col] = (norm[col] - lo) / (hi - lo)
        for i in range(n):
            self.ax.axvline(i, color='gray', linewidth=0.8, zorder=0)
        groups = self.data[group].unique() if group else [None]
        p = self._palette()
        color_map = {g: p[i % len(p)] for i, g in enumerate(groups)}
        for _, row in norm.iterrows():
            g = self.data.loc[row.name, group] if group else None
            self.ax.plot(range(n), row[columns].values,
                         color=color_map[g], alpha=alpha, linewidth=0.8)
        if group:
            for g, c in color_map.items():
                self.ax.plot([], [], color=c, label=str(g))
        self.ax.set_xticks(range(n))
        self.ax.set_xticklabels(columns)
        self.ax.set_ylim(-0.05, 1.05)
        self.ax.set_ylabel('Valeur normalisée')
        return self

    def dumbbell(self, y: str, x_start: str, x_end: str,
                 color_start: Optional[str] = None, color_end: Optional[str] = None,
                 line_color: Optional[str] = None, markersize: float = 80,
                 linewidth: float = 2.0) -> 'Chart':
        """
        EN: Draw a dumbbell (connected dot) chart — ideal for before/after or A vs B
            comparisons within the same category. Each row produces one horizontal
            dumbbell: a line connecting two dots of different colours.
        FR: Trace un graphique en haltère (points reliés) — idéal pour les comparaisons
            avant/après ou A vs B dans une même catégorie. Chaque ligne produit un
            haltère horizontal : un trait reliant deux points de couleurs différentes.

        Args / Paramètres:
            y (str):
                EN: Column with category labels (one row per dumbbell).
                FR: Colonne avec les étiquettes de catégories (une ligne par haltère).
            x_start (str):
                EN: Column for the left (start / before) value.
                FR: Colonne pour la valeur gauche (départ / avant).
            x_end (str):
                EN: Column for the right (end / after) value.
                FR: Colonne pour la valeur droite (arrivée / après).
            color_start (str):
                EN: Dot color for the start value. Default 'steelblue'.
                FR: Couleur du point pour la valeur de départ. Défaut 'steelblue'.
            color_end (str):
                EN: Dot color for the end value. Default 'salmon'.
                FR: Couleur du point pour la valeur d'arrivée. Défaut 'salmon'.
            line_color (str):
                EN: Color of the connecting segment. Default '#aaaaaa'.
                FR: Couleur du segment de connexion. Défaut '#aaaaaa'.
            markersize (float):
                EN: Dot area in points². Default 80.
                FR: Aire du point en points². Défaut 80.
            linewidth (float):
                EN: Width of the connecting segment. Default 2.0.
                FR: Épaisseur du segment de connexion. Défaut 2.0.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.dumbbell('pays', 'pib_2020', 'pib_2024',
                           color_start='#457b9d', color_end='#e63946')
        """
        self.chart_type = 'dumbbell'
        palette = self._palette()  # défaut : couleurs du thème, trait gris discret
        color_start = color_start or palette[0]
        color_end = color_end or palette[1 % len(palette)]
        line_color = line_color or mcolors.to_rgba(plt.rcParams['axes.labelcolor'], 0.45)
        for _, row in self.data.iterrows():
            self.ax.plot([row[x_start], row[x_end]], [row[y], row[y]],
                         color=line_color, linewidth=linewidth, zorder=1)
        self.ax.scatter(self.data[x_start], self.data[y],
                        color=color_start, s=markersize, zorder=2, label=x_start)
        self.ax.scatter(self.data[x_end], self.data[y],
                        color=color_end, s=markersize, zorder=2, label=x_end)
        return self

    def pyramid(self, y: str, left: str, right: str, colors: Optional[List[str]] = None,
                show_values: bool = False, value_format: Any = '{:g}') -> 'Chart':
        """
        EN: Population (age) pyramid: two bar series back to back, `left` (e.g. men) to the
            left and `right` (women) to the right, one row per class, the first row at the
            bottom. Series names at the top, ticks in absolute values.
        FR: Pyramide des âges : deux séries de barres dos à dos, `left` (ex. hommes) à
            gauche et `right` (femmes) à droite, une ligne par classe, la première en bas.
            Noms des séries en haut, graduations en valeurs absolues.

        Args / Paramètres:
            colors (list, optional): EN/FR: Deux couleurs (gauche, droite). Défaut : thème.
            show_values (bool): EN/FR: Valeur au bout de chaque barre.
            value_format (str | callable): EN/FR: Format des valeurs ('{:g}' ou fonction).

        Example / Exemple:
            Chart(population).pyramid('age', 'hommes', 'femmes', show_values=True)
        """
        self.chart_type = 'pyramid'
        d = self.data
        pos = np.arange(len(d))
        c = colors or (self._palette() * 2)[:2]
        fmt = value_format if callable(value_format) else value_format.format
        top = max(d[left].max(), d[right].max())
        for col, sign, color, ha in ((left, -1, c[0], 'right'), (right, 1, c[1], 'left')):
            bars = self.ax.barh(pos, sign * d[col], height=0.85, color=color, label=col)
            if show_values:
                self.ax.bar_label(bars, labels=[fmt(v) for v in d[col]], padding=3, fontsize=8,
                                  color=plt.rcParams['text.color'])
            self.ax.text(sign * top, len(d) - 0.35, col, ha=ha, va='bottom', fontweight='bold',
                         color=color)
        self.ax.set_yticks(pos, d[y])
        lim = top * (1.2 if show_values else 1.05)
        self.ax.set_xlim(-lim, lim)
        self.ax.set_ylim(-0.6, len(d) + 0.6)
        self.ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{abs(v):g}'))
        self.ax.grid(False, axis='y')
        return self

    def streamgraph(self, x: str, y: Union[str, List[str]],
                    alpha: float = 0.85) -> 'Chart':
        """
        EN: Draw a streamgraph — a stacked area chart with a centred (wiggle) baseline,
            producing an organic, flowing appearance. Well suited for showing how the
            composition of a total evolves over time without a fixed zero reference.
        FR: Trace un streamgraph — graphique à aires empilées avec une ligne de base centrée
            (wiggle), produisant un aspect organique et fluide. Bien adapté pour montrer
            comment la composition d'un total évolue dans le temps sans référence zéro fixe.

        Args / Paramètres:
            x (str):
                EN: Column for the time / period axis.
                FR: Colonne pour l'axe temporel / de période.
            y (Union[str, List[str]]):
                EN: One or more columns to stack as streams.
                FR: Une ou plusieurs colonnes à empiler comme flux.
            alpha (float):
                EN: Fill opacity. Default 0.85.
                FR: Opacité du remplissage. Défaut 0.85.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.streamgraph('annee', ['rock', 'pop', 'jazz', 'classique'])
        """
        self.chart_type = 'streamgraph'
        if isinstance(y, str):
            y = [y]
        self.ax.stackplot(self.data[x], *[self.data[col] for col in y],
                          labels=y, alpha=alpha, baseline='wiggle')
        return self

    def gantt(self, task: str, start: str, end: str,
              group: Optional[str] = None, alpha: float = 0.8) -> 'Chart':
        """
        EN: Draw a Gantt chart for project or task scheduling.
            Bars are horizontal, positioned by date offset from the earliest start date.
            An optional group column colours bars by team, phase, or category.
        FR: Trace un diagramme de Gantt pour la planification de projets ou de tâches.
            Les barres sont horizontales, positionnées par décalage de date depuis la date
            de début la plus ancienne. Une colonne de groupe optionnelle colorie les barres
            par équipe, phase ou catégorie.

        Args / Paramètres:
            task (str):
                EN: Column with task names (used as y-axis labels).
                FR: Colonne avec les noms des tâches (utilisée comme étiquettes de l'axe y).
            start (str):
                EN: Column with start dates (any format parseable by pd.to_datetime).
                FR: Colonne avec les dates de début (tout format analysable par pd.to_datetime).
            end (str):
                EN: Column with end dates.
                FR: Colonne avec les dates de fin.
            group (str, optional):
                EN: Column for colour-coding bars by category (e.g. team, phase).
                FR: Colonne pour colorier les barres par catégorie (ex. équipe, phase).
            alpha (float):
                EN: Bar opacity. Default 0.8.
                FR: Opacité des barres. Défaut 0.8.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.gantt('tache', 'debut', 'fin', group='equipe')
        """
        self.chart_type = 'gantt'
        starts = pd.to_datetime(self.data[start])
        ends = pd.to_datetime(self.data[end])
        origin = starts.min()
        offsets = [(s - origin).days for s in starts]
        durations = [(e - s).days for s, e in zip(starts, ends)]
        tasks = self.data[task].astype(str).tolist()
        y = np.arange(len(tasks))
        offsets, durations = np.array(offsets), np.array(durations)
        p = self._palette()                      # thème ou set_colors
        if group:
            # Une série par groupe, nommée : la légende reprend la couleur et l'opacité des barres
            keys = self.data[group].to_numpy()
            for i, g in enumerate(pd.unique(keys)):
                m = keys == g
                self.ax.barh(y[m], durations[m], left=offsets[m], color=p[i % len(p)],
                             alpha=alpha, label=str(g))
        else:
            self.ax.barh(y, durations, left=offsets, alpha=alpha,
                         color=[p[i % len(p)] for i in range(len(tasks))])
        self.ax.set_yticks(y, tasks)
        self.ax.set_xlabel(f'Jours depuis le {origin.date()}')
        self.ax.invert_yaxis()
        return self

    def calendar_heatmap(self, date_col: str, value_col: str,
                         cmap: str = 'YlGn') -> 'Chart':
        """
        EN: Draw a GitHub-style calendar heatmap — one coloured cell per day,
            arranged as a grid of weeks (columns) × days of the week (rows).
            Missing days are filled with 0.
        FR: Trace une carte de chaleur calendaire style GitHub — une cellule colorée par jour,
            disposée en grille semaines (colonnes) × jours de la semaine (lignes).
            Les jours manquants sont remplis avec 0.

        Args / Paramètres:
            date_col (str):
                EN: Column with dates (any format parseable by pd.to_datetime).
                FR: Colonne avec les dates (tout format analysable par pd.to_datetime).
            value_col (str):
                EN: Numeric column driving cell colour intensity.
                FR: Colonne numérique déterminant l'intensité de couleur des cellules.
            cmap (str):
                EN: Colormap name. Default 'YlGn' (GitHub palette).
                FR: Nom du colormap. Défaut 'YlGn' (palette GitHub).

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.calendar_heatmap('date', 'commits', cmap='Greens')
        """
        self.chart_type = 'calendar_heatmap'
        df = self.data[[date_col, value_col]].copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col).sort_index()
        full_range = pd.date_range(df.index.min(), df.index.max())
        values = df.reindex(full_range, fill_value=0)[value_col].values
        weeks = (full_range - full_range[0]).days // 7
        days = full_range.dayofweek
        n_weeks = int(weeks.max()) + 1
        grid = np.full((7, n_weeks), np.nan)
        for w, d, v in zip(weeks, days, values):
            grid[d, w] = v
        self.ax.pcolor(grid, cmap=cmap, edgecolors='white', linewidths=0.5)
        self.ax.set_yticks(np.arange(7) + 0.5)
        self.ax.set_yticklabels(['Lun', 'Mar', 'Mer', 'Jeu', 'Ven', 'Sam', 'Dim'])
        self.ax.set_aspect('equal')
        self.ax.invert_yaxis()
        self.ax.set_xlabel('Semaine')
        return self
