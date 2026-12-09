"""Types matplotlib : méthodes de Chart réunies dans MatplotlibChartsMixin.

EN: Matplotlib plot types — MatplotlibChartsMixin, mixed into Chart.
"""
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


if TYPE_CHECKING:
    from ..chart import Chart


class MatplotlibChartsMixin:
    """Types matplotlib / Matplotlib plot types."""

    def stem(self, x: str, y: str, baseline: float = 0.0, color: Optional[str] = None,
             cmap: Union[str, List[str], None] = None, hlines: Optional[List[float]] = None,
             markersize: float = 6) -> 'Chart':
        """
        EN: Stem plot: a vertical line from the baseline to each value (matplotlib stem).
            With `cmap`, each stem takes the colour of its value (lollipop with colormap);
            `hlines` adds reference lines in the colour of their value, which become the
            y ticks.
        FR: Diagramme en bâtons : un trait de la ligne de base à chaque valeur (stem).
            Avec `cmap`, chaque bâton prend la couleur de sa valeur (lollipop dégradé) ;
            `hlines` ajoute des lignes de repère de la couleur de leur valeur, qui
            deviennent les graduations de l'axe y.

        Args / Paramètres:
            cmap (str | list, optional): EN/FR: Nom d'échelle de couleurs ou liste de couleurs
                (du plus bas au plus haut).
            hlines (list, optional): EN/FR: Valeurs des lignes de repère (avec cmap).
            markersize (float): EN/FR: Taille des points. Défaut 6.

        Example / Exemple:
            chart.stem('jour', 'pluie')
            chart.stem('annee', 'ecart', cmap=['#1d2a6b', '#2ab7b0', '#e9d3b4', '#8c1c03'],
                       hlines=[-0.4, 0.4, 0.8])
        """
        self.chart_type = 'stem'
        if cmap is not None:
            cm_ = (mcolors.LinearSegmentedColormap.from_list('stem', cmap)
                   if isinstance(cmap, (list, tuple)) else plt.get_cmap(cmap))
            vals = self.data[y].astype(float)
            norm = mcolors.Normalize(vals.min(), vals.max())
            cols = cm_(norm(vals))
            self.ax.vlines(self.data[x], baseline, vals, colors=cols, linewidth=1.5, zorder=2)
            self.ax.scatter(self.data[x], vals, color=cols, s=markersize ** 2, zorder=3)
            for v in hlines or []:
                self.ax.axhline(v, color=cm_(norm(v)), linewidth=1, alpha=0.8, zorder=1)
            if hlines:
                ticks = sorted(set(hlines) | {baseline})
                self.ax.set_yticks(ticks)
                for t, v in zip(self.ax.get_yticklabels(), ticks):
                    t.set_color(cm_(norm(v)))
                self.ax.grid(False, axis='y')
            self.ax.set_xlabel(x)
            self._concise_dates(x)
            self.ax.set_ylabel(y)
            return self
        c = color or self._palette()[0]
        markers, stems, base = self.ax.stem(self.data[x], self.data[y], bottom=baseline)
        plt.setp(markers, color=c, markersize=markersize)
        plt.setp(stems, color=c, linewidth=1.5)
        plt.setp(base, color=plt.rcParams['axes.labelcolor'], linewidth=1)
        self.ax.set_xlabel(x)
        self._concise_dates(x)
        self.ax.set_ylabel(y)
        return self

    def step(self, x: str, y: Union[str, List[str]], where: str = 'mid',
             fill: bool = False, alpha: float = 0.2) -> 'Chart':
        """
        EN: Step (stairs) curve — values constant between two points (matplotlib step).
        FR: Courbe en escalier — valeur constante entre deux points (step / stairs).

        Args / Paramètres:
            where (str): 'pre', 'post' ou 'mid' (défaut) : position de la marche.
            fill (bool): EN/FR: Remplit sous la courbe.

        Example / Exemple:
            chart.step('date', 'stock', where='post', fill=True)
        """
        self.chart_type = 'step'
        ys = [y] if isinstance(y, str) else list(y)
        for col, c in zip(ys, self._palette() * 10):
            self.ax.step(self.data[x], self.data[col], where=where, color=c, label=col)
            if fill:
                self.ax.fill_between(self.data[x], self.data[col], step=where, color=c,
                                     alpha=alpha, linewidth=0)
        self.ax.set_xlabel(x)
        self._concise_dates(x)
        if len(ys) > 1:
            self.ax.legend()
        else:
            self.ax.set_ylabel(ys[0])
        return self

    def band(self, x: str, low: str, high: str, y: Optional[str] = None,
             color: Optional[str] = None, alpha: float = 0.25,
             label: Optional[str] = None) -> 'Chart':
        """
        EN: Shaded band between two columns (min–max, confidence interval…), with an
            optional central curve (matplotlib fill_between).
        FR: Bande colorée entre deux colonnes (min–max, intervalle de confiance…), avec
            une courbe centrale optionnelle (fill_between).

        Example / Exemple:
            chart.band('jour', 'tmin', 'tmax', y='tmoy')
        """
        self.chart_type = 'band'
        c = color or self._palette()[0]
        self.ax.fill_between(self.data[x], self.data[low], self.data[high], color=c,
                             alpha=alpha, linewidth=0, label=label or f'{low} – {high}')
        if y:
            self.ax.plot(self.data[x], self.data[y], color=c, label=y)
        self.ax.set_xlabel(x)
        self._concise_dates(x)
        self.ax.legend()
        return self

    def errorbar(self, x: str, y: str, yerr: Optional[Union[str, float]] = None,
                 xerr: Optional[Union[str, float]] = None, group: Optional[str] = None,
                 capsize: float = 3, marker: str = 'o', line: bool = False) -> 'Chart':
        """
        EN: Points with error bars; yerr / xerr are columns or constants (matplotlib errorbar).
        FR: Points avec barres d'erreur ; yerr / xerr sont des colonnes ou des constantes.

        Args / Paramètres:
            group (str, optional): EN/FR: Une série (couleur) par groupe.
            line (bool): EN/FR: Relie les points. Défaut False.

        Example / Exemple:
            chart.errorbar('dose', 'moyenne', yerr='ecart_type', group='variete', line=True)
        """
        self.chart_type = 'errorbar'
        groups = self.data.groupby(group, sort=False) if group else [(None, self.data)]
        for (name, sub), c in zip(groups, self._palette() * 10):
            err = {k: (sub[v] if isinstance(v, str) else v)
                   for k, v in (('yerr', yerr), ('xerr', xerr)) if v is not None}
            self.ax.errorbar(sub[x], sub[y], capsize=capsize, marker=marker, color=c,
                             linestyle='-' if line else 'none', label=name, **err)
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        if group:
            self.ax.legend(title=group)
        return self

    def eventplot(self, time: str, group: Optional[str] = None,
                  linelength: float = 0.7, linewidth: float = 1.5) -> 'Chart':
        """
        EN: Event plot: one tick per event, one row per group (observation dates,
            phenological stages, arrivals…). Works with numbers or dates.
        FR: Diagramme d'événements : un trait par événement, une ligne par groupe (dates
            d'observation, stades phénologiques, arrivées…). Nombres ou dates.

        Example / Exemple:
            chart.eventplot('date_floraison', group='variete')
        """
        import matplotlib.dates as mdates
        self.chart_type = 'eventplot'
        groups = list(self.data.groupby(group, sort=False)) if group else [('', self.data)]
        is_date = pd.api.types.is_datetime64_any_dtype(self.data[time])
        positions = [mdates.date2num(sub[time].dropna()) if is_date else sub[time].dropna()
                     for _, sub in groups]
        self.ax.eventplot(positions, colors=(self._palette() * 10)[:len(groups)],
                          lineoffsets=np.arange(len(groups)), linelengths=linelength,
                          linewidths=linewidth)
        if is_date:
            self.ax.xaxis_date()
            self._concise_dates(time)
        self.ax.set_yticks(np.arange(len(groups)), [str(n) for n, _ in groups])
        self.ax.set_xlabel(time)
        self.ax.grid(False, axis='y')
        return self

    def hist2d(self, x: str, y: str, bins: Union[int, Tuple[int, int]] = 30,
               cmap: Optional[str] = None, colorbar: bool = True) -> 'Chart':
        """
        EN: Two-dimensional histogram: counts in rectangular bins (matplotlib hist2d).
        FR: Histogramme 2D : effectifs dans une grille de rectangles (hist2d).

        Example / Exemple:
            chart.hist2d('temperature', 'humidite', bins=25)
        """
        self.chart_type = 'hist2d'
        d = self.data[[x, y]].dropna()
        *_, image = self.ax.hist2d(d[x], d[y], bins=bins, cmin=1,
                                   cmap=cmap or plt.rcParams['image.cmap'])
        if colorbar:
            self._colorbar(image, 'Effectif')
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        self.ax.grid(False)
        return self

    def bihistogram(self, column: str, group: str, bins: Union[int, str] = 20,
                    horizontal: bool = False, alpha: float = 0.85) -> 'Chart':
        """
        EN: Back-to-back histograms of two groups sharing the same bins (one upward, one
            downward). horizontal=True gives a population-pyramid layout.
        FR: Histogrammes dos à dos de deux groupes aux mêmes classes (l'un vers le haut,
            l'autre vers le bas). horizontal=True donne une pyramide des âges.

        Example / Exemple:
            chart.bihistogram('age', 'sexe', bins=range(0, 90, 5), horizontal=True)
        """
        self.chart_type = 'bihistogram'
        levels = list(pd.unique(self.data[group].dropna()))
        if len(levels) != 2:
            raise ValueError(f"bihistogram compare exactement 2 groupes ; '{group}' en a {len(levels)}")
        values = self.data[column].dropna()
        edges = np.histogram_bin_edges(values, bins=bins)
        widths = np.diff(edges)
        for sign, level, c in zip((1, -1), levels, self._palette()):
            counts, _ = np.histogram(self.data.loc[self.data[group] == level, column].dropna(), edges)
            if horizontal:
                self.ax.barh(edges[:-1], sign * counts, height=widths, align='edge',
                             color=c, alpha=alpha, label=str(level))
            else:
                self.ax.bar(edges[:-1], sign * counts, width=widths, align='edge',
                            color=c, alpha=alpha, label=str(level))
        zero = self.ax.axvline if horizontal else self.ax.axhline
        zero(0, color=plt.rcParams['axes.labelcolor'], linewidth=1)
        count_axis = self.ax.xaxis if horizontal else self.ax.yaxis
        count_axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{abs(v):.0f}'))
        (self.ax.set_ylabel if horizontal else self.ax.set_xlabel)(column)
        (self.ax.set_xlabel if horizontal else self.ax.set_ylabel)('Effectif')
        self.ax.legend()
        return self

    def contour(self, x: str, y: str, z: str, filled: bool = True, levels: int = 10,
                cmap: Optional[str] = None, show_points: bool = False,
                show_mesh: bool = False, labels: bool = True,
                colorbar: bool = True) -> 'Chart':
        """
        EN: Contour map of z over (x, y). Regular grid → contour/contourf; scattered
            points (field samples) → triangulation (tricontour/tricontourf), with the
            sample points and triangle mesh (triplot) on demand.
        FR: Carte en courbes de niveau de z selon (x, y). Grille régulière → contour /
            contourf ; points dispersés (prélèvements) → triangulation (tricontour /
            tricontourf), avec points et maillage (triplot) sur demande.

        Example / Exemple:
            chart.contour('x', 'y', 'ph', show_points=True)       # carte du pH d'une parcelle
        """
        import matplotlib.tri as mtri
        self.chart_type = 'contour'
        cmap = cmap or plt.rcParams['image.cmap']
        ink = plt.rcParams['axes.labelcolor']
        grid = self._as_grid(x, y, z)
        d = self.data[[x, y, z]].dropna()
        if grid:
            xs, ys, (Z,) = grid
            args = (xs, ys, Z)
            fill_fn, line_fn = self.ax.contourf, self.ax.contour
        else:
            tri = mtri.Triangulation(d[x], d[y])
            args = (tri, d[z])
            fill_fn, line_fn = self.ax.tricontourf, self.ax.tricontour
            if show_mesh:
                self.ax.triplot(tri, color=plt.rcParams['grid.color'], linewidth=0.6)
        if filled:
            mappable = fill_fn(*args, levels=levels, cmap=cmap)
            lines = line_fn(*args, levels=mappable.levels, colors=ink, linewidths=0.5, alpha=0.6)
        else:
            mappable = lines = line_fn(*args, levels=levels, cmap=cmap)
        if labels:
            self.ax.clabel(lines, fontsize=8, fmt='%.3g')
        if show_points:
            self.ax.scatter(d[x], d[y], s=10, color=ink, zorder=3)
        if colorbar:
            self._colorbar(mappable, z)
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        self.ax.grid(False)
        return self

    def mesh(self, x: str, y: str, z: str, cmap: Optional[str] = None,
             colorbar: bool = True, show_points: bool = False) -> 'Chart':
        """
        EN: Colored cells of z over (x, y): pcolormesh on a regular grid, tripcolor
            (colored triangles) on scattered points.
        FR: Cellules colorées de z selon (x, y) : pcolormesh sur une grille régulière,
            tripcolor (triangles colorés) sur des points dispersés.

        Example / Exemple:
            chart.mesh('colonne', 'rang', 'rendement')   # rendement par micro-parcelle
        """
        self.chart_type = 'mesh'
        cmap = cmap or plt.rcParams['image.cmap']
        grid = self._as_grid(x, y, z)
        d = self.data[[x, y, z]].dropna()
        if grid:
            xs, ys, (Z,) = grid
            mappable = self.ax.pcolormesh(xs, ys, Z, cmap=cmap, shading='nearest',
                                          edgecolors=plt.rcParams['axes.facecolor'], linewidth=0.5)
        else:
            mappable = self.ax.tripcolor(d[x], d[y], d[z], cmap=cmap, shading='gouraud')
        if show_points:
            self.ax.scatter(d[x], d[y], s=8, color=plt.rcParams['axes.labelcolor'], zorder=3)
        if colorbar:
            self._colorbar(mappable, z)
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        self.ax.grid(False)
        return self

    def vector_field(self, x: str, y: str, u: str, v: str, kind: str = 'quiver',
                     cmap: Optional[str] = None, density: float = 1.2,
                     colorbar: bool = True) -> 'Chart':
        """
        EN: Vector field (wind, water flow…) colored by magnitude: 'quiver' (arrows),
            'barbs' (wind barbs) or 'stream' (streamlines, regular grid only).
        FR: Champ de vecteurs (vent, écoulement…) coloré par l'intensité : 'quiver'
            (flèches), 'barbs' (barbules de vent) ou 'stream' (lignes de courant, grille
            régulière seulement).

        Args / Paramètres:
            u, v (str): EN/FR: Composantes horizontale et verticale du vecteur.
            kind (str): 'quiver' (défaut), 'barbs' ou 'stream'.

        Example / Exemple:
            chart.vector_field('lon', 'lat', 'u_vent', 'v_vent', kind='stream')
        """
        self.chart_type = 'vector_field'
        cmap = cmap or plt.rcParams['image.cmap']
        d = self.data[[x, y, u, v]].dropna()
        magnitude = np.hypot(d[u], d[v])
        if kind == 'quiver':
            mappable = self.ax.quiver(d[x], d[y], d[u], d[v], magnitude, cmap=cmap)
        elif kind == 'barbs':
            mappable = self.ax.barbs(d[x], d[y], d[u], d[v], magnitude, cmap=cmap, length=6)
        elif kind == 'stream':
            grid = self._as_grid(x, y, u, v)
            if grid is None:
                raise ValueError("kind='stream' demande une grille régulière complète de (x, y)")
            xs, ys, (U, V) = grid
            mappable = self.ax.streamplot(xs, ys, U, V, color=np.hypot(U, V), cmap=cmap,
                                          density=density, linewidth=1.2).lines
        else:
            raise ValueError("kind doit valoir 'quiver', 'barbs' ou 'stream'")
        if colorbar:
            self._colorbar(mappable, 'Intensité')
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        self.ax.set_aspect('equal', adjustable='datalim')
        return self

    def scatter3d(self, x: str, y: str, z: str, group: Optional[str] = None,
                  size: float = 30, alpha: float = 0.8) -> 'Chart':
        """
        EN: 3D scatter plot, colored by group. / FR: Nuage de points 3D, coloré par groupe.

        Example / Exemple:
            chart.scatter3d('azote', 'phosphore', 'rendement', group='variete')
        """
        self.chart_type = 'scatter3d'
        ax = self._replace_axes(projection='3d')
        groups = self.data.groupby(group, sort=False) if group else [(None, self.data)]
        for (name, sub), c in zip(groups, self._palette() * 10):
            ax.scatter(sub[x], sub[y], sub[z], s=size, color=c, alpha=alpha, label=name)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_zlabel(z)
        if group:
            ax.legend(title=group)
        return self

    def line3d(self, x: str, y: str, z: str, group: Optional[str] = None) -> 'Chart':
        """
        EN: 3D curve (trajectory), one per group. / FR: Courbe 3D (trajectoire), une par groupe.

        Example / Exemple:
            chart.line3d('lon', 'lat', 'altitude', group='balise')
        """
        self.chart_type = 'line3d'
        ax = self._replace_axes(projection='3d')
        groups = self.data.groupby(group, sort=False) if group else [(None, self.data)]
        for (name, sub), c in zip(groups, self._palette() * 10):
            ax.plot(sub[x], sub[y], sub[z], color=c, label=name)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_zlabel(z)
        if group:
            ax.legend(title=group)
        return self

    def surface(self, x: str, y: str, z: str, kind: str = 'surface',
                cmap: Optional[str] = None, colorbar: bool = True) -> 'Chart':
        """
        EN: 3D surface of z over (x, y): 'surface' or 'wireframe' on a regular grid,
            'trisurf' (triangulated) on scattered points — chosen automatically.
        FR: Surface 3D de z selon (x, y) : 'surface' ou 'wireframe' sur une grille
            régulière, 'trisurf' (triangulée) sur des points dispersés — choix automatique.

        Example / Exemple:
            chart.surface('azote', 'eau', 'rendement')            # surface de réponse
            chart.surface('azote', 'eau', 'rendement', kind='wireframe')
        """
        self.chart_type = 'surface'
        ax = self._replace_axes(projection='3d')
        cmap = cmap or plt.rcParams['image.cmap']
        grid = self._as_grid(x, y, z) if kind != 'trisurf' else None
        mappable = None
        if grid:
            xs, ys, (Z,) = grid
            X, Y = np.meshgrid(xs, ys)
            if kind == 'wireframe':
                ax.plot_wireframe(X, Y, Z, color=self._palette()[0], linewidth=0.8)
            elif kind == 'surface':
                mappable = ax.plot_surface(X, Y, Z, cmap=cmap, edgecolor='none', alpha=0.95)
            else:
                raise ValueError("kind doit valoir 'surface', 'wireframe' ou 'trisurf'")
        else:
            d = self.data[[x, y, z]].dropna()
            mappable = ax.plot_trisurf(d[x], d[y], d[z], cmap=cmap, edgecolor='none')
        if colorbar and mappable is not None:
            cbar = self.fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0.1)
            cbar.set_label(z)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_zlabel(z)
        return self

    def bar3d(self, x: str, y: str, z: str, alpha: float = 0.9) -> 'Chart':
        """
        EN: 3D bars: one bar of height z per (x, y) pair; x and y can be categories.
        FR: Barres 3D : une barre de hauteur z par couple (x, y) ; x et y peuvent être
            des catégories.

        Example / Exemple:
            chart.bar3d('variete', 'site', 'rendement')
        """
        self.chart_type = 'bar3d'
        ax = self._replace_axes(projection='3d')
        d = self.data[[x, y, z]].dropna()
        xcat, ycat = pd.Categorical(d[x]), pd.Categorical(d[y])
        palette = self._palette()
        colors = [palette[k % len(palette)] for k in xcat.codes]
        ax.bar3d(xcat.codes - 0.3, ycat.codes - 0.3, 0, 0.6, 0.6, d[z], color=colors,
                 alpha=alpha, shade=True)
        ax.set_xticks(range(len(xcat.categories)), [str(c) for c in xcat.categories])
        ax.set_yticks(range(len(ycat.categories)), [str(c) for c in ycat.categories])
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_zlabel(z)
        return self

    def timeline(self, date: str, label: str, levels: Optional[List[float]] = None,
                 color: Optional[str] = None) -> 'Chart':
        """
        EN: Timeline: events placed on a date axis, each with a stem and its label
            (alternating above and below to avoid overlaps).
        FR: Frise chronologique : événements sur un axe de dates, chacun avec une tige
            et son libellé (alternés dessus/dessous pour éviter les chevauchements).

        Example / Exemple:
            chart.timeline('date', 'etape')     # calendrier cultural, jalons de projet
        """
        self.chart_type = 'timeline'
        d = self.data[[date, label]].dropna().sort_values(date)
        heights = levels or [3, -3, 2, -2, 1, -1]
        lv = np.resize(np.asarray(heights, dtype=float), len(d))
        c = color or self._palette()[0]
        ink = plt.rcParams['text.color']
        self.ax.vlines(d[date], 0, lv, color=c, linewidth=1.2)
        self.ax.axhline(0, color=plt.rcParams['axes.labelcolor'], linewidth=1.5, zorder=1)
        self.ax.plot(d[date], np.zeros(len(d)), 'o', color=c, markerfacecolor=plt.rcParams['axes.facecolor'],
                     markeredgewidth=1.5, zorder=3)
        for when, text, h in zip(d[date], d[label], lv):
            self.ax.annotate(str(text), xy=(when, h), xytext=(0, 4 if h > 0 else -4),
                             textcoords='offset points', ha='center',
                             va='bottom' if h > 0 else 'top', fontsize=9, color=ink)
        self.ax.yaxis.set_visible(False)
        for side in ('left', 'top', 'right'):
            self.ax.spines[side].set_visible(False)
        self.ax.grid(False)
        self.ax.margins(y=0.25)
        self._concise_dates(date)
        return self

    def confidence_ellipse(self, x: str, y: str, group: Optional[str] = None,
                           level: float = 0.95, show_points: bool = True,
                           fill: bool = True, alpha: float = 0.15) -> 'Chart':
        """
        EN: Scatter plot with one confidence ellipse per group (bivariate normal,
            covering `level` of the population: 95 % by default).
        FR: Nuage de points avec une ellipse de confiance par groupe (loi normale
            bivariée, couvrant `level` de la population : 95 % par défaut).

        Example / Exemple:
            chart.confidence_ellipse('longueur', 'largeur', group='espece')
        """
        from matplotlib.patches import Ellipse
        from scipy.stats import chi2
        self.chart_type = 'confidence_ellipse'
        scale = np.sqrt(chi2.ppf(level, 2))
        groups = self.data.groupby(group, sort=False) if group else [(None, self.data)]
        for (name, sub), c in zip(groups, self._palette() * 10):
            pts = sub[[x, y]].dropna().to_numpy(float)
            if show_points:
                self.ax.scatter(pts[:, 0], pts[:, 1], s=18, color=c, alpha=0.8, label=name)
            if len(pts) < 3:
                continue
            vals, vecs = np.linalg.eigh(np.cov(pts, rowvar=False))
            angle = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))  # axe principal
            w, h = 2 * scale * np.sqrt(vals[::-1])
            self.ax.add_patch(Ellipse(pts.mean(axis=0), w, h, angle=angle, edgecolor=c,
                                      facecolor=mcolors.to_rgba(c, alpha if fill else 0),
                                      linewidth=1.5))
        self.ax.autoscale_view()
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        if group:
            self.ax.legend(title=group)
        return self

    def donut(self, values: str, labels: Optional[str] = None, group: Optional[str] = None,
              hole: float = 0.55, center_text: Optional[str] = None,
              show_values: bool = True) -> 'Chart':
        """
        EN: Donut chart. With group: nested rings — groups inside, their items outside
            in shades of the group color (matplotlib "nested pie").
        FR: Graphique en anneau. Avec group : anneaux imbriqués — groupes à l'intérieur,
            leurs éléments à l'extérieur dans des nuances de la couleur du groupe.

        Example / Exemple:
            chart.donut('surface', labels='culture', group='famille', center_text='1 865 ha')
        """
        self.chart_type = 'donut'
        bg = plt.rcParams['axes.facecolor']
        palette = self._palette()
        d = self.data[self.data[values] > 0]
        names = d[labels].astype(str).tolist() if labels else None
        width = 1 - hole
        pct = (lambda p: f'{p:.0f} %' if p >= 4 else '') if show_values else None
        if group is None:
            self.ax.pie(d[values], labels=names, colors=palette * 10, startangle=90,
                        counterclock=False, autopct=pct, pctdistance=1 - width / 2,
                        wedgeprops=dict(width=width, edgecolor=bg, linewidth=2))
        else:
            order = list(pd.unique(d[group]))
            d = d.assign(_g=pd.Categorical(d[group], order)).sort_values('_g', kind='stable')
            totals = d.groupby('_g', observed=True)[values].sum()
            inner = [palette[k % len(palette)] for k in range(len(order))]
            outer = []
            for k, g in enumerate(order):
                n = (d[group] == g).sum()
                outer += [mcolors.to_hex(np.array(mcolors.to_rgb(inner[k])) * (1 - t) + t)
                          for t in np.linspace(0.0, 0.55, n)]  # nuances vers le blanc
            ring = width / 2
            self.ax.pie(d[values], labels=d[labels].astype(str) if labels else None,
                        colors=outer, startangle=90, counterclock=False, radius=1,
                        wedgeprops=dict(width=ring, edgecolor=bg, linewidth=1.5))
            self.ax.pie(totals, labels=None, colors=inner, startangle=90, counterclock=False,
                        radius=1 - ring, autopct=pct, pctdistance=1 - ring / 2 / (1 - ring),
                        wedgeprops=dict(width=ring, edgecolor=bg, linewidth=1.5))
            self.ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in inner], order,
                           loc='center left', bbox_to_anchor=(1, 0.5), title=group)
        if center_text:
            self.ax.text(0, 0, center_text, ha='center', va='center', fontsize=14,
                         fontweight='bold', color=plt.rcParams['text.color'])
        self.ax.set_aspect('equal')
        return self

    def polar(self, theta: str, r: str, kind: str = 'bar', group: Optional[str] = None,
              degrees: bool = True, compass: bool = False, alpha: float = 0.85) -> 'Chart':
        """
        EN: Polar chart: 'bar' (rose / wind rose, stacked by group), 'line' or 'scatter'.
            theta can be categories (evenly spaced) or angles in degrees.
        FR: Graphique polaire : 'bar' (rose / rose des vents, empilée par groupe), 'line'
            ou 'scatter'. theta : catégories (réparties sur le cercle) ou angles en degrés.

        Args / Paramètres:
            compass (bool): EN/FR: 0° au nord, sens horaire (directions de vent).

        Example / Exemple:
            chart.polar('direction', 'frequence', group='vitesse', compass=True)  # rose des vents
            chart.polar('mois', 'pluie')                                         # pluie mensuelle
        """
        self.chart_type = 'polar'
        ax = self._replace_axes(projection='polar')
        if compass:
            ax.set_theta_zero_location('N')
            ax.set_theta_direction(-1)
        categorical = not pd.api.types.is_numeric_dtype(self.data[theta])
        cats = list(pd.unique(self.data[theta])) if categorical else None

        def angles(s):
            if categorical:
                return 2 * np.pi * np.array([cats.index(v) for v in s]) / len(cats)
            return np.radians(s) if degrees else np.asarray(s, float)

        n_dirs = len(cats) if categorical else max(self.data[theta].nunique(), 1)
        width = 2 * np.pi / n_dirs * 0.9
        groups = list(self.data.groupby(group, sort=False)) if group else [(None, self.data)]
        bottom = pd.Series(0.0, index=pd.unique(self.data[theta]))
        for (name, sub), c in zip(groups, self._palette() * 10):
            sub = sub.groupby(theta, sort=False)[r].sum()
            th = angles(sub.index)
            if kind == 'bar':
                base = bottom.reindex(sub.index).fillna(0).to_numpy()
                ax.bar(th, sub.to_numpy(), width=width, bottom=base, color=c, alpha=alpha,
                       edgecolor=plt.rcParams['axes.facecolor'], linewidth=1, label=name)
                bottom = bottom.add(sub, fill_value=0)
            elif kind in ('line', 'scatter'):
                order = np.argsort(th)
                tt, rr = th[order], sub.to_numpy()[order]
                if kind == 'line':
                    ax.plot(np.append(tt, tt[0]), np.append(rr, rr[0]), color=c, label=name)
                else:
                    ax.scatter(tt, rr, color=c, alpha=alpha, label=name)
            else:
                raise ValueError("kind doit valoir 'bar', 'line' ou 'scatter'")
        if categorical:
            ax.set_xticks(2 * np.pi * np.arange(len(cats)) / len(cats), [str(v) for v in cats])
        if group:
            ax.legend(title=group, loc='upper left', bbox_to_anchor=(1.05, 1.0))
        return self

    def pivot_heatmap(self, x: str, y: str, value: str, aggfunc: str = 'mean',
                      annot: bool = True, fmt: str = '.1f', cmap: Optional[str] = None) -> 'Chart':
        """
        EN: Annotated heatmap of a value aggregated by two categories (pivot table),
            e.g. mean yield by variety × site. Table in self.pivot_table.
        FR: Carte de chaleur annotée d'une valeur agrégée selon deux catégories
            (tableau croisé), ex. rendement moyen par variété × site. Tableau dans self.pivot_table.

        Example / Exemple:
            chart.pivot_heatmap('site', 'variete', 'rendement')
        """
        self.chart_type = 'pivot_heatmap'
        table = pd.pivot_table(self.data, index=y, columns=x, values=value, aggfunc=aggfunc)
        sns.heatmap(table, ax=self.ax, annot=annot, fmt=fmt, cmap=cmap or plt.rcParams['image.cmap'],
                    linewidths=1, linecolor=plt.rcParams['axes.facecolor'],
                    cbar_kws={'label': f'{value} ({aggfunc})'})
        self.ax.set_xlabel(x)
        self.ax.set_ylabel(y)
        self.pivot_table = table
        return self

    def radial_bar(self, values: str, labels: Optional[str] = None, max_value: float = 100,
                   width: float = 0.12, gap: float = 0.04, show_values: bool = True) -> 'Chart':
        """
        EN: Radial bars: one concentric arc per row, its length = value / max_value of a
            full turn (progress of several indicators).
        FR: Barres radiales : un arc concentrique par ligne, de longueur valeur / max_value
            d'un tour complet (avancement de plusieurs indicateurs).

        Example / Exemple:
            chart.radial_bar('avancement', labels='activite')     # en % par défaut
        """
        from matplotlib.patches import Wedge
        self.chart_type = 'radial_bar'
        track = plt.rcParams['grid.color']
        names = (self.data[labels].astype(str) if labels else self.data.index.astype(str)).tolist()
        handles = []
        for k, (name, v, c) in enumerate(zip(names, self.data[values], self._palette() * 10)):
            radius = 1 - k * (width + gap)
            if radius - width <= 0:
                raise ValueError("Trop de barres pour ce rayon : réduire width ou gap")
            frac = float(np.clip(v / max_value, 0, 1))
            self.ax.add_patch(Wedge((0, 0), radius, 0, 360, width=width, color=track, alpha=0.6))
            handles.append(self.ax.add_patch(Wedge((0, 0), radius, 90 - 360 * frac, 90,
                                                   width=width, color=c)))
        legend = [f'{n} : {v:g}' + (' %' if max_value == 100 else '') if show_values else n
                  for n, v in zip(names, self.data[values])]
        self.ax.legend(handles, legend, loc='upper center', bbox_to_anchor=(0.5, 0.0),
                       ncol=min(len(names), 3), frameon=False)
        self.ax.set_xlim(-1.05, 1.05)
        self.ax.set_ylim(-1.05, 1.05)
        self.ax.set_aspect('equal')
        self.ax.axis('off')
        return self

    def progress_bar(self, value: Union[str, float], total: float = 100,
                     labels: Optional[str] = None, color: Optional[str] = None,
                     height: float = 0.5) -> 'Chart':
        """
        EN: Progress bar(s): a filled bar over a light track. value is a number (one bar)
            or a column (one bar per row, named by labels).
        FR: Barre(s) de progression : une barre pleine sur un rail clair. value est un
            nombre (une barre) ou une colonne (une barre par ligne, nommée par labels).

        Example / Exemple:
            Chart(df).progress_bar(80, total=100)                       # 80 % collectés
            chart.progress_bar('realise', total=100, labels='objectif')
        """
        self.chart_type = 'progress_bar'
        if isinstance(value, str):
            vals = self.data[value].to_numpy(float)
            names = (self.data[labels].astype(str) if labels else self.data.index.astype(str)).tolist()
        else:
            vals, names = np.array([float(value)]), ['']
        pos = np.arange(len(vals))[::-1]
        palette = self._palette()
        self.ax.barh(pos, [total] * len(vals), height=height, color=plt.rcParams['grid.color'],
                     alpha=0.7)
        fill = [color or palette[k % len(palette)] for k in range(len(vals))]
        self.ax.barh(pos, np.clip(vals, 0, total), height=height, color=fill)
        for p, v in zip(pos, vals):
            self.ax.text(total * 1.01, p, f'{100 * v / total:.0f} %', va='center', fontsize=11,
                         color=plt.rcParams['text.color'])
        self.ax.set_yticks(pos, names)
        self.ax.set_xlim(0, total * 1.12)
        self.ax.xaxis.set_visible(False)
        self.ax.grid(False)
        for side in ('top', 'right', 'bottom'):
            self.ax.spines[side].set_visible(False)
        if names == ['']:
            self.ax.spines['left'].set_visible(False)
        return self
