import warnings
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.colors as mcolors
import pandas as pd
import numpy as np
from typing import Optional, Union, List, Tuple, Dict, Any
import seaborn as sns

from .fonts import load_font
from .palettes import pypalette_colors, pypalettes_catalogue
from .themes import set_theme, _local_theme, _restore  # noqa: F401  (ancien import conservé)
from .diagrams import DiagramsMixin, _fit  # noqa: F401  (ancien import conservé)

# Définitions déplacées dans _common.py, ré-exportées ici pour que les anciens
# imports (from plutovizu.chart import cm, get_fonts, _tukey_letters…) marchent toujours.
from ._common import (  # noqa: F401
    FIGSIZE,
    cm,
    _TranslatedFormatter,
    _opts,
    _tukey_letters,
    get_fonts,
    _round_path,
)
from ._charts import (
    BasicChartsMixin,
    StatsMixin,
    MatplotlibChartsMixin,
    ClimateMixin,
    SoilMixin,
    GraphsMixin,
    MapsMixin,
    EcologyMixin,
    TextMixin,
    ComplexChartsMixin,
    SeabornMixin,
    NarrativeMixin,
    AnimationMixin,
)


class Chart(BasicChartsMixin,
            StatsMixin,
            MatplotlibChartsMixin,
            ClimateMixin,
            SoilMixin,
            GraphsMixin,
            MapsMixin,
            EcologyMixin,
            TextMixin,
            ComplexChartsMixin,
            SeabornMixin,
            NarrativeMixin,
            AnimationMixin,
            DiagramsMixin):
    """
    EN: Fluent chart builder that wraps matplotlib for pandas DataFrames.
        Every method returns ``self``, enabling method chaining::

            Chart(df).line('date', 'sales').grid().set_legend().show()

        Supported chart types:
            line, bar, scatter, histogram, boxplot, pie, heatmap, area,
            violin, lollipop, ombrothermic, radar, waterfall, bump,
            ridgeline, treemap, hexbin, parallel_coordinates, dumbbell,
            streamgraph, gantt, calendar_heatmap, sankey.

    FR: Constructeur de graphiques fluide qui encapsule matplotlib pour
        les DataFrames pandas. Chaque méthode retourne ``self`` pour
        permettre le chaînage::

            Chart(df).line('date', 'ventes').grid().set_legend().show()

        Types de graphiques disponibles :
            line, bar, scatter, histogram, boxplot, pie, heatmap, area,
            violin, lollipop, ombrothermic, radar, waterfall, bump,
            ridgeline, treemap, hexbin, parallel_coordinates, dumbbell,
            streamgraph, gantt, calendar_heatmap, sankey.

    Attributes / Attributs:
        data (pd.DataFrame):
            EN: The DataFrame passed at construction.
            FR: Le DataFrame fourni à la construction.
        fig (plt.Figure):
            EN: The underlying matplotlib Figure.
            FR: La Figure matplotlib sous-jacente.
        ax (plt.Axes):
            EN: The primary matplotlib Axes.
            FR: L'Axes matplotlib principal.
        chart_type (str):
            EN: Name of the last chart type drawn.
            FR: Nom du dernier type de graphique tracé.
        custom_palettes (dict):
            EN: Registry of user-defined color palettes.
            FR: Registre des palettes de couleurs définies par l'utilisateur.
        current_palette:
            EN: Currently active color palette.
            FR: Palette de couleurs actuellement active.
    """

    # Coins arrondis appliqués par défaut à tous les graphiques (points) ;
    # Chart.default_round = 0 les désactive pour toute la session, .rounded(0) pour un graphique.
    default_round: float = 8.0
    # Graphiques dont les formes doivent rester jointives : pas d'arrondi par défaut
    # (.rounded(r) reste possible explicitement).
    _NO_DEFAULT_ROUND = frozenset({'soil_texture', 'ternary', 'calendar_heatmap', 'sankey', 'mesh',
                                   'soil_profile', 'climate_stripes', 'seaborn.jointplot',
                                   'exchange_complex'})

    def __init__(self, data: pd.DataFrame, figsize: Optional[Tuple[float, float]] = None,
                 theme: Optional[str] = None, dpi: Optional[float] = None, panel=None):
        """
        EN: Initialise a Chart from a pandas DataFrame.
        FR: Initialise un Chart à partir d'un DataFrame pandas.

        Args / Paramètres:
            data (pd.DataFrame):
                EN: The dataset to visualise.
                FR: Le jeu de données à visualiser.
            figsize (Tuple[float, float]):
                EN: Figure width and height in inches. Default 16 × 10 cm (FIGSIZE);
                    cm(16, 10) gives a size in centimetres. Also applies to seaborn grids
                    (relplot, displot, catplot, lmplot, jointplot, pairplot, clustermap).
                FR: Largeur et hauteur de la figure en pouces. Défaut 16 × 10 cm (FIGSIZE) ;
                    cm(16, 10) donne une taille en centimètres. S'applique aussi aux grilles
                    seaborn (relplot, displot, catplot, lmplot, jointplot, pairplot, clustermap).
            theme (str, optional):
                EN: Theme name (see list_themes()) for this chart only (font() included):
                    the previous theme comes back at show() or at the next Chart.
                    Use set_theme() to change the theme of all charts.
                FR: Nom d'un thème (voir list_themes()) pour ce seul graphique (font()
                    compris) : le thème précédent revient au show() ou au Chart suivant.
                    set_theme() change le thème de tous les graphiques.
            dpi (float, optional):
                EN: Resolution (dots per inch) for display and, by default, for save().
                    Default: the theme's (figure.dpi for display, 400 for save()).
                FR: Résolution (points par pouce) à l'affichage et, par défaut, pour save().
                    Défaut : celle du thème (figure.dpi à l'affichage, 400 pour save()).
            panel (optional):
                EN: A panel of a Panels figure (panels[0], panels['A']…) or any matplotlib
                    SubFigure: the chart is drawn there instead of in its own figure;
                    figsize and dpi then come from the Panels figure.
                FR: Un panneau d'une figure Panels (panels[0], panels['A']…) ou toute
                    SubFigure matplotlib : le graphique y est dessiné au lieu d'avoir sa propre
                    figure ; figsize et dpi viennent alors de la figure Panels.

        Returns / Retourne:
            Chart: EN: The Chart instance (for chaining). / FR: L'instance Chart (pour le chaînage).

        Example / Exemple:
            chart = Chart(df)
            chart = Chart(df, figsize=(14, 8), theme='pluto')
            chart = Chart(df, figsize=cm(24, 12), dpi=200)
            panels = Panels(1, 2); Chart(df, panel=panels[0]).line('date', 'ventes')
        """
        _restore()   # défait le thème local du graphique précédent
        if theme is not None:
            _local_theme(theme)
        self.data = data
        self._figsize = figsize    # None : taille par défaut (FIGSIZE, height/aspect pour seaborn)
        self._dpi = dpi
        self._theme = theme                       # repris par animate() pour chaque image
        self._panels_owner = None                 # figure Panels qui contient ce graphique
        if panel is None:
            self.fig, self.ax = plt.subplots(figsize=figsize or FIGSIZE, dpi=dpi)
        else:
            self._attach_to_panel(panel, theme)
        self.chart_type = None
        self.custom_palettes = {}
        self.current_palette = None
        self.sns_grid = None  # grille seaborn (pairplot, jointplot, clustermap…) le cas échéant
        self._round_radius = Chart.default_round   # coins arrondis par défaut (voir rounded)
        self._round_explicit = False
        self._lang = None                         # langue choisie par translate()

    # ──────────────────────────────────────── Panels / Panneaux

    def _attach_to_panel(self, panel, theme: Optional[str]) -> None:
        """Dessine ce graphique dans une sous-figure (panneau d'une figure Panels)."""
        from matplotlib.figure import SubFigure
        if not isinstance(panel, SubFigure):
            raise TypeError("panel= attend un panneau de Panels (panels[0], panels['A']…) "
                            "ou une SubFigure matplotlib")
        owner = getattr(panel, '_plutovizu_panels', None)
        if owner is not None and panel in owner._used:
            raise ValueError('Ce panneau contient déjà un graphique : un Chart par panneau')
        if self._figsize is not None:
            warnings.warn('figsize est ignoré dans un panneau : la taille vient de Panels',
                          stacklevel=3)
        self.fig = panel
        if theme is not None:                     # fond du panneau aux couleurs du thème local
            self.fig.set_facecolor(plt.rcParams['figure.facecolor'])
        self.ax = self.fig.add_subplot()
        self._panels_owner = owner
        if owner is not None:
            owner._register(panel, self)

    @property
    def _root(self):
        """Figure racine : la figure du graphique, ou celle qui contient son panneau."""
        return self.fig.get_figure(root=True)

    @property
    def _in_panel(self) -> bool:
        return self.fig is not self._root

    def _size_inches(self) -> np.ndarray:
        """Largeur et hauteur (pouces) de la figure du graphique, ou de son panneau."""
        if not self._in_panel:
            return self.fig.get_size_inches()
        return np.asarray(self.fig.bbox.size) / self.fig.dpi

    def _no_panel(self, what: str) -> None:
        if self._in_panel:
            raise ValueError(f'{what} crée sa propre figure : impossible dans un panneau de Panels')

    def _finalize(self) -> None:
        """Dernières retouches avant affichage ou enregistrement."""
        self._apply_translation()   # avant la mise en page : la longueur des textes change
        self._legends_outside()
        self._apply_rounding()

    # ──────────────────────────────────────── Appearance / Apparence

    def title(self, title: str, fontsize: Optional[int] = None, fontweight: Optional[str] = None,
              color: Optional[str] = None, pad: Optional[float] = None,
              loc: Optional[str] = None, **kwargs) -> 'Chart':
        """
        EN: Set the chart title. Options left to None follow the active theme.
        FR: Définit le titre du graphique. Les options laissées à None suivent le thème actif.

        Args / Paramètres:
            title (str):
                EN: Title text.
                FR: Texte du titre.
            fontsize (int, optional):
                EN: Font size. Default: theme.
                FR: Taille de la police. Défaut : thème.
            fontweight (str, optional):
                EN: Font weight ('normal', 'bold', 'light'…). Default: theme.
                FR: Graisse de la police. Défaut : thème.
            color (str, optional):
                EN: Title color. Default: theme.
                FR: Couleur du titre. Défaut : thème.
            pad (float, optional):
                EN: Padding above the axes in points. Default: theme.
                FR: Espace au-dessus des axes en points. Défaut : thème.
            loc (str, optional):
                EN: Alignment: 'left', 'center' or 'right'. Default: theme.
                FR: Alignement : 'left', 'center' ou 'right'. Défaut : thème.
            **kwargs:
                EN: Other matplotlib Text options, e.g. fontproperties=load_font('Inter', 'bold').
                FR: Autres options de texte matplotlib, ex. fontproperties=load_font('Inter', 'bold').

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.title('Ventes annuelles', fontsize=18, color='steelblue')
            chart.title('Ventes', fontproperties=load_font('Inter', 'semibold'))
        """
        if 'fontproperties' in kwargs:  # police choisie : garder la taille du titre du thème
            fp = fm.FontProperties._from_any(kwargs['fontproperties']).copy()
            fp.set_size(fontsize or plt.rcParams['axes.titlesize'])
            kwargs['fontproperties'] = fp
        if self.sns_grid is not None or getattr(self, '_panels', False):  # plusieurs panneaux : titre général
            self.fig.suptitle(title, y=1.02, **_opts(fontsize=fontsize, fontweight=fontweight,
                                                     color=color), **kwargs)
            return self
        if getattr(self, '_subtitle', None) is not None and pad is None:
            pad = self._subtitle_pad                  # place laissée au sous-titre
        self.ax.set_title(title, **_opts(fontsize=fontsize, fontweight=fontweight,
                                         color=color, pad=pad, loc=loc), **kwargs)
        return self

    def subtitle(self, text: str, fontsize: Optional[float] = None, color: Optional[str] = None,
                 **kwargs) -> 'Chart':
        """
        EN: Subtitle under the title (smaller, lighter), aligned like the title. Accepts
            matplotlib Text options (fontproperties=load_font('Inter'), fontstyle…).
        FR: Sous-titre sous le titre (plus petit, plus clair), aligné comme le titre. Accepte
            les options de texte matplotlib (fontproperties=load_font('Inter'), fontstyle…).

        Example / Exemple:
            chart.title('Adoptions au refuge').subtitle('Chiens et chats : 96 % des adoptions')
        """
        size = fontsize or plt.rcParams['font.size'] * 1.1
        if 'fontproperties' in kwargs:
            fp = fm.FontProperties._from_any(kwargs['fontproperties']).copy()
            fp.set_size(size)
            kwargs['fontproperties'] = fp
        else:
            kwargs['fontsize'] = size
        if getattr(self, '_subtitle', None) is not None:
            self._subtitle.remove()
        loc = next((l for l in ('left', 'center', 'right') if self.ax.get_title(loc=l)),
                   plt.rcParams['axes.titlelocation'])
        x = {'left': 0, 'center': 0.5, 'right': 1}[loc]
        gap = plt.rcParams['axes.titlepad']
        self._subtitle = self.ax.annotate(
            text, xy=(x, 1), xycoords='axes fraction', xytext=(0, gap), textcoords='offset points',
            ha=loc, va='bottom', color=color or plt.rcParams['axes.labelcolor'], **kwargs)
        # Le titre remonte de la hauteur du sous-titre (lignes × taille × interligne)
        self._subtitle_pad = gap + (text.count('\n') + 1) * size * 1.25 + 4
        if hasattr(self.ax, '_set_title_offset_trans'):
            self.ax._set_title_offset_trans(self._subtitle_pad)
        return self

    def caption(self, text: str, loc: str = 'right', fontsize: Optional[float] = None,
                color: Optional[str] = None, **kwargs) -> 'Chart':
        """
        EN: Source / credits line under the chart (below the x-axis labels), small and light.
        FR: Ligne de source / crédits sous le graphique (sous les étiquettes de l'axe x),
            petite et discrète.

        Args / Paramètres:
            loc (str): EN/FR: 'right' (défaut), 'left' ou 'center'.

        Example / Exemple:
            chart.caption('Source : NASA · Graphique : plutovizu')
        """
        from matplotlib.transforms import Bbox
        ax = self.ax

        def under_axes(renderer):     # axe, graduations x, et légendes placées dessous
            box = ax.get_window_extent(renderer)
            boxes = [box, ax.xaxis.get_tightbbox(renderer) or box]
            for leg in filter(None, [a.get_legend() for a in self.fig.axes] + list(self.fig.legends)):
                lb = leg.get_window_extent(renderer)
                if lb.y1 <= box.y0 + 1:
                    boxes.append(lb)
            return Bbox.union(boxes)

        x = {'left': 0, 'center': 0.5, 'right': 1}[loc]
        ax.annotate(text, xy=(x, 0), xycoords=under_axes, xytext=(0, -8),
                    textcoords='offset points', ha=loc, va='top',
                    fontsize=fontsize or plt.rcParams['font.size'] * 0.8,
                    color=color or plt.rcParams['axes.labelcolor'], **kwargs)
        return self

    def background(self, color: str, axes: bool = True) -> 'Chart':
        """
        EN: Background colour of the figure (and of the plotting area if axes=True), kept by
            show() and save().
        FR: Couleur de fond de la figure (et de la zone de tracé si axes=True), conservée
            par show() et save().

        Example / Exemple:
            chart.background('#f6eee3')
        """
        self.fig.set_facecolor(color)
        if axes:
            for ax in self.fig.axes:
                ax.set_facecolor(color)
        return self

    def labels(self, xlabel: str = None, ylabel: str = None,
               fontsize: Optional[int] = None, color: Optional[str] = None) -> 'Chart':
        """
        EN: Set the x-axis and/or y-axis labels.
        FR: Définit les étiquettes des axes x et/ou y.

        Args / Paramètres:
            xlabel (str, optional):
                EN: Label for the x-axis.
                FR: Étiquette de l'axe x.
            ylabel (str, optional):
                EN: Label for the y-axis.
                FR: Étiquette de l'axe y.
            fontsize (int, optional):
                EN: Font size for both labels. Default: theme.
                FR: Taille de la police pour les deux étiquettes. Défaut : thème.
            color (str, optional):
                EN: Text color. Default: theme.
                FR: Couleur du texte. Défaut : thème.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.labels(xlabel='Date', ylabel='Ventes (€)', fontsize=13)
        """
        opts = _opts(fontsize=fontsize, color=color)
        if self.sns_grid is not None and hasattr(self.sns_grid, 'set_axis_labels'):
            self.sns_grid.set_axis_labels(xlabel or '', ylabel or '', **opts)
            return self
        if xlabel is not None:                 # '' efface le titre de l'axe
            self.ax.set_xlabel(xlabel, **opts)
        if ylabel is not None:
            self.ax.set_ylabel(ylabel, **opts)
        return self

    def grid(self, show: bool = True, alpha: Optional[float] = None,
             linestyle: Optional[str] = None, linewidth: Optional[float] = None) -> 'Chart':
        """
        EN: Toggle and style the axes grid.
        FR: Active/désactive et stylise la grille des axes.

        Args / Paramètres:
            show (bool):
                EN: Display the grid. Default True.
                FR: Afficher la grille. Défaut True.
            alpha (float, optional):
                EN: Grid opacity, 0–1. Default: theme.
                FR: Opacité de la grille, 0–1. Défaut : thème.
            linestyle (str, optional):
                EN: Line style ('-', '--', ':', '-.'). Default: theme.
                FR: Style des traits ('-', '--', ':', '-.'). Défaut : thème.
            linewidth (float, optional):
                EN: Line width in points. Default: theme.
                FR: Épaisseur du trait en points. Défaut : thème.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.grid(alpha=0.4, linestyle='--')
        """
        opts = _opts(alpha=alpha, linestyle=linestyle, linewidth=linewidth)
        if show:
            # axis du thème : 'editorial' n'affiche que la grille horizontale
            self.ax.grid(True, axis=plt.rcParams['axes.grid.axis'], **opts)
        else:
            self.ax.grid(False)
        return self

    def tick_format(self, x=None, y=None) -> 'Chart':
        """
        EN: Format of the tick labels: a format string ('{:.0f} %', '{:,.0f} $') or a function.
        FR: Format des graduations : chaîne de format ('{:.0f} %', '{:,.0f} $') ou fonction.

        Example / Exemple:
            chart.tick_format(y='{:.0f} %')
        """
        for axis, fmt in ((self.ax.xaxis, x), (self.ax.yaxis, y)):
            if fmt:
                f = fmt.format if isinstance(fmt, str) else fmt
                axis.set_major_formatter(plt.FuncFormatter(lambda v, _, f=f: f(v)))
        return self

    def set_legend(self, show: bool = True, location: str = 'best',
                   fontsize: Optional[int] = None, frameon: Optional[bool] = None,
                   **kwargs) -> 'Chart':
        """
        EN: Show or hide the chart legend.
        FR: Affiche ou masque la légende du graphique.

        Args / Paramètres:
            show (bool):
                EN: Display the legend. Default True.
                FR: Afficher la légende. Défaut True.
            location (str):
                EN: Legend position ('best', 'upper right', 'lower left'…), or 'below':
                    under the chart, on one line.
                FR: Position de la légende ('best', 'upper right', 'lower left'…), ou
                    'below' : sous le graphique, sur une ligne.
            fontsize (int, optional):
                EN: Legend text size. Default: theme.
                FR: Taille du texte de la légende. Défaut : thème.
            frameon (bool, optional):
                EN: Draw a box around the legend. Default: theme.
                FR: Dessiner un cadre autour de la légende. Défaut : thème.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.set_legend(location='upper left', frameon=False)
            chart.set_legend(location='upper left', ncol=4)   # options de matplotlib.legend
        """
        if show and location == 'below':        # sous le graphique, sur une ligne
            n = len(self.ax.get_legend_handles_labels()[1])
            kwargs = {**self._legend_below(), 'ncol': min(max(n, 1), 6), **kwargs}
            self.ax.legend(fontsize=fontsize, frameon=frameon, **kwargs)
        elif show:
            self.ax.legend(loc=location, fontsize=fontsize, frameon=frameon, **kwargs)
        else:
            self.ax.legend().set_visible(False)
        return self

    def set_limits(self, xlim: Tuple[float, float] = None,
                   ylim: Tuple[float, float] = None) -> 'Chart':
        """
        EN: Set the visible range of the x and/or y axes.
        FR: Définit la plage visible des axes x et/ou y.

        Args / Paramètres:
            xlim (Tuple[float, float], optional):
                EN: (min, max) for the x-axis.
                FR: (min, max) pour l'axe x.
            ylim (Tuple[float, float], optional):
                EN: (min, max) for the y-axis.
                FR: (min, max) pour l'axe y.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.set_limits(xlim=(2010, 2024), ylim=(0, 1000))
        """
        if xlim:
            self.ax.set_xlim(xlim)
        if ylim:
            self.ax.set_ylim(ylim)
        return self

    def rotate_labels(self, x_rotation: float = 0, y_rotation: float = 0) -> 'Chart':
        """
        EN: Rotate the tick labels on the x and/or y axis.
        FR: Fait pivoter les étiquettes des axes x et/ou y.

        Args / Paramètres:
            x_rotation (float):
                EN: Rotation angle in degrees for x-axis tick labels. Default 0.
                FR: Angle de rotation en degrés pour l'axe x. Défaut 0.
            y_rotation (float):
                EN: Rotation angle in degrees for y-axis tick labels. Default 0.
                FR: Angle de rotation en degrés pour l'axe y. Défaut 0.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.rotate_labels(x_rotation=45)
        """
        if x_rotation:
            self.ax.tick_params(axis='x', rotation=x_rotation)
        if y_rotation:
            self.ax.tick_params(axis='y', rotation=y_rotation)
        return self

    def font(self, family: str = 'sans-serif', size: Optional[float] = None,
             weight: str = 'normal') -> 'Chart':
        """
        EN: Set the global font used across the entire chart.
            Falls back to 'sans-serif' if the requested family is not installed.
        FR: Définit la police globale utilisée sur tout le graphique.
            Revient à 'sans-serif' si la famille demandée n'est pas installée.

        Args / Paramètres:
            family (str):
                EN: Font family name or generic ('sans-serif', 'serif', 'monospace'…).
                    Use get_available_fonts() to list installed fonts.
                FR: Nom de la famille de polices ou générique ('sans-serif', 'serif'…).
                    Utiliser get_available_fonts() pour lister les polices installées.
            size (int):
                EN: Base font size in points. Default: unchanged (theme).
                FR: Taille de base de la police en points. Défaut : inchangée (thème).
            weight (str):
                EN: Font weight ('normal', 'bold', 'light'…). Default 'normal'.
                FR: Graisse de la police. Défaut 'normal'.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.font('Times New Roman', size=13, weight='bold')
        """
        available_fonts = self.get_available_fonts()
        if family not in ['sans-serif', 'serif', 'monospace', 'fantasy', 'cursive'] \
                and family not in available_fonts:
            try:  # pas installée : Google Fonts via pyfonts (téléchargée une fois, en cache)
                load_font(family, weight=weight)
            except Exception:
                warnings.warn(f"Police '{family}' introuvable (ni installée, ni sur Google Fonts) : "
                              "'sans-serif' utilisée.", stacklevel=2)
                family = 'sans-serif'
            else:     # graisses usuelles aussi : title(fontweight='light'), texte en gras…
                for w, it in (('light', False), ('bold', False), ('regular', True), ('bold', True)):
                    try:
                        load_font(family, weight=w, italic=it)
                    except Exception:
                        pass
                # Recherche de police mise en cache par matplotlib : à refaire avec les graisses
                if hasattr(fm.FontManager._findfont_cached, 'cache_clear'):
                    fm.FontManager._findfont_cached.cache_clear()
        plt.rcParams.update(_opts(**{'font.family': family, 'font.size': size,
                                     'font.weight': weight}))
        # Textes déjà créés (titre, axes, graduations) : même police
        import matplotlib.text as mtext
        for t in self.fig.findobj(mtext.Text):
            t.set_fontfamily(family)
        for ax in self.fig.axes:
            ax.tick_params(labelfontfamily=family)
        return self

    # ──────────────────────────────────────── Color / Couleur

    def set_colors(self, colors: Union[str, List[str]] = None) -> 'Chart':
        """
        EN: Apply a color palette to the chart, before or after the drawing method
            (elements already drawn with the previous palette are recoloured).
            Accepts a seaborn palette name, a matplotlib colormap name, one of the
            2,700 pypalettes palettes (e.g. 'Cross', 'Hiroshige'), a custom palette name
            (created with create_custom_palette), or a list of color strings.
        FR: Applique une palette de couleurs au graphique, avant ou après la méthode de
            tracé (les éléments déjà tracés avec l'ancienne palette sont recolorés).
            Accepte un nom de palette seaborn, un colormap matplotlib, une des 2 700
            palettes pypalettes (ex. 'Cross', 'Hiroshige'), un nom de palette
            personnalisée (créée avec create_custom_palette), ou une liste de couleurs.

        Args / Paramètres:
            colors (Union[str, List[str]], optional):
                EN: Palette name string or explicit list of colors.
                FR: Nom de la palette ou liste explicite de couleurs.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.set_colors('deep')
            chart.set_colors('Cross')                     # pypalettes
            chart.set_colors(['#e63946', '#457b9d', '#1d3557'])
        """
        if colors:
            if isinstance(colors, str):
                if colors in self.custom_palettes:
                    colors = self.custom_palettes[colors]
                else:  # palette seaborn ou colormap matplotlib, sinon pypalettes
                    try:
                        colors = sns.color_palette(colors)
                    except Exception:
                        found = pypalette_colors(colors)
                        if found is None:
                            raise ValueError(f"Palette '{colors}' inconnue (seaborn, matplotlib, "
                                             "pypalettes ou personnalisée)") from None
                        colors = found
            self._apply_palette(colors)
        return self

    def _apply_palette(self, colors) -> None:
        """Applique une palette à CE graphique seulement (pas aux réglages globaux). Appelée
        après le tracé, recolore aussi ce qui est déjà dessiné : l'ordre dans la chaîne
        (set_colors avant ou après la méthode de tracé) n'a pas d'importance."""
        old = self._palette()
        self.current_palette = [mcolors.to_hex(c) for c in colors]
        self.ax.set_prop_cycle(color=self.current_palette)
        self._recolor(old, self.current_palette)

    def _recolor(self, old: List[str], new: List[str]) -> None:
        """Remplace, dans les éléments déjà tracés, la i-ème couleur de l'ancienne palette par
        la i-ème de la nouvelle (transparence conservée). Les couleurs de structure du thème
        (texte, fond, axes, grille) ne sont jamais touchées."""
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.collections import Collection
        import matplotlib.text as mtext
        rc = plt.rcParams
        keep = {mcolors.to_hex(rc[k]) for k in ('text.color', 'axes.edgecolor', 'axes.facecolor',
                                                'figure.facecolor', 'grid.color', 'axes.labelcolor')
                if mcolors.is_color_like(rc[k])}
        swap_map = {}
        for o, n in zip(old, new):
            h = mcolors.to_hex(o)
            if h not in keep:
                swap_map.setdefault(h, n)
        if not swap_map or all(k == v for k, v in swap_map.items()):
            return

        def swap(c):
            """Couleur rgba → nouvelle couleur (même alpha), ou None si hors palette."""
            if isinstance(c, str) and c in ('none', 'auto'):
                return None
            rgba = mcolors.to_rgba(c)
            n = swap_map.get(mcolors.to_hex(rgba))
            return None if n is None or rgba[3] == 0 else mcolors.to_rgba(n, rgba[3])

        for a in self.fig.findobj():
            if isinstance(a, Line2D):
                for get, set_ in (('get_color', 'set_color'), ('get_markerfacecolor', 'set_markerfacecolor'),
                                  ('get_markeredgecolor', 'set_markeredgecolor')):
                    n = swap(getattr(a, get)())
                    if n is not None:
                        getattr(a, set_)(n)
            elif isinstance(a, Patch):
                for get, set_ in (('get_facecolor', 'set_facecolor'), ('get_edgecolor', 'set_edgecolor')):
                    n = swap(getattr(a, get)())
                    if n is not None:
                        getattr(a, set_)(n)
            elif isinstance(a, Collection) and a.get_array() is None:   # pas les couleurs d'un cmap
                for get, set_ in (('get_facecolor', 'set_facecolor'), ('get_edgecolor', 'set_edgecolor')):
                    cols = getattr(a, get)()
                    if len(cols):
                        new_cols = [swap(c) or tuple(c) for c in cols]
                        if any(swap(c) for c in cols):
                            getattr(a, set_)(new_cols)
            elif isinstance(a, mtext.Text):
                n = swap(a.get_color())
                if n is not None:
                    a.set_color(n)
        for ax in self.fig.axes:                           # graduations colorées (2 axes y…)
            for axis in (ax.xaxis, ax.yaxis):
                labels = axis.get_ticklabels()
                n = swap(labels[0].get_color()) if labels else None
                if n is not None:
                    axis.set_tick_params(labelcolor=n)

    def create_custom_palette(self, name: str, colors: List[str],
                              save_palette: bool = True) -> 'Chart':
        """
        EN: Define and optionally register a named custom color palette.
            Invalid color strings are skipped with a warning;
            raises ValueError if none is valid.
        FR: Définit et enregistre optionnellement une palette de couleurs nommée.
            Les couleurs invalides sont ignorées avec un avertissement ;
            lève ValueError si aucune n'est valide.

        Args / Paramètres:
            name (str):
                EN: Identifier for the palette (used in set_colors).
                FR: Identifiant de la palette (utilisé dans set_colors).
            colors (List[str]):
                EN: List of color values — hex codes, CSS names, RGB tuples…
                FR: Liste de valeurs de couleur — codes hex, noms CSS, tuples RGB…
            save_palette (bool):
                EN: Register the palette so it can be reused by name. Default True.
                FR: Enregistre la palette pour la réutiliser par son nom. Défaut True.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.create_custom_palette('brand', ['#003049', '#d62828', '#f77f00'])
            chart.set_colors('brand')
        """
        valid_colors = []
        for color in colors:
            try:
                mcolors.to_rgba(color)
                valid_colors.append(color)
            except ValueError:
                warnings.warn(f"Invalid color '{color}' ignored", stacklevel=2)
        if not valid_colors:
            raise ValueError("No valid colors provided")
        if save_palette:
            self.custom_palettes[name] = valid_colors
        self._apply_palette(valid_colors)
        return self

    def get_available_palettes(self, include_custom: bool = True,
                               include_seaborn: bool = True,
                               include_matplotlib: bool = True,
                               include_pypalettes: bool = True) -> Dict[str, List[str]]:
        """
        EN: Return a catalogue of all available color palettes grouped by category.
        FR: Retourne un catalogue de toutes les palettes disponibles, groupées par catégorie.

        Args / Paramètres:
            include_custom (bool):
                EN: Include user-defined palettes. Default True.
                FR: Inclure les palettes définies par l'utilisateur. Défaut True.
            include_seaborn (bool):
                EN: Include seaborn built-in palettes. Default True.
                FR: Inclure les palettes intégrées de seaborn. Défaut True.
            include_matplotlib (bool):
                EN: Include matplotlib colormaps. Default True.
                FR: Inclure les colormaps matplotlib. Défaut True.
            include_pypalettes (bool):
                EN: Include the pypalettes palettes (qualitative, sequential, diverging, other).
                FR: Inclure les palettes pypalettes (qualitatives, séquentielles, divergentes, autres).

        Returns / Retourne:
            Dict[str, List[str]]:
                EN: Keys are category names; values are lists of palette/colormap names.
                FR: Les clés sont les noms de catégories; les valeurs sont des listes de noms.

        Example / Exemple:
            palettes = chart.get_available_palettes(include_matplotlib=False)
            print(palettes['seaborn_qualitative'])
        """
        palettes = {
            'custom': [],
            'seaborn_qualitative': [],
            'seaborn_sequential': [],
            'seaborn_diverging': [],
            'matplotlib_sequential': [],
            'matplotlib_diverging': [],
            'matplotlib_cyclic': [],
            'matplotlib_qualitative': []
        }
        if include_custom:
            palettes['custom'] = list(self.custom_palettes.keys())
        if include_seaborn:
            palettes['seaborn_qualitative'] = [
                'deep', 'muted', 'bright', 'pastel', 'dark', 'colorblind',
                'Set1', 'Set2', 'Set3', 'Paired', 'tab10', 'tab20'
            ]
            palettes['seaborn_sequential'] = [
                'Blues', 'BuGn', 'BuPu', 'GnBu', 'Greens', 'Greys', 'Oranges',
                'OrRd', 'PuBu', 'PuBuGn', 'PuRd', 'Purples', 'RdPu', 'Reds',
                'YlGn', 'YlGnBu', 'YlOrBr', 'YlOrRd', 'rocket', 'mako', 'flare', 'crest'
            ]
            palettes['seaborn_diverging'] = [
                'BrBG', 'PiYG', 'PRGn', 'PuOr', 'RdBu', 'RdGy', 'RdYlBu',
                'RdYlGn', 'Spectral', 'coolwarm', 'bwr', 'seismic', 'icefire', 'vlag'
            ]
        if include_matplotlib:
            palettes['matplotlib_sequential'] = [
                'viridis', 'plasma', 'inferno', 'magma', 'cividis',
                'Greys', 'Purples', 'Blues', 'Greens', 'Oranges', 'Reds',
                'YlOrBr', 'YlOrRd', 'OrRd', 'PuRd', 'RdPu', 'BuPu',
                'GnBu', 'PuBu', 'YlGnBu', 'PuBuGn', 'BuGn', 'YlGn'
            ]
            palettes['matplotlib_diverging'] = [
                'PiYG', 'PRGn', 'BrBG', 'PuOr', 'RdGy', 'RdBu',
                'RdYlBu', 'RdYlGn', 'Spectral', 'coolwarm', 'bwr', 'seismic'
            ]
            palettes['matplotlib_cyclic'] = ['twilight', 'twilight_shifted', 'hsv']
            palettes['matplotlib_qualitative'] = [
                'Pastel1', 'Pastel2', 'Paired', 'Accent', 'Dark2',
                'Set1', 'Set2', 'Set3', 'tab10', 'tab20', 'tab20b', 'tab20c'
            ]
        if include_pypalettes:
            for name, kind in sorted(pypalettes_catalogue().items()):
                palettes.setdefault(f'pypalettes_{kind}', []).append(name)
        return palettes

    @staticmethod
    def print_available_palettes(category: str = 'all', limit: int = None) -> None:
        """
        EN: Print the catalogue of available palettes to the console.
        FR: Affiche le catalogue des palettes disponibles dans la console.

        Args / Paramètres:
            category (str):
                EN: Filter output: 'all', 'seaborn', 'matplotlib', 'pypalettes', 'custom',
                    or any specific sub-category key. Default 'all'.
                FR: Filtre la sortie : 'all', 'seaborn', 'matplotlib', 'pypalettes', 'custom',
                    ou toute clé de sous-catégorie. Défaut 'all'.
            limit (int, optional):
                EN: Maximum palettes to show per category.
                FR: Nombre maximum de palettes à afficher par catégorie.

        Returns / Retourne:
            None

        Example / Exemple:
            Chart.print_available_palettes(category='seaborn', limit=5)
        """
        temp_chart = Chart(pd.DataFrame({'x': [1], 'y': [1]}))
        palettes = temp_chart.get_available_palettes()
        if category == 'all':
            categories_to_show = list(palettes.keys())
        elif category == 'seaborn':
            categories_to_show = [k for k in palettes if k.startswith('seaborn')]
        elif category == 'matplotlib':
            categories_to_show = [k for k in palettes if k.startswith('matplotlib')]
        elif category == 'pypalettes':
            categories_to_show = [k for k in palettes if k.startswith('pypalettes')]
        elif category in palettes:
            categories_to_show = [category]
        else:
            raise ValueError(f"Unknown category '{category}'. Available: "
                             f"{['all', 'seaborn', 'matplotlib', 'pypalettes', *palettes]}")
        print("Available Color Palettes:")
        print("=" * 50)
        for cat in categories_to_show:
            if palettes[cat]:
                print(f"\n{cat.replace('_', ' ').title()}:")
                print("-" * 30)
                palette_list = palettes[cat][:limit] if limit else palettes[cat]
                for i, p in enumerate(palette_list, 1):
                    print(f"{i:3d}. {p}")
                if limit and len(palettes[cat]) > limit:
                    print(f"    ... and {len(palettes[cat]) - limit} more")

    def preview_palette(self, palette_name: str, n_colors: int = 8) -> 'Chart':
        """
        EN: Render a horizontal color-bar preview of the given palette.
            Supports custom palettes, seaborn palettes, matplotlib colormaps and pypalettes.
        FR: Affiche un aperçu horizontal de la palette sous forme de barre de couleurs.
            Supporte les palettes personnalisées, seaborn, les colormaps matplotlib et pypalettes.

        Args / Paramètres:
            palette_name (str):
                EN: Name of the palette or colormap to preview.
                FR: Nom de la palette ou du colormap à prévisualiser.
            n_colors (int):
                EN: Number of color swatches to show. Default 8.
                FR: Nombre d'échantillons de couleur à afficher. Défaut 8.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.preview_palette('viridis', n_colors=10)
            chart.preview_palette('brand')   # palette personnalisée / custom
        """
        if palette_name in self.custom_palettes:
            colors = self.custom_palettes[palette_name][:n_colors]
        else:
            try:
                colors = sns.color_palette(palette_name, n_colors)
            except Exception:
                try:
                    cmap = matplotlib.colormaps[palette_name]
                    colors = [cmap(i / max(n_colors - 1, 1)) for i in range(n_colors)]
                except KeyError:
                    colors = pypalette_colors(palette_name)
                    if colors is None:
                        raise ValueError(f"Palette '{palette_name}' not found") from None
                    colors = colors[:n_colors]
        self.ax.clear()
        for i, color in enumerate(colors):
            self.ax.barh(0, 1, left=i, color=color, edgecolor='white', linewidth=0.5)
        self.ax.set_xlim(0, len(colors))
        self.ax.set_ylim(-0.5, 0.5)
        self.ax.set_yticks([])
        self.ax.set_xticks(range(len(colors)))
        self.ax.set_xticklabels([f"C{i+1}" for i in range(len(colors))])
        self.ax.set_title(f"Palette Preview: {palette_name}")
        for i, color in enumerate(colors):
            color_text = color if isinstance(color, str) else mcolors.to_hex(color)
            self.ax.text(i + 0.5, 0, color_text, ha='center', va='center',
                         rotation=90, fontsize=8, color='white', weight='bold')
        return self

    def generate_gradient_palette(self, name: str, start_color: str, end_color: str,
                                  n_colors: int = 10, save_palette: bool = True) -> 'Chart':
        """
        EN: Generate a smooth linear gradient palette between two colors
            and optionally register it under the given name.
        FR: Génère une palette en dégradé linéaire entre deux couleurs
            et l'enregistre optionnellement sous le nom donné.

        Args / Paramètres:
            name (str):
                EN: Identifier for the palette.
                FR: Identifiant de la palette.
            start_color (str):
                EN: Starting color (any matplotlib-compatible color string).
                FR: Couleur de départ (toute chaîne de couleur compatible matplotlib).
            end_color (str):
                EN: Ending color.
                FR: Couleur d'arrivée.
            n_colors (int):
                EN: Number of steps in the gradient. Default 10.
                FR: Nombre d'étapes dans le dégradé. Défaut 10.
            save_palette (bool):
                EN: Register the palette for later reuse. Default True.
                FR: Enregistre la palette pour une réutilisation ultérieure. Défaut True.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.generate_gradient_palette('ocean', '#003049', '#fcbf49', n_colors=8)
            chart.set_colors('ocean')
        """
        start_rgb = mcolors.to_rgba(start_color)  # lève ValueError si couleur invalide
        end_rgb = mcolors.to_rgba(end_color)
        colors = []
        for i in range(n_colors):
            ratio = i / max(n_colors - 1, 1)
            r = start_rgb[0] * (1 - ratio) + end_rgb[0] * ratio
            g = start_rgb[1] * (1 - ratio) + end_rgb[1] * ratio
            b = start_rgb[2] * (1 - ratio) + end_rgb[2] * ratio
            a = start_rgb[3] * (1 - ratio) + end_rgb[3] * ratio
            colors.append(mcolors.to_hex((r, g, b, a)))
        if save_palette:
            self.custom_palettes[name] = colors
        self._apply_palette(colors)
        return self

    # ──────────────────────────────────────── Fonts / Polices

    def get_available_fonts(self, pattern: str = None, sort: bool = True) -> List[str]:
        """
        EN: Return all font families installed on the system (instance method version).
            Identical to the module-level get_fonts() function.
        FR: Retourne toutes les familles de polices installées sur le système (méthode d'instance).
            Identique à la fonction de module get_fonts().

        Args / Paramètres:
            pattern (str, optional):
                EN: Case-insensitive substring filter.
                FR: Filtre par sous-chaîne, insensible à la casse.
            sort (bool):
                EN: Sort alphabetically. Default True.
                FR: Trier alphabétiquement. Défaut True.

        Returns / Retourne:
            List[str]: EN: Font family names. / FR: Noms des familles de polices.

        Example / Exemple:
            chart.get_available_fonts(pattern='Calibri')
        """
        fonts = [f.name for f in fm.fontManager.ttflist]
        fonts = list(set(fonts))
        if pattern:
            fonts = [font for font in fonts if pattern.lower() in font.lower()]
        if sort:
            fonts.sort()
        return fonts

    @staticmethod
    def print_available_fonts(pattern: str = None, limit: int = None) -> None:
        """
        EN: Print the list of installed fonts to the console, with optional filtering.
        FR: Affiche la liste des polices installées dans la console, avec filtrage optionnel.

        Args / Paramètres:
            pattern (str, optional):
                EN: Case-insensitive substring filter (e.g. 'Arial').
                FR: Filtre par sous-chaîne, insensible à la casse (ex. 'Arial').
            limit (int, optional):
                EN: Maximum number of fonts to display.
                FR: Nombre maximum de polices à afficher.

        Returns / Retourne:
            None

        Example / Exemple:
            Chart.print_available_fonts(pattern='Times', limit=10)
        """
        temp_chart = Chart(pd.DataFrame({'x': [1], 'y': [1]}))
        fonts = temp_chart.get_available_fonts(pattern)
        if limit:
            fonts = fonts[:limit]
        filtre = f' (filtered by "{pattern}")' if pattern else ''
        print(f"Available fonts{filtre}: {len(fonts)} found")
        print("-" * 50)
        for i, font in enumerate(fonts, 1):
            print(f"{i:3d}. {font}")
        full = temp_chart.get_available_fonts(pattern)
        if limit and len(full) > limit:
            print(f"\n... and {len(full) - limit} more fonts")

    # ──────────────────────────────────────── Internal helpers / Aides internes

    def _palette(self) -> List[str]:
        """Couleurs de ce graphique : la palette choisie (set_colors…), sinon celles du thème."""
        return (getattr(self, 'current_palette', None)
                or plt.rcParams['axes.prop_cycle'].by_key()['color'])

    def _diverging_cmap(self) -> mcolors.Colormap:
        """Échelle divergente tirée du thème : 2e couleur ← couleur du fond → 1re couleur."""
        p = self._palette()
        return mcolors.LinearSegmentedColormap.from_list(
            'plutovizu_divergent', [p[1 % len(p)], plt.rcParams['axes.facecolor'], p[0]])

    @staticmethod
    def _ink_on(color) -> str:
        """Couleur de texte lisible (presque noir ou blanc) sur un fond de couleur donnée."""
        r, g, b, _ = mcolors.to_rgba(color)
        return '#111111' if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else 'white'

    @staticmethod
    def _error(values: pd.Series, error: str) -> float:
        """Erreur d'une série : 'se' (erreur type), 'sd' (écart-type) ou 'ci95'."""
        n = values.count()
        sd = values.std(ddof=1) if n > 1 else 0.0
        if error == 'sd':
            return sd
        se = sd / np.sqrt(n) if n else 0.0
        if error == 'se':
            return se
        if error == 'ci95':
            from scipy import stats
            return stats.t.ppf(0.975, n - 1) * se if n > 1 else 0.0
        raise ValueError(f"error doit valoir 'se', 'sd' ou 'ci95', pas '{error}'")

    def _replace_axes(self, **kwargs):
        """Remplace l'axe courant (projection polaire, 3D…)."""
        self.fig.delaxes(self.ax)
        self.ax = self.fig.add_subplot(111, **kwargs)
        if kwargs.get('projection') == '3d':  # panneaux 3D à la couleur du thème
            for axis in (self.ax.xaxis, self.ax.yaxis, self.ax.zaxis):
                axis.set_pane_color(mcolors.to_rgba(plt.rcParams['axes.facecolor']))
        return self.ax

    def _as_grid(self, x: str, y: str, *z: str):
        """Si (x, y) forment une grille régulière complète, retourne (xs, ys, [Z…]) avec
        Z de forme (len(ys), len(xs)) ; sinon None (points irréguliers)."""
        d = self.data[[x, y, *z]].dropna()
        xs, ys = np.sort(d[x].unique()), np.sort(d[y].unique())
        if len(xs) * len(ys) != len(d) or d.duplicated([x, y]).any() or min(len(xs), len(ys)) < 2:
            return None
        return xs, ys, [d.pivot(index=y, columns=x, values=col).reindex(index=ys, columns=xs)
                        .to_numpy(float) for col in z]

    def _legend_below(self, inches: float = 0.5) -> Dict[str, Any]:
        """Options de légende centrée sous l'axe, à `inches` pouces du bas du graphique
        (sous les graduations et le titre de l'axe), quelle que soit la taille de la figure."""
        import matplotlib.transforms as mtransforms
        below = self.ax.transAxes + mtransforms.ScaledTranslation(0, -inches, self.fig.dpi_scale_trans)
        return dict(loc='upper center', bbox_to_anchor=(0.5, 0), bbox_transform=below)

    def _concise_dates(self, column: str) -> None:
        """Dates en abscisse : graduations compactes (« juin », « 15 »…) au lieu de dates complètes."""
        if pd.api.types.is_datetime64_any_dtype(self.data[column]):
            import matplotlib.dates as mdates
            locator = mdates.AutoDateLocator()
            self.ax.xaxis.set_major_locator(locator)
            self.ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    def _colorbar(self, mappable, label: str):
        cbar = self.fig.colorbar(mappable, ax=self.ax)
        cbar.set_label(label)
        cbar.outline.set_visible(False)
        return cbar

    # Couleurs conventionnelles par défaut (température rouge, pluie bleue) : elles portent
    # le sens du graphique ; chacune reste réglable.

    # Calculs dans plutovizu.ecology (GLM, lissage, ordination, diversité) ; ici le tracé.

    # ──────────────────────────────────────── Utilities / Utilitaires

    def add_annotation(self, x: float, y: float, text: str,
                       fontsize: int = 10, color: Optional[str] = None,
                       arrow: bool = False, arrowprops: Optional[dict] = None) -> 'Chart':
        """
        EN: Add a text annotation (optionally with an arrow) at coordinates (x, y).
        FR: Ajoute une annotation textuelle (optionnellement avec une flèche) aux coordonnées (x, y).

        Args / Paramètres:
            x (float):
                EN: x-coordinate in data space.
                FR: Coordonnée x dans l'espace des données.
            y (float):
                EN: y-coordinate in data space.
                FR: Coordonnée y dans l'espace des données.
            text (str):
                EN: Annotation text.
                FR: Texte de l'annotation.
            fontsize (int):
                EN: Font size. Default 10.
                FR: Taille de la police. Défaut 10.
            color (str):
                EN: Text color. Default 'black'.
                FR: Couleur du texte. Défaut 'black'.
            arrow (bool):
                EN: Draw an arrow pointing to (x, y). Default False.
                FR: Dessiner une flèche pointant vers (x, y). Défaut False.
            arrowprops (dict, optional):
                EN: Matplotlib arrowprops dict (overrides default arrow style).
                FR: Dictionnaire arrowprops matplotlib (remplace le style de flèche par défaut).

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.add_annotation(2020, 500, 'Pic COVID', arrow=True, color='red')
        """
        color = color or plt.rcParams['text.color']
        if arrow and arrowprops is None:
            arrowprops = dict(arrowstyle='->', color=color)
        self.ax.annotate(text, xy=(x, y), fontsize=fontsize, color=color,
                         arrowprops=arrowprops if arrow else None)
        return self

    def annotation(self, text: str, xy: Tuple[float, float], xytext: Tuple[float, float],
                   radius: float = 0.3, color: Optional[str] = None,
                   arrow_color: Optional[str] = None, fontsize: Optional[float] = None,
                   fontweight: Optional[str] = None, width: float = 1.2,
                   head_width: float = 3.5, head_length: float = 6.0, coords: str = 'data',
                   **text_kwargs) -> 'Chart':
        """
        EN: Annotation with a curved arrow (drawarrow): the text is written at `xytext` and
            an arrow goes from the text to the annotated point `xy`. The text is aligned
            automatically so the arrow starts at its edge.
        FR: Annotation avec une flèche courbe (drawarrow) : le texte est écrit en `xytext` et
            une flèche part du texte vers le point annoté `xy`. Le texte est aligné
            automatiquement pour que la flèche parte de son bord.

        Args / Paramètres:
            text (str): EN/FR: Texte de l'annotation (retours à la ligne avec \\n).
            xy (tuple): EN/FR: Point annoté (pointe de la flèche).
            xytext (tuple): EN/FR: Position du texte (départ de la flèche).
            radius (float): EN/FR: Courbure de la flèche (0 = droite, négatif = courbe dans l'autre sens).
            color (str, optional): EN/FR: Couleur du texte ; défaut : couleur du texte du thème.
            arrow_color (str, optional): EN/FR: Couleur de la flèche ; défaut : celle du texte.
            fontsize (float, optional): EN/FR: Taille du texte ; défaut : thème.
            fontweight (str, optional): EN/FR: Graisse du texte ('bold', 'semibold'…).
            width (float): EN/FR: Épaisseur du trait de la flèche.
            head_width (float): EN/FR: Largeur de la pointe.
            head_length (float): EN/FR: Longueur de la pointe.
            coords (str): EN/FR: Repère des positions : 'data' (données) ou 'axes' (0–1 dans le graphique).
            **text_kwargs: EN/FR: Options du texte matplotlib (fontproperties, ha, va, bbox…).

        Example / Exemple:
            chart.annotation('Record\\nde 2024', xy=(2024, 5.1), xytext=(2019, 5.6), radius=-0.3)
        """
        from drawarrow import ax_arrow
        if coords not in ('data', 'axes'):
            raise ValueError("coords doit valoir 'data' ou 'axes'")
        tr = self.ax.transData if coords == 'data' else self.ax.transAxes
        if coords == 'data':  # dates, catégories… → nombres matplotlib
            xy, xytext = [(self.ax.convert_xunits(px), self.ax.convert_yunits(py))
                          for px, py in (xy, xytext)]
        self.ax.get_xlim()  # limites à jour avant de passer en pixels
        (x0, y0), (x1, y1) = tr.transform([xytext, xy])
        dx, dy = x1 - x0, y1 - y0
        if abs(dx) >= abs(dy):     # flèche plutôt horizontale : le texte finit (ou commence) au départ
            ha, va = ('right' if dx > 0 else 'left'), 'center'
        else:                      # plutôt verticale : texte au-dessus ou en dessous du départ
            ha, va = 'center', ('top' if dy > 0 else 'bottom')
        color = color or plt.rcParams['text.color']
        self.ax.text(*xytext, text, transform=tr, color=color, fontsize=fontsize,
                     fontweight=fontweight, ha=text_kwargs.pop('ha', ha),
                     va=text_kwargs.pop('va', va), **text_kwargs)
        ax_arrow(xytext, xy, ax=self.ax, radius=radius, color=arrow_color or color,
                 width=width, head_width=head_width, head_length=head_length,
                 transform=tr, shrinkA=4, shrinkB=2)
        return self

    def arrow(self, tail: Tuple[float, float], head: Tuple[float, float], radius: float = 0.3,
              color: Optional[str] = None, width: float = 1.5, head_width: float = 4.0,
              head_length: float = 7.0, double_headed: bool = False,
              inflection: Optional[Tuple[float, float]] = None, coords: str = 'data',
              **kwargs) -> 'Chart':
        """
        EN: Draw a (curved) arrow with drawarrow from `tail` to `head`, in data, axes (0–1)
            or figure (0–1) coordinates.
        FR: Trace une flèche (courbe) avec drawarrow de `tail` à `head`, en coordonnées des
            données, du graphique (0–1) ou de la figure (0–1).

        Args / Paramètres:
            tail (tuple): EN/FR: Point de départ de la flèche.
            head (tuple): EN/FR: Point d'arrivée (pointe).
            radius (float): EN/FR: Courbure (0 = droite ; le signe change le sens de la courbe).
            color (str, optional): EN/FR: Couleur ; défaut : couleur du texte du thème.
            width (float): EN/FR: Épaisseur du trait.
            head_width (float): EN/FR: Largeur de la pointe.
            head_length (float): EN/FR: Longueur de la pointe.
            double_headed (bool): EN/FR: Pointe aux deux extrémités.
            inflection (tuple, optional): EN/FR: Point de passage intermédiaire (flèche en S).
            coords (str): EN/FR: 'data', 'axes' (0–1 dans le graphique) ou 'figure' (0–1 dans la figure).
            **kwargs: EN/FR: Options de drawarrow / FancyArrowPatch (alpha, linestyle, zorder…).

        Example / Exemple:
            chart.arrow((0.1, 0.9), (0.3, 0.6), coords='axes', radius=-0.4)
        """
        from drawarrow import ax_arrow, fig_arrow
        if coords not in ('data', 'axes', 'figure'):
            raise ValueError("coords doit valoir 'data', 'axes' ou 'figure'")
        opts = dict(radius=radius, color=color or plt.rcParams['text.color'], width=width,
                    head_width=head_width, head_length=head_length,
                    double_headed=double_headed, inflection_position=inflection, **kwargs)
        if coords == 'figure':
            fig_arrow(tail, head, fig=self.fig, **opts)
        else:
            if coords == 'data':  # dates, catégories… → nombres matplotlib
                tail, head = [(self.ax.convert_xunits(px), self.ax.convert_yunits(py))
                              for px, py in (tail, head)]
            ax_arrow(tail, head, ax=self.ax, transform=self.ax.transData if coords == 'data'
                     else self.ax.transAxes, **opts)
        return self

    def rounded(self, radius: float = 8.0) -> 'Chart':
        """
        EN: Smooth (rounded) corners on the chart's shapes: bars, histogram and treemap
            rectangles, pie, donut and radial-bar sectors, polygons. `radius` is in points
            (clamped so thin shapes stay intact). Applied when the chart is shown or saved,
            once the final layout is known, so it can be called anywhere in the chain.
        FR: Coins adoucis (arrondis) sur les formes du graphique : barres, rectangles
            d'histogramme et de treemap, secteurs de camembert, d'anneau et de barres
            radiales, polygones, et (plus légèrement) pastilles de légende. `radius` est en
            points (réduit pour les formes fines).
            Appliqué à l'affichage ou à l'enregistrement, une fois la mise en page connue :
            on peut donc l'appeler n'importe où dans la chaîne.
            Par défaut, tous les graphiques ont des coins arrondis de 8 points
            (Chart.default_round) ; rounded(0) garde des coins vifs.

        Args / Paramètres:
            radius (float): EN/FR: Rayon des coins en points (1 point = 1/72 de pouce) ; 0 = coins vifs.

        Example / Exemple:
            Chart(df).bar('region', 'ventes').rounded(8).show()
            Chart(df).donut('surface', labels='culture').rounded(5).show()
            Chart(df).bar('region', 'ventes').rounded(0).show()     # coins vifs
        """
        if radius < 0:
            raise ValueError('radius doit être positif')
        self._round_radius = radius
        self._round_explicit = True
        return self

    def _legends_outside(self) -> None:
        """Sort du graphique toute légende d'axe qui recouvre un axe de la figure (ou qui
        dépasse de la figure à droite).

        Elle est placée à droite de tous les axes (graduations et titres compris), en haut de
        son axe, et la mise en page est refaite (tight_layout) pour lui laisser la place : la
        figure garde sa taille.
        """
        from matplotlib.layout_engine import ConstrainedLayoutEngine
        renderer = self.fig._get_renderer()
        axes = [a for a in self.fig.axes if a.get_visible()]

        def overlaps(leg):  # sur un axe, ou coupée par le bord droit de la figure
            lb = leg.get_window_extent(renderer).padded(-1)   # 1 px de tolérance
            if any(lb.overlaps(a.get_window_extent(renderer)) for a in axes):
                return True
            # Seulement coupée à droite : inutile de la déplacer si elle est plus large que la
            # figure (elle n'y tiendrait pas ; savefig(bbox_inches='tight') l'englobe).
            return lb.x1 > self.fig.bbox.x1 and lb.width < 0.9 * self.fig.bbox.width

        moved = [a for a in axes if a.get_legend() and a.get_legend().get_visible()
                 and overlaps(a.get_legend())]
        if not moved:
            return

        def place():
            for a in moved:
                a.get_legend().set_visible(False)
            right = max(a.get_tightbbox(renderer).x1 for a in axes)
            for a in moved:
                leg = a.get_legend()
                leg.set_visible(True)
                gap = 8 * self.fig.dpi / 72                    # 8 points
                top = a.get_window_extent(renderer).y1
                leg.set_loc('upper left')
                leg.set_bbox_to_anchor(a.transAxes.inverted().transform((right + gap, top)),
                                       transform=a.transAxes)

        place()
        if self._in_panel:
            # Panels (constrained) refait la mise en page en tenant compte de la légende :
            # les axes bougent, on recale la légende jusqu'à stabilité.
            for _ in range(3):
                self._root.draw_without_rendering()
                renderer = self.fig._get_renderer()
                place()
            return
        if isinstance(self.fig.get_layout_engine(), ConstrainedLayoutEngine):
            return                                         # constrained : place réservée au tracé
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.tight_layout()                            # place pour la légende, puis on recale
        renderer = self.fig._get_renderer()
        place()
        # Axes à proportions fixes (polaire, 3D…) : tight_layout ne libère pas toujours assez
        # de place à droite ; on resserre alors tous les axes jusqu'à ce que la légende tienne.
        shrunk = 1.0                                       # rétrécissement cumulé, plafonné
        for _ in range(4):
            over = max(a.get_legend().get_window_extent(renderer).x1 for a in moved) \
                - self.fig.bbox.x1 + 2
            if over <= 0 or shrunk <= 0.3:
                break
            k = max(0.3 / shrunk, 1 - over / self.fig.bbox.width)
            shrunk *= k
            for a in axes:
                b = a.get_position(original=True)
                a.set_position([b.x0 * k, b.y0, b.width * k, b.height])
            place()

    def _apply_rounding(self) -> None:
        """Remplace les formes anguleuses par leur version aux coins arrondis (une seule fois)."""
        from matplotlib.patches import FancyArrowPatch, PathPatch, Polygon, Rectangle, Wedge
        radius = getattr(self, '_round_radius', None)
        if not radius:
            return
        if not getattr(self, '_round_explicit', False) and self.chart_type in self._NO_DEFAULT_ROUND:
            return
        self._round_radius = None
        r_px = radius * self.fig.dpi / 72
        for ax in self.fig.axes:
            ax.get_xlim()  # limites à jour
            for patch in list(ax.patches):
                if isinstance(patch, FancyArrowPatch) or not isinstance(
                        patch, (Rectangle, Wedge, Polygon, PathPatch)):
                    continue
                if not patch.get_fill() or patch.get_facecolor()[3] == 0:
                    continue  # tracé sans remplissage (courbe de bump chart…) : on n'y touche pas
                # repère des données (et non celui de la forme, non inversible si largeur ou hauteur = 0)
                tr = patch.get_data_transform()
                data_path = patch.get_patch_transform().transform_path(patch.get_path())
                new_path = _round_path(tr.transform_path(data_path), r_px)
                if new_path is None:
                    continue
                try:
                    new = PathPatch(tr.inverted().transform_path(new_path))
                except np.linalg.LinAlgError:
                    continue
                new.update_from(patch)
                new.set_transform(tr)
                new.set_zorder(patch.get_zorder())
                new.set_label(patch.get_label())
                new.set_clip_on(patch.get_clip_on())
                clip = patch.get_clip_path()
                patch.remove()
                ax.add_patch(new)
                new.set_clip_path(clip)
        self._round_legends(radius)

    def _round_legends(self, radius: float) -> None:
        """Arrondit légèrement les pastilles rectangulaires des légendes (unités : points)."""
        from matplotlib.offsetbox import DrawingArea
        from matplotlib.patches import FancyBboxPatch, Rectangle
        legends = [ax.get_legend() for ax in self.fig.axes] + list(self.fig.legends)
        for leg in filter(None, legends):
            for da in leg.findobj(DrawingArea):
                for k, h in enumerate(da._children):
                    if type(h) is not Rectangle:
                        continue
                    w, hh = h.get_width(), h.get_height()
                    rs = min(radius / 3, 0.35 * min(w, hh))  # ponytail: « légèrement » = 1/3 du rayon
                    new = FancyBboxPatch(h.get_xy(), w, hh,
                                         boxstyle=f'round,pad=0,rounding_size={rs}')
                    new.update_from(h)
                    new.set_transform(h.get_data_transform())  # sans la transformation propre au rectangle
                    new.set_figure(self.fig)
                    da._children[k] = new
                    if h in leg.legend_handles:
                        leg.legend_handles[leg.legend_handles.index(h)] = new

    def set_style(self, style: str = 'default') -> 'Chart':
        """
        EN: Apply a matplotlib style sheet to the figure.
            Must be called before drawing chart elements to take full effect.
        FR: Applique une feuille de style matplotlib à la figure.
            Doit être appelée avant de tracer les éléments pour un effet complet.

        Args / Paramètres:
            style (str):
                EN: Style name (e.g. 'ggplot', 'seaborn-v0_8', 'dark_background').
                    Use plt.style.available to list all installed styles.
                FR: Nom du style (ex. 'ggplot', 'seaborn-v0_8', 'dark_background').
                    Utiliser plt.style.available pour lister tous les styles installés.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.set_style('ggplot')
        """
        plt.style.use(style)
        # La figure a été créée avant le style : on la reconstruit (vide) pour qu'il s'applique
        if self._in_panel:
            self.fig.clear()
            self.ax = self.fig.add_subplot()
            return self
        size = self.fig.get_size_inches()
        plt.close(self.fig)
        self.fig, self.ax = plt.subplots(figsize=size, dpi=self._dpi)
        return self

    def translate(self, lang: str = 'en', from_: str = 'builtin', source: str = 'fr') -> 'Chart':
        """
        EN: Translate the texts of the chart (title, axis labels, legend, annotations,
            tick labels) into `lang`. Applied again at show() / save(), so texts added
            after translate() are translated too.
        FR: Traduit les textes du graphique (titre, axes, légende, annotations,
            graduations) dans la langue `lang`. Réappliqué à show() / save() : les textes
            ajoutés après translate() sont traduits aussi.

        Args / Paramètres:
            lang (str):
                EN: Target language: 'fr', 'en', 'es', 'ar' (any code with from_='online').
                FR: Langue cible : 'fr', 'en', 'es', 'ar' (tout code avec from_='online').
            from_ (str):
                EN: 'builtin' (default): the package's own dictionary — translates the texts
                    plutovizu writes (legends, axis labels…), not your data or titles.
                    'online': every text through the `translate` package (MyMemory service,
                    internet needed; pip install translate). `from` is a Python keyword,
                    hence the underscore.
                FR: 'builtin' (défaut) : dictionnaire intégré — traduit les textes écrits par
                    plutovizu (légendes, axes…), pas vos données ni vos titres.
                    'online' : tous les textes via le package `translate` (service MyMemory,
                    connexion requise ; pip install translate). `from` est un mot réservé de
                    Python, d'où le tiret bas.
            source (str):
                EN: Language of your own texts, for from_='online'. Default 'fr'.
                FR: Langue de vos propres textes, pour from_='online'. Défaut 'fr'.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.water_balance('mois', 'pluie', 'etp').translate('en').show()
            chart.title('Bilan hydrique').translate('es', from_='online').show()
            chart.translate('fr')          # retour aux textes d'origine
        """
        from . import translations
        if from_ not in ('builtin', 'online'):
            raise ValueError("from_ doit valoir 'builtin' ou 'online'")
        if from_ == 'builtin' and lang not in translations.LANGS:
            raise ValueError(f"Langue '{lang}' sans traduction intégrée "
                             f"({', '.join(translations.LANGS)}) ; from_='online' pour les autres")
        self._lang = (lang, from_, source)
        self._apply_translation()
        return self

    def _apply_translation(self) -> None:
        """Traduit les textes de la figure depuis leur version d'origine (mémorisée au premier
        passage), ce qui permet de changer de langue ou de revenir au français."""
        if not getattr(self, '_lang', None):
            return
        import re
        import matplotlib.text as mtext
        from . import translations
        lang, from_, source = self._lang

        def tr(s: str) -> str:
            if not s or s.startswith('$') or not re.search(r'[^\W\d_]', s) or lang == source:
                return s
            if from_ == 'builtin' or translations.is_known(s, lang, self.chart_type):
                return translations.builtin(s, lang, self.chart_type)
            return translations.online(s, lang, source)

        arabic = ['DejaVu Sans'] if lang == 'ar' else []   # police de secours : glyphes arabes
        self._root.draw_without_rendering()                # graduations à jour
        for ax in self.fig.axes:
            for axis in [ax.xaxis, ax.yaxis] + ([ax.zaxis] if hasattr(ax, 'zaxis') else []):
                fmt = axis.get_major_formatter()
                inner = fmt.inner if isinstance(fmt, _TranslatedFormatter) else fmt
                labels = [t.get_text() for t in axis.get_ticklabels()]
                if any(tr(s) != s for s in labels) or inner is not fmt:
                    axis.set_major_formatter(_TranslatedFormatter(inner, tr))
                if arabic and labels:
                    axis.set_tick_params(labelfontfamily=[*axis.get_ticklabels()[0].get_fontfamily(),
                                                          *arabic])
        for t in self.fig.findobj(mtext.Text):
            cur = t.get_text()
            orig, done = getattr(t, '_pv_tr', (cur, None))
            if cur != done:                     # texte modifié depuis (title()…) : nouvel original
                orig = cur
            new = tr(orig)
            if new != cur:
                t.set_text(new)
            t._pv_tr = (orig, new)
            if arabic and new != orig and 'DejaVu Sans' not in t.get_fontfamily():
                t.set_fontfamily([*t.get_fontfamily(), *arabic])

    def tight_layout(self) -> 'Chart':
        """
        EN: Automatically adjust subplot parameters to prevent labels from being clipped.
            Equivalent to calling plt.tight_layout() on this figure.
        FR: Ajuste automatiquement les paramètres de sous-graphique pour éviter
            que les étiquettes soient coupées. Équivalent à plt.tight_layout() sur cette figure.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.line('date', 'ventes').labels('Date', 'Ventes').tight_layout().show()
        """
        if self.sns_grid is not None:
            # clustermap gère sa propre mise en page ; les autres grilles seaborn ont la leur
            if hasattr(self.sns_grid, 'tight_layout') and not hasattr(self.sns_grid, 'ax_heatmap'):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    self.sns_grid.tight_layout()
            return self
        if self._in_panel:
            return self                         # Panels gère la mise en page (constrained)
        self.fig.tight_layout()
        return self

    def save(self, filename: str, dpi: Optional[float] = None, bbox_inches: str = 'tight',
             format: Optional[str] = None) -> 'Chart':
        """
        EN: Save the figure to a file. Returns self for continued chaining.
        FR: Enregistre la figure dans un fichier. Retourne self pour continuer le chaînage.

        Args / Paramètres:
            filename (str):
                EN: Output file path (extension inferred unless format is given).
                FR: Chemin du fichier de sortie (extension déduite sauf si format est précisé).
            dpi (int):
                EN: Resolution in dots per inch. Default: Chart(dpi=…) if given, else 400.
                FR: Résolution en points par pouce. Défaut : Chart(dpi=…) s'il est donné, sinon 400.
            bbox_inches (str):
                EN: Bounding box for saving ('tight' removes surrounding whitespace).
                FR: Boîte englobante pour l'enregistrement ('tight' supprime l'espace vide).
            format (str):
                EN: Output format ('png', 'pdf', 'svg', 'eps'…). Default: from the file
                    extension (png without extension).
                FR: Format de sortie ('png', 'pdf', 'svg', 'eps'…). Défaut : déduit de
                    l'extension du fichier (png sans extension).

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.line('date', 'ventes').tight_layout().save('rapport.pdf', format='pdf')
        """
        if self._panels_owner is not None:      # dans un panneau : toute la figure Panels
            self._panels_owner.save(filename, dpi=dpi, bbox_inches=bbox_inches, format=format)
            return self
        self._finalize()
        self._root.savefig(filename, dpi=dpi or self._dpi or 400, bbox_inches=bbox_inches,
                           format=format, facecolor=self._root.get_facecolor())   # garde background()
        return self

    def show(self) -> None:
        """
        EN: Display this chart's figure (notebook or interactive window), then close it
            to free memory. Call save() before show() if you need both.
        FR: Affiche la figure de ce graphique (notebook ou fenêtre interactive), puis la
            ferme pour libérer la mémoire. Appeler save() avant show() si besoin des deux.

        Returns / Retourne:
            None

        Example / Exemple:
            chart.line('date', 'ventes').tight_layout().show()
        """
        if self._panels_owner is not None:      # dans un panneau : toute la figure Panels
            self._panels_owner.show()
            return
        self._finalize()
        if 'inline' in matplotlib.get_backend():
            from IPython.display import display  # backend inline ⇒ IPython présent
            display(self._root)
        else:
            # ponytail: en script (fenêtre GUI), plt.show() affiche aussi les autres
            # figures encore ouvertes ; les fermer (show/plt.close) si ça gêne.
            plt.show()
        plt.close(self._root)
        _restore()

    def to_html(self, filename: Optional[str] = None, title: Optional[str] = None,
                tooltips: bool = True):
        """
        EN: Interactive web page: the chart as SVG (same look as save()), with tooltips on
            the data (bars, points, line vertices), zoom (wheel), pan (drag), reset and
            SVG/PNG download. Self-contained: no internet, no extra package.
        FR: Page web interactive : le graphique en SVG (même rendu que save()), avec des
            infobulles sur les données (barres, points, sommets des courbes), zoom (molette),
            déplacement (glisser), retour à la vue d'origine et téléchargement SVG/PNG.
            Autonome : sans connexion ni paquet supplémentaire.

        Args:
            filename (str, optional):
                EN: .html file to write; then returns self (chaining). Without it, returns
                    the page as a string (to embed in a site or a notebook).
                FR: Fichier .html à écrire ; renvoie alors self (chaînage). Sans lui,
                    renvoie la page (texte) à intégrer dans un site ou un notebook.
            title (str, optional): EN/FR: Titre de la page (défaut : titre du graphique).
            tooltips (bool): EN/FR: Infobulles sur les données (défaut True).

        Returns / Retourne:
            Chart | str: EN/FR: self avec filename, sinon le code HTML.

        Example / Exemple:
            Chart(df).bar('region', 'rendement').title('Rendements').to_html('rendements.html')
            page = Chart(df).line('mois', 'pluie').to_html()
        """
        if self._panels_owner is not None:      # dans un panneau : toute la figure Panels
            out = self._panels_owner.to_html(filename, title=title, tooltips=tooltips)
            return self if filename else out
        from ._html import figure_to_html, keep_wedges
        keep_wedges(self.fig.axes)                # avant l'arrondi, qui remplace les secteurs
        self._finalize()
        name = title or next((self.ax.get_title(loc=loc) for loc in ('left', 'center', 'right')
                              if self.ax.get_title(loc=loc)), None)
        page = figure_to_html(self._root, list(self.fig.axes), title=name, tooltips=tooltips)
        if filename is None:
            return page
        with open(filename, 'w', encoding='utf-8') as fh:
            fh.write(page)
        return self

    def get_figure(self) -> Tuple[plt.Figure, plt.Axes]:
        """
        EN: Return the underlying matplotlib Figure and primary Axes objects.
            Use these for advanced customisation beyond the Chart API
            (e.g. adding a second subplot, custom patches, seaborn layer…).
        FR: Retourne les objets matplotlib Figure et Axes principaux sous-jacents.
            Utilisez-les pour une personnalisation avancée au-delà de l'API Chart
            (ex. ajouter un second sous-graphique, des patches personnalisés, une couche seaborn…).

        Returns / Retourne:
            Tuple[plt.Figure, plt.Axes]:
                EN: (fig, ax) — the matplotlib Figure and its primary Axes.
                FR: (fig, ax) — la Figure matplotlib et son Axes principal.

        Example / Exemple:
            fig, ax = chart.line('date', 'ventes').get_figure()
            ax.axvspan('2020-01-01', '2021-01-01', alpha=0.1, color='red')
        """
        return self.fig, self.ax
