"""Panels : plusieurs graphiques dans une même figure, avec lettres A, B, C…

    from plutovizu import Chart, Panels, cm

    fig = Panels(1, 2, figsize=cm(24, 10))
    Chart(df, panel=fig[0]).line('mois', 'pluie').title('Pluviométrie')
    Chart(df, panel=fig[1]).bar('mois', 'rendement').title('Rendement')
    fig.save('figure_1.png')

Chaque panneau est une sous-figure matplotlib (SubFigure) : un Chart y dessine comme dans
sa propre figure (axes polaires, 3D, barres de couleur, panneaux de soil_properties…),
sans déborder sur ses voisins. La mise en page « constrained » aligne les panneaux.
"""
import string
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from ._common import FIGSIZE, _opts
from .themes import _restore

_LABEL_STYLES = ('A', 'a', '(A)', '(a)', 'A.', 'a.', 'A)', 'a)')


def _label(style: str, name: str) -> str:
    """Lettre d'un panneau dans le style demandé : 'A' → 'B', '(a)' → '(b)', 'A.' → 'B.'…"""
    lower = 'a' in style
    return style.replace('a' if lower else 'A', name.lower() if lower else name.upper())


def _letter(i: int) -> str:
    """0 → A, 25 → Z, 26 → AA…"""
    return string.ascii_uppercase[i % 26] * (i // 26 + 1)


class Panels:
    """
    EN: A figure split into panels, each holding one Chart, with panel letters (A, B, C…).
        Build it with a grid (nrows, ncols) or a mosaic, draw each panel with
        Chart(data, panel=panels[i]), then save() or show() the whole figure.
    FR: Une figure découpée en panneaux, un Chart par panneau, avec des lettres (A, B, C…).
        On la crée en grille (nrows, ncols) ou en mosaïque, on dessine chaque panneau avec
        Chart(data, panel=panels[i]), puis on enregistre (save) ou affiche (show) le tout.

    Example / Exemple:
        fig = Panels(2, 2, figsize=cm(24, 18))
        Chart(pluie, panel=fig[0]).ombrothermic('mois', 'temp', 'pluie')
        Chart(sol, panel=fig[1]).soil_texture('sable', 'limon', 'argile')
        Chart(essai, panel=fig[2]).mean_bar('variete', 'rendement', letters=True)
        Chart(essai, panel=fig[3]).regression('dose', 'rendement')
        fig.title('Figure 1. Site de Téné').save('figure_1.png')

        # Mosaïque : A occupe toute la colonne de gauche, B et C se partagent la droite
        fig = Panels(mosaic='AB;AC')
        Chart(carte, panel=fig['A']).choropleth('rendement')
    """

    def __init__(self, nrows: int = 1, ncols: int = 2, *, mosaic: Optional[str] = None,
                 figsize: Optional[Tuple[float, float]] = None, dpi: Optional[float] = None,
                 labels: Optional[str] = 'A', label_size: Optional[float] = None,
                 width_ratios: Optional[Sequence[float]] = None,
                 height_ratios: Optional[Sequence[float]] = None,
                 wspace: Optional[float] = None, hspace: Optional[float] = None):
        """
        Args:
            nrows, ncols (int):
                EN: Grid size (ignored with mosaic). Default 1 row × 2 columns.
                FR: Taille de la grille (ignorée avec mosaic). Défaut 1 ligne × 2 colonnes.
            mosaic (str, optional):
                EN: Layout as letters, rows separated by ';' — 'AB;AC' makes A span two rows.
                    '.' leaves a cell empty. Panels are then named by their letter.
                FR: Disposition en lettres, lignes séparées par ';' — 'AB;AC' : A sur deux
                    lignes. '.' laisse une case vide. Les panneaux portent alors leur lettre.
            figsize (tuple, optional):
                EN: Size of the whole figure (inches; cm() for centimetres). Default: each
                    panel as large as a standalone chart (16 × 10 cm).
                FR: Taille de toute la figure (pouces ; cm() pour des centimètres). Défaut :
                    chaque panneau aussi grand qu'un graphique seul (16 × 10 cm).
            dpi (float, optional): EN/FR: Résolution (défaut : celle du thème, 400 pour save()).
            labels (str, optional):
                EN: Letter style: 'A' (default), 'a', '(a)', '(A)', 'A.', 'a)'… None for none.
                FR: Style des lettres : 'A' (défaut), 'a', '(a)', '(A)', 'A.', 'a)'… None : aucune.
            label_size (float, optional): EN/FR: Taille des lettres (défaut : 1,4 × le texte).
            width_ratios, height_ratios (list, optional):
                EN/FR: Largeurs relatives des colonnes, hauteurs relatives des lignes.
            wspace, hspace (float, optional):
                EN/FR: Espace entre colonnes / lignes (fraction de la taille d'un panneau).
        """
        if labels is not None and labels not in _LABEL_STYLES:
            raise ValueError(f'labels : un style parmi {_LABEL_STYLES} ou None')
        _restore()                                # le thème local d'un graphique précédent
        if mosaic is not None:
            grid = [list(row.strip()) for row in mosaic.split(';')]
            if len({len(r) for r in grid}) != 1:
                raise ValueError("mosaic : toutes les lignes doivent avoir le même nombre de cases")
            nrows, ncols = len(grid), len(grid[0])
        if nrows < 1 or ncols < 1:
            raise ValueError('nrows et ncols doivent valoir au moins 1')
        if figsize is None:
            figsize = (FIGSIZE[0] * ncols, FIGSIZE[1] * nrows)
        self.fig = plt.figure(figsize=figsize, dpi=dpi, layout='constrained')
        self._dpi = dpi
        self._nrows, self._ncols = nrows, ncols
        gs = self.fig.add_gridspec(nrows, ncols, width_ratios=width_ratios,
                                   height_ratios=height_ratios,
                                   wspace=wspace, hspace=hspace)
        self._panels: List = []
        self._names: Dict[str, int] = {}
        if mosaic is None:
            cells = [(r, r + 1, c, c + 1) for r in range(nrows) for c in range(ncols)]
        else:
            cells = []
            for name in dict.fromkeys(ch for row in grid for ch in row if ch != '.'):
                rows = [r for r, row in enumerate(grid) for ch in row if ch == name]
                cols = [c for row in grid for c, ch in enumerate(row) if ch == name]
                r0, r1, c0, c1 = min(rows), max(rows) + 1, min(cols), max(cols) + 1
                block = {(r, c) for r in range(r0, r1) for c in range(c0, c1)}
                if any(grid[r][c] != name for r, c in block):
                    raise ValueError(f"mosaic : le panneau '{name}' doit former un rectangle")
                self._names[name] = len(cells)
                cells.append((r0, r1, c0, c1))
        for r0, r1, c0, c1 in cells:
            sub = self.fig.add_subfigure(gs[r0:r1, c0:c1])
            sub._plutovizu_panels = self
            self._panels.append(sub)
        self._charts: Dict[int, object] = {}       # id(panneau) -> Chart
        self._used = set()
        self._labels = labels
        self._label_size = label_size
        self._lettered = False

    # ── accès aux panneaux ──────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._panels)

    def __iter__(self):
        return iter(self._panels)

    def __getitem__(self, key: Union[int, str, Tuple[int, int]]):
        """Panneau par position (0, 1…, -1), par lettre de mosaïque ('A') ou par (ligne, colonne)."""
        if isinstance(key, str):
            if key not in self._names:
                raise KeyError(f"Pas de panneau '{key}' : {list(self._names) or 'grille sans lettres'}")
            return self._panels[self._names[key]]
        if isinstance(key, tuple):
            if self._names:
                raise TypeError('Avec mosaic, désigner les panneaux par leur lettre')
            r, c = key
            if not (0 <= r < self._nrows and 0 <= c < self._ncols):
                raise IndexError(f'Grille de {self._nrows} × {self._ncols} panneaux')
            return self._panels[r * self._ncols + c]
        return self._panels[key]

    @property
    def charts(self) -> List:
        """EN: Charts drawn so far, in panel order. / FR: Graphiques dessinés, dans l'ordre."""
        return [self._charts[id(p)] for p in self._panels if id(p) in self._charts]

    def _register(self, panel, chart) -> None:
        self._used.add(panel)
        self._charts[id(panel)] = chart

    # ── habillage de la figure ──────────────────────────────────────────────────

    def title(self, text: str, fontsize: Optional[float] = None,
              fontweight: Optional[str] = None, **kwargs) -> 'Panels':
        """
        EN: Title of the whole figure (above all panels).
        FR: Titre de toute la figure (au-dessus des panneaux).

        Example / Exemple:
            panels.title('Figure 2. Climat et sols de Téné')
        """
        size = fontsize or plt.rcParams['axes.titlesize']
        self.fig.suptitle(text, **_opts(fontsize=size, fontweight=fontweight or 'bold'), **kwargs)
        return self

    def caption(self, text: str, fontsize: Optional[float] = None, **kwargs) -> 'Panels':
        """
        EN: Note or source line under the whole figure.
        FR: Note ou source sous toute la figure.

        Example / Exemple:
            panels.caption('Source : relevés de terrain 2024–2025')
        """
        kwargs.setdefault('color', plt.rcParams['axes.labelcolor'])
        self.fig.supxlabel(text, ha='right', x=0.99, fontsize=fontsize or plt.rcParams['font.size'] * 0.85,
                           fontstyle='italic', **kwargs)
        return self

    def _letter_panels(self) -> None:
        """Lettres A, B, C… en haut à gauche des panneaux dessinés (une seule fois)."""
        if self._labels is None or self._lettered:
            return
        size = self._label_size or plt.rcParams['font.size'] * 1.4
        names = list(self._names) or [_letter(i) for i in range(len(self._panels))]
        for name, panel in zip(names, self._panels):
            if id(panel) not in self._charts:
                continue
            panel.text(0.005, 0.995, _label(self._labels, name), transform=panel.transSubfigure, ha='left', va='top',
                       fontsize=size, fontweight='bold', color=plt.rcParams['text.color'])
        self._lettered = True

    def _finalize(self) -> None:
        for panel in self._panels:                 # panneaux vides : rien à montrer
            if id(panel) not in self._charts:
                panel.set_visible(False)
        self._letter_panels()
        for chart in self.charts:
            chart._finalize()

    # ── sortie ──────────────────────────────────────────────────────────────────

    def save(self, filename: str, dpi: Optional[float] = None, bbox_inches: str = 'tight',
             format: Optional[str] = None) -> 'Panels':
        """
        EN: Save the whole figure (all panels). Default 400 dpi; format from the extension.
        FR: Enregistre toute la figure (tous les panneaux). 400 dpi par défaut ; format
            d'après l'extension (.png, .pdf, .svg…).

        Example / Exemple:
            panels.save('figure_1.pdf')
        """
        self._finalize()
        self.fig.savefig(filename, dpi=dpi or self._dpi or 400, bbox_inches=bbox_inches,
                         format=format, facecolor=self.fig.get_facecolor())
        return self

    def show(self) -> None:
        """
        EN: Display the whole figure, then close it (call save() first if needed).
        FR: Affiche toute la figure, puis la ferme (appeler save() avant si besoin).
        """
        self._finalize()
        if 'inline' in matplotlib.get_backend():
            from IPython.display import display
            display(self.fig)
        else:
            plt.show()
        plt.close(self.fig)
        _restore()

    def to_html(self, filename: Optional[str] = None, title: Optional[str] = None,
                tooltips: bool = True):
        """
        EN: Interactive web page of the whole figure (see Chart.to_html): SVG, tooltips on
            the data of every panel, zoom, pan, SVG/PNG download. Returns self with a
            filename, else the HTML.
        FR: Page web interactive de toute la figure (voir Chart.to_html) : SVG, infobulles sur
            les données de chaque panneau, zoom, déplacement, téléchargement SVG/PNG.
            Renvoie self avec un nom de fichier, sinon le code HTML.

        Example / Exemple:
            panels.to_html('figure_1.html')
        """
        from ._html import figure_to_html, keep_wedges
        keep_wedges([ax for chart in self.charts for ax in chart.fig.axes])
        self._finalize()
        name = title or (self.fig._suptitle.get_text() if self.fig._suptitle else None)
        axes = [ax for chart in self.charts for ax in chart.fig.axes]
        page = figure_to_html(self.fig, axes, title=name, tooltips=tooltips)
        if filename is None:
            return page
        with open(filename, 'w', encoding='utf-8') as fh:
            fh.write(page)
        return self

    def get_figure(self):
        """EN/FR: La figure matplotlib (Figure) qui contient les panneaux."""
        return self.fig

    def __repr__(self) -> str:
        w, h = np.round(self.fig.get_size_inches() * 2.54, 1)
        names = f" {list(self._names)}" if self._names else ''
        return f'<Panels {len(self)} panneaux{names}, {w} × {h} cm, {len(self.charts)} dessinés>'
