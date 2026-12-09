"""Annotations narratives : méthodes de Chart réunies dans NarrativeMixin.

EN: Narrative annotations — NarrativeMixin, mixed into Chart.
Elles se chaînent après n'importe quel graphique pour faire passer un message :
mettre en avant, situer par rapport à une référence, signaler un extrême, conclure.
"""
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.container import BarContainer

if TYPE_CHECKING:
    from ..chart import Chart

_LOCS = ('upper left', 'upper right', 'lower left', 'lower right', 'upper center',
         'lower center', 'center')
_STATS = {'mean': ('Moyenne', np.nanmean), 'median': ('Médiane', np.nanmedian)}


def _muted() -> str:
    """Gris discret accordé au thème : 25 % de la couleur du texte sur le fond."""
    ink = np.array(mcolors.to_rgb(plt.rcParams['axes.labelcolor']))
    bg = np.array(mcolors.to_rgb(plt.rcParams['axes.facecolor']))
    return mcolors.to_hex(0.25 * ink + 0.75 * bg)


def _fmt(value: float, fmt: str) -> str:
    """Nombre formaté, à la française si le format ne précise rien (virgule décimale)."""
    text = fmt.format(value)
    return text.replace('.', ',') if fmt in ('{:.3g}', '{:g}') else text


class NarrativeMixin:
    """Annotations narratives / Narrative annotations."""

    # ── mise en avant ───────────────────────────────────────────────────────────

    def _series(self) -> Dict[str, list]:
        """Éléments du graphique courant par nom : séries (courbes, groupes de barres,
        nuages de points) et, pour des barres simples, catégories de l'axe."""
        found: Dict[str, list] = {}
        for line in self.ax.get_lines():
            name = line.get_label()
            if not name.startswith('_'):
                found.setdefault(name, []).append(line)
        bars = [c for c in self.ax.containers if isinstance(c, BarContainer)]
        for cont in bars:
            name = cont.get_label()
            if name and not name.startswith('_'):
                found.setdefault(name, []).extend(cont.patches)
        for coll in self.ax.collections:
            name = coll.get_label()
            if isinstance(coll, PathCollection) and name and not name.startswith('_'):
                found.setdefault(name, []).append(coll)
        for cont in bars:                         # catégories : graduation la plus proche de la barre
            horizontal = cont.orientation == 'horizontal'
            axis = self.ax.yaxis if horizontal else self.ax.xaxis
            ticks = np.asarray(axis.get_ticklocs(), float)
            labels = [t.get_text() for t in axis.get_ticklabels()]
            if not len(ticks) or not any(labels):
                continue
            for patch in cont.patches:
                center = (patch.get_y() + patch.get_height() / 2 if horizontal
                          else patch.get_x() + patch.get_width() / 2)
                name = labels[int(np.argmin(np.abs(ticks - center)))]
                if name:
                    found.setdefault(name, []).append(patch)
        return found

    def highlight(self, values: Union[str, Sequence[str]],
                  color: Optional[Union[str, Dict[str, str]]] = None,
                  others: Optional[str] = None) -> 'Chart':
        """
        EN: Emphasise some series or categories and fade the others to grey.
            Works on lines, bars (a category of the axis, or a group of grouped bars)
            and labelled scatter groups. Chain it after the chart.
        FR: Met en avant des séries ou des catégories et passe les autres en gris.
            S'applique aux courbes, aux barres (une catégorie de l'axe, ou un groupe de
            barres groupées) et aux nuages de points nommés. À chaîner après le graphique.

        Args:
            values (str | list): EN/FR: Nom(s) à mettre en avant : catégorie (étiquette de
                l'axe) ou série (nom dans la légende).
            color (str | dict, optional): EN/FR: Nouvelle couleur des éléments mis en avant
                (une seule, ou une par nom) ; défaut : leur couleur actuelle.
            others (str, optional): EN/FR: Couleur des autres ; défaut : un gris accordé au thème.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            Chart(df).bar('region', 'rendement').highlight('Gbêkê')
            Chart(df).line('annee', ['riz', 'mais', 'mil']).highlight('riz', color='crimson')
        """
        values = [values] if isinstance(values, str) else list(values)
        found = self._series()
        missing = [v for v in values if v not in found]
        if missing:
            raise ValueError(f'highlight : {missing} introuvable(s) ; disponibles : {sorted(found)}')
        keep = {id(a) for v in values for a in found[v]}
        grey = others or _muted()
        for name, artists in found.items():
            for artist in artists:
                if id(artist) in keep:
                    new = color.get(name) if isinstance(color, dict) else color
                    if new is not None and name in values:
                        self._set_color(artist, new)
                    artist.set_zorder(max(artist.get_zorder(), 3))
                else:
                    self._set_color(artist, grey)
                    artist.set_zorder(min(artist.get_zorder(), 1.5))
        legend = self.ax.get_legend()
        if legend is not None:                    # la légende suit les nouvelles couleurs
            self.ax.legend(title=legend.get_title().get_text() or None,
                           loc=getattr(legend, '_loc', 'best'))
        return self

    @staticmethod
    def _set_color(artist, color) -> None:
        if hasattr(artist, 'set_markerfacecolor'):     # courbe : trait et marqueurs
            artist.set_color(color)
            artist.set_markerfacecolor(color)
            artist.set_markeredgecolor(color)
        elif isinstance(artist, PathCollection):
            artist.set_facecolor(color)
            artist.set_edgecolor(color)
        else:                                      # barre (Rectangle)
            alpha = artist.get_facecolor()[3]
            artist.set_facecolor(mcolors.to_rgba(color, alpha))
            if artist.get_edgecolor()[3] > 0:
                artist.set_edgecolor(color)

    # ── références ──────────────────────────────────────────────────────────────

    def _reference_value(self, value, of: Optional[str]):
        if isinstance(value, str):
            if value not in _STATS:
                raise ValueError("value : un nombre, 'mean' ou 'median'")
            if of is None:
                raise ValueError(f"value='{value}' : préciser la colonne avec of=")
            name, func = _STATS[value]
            return float(func(self.data[of].to_numpy(float))), name
        return float(value), None

    def reference_line(self, value: Union[float, str], label: Optional[str] = None,
                       axis: str = 'y', of: Optional[str] = None, color: Optional[str] = None,
                       linestyle: str = '--', linewidth: float = 1.0,
                       fmt: str = '{:.3g}') -> 'Chart':
        """
        EN: Commented reference line: a fixed value, or the mean / median of a column.
        FR: Ligne de référence commentée : une valeur fixe, ou la moyenne / médiane d'une
            colonne. Le texte se place au bout de la ligne, dans le graphique.

        Args:
            value (float | 'mean' | 'median'): EN/FR: Valeur de la ligne.
            label (str, optional): EN/FR: Texte ; '{value}' y insère la valeur. Défaut :
                « Moyenne : 4,2 » pour mean/median, aucun texte pour un nombre.
            axis (str): EN/FR: 'y' (ligne horizontale, défaut) ou 'x' (verticale).
            of (str, optional): EN/FR: Colonne utilisée par 'mean' / 'median'.
            color, linestyle, linewidth: EN/FR: Style de la ligne (défaut : couleur du texte).
            fmt (str): EN/FR: Format de la valeur (défaut '{:.3g}', virgule décimale).

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.reference_line('mean', of='rendement')
            chart.reference_line(3.5, 'Objectif national : {value} t/ha')
            chart.reference_line(2019, 'Nouvelle variété', axis='x')
        """
        if axis not in ('x', 'y'):
            raise ValueError("axis : 'x' ou 'y'")
        v, stat = self._reference_value(value, of)
        if label is None and stat is not None:
            label = f'{stat} : {{value}}'
        ink = color or plt.rcParams['axes.labelcolor']
        line = (self.ax.axhline if axis == 'y' else self.ax.axvline)(
            v, color=ink, linestyle=linestyle, linewidth=linewidth, zorder=2.5, label='_reference')
        if label:
            text = label.format(value=_fmt(v, fmt))
            if axis == 'y':
                tr = mtransforms.blended_transform_factory(self.ax.transAxes, self.ax.transData)
                self.ax.annotate(text, (1, v), xycoords=tr, xytext=(-3, 3),
                                 textcoords='offset points', ha='right', va='bottom',
                                 fontsize=plt.rcParams['font.size'] * 0.85, color=ink,
                                 path_effects=self._halo(), zorder=5)
            else:
                tr = mtransforms.blended_transform_factory(self.ax.transData, self.ax.transAxes)
                self.ax.annotate(text, (v, 1), xycoords=tr, xytext=(3, -3),
                                 textcoords='offset points', ha='left', va='top', rotation=90,
                                 fontsize=plt.rcParams['font.size'] * 0.85, color=ink,
                                 path_effects=self._halo(), zorder=5)
        self._reference_lines = getattr(self, '_reference_lines', []) + [line]
        return self

    def reference_band(self, low: float, high: float, label: Optional[str] = None,
                       axis: str = 'y', color: Optional[str] = None,
                       alpha: float = 0.12, side: str = 'left') -> 'Chart':
        """
        EN: Shaded reference zone between two values (threshold, target, optimum…).
        FR: Zone de référence ombrée entre deux valeurs (seuil, objectif, optimum…),
            avec un texte en haut à gauche de la zone.

        Args:
            low, high (float): EN/FR: Bornes de la zone.
            label (str, optional): EN/FR: Texte de la zone.
            axis (str): EN/FR: 'y' (bande horizontale, défaut) ou 'x' (verticale).
            color (str, optional): EN/FR: Couleur (défaut : 1re couleur de la palette).
            alpha (float): EN/FR: Opacité de la zone.
            side (str): EN/FR: Côté du texte : 'left' (défaut) ou 'right' ; pour axis='x',
                'left' place le texte en haut de la bande, 'right' en bas.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.reference_band(25, 30, 'Optimum thermique du riz')
            chart.reference_band(6, 9, 'Saison des pluies', axis='x')
        """
        if axis not in ('x', 'y'):
            raise ValueError("axis : 'x' ou 'y'")
        if low >= high:
            raise ValueError('reference_band : low doit être inférieur à high')
        if side not in ('left', 'right'):
            raise ValueError("side : 'left' ou 'right'")
        c = color or self._palette()[0]
        (self.ax.axhspan if axis == 'y' else self.ax.axvspan)(
            low, high, color=c, alpha=alpha, lw=0, zorder=0.5, label='_reference')
        if label:
            right = side == 'right'
            if axis == 'y':
                tr = mtransforms.blended_transform_factory(self.ax.transAxes, self.ax.transData)
                xy, off = ((1, high), (-3, -3)) if right else ((0, high), (3, -3))
                ha, va = ('right' if right else 'left'), 'top'
            else:
                tr = mtransforms.blended_transform_factory(self.ax.transData, self.ax.transAxes)
                xy, off = ((low, 0), (3, 3)) if right else ((low, 1), (3, -3))
                ha, va = 'left', ('bottom' if right else 'top')
            self.ax.annotate(label, xy, xycoords=tr, xytext=off, textcoords='offset points',
                             ha=ha, va=va, fontsize=plt.rcParams['font.size'] * 0.85,
                             color=c, fontweight='bold', zorder=5)
        return self

    # ── extrêmes ────────────────────────────────────────────────────────────────

    def mark_extremes(self, which: str = 'max', fmt: str = '{:.3g}',
                      series: Optional[Union[str, List[str]]] = None) -> 'Chart':
        """
        EN: Mark and label the maximum and/or minimum of each line, or of the bars.
        FR: Signale et écrit le maximum et/ou le minimum de chaque courbe, ou des barres.

        Args:
            which (str): EN/FR: 'max' (défaut), 'min' ou 'both'.
            fmt (str): EN/FR: Format de la valeur (défaut '{:.3g}', virgule décimale).
            series (str | list, optional): EN/FR: Courbe(s) concernée(s) (nom dans la
                légende) ; défaut : toutes.

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            Chart(df).line('mois', 'pluie').mark_extremes('both')
            Chart(df).bar('region', 'production').mark_extremes()
        """
        if which not in ('max', 'min', 'both'):
            raise ValueError("which : 'max', 'min' ou 'both'")
        kinds = ['max', 'min'] if which == 'both' else [which]
        wanted = None if series is None else ([series] if isinstance(series, str) else list(series))
        ink = plt.rcParams['axes.labelcolor']
        size = plt.rcParams['font.size'] * 0.85
        points = []                                # (x, y, valeur, couleur, kind, horizontal)
        lines = [ln for ln in self.ax.get_lines() if not ln.get_label().startswith('_')
                 and (wanted is None or ln.get_label() in wanted)]
        for line in lines:
            # coordonnées numériques de l'axe : dates, catégories et nombres traités pareil
            x = np.asarray(line.convert_xunits(line.get_xdata()), float)
            y = np.asarray(line.convert_yunits(line.get_ydata()), float)
            if not len(y) or np.all(np.isnan(y)):
                continue
            for kind in kinds:
                i = int(np.nanargmax(y) if kind == 'max' else np.nanargmin(y))
                points.append((x[i], y[i], y[i], line.get_color(), kind, False))
        bars = [c for c in self.ax.containers if isinstance(c, BarContainer)]
        if not lines and bars:
            patches = [p for c in bars for p in c.patches]
            horizontal = bars[0].orientation == 'horizontal'
            vals = np.array([p.get_width() if horizontal else p.get_height() for p in patches])
            for kind in kinds:
                k = int(np.argmax(vals) if kind == 'max' else np.argmin(vals))
                p = patches[k]
                if horizontal:
                    xy = (p.get_x() + p.get_width(), p.get_y() + p.get_height() / 2)
                else:
                    xy = (p.get_x() + p.get_width() / 2, p.get_y() + p.get_height())
                points.append((*xy, vals[k], None, kind, horizontal))
                p.set_edgecolor(ink)
                p.set_linewidth(1.5)
        if not points:
            raise ValueError('mark_extremes : aucune courbe ni barre à annoter')
        for x, y, value, c, kind, horizontal in points:
            if c is not None:                      # courbe : anneau autour du point
                self.ax.plot([x], [y], 'o', ms=9, mfc='none', mec=c, mew=1.6, zorder=6,
                             label='_extreme')
            if horizontal:
                off, ha, va = (4, 0), 'left', 'center'
            elif kind == 'max':
                off, ha, va = (0, 7), 'center', 'bottom'
            else:
                off, ha, va = (0, -7), 'center', 'top'
            if not horizontal and c is None and kind == 'min':   # barre : valeur au-dessus aussi
                off, va = (0, 4), 'bottom'
            self.ax.annotate(_fmt(float(value), fmt), (x, y), xytext=off, textcoords='offset points',
                             ha=ha, va=va, fontsize=size, fontweight='bold', color=ink,
                             path_effects=self._halo(), zorder=7, annotation_clip=False)
        self.ax.margins(y=max(self.ax.margins()[1], 0.12))   # place pour les étiquettes
        return self

    # ── message clé ─────────────────────────────────────────────────────────────

    def message(self, text: str, title: Optional[str] = None, loc: str = 'upper left',
                color: Optional[str] = None, fontsize: Optional[float] = None) -> 'Chart':
        """
        EN: Key-message box inside the chart (the take-away of the figure).
        FR: Encadré « message clé » dans le graphique (ce qu'il faut en retenir).

        Args:
            text (str): EN/FR: Message (retours à la ligne avec \\n).
            title (str, optional): EN/FR: Titre en gras au-dessus du message.
            loc (str): EN/FR: 'upper left' (défaut), 'upper right', 'lower left',
                'lower right', 'upper center', 'lower center' ou 'center'.
            color (str, optional): EN/FR: Couleur d'accent (défaut : 1re couleur de la palette).
            fontsize (float, optional): EN/FR: Taille du texte (défaut : 0,9 × le texte).

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            chart.message('+38 % de rendement\\navec 80 kg N/ha', title='À retenir')
        """
        if loc not in _LOCS:
            raise ValueError(f'loc : un parmi {list(_LOCS)}')
        from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
        accent = color or self._palette()[0]
        size = fontsize or plt.rcParams['font.size'] * 0.9
        ink = plt.rcParams['axes.labelcolor']
        parts = [TextArea(text, textprops=dict(fontsize=size, color=ink, linespacing=1.35))]
        if title:
            parts.insert(0, TextArea(title, textprops=dict(fontsize=size, color=accent,
                                                          fontweight='bold')))
        box = AnchoredOffsetbox(loc=loc, child=VPacker(children=parts, align='left', pad=0, sep=3),
                                pad=0.55, borderpad=0.7, frameon=True)
        box.patch.set_boxstyle('round,pad=0.3')
        bg = np.array(mcolors.to_rgb(plt.rcParams['axes.facecolor']))
        box.patch.set_facecolor(0.12 * np.array(mcolors.to_rgb(accent)) + 0.88 * bg)   # opaque
        box.patch.set_edgecolor(accent)
        box.patch.set_linewidth(1.2)
        box.set_zorder(8)
        self.ax.add_artist(box)
        self._message_box = box
        return self
