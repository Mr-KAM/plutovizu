"""Graphiques animés : méthodes de Chart réunies dans AnimationMixin.

EN: Animated charts — AnimationMixin, mixed into Chart.
Une image par valeur d'une colonne (année, mois, campagne…), axes fixes d'une image à
l'autre ; GIF et WebP avec Pillow (fourni avec matplotlib), MP4 avec ffmpeg.
"""
import os
import shutil
import subprocess
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from ..chart import Chart

FORMATS = ('.gif', '.webp', '.mp4')
MAX_FRAMES = 500


def _frame_values(series: pd.Series, order: Optional[Sequence]) -> list:
    if order is not None:
        values = list(order)
        unknown = [v for v in values if not (series == v).any()]
        if unknown:
            raise ValueError(f'order : valeurs absentes de la colonne : {unknown}')
        return values
    values = pd.unique(series.dropna())
    try:
        return sorted(values)
    except TypeError:                              # valeurs non comparables : ordre d'apparition
        return list(values)


def _date_format(values) -> Optional[str]:
    """Format commun des dates d'une animation : années, mois ou jours (None : pas des dates)."""
    if not all(isinstance(v, np.datetime64) or hasattr(v, 'strftime') for v in values):
        return None
    ts = [pd.Timestamp(v) for v in values]
    if any(t != t.normalize() for t in ts):
        return '%Y-%m-%d %H:%M'
    if all(t.month == 1 and t.day == 1 for t in ts):
        return '%Y'
    return '%Y-%m' if all(t.day == 1 for t in ts) else '%Y-%m-%d'


def _label_text(value, fmt: str, date_fmt: Optional[str]) -> str:
    if date_fmt is not None and fmt == '{}':
        return pd.Timestamp(value).strftime(date_fmt)
    return fmt.format(value)


def _write_gif(frames: List[np.ndarray], durations: List[int], filename) -> None:
    """GIF avec une palette commune à toutes les images (pas de scintillement des couleurs)."""
    from PIL import Image
    images = [Image.fromarray(f[..., :3]) for f in frames]
    sample = Image.new('RGB', (images[0].width, images[0].height * min(len(images), 6)))
    step = max(1, len(images) // 6)
    for k, im in enumerate(images[::step][:6]):
        sample.paste(im, (0, k * im.height))
    palette = sample.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    quantized = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    quantized[0].save(filename, format='GIF', save_all=True, append_images=quantized[1:],
                      duration=durations, loop=0, disposal=2, optimize=False)


def _write_webp(frames: List[np.ndarray], durations: List[int], filename) -> None:
    from PIL import Image
    images = [Image.fromarray(f) for f in frames]
    images[0].save(filename, format='WEBP', save_all=True, append_images=images[1:],
                   duration=durations, loop=0, quality=90, method=4)


def _write_mp4(frames: List[np.ndarray], fps: float, pause_frames: int, filename) -> None:
    ffmpeg = shutil.which(plt.rcParams.get('animation.ffmpeg_path') or 'ffmpeg') \
        or shutil.which('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError("MP4 : ffmpeg introuvable. Installer ffmpeg (https://ffmpeg.org), "
                           "ou enregistrer en .gif ou .webp (sans dépendance)")
    h, w = frames[0].shape[:2]
    cmd = [ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba',
           '-s', f'{w}x{h}', '-r', f'{fps:g}', '-i', '-',
           '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white', '-c:v', 'libx264',
           '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
           os.fspath(filename)]
    proc = subprocess.run(cmd, input=b''.join(f.tobytes() for f in frames + [frames[-1]] * pause_frames),
                          capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg a échoué : {proc.stderr.decode(errors='replace')[-400:]}")


class AnimationMixin:
    """Graphiques animés / Animated charts."""

    def animate(self, frame: str, draw: Callable, filename, fps: float = 2,
                cumulative: bool = False, fixed_axes: bool = True, label: bool = True,
                label_format: str = '{}', pause: float = 1.0,
                order: Optional[Sequence] = None, dpi: Optional[float] = None) -> 'Chart':
        """
        EN: Animated chart: one image per value of `frame` (year, month…), drawn by `draw`
            on that subset of the data, with fixed axes. Saved as GIF, WebP or MP4 (ffmpeg).
        FR: Graphique animé : une image par valeur de `frame` (année, mois…), dessinée par
            `draw` sur cette partie des données, axes fixes d'une image à l'autre.
            Enregistré en GIF, WebP ou MP4 (ffmpeg).

        Args:
            frame (str): EN/FR: Colonne qui fait défiler les images (année, date, campagne…).
            draw (callable):
                EN: Function receiving a Chart of the subset and drawing it, e.g.
                    lambda c: c.bar('region', 'production').title('Production').
                FR: Fonction qui reçoit un Chart de la partie des données et le dessine,
                    ex. lambda c: c.bar('region', 'production').title('Production').
            filename (str): EN/FR: Fichier .gif, .webp ou .mp4.
            fps (float): EN/FR: Images par seconde (défaut 2).
            cumulative (bool):
                EN: Each image shows all data up to its value (a line that grows).
                FR: Chaque image montre les données jusqu'à sa valeur (une courbe qui avance).
            fixed_axes (bool): EN/FR: Mêmes limites d'axes sur toutes les images (défaut True).
            label (bool): EN/FR: Écrit la valeur courante en grand dans le graphique.
            label_format (str): EN/FR: Format de cette valeur, ex. 'Campagne {}'.
            pause (float): EN/FR: Durée (s) de la dernière image avant de recommencer.
            order (list, optional): EN/FR: Ordre des valeurs (défaut : croissant).
            dpi (float, optional): EN/FR: Résolution (défaut : celle du Chart, sinon 100).

        Returns / Retourne:
            Chart: self

        Example / Exemple:
            Chart(df).animate('annee', lambda c: c.bar('region', 'production'), 'prod.gif')
            Chart(df).animate('mois', lambda c: c.line('mois', 'pluie'), 'pluie.mp4',
                              cumulative=True, fps=4)
        """
        from ..chart import Chart
        if frame not in self.data.columns:
            raise ValueError(f"frame : colonne '{frame}' absente ; colonnes : {list(self.data.columns)}")
        if not callable(draw):
            raise TypeError('draw : une fonction, ex. lambda c: c.bar(x, y)')
        ext = os.path.splitext(os.fspath(filename))[1].lower()
        if ext not in FORMATS:
            raise ValueError(f'filename : extension {ext or "absente"} ; formats : {FORMATS}')
        if fps <= 0:
            raise ValueError('fps doit être positif')
        if self._in_panel:
            raise ValueError("animate crée ses propres images : impossible dans un panneau de Panels")
        values = _frame_values(self.data[frame], order)
        if not values:
            raise ValueError(f"frame : la colonne '{frame}' est vide")
        if len(values) > MAX_FRAMES:
            raise ValueError(f'{len(values)} images : au plus {MAX_FRAMES} (regrouper les valeurs)')
        if self.chart_type is None:               # ce Chart ne sert qu'à porter les données
            plt.close(self._root)
        date_fmt = _date_format(values)
        theme = getattr(self, '_theme', None)
        position = {v: k for k, v in enumerate(values)}
        rank = self.data[frame].map(position)

        charts = []                                # 1er passage : dessin de chaque image
        try:
            for k, value in enumerate(values):
                subset = self.data[rank <= k] if cumulative else self.data[self.data[frame] == value]
                c = Chart(subset.reset_index(drop=True), figsize=self._figsize, theme=theme,
                          dpi=dpi or self._dpi or 100)
                c._lang = self._lang
                c._round_radius = self._round_radius if self._round_explicit else c._round_radius
                c._round_explicit = self._round_explicit
                draw(c)
                if label:                          # au-dessus du graphique, à droite : hors des données
                    c.ax.annotate(_label_text(value, label_format, date_fmt), (1, 1),
                                  xycoords='axes fraction', xytext=(0, 4),
                                  textcoords='offset points', ha='right', va='bottom',
                                  fontsize=plt.rcParams['font.size'] * 1.8, fontweight='bold',
                                  color=plt.rcParams['axes.labelcolor'], alpha=0.55, zorder=9)
                charts.append(c)
            if fixed_axes:                         # 2e passage : limites communes
                self._common_limits(charts)
            frames = []
            for c in charts:
                c._finalize()
                c._root.canvas.draw()
                frames.append(np.asarray(c._root.canvas.buffer_rgba()).copy())
        finally:
            for c in charts:
                plt.close(c._root)
        sizes = {f.shape for f in frames}
        if len(sizes) > 1:                         # taille commune (rare : figure redimensionnée)
            h = max(s[0] for s in sizes)
            w = max(s[1] for s in sizes)
            frames = [np.pad(f, ((0, h - f.shape[0]), (0, w - f.shape[1]), (0, 0)),
                             constant_values=255) for f in frames]
        step = int(round(1000 / fps))
        durations = [step] * (len(frames) - 1) + [step + int(round(pause * 1000))]
        if ext == '.gif':
            _write_gif(frames, durations, filename)
        elif ext == '.webp':
            _write_webp(frames, durations, filename)
        else:
            _write_mp4(frames, fps, int(round(pause * fps)), filename)
        self.frames = len(frames)
        return self

    @staticmethod
    def _common_limits(charts) -> None:
        """Mêmes limites d'axes sur toutes les images (axes cartésiens, même position).

        Une image dont les données n'ont pas d'étendue dans une dimension (un seul point,
        début d'une animation cumulative) est ignorée pour cette dimension : matplotlib
        l'élargit arbitrairement autour du point.
        """
        n = min(len(c._root.axes) for c in charts)
        for i in range(n):
            axes = [c._root.axes[i] for c in charts]
            if any(ax.name != 'rectilinear' or hasattr(ax, '_colorbar') for ax in axes):
                continue
            for dim, get, set_ in ((0, 'get_xlim', 'set_xlim'), (1, 'get_ylim', 'set_ylim')):
                spans = [ax.dataLim.width if dim == 0 else ax.dataLim.height for ax in axes]
                useful = [ax for ax, s in zip(axes, spans) if np.isfinite(s) and s > 0] or axes
                lims = np.array([getattr(ax, get)() for ax in useful], float)
                inverted = lims[0, 0] > lims[0, 1]
                lo, hi = np.nanmin(lims), np.nanmax(lims)
                for ax in axes:
                    getattr(ax, set_)((hi, lo) if inverted else (lo, hi))
