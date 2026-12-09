"""Export HTML interactif : figure en SVG (rendu identique à l'image) + infobulles, zoom et
déplacement, sans dépendance ni connexion (usage interne : Chart.to_html, Panels.to_html).

Le SVG est produit par matplotlib ; des zones invisibles posées sur les données (barres,
points, sommets des courbes) portent le texte des infobulles. Un petit script gère
l'affichage des infobulles, le zoom (molette), le déplacement (glisser), la remise à zéro
(double-clic ou bouton) et le téléchargement en SVG ou PNG.
"""
import html
import io
import json
import re
from typing import Iterable, List, Optional

import matplotlib
import matplotlib.dates as mdates
import numpy as np
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.container import BarContainer
from matplotlib.image import AxesImage
from matplotlib.patches import Wedge

MAX_POINTS = 3000          # au-delà, une série n'a plus d'infobulles (fichier trop lourd)


def _num(v) -> str:
    """Nombre lisible à la française : 4,25 ; 1 250 ; 0,0031."""
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(f):
        return '—'
    if f == int(f) and abs(f) < 1e15:
        return f'{int(f):,}'.replace(',', ' ')
    return f'{f:.4g}'.replace('.', ',')


def _value(v, axis) -> str:
    """Valeur d'une coordonnée, selon la nature de l'axe (dates, catégories, nombres)."""
    if isinstance(v, np.datetime64) or hasattr(v, 'strftime'):
        return str(np.datetime_as_string(np.datetime64(v, 'D')))
    if isinstance(v, str):
        return v
    conv = axis.get_converter() if axis is not None else None
    if conv is not None and 'Date' in type(conv).__name__:
        return mdates.num2date(float(v)).strftime('%Y-%m-%d')
    return _num(v)


def _category(axis, pos: float) -> Optional[str]:
    """Étiquette de graduation la plus proche d'une position (axe de catégories)."""
    ticks = np.asarray(axis.get_ticklocs(), float)
    labels = [t.get_text() for t in axis.get_ticklabels()]
    if not len(ticks) or not any(labels):
        return None
    i = int(np.argmin(np.abs(ticks - pos)))
    return labels[i] or None


def _labels_for(axis, centers: np.ndarray) -> list:
    """Étiquettes des cases d'une grille : graduations si chaque case en porte une
    (carte de chaleur), sinon la coordonnée du centre."""
    ticks = np.asarray(axis.get_ticklocs(), float)
    labels = [t.get_text() for t in axis.get_ticklabels()]
    span = float(np.ptp(centers)) or 1.0
    if len(ticks) == len(centers) and any(labels) and \
            np.allclose(np.sort(ticks), np.sort(centers), atol=1e-6 * span):
        order = {round(float(t), 9): lab for t, lab in zip(ticks, labels)}
        return [order.get(round(float(c), 9), _num(c)) for c in centers]
    return [_value(c, axis) for c in centers]


def _cells(ax, mappable):
    """Cases (x0, y0, x1, y1, valeur) d'une grille colorée : imshow ou pcolormesh."""
    if isinstance(mappable, AxesImage):
        arr = np.ma.asarray(mappable.get_array())
        if arr.ndim != 2:
            return None
        ny, nx = arr.shape
        left, right, bottom, top = mappable.get_extent()
        xs = np.linspace(left, right, nx + 1)
        ys = (np.linspace(top, bottom, ny + 1) if mappable.origin == 'upper'
              else np.linspace(bottom, top, ny + 1))
        return [(xs[j], ys[i], xs[j + 1], ys[i + 1], arr[i, j]) for i in range(ny) for j in range(nx)]
    coords = mappable.get_coordinates()
    ny, nx = coords.shape[0] - 1, coords.shape[1] - 1
    arr = np.ma.asarray(mappable.get_array()).reshape(ny, nx)
    return [(coords[i, j, 0], coords[i, j, 1], coords[i + 1, j + 1, 0], coords[i + 1, j + 1, 1],
             arr[i, j]) for i in range(ny) for j in range(nx)]


def _grid_hits(ax, to_svg) -> List[dict]:
    hits = []
    for m in list(ax.images) + [c for c in ax.collections if isinstance(c, QuadMesh)]:
        cells = _cells(ax, m)
        if not cells or len(cells) > MAX_POINTS:
            continue
        cb = getattr(m, 'colorbar', None)
        vname = (cb.ax.get_ylabel() or cb.ax.get_xlabel()) if cb is not None else ''
        xc = np.array([(c[0] + c[2]) / 2 for c in cells])
        yc = np.array([(c[1] + c[3]) / 2 for c in cells])
        ux, uy = np.unique(xc), np.unique(yc)
        xl = dict(zip(ux, _labels_for(ax.xaxis, ux)))
        yl = dict(zip(uy, _labels_for(ax.yaxis, uy)))
        xname, yname = _axis_name(ax, 'x', 'colonne'), _axis_name(ax, 'y', 'ligne')
        for (x0, y0, x1, y1, v), cx, cy in zip(cells, xc, yc):
            if v is np.ma.masked:
                continue
            (a0, b0), (a1, b1) = ax.transData.transform([(x0, y0), (x1, y1)])
            rows = [(yname, yl[cy]), (xname, xl[cx]), (vname or 'valeur', _num(v))]
            hits.append(dict(kind='rect', box=to_svg(a0, b0, a1, b1), tip=_tip('', rows)))
    return hits


def keep_wedges(axes) -> None:
    """Garde les secteurs d'origine (l'arrondi des coins les remplace par des PathPatch)."""
    for ax in axes:
        wedges = [p for p in ax.patches if isinstance(p, Wedge)]
        if wedges and not getattr(ax, '_pv_wedges', None):
            ax._pv_wedges = wedges


def _wedge_hits(ax, to_svg) -> List[dict]:
    """Secteurs de camembert et d'anneau (y compris remplacés par leur version arrondie)."""
    wedges = list(getattr(ax, '_pv_wedges', None) or [p for p in ax.patches if isinstance(p, Wedge)])
    rings = {}                                   # secteurs d'un même cercle (centre, rayon)
    for w in wedges:
        rings.setdefault((round(w.center[0], 6), round(w.center[1], 6), round(w.r, 6)), []).append(w)
    # Un vrai camembert (ou anneau) : au moins 2 secteurs qui font le tour complet ;
    # les barres radiales et les arcs d'un diagramme en cordes n'ont pas d'infobulle « part ».
    wedges = [w for ring in rings.values() if len(ring) >= 2
              and abs(sum(x.theta2 - x.theta1 for x in ring) - 360) < 1 for w in ring]
    hits = []
    for w in wedges:
        share = (w.theta2 - w.theta1) / 360
        label = w.get_label() if not w.get_label().startswith('_') else ''
        poly = w.get_path().to_polygons(w.get_transform(), closed_only=False)
        if not poly:
            continue
        pts = [to_svg(x, y) for x, y in poly[0]]
        rows = [('part', f'{share * 100:.1f} %'.replace('.', ','))]
        hits.append(dict(kind='path', points=pts, tip=_tip(label, rows)))
    return hits


def _axis_name(ax, which: str, default: str) -> str:
    label = (ax.get_xlabel() if which == 'x' else ax.get_ylabel()).strip()
    return label or default


def _tip(series: str, rows: List[tuple]) -> str:
    lines = [f'<b>{html.escape(series)}</b>'] if series else []
    lines += [f'{html.escape(k)} : {html.escape(v)}' for k, v in rows]
    return '<br>'.join(lines)


def _hits_for_axes(ax, to_svg) -> List[dict]:
    """Zones d'infobulle d'un axe : barres, nuages de points, sommets de courbes."""
    if getattr(ax, 'name', '') == '3d' or hasattr(ax, '_colorbar'):   # 3D, barre de couleur
        return []
    hits = []
    xname, yname = _axis_name(ax, 'x', 'x'), _axis_name(ax, 'y', 'y')
    # barres
    for cont in ax.containers:
        if not isinstance(cont, BarContainer):
            continue
        series = cont.get_label() if not cont.get_label().startswith('_') else ''
        horizontal = cont.orientation == 'horizontal'
        for p in cont.patches:
            x0, y0, w, h = p.get_x(), p.get_y(), p.get_width(), p.get_height()
            (ax0, ay0), (ax1, ay1) = ax.transData.transform([(x0, y0), (x0 + w, y0 + h)])
            cat = _category(ax.yaxis if horizontal else ax.xaxis,
                            y0 + h / 2 if horizontal else x0 + w / 2)
            value = w if horizontal else h
            rows = [((yname if horizontal else xname), cat or _num(y0 + h / 2 if horizontal
                                                                    else x0 + w / 2)),
                    ((xname if horizontal else yname), _num(value))]
            hits.append(dict(kind='rect', box=to_svg(ax0, ay0, ax1, ay1),
                             tip=_tip(series, rows)))
    # nuages de points
    for coll in ax.collections:
        if not isinstance(coll, PathCollection):
            continue
        offsets = np.asarray(coll.get_offsets(), float)
        if not len(offsets) or len(offsets) > MAX_POINTS:
            continue
        series = coll.get_label() if not coll.get_label().startswith('_') else ''
        pts = coll.get_offset_transform().transform(offsets)
        for (px, py), (dx, dy) in zip(pts, offsets):
            if not (np.isfinite(px) and np.isfinite(py)):
                continue
            hits.append(dict(kind='point', at=to_svg(px, py), tip=_tip(
                series, [(xname, _value(dx, ax.xaxis)), (yname, _value(dy, ax.yaxis))])))
    # courbes (sommets)
    for line in ax.get_lines():
        label = line.get_label()
        if label in ('_reference', '_extreme') or not line.get_visible():
            continue
        if line.get_transform() is not ax.transData:    # axhline, axvline : repères
            continue
        xs, ys = line.get_xdata(), line.get_ydata()
        if np.ndim(xs) == 0 or not len(xs):
            continue
        if len(xs) > MAX_POINTS:
            continue
        try:
            disp = line.get_transform().transform(
                np.column_stack([line.convert_xunits(xs), line.convert_yunits(ys)]).astype(float))
        except (TypeError, ValueError):
            continue
        series = label if not label.startswith('_') else ''
        for (px, py), dx, dy in zip(disp, xs, ys):
            if not (np.isfinite(px) and np.isfinite(py)):
                continue
            hits.append(dict(kind='point', at=to_svg(px, py), tip=_tip(
                series, [(xname, _value(dx, ax.xaxis)), (yname, _value(dy, ax.yaxis))])))
    hits += _grid_hits(ax, to_svg) + _wedge_hits(ax, to_svg)
    return hits


def _svg_hits(hits: Iterable[dict]) -> str:
    out = []
    for h in hits:
        tip = html.escape(h['tip'], quote=True)
        if h['kind'] == 'rect':
            x0, y0, x1, y1 = h['box']
            x, y = min(x0, x1), min(y0, y1)
            w, hh = max(abs(x1 - x0), 1.5), max(abs(y1 - y0), 1.5)
            out.append(f'<rect class="pv-hit" x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" '
                       f'height="{hh:.2f}" data-tip="{tip}"/>')
        elif h['kind'] == 'path':
            d = 'M' + ' L'.join(f'{x:.2f} {y:.2f}' for x, y in h['points']) + ' Z'
            out.append(f'<path class="pv-hit" d="{d}" data-tip="{tip}"/>')
        else:
            x, y = h['at']
            out.append(f'<circle class="pv-hit" cx="{x:.2f}" cy="{y:.2f}" r="5" data-tip="{tip}"/>')
    return '<g id="pv-hits">' + ''.join(out) + '</g>'


def figure_to_html(fig, axes, title: Optional[str] = None, tooltips: bool = True) -> str:
    """Page HTML autonome : la figure en SVG, enrichie d'infobulles et de zoom.

    fig : figure matplotlib racine (déjà finalisée : traduction, légendes, arrondis) ;
    axes : axes dont les données reçoivent des infobulles.
    """
    fig.draw_without_rendering()
    renderer = fig._get_renderer()
    bbox = fig.get_tightbbox(renderer).padded(0.1)          # comme savefig(bbox_inches='tight')
    dpi = fig.dpi

    def to_svg(*xy):
        """Pixels d'affichage → coordonnées du SVG (points, origine en haut à gauche)."""
        out = []
        for i in range(0, len(xy), 2):
            x_in, y_in = xy[i] / dpi, xy[i + 1] / dpi
            out += [(x_in - bbox.x0) * 72, (bbox.y1 - y_in) * 72]
        return tuple(out)

    hits = [h for ax in axes for h in _hits_for_axes(ax, to_svg)] if tooltips else []
    buf = io.StringIO()
    # Identifiants internes (zones de découpe…) dérivés du contenu : page reproductible, et
    # plusieurs graphiques sur une même page sans conflit d'identifiants.
    with matplotlib.rc_context({'svg.hashsalt': 'plutovizu'}):
        fig.savefig(buf, format='svg', bbox_inches=bbox, facecolor=fig.get_facecolor())
    svg = buf.getvalue()
    svg = svg[svg.index('<svg'):]                            # sans l'en-tête XML / DOCTYPE
    svg = re.sub(r'\s*<metadata>.*?</metadata>', '', svg, count=1, flags=re.S)   # date, logiciel
    svg = re.sub(r'<svg ', '<svg id="pv-svg" ', svg, count=1)
    svg = svg.replace('</svg>', _svg_hits(hits) + '</svg>', 1) if hits else svg
    width, height = bbox.width * 72, bbox.height * 72
    name = title or 'Graphique plutovizu'
    facecolor = '#%02x%02x%02x' % tuple(int(255 * c) for c in fig.get_facecolor()[:3])
    return _PAGE.replace('{{TITLE}}', html.escape(name)) \
                .replace('{{BG}}', facecolor) \
                .replace('{{W}}', f'{width:.1f}').replace('{{H}}', f'{height:.1f}') \
                .replace('{{NHITS}}', json.dumps(len(hits))) \
                .replace('{{SVG}}', svg)


_PAGE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="generator" content="plutovizu">
<title>{{TITLE}}</title>
<style>
  body { margin: 0; padding: 16px; background: {{BG}}; font-family: system-ui, -apple-system,
         "Segoe UI", Roboto, sans-serif; }
  .pv-bar, .pv-wrap { -webkit-user-select: none; user-select: none; }
  .pv-wrap { position: relative; max-width: {{W}}pt; margin: 0 auto; }
  .pv-wrap svg { width: 100%; height: auto; display: block; touch-action: none; cursor: grab; }
  .pv-wrap svg.pv-drag { cursor: grabbing; }
  .pv-hit { fill: transparent; stroke: none; pointer-events: all; cursor: pointer; }
  .pv-hit:hover { fill: rgba(255, 255, 255, .25); stroke: rgba(0, 0, 0, .55); stroke-width: 1.2; }
  .pv-tip { position: fixed; pointer-events: none; z-index: 10; display: none;
            background: rgba(20, 20, 28, .92); color: #fff; padding: 6px 9px; border-radius: 6px;
            font-size: 13px; line-height: 1.4; max-width: 280px; box-shadow: 0 2px 8px rgba(0,0,0,.25); }
  .pv-bar { display: flex; gap: 6px; justify-content: flex-end; margin: 0 auto 6px;
            max-width: {{W}}pt; }
  .pv-bar button { font: inherit; font-size: 12px; padding: 3px 9px; border-radius: 6px;
                   border: 1px solid rgba(127,127,127,.5); background: rgba(255,255,255,.85);
                   cursor: pointer; }
  .pv-bar button:hover { background: #fff; }
  .pv-help { font-size: 11px; color: #888; margin-right: auto; align-self: center; }
</style>
</head>
<body>
<div class="pv-bar">
  <span class="pv-help">Molette : zoom · glisser : déplacer · double-clic : revenir</span>
  <button id="pv-reset" title="Revenir à la vue d'origine">Vue d'origine</button>
  <button id="pv-svg-dl" title="Télécharger en SVG">SVG</button>
  <button id="pv-png-dl" title="Télécharger en PNG">PNG</button>
</div>
<div class="pv-wrap">
{{SVG}}
</div>
<div class="pv-tip" id="pv-tip"></div>
<script>
(function () {
  var svg = document.getElementById('pv-svg'), tip = document.getElementById('pv-tip');
  var W = {{W}}, H = {{H}}, view = [0, 0, W, H], nhits = {{NHITS}};
  svg.setAttribute('viewBox', view.join(' '));
  svg.removeAttribute('width'); svg.removeAttribute('height');
  function set(v) { view = v; svg.setAttribute('viewBox', v.join(' ')); }
  function reset() { set([0, 0, W, H]); }
  function toSvg(e) {
    var r = svg.getBoundingClientRect();
    return [view[0] + (e.clientX - r.left) / r.width * view[2],
            view[1] + (e.clientY - r.top) / r.height * view[3]];
  }
  svg.addEventListener('wheel', function (e) {
    e.preventDefault();
    var k = e.deltaY < 0 ? 0.85 : 1 / 0.85, p = toSvg(e);
    var w = Math.min(W, view[2] * k), h = Math.min(H, view[3] * k);
    var x = p[0] - (p[0] - view[0]) * w / view[2], y = p[1] - (p[1] - view[1]) * h / view[3];
    if (w >= W) { x = 0; y = 0; }
    set([x, y, w, h]);
  }, { passive: false });
  var start = null;
  svg.addEventListener('pointerdown', function (e) {
    if (view[2] >= W) return;
    start = [e.clientX, e.clientY, view[0], view[1]];
    svg.classList.add('pv-drag'); svg.setPointerCapture(e.pointerId);
  });
  svg.addEventListener('pointermove', function (e) {
    if (!start) return;
    var r = svg.getBoundingClientRect();
    set([start[2] - (e.clientX - start[0]) / r.width * view[2],
         start[3] - (e.clientY - start[1]) / r.height * view[3], view[2], view[3]]);
  });
  function stop() { start = null; svg.classList.remove('pv-drag'); }
  svg.addEventListener('pointerup', stop); svg.addEventListener('pointercancel', stop);
  svg.addEventListener('dblclick', reset);
  document.getElementById('pv-reset').addEventListener('click', reset);
  if (nhits) {
    document.querySelectorAll('.pv-hit').forEach(function (h) {
      h.addEventListener('pointerenter', function () {
        tip.innerHTML = h.getAttribute('data-tip'); tip.style.display = 'block';
      });
      h.addEventListener('pointermove', function (e) {
        var x = e.clientX + 14, y = e.clientY + 14, r = tip.getBoundingClientRect();
        if (x + r.width > window.innerWidth) x = e.clientX - r.width - 10;
        if (y + r.height > window.innerHeight) y = e.clientY - r.height - 10;
        tip.style.left = x + 'px'; tip.style.top = y + 'px';
      });
      h.addEventListener('pointerleave', function () { tip.style.display = 'none'; });
    });
  }
  function source() {
    var clone = svg.cloneNode(true), hits = clone.querySelector('#pv-hits');
    if (hits) hits.remove();
    clone.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
    clone.setAttribute('width', W + 'pt'); clone.setAttribute('height', H + 'pt');
    clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    return new XMLSerializer().serializeToString(clone);
  }
  function save(url, name) {
    var a = document.createElement('a'); a.href = url; a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
  }
  var base = (document.title || 'graphique').replace(/[^\\p{L}\\p{N}\\-]+/gu, '_');
  document.getElementById('pv-svg-dl').addEventListener('click', function () {
    var url = URL.createObjectURL(new Blob([source()], { type: 'image/svg+xml' }));
    save(url, base + '.svg'); setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  });
  document.getElementById('pv-png-dl').addEventListener('click', function () {
    var img = new Image(), scale = 3;
    img.onload = function () {
      var c = document.createElement('canvas');
      c.width = W * scale * 4 / 3; c.height = H * scale * 4 / 3;
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      save(c.toDataURL('image/png'), base + '.png');
    };
    img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(source());
  });
})();
</script>
</body>
</html>
"""
