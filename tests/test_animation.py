"""Graphiques animés : Chart.animate (GIF, WebP, MP4)."""
import shutil

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageSequence

from plutovizu import Chart, Panels


@pytest.fixture
def production():
    rng = np.random.default_rng(0)
    rows = [(a, r, round(2 + 0.2 * (a - 2020) + i * 0.5 + rng.normal(0, 0.2), 2))
            for a in range(2020, 2025) for i, r in enumerate(['Gbêkê', 'Poro', 'Bélier'])]
    return pd.DataFrame(rows, columns=['annee', 'region', 'rendement'])


@pytest.fixture
def pluie():
    return pd.DataFrame({'date': pd.date_range('2024-01-01', periods=6, freq='MS'),
                         'pluie': [16, 24, 87, 117, 93, 148]})


def _frames(path):
    return [f.convert('RGB').copy() for f in ImageSequence.Iterator(Image.open(path))]


def _capture(draw):
    """Garde les graphiques de chaque image pour les inspecter."""
    seen = []

    def wrapped(c):
        seen.append(c)
        return draw(c)
    return wrapped, seen


# ── formats ───────────────────────────────────────────────────────────────────

def test_gif(production, tmp_path):
    c = Chart(production, figsize=(4, 3))
    out = tmp_path / 'a.gif'
    assert c.animate('annee', lambda c: c.bar('region', 'rendement'), out, fps=4, pause=1) is c
    assert c.frames == 5
    im = Image.open(out)
    assert im.n_frames == 5 and im.info['loop'] == 0 and im.size == (400, 300)
    durations = []
    for f in ImageSequence.Iterator(im):
        durations.append(f.info['duration'])
    assert durations[:-1] == [250] * 4 and durations[-1] == 1250      # dernière image tenue
    frames = _frames(out)
    assert len({f.tobytes() for f in frames}) == 5                     # images différentes


def test_webp(production, tmp_path):
    out = tmp_path / 'a.webp'
    Chart(production, figsize=(4, 3)).animate('annee', lambda c: c.bar('region', 'rendement'), out)
    assert Image.open(out).n_frames == 5


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='ffmpeg absent')
def test_mp4(production, tmp_path):
    out = tmp_path / 'a.mp4'
    Chart(production, figsize=(4, 3)).animate('annee', lambda c: c.bar('region', 'rendement'),
                                              out, fps=2, pause=1)
    data = out.read_bytes()
    assert data[4:8] == b'ftyp' and len(data) > 1000


def test_mp4_without_ffmpeg_explains(production, tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, 'which', lambda *a, **k: None)
    with pytest.raises(RuntimeError, match='ffmpeg'):
        Chart(production).animate('annee', lambda c: c.bar('region', 'rendement'),
                                  tmp_path / 'a.mp4')


# ── contenu des images ────────────────────────────────────────────────────────

def test_one_frame_per_value_and_fixed_axes(production, tmp_path):
    draw, seen = _capture(lambda c: c.bar('region', 'rendement'))
    Chart(production).animate('annee', draw, tmp_path / 'a.gif')
    assert [len(c.data) for c in seen] == [3] * 5
    assert len({c.ax.get_ylim() for c in seen}) == 1                   # axe y commun
    assert seen[0].ax.get_ylim()[1] >= production['rendement'].max()
    draw, free = _capture(lambda c: c.bar('region', 'rendement'))
    Chart(production).animate('annee', draw, tmp_path / 'b.gif', fixed_axes=False)
    assert len({c.ax.get_ylim() for c in free}) > 1


def test_cumulative_line_keeps_the_final_range(pluie, tmp_path):
    draw, seen = _capture(lambda c: c.line('date', 'pluie'))
    Chart(pluie).animate('date', draw, tmp_path / 'p.gif', cumulative=True)
    assert [len(c.data) for c in seen] == [1, 2, 3, 4, 5, 6]
    xlims = {c.ax.get_xlim() for c in seen}
    assert len(xlims) == 1                                             # même axe des dates
    lo, hi = xlims.pop()
    assert hi - lo < 250                                               # ~6 mois, pas ±2 ans


def test_frame_labels(production, pluie, tmp_path):
    draw, seen = _capture(lambda c: c.bar('region', 'rendement'))
    Chart(production).animate('annee', draw, tmp_path / 'a.gif', label_format='Campagne {}')
    assert [c.ax.texts[-1].get_text() for c in seen][:2] == ['Campagne 2020', 'Campagne 2021']
    draw, seen = _capture(lambda c: c.line('date', 'pluie'))
    Chart(pluie).animate('date', draw, tmp_path / 'p.gif')
    assert [c.ax.texts[-1].get_text() for c in seen][:3] == ['2024-01', '2024-02', '2024-03']
    draw, seen = _capture(lambda c: c.line('date', 'pluie'))
    Chart(pluie).animate('date', draw, tmp_path / 'q.gif', label=False)
    assert all(not c.ax.texts for c in seen)


def test_order(production, tmp_path):
    draw, seen = _capture(lambda c: c.bar('region', 'rendement'))
    Chart(production).animate('annee', draw, tmp_path / 'a.gif', order=[2024, 2020])
    assert [c.data['annee'].iloc[0] for c in seen] == [2024, 2020]
    with pytest.raises(ValueError, match='absentes'):
        Chart(production).animate('annee', draw, tmp_path / 'b.gif', order=[1999])


def test_theme_translation_and_rounding_carried(production, tmp_path):
    draw, seen = _capture(lambda c: c.bar('region', 'rendement').labels(xlabel='Température'))
    c = Chart(production, theme='neon').translate('en')
    c.animate('annee', draw, tmp_path / 'a.gif')
    neon_bg = mcolors.to_hex(seen[0].fig.get_facecolor())
    assert neon_bg != '#ffffff'
    assert all(mcolors.to_hex(s.fig.get_facecolor()) == neon_bg for s in seen)
    assert seen[0].ax.get_xlabel() == 'Temperature'


def test_figures_are_closed(production, tmp_path):
    before = set(plt.get_fignums())
    Chart(production).animate('annee', lambda c: c.bar('region', 'rendement'), tmp_path / 'a.gif')
    assert set(plt.get_fignums()) == before


# ── erreurs ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize('kwargs, error', [
    (dict(frame='mois'), ValueError), (dict(draw='bar'), TypeError),
    (dict(filename='a.png'), ValueError), (dict(fps=0), ValueError)])
def test_errors(production, tmp_path, kwargs, error):
    args = dict(frame='annee', draw=lambda c: c.bar('region', 'rendement'),
                filename=tmp_path / 'a.gif')
    args.update(kwargs)
    if 'filename' in kwargs:
        args['filename'] = tmp_path / kwargs['filename']
    with pytest.raises(error):
        Chart(production).animate(**args)


def test_not_in_a_panel(production, tmp_path):
    p = Panels(1, 2)
    with pytest.raises(ValueError, match='panneau'):
        Chart(production, panel=p[0]).animate('annee', lambda c: c.bar('region', 'rendement'),
                                              tmp_path / 'a.gif')
