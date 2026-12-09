"""Annotations narratives : highlight, reference_line, reference_band, mark_extremes, message."""
import io

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.offsetbox import AnchoredOffsetbox
from matplotlib.patches import PathPatch

from plutovizu import Chart, Panels


@pytest.fixture
def regions():
    return pd.DataFrame({'region': ['Gbêkê', 'Poro', 'Bélier', 'Hambol'],
                         'rendement': [3.1, 4.2, 2.8, 3.6], 'pluie': [1100, 1250, 1050, 1180]})


@pytest.fixture
def series():
    return pd.DataFrame({'annee': range(2015, 2021), 'riz': [2.1, 2.3, 2.2, 2.6, 2.8, 2.5],
                         'mais': [1.8, 1.9, 2.0, 1.9, 2.1, 2.2]})


def _hex(c):
    return mcolors.to_hex(c)


def _texts(c):
    return [t.get_text() for t in c.ax.texts]


def _muted():
    ink = np.array(mcolors.to_rgb(plt.rcParams['axes.labelcolor']))
    bg = np.array(mcolors.to_rgb(plt.rcParams['axes.facecolor']))
    return _hex(0.25 * ink + 0.75 * bg)


# ── highlight ─────────────────────────────────────────────────────────────────

def test_highlight_bar_category(regions):
    c = Chart(regions).bar('region', 'rendement')
    before = _hex(c.ax.patches[1].get_facecolor())
    assert c.highlight('Poro') is c
    colours = [_hex(p.get_facecolor()) for p in c.ax.patches]
    assert colours[1] == before                               # Poro garde sa couleur
    assert colours[0] == colours[2] == colours[3] == _muted()  # les autres passent en gris


def test_highlight_several_and_colours(regions):
    c = Chart(regions).bar('region', 'rendement').highlight(['Poro', 'Hambol'],
                                                            color={'Poro': 'red'}, others='#cccccc')
    colours = [_hex(p.get_facecolor()) for p in c.ax.patches]
    assert colours[1] == '#ff0000' and colours[0] == colours[2] == '#cccccc'
    assert colours[3] not in ('#cccccc', '#ff0000')            # Hambol : couleur d'origine


def test_highlight_grouped_bars_by_series(regions):
    d = regions.assign(pluie=regions['pluie'] / 300)
    c = Chart(d).bar('region', ['rendement', 'pluie']).highlight('pluie')
    first, second = c.ax.containers
    assert all(_hex(p.get_facecolor()) == _muted() for p in first.patches)
    assert all(_hex(p.get_facecolor()) != _muted() for p in second.patches)


def test_highlight_lines_and_legend(series):
    c = Chart(series).line('annee', ['riz', 'mais']).set_legend().highlight('riz', color='crimson')
    riz, mais = c.ax.get_lines()
    assert _hex(riz.get_color()) == _hex('crimson') and _hex(mais.get_color()) == _muted()
    assert riz.get_zorder() > mais.get_zorder()
    handles = c.ax.get_legend().legend_handles
    assert _hex(handles[0].get_color()) == _hex('crimson')    # la légende suit


def test_highlight_unknown_name_lists_available(regions):
    c = Chart(regions).bar('region', 'rendement')
    with pytest.raises(ValueError, match='Poro'):
        c.highlight('Abidjan')


def test_highlight_survives_rounding(regions):
    c = Chart(regions).bar('region', 'rendement').highlight('Poro', color='red')
    c.save(io.BytesIO(), dpi=30)
    rounded = [p for p in c.ax.patches if isinstance(p, PathPatch)]
    assert rounded and sum(_hex(p.get_facecolor()) == '#ff0000' for p in rounded) == 1


# ── reference_line ────────────────────────────────────────────────────────────

def test_reference_line_mean_with_french_label(regions):
    c = Chart(regions).bar('region', 'rendement').reference_line('mean', of='rendement')
    line = c._reference_lines[0]
    assert line.get_ydata()[0] == pytest.approx(3.425)
    assert 'Moyenne : 3,42' in _texts(c) or 'Moyenne : 3,43' in _texts(c)


def test_reference_line_value_label_and_vertical(series):
    c = Chart(series).line('annee', 'riz')
    c.reference_line(2.5, 'Objectif : {value} t/ha').reference_line(2018, 'Variété', axis='x')
    assert 'Objectif : 2,5 t/ha' in _texts(c) and 'Variété' in _texts(c)
    assert c._reference_lines[1].get_xdata()[0] == 2018
    c2 = Chart(series).line('annee', 'riz').reference_line('median', of='riz', fmt='{:.2f}')
    assert 'Médiane : 2.40' in _texts(c2)                       # format imposé : tel quel


def test_reference_line_number_without_label(series):
    c = Chart(series).line('annee', 'riz').reference_line(2)
    assert _texts(c) == []


@pytest.mark.parametrize('kwargs', [dict(value='mode', of='riz'), dict(value='mean'),
                                    dict(value=1, axis='z')])
def test_reference_line_errors(series, kwargs):
    with pytest.raises(ValueError):
        Chart(series).line('annee', 'riz').reference_line(**kwargs)


def test_reference_line_not_in_legend(series):
    c = Chart(series).line('annee', ['riz', 'mais']).reference_line('mean', of='riz').set_legend()
    assert [t.get_text() for t in c.ax.get_legend().texts] == ['riz', 'mais']


# ── reference_band ────────────────────────────────────────────────────────────

def test_reference_band_horizontal_and_vertical(series):
    c = Chart(series).line('annee', 'riz')
    c.reference_band(2.2, 2.6, 'Zone cible').reference_band(2016, 2018, 'Sécheresse', axis='x',
                                                           side='right')
    spans = [p for p in c.ax.patches]
    assert len(spans) == 2 and {'Zone cible', 'Sécheresse'} <= set(_texts(c))
    y = spans[0].get_path().transformed(spans[0].get_patch_transform()).vertices[:, 1]
    assert np.allclose(sorted(set(np.round(y, 6)))[:2], [2.2, 2.6])


@pytest.mark.parametrize('kwargs', [dict(low=3, high=2), dict(low=1, high=2, side='top'),
                                    dict(low=1, high=2, axis='z')])
def test_reference_band_errors(series, kwargs):
    with pytest.raises(ValueError):
        Chart(series).line('annee', 'riz').reference_band(**kwargs)


# ── mark_extremes ─────────────────────────────────────────────────────────────

def test_mark_extremes_line_max(series):
    c = Chart(series).line('annee', 'riz').mark_extremes()
    assert _texts(c) == ['2,8']
    ring = [ln for ln in c.ax.get_lines() if ln.get_label() == '_extreme']
    assert len(ring) == 1 and ring[0].get_xdata()[0] == 2019


def test_mark_extremes_on_dates_and_categories():
    d = pd.DataFrame({'mois': pd.date_range('2024-01-01', periods=4, freq='MS'),
                      'pluie': [16, 87, 216, 30], 'nom': ['jan', 'fév', 'mar', 'avr']})
    c = Chart(d).line('mois', 'pluie').mark_extremes('both')
    c.save(io.BytesIO(), dpi=20)
    assert sorted(_texts(c)) == ['16', '216']
    c = Chart(d).line('nom', 'pluie').mark_extremes()
    c.save(io.BytesIO(), dpi=20)
    assert _texts(c) == ['216']


def test_mark_extremes_both_and_series_filter(series):
    c = Chart(series).line('annee', ['riz', 'mais']).mark_extremes('both', series='mais')
    assert sorted(_texts(c)) == ['1,8', '2,2']
    c2 = Chart(series).line('annee', ['riz', 'mais']).mark_extremes('both')
    assert len(c2.ax.texts) == 4


def test_mark_extremes_bars(regions):
    c = Chart(regions).bar('region', 'rendement').mark_extremes('both')
    assert sorted(_texts(c)) == ['2,8', '4,2']
    assert c.ax.patches[1].get_linewidth() == 1.5                 # barre max cerclée
    h = Chart(regions).bar('region', 'rendement', horizontal=True).mark_extremes()
    assert _texts(h) == ['4,2'] and h.ax.texts[0].get_horizontalalignment() == 'left'


def test_mark_extremes_errors(regions):
    with pytest.raises(ValueError):
        Chart(regions).bar('region', 'rendement').mark_extremes('top')
    with pytest.raises(ValueError, match='aucune'):
        Chart(regions).pie('rendement').mark_extremes()


# ── message ───────────────────────────────────────────────────────────────────

def test_message_box(regions):
    c = Chart(regions).bar('region', 'rendement').message('Poro en tête', title='À retenir',
                                                         loc='lower right')
    box = [a for a in c.ax.artists if isinstance(a, AnchoredOffsetbox)]
    assert len(box) == 1 and box[0].loc == 4                      # lower right
    from matplotlib.text import Text
    texts = [t.get_text() for t in box[0].findobj(Text) if t.get_text()]
    assert texts[:2] == ['À retenir', 'Poro en tête']
    assert box[0].patch.get_facecolor()[3] == 1                    # fond opaque
    c.save(io.BytesIO(), dpi=30)


def test_message_bad_loc(regions):
    with pytest.raises(ValueError):
        Chart(regions).bar('region', 'rendement').message('x', loc='nord')


# ── avec les autres fonctionnalités ───────────────────────────────────────────

def test_narrative_tools_in_panels_and_chaining(regions, series):
    p = Panels(1, 2)
    a = (Chart(regions, panel=p[0]).bar('region', 'rendement').highlight('Poro')
         .reference_line('mean', of='rendement').message('Texte'))
    b = (Chart(series, panel=p[1]).line('annee', ['riz', 'mais']).mark_extremes()
         .reference_band(2, 2.5, 'Cible'))
    p.save(io.BytesIO(), dpi=30)
    assert len(p[0].axes) == 1 and len(p[1].axes) == 1
    assert a.ax.texts and b.ax.texts
