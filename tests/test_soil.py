"""Pédologie : textures USDA, profils, courbes de rétention, infiltration…"""
import numpy as np
import pandas as pd
import pytest

from plutovizu import USDA_POLYGONS, Chart, texture_class


@pytest.mark.parametrize('sand, silt, clay, expected', [
    (92, 5, 3, 'Sable'), (80, 15, 5, 'Sable loameux'), (65, 25, 10, 'Loam sableux'),
    (40, 40, 20, 'Loam'), (20, 65, 15, 'Loam limoneux'), (5, 90, 5, 'Limon'),
    (60, 15, 25, 'Loam sablo-argileux'), (30, 35, 35, 'Loam argileux'),
    (10, 55, 35, 'Loam limono-argileux'), (50, 5, 45, 'Argile sableuse'),
    (5, 50, 45, 'Argile limoneuse'), (20, 20, 60, 'Argile'),
    (100, 0, 0, 'Sable'), (0, 0, 100, 'Argile'),   # sommets
    (0.4, 0.4, 0.2, 'Loam'),                        # fractions
])
def test_texture_class(sand, silt, clay, expected):
    assert texture_class(sand, silt, clay) == expected


def test_texture_class_every_point_classified():
    g = np.array([(s, si, 100 - s - si) for s in range(0, 101, 2) for si in range(0, 101 - s, 2)])
    assert (texture_class(g[:, 0], g[:, 1], g[:, 2]) != None).all()  # noqa: E711


def test_usda_polygons_sum_to_100():
    assert len(USDA_POLYGONS) == 12
    assert all(sum(v) == 100 for verts in USDA_POLYGONS.values() for v in verts)


def test_soil_texture_chart():
    sol = pd.DataFrame({'sable': [92, 40, 20], 'limon': [5, 40, 20], 'argile': [3, 20, 60]})
    c = Chart(sol).soil_texture('sable', 'limon', 'argile')
    assert c.texture_classes.tolist() == ['Sable', 'Loam', 'Argile']
    assert len(c.ax.patches) == 12


def test_soil_and_depth_profiles():
    h = pd.DataFrame({'fosse': ['P1'] * 3 + ['P2'] * 2, 'horizon': ['A', 'B', 'C', 'A', 'Bt'],
                      'haut': [0, 20, 60, 0, 30], 'bas': [20, 60, 120, 30, 90]})
    c = Chart(h).soil_profile('haut', 'bas', 'horizon', profile='fosse')
    assert len(c.ax.patches) == 5
    assert c.ax.get_ylim()[0] > c.ax.get_ylim()[1]               # profondeur vers le bas
    p = pd.DataFrame({'z': [0, 10, 30, 60] * 2, 'hum': [30, 25, 20, 18, 15, 14, 16, 17],
                      'date': ['juin'] * 4 + ['août'] * 4})
    dp = Chart(p).depth_profile('z', 'hum', group='date')
    assert dp.ax.yaxis_inverted()


def test_retention_curve_recovers_van_genuchten():
    pf = np.array([0, 1, 1.5, 2, 2.5, 3, 3.5, 4.2])
    theta = Chart._van_genuchten(10 ** pf, .08, .45, .02, 1.45)
    c = Chart(pd.DataFrame({'pF': pf, 'theta': theta})).retention_curve('pF', 'theta')
    r = c.retention.iloc[0]
    assert r['alpha'] == pytest.approx(.02, rel=1e-3) and r['n'] == pytest.approx(1.45, rel=1e-3)
    assert r['capacite_champ'] == pytest.approx(Chart._van_genuchten(10 ** 2.5, .08, .45, .02, 1.45))
    assert r['reserve_utile'] == pytest.approx(r['capacite_champ'] - r['point_fletrissement'])
    # kPa → pF : 10 kPa ≈ 102 cm ≈ pF 2,01 ; sans ajustement → interpolation
    kpa = Chart(pd.DataFrame({'s': [1, 10, 100, 1500], 'w': [.4, .3, .2, .1]})).retention_curve(
        's', 'w', unit='kPa', fit=False)
    assert kpa.retention.iloc[0]['point_fletrissement'] == pytest.approx(.1, abs=.01)
    with pytest.raises(ValueError):
        Chart(pd.DataFrame({'s': [1], 'w': [1]})).retention_curve('s', 'w', unit='bar')


def test_grain_size_curve_d_values():
    d = pd.DataFrame({'d': [0.001, 0.01, 0.1, 1.0], 'p': [0, 10, 60, 100]})
    g = Chart(d).grain_size_curve('d', 'p').grain_size.iloc[0]
    assert g['D10'] == pytest.approx(0.01) and g['D60'] == pytest.approx(0.1)
    assert g['Cu'] == pytest.approx(10)
    assert np.isnan(Chart(d.iloc[2:]).grain_size_curve('d', 'p').grain_size.iloc[0]['D10'])


def test_exchange_complex_base_saturation():
    d = pd.DataFrame({'h': ['A', 'B'], 'Ca': [6, 3], 'Mg': [2, 1], 'acid': [2, 4], 'T': [10, 10]})
    c = Chart(d).exchange_complex('h', ['Ca', 'Mg'], acidity='acid', cec='T')
    assert c.base_saturation.tolist() == pytest.approx([80, 40])
    c = Chart(d).exchange_complex('h', ['Ca', 'Mg'], acidity='acid')    # T = S + acidité
    assert c.base_saturation.tolist() == pytest.approx([80, 50])


@pytest.mark.parametrize('model', ['philip', 'horton'])
def test_infiltration_curve_fits(model):
    t = np.array([1, 2, 5, 10, 20, 30, 60, 90, 120], float)
    cum = 6 * np.sqrt(t) + .4 * t if model == 'philip' else .8 * t + (4 - .8) * (1 - np.exp(-.15 * t)) / .15
    c = Chart(pd.DataFrame({'t': t, 'I': cum})).infiltration_curve('t', 'I', model=model)
    assert c.infiltration['final_rate'] == pytest.approx(.4 if model == 'philip' else .8, rel=1e-3)
    with pytest.raises(ValueError):
        Chart(pd.DataFrame({'t': t, 'I': cum})).infiltration_curve('t', 'I', model='kostiakov')


def test_isopleth_dates_and_depth_down():
    dates = pd.date_range('2025-01-01', periods=6, freq='MS')
    d = pd.DataFrame([(dt, z, z + k) for k, dt in enumerate(dates) for z in (10, 30, 60)],
                     columns=['date', 'prof', 'hum'])
    c = Chart(d).isopleth('date', 'prof', 'hum')
    lo, hi = c.ax.get_ylim()
    assert lo > hi and len(c.fig.axes) == 2                            # profondeur vers le bas + barre de couleur


def test_soil_properties_panels_and_steps():
    d = pd.DataFrame({'haut': [0, 20], 'bas': [20, 50], 'pH': [6, 7], 'MO': [3, 1]})
    c = Chart(d).soil_properties('haut', ['pH', 'MO'], bottom='bas').title('Profil')
    assert len(c.axes) == 2 and c.ax is c.axes[0]
    assert c.axes[0].lines[0].get_ydata().tolist() == [0, 20, 20, 50]   # paliers par horizon
    assert c.axes[0].get_ylim()[0] > 50 and c.fig._suptitle.get_text() == 'Profil'
