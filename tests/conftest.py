"""Fixtures communes à tous les fichiers de tests."""
import matplotlib

matplotlib.use('Agg')  # pas de fenêtre GUI pendant les tests

import os
import pathlib
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from helpers import MOIS


@pytest.fixture(autouse=True)
def close_figures():
    with matplotlib.rc_context():  # aucun thème ne fuit d'un test à l'autre
        yield
    plt.close('all')


@pytest.fixture
def df():
    np.random.seed(0)
    return pd.DataFrame({
        'x': range(10),
        'a': np.random.randn(10),
        'b': np.random.randn(10),
        'cat': list('AABBCCDDEE'),
    })


@pytest.fixture
def climate():
    return pd.DataFrame({
        'mois': ['Jan', 'Fév', 'Mar', 'Avr', 'Mai', 'Jun',
                 'Jul', 'Aoû', 'Sep', 'Oct', 'Nov', 'Déc'],
        'temp': [24.1, 26.1, 26.6, 26.5, 26.1, 25.0,
                 23.9, 23.9, 24.3, 24.8, 24.9, 23.7],
        'precip': [16, 23.9, 86.7, 116.7, 92.9, 147.8,
                   143.2, 215.8, 167.1, 109.4, 30.3, 33],
    })


@pytest.fixture
def essai():
    """Essai agronomique : 3 variétés × 4 doses d'azote × 3 répétitions."""
    rng = np.random.default_rng(1)
    rows = []
    for v, gain in [('V1', 0.0), ('V2', 0.6), ('V3', 1.2)]:
        for dose in [0, 40, 80, 120]:
            for rep in range(3):
                rows.append({'variete': v, 'dose': dose, 'rep': rep,
                             'rendement': 3 + gain + 0.02 * dose - 0.0001 * dose ** 2
                                          + rng.normal(0, 0.2)})
    return pd.DataFrame(rows)


@pytest.fixture
def cultures():
    return pd.DataFrame({
        'famille': ['Céréales', 'Céréales', 'Céréales', 'Légumineuses', 'Légumineuses', 'Tubercules'],
        'culture': ['Riz', 'Maïs', 'Mil', 'Niébé', 'Arachide', 'Manioc'],
        'surface': [40, 25, 15, 12, 20, 8],
    })


@pytest.fixture
def avis():
    return pd.DataFrame({
        'reponse': ["Le prix de l'engrais est trop élevé",
                    "Manque d'eau et prix de l'engrais",
                    "L'accès à l'eau reste difficile, le prix aussi",
                    "Semences améliorées trop chères"],
        'q1': ['D’accord', 'Tout à fait', 'Neutre', 'D’accord'],
        'q2': ['Pas du tout', 'Pas d’accord', 'Neutre', 'D’accord'],
    })


@pytest.fixture
def grille():
    xs, ys = np.meshgrid(np.linspace(0, 4, 9), np.linspace(0, 3, 7))
    return pd.DataFrame({'x': xs.ravel(), 'y': ys.ravel(),
                         'z': np.sin(xs.ravel()) + np.cos(ys.ravel()),
                         'u': -ys.ravel() + 1.5, 'v': xs.ravel() - 2})


@pytest.fixture
def points():
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0, 100, 40), rng.uniform(0, 60, 40)
    return pd.DataFrame({'x': x, 'y': y, 'ph': 5.5 + x / 100 + rng.normal(0, .1, 40),
                         'u': rng.normal(size=40), 'v': rng.normal(size=40)})


@pytest.fixture
def station():
    return pd.DataFrame({'mois': MOIS,
                         'temp': [24, 26, 28, 30, 31, 30, 28, 27, 27, 28, 27, 25],
                         'pluie': [0, 0, 0, 5, 30, 100, 300, 300, 150, 40, 2, 0],
                         'etp': [140, 150, 180, 190, 200, 170, 140, 120, 120, 140, 140, 135],
                         'tmin': [-1, 2, 5, 8, 10, 12, 12, 12, 10, 6, 2, -2]})


@pytest.fixture
def villes():
    return pd.DataFrame({'ville': ['Dakar', 'Thiès', 'Kaolack', 'Tambacounda'],
                         'lon': [-17.44, -16.93, -16.07, -13.67],
                         'lat': [14.69, 14.79, 14.15, 13.77],
                         'pluie': [400, 500, 650, 850],
                         'zone': ['côte', 'centre', 'centre', 'est']})


@pytest.fixture
def communaute():
    """20 sites le long d'un gradient d'humidité, 8 espèces à réponse en cloche."""
    rng = np.random.default_rng(4)
    hum = np.linspace(10, 90, 20)
    optima = np.linspace(15, 85, 8)
    ab = rng.poisson(30 * np.exp(-((hum[:, None] - optima[None, :]) / 15) ** 2)) + (rng.random((20, 8)) < .1)
    d = pd.DataFrame(ab, columns=[f'sp{i}' for i in range(8)])
    d['humidite'] = hum
    d['ph'] = 5 + rng.normal(0, .3, 20) + hum / 100
    d['site'] = [f'S{i:02d}' for i in range(20)]
    d['zone'] = np.where(hum < 50, 'sèche', 'humide')
    return d


@pytest.fixture
def pistes():
    return pd.DataFrame([('A', 'B', 4), ('A', 'C', 1), ('C', 'B', 2), ('B', 'D', 5), ('C', 'D', 8)],
                        columns=['de', 'vers', 'km'])


@pytest.fixture
def classement():
    perms = [[1, 2, 3], [2, 1, 3], [3, 1, 2]]
    return pd.DataFrame([(s, e, r) for s, p in zip(['J1', 'J2', 'J3'], perms) for e, r in zip('ABC', p)],
                        columns=['journee', 'equipe', 'rang'])


@pytest.fixture
def stations_emb():
    return pd.DataFrame({'station': ['A', 'B', 'C'], 'P': [650, 290, 45],
                         'M': [30.5, 34.5, 41.0], 'm': [8.0, -0.5, 5.5]})


DOCS = pathlib.Path(__file__).resolve().parent.parent / 'docs'


@pytest.fixture(scope='session')
def catalogue():
    pytest.importorskip('geopandas')
    if not (DOCS / '_vignettes.py').exists():
        pytest.skip('docs/ absent (paquet source)')
    import runpy
    cwd = os.getcwd()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ns = runpy.run_path(str(DOCS / '_vignettes.py'), run_name='vignettes_test')
    finally:
        os.chdir(cwd)
    return ns['CATALOGUE']
