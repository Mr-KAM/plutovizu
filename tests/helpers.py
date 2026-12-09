"""Constantes et petites fonctions partagées par les tests."""
import matplotlib
import pandas as pd
import pytest

from plutovizu import MORETHEMES

needs_mt = pytest.mark.skipif(not MORETHEMES, reason='morethemes non installé')


ECHELLE = ['Pas du tout', 'Pas d’accord', 'Neutre', 'D’accord', 'Tout à fait']


def _hex(c):
    return matplotlib.colors.to_hex(c)


MOIS = ['J', 'F', 'M', 'A', 'M2', 'J2', 'J3', 'A2', 'S', 'O', 'N', 'D']


SP = [f'sp{i}' for i in range(8)]


def _links_df():
    return pd.DataFrame([('A', 'B', 30), ('A', 'C', 20), ('B', 'D', 25), ('C', 'D', 15),
                         ('B', 'E', 5)], columns=['s', 't', 'v'])
