"""Analyse de texte et enquêtes : nuage de mots, fréquences, Likert, codage."""
import pandas as pd
import pytest
from helpers import ECHELLE

from plutovizu import Chart, word_counts


def test_word_counts_stopwords_and_apostrophes(avis):
    c = word_counts(avis['reponse'])
    assert c['prix'] == 3 and c['eau'] == 2 and c['engrais'] == 2
    assert 'le' not in c and 'est' not in c and "l'eau" not in c


def test_word_counts_ngrams_do_not_cross_stopwords():
    c = word_counts(["prix de l'engrais élevé, prix engrais élevé"], ngram=2)
    assert c['prix engrais'] == 1 and c['engrais élevé'] == 2


def test_word_counts_bad_language():
    with pytest.raises(ValueError):
        word_counts(['texte'], language='de')


def test_word_cloud_from_text_and_weights(avis):
    c = Chart(avis).word_cloud('reponse', shape='circle')
    assert c.word_frequencies.index[0] == 'prix'
    freq = pd.DataFrame({'mot': ['riz', 'mil'], 'n': [10, 3]})
    c2 = Chart(freq).word_cloud(words='mot', weights='n')
    assert c2.word_frequencies.to_dict() == {'riz': 10.0, 'mil': 3.0}


def test_word_cloud_needs_input(avis):
    with pytest.raises(ValueError):
        Chart(avis).word_cloud()


def test_word_frequency(avis):
    c = Chart(avis).word_frequency('reponse', top=3)
    assert c.word_frequencies.index[0] == 'prix' and len(c.ax.patches) == 3


def test_likert_centered_on_neutral(avis):
    c = Chart(avis).likert(['q1', 'q2'], order=ECHELLE)
    t = c.likert_table
    assert t.loc['q1'].sum() == pytest.approx(100)
    # chaque barre commence à -(désaccord + neutre/2)
    starts = {}
    for p in c.ax.patches:
        y = round(p.get_y() + p.get_height() / 2)
        starts[y] = min(starts.get(y, 0), p.get_x())
    expected = sorted(-(t[ECHELLE[:2]].sum(axis=1) + t['Neutre'] / 2))
    assert sorted(starts.values()) == pytest.approx(expected)


def test_likert_unknown_level_raises(avis):
    with pytest.raises(ValueError, match='order'):
        Chart(avis).likert(['q1'], order=ECHELLE[:3])


def test_code_matrix_counts():
    seg = pd.DataFrame({'entretien': ['E1', 'E1', 'E1', 'E2', 'E2'],
                        'theme': ['eau', 'eau', 'prix', 'prix', 'crédit']})
    c = Chart(seg).code_matrix('entretien', 'theme')
    assert c.code_table.loc['E1', 'eau'] == 2 and c.code_table.loc['E2', 'eau'] == 0
    assert list(c.code_table.columns)[0] in ('eau', 'prix')    # codes les plus cités d'abord
    pct = Chart(seg).code_matrix('entretien', 'theme', normalize=True).code_table
    assert pct.sum(axis=1).tolist() == pytest.approx([100, 100])
