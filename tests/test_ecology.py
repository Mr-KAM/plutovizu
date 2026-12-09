"""Écologie : GLM, ordination, diversité, accumulation."""
import numpy as np
import pandas as pd
import pytest
from helpers import SP

from plutovizu import Chart, diversity_indices, glm_fit, ordinate
from plutovizu.ecology import accumulation as accumulate
from plutovizu.ecology import lowess, rarefaction


def test_glm_fit_recovers_coefficients():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 8, 20000)
    X = np.c_[np.ones_like(x), x]
    y = (rng.random(len(x)) < 1 / (1 + np.exp(-(-3 + 0.8 * x)))).astype(float)
    assert glm_fit(X, y, 'binomial')['coefs'] == pytest.approx([-3, 0.8], abs=0.1)
    yp = rng.poisson(np.exp(0.5 + 0.3 * x))
    assert glm_fit(X, yp, 'poisson')['coefs'] == pytest.approx([0.5, 0.3], abs=0.02)
    with pytest.raises(ValueError):
        glm_fit(X, yp, 'binomial')                       # réponse non 0/1


def test_glm_curve_logistic_and_niche_optimum():
    rng = np.random.default_rng(1)
    x = rng.uniform(4, 9, 600)
    p = 1 / (1 + np.exp(-(-2 + 3.5 * (x - 6.5) - 2.0 * (x - 6.5) ** 2)))
    d = pd.DataFrame({'ph': x, 'presence': (rng.random(600) < p).astype(int)})
    c = Chart(d).glm_curve('ph', 'presence')
    assert 0 < c.glm['d2'] < 1 and len(c.glm['coefs_original']) == 2
    niche = Chart(d).glm_curve('ph', 'presence', degree=2)
    assert niche.glm['optimum'] == pytest.approx(6.5 + 3.5 / 4, abs=0.25)   # sommet de la parabole


def test_glm_curve_poisson():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 5, 300)
    d = pd.DataFrame({'cond': x, 'abondance': rng.poisson(np.exp(0.2 + 0.4 * x))})
    c = Chart(d).glm_curve('cond', 'abondance', family='poisson')
    assert c.glm['coefs_original'] == pytest.approx([0.2, 0.4], abs=0.15)


def test_lowess_and_response_optimum():
    x = np.linspace(0, 10, 200)
    y = np.exp(-(x - 6.5) ** 2 / 4)
    assert x[np.argmax(lowess(x, y, x, 0.3))] == pytest.approx(6.5, abs=0.1)
    rng = np.random.default_rng(3)
    d = pd.DataFrame({'alt': x, 'ab': 20 * y + rng.normal(0, 1, 200)})
    c = Chart(d).response_curve('alt', 'ab', n_boot=30)
    assert c.response['optimum'] == pytest.approx(6.5, abs=0.5)


def test_count_distribution_detects_zero_inflation():
    rng = np.random.default_rng(5)
    v = np.where(rng.random(500) < 0.4, 0, rng.poisson(4, 500))
    c = Chart(pd.DataFrame({'n': v})).count_distribution('n')
    st = c.count_stats
    assert st['zeros_observes'] > 3 * st['zeros_poisson'] and st['dispersion'] > 1.5
    with pytest.raises(ValueError):
        Chart(pd.DataFrame({'n': [1.5, 2]})).count_distribution('n')


def test_forest_plot_significance_and_se():
    d = pd.DataFrame({'var': ['a', 'b', 'c'], 'est': [0.8, 0.1, -0.5], 'se': [0.2, 0.2, 0.2]})
    c = Chart(d).forest_plot('var', 'est', se='se')
    assert c.forest_table['significatif'].tolist() == [True, False, True]
    assert [t.get_text() for t in c.ax.get_yticklabels()] == ['c', 'b', 'a']   # 'a' en haut
    o = pd.DataFrame({'v': ['x'], 'or': [2.0], 'lo': [1.2], 'hi': [3.1]})
    assert Chart(o).forest_plot('v', 'or', 'lo', 'hi', ref=1, log=True).ax.get_xscale() == 'log'
    with pytest.raises(ValueError):
        Chart(d).forest_plot('var', 'est')


def test_ordinate_invariants(communaute):
    from scipy.stats import chi2_contingency
    Y = communaute[SP].to_numpy(float)
    ca = ordinate(Y, method='ca')
    assert ca['eigenvalues'].sum() == pytest.approx(chi2_contingency(Y, correction=False)[0] / Y.sum())
    X = communaute[['humidite', 'ph']].to_numpy()
    rda = ordinate(Y, X, 'rda')
    Yc = Y - Y.mean(0)
    Xc = (X - X.mean(0)) / X.std(0)
    fit = Xc @ np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    assert rda['constrained'] == pytest.approx((fit ** 2).sum() / (Yc ** 2).sum())
    cca = ordinate(Y, X, 'cca')
    assert 0 < cca['constrained'] < 1 and cca['env'].shape[0] == 2
    assert abs(cca['env'][0, 0]) > 0.8               # l'humidité structure le 1er axe
    with pytest.raises(ValueError):
        ordinate(Y, method='rda')                     # rda sans variables


def test_ordination_chart(communaute):
    c = Chart(communaute).ordination(SP, env=['humidite', 'ph'], method='cca', labels='site', group='zone')
    assert c.ax.get_xlabel().startswith('CCA1 (')
    assert 'humidite' in [t.get_text() for t in c.ax.texts]
    Chart(communaute).ordination(SP, method='ca')
    Chart(communaute).ordination(SP, method='pca', scale=True)


def test_diversity_indices_known_values():
    t = diversity_indices(pd.DataFrame([[5, 5, 5, 5], [10, 0, 0, 0]]))
    assert t.loc[0, 'shannon'] == pytest.approx(np.log(4)) and t.loc[0, 'simpson'] == pytest.approx(0.75)
    assert t.loc[0, 'pielou'] == pytest.approx(1) and t.loc[1, 'shannon'] == 0 and t.loc[1, 'richesse'] == 1


def test_rarefaction_and_accumulation_endpoints():
    counts = np.array([10, 5, 3, 1, 1])
    r = rarefaction(counts, [1, counts.sum()])
    assert r == pytest.approx([1, 5])
    rng = np.random.default_rng(6)
    mean, sd, info = accumulate(rng.random((12, 20)) < .3)
    assert mean[-1] == info['s_obs'] and np.all(np.diff(mean) >= 0) and info['chao2'] >= info['s_obs']


def test_community_charts(communaute):
    Chart(communaute).rank_abundance(SP, labels='site')
    Chart(communaute).rank_abundance(SP, pooled=True)
    a = Chart(communaute).accumulation(SP)
    assert a.accumulation_stats['s_obs'] == 8
    Chart(communaute.head(4)).accumulation(SP, kind='individuals', labels='site')
    d = Chart(communaute).diversity(SP, labels='site')
    assert list(d.diversity_table.columns[:2]) == ['site', 'richesse']
    g = Chart(communaute).diversity(SP, group='zone', letters=True)
    assert set(g.tukey_letters) == {'sèche', 'humide'}
    with pytest.raises(ValueError):
        Chart(communaute).diversity(SP, index='chao')
