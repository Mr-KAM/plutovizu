<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/plutovizu-horizontal-fond-sombre.svg">
    <img src="docs/logo/plutovizu-horizontal-fond-clair.svg" alt="plutovizu" width="420">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/plutovizu/"><img src="https://img.shields.io/pypi/v/plutovizu" alt="PyPI"></a>
  <a href="https://pypi.org/project/plutovizu/"><img src="https://img.shields.io/pypi/pyversions/plutovizu" alt="Versions de Python"></a>
  <a href="https://github.com/Mr-KAM/plutovizu/actions/workflows/tests.yml"><img src="https://github.com/Mr-KAM/plutovizu/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/Mr-KAM/plutovizu/actions/workflows/docs.yml"><img src="https://github.com/Mr-KAM/plutovizu/actions/workflows/docs.yml/badge.svg" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/pypi/l/plutovizu" alt="Licence MIT"></a>
</p>

<p align="center">
  Bibliothèque Python de visualisation de données basée sur matplotlib, avec une API chaînable pour créer des graphiques à partir de DataFrames pandas.
  <br>
  <a href="https://mr-kam.github.io/plutovizu/">Documentation</a> ·
  <a href="https://mr-kam.github.io/plutovizu/gallery.html">Galerie</a> ·
  <a href="examples/README.md">Notebooks</a>
</p>

## Installation

```bash
pip install plutovizu
```

Ou avec `uv` :

```bash
uv add plutovizu
```

**Dépendances :** matplotlib, pandas, numpy, seaborn, scipy, pyfonts, drawarrow, bumplot, pypalettes… (Python ≥ 3.10).
Plus de 2 700 palettes [pypalettes](https://github.com/y-sunflower/pypalettes) : `chart.set_colors('Hiroshige')`.
Les polices **Fira Sans** (par défaut) et **Inter** sont incluses ; un graphique mesure
16 × 10 cm par défaut (`figsize=cm(24, 12)` pour une autre taille en centimètres).

## Utilisation rapide

```python
from plutovizu import Chart
import pandas as pd

df = pd.DataFrame({'categorie': ['A', 'B', 'C'], 'ventes': [120, 85, 200]})

(Chart(df)
    .bar('categorie', 'ventes')
    .labels(xlabel='Catégorie', ylabel='Ventes')
    .grid()
    .show())
```

## Types de graphiques

| Méthode | Description |
| --- | --- |
| `line(x, y)` | Courbe (supporte plusieurs colonnes y) |
| `bar(x, y)` | Barres verticales ou horizontales |
| `scatter(x, y)` | Nuage de points |
| `histogram(column)` | Histogramme |
| `boxplot(columns)` | Boîte à moustaches |
| `pie(column)` | Camembert |
| `heatmap()` | Carte de chaleur (matrice de corrélation) |
| `area(x, y)` | Aire (empilée ou non) |
| `violin(columns)` | Violon |
| `ombrothermic(month, temp, precip)` | Diagramme ombrothermique (p=2T) |
| `regression(x, y, order)` | Régression avec équation, R² et bande de confiance |
| `mean_bar(x, y, hue, error)` | Moyennes ± SE / SD / IC 95 % (essais) |
| `interaction(x, trace, response)` | Graphique d'interaction (ANOVA à 2 facteurs) |
| `qqplot(column)` | Diagramme quantile-quantile (normalité) |
| `pca_biplot(columns, group)` | Biplot d'ACP |
| `dendrogram(labels)` | Classification hiérarchique |
| `ternary(a, b, c)` | Diagramme ternaire |
| `soil_texture(sand, silt, clay)` | Triangle des textures USDA (12 classes) |
| `clustermap(labels)` | Carte de chaleur + dendrogrammes |
| `circle_packing(values, labels, group)` | Cercles imbriqués (circlify) |
| `step`, `stem`, `band`, `timeline`, `eventplot` | Escalier, bâtons, bande, frise, événements |
| `errorbar`, `hist2d`, `bihistogram` | Barres d'erreur, histogramme 2D, histogrammes dos à dos |
| `confidence_ellipse`, `pivot_heatmap` | Ellipses de confiance, tableau croisé coloré |
| `donut`, `polar`, `radial_bar`, `progress_bar` | Anneau, polaire (rose des vents), barres radiales, progression |
| `contour`, `mesh`, `vector_field` | Courbes de niveau, grille colorée, champ de vecteurs |
| `scatter3d`, `line3d`, `surface`, `bar3d` | Graphiques 3D |
| `walter_lieth`, `climogram`, `emberger`, `ecoclimatogram` | Climatogramme, climogramme, climagramme d'Emberger, écoclimatogramme |
| `water_balance`, `degree_days` | Bilan hydrique, degrés-jours |
| `wind_rose`, `anomaly`, `climate_stripes` | Rose des vents, anomalies, bandes climatiques |
| `soil_profile`, `depth_profile`, `soil_properties` | Profil de sol, variable(s) selon la profondeur |
| `retention_curve`, `grain_size_curve`, `exchange_complex` | Pédologie : courbe pF, granulométrie, complexe d'échange |
| `infiltration_curve`, `isopleth` | Pédologie : infiltration (Philip, Horton), isoplèthes profondeur × temps |
| `map_points`, `choropleth`, `flow_map` | Map : points, zones, flux (`pip install plutovizu[map]`) |
| `density_map`, `field_map`, `route_map` | Map : densité, isolignes interpolées, itinéraires |
| `north_arrow`, `scale_bar`, `inset_map` | Éléments de carte : flèche du nord, échelle, situation |
| `glm_curve`, `response_curve`, `count_distribution`, `forest_plot` | Écologie : GLM (logistique, Poisson), réponse lissée, excès de zéros, effets |
| `ordination` | Écologie : AFC, CCA, ACP, RDA (triplot sites, espèces, variables) |
| `rank_abundance`, `accumulation`, `diversity` | Écologie : rang-abondance, accumulation / raréfaction, indices de diversité |
| `network`, `arc_diagram` | Graphes : réseau, mouvements entre lieux |
| `sankey`, `chord`, `venn`, `flowchart`, `sequence_diagram` | Diagrammes : flux, cordes, ensembles, logigrammes et organigrammes, séquences (à la Mermaid) |
| `waffle` | Gaufre : parts d'un total, ou évolution carré par carré |
| `shortest_path`, `spanning_tree`, `max_flow` | Recherche opérationnelle : plus court chemin, arbre couvrant, flot maximal |
| `critical_path`, `tsp_route` | Planification PERT / CPM, tournée du voyageur de commerce |
| `word_cloud(text)` | Nuage de mots (réponses ouvertes, entretiens) |
| `word_frequency(text, top, ngram)` | Mots ou expressions les plus cités |
| `likert(columns, order)` | Échelle de Likert (barres divergentes) |
| `code_matrix(case, code)` | Matrice des codes (codage qualitatif) |
| `seaborn(name, **kwargs)` | N'importe quel graphique seaborn (`violinplot`, `relplot`…) |
| `kde`, `ecdf`, `strip`, `swarm`, `boxen`, `pointplot`, `countplot`, `residplot` | Graphiques seaborn usuels |
| `pareto`, `control_chart`, `marimekko`, `bland_altman`, `raincloud` | Graphiques complexes : Pareto (80/20), carte de contrôle, Marimekko, Bland-Altman, nuage de pluie |
| `relplot`, `displot`, `catplot`, `lmplot`, `pairplot`, `jointplot` | Grilles seaborn (plusieurs panneaux) |

`mean_bar(..., letters=True)` ajoute les lettres du test de Tukey HSD ;
`texture_class(sable, limon, argile)` donne la classe USDA d'un sol.

Liste complète des 121 graphiques dans la [galerie](https://mr-kam.github.io/plutovizu/gallery.html) ;
chaque graphique y a sa fiche : description, cas d'usage, structure du DataFrame attendu et
paramètres, avant l'exemple.

## Figures à plusieurs panneaux

`Panels` réunit plusieurs graphiques dans une même figure, avec des lettres A, B, C… :

```python
from plutovizu import Chart, Panels, cm

fig = Panels(2, 2, figsize=cm(24, 18))                  # grille 2 × 2
Chart(climat, panel=fig[0]).ombrothermic('mois', 'temp', 'pluie')
Chart(essai, panel=fig[1]).mean_bar('variete', 'rendement', letters=True)
Chart(essai, panel=fig[2]).regression('dose', 'rendement')
Chart(sols, panel=fig[3]).soil_texture('sable', 'limon', 'argile')
fig.title('Figure 1. Station de Téné').save('figure_1.png')

fig = Panels(mosaic='AB;AC', labels='(a)')               # A sur toute la hauteur
```

Chaque panneau reçoit un `Chart` ordinaire ; sans `panel=`, rien ne change. Détails dans la
[documentation](https://mr-kam.github.io/plutovizu/panels.html).

## Faire passer un message

Cinq méthodes à chaîner après un graphique guident le regard :

```python
(Chart(df).bar('region', 'rendement')
    .highlight('Poro')                         # met en avant, grise le reste
    .reference_line('mean', of='rendement')    # « Moyenne : 3,25 »
    .message('Le Poro devance la moyenne', title='À retenir'))

Chart(df).line('annee', ['riz', 'mais']).reference_band(2, 2.5, 'Objectif').mark_extremes('both')
```

## Export interactif

`to_html()` produit une page web autonome (un seul fichier, sans connexion) : infobulles sur
les barres, points et cases, zoom à la molette, déplacement, téléchargement SVG/PNG.

```python
Chart(df).bar('region', 'rendement').title('Rendements').to_html('rendements.html')
fig.to_html('figure_1.html')                     # une figure Panels entière
```

## Graphiques animés

`animate()` fait défiler un graphique dans le temps, une image par valeur d'une colonne,
axes fixes ; enregistrement en GIF, WebP ou MP4 :

```python
Chart(df).animate('annee', lambda c: c.bar('region', 'rendement').highlight('Poro'),
                  'rendements.gif')
Chart(df).animate('mois', lambda c: c.line('mois', 'pluie'), 'pluie.mp4', cumulative=True)
```

## Thèmes

Quinze thèmes maison pour sortir du style matplotlib classique :
`pluto`, `editorial`, `paper`, `arctic`, `neon`, `blueprint`, `sunset`, `forest`,
`ocean`, `terminal`, `ink`, `pastel`, `sahel`, `accessible`, `prezi`.
`list_themes()` les liste, `DESCRIPTIONS` les décrit. Les cinq styles seaborn sont aussi
disponibles (`seaborn-darkgrid`, `seaborn-whitegrid`…), et `context='paper' | 'talk' | 'poster'`
adapte la taille du texte : `set_theme('pluto', context='talk')`.

Seize thèmes supplémentaires (`wsj`, `economist`, `ft`, `nord`, `retro`, `vscode-dark`…)
viennent du projet [morethemes](https://github.com/y-sunflower/morethemes) (MIT) :

```bash
pip install plutovizu[morethemes]
```

Le thème `editorial` est appliqué par défaut dès `import plutovizu` ;
`set_theme(None)` revient au style matplotlib d'origine.

```python
from plutovizu import Chart, set_theme, theme_context

set_theme('pluto')                     # pour toute la session
Chart(df, theme='neon')                # ce graphique seulement
with theme_context('paper'):           # seulement dans ce bloc
    Chart(df).line('x', 'y').show()
set_theme(None)                        # retour au style matplotlib
```

## API — méthodes de personnalisation

```python
chart = Chart(df, figsize=(12, 8))

# Graphique
chart.line('date', ['ventes', 'profit'], marker='o', linewidth=2)

# Apparence
chart.labels(xlabel='Date', ylabel='Montant', fontsize=12)
chart.grid(show=True, alpha=0.3, linestyle='--')
chart.set_legend(show=True, location='upper right')
chart.set_limits(xlim=(0, 100), ylim=(0, 500))
chart.rotate_labels(x_rotation=45)
chart.font(family='Times New Roman', size=12, weight='normal')
chart.subtitle('Sous le titre').caption('Source : …').background('#f6eee3')   # infographie

# Couleurs
chart.set_colors('deep')                          # palette seaborn/matplotlib
chart.create_custom_palette('ma_palette', ['#FF5733', 'blue', 'green'])
chart.generate_gradient_palette('grad', 'blue', 'red', n_colors=8)
chart.preview_palette('Set1')

# Langue des textes : 'fr', 'en', 'es', 'ar' (dictionnaire intégré)
chart.translate('en')
chart.translate('de', from_='online')   # tous les textes, toute langue : pip install translate

# Export
chart = Chart(df, figsize=(12, 8), dpi=200)   # dpi : affichage et export
chart.tight_layout()
chart.save('graphique.png')        # 400 dpi par défaut ; .pdf, .svg selon l'extension
chart.show()
fig, ax = chart.get_figure()
```

## Polices, annotations, coins arrondis

Fira Sans (défaut) et Inter sont fournies ; `load_font` (pyfonts) charge aussi n'importe
quelle police Google Fonts. Les flèches courbes viennent de drawarrow.

```python
from plutovizu import Chart, load_font

(Chart(df)
    .bar('region', 'ventes')
    .rounded(12)                                  # coins arrondis : 8 points par défaut, 0 = vifs
    .annotation('Record', xy=(2, 520), xytext=(0.5, 560), radius=-0.3)
    .arrow((0.1, 0.9), (0.3, 0.7), coords='axes')
    .title('Ventes', fontproperties=load_font('Inter', 'semibold'))
    .show())
```

```python
from plutovizu import get_fonts

# Lister toutes les polices disponibles
get_fonts()

# Filtrer
get_fonts(pattern='Arial')

# Depuis une instance Chart
chart.get_available_fonts(pattern='Times')
Chart.print_available_fonts(limit=20)
```

## Diagramme ombrothermique

```python
import pandas as pd
from plutovizu import Chart

climate = pd.DataFrame({
    'Mois': ['Jan', 'Fév', 'Mar', 'Avr', 'Mai', 'Jun',
             'Jul', 'Aoû', 'Sep', 'Oct', 'Nov', 'Déc'],
    'Température (°C)': [24.1, 26.1, 26.6, 26.5, 26.1, 25.0,
                         23.9, 23.9, 24.3, 24.8, 24.9, 23.7],
    'Précipitations (mm)': [16, 23.9, 86.7, 116.7, 92.9, 147.8,
                            143.2, 215.8, 167.1, 109.4, 30.3, 33]
})

(Chart(climate, figsize=(14, 8))
    .ombrothermic('Mois', 'Température (°C)', 'Précipitations (mm)')
    .font('Times New Roman', 13)
    .grid(alpha=0.3)
    .tight_layout()
    .show())
```

## Palettes disponibles

```python
# Afficher toutes les palettes
Chart.print_available_palettes()

# Par catégorie : 'all', 'seaborn', 'matplotlib', 'custom'
Chart.print_available_palettes(category='seaborn', limit=10)
```

## Citer plutovizu

> Kambou, A. C. (2026). *plutovizu : API chaînable autour de matplotlib pour visualiser des
> DataFrames pandas* (version 0.2.1) [Logiciel]. https://github.com/Mr-KAM/plutovizu

GitHub propose aussi cette référence en APA et BibTeX (bouton « Cite this repository »),
à partir de [`CITATION.cff`](CITATION.cff).

## Développement

```text
src/plutovizu/   code du package
tests/           tests pytest, un fichier par domaine (conftest.py : données communes)
docs/            documentation Quarto
examples/        notebooks de démonstration, un par thème (voir examples/README.md)
```

La classe `Chart` (`chart.py`) garde l'apparence, les couleurs, les polices et les
utilitaires (`save`, `show`…) ; ses graphiques sont rangés par domaine dans
`src/plutovizu/_charts/`, et `Chart` hérite de chacun :

| Fichier | Contenu |
| --- | --- |
| `base.py` | graphiques usuels (line, bar, scatter, pie, waffle, treemap…) |
| `plots.py` | types matplotlib (stem, contour, 3D, polaire, donut…) |
| `stats.py` | sciences et analyse (régression, ACP, Tukey, dendrogramme…) |
| `climate.py` | climatologie (ombrothermique, Walter-Lieth, Emberger…) |
| `soil.py` | pédologie (textures, profils, rétention, infiltration…) |
| `maps.py` | cartes et éléments de carte |
| `ecology.py` | écologie (GLM, ordination, diversité…) |
| `graphs.py` | graphes et recherche opérationnelle |
| `text.py` | analyse qualitative (nuage de mots, Likert…) |
| `complex.py` | graphiques complexes (Pareto, Marimekko, raincloud…) |
| `seaborn.py` | graphiques seaborn |
| `narrative.py` | annotations narratives (highlight, reference_line, message…) |
| `animation.py` | graphiques animés (animate) |

Un nouveau graphique s'ajoute comme méthode du fichier de son domaine, avec son test :
`tests/test_smoke.py` échoue si une méthode publique de `Chart` n'est appelée par aucun test.

```bash
uv sync            # installe le package en mode éditable + dépendances dev
uv run pytest      # lance les tests
uv build           # construit sdist + wheel dans dist/
uv run python docs/_vignettes.py   # régénère les vignettes de la galerie
quarto render docs # génère la documentation
```

### Publier une version

1. Mettre à jour `version` dans `pyproject.toml` et `__version__` dans
   `src/plutovizu/__init__.py`, `CITATION.cff` (avec la date) et `.zenodo.json`,
   compléter `CHANGELOG.md`, pousser sur `main` (CI verte).
2. Publier sur PyPI depuis sa machine (jeton d'API dans `~/.pypirc`) :

   ```bash
   git pull
   uv build                                   # dist/plutovizu-X.Y.Z.tar.gz et .whl
   uvx twine check --strict dist/plutovizu-X.Y.Z*
   uvx twine upload dist/plutovizu-X.Y.Z*
   ```

3. Pousser le tag : `git tag vX.Y.Z && git push origin vX.Y.Z`. Le workflow
   `publish.yml` refait les tests et crée la release GitHub avec les notes du CHANGELOG
   (il publie aussi sur PyPI si la publication de confiance est configurée : voir l'en-tête
   du workflow).
