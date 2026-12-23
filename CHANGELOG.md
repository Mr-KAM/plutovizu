# Journal des versions

Toutes les évolutions notables de plutovizu. Format inspiré de
[Keep a Changelog](https://keepachangelog.com/fr/1.1.0/) ; versions selon
[SemVer](https://semver.org/lang/fr/).

## [0.2.1] — 2026-12-23

Version sans changement de code ni d'API : elle prépare l'archivage sur Zenodo.

### Ajouté

- Métadonnées de citation (`CITATION.cff`) et d'archivage (`.zenodo.json`).
- Auteur indiqué dans les métadonnées du paquet ; section « Citer plutovizu » du README.

## [0.2.0] — 2026-12-09

Version compatible avec la 0.1.0 : le code écrit pour la 0.1.0 fonctionne sans changement.

### Ajouté

- **Figures à plusieurs panneaux** : `Panels(nrows, ncols)` ou `Panels(mosaic='AB;AC')`,
  lettres A, B, C… (`labels='(a)'`…), `title()`, `caption()`, `save()`, `show()` ;
  `Chart(df, panel=fig[0])` dessine dans un panneau.
- **Annotations narratives** : `highlight()` (met en avant, grise le reste),
  `reference_line()` (valeur, moyenne ou médiane commentée), `reference_band()`
  (zone de référence), `mark_extremes()` (maximum, minimum), `message()` (encadré
  « à retenir »).
- **Export HTML interactif** : `Chart.to_html()` et `Panels.to_html()` — page autonome,
  infobulles sur les données, zoom, déplacement, téléchargement SVG/PNG.
- **Graphiques animés** : `Chart.animate(frame, draw, fichier)` en GIF, WebP ou MP4,
  axes fixes, mode cumulatif.
- Documentation : pages « Figures à plusieurs panneaux », « Faire passer un message »,
  « Export interactif », « Graphiques animés ».

### Modifié

- **Python 3.10 et plus** (au lieu de 3.12) ; versions minimales assouplies et testées :
  numpy 1.26, pandas 2.1, matplotlib 3.10, scipy 1.11.
- `build` et `twine` ne sont plus installés avec plutovizu (outils de développement).
- Le code de `Chart` est réparti par domaine dans `plutovizu/_charts/` ; l'API ne change pas
  et les anciens imports depuis `plutovizu.chart` fonctionnent toujours.

### Corrigé

- Une légende plus large que la figure écrasait le graphique à moins de 1 % de sa largeur
  (`radial_bar`, `likert`, `critical_path`, `exchange_complex` à petite taille).
- `print_available_fonts()` : erreur de syntaxe sous Python < 3.12.

### Interne

- Intégration continue GitHub Actions : tests sur Python 3.10 à 3.13 et aux versions
  minimales, construction du paquet, documentation publiée automatiquement.
- Tests réorganisés par domaine (350 tests) ; un test échoue si une méthode publique de
  `Chart` n'est pas testée.

## [0.1.0] — 2026-11-20

Première version publiée sur PyPI.

[0.2.1]: https://github.com/Mr-KAM/plutovizu/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Mr-KAM/plutovizu/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Mr-KAM/plutovizu/releases/tag/v0.1.0
