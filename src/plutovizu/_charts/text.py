"""Analyse qualitative : méthodes de Chart réunies dans TextMixin.

EN: Qualitative analysis — TextMixin, mixed into Chart.
"""
from typing import TYPE_CHECKING, Dict, List, Optional

import matplotlib.colors as mcolors
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


if TYPE_CHECKING:
    from ..chart import Chart


class TextMixin:
    """Analyse qualitative / Qualitative analysis."""

    def word_cloud(self, text: Optional[str] = None, words: Optional[str] = None,
                   weights: Optional[str] = None, max_words: int = 150,
                   language: Optional[str] = 'fr', stopwords: Optional[List[str]] = None,
                   min_length: int = 3, ngram: int = 1, shape: str = 'rectangle',
                   colormap: Optional[str] = None, random_state: int = 42) -> 'Chart':
        """
        EN: Word cloud (wordcloud package). Either a text column (open-ended answers,
            interviews…) whose words are counted, or a words column with its weights.
            Colors and font follow the active theme. Frequencies in self.word_frequencies.
        FR: Nuage de mots (paquet wordcloud). Soit une colonne de texte (réponses
            ouvertes, entretiens…) dont on compte les mots, soit une colonne de mots et
            leurs poids. Couleurs et police suivent le thème. Fréquences dans self.word_frequencies.

        Args / Paramètres:
            text (str, optional): EN/FR: Colonne de texte libre.
            words, weights (str, optional): EN/FR: Colonnes mot / poids (fréquences déjà calculées).
            max_words (int): EN/FR: Nombre maximal de mots affichés. Défaut 150.
            language (str): EN/FR: Mots vides ignorés : 'fr' (défaut), 'en', 'fr+en' ou None.
            stopwords (List[str], optional): EN/FR: Mots supplémentaires à ignorer.
            min_length (int): EN/FR: Longueur minimale d'un mot. Défaut 3.
            ngram (int): EN/FR: 2 = expressions de deux mots, etc.
            shape (str): 'rectangle' (défaut) ou 'circle'.
            colormap (str, optional): EN/FR: Palette continue ; défaut : couleurs du thème.

        Example / Exemple:
            chart.word_cloud('reponse', stopwords=['agriculteur'])
            chart.word_cloud(words='mot', weights='frequence', shape='circle')
        """
        from wordcloud import WordCloud
        from ..text import word_counts
        self.chart_type = 'word_cloud'
        if words and weights:
            freqs = self.data.groupby(words)[weights].sum().astype(float).to_dict()
        elif text:
            freqs = dict(word_counts(self.data[text], language=language, stopwords=stopwords,
                                     min_length=min_length, ngram=ngram))
        else:
            raise ValueError("Indiquer text= (texte libre) ou words= et weights= (fréquences)")
        if not freqs:
            raise ValueError("Aucun mot à afficher après filtrage des mots vides")
        w_in, h_in = self.fig.get_size_inches() * self.ax.get_position().size
        width, height = int(w_in * 100), int(h_in * 100)
        mask = None
        if shape == 'circle':
            side = min(width, height)
            yy, xx = np.ogrid[:side, :side]
            outside = (xx - side / 2) ** 2 + (yy - side / 2) ** 2 > (side / 2 - 2) ** 2
            mask = (outside * 255).astype(np.uint8)
            width = height = side
        elif shape != 'rectangle':
            raise ValueError("shape doit valoir 'rectangle' ou 'circle'")
        palette = [mcolors.to_hex(c) for c in self._palette()]  # PIL attend des couleurs hex
        rng = np.random.default_rng(random_state)
        color_func = None if colormap else (lambda *a, **k: palette[rng.integers(len(palette))])
        font = fm.findfont(fm.FontProperties(family=plt.rcParams['font.family']))
        cloud = WordCloud(width=width, height=height, max_words=max_words, mask=mask,
                          background_color=mcolors.to_hex(plt.rcParams['axes.facecolor']),
                          mode='RGBA',
                          colormap=colormap, color_func=color_func, font_path=font,
                          prefer_horizontal=0.9, random_state=random_state, scale=2,
                          relative_scaling=0.5).generate_from_frequencies(freqs)
        self.ax.imshow(cloud, interpolation='bilinear')
        self.ax.axis('off')
        self.word_frequencies = (pd.Series(freqs, name='frequence')
                                 .sort_values(ascending=False).head(max_words))
        return self

    def word_frequency(self, text: str, top: int = 20, ngram: int = 1,
                       language: Optional[str] = 'fr', stopwords: Optional[List[str]] = None,
                       min_length: int = 3, color: Optional[str] = None,
                       show_values: bool = True) -> 'Chart':
        """
        EN: Horizontal bars of the most frequent words (or n-word expressions) in a text
            column — the quantitative companion of the word cloud.
        FR: Barres horizontales des mots (ou expressions de n mots) les plus fréquents
            d'une colonne de texte — le complément chiffré du nuage de mots.

        Example / Exemple:
            chart.word_frequency('reponse', top=15, ngram=2)
        """
        from ..text import word_counts
        self.chart_type = 'word_frequency'
        counts = word_counts(self.data[text], language=language, stopwords=stopwords,
                             min_length=min_length, ngram=ngram).most_common(top)
        if not counts:
            raise ValueError("Aucun mot à afficher après filtrage des mots vides")
        words, values = zip(*counts[::-1])  # le plus fréquent en haut
        bars = self.ax.barh(words, values, color=color or self._palette()[0])
        if show_values:
            self.ax.bar_label(bars, padding=3, fontsize=9, color=plt.rcParams['text.color'])
        self.ax.set_xlabel('Occurrences')
        self.ax.grid(False, axis='y')
        self.word_frequencies = pd.Series(dict(counts), name='frequence')
        return self

    def likert(self, columns: List[str], order: List, labels: Optional[Dict[str, str]] = None,
               cmap: str = 'RdYlGn', sort: bool = True, show_values: bool = True,
               min_label: float = 5) -> 'Chart':
        """
        EN: Diverging stacked bars for Likert-scale survey items: one bar per question,
            centered on the neutral answer; disagreement left, agreement right (in %).
            Percentages in self.likert_table.
        FR: Barres empilées divergentes pour des questions en échelle de Likert : une
            barre par question, centrée sur la réponse neutre ; désaccord à gauche,
            accord à droite (en %). Pourcentages dans self.likert_table.

        Args / Paramètres:
            columns (List[str]): EN/FR: Une colonne par question.
            order (List): EN/FR: Modalités du plus négatif au plus positif.
            labels (dict, optional): EN/FR: Libellés des questions {colonne: texte}.
            cmap (str): EN/FR: Palette divergente (rouge → vert par défaut).
            sort (bool): EN/FR: Trie les questions par accord net. Défaut True.
            min_label (float): EN/FR: Pas d'étiquette sous ce pourcentage. Défaut 5.

        Example / Exemple:
            echelle = ['Pas du tout d’accord', 'Pas d’accord', 'Neutre', 'D’accord', 'Tout à fait d’accord']
            chart.likert(['q1', 'q2', 'q3'], order=echelle)
        """
        self.chart_type = 'likert'
        table = pd.DataFrame({c: self.data[c].value_counts(normalize=True).reindex(order)
                              for c in columns}).T.fillna(0) * 100
        unknown = set(self.data[columns].stack().dropna()) - set(order)
        if unknown:
            raise ValueError(f"Modalités absentes de order : {sorted(map(str, unknown))}")
        k = len(order)
        neg = list(order[:k // 2])
        neutral = [order[k // 2]] if k % 2 else []
        if sort:
            pos = list(order[(k + 1) // 2:])
            table = table.loc[(table[pos].sum(axis=1) - table[neg].sum(axis=1)).sort_values().index]
        colors = plt.get_cmap(cmap)(np.linspace(0.08, 0.92, k))
        left = -(table[neg].sum(axis=1) + (table[neutral[0]] / 2 if neutral else 0)).to_numpy()
        names = [(labels or {}).get(q, q) for q in table.index]
        for level, color in zip(order, colors):
            widths = table[level].to_numpy()
            bars = self.ax.barh(names, widths, left=left, color=color, label=str(level),
                                edgecolor=plt.rcParams['axes.facecolor'], linewidth=1)
            if show_values:
                lum = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
                self.ax.bar_label(bars, labels=[f'{w:.0f}' if w >= min_label else '' for w in widths],
                                  label_type='center', fontsize=8,
                                  color='#111111' if lum > 0.55 else 'white')
            left = left + widths
        self.ax.axvline(0, color=plt.rcParams['axes.labelcolor'], linewidth=1)
        lim = max(abs(self.ax.get_xlim()[0]), abs(self.ax.get_xlim()[1]))
        self.ax.set_xlim(-lim, lim)
        self.ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{abs(v):.0f} %'))
        self.ax.grid(False, axis='y')
        self.ax.legend(ncol=min(k, 5), loc='upper center', bbox_to_anchor=(0.5, -0.12),
                       frameon=False, fontsize=8)
        self.likert_table = table
        return self

    def code_matrix(self, case: str, code: str, normalize: bool = False,
                    annot: bool = True, cmap: Optional[str] = None) -> 'Chart':
        """
        EN: Code matrix for qualitative coding (cases × codes): how often each code
            (theme) appears in each case (interview, document, group). Input: one row
            per coded segment. normalize=True gives % per case. Table in self.code_table.
        FR: Matrice des codes pour le codage qualitatif (cas × codes) : nombre de fois où
            chaque code (thème) apparaît dans chaque cas (entretien, document, groupe).
            Entrée : une ligne par segment codé. normalize=True donne des % par cas.
            Tableau dans self.code_table. Cases aux coins arrondis (rounded(0) : vives).

        Example / Exemple:
            chart.code_matrix('entretien', 'theme')
        """
        self.chart_type = 'code_matrix'
        table = pd.crosstab(self.data[case], self.data[code])
        table = table[table.sum().sort_values(ascending=False).index]  # codes les plus cités d'abord
        if normalize:
            table = table.div(table.sum(axis=1), axis=0) * 100
        sns.heatmap(table, ax=self.ax, annot=annot, fmt='.0f', cmap=cmap or plt.rcParams['image.cmap'],
                    linewidths=1, linecolor=plt.rcParams['axes.facecolor'],
                    cbar_kws={'label': '% du cas' if normalize else 'Occurrences'})
        # Cellules redessinées en rectangles espacés : l'arrondi par défaut s'y applique
        mesh = self.ax.collections[0]
        mesh.update_scalarmappable()
        colors = mesh.get_facecolors().reshape(*table.shape, 4)
        mesh.set_visible(False)
        self.ax.grid(False)
        gap = 0.04
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                self.ax.add_patch(plt.Rectangle((j + gap, i + gap), 1 - 2 * gap, 1 - 2 * gap,
                                                facecolor=colors[i, j], linewidth=0, zorder=1))
        self.ax.set_xlabel(code)
        self.ax.set_ylabel(case)
        self.ax.tick_params(axis='x', rotation=30)
        for t in self.ax.get_xticklabels():
            t.set_ha('right')
        self.code_table = table
        return self
