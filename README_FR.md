# Recherche sémantique, de l'index inversé au RAG

Reprendre un premier programme de TAL, un moteur de recherche, et lui donner l'évaluation qui lui manquait.

**Léo Mégret**  
Master Linguistique Informatique, Université Paris Cité

> **État du dépôt** — étape 3 sur 3.

---

## Pourquoi ce dépôt

En L3, mon premier programme sérieux de TAL était un moteur de recherche, avec un
index inversé, quelques variantes de prétraitement et une pondération TF-IDF. En
M2, mon dernier TP — fait en binôme, comme tous les TP de recherche
d'information de cette année-là — était un RAG complet, avec base vectorielle et
plongements de phrases.

Trois ans séparent ces deux travaux et le problème est le même : trouver
l'information pertinente dans une collection. Ce qui a changé entre les deux,
c'est la représentation.

Je reconstruis la chaîne depuis le début, en mesurant à chaque étape ce que l'on
gagne et ce que l'on perd.

---

## Les étapes

| | Étape | Modules | Tests | Note détaillée (français) |
|---|---|---|---:|---|
| **1** | Recherche lexicale : index inversé, TF-IDF, BM25 | `src/corpus.py`, `src/recherche.py` | 24 | [`index-inverse-et-bm25`](notes/index-inverse-et-bm25.md) |
| **2** | Analyse sémantique latente, la première recherche par le sens | `src/semantique.py` | 19 | [`analyse-semantique-latente`](notes/analyse-semantique-latente.md) |
| **3** | Le pipeline RAG complet | `src/rag.py` | 20 | [`pipeline-rag`](notes/pipeline-rag.md) |

**63** tests au total.

---

## Ce que chaque étape a trouvé

**1. Recherche lexicale : index inversé, TF-IDF, BM25**  
Globalement les deux moteurs font environ 78 % et semblent équivalents. En séparant les requêtes par difficulté, ils ne le sont pas : la moyenne cachait le seul cas qui comptait.

**2. Analyse sémantique latente, la première recherche par le sens**  
Sur des requêtes lexicalement disjointes, les deux moteurs obtiennent 0,333 : la SVD n'en rattrape aucune. Sur 21 documents, la co-occurrence est trop maigre pour que le sens émerge — un résultat négatif que je garde, figé par un test.

**3. Le pipeline RAG complet**  
Le découpage multiplie la précision du contexte par 5 à rappel constant. Reclasser du BM25 avec du BM25 ne change rien : un reclasseur n'aide que s'il est d'une nature différente du récupérateur.

---

## Lancer le code

```bash
python -m src.rag

python -m tests.test_recherche
python -m tests.test_semantique
python -m tests.test_rag
```

---

## Comment je travaille

**Rien à télécharger.** Le corpus est écrit dans le code. Tous mes
notebooks de master commençaient par un `wget` vers un serveur universitaire ou
un montage de Google Drive ; deux ans plus tard, la moitié ne s'exécutent plus.

**Rien n'est affirmé sans mesure.** Chaque chiffre de ce fichier correspond à
une commande qu'on peut relancer.

**Les erreurs de mes rendus sont citées, pas effacées.** Quand un résultat que
j'avais rendu était faux ou incomplet, je le dis et je donne le bon.

**Les résultats négatifs restent.** Quand une expérience montre l'inverse de ce
que j'attendais, j'écris ce que j'ai trouvé.

**Le code est commenté en français**, parce que c'est la langue dans laquelle je
l'ai pensé. La documentation existe en anglais et en français.

---

*English : [README.md](README.md)*
