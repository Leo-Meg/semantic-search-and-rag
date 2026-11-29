# Le pipeline RAG complet

> Étape 3 sur 3 du dépôt.

> **Où j'en suis.** J'ai un récupérateur lexical (étape 1) et un récupérateur
> sémantique (étape 2). Cette étape assemble le pipeline entier, découpage,
> récupération, reclassement, invite, génération, et **mesure** ce que mon TP
> de M2 affirmait sans le vérifier.

---

## Nouveautés par rapport à l'étape 2

| Fichier | Ce que j'ajoute |
|---|---|
| `src/rag.py` | Découpage en passages (avec recouvrement et découpage structurel), `ReclasseurBM25`, gabarit d'invite, interface `Generateur` avec deux implémentations, `PipelineRAG` complet, et **l'évaluation du contexte** (rappel, précision, position, jetons). |
| `tests/test_rag.py` | 20 tests, dont la vérification que le rappel du contexte est bien un plafond absolu. |

## Origine universitaire, et une affirmation à vérifier

**TP final de M2, *« Small RAG »*** (Florent Storme), réalisé en binôme, un RAG répondant à des questions sur les règles de Warhammer 40 000,
adossé à un Llama 3.2 1B quantifié. Le TP nous faisait ajouter un **reclasseur
BM25** sur les métadonnées après la récupération dense, et notre conclusion
était nette.

> *« The results are really better with reranker. We don't have anymore
> NO ANSWER GENERATE and the answers are more relevant. It's an evident
> demonstration that rerankers are fundamental into a RAG system. »*

C'était juste. Mais nous n'avions **rien mesuré.** Ni avant/après chiffré, ni
analyse de *pourquoi*. Ce module comble ce vide, et découvre au passage que
notre raison n'était pas la bonne.

## Lancer le code

```bash
python -m src.rag
```

```bash
python -m tests.test_rag
```

---

## Ce qui tourne, et ce qui ne tourne pas

**Tout le pipeline de récupération est réel et mesuré.** Découpage, index,
récupération, reclassement, invite, comptage de jetons, métriques.

**La génération, non.** Faire tourner un LLM demanderait des gigaoctets de
poids, je refuse de mettre dans ce dépôt du code qui ne s'exécute pas. J'ai
donc défini une **interface** `Generateur` avec deux implémentations.

- `GenerateurExtractif`, déterministe, sans modèle, tourne partout. Il extrait
  la phrase du contexte la plus proche de la question.
- `GenerateurLLM`, le code que j'utiliserais réellement (`transformers`,
  Llama 3.2), qui **échoue proprement** si la bibliothèque est absente plutôt
  que de faire semblant.

Ce choix a un avantage que je n'avais pas prévu, le générateur extractif
**ne peut pas halluciner**. Si sa réponse est fausse, c'est que le contexte
était mauvais. Il isole donc parfaitement la qualité de la récupération.

---

## Résultat n°1, le découpage

Je regroupe mes 20 documents en **5 longs articles multi-sujets**, la situation
normale d'un RAG (documentation, rapports, livres de règles).

| découpage | unités | rappel | précision | jetons |
|---|---:|---:|---:|---:|
| **aucun (article entier)** | 5 | 0,778 | **0,100** | **301** |
| 60 mots, recouvr. 0 | 20 | 0,778 | 0,352 | 88 |
| 30 mots, recouvr. 0 | 27 | 0,778 | 0,398 | 68 |
| 30 mots, recouvr. 10 | 27 | 0,778 | 0,398 | 78 |
| **15 mots, recouvr. 5** | 58 | 0,778 | **0,519** | **46** |

**Le rappel ne bouge pas. La précision est multipliée par 5. Le contexte est
divisé par 6.**

Autrement dit, le même contenu utile, dans six fois moins de jetons. C'est
exactement ce qu'on cherche, et c'est le paramètre auquel nous n'avions pas
touché en TP (nos chunks venaient d'un JSON pré-découpé).

### Une note sur le découpage structurel

Je découpe **section par section**, jamais à cheval sur deux sujets. C'est du
découpage *structurel*, on suit la structure du document plutôt que de couper
tous les N mots aveuglément.

C'est ce que faisait le TP de M2 sans que je le remarque, les chunks du livre
de règles portaient des métadonnées `Header 1`, `Header 2`, `Header 3`. Le
découpage avait suivi la hiérarchie, et c'est **précisément** ce qui rendait le
reclassement BM25 sur les en-têtes possible.

---

## Résultat n°2, ce que fait vraiment un reclasseur

| récupérateur | reclasseur | rappel | précision | position | jetons |
|---|---|---:|---:|---:|---:|
| BM25 | aucun | 0,778 | 0,398 | 1,07 | 78 |
| BM25 | **BM25** | 0,778 | **0,398** | **1,07** | 78 |
| LSA | aucun | 0,778 | 0,370 | 1,07 | 81 |
| LSA | BM25 | 0,778 | **0,315** | 1,07 | 85 |
| hybride | aucun | 0,778 | 0,333 | **1,14** | 84 |
| hybride | BM25 | 0,778 | 0,315 | **1,07** | 85 |

**Trois choses, dont une que je n'attendais pas.**

**1. Le reclasseur n'améliore jamais le rappel.** Identique dans les six lignes.
C'est structurel, il ne peut pas trouver ce que le récupérateur n'a pas ramené.

**2. Il améliore la position** du bon passage (hybride. 1,14 → 1,07). C'est ce
qui compte le plus, les LLM exploitent bien mieux le **début** de leur contexte
que le milieu (« lost in the middle », Liu et al., 2023).

**3. Le résultat que je n'attendais pas, reclasser du BM25 avec du BM25 ne
change rien.** Les deux lignes BM25 sont strictement identiques. Et reclasser du
LSA avec du BM25 fait même **baisser** la précision (0,370 → 0,315).

C'est évident après coup. **un reclasseur n'apporte quelque chose que s'il est
d'une nature différente du récupérateur.** Sinon il reproduit le même
classement, ou il défait un tri qui était meilleur que le sien.

C'est exactement pour cela que les vrais systèmes utilisent un **encodeur
croisé**, il encode la requête et le passage **ensemble**, ce qu'aucun
récupérateur ne peut faire (il doit pré-calculer ses index). *La différence de
nature est le point, pas la puissance brute.*

Et cela valide rétrospectivement notre TP, nous reclassions du **dense**
(Chroma + MiniLM) avec du **BM25 sur les métadonnées**, deux natures bien
distinctes, donc un vrai gain. Nous avions raison, pour une raison que nous
n'avions pas identifiée.

---

## Résultat n°3, le risque central du RAG

```
question : « quelle est la recette du cassoulet toulousain »
sujets récupérés : ['d02', 'd09']
réponse  : « …à chaque position d'aller chercher directement l'information
             dont elle a besoin, quelle que soit la distance. »
```

**Le système récupère toujours quelque chose.** Il n'y a pas de « rien ». Et un
LLM confronté à un contexte hors sujet a une forte tendance à répondre quand
même, c'est exactement le problème que nous avions en TP.

Deux garde-fous, tous deux dans ce module.

1. la consigne explicite dans le gabarit d'invite, *« si le contexte ne
   contient pas la réponse, dis-le »*,
2. un **seuil** sur le score de récupération, pour ne rien envoyer plutôt que
   d'envoyer du bruit.

> Un RAG qui répond « je ne sais pas » est infiniment plus utile qu'un RAG qui
> invente.

---

## Le choix méthodologique que je retiens

**J'évalue le contexte, pas la réponse.**

Trois métriques.

- **rappel du contexte.** Le passage pertinent est-il dans l'invite ? C'est le
  **plafond absolu** du système. Si la réponse n'y est pas, aucun modèle, si
  gros soit-il, ne pourra répondre correctement.
- **précision du contexte.** Quelle part de ce qu'on envoie est pertinente ?
  Le bruit coûte des jetons et distrait le modèle.
- **position.** À quel rang arrive le bon passage ?

Cette approche a un avantage décisif, elle est **indépendante du générateur**.
On peut optimiser tout le pipeline de récupération sans jamais appeler un LLM,
donc sans coût, sans latence et sans variance d'échantillonnage.

Dans un RAG, le maillon faible est presque toujours la récupération.

---

## Ce que ce projet m'a appris, au total

| version | question | réponse mesurée |
|---|---|---|
| **1** | jusqu'où va le lexical ? | parfait sur les requêtes qui partagent des mots, **0,333** sinon |
| **2** | LSA règle-t-elle le problème ? | en partie (0,333 → 0,500), mais sa projection de requête reste lexicale, **2 requêtes sur 6 n'ont aucun terme connu** |
| **3** | qu'apporte le pipeline complet ? | le découpage **×5** la précision à rappel constant, le reclasseur n'aide que s'il est de **nature différente** |

La conclusion générale que je retiens. **dans un RAG, tout se joue avant le
LLM.** Le modèle de génération est le composant le moins déterminant de la
chaîne, et c'est le seul dont on parle.

---

## Ce que ce dépôt ne fait pas

- **Pas de vrais plongements de phrases** (SBERT), ils demandent des poids
  pré-entraînés. C'est la limite identifiée à l'étape 2, et l'interface est
  prête pour les brancher.
- **Pas de vraie génération.** Interface `Generateur` + adaptateur documenté.
- **Pas d'encodeur croisé** comme reclasseur, c'est pourtant la conclusion
  logique de mon propre résultat n°2, et le prolongement que j'aimerais mener.
- **Pas de base vectorielle** (Chroma, FAISS), sur 58 passages, une boucle
  Python suffit et reste lisible.
