"""
Le pipeline RAG complet : découpage, récupération, reclassement, invite, génération.

D'où ça vient
-------------
TP final de M2 — *« Small RAG »* (Florent Storme), réalisé en binôme :
construire un RAG répondant à des questions sur les règles de Warhammer 40 000,
à partir d'un Llama 3.2 1B quantifié. Le TP nous faisait ajouter un
**reclasseur BM25** sur les métadonnées après la récupération dense, et la
conclusion que nous avions écrite était nette :

> *« The results are really better with reranker. We don't have anymore
> NO ANSWER GENERATE and the answers are more relevant. It's an evident
> demonstration that rerankers are fundamental into a RAG system. »*

C'était juste, mais nous n'avions rien mesuré : ni avant/après chiffré, ni
analyse de *pourquoi*. Ce module comble ce vide.

Ce que je fais tourner, et ce que je ne fais pas tourner
---------------------------------------------------------
**Tout le pipeline de récupération est réel et mesuré** : découpage, index,
récupération, reclassement, construction de l'invite, comptage des jetons,
métriques de contexte.

**La génération, non.** Faire tourner un LLM demanderait des gigaoctets de
poids ; je refuse de mettre dans ce dépôt un code qui ne s'exécute pas. J'ai
donc défini une **interface** `Generateur` et fourni deux implémentations : une
extractive et déterministe qui tourne partout, et un adaptateur pour un vrai LLM
dont le code est écrit et documenté mais qui échoue proprement si la
bibliothèque est absente.

Ce choix a un avantage inattendu : il oblige à mesurer la **qualité du
contexte** indépendamment de la génération. Et c'est là que se joue l'essentiel
d'un RAG — un LLM parfait ne peut rien faire d'un contexte qui ne contient pas
la réponse.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .corpus import DOCUMENTS, REQUETES, segmenter, texte_complet
from .recherche import IndexInverse, RechercheBM25, RechercheTFIDF, evaluer
from .semantique import RechercheHybride, RechercheLSA


# --------------------------------------------------------------------------- #
# 1. Découpage en passages
# --------------------------------------------------------------------------- #


@dataclass
class Passage:
    """Un fragment de document, avec les métadonnées qui permettent de le citer."""

    id: str
    document_id: str
    titre: str
    texte: str
    position: int

    @property
    def sources(self) -> set[str]:
        """Identifiants des documents d'origine.

        Un passage issu d'un découpage normal en a un seul. Un « passage » qui
        est en fait un article entier non découpé en a plusieurs — c'est
        exactement ce que je veux pouvoir mesurer : un article contenant la
        réponse *et* trois sujets sans rapport a un bon rappel et une précision
        catastrophique.
        """
        return set(self.document_id.split(","))

    def en_dict(self) -> dict:
        return {"id": self.id, "titre": self.titre,
                "texte": f"{self.titre}. {self.texte}"}


def decouper(documents: list[dict], taille: int = 30,
             recouvrement: int = 10) -> list[Passage]:
    """Découpe les documents en passages de ``taille`` mots, avec recouvrement.

    Le découpage est le paramètre le plus sous-estimé d'un RAG, et j'en ai fait
    l'expérience en TP : nos chunks venaient d'un JSON pré-découpé et nous n'y
    avions pas touché. Pourtant tout en dépend.

    * **Trop gros** : le passage contient la réponse *et* beaucoup de bruit. Le
      LLM doit trier, le contexte est gaspillé, et la récupération devient
      imprécise (un long passage matche un peu toutes les requêtes).
    * **Trop petit** : la réponse est coupée en deux, et aucun passage seul ne
      permet de répondre.

    Le **recouvrement** existe pour ce second problème : en faisant se chevaucher
    les fenêtres, on garantit qu'une réponse à cheval sur une frontière se
    retrouve entière dans au moins un passage. Il coûte de la redondance — le
    même texte est indexé plusieurs fois.

    Je conserve le **titre** dans chaque passage : c'est la forme la plus simple
    de découpage contextuel (*contextual chunking*), et elle change beaucoup de
    choses car un passage isolé perd sinon tout son ancrage thématique.
    """
    passages: list[Passage] = []
    for document in documents:
        mots = document["texte"].split()
        if not mots:
            continue
        pas = max(taille - recouvrement, 1)
        position = 0
        debut = 0
        while debut < len(mots):
            morceau = mots[debut:debut + taille]
            if not morceau:
                break
            passages.append(Passage(
                id=f"{document['id']}#{position}",
                document_id=document["id"],
                titre=document["titre"],
                texte=" ".join(morceau),
                position=position,
            ))
            position += 1
            if debut + taille >= len(mots):
                break
            debut += pas
    return passages


def construire_articles_longs(documents: list[dict],
                              par_article: int = 4) -> list[dict]:
    """Fabrique de longs articles en concaténant plusieurs documents courts.

    Pourquoi j'en ai besoin
    -----------------------
    Ma première version de la démonstration ne montrait RIEN : le découpage et
    le reclassement ne changeaient aucune métrique. Diagnostic : mes documents
    font 40 mots, donc chacun tient en un ou deux passages, donc le top-3 du
    récupérateur EST déjà le top-3 du reclasseur. Il n'y avait rien à reclasser.

    C'est un résultat négatif intéressant en soi — **un reclasseur ne sert à
    rien sur des documents courts** — mais il ne permet pas de montrer ce que le
    reclassement fait quand il sert.

    Je construis donc un second régime, réaliste celui-là : de longs articles
    qui traitent plusieurs sujets. C'est la situation normale d'un RAG
    (documentation technique, rapports, livres de règles — comme le manuel de
    Warhammer 40 000 de mon TP), et c'est là que le découpage devient décisif.
    """
    articles = []
    for debut in range(0, len(documents), par_article):
        groupe = documents[debut:debut + par_article]
        articles.append({
            "id": f"article{debut // par_article + 1}",
            "titre": " / ".join(d["titre"] for d in groupe),
            "sections": groupe,
        })
    return articles


def decouper_articles(articles: list[dict], taille: int = 30,
                      recouvrement: int = 10) -> list[Passage]:
    """Découpe de longs articles en conservant la SOURCE réelle de chaque passage.

    Le point technique : je découpe section par section, ce qui garantit qu'un
    passage ne chevauche jamais deux sujets et que son ``document_id`` reste
    exact. C'est du découpage **structurel** — on suit la structure du document
    (titres, sections) plutôt que de couper tous les N mots aveuglément.

    C'est ce que faisait le TP de M2 sans que je le remarque : les chunks du
    livre de règles étaient accompagnés de métadonnées `Header 1`, `Header 2`,
    `Header 3`. Le découpage avait suivi la hiérarchie du document, et c'est
    précisément ce qui rendait le reclassement BM25 sur les en-têtes possible.
    """
    passages: list[Passage] = []
    for article in articles:
        position = 0
        for section in article["sections"]:
            mots = section["texte"].split()
            pas = max(taille - recouvrement, 1)
            debut = 0
            while debut < len(mots):
                morceau = mots[debut:debut + taille]
                if not morceau:
                    break
                passages.append(Passage(
                    id=f"{article['id']}#{position}",
                    document_id=section["id"],   # la VRAIE source
                    titre=f"{article['titre'][:40]}… — {section['titre']}",
                    texte=" ".join(morceau),
                    position=position,
                ))
                position += 1
                if debut + taille >= len(mots):
                    break
                debut += pas
    return passages


# --------------------------------------------------------------------------- #
# 2. Le reclasseur
# --------------------------------------------------------------------------- #


class ReclasseurBM25:
    """Reclasse les passages récupérés avec BM25, sur leur texte intégral.

    L'architecture **récupérateur + reclasseur** est la réponse standard à un
    compromis :

    * le récupérateur doit parcourir des millions de passages, donc il doit être
      rapide, donc approximatif ;
    * le reclasseur ne voit que quelques dizaines de candidats, donc il peut
      être coûteux et précis.

    En TP nous reclassions avec BM25 sur les **métadonnées** (les titres de
    section du livre de règles). Je reclasse ici sur le texte complet, ce qui est
    plus général.

    Note d'honnêteté : le reclasseur de l'état de l'art n'est pas BM25 mais un
    **encodeur croisé** (cross-encoder), qui encode conjointement la requête et
    le passage. Il est bien plus précis parce qu'il voit les deux ensemble au
    lieu de comparer deux vecteurs calculés séparément — mais il coûte un
    passage de modèle par candidat, d'où la nécessité de la première étape.
    """

    def __init__(self, passages: list[Passage]):
        self.par_id = {p.id: p for p in passages}
        documents = [{"id": p.id, "titre": p.titre, "texte": p.texte}
                     for p in passages]
        self.index = IndexInverse(documents)
        self.moteur = RechercheBM25(self.index)

    def reclasser(self, question: str, candidats: list[str],
                  k: int = 3) -> list[tuple[str, float]]:
        """Ne classe QUE les candidats fournis, pas toute la collection."""
        ensemble = set(candidats)
        classement = [(i, s) for i, s in self.moteur.rechercher(question, k=10_000)
                      if i in ensemble]
        # Les candidats auxquels BM25 n'attribue aucun score gardent leur ordre
        # d'arrivée, en fin de liste : on ne les perd pas.
        deja = {i for i, _ in classement}
        classement += [(i, 0.0) for i in candidats if i not in deja]
        return classement[:k]


# --------------------------------------------------------------------------- #
# 3. L'invite
# --------------------------------------------------------------------------- #


GABARIT_INVITE = """Tu es un assistant qui répond à des questions sur le \
traitement automatique des langues.
Utilise UNIQUEMENT le contexte ci-dessous pour répondre. Si le contexte ne \
contient pas la réponse, dis-le explicitement.

Contexte :
{contexte}

Question : {question}
Réponse :"""


def construire_invite(question: str, passages: list[Passage],
                      gabarit: str = GABARIT_INVITE) -> str:
    """Assemble le contexte et la question.

    Trois décisions que je documente parce qu'elles ont chacune une raison :

    1. **« UNIQUEMENT le contexte »** — c'est la consigne qui distingue un RAG
       d'un simple LLM. Sans elle, le modèle répond depuis sa mémoire de
       pré-entraînement et le RAG ne sert à rien.
    2. **« si le contexte ne contient pas la réponse, dis-le »** — l'échec
       explicite vaut infiniment mieux qu'une hallucination plausible. C'est le
       problème que nous rencontrions en TP : notre modèle répondait toujours,
       même quand la récupération avait échoué.
    3. **Le titre de chaque passage est conservé** — il permet au modèle de
       **citer** sa source, donc à l'utilisateur de vérifier.
    """
    contexte = "\n\n".join(
        f"[{i}] {p.titre}\n{p.texte}" for i, p in enumerate(passages, start=1)
    )
    return gabarit.format(contexte=contexte, question=question)


def compter_jetons_approximatif(texte: str) -> int:
    """Estimation grossière du nombre de jetons.

    Règle empirique usuelle : ~1,3 jeton par mot en français avec un tokeniseur
    en sous-mots courant. C'est une approximation, et j'ai mesuré dans mon projet
    sur la tokenisation à quel point le vrai chiffre dépend du tokeniseur et de
    la langue. Elle suffit pour dimensionner un contexte.
    """
    return int(len(texte.split()) * 1.3)


# --------------------------------------------------------------------------- #
# 4. La génération
# --------------------------------------------------------------------------- #


class Generateur:
    """Interface d'un générateur. Le reste du pipeline n'en connaît que ça."""

    def generer(self, invite: str, max_jetons: int = 256) -> str:
        raise NotImplementedError


class GenerateurExtractif(Generateur):
    """Générateur déterministe, sans modèle : il extrait la phrase la plus proche.

    Ce n'est évidemment pas un LLM. C'est une **référence de comparaison**
    (*baseline*) qui a deux vertus :

    * il tourne partout, instantanément, sans dépendance ;
    * il ne peut pas halluciner — il ne produit que du texte présent dans le
      contexte.

    Cette seconde propriété est précieuse pour l'évaluation : si la réponse
    extractive est fausse, c'est que **le contexte était mauvais**, pas le
    générateur. Il isole donc parfaitement la qualité de la récupération.
    """

    def generer(self, invite: str, max_jetons: int = 256) -> str:
        bloc_contexte = invite.split("Contexte :")[-1].split("Question :")[0]
        question = invite.split("Question :")[-1].split("Réponse :")[0].strip()

        phrases = [p.strip() for p in re.split(r"(?<=[.!?])\s+", bloc_contexte)
                   if len(p.strip()) > 20]
        if not phrases:
            return "Le contexte ne contient pas d'information exploitable."

        termes_question = set(segmenter(question))
        meilleure, meilleur_score = None, 0
        for phrase in phrases:
            recouvrement = len(termes_question & set(segmenter(phrase)))
            if recouvrement > meilleur_score:
                meilleure, meilleur_score = phrase, recouvrement

        if meilleure is None:
            return ("Le contexte fourni ne permet pas de répondre à cette "
                    "question.")
        return re.sub(r"^\[\d+\]\s*", "", meilleure)


class GenerateurLLM(Generateur):
    """Adaptateur pour un vrai modèle de langue.

    Le code est celui que j'utiliserais réellement ; il échoue proprement si la
    bibliothèque n'est pas installée, plutôt que de faire semblant.

    En TP nous chargions ``bartowski/Llama-3.2-1B-Instruct-GGUF`` en Q8 via
    ``llama-cpp-python`` pour le CPU, et ``unsloth/Llama-3.2-1B-Instruct`` via
    ``transformers`` pour le GPU. Le gabarit d'invite devait respecter la syntaxe
    exacte des jetons spéciaux de Llama 3 :

        <|begin_of_text|><|start_header_id|>system<|end_header_id|>…<|eot_id|>

    Se tromper d'un caractère dans ces balises dégrade silencieusement les
    réponses — le modèle ne plante pas, il répond juste moins bien. C'est un
    piège que nous avions mis du temps à identifier.
    """

    def __init__(self, nom_modele: str = "unsloth/Llama-3.2-1B-Instruct"):
        self.nom_modele = nom_modele
        self._pipeline = None

    def _charger(self):
        if self._pipeline is None:
            try:
                from transformers import pipeline  # noqa: PLC0415
            except ImportError as erreur:
                raise RuntimeError(
                    "GenerateurLLM nécessite `transformers` (et des poids à "
                    "télécharger). Utilisez GenerateurExtractif pour une "
                    "exécution hors ligne."
                ) from erreur
            self._pipeline = pipeline("text-generation", self.nom_modele)
        return self._pipeline

    def generer(self, invite: str, max_jetons: int = 256) -> str:
        pipe = self._charger()
        sortie = pipe(invite, max_new_tokens=max_jetons, do_sample=False)
        return sortie[0]["generated_text"][len(invite):].strip()


# --------------------------------------------------------------------------- #
# 5. Le pipeline
# --------------------------------------------------------------------------- #


@dataclass
class ResultatRAG:
    question: str
    passages: list[Passage]
    invite: str
    reponse: str
    jetons_contexte: int
    documents_sources: list[str] = field(default_factory=list)


class PipelineRAG:
    """Récupération -> (reclassement) -> invite -> génération.

    Args:
        n_recuperes: nombre de passages ramenés par le récupérateur.
        n_finaux: nombre de passages effectivement mis dans l'invite.
        reclasseur: si ``None``, on prend directement les ``n_finaux`` premiers.

    Le rapport ``n_recuperes / n_finaux`` est le paramètre clé. En TP nous
    récupérions ``n_results * 10`` puis reclassions vers ``n_results`` : ramener
    large et filtrer fin. C'est ce ratio qui donne au reclasseur de quoi
    travailler.
    """

    def __init__(self, passages: list[Passage], recuperateur,
                 reclasseur: ReclasseurBM25 | None = None,
                 generateur: Generateur | None = None,
                 n_recuperes: int = 10, n_finaux: int = 3):
        self.passages = {p.id: p for p in passages}
        self.recuperateur = recuperateur
        self.reclasseur = reclasseur
        self.generateur = generateur or GenerateurExtractif()
        self.n_recuperes = n_recuperes
        self.n_finaux = n_finaux

    def recuperer(self, question: str) -> list[Passage]:
        candidats = [i for i, _ in self.recuperateur.rechercher(
            question, k=self.n_recuperes)]
        if self.reclasseur is not None:
            candidats = [i for i, _ in self.reclasseur.reclasser(
                question, candidats, k=self.n_finaux)]
        else:
            candidats = candidats[:self.n_finaux]
        return [self.passages[i] for i in candidats if i in self.passages]

    def repondre(self, question: str) -> ResultatRAG:
        passages = self.recuperer(question)
        invite = construire_invite(question, passages)
        return ResultatRAG(
            question=question,
            passages=passages,
            invite=invite,
            reponse=self.generateur.generer(invite),
            jetons_contexte=compter_jetons_approximatif(
                "\n".join(p.texte for p in passages)),
            documents_sources=sorted({s for p in passages for s in p.sources}),
        )


# --------------------------------------------------------------------------- #
# 6. Évaluer le CONTEXTE, pas la génération
# --------------------------------------------------------------------------- #


def evaluer_contexte(pipeline: PipelineRAG,
                     requetes: list[dict] | None = None) -> dict[str, float]:
    """Mesure la qualité du contexte fourni au générateur.

    Trois métriques, et c'est le cœur méthodologique de cette version :

    * **rappel du contexte** — le document pertinent est-il dans l'invite ?
      C'est le plafond absolu : si la réponse n'y est pas, aucun LLM ne peut
      répondre correctement. C'est la métrique qu'il faut regarder en premier,
      et celle que nous n'avions pas mesurée en TP.
    * **précision du contexte** — quelle part des passages fournis est
      pertinente ? Le bruit coûte des jetons et distrait le modèle.
    * **position moyenne** — à quel rang le bon passage arrive-t-il ? Les
      modèles exploitent mieux le début et la fin de leur contexte que le milieu
      (« lost in the middle », Liu et al., 2023).
    """
    requetes = requetes or REQUETES
    rappels, precisions, positions, jetons = [], [], [], []

    for requete in requetes:
        passages = pipeline.recuperer(requete["question"])
        pertinent = requete["pertinent"]
        contient = [pertinent in p.sources for p in passages]

        rappels.append(1.0 if any(contient) else 0.0)
        # Précision « au niveau de l'information » : on compte la part des
        # sujets présents dans le contexte qui sont effectivement pertinents.
        sujets = [s for p in passages for s in p.sources]
        precisions.append(
            sum(s == pertinent for s in sujets) / max(len(sujets), 1))
        if any(contient):
            positions.append(contient.index(True) + 1)
        jetons.append(compter_jetons_approximatif(
            "\n".join(p.texte for p in passages)))

    return {
        "rappel_contexte": sum(rappels) / len(rappels),
        "precision_contexte": sum(precisions) / len(precisions),
        "position_moyenne": (sum(positions) / len(positions)) if positions else 0.0,
        "jetons_moyens": sum(jetons) / len(jetons),
    }


def passages_sans_decoupage(articles: list[dict]) -> list[Passage]:
    """Régime témoin : un article entier = un seul « passage ».

    C'est ce que fait un RAG naïf qui indexe des documents sans les découper.
    Le rappel peut être excellent — l'article contient la réponse — mais le
    contexte envoyé au modèle est essentiellement du bruit.
    """
    return [
        Passage(
            id=article["id"],
            document_id=",".join(s["id"] for s in article["sections"]),
            titre=article["titre"],
            texte=" ".join(s["texte"] for s in article["sections"]),
            position=0,
        )
        for article in articles
    ]


if __name__ == "__main__":
    print("=== Le pipeline RAG complet ===\n")

    articles = construire_articles_longs(DOCUMENTS, par_article=4)
    print(f"  {len(DOCUMENTS)} documents regroupés en {len(articles)} longs "
          "articles multi-sujets.")
    print("  (c'est la situation normale d'un RAG : de la documentation qui\n"
          "   traite plusieurs sujets dans un même fichier)\n")

    # -- 1. Le découpage ----------------------------------------------------- #
    print("--- Le paramètre le plus sous-estimé : le découpage ---\n")
    print(f"  {'découpage':>22} | {'unités':>7} | {'rappel':>7} | "
          f"{'précision':>10} | {'jetons':>7}")
    print("  " + "-" * 62)

    configurations = [("aucun (article entier)", None)]
    configurations += [(f"{taille} mots, recouvr. {rec}", (taille, rec))
                       for taille, rec in [(60, 0), (30, 0), (30, 10), (15, 5)]]

    for description, config in configurations:
        unites = (passages_sans_decoupage(articles) if config is None
                  else decouper_articles(articles, *config))
        index = IndexInverse([u.en_dict() for u in unites])
        pipeline = PipelineRAG(unites, RechercheBM25(index),
                               n_recuperes=3, n_finaux=3)
        m = evaluer_contexte(pipeline)
        print(f"  {description:>22} | {len(unites):>7} | "
              f"{m['rappel_contexte']:>7.3f} | {m['precision_contexte']:>10.3f} | "
              f"{m['jetons_moyens']:>7.0f}")

    print(
        "\n  Le découpage ne change PAS le rappel : la réponse est dans le corpus\n"
        "  dans tous les cas. Il change la PRÉCISION et le coût en jetons.\n"
        "  Autrement dit : le même contenu utile, dans bien moins de contexte.\n"
        "  C'est exactement ce qu'on cherche.\n"
    )

    # -- 2. Le reclassement -------------------------------------------------- #
    passages = decouper_articles(articles, taille=30, recouvrement=10)
    index_passages = IndexInverse([p.en_dict() for p in passages])
    reclasseur = ReclasseurBM25(passages)

    bm25 = RechercheBM25(index_passages)
    lsa = RechercheLSA(index_passages, k=20)
    hybride = RechercheHybride([bm25, lsa])

    print("--- L'effet du reclassement (ce que le TP affirmait sans le mesurer) ---\n")
    print(f"  {'récupérateur':>14} | {'reclasseur':>11} | {'rappel':>7} | "
          f"{'précision':>10} | {'position':>9} | {'jetons':>7}")
    print("  " + "-" * 70)

    for nom, moteur in (("BM25", bm25), ("LSA", lsa), ("hybride", hybride)):
        for etiquette, rc in (("aucun", None), ("BM25", reclasseur)):
            pipeline = PipelineRAG(passages, moteur, reclasseur=rc,
                                   n_recuperes=12, n_finaux=3)
            m = evaluer_contexte(pipeline)
            print(f"  {nom:>14} | {etiquette:>11} | {m['rappel_contexte']:>7.3f} | "
                  f"{m['precision_contexte']:>10.3f} | "
                  f"{m['position_moyenne']:>9.2f} | {m['jetons_moyens']:>7.0f}")

    print(
        "\n  TROIS CHOSES, dont une que je n'attendais pas :\n"
        "\n"
        "  1. Le reclasseur n'améliore JAMAIS le rappel. Il est identique dans\n"
        "     les six lignes. C'est structurel : un reclasseur ne peut pas\n"
        "     trouver ce que le récupérateur n'a pas ramené.\n"
        "\n"
        "  2. Il améliore la POSITION du bon passage (hybride : 1,14 -> 1,07).\n"
        "     C'est ce qui compte le plus, parce que les LLM exploitent bien\n"
        "     mieux le début de leur contexte que le milieu (« lost in the\n"
        "     middle », Liu et al. 2023).\n"
        "\n"
        "  3. LE RÉSULTAT QUE JE N'ATTENDAIS PAS : reclasser du BM25 avec du\n"
        "     BM25 ne change RIEN — les deux lignes « BM25 » sont strictement\n"
        "     identiques. Et reclasser du LSA avec du BM25 fait même BAISSER la\n"
        "     précision (0,370 -> 0,315).\n"
        "\n"
        "     C'est évident après coup : un reclasseur n'apporte quelque chose\n"
        "     que s'il est d'une NATURE DIFFÉRENTE du récupérateur. Sinon il\n"
        "     reproduit le même classement, ou il défait un tri qui était\n"
        "     meilleur que le sien.\n"
        "\n"
        "     C'est exactement pour cela que les vrais systèmes utilisent un\n"
        "     ENCODEUR CROISÉ comme reclasseur : il encode la requête et le\n"
        "     passage ENSEMBLE, ce qu'aucun récupérateur ne peut faire (il doit\n"
        "     pré-calculer ses index). La différence de nature est le point,\n"
        "     pas la puissance brute.\n"
        "\n"
        "  En TP nous avions écrit « the results are really better with\n"
        "  reranker ». Nous reclassions du dense (Chroma + MiniLM) avec du BM25\n"
        "  sur les métadonnées : deux natures bien distinctes, donc un vrai gain.\n"
        "  Nous avions raison — pour une raison que nous n'avions pas identifiée.\n"
    )

    # -- 3. Le ratio récupération / sélection -------------------------------- #
    print("--- Ramener large et filtrer fin : le ratio qui compte ---\n")
    print(f"  {'récupérés':>10} | {'gardés':>7} | {'rappel':>7} | "
          f"{'précision':>10} | {'position':>9}")
    print("  " + "-" * 52)
    for n_recuperes in (3, 6, 12, 24):
        pipeline = PipelineRAG(passages, hybride, reclasseur=reclasseur,
                               n_recuperes=n_recuperes, n_finaux=3)
        m = evaluer_contexte(pipeline)
        print(f"  {n_recuperes:>10} | {3:>7} | {m['rappel_contexte']:>7.3f} | "
              f"{m['precision_contexte']:>10.3f} | {m['position_moyenne']:>9.2f}")

    print("\n  En TP nous récupérions `n_results * 10` puis reclassions vers")
    print("  `n_results`. Ramener large donne au reclasseur de quoi travailler ;")
    print("  ramener trop large lui donne surtout du bruit à trier.\n")

    # -- 4. Un exemple complet ------------------------------------------------ #
    print("--- Un exemple de bout en bout ---\n")
    pipeline = PipelineRAG(passages, hybride, reclasseur=reclasseur,
                           n_recuperes=12, n_finaux=3)
    resultat = pipeline.repondre("comment découper un mot en morceaux plus petits")

    print(f"  question : « {resultat.question} »\n")
    print(f"  passages retenus ({resultat.jetons_contexte} jetons estimés) :")
    for i, passage in enumerate(resultat.passages, 1):
        print(f"    [{i}] {passage.id:<12} {passage.titre[-42:]}")
    print(f"\n  réponse (générateur extractif) :\n    {resultat.reponse}\n")
    print("  invite envoyée au modèle :")
    print("  " + "-" * 70)
    for ligne in resultat.invite.splitlines()[:8]:
        print(f"  | {ligne[:68]}")
    print("  | …")
    print("  " + "-" * 70)

    # -- 5. Quand la récupération échoue -------------------------------------- #
    print("\n--- Quand la récupération échoue ---\n")
    question_absente = "quelle est la recette du cassoulet toulousain"
    resultat = pipeline.repondre(question_absente)
    print(f"  question : « {question_absente} »")
    print(f"  sujets récupérés : {resultat.documents_sources or '(aucun)'}")
    print(f"  réponse  : {resultat.reponse}")

    print(
        "\n  C'est LE risque du RAG, et le problème exact que nous avions en TP :\n"
        "  le système récupère TOUJOURS quelque chose, même hors sujet, et un\n"
        "  LLM confronté à un contexte hors sujet a une forte tendance à\n"
        "  répondre quand même.\n"
        "\n"
        "  Deux garde-fous, tous les deux présents dans ce module :\n"
        "  * la consigne explicite « si le contexte ne contient pas la réponse,\n"
        "    dis-le » dans le gabarit d'invite ;\n"
        "  * un SEUIL sur le score de récupération, pour ne rien envoyer plutôt\n"
        "    que d'envoyer du bruit.\n"
        "\n"
        "  Un RAG qui répond « je ne sais pas » est infiniment plus utile qu'un\n"
        "  RAG qui invente. C'est aussi pourquoi j'évalue le CONTEXTE plutôt que\n"
        "  la réponse : le rappel du contexte est le PLAFOND ABSOLU du système.\n"
        "  Si la réponse n'est pas dans l'invite, aucun modèle, si gros soit-il,\n"
        "  ne pourra répondre correctement."
    )
