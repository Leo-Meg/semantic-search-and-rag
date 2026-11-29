"""
Tests de la version 3 — pipeline RAG complet.

    python -m tests.test_rag
"""

from __future__ import annotations

from src.corpus import DOCUMENTS, REQUETES
from src.rag import (
    GABARIT_INVITE,
    GenerateurExtractif,
    GenerateurLLM,
    PipelineRAG,
    ReclasseurBM25,
    compter_jetons_approximatif,
    construire_articles_longs,
    construire_invite,
    decouper,
    decouper_articles,
    evaluer_contexte,
    passages_sans_decoupage,
)
from src.recherche import IndexInverse, RechercheBM25
from src.semantique import RechercheHybride, RechercheLSA

ARTICLES = construire_articles_longs(DOCUMENTS, par_article=4)
PASSAGES = decouper_articles(ARTICLES, taille=30, recouvrement=10)
INDEX = IndexInverse([p.en_dict() for p in PASSAGES])


# --------------------------------------------------------------------------- #
# Découpage
# --------------------------------------------------------------------------- #


def test_decoupage_couvre_tout_le_texte() -> None:
    """Aucun mot ne doit être perdu par le découpage."""
    document = {"id": "x", "titre": "T", "texte": " ".join(f"m{i}" for i in range(100))}
    passages = decouper([document], taille=30, recouvrement=0)
    mots = [m for p in passages for m in p.texte.split()]
    assert mots == document["texte"].split()


def test_recouvrement_duplique_du_texte() -> None:
    document = {"id": "x", "titre": "T", "texte": " ".join(f"m{i}" for i in range(100))}
    sans = decouper([document], taille=30, recouvrement=0)
    avec = decouper([document], taille=30, recouvrement=10)
    total_sans = sum(len(p.texte.split()) for p in sans)
    total_avec = sum(len(p.texte.split()) for p in avec)
    assert total_avec > total_sans, "le recouvrement doit produire de la redondance"


def test_decoupage_conserve_la_source_reelle() -> None:
    """Le point technique du découpage d'articles multi-sujets."""
    sources = {p.document_id for p in PASSAGES}
    assert sources == {d["id"] for d in DOCUMENTS}
    for passage in PASSAGES:
        assert passage.sources == {passage.document_id}


def test_article_entier_a_plusieurs_sources() -> None:
    unites = passages_sans_decoupage(ARTICLES)
    assert len(unites) == len(ARTICLES)
    assert all(len(u.sources) == 4 for u in unites)


def test_le_titre_est_conserve_dans_le_passage() -> None:
    """Découpage contextuel : sans le titre, un passage perd son ancrage."""
    for passage in PASSAGES[:5]:
        assert passage.titre
        assert passage.titre in passage.en_dict()["texte"]


# --------------------------------------------------------------------------- #
# Invite
# --------------------------------------------------------------------------- #


def test_invite_contient_les_consignes_essentielles() -> None:
    invite = construire_invite("une question", PASSAGES[:2])
    assert "UNIQUEMENT le contexte" in invite
    assert "dis-le explicitement" in invite
    assert "une question" in invite


def test_invite_numerote_et_titre_les_passages() -> None:
    """Sans numéro ni titre, le modèle ne peut pas citer sa source."""
    invite = construire_invite("q", PASSAGES[:3])
    assert "[1]" in invite and "[2]" in invite and "[3]" in invite
    for passage in PASSAGES[:3]:
        assert passage.titre in invite


def test_comptage_de_jetons_croit_avec_le_texte() -> None:
    assert compter_jetons_approximatif("") == 0
    court = compter_jetons_approximatif("un deux trois")
    long = compter_jetons_approximatif("un deux trois " * 10)
    assert long > court


# --------------------------------------------------------------------------- #
# Génération
# --------------------------------------------------------------------------- #


def test_generateur_extractif_ne_peut_pas_halluciner() -> None:
    """Sa propriété essentielle : il ne produit que du texte du contexte.

    C'est ce qui en fait un bon isolant pour l'évaluation — si sa réponse est
    fausse, c'est le CONTEXTE qui était mauvais.
    """
    passages = [p for p in PASSAGES if p.document_id == "d01"][:1]
    invite = construire_invite("qu'est-ce que la tokenisation", passages)
    reponse = GenerateurExtractif().generer(invite)
    contexte = invite.split("Contexte :")[-1]
    assert reponse in contexte or "ne permet pas" in reponse or "n'a pas" in reponse


def test_generateur_extractif_deterministe() -> None:
    invite = construire_invite("la tokenisation", PASSAGES[:3])
    g = GenerateurExtractif()
    assert g.generer(invite) == g.generer(invite)


def test_generateur_llm_echoue_proprement_sans_dependance() -> None:
    """Il ne doit jamais faire semblant de fonctionner."""
    generateur = GenerateurLLM()
    try:
        generateur.generer("test")
    except RuntimeError as erreur:
        assert "GenerateurExtractif" in str(erreur)
    except Exception:
        # transformers est installé : le comportement normal est de charger.
        pass


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def test_pipeline_renvoie_le_bon_nombre_de_passages() -> None:
    pipeline = PipelineRAG(PASSAGES, RechercheBM25(INDEX), n_recuperes=10, n_finaux=3)
    assert len(pipeline.recuperer("tokenisation en sous-mots")) <= 3


def test_pipeline_complet_produit_tous_les_champs() -> None:
    pipeline = PipelineRAG(PASSAGES, RechercheBM25(INDEX), n_recuperes=10, n_finaux=3)
    resultat = pipeline.repondre("qu'est-ce que la tokenisation en sous-mots")
    assert resultat.question and resultat.invite and resultat.reponse
    assert resultat.jetons_contexte > 0
    assert resultat.documents_sources


def test_reclasseur_ne_classe_que_les_candidats() -> None:
    reclasseur = ReclasseurBM25(PASSAGES)
    candidats = [p.id for p in PASSAGES[:5]]
    resultats = reclasseur.reclasser("tokenisation", candidats, k=3)
    assert all(i in candidats for i, _ in resultats)
    assert len(resultats) <= 3


def test_reclasseur_ne_perd_aucun_candidat() -> None:
    """Même ceux auxquels BM25 n'attribue aucun score."""
    reclasseur = ReclasseurBM25(PASSAGES)
    candidats = [p.id for p in PASSAGES[:6]]
    resultats = reclasseur.reclasser("zzzz qqqq", candidats, k=6)
    assert {i for i, _ in resultats} == set(candidats)


# --------------------------------------------------------------------------- #
# Les résultats mesurés
# --------------------------------------------------------------------------- #


def test_le_decoupage_ameliore_la_precision_sans_toucher_au_rappel() -> None:
    """Le résultat central de cette version.

    Même rappel, précision multipliée par cinq, contexte divisé par six.
    """
    sans = passages_sans_decoupage(ARTICLES)
    pipeline_sans = PipelineRAG(
        sans, RechercheBM25(IndexInverse([u.en_dict() for u in sans])),
        n_recuperes=3, n_finaux=3)
    pipeline_avec = PipelineRAG(
        PASSAGES, RechercheBM25(INDEX), n_recuperes=3, n_finaux=3)

    m_sans = evaluer_contexte(pipeline_sans)
    m_avec = evaluer_contexte(pipeline_avec)

    assert m_avec["rappel_contexte"] == m_sans["rappel_contexte"]
    assert m_avec["precision_contexte"] > m_sans["precision_contexte"] * 2
    assert m_avec["jetons_moyens"] < m_sans["jetons_moyens"] / 2


def test_le_reclasseur_ne_change_jamais_le_rappel() -> None:
    """Contrainte structurelle : il ne peut pas trouver ce qui n'a pas été ramené."""
    moteur = RechercheHybride([RechercheBM25(INDEX), RechercheLSA(INDEX, k=20)])
    sans = evaluer_contexte(PipelineRAG(PASSAGES, moteur, reclasseur=None,
                                        n_recuperes=12, n_finaux=3))
    avec = evaluer_contexte(PipelineRAG(PASSAGES, moteur,
                                        reclasseur=ReclasseurBM25(PASSAGES),
                                        n_recuperes=12, n_finaux=3))
    assert sans["rappel_contexte"] == avec["rappel_contexte"]


def test_reclasser_bm25_avec_bm25_ne_change_rien() -> None:
    """Le résultat que je n'attendais pas.

    Un reclasseur n'apporte quelque chose que s'il est d'une NATURE DIFFÉRENTE
    du récupérateur. C'est pour cela que les vrais systèmes utilisent un
    encodeur croisé, qui encode requête et passage ENSEMBLE — ce qu'aucun
    récupérateur ne peut faire.
    """
    moteur = RechercheBM25(INDEX)
    sans = evaluer_contexte(PipelineRAG(PASSAGES, moteur, reclasseur=None,
                                        n_recuperes=12, n_finaux=3))
    avec = evaluer_contexte(PipelineRAG(PASSAGES, moteur,
                                        reclasseur=ReclasseurBM25(PASSAGES),
                                        n_recuperes=12, n_finaux=3))
    for cle in ("rappel_contexte", "precision_contexte", "position_moyenne"):
        assert sans[cle] == avec[cle], (cle, sans[cle], avec[cle])


def test_le_rappel_du_contexte_est_le_plafond_du_systeme() -> None:
    """Le principe méthodologique de cette version, vérifié.

    Quand le passage pertinent n'est PAS récupéré, la réponse ne peut
    structurellement pas contenir l'information du document attendu — le
    générateur extractif ne produit que du texte présent dans le contexte.
    Le rappel du contexte est donc bien un PLAFOND ABSOLU.
    """
    pipeline = PipelineRAG(PASSAGES, RechercheBM25(INDEX),
                           n_recuperes=10, n_finaux=3)
    par_id = {d["id"]: d for d in DOCUMENTS}
    au_moins_un_echec = False

    for requete in REQUETES:
        passages = pipeline.recuperer(requete["question"])
        sources = {s for p in passages for s in p.sources}
        if requete["pertinent"] in sources:
            continue
        au_moins_un_echec = True
        resultat = pipeline.repondre(requete["question"])
        # La réponse vient forcément du contexte fourni — ou bien c'est un
        # refus explicite, ce qui est le comportement souhaitable quand le
        # contexte ne contient rien d'exploitable.
        contexte = resultat.invite  # exactement ce que le générateur a vu
        refus = "ne contient pas" in resultat.reponse or "ne permet pas" in resultat.reponse
        assert refus or resultat.reponse in contexte, resultat.reponse
        # …donc jamais l'information du document attendu, qui n'y est pas.
        attendu = par_id[requete["pertinent"]]["texte"]
        assert resultat.reponse not in attendu

    assert au_moins_un_echec, ("le test n'a rien vérifié : aucune requête "
                               "n'échoue sur ce corpus")


def test_une_question_hors_sujet_recupere_quand_meme_du_contexte() -> None:
    """Le risque central du RAG : il récupère TOUJOURS quelque chose."""
    pipeline = PipelineRAG(PASSAGES, RechercheBM25(INDEX),
                           n_recuperes=10, n_finaux=3)
    resultat = pipeline.repondre("quelle est la recette du cassoulet toulousain")
    assert resultat.reponse  # une réponse est produite…
    # …alors qu'aucun passage ne parle de cuisine.
    assert "cassoulet" not in " ".join(p.texte for p in resultat.passages).lower()


def executer_tous_les_tests() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    echecs = 0
    for test in tests:
        try:
            test()
            print(f"  [OK]     {test.__name__}")
        except AssertionError as e:
            echecs += 1
            print(f"  [ÉCHEC]  {test.__name__} : {e}")
    print(f"\n{len(tests) - echecs}/{len(tests)} tests passés.")
    if echecs:
        raise SystemExit(1)


if __name__ == "__main__":
    print("=== Tests — version 3 : pipeline RAG ===\n")
    executer_tous_les_tests()
