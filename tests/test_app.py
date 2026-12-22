"""L'app : ce qu'elle doit RETENIR d'une relance à l'autre.

POURQUOI CE FICHIER EXISTE. Streamlit rejoue tout le script à chaque clic,
et cette seule propriété produit une famille de défauts que la suite ne
voyait pas : les modules de `src/brvm` sont testés isolément, ils rendent
tous la bonne réponse, et l'app affiche pourtant la mauvaise chose parce
qu'une variable est retombée à sa valeur d'origine entre deux passages.

C'est arrivé en vrai, et c'est ce qui a motivé ce fichier. La cote relue
par le bouton « Actualiser » n'était versée qu'au passage où l'on
cliquait ; au suivant, l'écran revenait à la dernière séance de l'archive.
Le défaut a atteint la production et c'est l'utilisateur qui l'a vu.

Ce qui est testé ici est donc l'ÉTAT, pas le calcul :

1. l'app se rend sans lever, ce qui n'est pas acquis — un `st.tabs` mal
   employé lève au démarrage et emporte toute la page ;
2. chacun des sept onglets se rend, et va au bout de son contenu ;
3. la séance lue en direct TIENT à travers les relances ;
4. l'onglet ouvert et la société affichée tiennent aussi, y compris quand
   la session est vidée et que seule l'URL subsiste ;
5. l'échéance choisie pour la prévision, le mois ou le trimestre, tient
   d'un onglet à l'autre ;
6. une échéance dont l'avance n'est pas démontrée est signalée sur la
   fiche d'une action comme dans l'onglet Prédictions ;
7. une échéance où le modèle échoue à sa porte de production le dit, sur
   les deux onglets, au lieu d'afficher le classement de secours ;
8. un chiffre animé vaut sa cible même quand l'animation est coupée ;
9. une ligne cliquée dans le tableau de la séance ouvre la fiche de sa
   société ;
10. la période de l'accueil change toute la page, et pas son seul titre ;
11. une comparaison se relit dans l'URL, et ses mesures sont celles des
    fiches ;
12. le portefeuille survit à un détour par un autre onglet, et n'entre
    JAMAIS dans l'URL, que le lecteur partage.

Le réseau n'est jamais touché : `brvm_org.lire_cote` est remplacé par une
séance fabriquée, comme le reste de la suite travaille sur les captures de
`tests/donnees`. Un test qui échouerait parce que brvm.org est injoignable
ne dirait rien du code qu'il prétend vérifier.

    pytest tests/test_app.py
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
os.environ.setdefault(
    "BRVM_BASE", str(Path(tempfile.gettempdir()) / "brvm_tests.db")
)

import pytest  # noqa: E402

# L'interface est un extra : `pip install -e ".[web]"`. Son absence ne doit
# pas faire échouer la suite du paquet, qui ne dépend pas d'elle.
streamlit = pytest.importorskip("streamlit", reason="extra « web » absent")
pytest.importorskip("altair", reason="extra « web » absent")

from streamlit.testing.v1 import AppTest  # noqa: E402

from brvm import pedagogie  # noqa: E402

APP = RACINE / "streamlit_app.py"
SEANCE_SIMULEE = "2026-12-31"
# L'app n'écrit jamais une date ISO à l'écran : elle passe par
# `pedagogie.jour`. Chercher « 2026-12-31 » dans le rendu ne trouverait
# rien et ferait passer le test pour de mauvaises raisons.
SEANCE_AFFICHEE = pedagogie.jour(SEANCE_SIMULEE)

# Le premier rendu lit 6,7 Mo d'archive et trace plusieurs graphiques ; sur
# un runner partagé, trois secondes ne suffisent pas.
DELAI = 120

# Les échéances de la météo du devin, en séances — `HORIZONS` dans l'app.
HORIZONS_DE_L_APP = (20, 60)


# Le lanceur est écrit sur disque plutôt que passé en fonction :
# `AppTest.from_function` réexécute la source dans un espace de noms neuf,
# où rien de ce que le test avait préparé n'existe plus. Il ne fait
# qu'exécuter l'app ; c'est la fixture qui écarte le réseau.
_LANCEUR = f'''
import sys
sys.path.insert(0, {str(RACINE / "src")!r})
_source = open({str(APP)!r}, encoding="utf-8").read()
exec(compile(_source, {str(APP)!r}, "exec"))
'''


@pytest.fixture
def lanceur(tmp_path, monkeypatch) -> str:
    """L'app prête à tourner, brvm.org remplacé par une séance fabriquée.

    LE REMPLACEMENT PASSE PAR `monkeypatch`, ET C'EST LA LEÇON D'UN DÉGÂT.
    Il vivait d'abord dans le lanceur — or `AppTest` exécute le script DANS
    LE PROCESSUS DU TEST : `brvm_org.lire_cote` restait remplacé pour toute
    la suite, et quatre tests de `test_brvm_org.py` tombaient plus loin,
    accusant un code intact. `monkeypatch` défait la substitution à la fin
    de chaque cas.
    """
    from brvm import db
    from brvm.ingestion import brvm_org

    socle = db.charger_archive("cours")
    veille = socle[socle["date"] == socle["date"].max()].copy()

    def cote_simulee():
        # UNE VRAIE SÉANCE, PAS LA VEILLE RECOPIÉE. L'app écarte une page
        # qui republie la veille sous une autre date — c'est ce qu'affiche
        # brvm.org un jour de fermeture. Les quantités bougent donc d'un
        # titre et les cours d'un franc sur une ligne sur deux.
        seance = veille.copy().reset_index(drop=True)
        seance["date"] = SEANCE_SIMULEE
        seance["volume_titres"] = seance["volume_titres"].fillna(0) + 1
        seance.loc[::2, "cloture"] = seance.loc[::2, "cloture"] + 1
        seance["volume_fcfa"] = seance["volume_titres"] * seance["cloture"]
        seance.attrs["heure_mise_a_jour"] = "15:30"
        return seance

    monkeypatch.setattr(brvm_org, "lire_cote", cote_simulee)

    chemin = tmp_path / "lanceur.py"
    chemin.write_text(_LANCEUR, encoding="utf-8")
    return str(chemin)


def _app(lanceur: str) -> AppTest:
    """L'app, avec brvm.org remplacé par une séance fabriquée.

    La séance porte une date volontairement lointaine : elle ne peut pas
    coïncider avec la dernière de l'archive, quelle que soit la date à
    laquelle la suite tourne. Sans quoi le test passerait pour de mauvaises
    raisons le jour où l'archive rattraperait le calendrier.
    """
    return AppTest.from_file(lanceur, default_timeout=DELAI)


def _seance_affichee(at: AppTest) -> str:
    """La date que porte la carte « Séance » de l'onglet Aujourd'hui."""
    for bloc in at.markdown:
        if 'class="label">Séance</div>' in bloc.value:
            return bloc.value
    return ""


def test_l_app_se_rend_sans_lever(lanceur):
    """Une erreur au démarrage emporte la page entière, pas un onglet."""
    at = _app(lanceur).run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state["onglet"] == "🏠 Aujourd'hui"


@pytest.mark.parametrize("onglet, libelle", [
    ("action", "🔎 Une action"),
    ("comparer", "⚖️ Comparer"),
    ("portefeuille", "💼 Portefeuille"),
    ("predictions", "🔮 Prédictions"),
    ("dividendes", "💰 Dividendes"),
    ("comprendre", "🎓 Comprendre"),
])
def test_chaque_onglet_se_rend_sans_lever(lanceur, onglet, libelle):
    """Le corps des onglets fermés n'est pas exécuté : un rendu par défaut
    ne prouve rien des autres."""
    at = _app(lanceur)
    at.query_params["onglet"] = onglet
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state["onglet"] == libelle


def test_la_seance_lue_en_direct_survit_aux_relances(lanceur):
    """LE DÉFAUT QUI A ATTEINT LA PRODUCTION.

    Après « Actualiser », l'app doit afficher la séance publiée sur le
    site, et continuer de l'afficher — y compris après un changement
    d'onglet, qui relance le script.
    """
    at = _app(lanceur).run()
    assert SEANCE_AFFICHEE not in _seance_affichee(at), (
        "l'archive ne devrait pas déjà porter la séance simulée"
    )

    at.button[0].click().run()
    assert SEANCE_AFFICHEE in _seance_affichee(at), (
        "« Actualiser » n'a pas affiché la séance lue en direct"
    )

    at.session_state["onglet"] = "🎓 Comprendre"
    at.run()
    at.session_state["onglet"] = "🏠 Aujourd'hui"
    at.run()
    assert SEANCE_AFFICHEE in _seance_affichee(at), (
        "la séance a été reperdue en changeant d'onglet"
    )


@pytest.mark.parametrize("cas, attendu", [
    ("avant_ouverture", "n'a pas encore commencé"),
    ("jour_ferme", "Pas de séance le"),
])
def test_une_page_sans_vraie_seance_ne_remplace_pas_la_derniere(
        lanceur, monkeypatch, cas, attendu):
    """LE DÉFAUT DU 04/11/2026, 9 H 30. Avant l'ouverture, brvm.org porte
    déjà la date du jour, avec les cours de la veille et des volumes nuls ;
    un jour de fermeture, il republie la veille sous la date du jour.
    « Actualiser » en faisait la séance de l'accueil : 0 hausse, 0 baisse,
    tout stable, 0 FCFA. La dernière séance close doit rester affichée, et
    l'accueil doit dire pourquoi."""
    from brvm import db
    from brvm.ingestion import brvm_org

    archive = db.charger_archive("cours")
    veille = archive[archive["date"] == archive["date"].max()].copy()

    def page():
        seance = veille.copy()
        seance["date"] = SEANCE_SIMULEE
        if cas == "avant_ouverture":
            seance["volume_titres"] = 0.0
            seance["volume_fcfa"] = 0.0
        seance.attrs["heure_mise_a_jour"] = "09:30"
        return seance

    monkeypatch.setattr(brvm_org, "lire_cote", page)
    at = _app(lanceur).run()
    avant = _seance_affichee(at)
    at.button[0].click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert SEANCE_AFFICHEE not in _seance_affichee(at)
    assert _seance_affichee(at) == avant
    infos = " ".join(bloc.value for bloc in at.info)
    assert attendu in infos, infos
    assert "0 actions montent, 0 baissent" not in _textes(at)


def test_l_onglet_ouvert_tient_d_une_relance_a_l_autre(lanceur):
    """Sans cela, toute interaction ramenait au premier onglet."""
    at = _app(lanceur).run()
    at.session_state["onglet"] = "💰 Dividendes"
    at.run()

    at.button[0].click().run()          # 🔄 Actualiser
    assert at.session_state["onglet"] == "💰 Dividendes"


def test_l_onglet_et_la_societe_se_relisent_dans_l_URL(lanceur):
    """Un rechargement de page vide la session : seule l'URL subsiste.

    C'est aussi ce qui rend une fiche partageable par son lien.
    """
    at = _app(lanceur)
    at.query_params["onglet"] = "action"
    at.query_params["valeur"] = "SNTS"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state["onglet"] == "🔎 Une action"
    assert at.session_state["valeur"] == "SNTS"


def test_un_symbole_inconnu_dans_l_URL_ne_fait_pas_tomber_l_app(lanceur):
    """Un lien peut désigner une valeur radiée, ou mal recopiée."""
    at = _app(lanceur)
    at.query_params["onglet"] = "action"
    at.query_params["valeur"] = "CE_SYMBOLE_N_EXISTE_PAS"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state["valeur"] != "CE_SYMBOLE_N_EXISTE_PAS"


def _textes(at: AppTest) -> str:
    return " ".join(bloc.value for bloc in at.markdown)


def test_la_fiche_d_une_action_va_au_bout(lanceur):
    """La fiche, le simulateur et la prévision sont rendus l'un après
    l'autre : une erreur dans le premier emporterait les suivants sans
    que l'onglet entier lève forcément."""
    at = _app(lanceur)
    at.query_params["onglet"] = "action"
    at.query_params["valeur"] = "SNTS"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    textes = _textes(at)
    for attendu in ("Facile à revendre ?", "Pire chute (1 an)",
                    "Prix pour ne rien perdre", "Et dans les mois qui viennent ?",
                    "Le mois qui vient · 20 séances",
                    "Le trimestre qui vient · 60 séances"):
        assert attendu in textes, f"« {attendu} » absent de la fiche"
    assert not re.search(r"\bnan\b", textes, re.IGNORECASE), \
        "une valeur manquante s'affiche « nan »"


def test_une_action_fractionnee_ne_s_effondre_pas(lanceur):
    """SNTS, fractionnée au 26/10/2026 : une action devenue dix. Lue brute,
    la fiche affichait une pire chute de 90 % et un dividende rapportant
    40 % par an. La fiche doit le dire, et ses chiffres rester ceux d'une
    action qui n'a rien perdu."""
    from brvm import db

    if db.charger_archive("cours")["date"].max() < "2026-10-26":
        pytest.skip("archive antérieure au fractionnement de SNTS")
    at = _app(lanceur)
    at.query_params["onglet"] = "action"
    at.query_params["valeur"] = "SNTS"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    infos = " ".join(bloc.value for bloc in at.info)
    assert "Action fractionnée le 26 octobre 2026" in infos
    assert "10 nouvelles" in infos

    texte = re.sub(r"<[^>]+>", " ", _textes(at))

    def pourcentage_apres(libelle: str) -> float:
        suite = texte[texte.index(libelle):]
        trouve = re.search(r"([+-−]?\d+(?:,\d+)?)\s*%", suite)
        return float(trouve.group(1).replace(",", ".").replace("−", "-"))

    assert pourcentage_apres("Pire chute (1 an)") > -50
    assert pourcentage_apres("Dividendes ?") < 15


def test_aucune_valeur_manquante_ne_s_affiche_nan_sur_l_accueil(lanceur):
    at = _app(lanceur).run()
    assert not re.search(r"\bnan\b", _textes(at), re.IGNORECASE)


@pytest.mark.parametrize("horizon, echeance, cadence", [
    (None, "le mois qui vient (20 séances)", "chaque mois"),
    (60, "le trimestre qui vient (60 séances)", "chaque trimestre"),
])
def test_l_onglet_predictions_montre_le_bilan_et_les_frais(
        lanceur, horizon, echeance, cadence):
    """La prévision ne se montre jamais sans son bilan passé ni sans le
    coût des frais : c'est ce qui la garde réaliste.

    Et cela vaut pour CHAQUE échéance. Le bilan, l'avance et les frais
    d'un mois ne disent rien de ceux d'un trimestre : une page qui
    changerait la météo sans changer le reste afficherait la prévision de
    l'une sous la garantie de l'autre.
    """
    at = _app(lanceur)
    at.query_params["onglet"] = "predictions"
    at.run()
    if horizon is not None:
        at.segmented_control(key="horizon").set_value(horizon).run()
    assert not at.exception, [str(e) for e in at.exception]
    textes = _textes(at)
    for attendu in ("Bonnes réponses", "pile ou face", "Le piège des frais",
                    "Plutôt favorable", "Plutôt défavorable",
                    f"La météo du devin pour {echeance}",
                    f"en suivant ses favorites {cadence}"):
        assert attendu in textes, f"« {attendu} » absent de l'onglet Prédictions"
    assert "semaine prochaine" not in textes
    colonnes = [set(d.value.columns) for d in at.dataframe]
    assert any({"ticker", "probabilite", "incertitude"} <= c for c in colonnes), \
        "le détail des probabilités, avec leur incertitude, est absent"


def test_l_echeance_choisie_tient_d_un_onglet_a_l_autre(lanceur):
    """Le corps d'un onglet fermé ne s'exécute pas : sans `persist_state`,
    le choix du trimestre retombait sur le mois au premier détour par un
    autre onglet."""
    at = _app(lanceur)
    at.query_params["onglet"] = "predictions"
    at.run()
    at.segmented_control(key="horizon").set_value(60).run()

    at.session_state["onglet"] = "🎓 Comprendre"
    at.run()
    at.session_state["onglet"] = "🔮 Prédictions"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.segmented_control(key="horizon").value == 60
    assert "le trimestre qui vient (60 séances)" in _textes(at)


def test_la_fiche_et_l_onglet_predictions_font_la_meme_reserve(lanceur):
    """Une échéance dont l'avance n'est pas démontrée l'est sur les deux
    onglets, ou sur aucun.

    Le constat dépend des données — sur l'archive d'octobre 2026, le
    trimestre n'est pas démontré et le mois l'est —, le test ne fige donc
    pas lequel : il exige que la fiche dise ce que dit l'onglet. Sans
    quoi une carte ☀️ au trimestre se lirait, dans la fiche, comme un avis
    aussi solide que celui du mois.
    """
    at = _app(lanceur)
    at.query_params["onglet"] = "action"
    at.query_params["valeur"] = "SNTS"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    legendes = " ".join(c.value for c in at.caption)
    trouve = re.search(r"À l'échéance d'(.+?), même l'avance", legendes)
    dans_la_fiche = trouve.group(1) if trouve else ""

    at.session_state["onglet"] = "🔮 Prédictions"
    at.run()
    for horizon, duree in ((20, "un mois"), (60, "un trimestre")):
        at.segmented_control(key="horizon").set_value(horizon).run()
        assert not at.exception, [str(e) for e in at.exception]
        alertes = " ".join(w.value for w in at.warning)
        dans_l_onglet = (f"À l'échéance d'{duree}, l'avance des favorites "
                         "n'est pas démontrée" in alertes)
        assert dans_l_onglet == (duree in dans_la_fiche), (
            f"{duree} : l'onglet Prédictions "
            f"{'émet' if dans_l_onglet else 'n’émet pas'} la réserve, la "
            f"fiche {'non' if dans_l_onglet else 'si'}")


def test_un_compteur_ne_depend_pas_de_son_animation(lanceur):
    """LE DÉFAUT DES « 0 ACTIONS EN HAUSSE ». Le nombre d'une carte
    animée n'existait qu'au bout de l'animation ; quand le système demande
    moins de mouvement, elle est coupée, et l'accueil affichait « 0 » au
    milieu d'une séance à 9 hausses — l'onglet Prédictions « 0 année
    au-dessus de 50 % » à côté d'un graphique qui en montrait 9.

    Deux garanties : la valeur finale est la valeur de BASE du compteur,
    et le vrai nombre est écrit en texte, pour les lecteurs d'écran."""
    at = _app(lanceur).run()
    assert not at.exception, [str(e) for e in at.exception]
    textes = _textes(at)
    assert re.search(r"\.compteur \{[^}]*--n: var\(--cible\)", textes), \
        "le compteur ne vaut sa cible que si l'animation tourne"

    barre = re.search(r"▲ (\d+) en hausse.*?▼ (\d+) en baisse", textes)
    assert barre, "la barre tricolore est absente"
    for libelle, attendu in (("Montent", barre.group(1)),
                             ("Baissent", barre.group(2))):
        carte = next(b.value for b in at.markdown
                     if f'class="label">{libelle}</div>' in b.value)
        assert f'--cible:{attendu}"' in carte
        assert f'<span class="lecteur">{attendu}</span>' in carte, \
            f"« {libelle} » : le nombre n'est pas écrit en texte"


@pytest.mark.parametrize("selection", [
    {"rows": [3], "columns": [], "cells": []},
    # Un clic sur une cellule : c'est le geste naturel, et il ne
    # sélectionne pas la ligne.
    {"rows": [], "columns": [], "cells": [[3, "nom"]]},
])
def test_une_ligne_cliquee_ouvre_la_fiche_de_sa_societe(lanceur, selection):
    """Le tableau de la séance mène aux fiches : cliquer une ligne ouvre
    l'onglet « Une action » sur cette société, et l'URL suit."""
    at = _app(lanceur).run()
    tableau = at.dataframe[0]
    attendu = tableau.value["ticker"].iloc[3]
    at.session_state[tableau.key] = {"selection": selection}
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state["onglet"] == "🔎 Une action"
    assert at.session_state["valeur"] == attendu
    assert at.query_params["valeur"] == attendu

    # De retour sur l'accueil, la ligne n'est plus sélectionnée : sans
    # quoi la recliquer ne ferait plus rien.
    at.session_state["onglet"] = "🏠 Aujourd'hui"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state["onglet"] == "🏠 Aujourd'hui"
    assert at.dataframe[0].key != tableau.key


def test_le_glossaire_se_filtre(lanceur):
    """Chercher un mot ne garde que les définitions qui le contiennent."""
    at = _app(lanceur)
    at.query_params["onglet"] = "comprendre"
    at.run()
    at.text_input(key="glossaire").set_value("dividende").run()
    assert not at.exception, [str(e) for e in at.exception]
    textes = _textes(at)
    assert "Dividende</h4>" in textes
    assert "Volatilité</h4>" not in textes


def test_le_glossaire_se_cherche_sans_les_accents(lanceur):
    """Sur un clavier de téléphone, personne ne tape « volatilité »."""
    at = _app(lanceur)
    at.query_params["onglet"] = "comprendre"
    at.run()
    at.text_input(key="glossaire").set_value("volatilite").run()
    assert "Volatilité</h4>" in _textes(at)


def _nombre_de(at: AppTest, libelle: str) -> int:
    carte = re.search(rf'class="label">{libelle}</div>.*?class="lecteur">(\d+)<',
                      _textes(at))
    assert carte, f"carte « {libelle} » absente"
    return int(carte.group(1))


def test_la_periode_de_l_accueil_change_toute_la_page(lanceur):
    """Un titre « Mois difficile » au-dessus des hausses du jour serait
    pire que pas de période du tout : les cartes, les palmarès et le tableau
    doivent venir du même calcul."""
    from brvm import db, fiche, fractionnement

    archives = [db.charger_archive(nom) for nom in (
        "cours", "dividendes", "fondamentaux", "fractionnements")]
    attendu = fiche.variations(fractionnement.ajuster(*archives)["cours"], 21)

    at = _app(lanceur).run()
    at.segmented_control(key="periode_accueil").set_value(21).run()
    assert not at.exception, [str(e) for e in at.exception]
    textes = _textes(at)
    assert re.search(r"Bon mois|Mois difficile|Mois partagé", textes)
    assert _nombre_de(at, "Montent") == int((attendu["variation"] > 0).sum())
    assert _nombre_de(at, "Baissent") == int((attendu["variation"] < 0).sum())

    affiche = at.dataframe[0].value.set_index("ticker")["variation"]
    calcule = attendu.set_index("ticker")["variation"]
    assert (affiche - calcule.reindex(affiche.index)).abs().max() < 1e-12

    # Et elle tient au retour d'un autre onglet.
    at.session_state["onglet"] = "🎓 Comprendre"
    at.run()
    at.session_state["onglet"] = "🏠 Aujourd'hui"
    at.run()
    assert at.segmented_control(key="periode_accueil").value == 21


def test_le_tableau_de_l_accueil_se_filtre(lanceur):
    """Par nom, sans accent, ou par secteur — et une recherche sans résultat
    le dit au lieu de montrer un tableau vide."""
    at = _app(lanceur).run()
    at.text_input(key="cherche_societe").set_value("telecom").run()
    assert set(at.dataframe[0].value["secteur"]) == {"Télécommunications"}
    at.text_input(key="cherche_societe").set_value("sonatel").run()
    assert at.dataframe[0].value["ticker"].tolist() == ["SNTS"]
    at.text_input(key="cherche_societe").set_value("xyzxyz").run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.dataframe
    assert any("Aucune action ne correspond" in i.value for i in at.info)


def test_une_comparaison_se_relit_dans_l_URL(lanceur):
    """Le lien partagé rouvre les mêmes actions ; un symbole inconnu ou
    répété n'y fait pas tomber la page."""
    at = _app(lanceur)
    at.query_params["onglet"] = "comparer"
    at.query_params["comparer"] = "SNTS,NEXISTEPAS,SGBC,SNTS"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.multiselect(key="comparees").value == ["SNTS", "SGBC"]
    assert at.query_params["comparer"] in ("SNTS,SGBC", ["SNTS,SGBC"])

    textes = _textes(at)
    for attendu in ("Même somme, même jour de départ", "Ce qui les distingue",
                    "Côte à côte", "Facile à revendre ?"):
        assert attendu in textes, f"« {attendu} » absent"
    assert not re.search(r"\bnan\b|\bNone\b", re.sub(r"<[^>]+>", " ", textes))


def test_comparer_demande_au_moins_deux_actions(lanceur):
    at = _app(lanceur)
    at.query_params["onglet"] = "comparer"
    at.query_params["comparer"] = "SNTS"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert any("au moins deux" in i.value for i in at.info)
    assert "Ce qui les distingue" not in _textes(at)


def test_la_comparaison_dit_ce_que_disent_les_fiches(lanceur):
    """Mêmes mesures, mêmes seuils : le dividende affiché dans le tableau
    est celui de la fiche, au même niveau."""
    at = _app(lanceur)
    at.query_params["onglet"] = "comparer"
    at.query_params["comparer"] = "SNTS,ORAC"
    at.run()
    rangee = re.search(r'💰 Dividende</th><td><b>([^<]+)</b> (\S+?)<',
                       _textes(at))
    assert rangee, "la ligne des dividendes est absente du tableau"

    at.query_params["valeur"] = "SNTS"
    at.session_state["onglet"] = "🔎 Une action"
    at.run()
    point = re.search(r'Dividendes \?</span><span[^>]*>(\S+) .*?'
                      r'class="chiffre"[^>]*>([^<]+)<', _textes(at))
    assert point, "le point « Dividendes ? » est absent de la fiche"
    assert (rangee.group(1), rangee.group(2)) == (point.group(2), point.group(1))


def test_le_bouton_comparer_part_de_la_fiche(lanceur):
    """Il change d'onglet et garde l'action en tête, avec deux autres du
    même secteur quand il y en a."""
    at = _app(lanceur)
    at.query_params["onglet"] = "action"
    at.query_params["valeur"] = "ORAC"
    at.run()
    at.button(key="vers_comparer").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert at.session_state["onglet"] == "⚖️ Comparer"
    choisies = at.multiselect(key="comparees").value
    assert choisies[0] == "ORAC" and len(set(choisies)) == 3


def _avec_portefeuille(at: AppTest, lignes: list[tuple]) -> AppTest:
    import pandas as pd

    from brvm import portefeuille

    at.session_state["mes_lignes"] = pd.DataFrame(
        lignes, columns=portefeuille.COLONNES)
    at.query_params["onglet"] = "portefeuille"
    return at.run()


def test_le_portefeuille_survit_a_un_detour_et_ne_va_pas_dans_l_URL(lanceur):
    """DEUX PROMESSES FAITES AU LECTEUR. L'éditeur perd ses modifications
    quand son onglet se ferme : le portefeuille doit revenir quand même. Et
    l'adresse de la page se partage — une fiche, une comparaison — : ce qu'il
    possède n'a rien à y faire."""
    at = _avec_portefeuille(_app(lanceur), [("SNTS", 137.0, 2500.0),
                                            ("SGBC", 11.0, float("nan"))])
    assert not at.exception, [str(e) for e in at.exception]
    avant = re.search(r"Valeur aujourd'hui</div>.*?</div>", _textes(at)).group(0)
    assert _nombre_de(at, "Sociétés") == 2
    assert "1 ligne sans prix" in _textes(at)

    at.session_state["onglet"] = "🎓 Comprendre"
    at.run()
    at.session_state["onglet"] = "💼 Portefeuille"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert avant in _textes(at), "le portefeuille s'est perdu en route"
    assert set(at.query_params) <= {"onglet", "valeur", "comparer"}
    assert "137" not in str(dict(at.query_params))


def test_un_portefeuille_vide_invite_a_commencer(lanceur):
    at = _app(lanceur)
    at.query_params["onglet"] = "portefeuille"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert any("Ajoutez une première ligne" in i.value for i in at.info)
    at.button(key="exemple").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    assert _nombre_de(at, "Sociétés") == 3
    at.button(key="effacer").click().run()
    assert any("Ajoutez une première ligne" in i.value for i in at.info)


def test_les_reglages_des_graphiques_sont_appliques(lanceur):
    """LE DÉFAUT DES « 4.8k ». Le thème des graphiques posait ses clés à la
    racine au lieu de les ranger sous « config » : Vega les ignorait toutes,
    et les axes s'écrivaient à l'anglaise. Rien ne levait."""
    import altair as alt
    import pandas as pd

    _app(lanceur).run()
    dessin = alt.Chart(pd.DataFrame({"a": [1]})).mark_bar().encode(x="a:Q") \
        .to_dict()
    assert dessin["config"]["locale"]["number"]["decimal"] == ","
    assert dessin["config"]["locale"]["time"]["months"][0] == "janvier"


# DERNIERS DU FICHIER, ET CE N'EST PAS UN HASARD. La fixture ci-dessous vide
# le cache de Streamlit, avant et après : les autres tests y ont rangé la
# vraie prévision sous la même clé, et un cache plein la servirait sans
# jamais appeler la validation truquée. Placés plus haut, ces tests
# forceraient les suivants à tout recalculer ; ici, ils ne coûtent rien.

@pytest.fixture
def devin_qui_echoue(monkeypatch):
    """La vraie validation, dont la porte de production se referme.

    `valider` ne rend « composite » que si l'IC ou l'avance de ses favorites
    est négatif hors échantillon : le faux échec reprend donc la seconde
    cause, avec une avance négative, pour que la page reste vraisemblable.
    Tout le reste est la vraie validation, à chaque échéance — allégée à
    trois découpes et un seul membre du sac : mêmes pièces, quatre fois
    moins de calcul, et il n'en faut pas plus pour refermer une porte.
    """
    from brvm import prediction
    from brvm.config import charger

    vraie = prediction.valider

    def valider(cours, reglages=None, *args, **kwargs):
        reglages = reglages or charger()
        reglages = {**reglages, "prediction": {
            **reglages.get("prediction", {}), "decoupes": 3, "membres_sac": 1}}
        validation = vraie(cours, reglages, *args, **kwargs)
        if validation["periodes"].empty:
            return validation
        modele = dict(validation["sources"]["combinaison"])
        modele["avantage"] = {**modele["avantage"], "avantage": -0.002,
                              "significatif": False}
        return {**validation, "retenue": "composite",
                "sources": {**validation["sources"], "combinaison": modele}}

    monkeypatch.setattr(prediction, "valider", valider)
    streamlit.cache_data.clear()
    yield
    streamlit.cache_data.clear()


def test_un_devin_qui_echoue_se_tait(lanceur, devin_qui_echoue):
    """LE GARDE-FOU. Quand le modèle échoue à sa porte de production,
    `predire` se rabat sur le composite, et l'app affichait ce classement
    de secours sous le nom du devin — avec, à côté, le bilan du modèle. La
    page mêlait deux classements sans le dire, et le second a une avance
    négative sur l'archive.

    Le devin se tait désormais à l'échéance qui échoue : ni météo, ni
    favori, ni piège des frais, mais son bilan, qui montre pourquoi. Et la
    fiche le dit au lieu d'accuser l'action d'avoir été trop peu échangée.
    """
    at = _app(lanceur)
    at.query_params["onglet"] = "action"
    at.query_params["valeur"] = "SNTS"
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    # Le titre de la carte, et non la phrase seule : la légende de la fiche
    # la cite aussi.
    assert _textes(at).count("<h3>Le devin se tait</h3>") == 2, \
        "chaque échéance qui échoue doit avoir sa carte « Le devin se tait »"
    assert not any("ne note que" in i.value for i in at.info), \
        "la fiche accuse l'action au lieu de dire que le devin se tait"

    at.session_state["onglet"] = "🔮 Prédictions"
    at.run()
    for horizon in HORIZONS_DE_L_APP:
        at.segmented_control(key="horizon").set_value(horizon).run()
        assert not at.exception, [str(e) for e in at.exception]
        assert any("le devin se tait" in w.value for w in at.warning), \
            f"échéance {horizon} : aucun avertissement d'échec"
        textes = _textes(at)
        assert "Bonnes réponses" in textes, "le bilan doit rester affiché"
        for absent in ("La météo du devin", "Le favori du devin",
                       "Le piège des frais", "Plutôt favorable"):
            assert absent not in textes, \
                f"échéance {horizon} : « {absent} » s'affiche alors que le " \
                "devin a échoué"
