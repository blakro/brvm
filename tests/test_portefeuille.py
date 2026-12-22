"""Le portefeuille : des totaux justes, et rien qui disparaisse en silence.

Le fichier que le lecteur redépose vient de l'extérieur. Une ligne écartée
sans un mot fausserait le total affiché, et personne n'irait recompter.

    pytest tests/test_portefeuille.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from brvm import portefeuille as pf  # noqa: E402

CONNUS = ["AAA", "BBB", "CCC"]
NAN = float("nan")


def _saisie(*lignes) -> pd.DataFrame:
    return pd.DataFrame(lignes, columns=pf.COLONNES)


def test_une_ligne_en_cours_de_saisie_est_ignoree_sans_bruit():
    lignes, rejets = pf.nettoyer(
        _saisie((None, NAN, NAN), ("AAA", NAN, NAN), ("BBB", 3, NAN)), CONNUS)
    assert lignes["ticker"].tolist() == ["BBB"] and rejets == []


@pytest.mark.parametrize("ligne, mot", [
    (("ZZZ", 1, 1), "inconnu"), (("AAA", -2, 1), "entier positif"),
    (("AAA", 0, 1), "entier positif"), (("AAA", 1.5, 1), "entier positif"),
    (("AAA", float("inf"), 1), "entier positif"),
])
def test_une_ligne_impossible_est_ecartee_et_signalee(ligne, mot):
    lignes, rejets = pf.nettoyer(_saisie(ligne), CONNUS)
    assert lignes.empty and len(rejets) == 1 and mot in rejets[0]


def test_un_prix_d_achat_impossible_ne_fait_pas_perdre_la_ligne():
    lignes, rejets = pf.nettoyer(_saisie(("AAA", 5, -10)), CONNUS)
    assert lignes["quantite"].tolist() == [5]
    assert lignes["prix_achat"].isna().all() and len(rejets) == 1


def test_deux_achats_de_la_meme_action_se_reunissent():
    """Au prix moyen pondéré par le nombre d'actions — et sans prix dès
    qu'un des deux manque : la moyenne des seuls prix connus serait celle
    d'un autre achat."""
    lignes, _ = pf.nettoyer(
        _saisie(("aaa ", 10, 100), ("BBB", 1, 5), ("AAA", 30, 200)), CONNUS)
    assert lignes["ticker"].tolist() == ["AAA", "BBB"]
    assert lignes["quantite"].tolist() == [40, 1]
    assert lignes["prix_achat"].iloc[0] == pytest.approx(175)
    lignes, _ = pf.nettoyer(_saisie(("AAA", 10, 100), ("AAA", 30, NAN)), CONNUS)
    assert lignes["quantite"].iloc[0] == 40 and lignes["prix_achat"].isna().all()


def _detail(*lignes, frais=0.015):
    return pf.evaluer(_saisie(*lignes), pd.Series({"AAA": 110.0, "BBB": 50.0}),
                      pd.Series({"AAA": 8.0}), frais)


def test_le_gain_paie_les_frais_des_deux_cotes():
    """Au prix d'achat, on perd : les frais ont été payés deux fois. Au
    « prix pour ne rien perdre » de la fiche, le gain est exactement nul."""
    detail = _detail(("AAA", 10, 110.0))
    assert detail["gain"].iloc[0] == pytest.approx(
        1100 * 0.985 - 1100 * 1.015)
    assert detail["gain"].iloc[0] < 0
    achat = 110.0 * (1 - 0.015) / (1 + 0.015)
    assert _detail(("AAA", 10, achat))["gain"].iloc[0] == pytest.approx(0)


def test_les_totaux_disent_ce_qu_ils_ne_comptent_pas():
    total = pf.resumer(_detail(("AAA", 10, 100.0), ("BBB", 20, NAN)))
    assert total["valeur"] == 2100
    assert total["gain"] == pytest.approx(1100 * 0.985 - 1000 * 1.015)
    assert total["gain_pct"] == pytest.approx(total["gain"] / 1015)
    assert total["sans_prix"] == 1
    assert total["dividendes"] == 80 and total["sans_dividende"] == ["BBB"]
    assert total["rendement"] == pytest.approx(80 / 2100)

    aucun = pf.resumer(_detail(("BBB", 20, NAN)))
    assert aucun["gain"] is None and aucun["gain_pct"] is None


def test_la_concentration():
    secteurs = pd.Series({"AAA": "Banques", "BBB": None})
    c = pf.concentration(_detail(("AAA", 10, NAN), ("BBB", 20, NAN)), secteurs)
    assert c["ligne"] == "AAA" and c["part_ligne"] == pytest.approx(11 / 21)
    assert c["ligne_lourde"] and not c["secteur_lourd"] and c["peu_de_societes"]
    assert set(c["par_secteur"].index) == {"Banques", "Secteur inconnu"}
    assert c["par_secteur"].sum() == pytest.approx(1)


def test_le_fichier_se_relit_a_l_identique():
    lignes = _saisie(("AAA", 1_234_567.0, 3500.5), ("BBB", 20.0, NAN))
    contenu = pf.vers_csv(lignes)
    assert b"1234567;3500,5" in contenu, "un grand nombre ne s'arrondit pas"
    relu, illisibles = pf.depuis_csv(contenu)
    pd.testing.assert_frame_equal(relu, lignes)
    assert illisibles == []


def test_un_fichier_ecrit_a_la_main_se_lit_aussi():
    texte = "Ticker,Quantite\naaa,12\n\nbbb,7\n"
    relu, _ = pf.depuis_csv(texte.encode())
    assert relu["ticker"].tolist() == ["AAA", "BBB"]
    assert relu["quantite"].tolist() == [12, 7]
    assert relu["prix_achat"].isna().all()
    # Un tableur français : accents en cp1252, milliers séparés.
    texte = "Symbole;Quantité;Prix d'achat\nAAA;1\u00a0200;3 500,5\n"
    relu, _ = pf.depuis_csv(texte.encode("cp1252"))
    assert relu.iloc[0].tolist() == ["AAA", 1200, 3500.5]


def test_un_nombre_illisible_est_signale():
    """Sans cela, `nettoyer` prendrait la case vide pour une ligne en cours
    de saisie, et la ligne disparaîtrait du total sans un mot."""
    relu, illisibles = pf.depuis_csv(b"symbole;nombre\nAAA;dix\nBBB;2\n")
    assert relu["ticker"].tolist() == ["BBB"]
    assert len(illisibles) == 1 and "AAA" in illisibles[0]


@pytest.mark.parametrize("contenu", [
    b"", b"\n\n", b"nom;age\nx;1\n", b"symbole;nombre\n",
    b"\x89PNG\r\n\x1a\n\x00\x00", b"symbole;nombre\n" + b"A;1\n" * 100_000,
], ids=["vide", "blanc", "autre_tableau", "entetes_seules", "image", "enorme"])
def test_un_fichier_qui_n_est_pas_un_portefeuille_est_refuse(contenu):
    with pytest.raises(ValueError):
        pf.depuis_csv(contenu)
