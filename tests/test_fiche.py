"""Les mesures de la fiche et de la comparaison.

Ce qu'on vérifie surtout : qu'une mesure REFUSE de se prononcer quand
l'historique manque. Un « sur un an » calculé sur trois mois a l'air d'un
vrai chiffre, et c'est ce qui le rend dangereux.

    pytest tests/test_fiche.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

from brvm import fiche  # noqa: E402

DATES = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2025-01-01", periods=300)]


def _cours(prix_par_ticker: dict[str, dict[int, float]],
           volume: float = 1_000_000.0) -> pd.DataFrame:
    """`{ticker: {indice de séance: prix}}` → une table de cours."""
    return pd.DataFrame([
        {"date": DATES[i], "ticker": t, "cloture": float(p),
         "volume_fcfa": volume}
        for t, serie in prix_par_ticker.items() for i, p in serie.items()])


def _variation(table: pd.DataFrame, ticker: str) -> float:
    return table.set_index("ticker")["variation"][ticker]


FONDAMENTAUX = pd.DataFrame(
    [("AAA", f"{a}-12-31", "dividende", v)
     for a, v in ((2023, 8.0), (2024, 10.0))]
    + [("BBB", "2023-12-31", "dividende", 5.0)],
    columns=["ticker", "date", "indicateur", "valeur"])


def test_variation_sur_une_periode_et_argent_cumule():
    cours = _cours({"AAA": {i: 100 + i for i in range(10)}})
    jour = fiche.variations(cours, 1)
    assert _variation(jour, "AAA") == pytest.approx(109 / 108 - 1)
    assert jour["volume_fcfa"].iloc[0] == 1_000_000

    semaine = fiche.variations(cours, 5)
    assert _variation(semaine, "AAA") == pytest.approx(109 / 104 - 1)
    assert semaine["volume_fcfa"].iloc[0] == 5_000_000, \
        "l'argent échangé d'une semaine est la somme de ses cinq séances"


def test_une_valeur_absente_la_veille_n_a_pas_varie_du_jour():
    """D'une séance à l'autre, aucun report : la dernière cotation connue
    remonte à deux séances, ce n'est pas une variation du jour. Sur une
    semaine, le dernier prix connu avant le départ fait foi."""
    cours = _cours({"AAA": dict.fromkeys(range(10), 100),
                    "BBB": {i: 50 + i for i in range(10) if i not in (4, 8)}})
    assert pd.isna(_variation(fiche.variations(cours, 1), "BBB"))
    assert _variation(fiche.variations(cours, 5), "BBB") \
        == pytest.approx(59 / 53 - 1)


def test_une_introduction_recente_n_a_pas_de_variation_annuelle():
    cours = _cours({"AAA": dict.fromkeys(range(300), 100),
                    "NEW": {i: i for i in range(280, 300)}})
    assert pd.isna(_variation(fiche.variations(cours, 250), "NEW"))
    # Un prix périmé, à plus de `REPORT_MAX` séances du départ, non plus.
    cours = _cours({"AAA": dict.fromkeys(range(60), 100),
                    "OLD": {0: 10, 59: 20}})
    assert pd.isna(_variation(fiche.variations(cours, 21), "OLD"))


def test_un_historique_trop_court_ne_donne_pas_de_variation():
    jour = fiche.variations(_cours({"AAA": {0: 100}}), 1)
    assert jour["variation"].isna().all()


def test_evolution_refuse_un_historique_trop_court():
    serie = _cours({"AAA": {i: 100 + i for i in range(22)}})
    assert fiche.evolution(serie, 21) == pytest.approx(121 / 100 - 1)
    assert fiche.evolution(serie, 22) is None
    assert fiche.evolution(_cours({"AAA": {0: 0, 1: 5}}), 1) is None


def test_la_plus_echangee_se_juge_un_jour_ordinaire():
    """Un seul bloc énorme ne rend pas une action facile à revendre."""
    cours = _cours({"CALME": dict.fromkeys(range(60), 10),
                    "BLOC": dict.fromkeys(range(60), 10)})
    bloc = cours["ticker"] == "BLOC"
    cours.loc[bloc, "volume_fcfa"] = 0.0
    cours.loc[bloc & (cours["date"] == DATES[30]), "volume_fcfa"] = 1e12
    assert fiche.plus_echangees(cours, 2) == ["CALME", "BLOC"]
    assert fiche.plus_echangees(cours, 5, parmi=["BLOC"]) == ["BLOC"]


def test_la_fiche_d_une_valeur():
    prix = {i: 100 for i in range(300)}
    prix[200] = 80        # une chute de 20 %, puis le retour
    cours = _cours({"AAA": prix, "BBB": dict.fromkeys(range(300), 50)})
    f = fiche.mesurer(cours, FONDAMENTAUX, "AAA", fiche.agitations(cours),
                      seuil_liquidite=1_000_000)
    assert f.prix == 100 and f.variation == 0
    assert (f.niveau_liquidite, f.seances_vides) == ("bon", 0)
    assert f.chute == pytest.approx(-0.20) and f.niveau_chute == "moyen"
    assert (f.haut_an, f.bas_an) == (100, 80)
    assert (f.dividende, f.exercice) == (10.0, "2024")
    assert f.rendement == pytest.approx(0.10)
    assert (f.annees_payees, f.annees_connues) == (2, 2)
    assert f.niveau_dividende == "bon"

    # Un dividende manquant n'est pas une régularité, même généreux.
    b = fiche.mesurer(cours, FONDAMENTAUX, "BBB", fiche.agitations(cours),
                      seuil_liquidite=1_000_000)
    assert b.rendement == pytest.approx(0.10)
    assert b.niveau_dividende == "moyen"


def test_la_fiche_ne_mesure_pas_ce_qu_elle_ne_peut_pas_mesurer():
    cours = _cours({"NEW": {0: 100, 1: 101}}, volume=0.0)
    f = fiche.mesurer(cours, FONDAMENTAUX, "NEW", pd.Series(dtype=float),
                      seuil_liquidite=1_000_000)
    assert f.agitation is None and f.niveau_agitation is None
    assert f.chute is None and f.haut_an is None
    assert f.niveau_liquidite == "attention" and f.seances_vides == 2
    assert f.dividende is None and f.niveau_dividende == "attention"
    assert fiche.mesurer(cours, FONDAMENTAUX, "ZZZ", pd.Series(dtype=float),
                         1.0) is None


def test_la_comparaison_part_du_meme_jour():
    """« NEW » n'est cotée que depuis la séance 290 : les deux courbes
    partent de là, à 100 000 toutes les deux."""
    cours = _cours({"AAA": {i: 100 + i for i in range(300)},
                    "NEW": {i: 10 for i in range(290, 300)}})
    valeurs = fiche.comparer(cours, ["AAA", "NEW"], 250)
    assert valeurs.index[0] == DATES[290]
    assert valeurs.iloc[0].tolist() == [100_000, 100_000]
    assert valeurs["AAA"].iloc[-1] == pytest.approx(100_000 * 399 / 390)
    # Seule, « AAA » remonte bien aux 250 séances demandées.
    assert len(fiche.comparer(cours, ["AAA"], 250)) == 251
    assert len(fiche.comparer(cours, ["AAA"])) == 300


def test_la_comparaison_reporte_un_jour_sans_cotation():
    cours = _cours({"AAA": dict.fromkeys(range(10), 100),
                    "BBB": {i: 50 + i for i in range(10) if i != 5}})
    valeurs = fiche.comparer(cours, ["AAA", "BBB"])
    assert len(valeurs) == 10 and not valeurs.isna().any().any()
    assert valeurs["BBB"].iloc[5] == valeurs["BBB"].iloc[4]


def test_une_comparaison_impossible_est_vide():
    cours = _cours({"AAA": {0: 100, 1: 100}, "BBB": {1: 10}})
    assert fiche.comparer(cours, ["AAA", "BBB"]).empty
    assert fiche.comparer(cours, ["ZZZ"]).empty
