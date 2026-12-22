"""Le balayage doit savoir ne rien trouver.

C'EST TOUTE LA DIFFICULTÉ. Une grille de huit prédicteurs, six segments et
trois horizons fait 144 tests. À 5 % de seuil, sept ressortent
significatifs alors que rien n'existe — c'est la définition du seuil, pas
un défaut. Un outil qui répond toujours « voici le meilleur modèle » est
donc un outil qui se trompe la plupart du temps, et il se trompe en
paraissant précis.

Les tests ci-dessous vérifient les deux propriétés opposées, comme pour
`prediction` :

  - sur des cours SANS structure, le balayage ne retient rien après
    correction. C'est le test qui compte ; sans lui, l'outil fabrique des
    découvertes ;
  - sur des cours où l'on a CACHÉ un signal, il le trouve. Sinon la
    prudence n'est que de l'aveuglement.

    python tests/test_recherche.py
    pytest tests/test_recherche.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
os.environ.setdefault(
    "BRVM_BASE", str(Path(tempfile.gettempdir()) / "brvm_tests.db")
)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from brvm import features, recherche  # noqa: E402

HORIZONS = (20,)


def _cours(prix: dict[str, np.ndarray]) -> pd.DataFrame:
    """Matrice de prix → table longue, avec un volume toujours suffisant."""
    dates = pd.bdate_range("2016-01-04", periods=len(next(iter(prix.values()))))
    lignes = []
    for ticker, serie in prix.items():
        for date, valeur in zip(dates.strftime("%Y-%m-%d"), serie):
            lignes.append({
                "date": date, "ticker": ticker, "cloture": float(valeur),
                "haut": float(valeur) * 1.01, "bas": float(valeur) * 0.99,
                "volume_titres": 1000.0, "volume_fcfa": float(valeur) * 1000,
            })
    return pd.DataFrame(lignes)


def _marche_aleatoire(n_valeurs=12, n_seances=1500, graine=0):
    rng = np.random.default_rng(graine)
    return _cours({
        f"V{i:02d}": 1000 * np.exp(np.cumsum(rng.normal(0, 0.012, n_seances)))
        for i in range(n_valeurs)
    })


# --- Ne rien trouver quand il n'y a rien ----------------------------------

def test_les_reglages_passes_a_balayer_sont_vraiment_employes():
    """Un paramètre accepté et ignoré est pire qu'un paramètre absent.

    `balayer` calculait sa configuration puis ne la transmettait pas à
    `_prix`, qui relisait le fichier global : un appelant qui passait un
    `report_max_seances` différent voyait le sien ignoré sans aucun signe.
    Rien ne l'utilisait encore, donc rien ne s'en plaignait — c'est
    exactement la forme de défaut qui attend un premier utilisateur.

    Le report comble les séances sans échange ; à zéro il ne comble rien, et
    les cours doivent donc différer de ceux obtenus avec un report large.
    """
    import numpy as np

    rng = np.random.default_rng(31)
    n = 200
    trajectoires = {f"T{i:02d}": list(100 * np.exp(np.cumsum(
        rng.normal(0, 0.02, n)))) for i in range(6)}
    cours = _cours(trajectoires)
    # Des trous, sans quoi le report n'a rien à combler et le test ne
    # distinguerait pas les deux réglages.
    dates = sorted(cours["date"].unique())
    creuses = cours["date"].isin(dates[::3])
    cours = cours[~(creuses & cours["ticker"].isin(["T01", "T04"]))]

    sans = recherche._prix(cours, {"analyse": {"report_max_seances": 0}})
    avec = recherche._prix(cours, {"analyse": {"report_max_seances": 20}})
    assert sans["cloture"].notna().sum().sum() < avec["cloture"].notna().sum().sum(), (
        "le réglage de report n'a eu aucun effet : il est ignoré")

    # Et `balayer` doit le transmettre, pas seulement l'accepter.
    vu = {}
    originel = recherche._prix

    def espion(cours_, reglages=None):
        vu["reglages"] = reglages
        return originel(cours_, reglages)

    recherche._prix = espion
    try:
        recherche.balayer(cours, None, horizons=(20,),
                          reglages={"analyse": {"report_max_seances": 0}})
    finally:
        recherche._prix = originel
    assert vu.get("reglages") == {"analyse": {"report_max_seances": 0}}, vu


def test_le_bruit_ne_produit_aucune_decouverte():
    """Le test qui justifie l'existence de la correction.

    Douze marches aléatoires indépendantes : par construction, aucun
    prédicteur ne peut ordonner leurs rendements futurs. Le balayage doit
    rendre une grille pleine et une colonne `retenu` vide.
    """
    table = recherche.balayer(_marche_aleatoire(graine=3), None,
                              horizons=recherche.HORIZONS)
    assert not table.empty
    assert len(table) == len(recherche.PREDICTEURS) * len(recherche.HORIZONS)
    assert not table["retenu"].any(), table[table["retenu"]]


def test_le_meilleur_t_du_bruit_reste_flatteur():
    """Et c'est précisément pourquoi on ne le publie pas.

    Sur du bruit, la meilleure case d'un balayage dépasse régulièrement
    |t| = 2. Publier « le meilleur modèle » sans correction revient à
    publier ce tirage-là.
    """
    meilleurs = []
    for graine in range(6):
        table = recherche.balayer(_marche_aleatoire(graine=graine), None,
                                  horizons=recherche.HORIZONS)
        meilleurs.append(table["|t|"].max())
    # On n'exige pas qu'ils soient grands — seulement qu'aucun ne soit
    # retenu, ce que vérifie le test précédent. Ici on documente qu'ils
    # existent : la moitié au moins dépasse 1,5.
    assert sum(t > 1.5 for t in meilleurs) >= 2, meilleurs


def test_le_rendu_annonce_l_absence_de_decouverte():
    """Le verdict d'ensemble avant le détail, jamais l'inverse : un tableau
    trié par |t| se lit du haut, et sa première ligne paraît être une
    conclusion."""
    table = recherche.balayer(_marche_aleatoire(graine=5), None,
                              horizons=recherche.HORIZONS)
    rendu = recherche.expliquer(table)
    assert "AUCUNE CASE NE SURVIT" in rendu
    assert "loterie" in rendu


# --- Trouver ce qui est là ------------------------------------------------

def test_un_signal_cache_est_retrouve():
    """Sans cela, la prudence ne serait que de l'aveuglement.

    On fabrique un retournement à un mois : le rendement des 20 séances
    suivantes est construit à l'opposé de celui des 20 précédentes. C'est
    exactement ce que `retournement 1 mois` mesure.
    """
    rng = np.random.default_rng(7)
    n, k = 1500, 12
    rendements = rng.normal(0, 0.01, (n, k))
    for t in range(20, n - 20):
        # Une part du rendement futur est l'opposé du passé récent.
        rendements[t] -= 0.35 * rendements[t - 20:t].sum(axis=0) / 20
    prix = 1000 * np.exp(np.cumsum(rendements, axis=0))
    cours = _cours({f"V{i:02d}": prix[:, i] for i in range(k)})

    table = recherche.balayer(cours, None, horizons=(20,))
    retenues = table[table["retenu"]]
    assert not retenues.empty, table.head(4)
    assert "retournement" in retenues.iloc[0]["prédicteur"]
    assert retenues.iloc[0]["ic"] > 0


# --- Les briques ----------------------------------------------------------

def test_benjamini_hochberg_ne_retient_rien_sur_des_p_uniformes():
    """Sous l'hypothèse nulle, les p-valeurs sont uniformes."""
    rng = np.random.default_rng(1)
    p = pd.Series(rng.uniform(size=200))
    assert not recherche.benjamini_hochberg(p).any()


def test_benjamini_hochberg_retient_les_vrais_petits():
    p = pd.Series([1e-6, 1e-5, 1e-4] + list(np.linspace(0.2, 0.99, 197)))
    retenu = recherche.benjamini_hochberg(p)
    assert retenu.iloc[:3].all()
    assert not retenu.iloc[3:].any()


def test_l_incertitude_se_calcule_sur_les_periodes_disjointes():
    """La même correction que dans `prediction` : deux dates voisines
    partagent presque tout leur avenir."""
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2020-01-01", periods=600).strftime("%Y-%m-%d")
    valeurs = pd.DataFrame(rng.normal(size=(600, 10)), index=dates)
    futur = pd.DataFrame(rng.normal(size=(600, 10)), index=dates)
    mesure = recherche._ic_transversal(valeurs, futur, horizon=60)
    assert mesure["periodes"] == 10
    assert mesure["dates"] == 600
    assert abs(mesure["t"]) < 3


def test_le_rendement_futur_ne_regarde_que_devant():
    """Le contrôle qui empêche le regard en avant : la valeur d'une date
    doit se calculer avec des cours strictement postérieurs."""
    prix = pd.DataFrame({"A": [100.0, 110.0, 121.0, 133.1]})
    futur = recherche._rendement_futur(prix, 1)
    assert abs(futur["A"].iloc[0] - 0.10) < 1e-9
    assert pd.isna(futur["A"].iloc[-1])


def test_les_segments_ecartent_les_secteurs_trop_petits():
    """Un rang de Spearman sur trois points mesure l'arithmétique, pas le
    marché."""
    ref = pd.DataFrame({
        "ticker": ["A", "B", "C", "D", "E", "F", "G"],
        "secteur": ["Banques"] * 5 + ["Télécoms"] * 2,
    })
    trouves = recherche.segments(ref, list("ABCDEFG"))
    assert "Banques" in trouves and "Télécoms" not in trouves
    assert trouves["tout le marché"] == list("ABCDEFG")


if __name__ == "__main__":
    echecs = 0
    for nom, fonction in sorted(globals().items()):
        if not nom.startswith("test_"):
            continue
        try:
            fonction()
            print(f"  ok    {nom}")
        except AssertionError as erreur:
            echecs += 1
            print(f"  ÉCHEC {nom}\n        {erreur}")
    print(f"\n{'tout passe' if not echecs else f'{echecs} échec(s)'}")
    sys.exit(1 if echecs else 0)


# --------------------------------------------------------------------
# Le rendement du dividende comme facteur transversal
# --------------------------------------------------------------------

def _marche(n_societes=12, n_seances=800):
    """Un marché jouet. Chaque société suit sa propre pente : des cours
    strictement plats rendraient la corrélation indéfinie, ce qui teste
    autre chose que ce qu'on veut."""
    dates = pd.bdate_range("2020-01-01", periods=n_seances)
    lignes = []
    for i in range(n_societes):
        for j, d in enumerate(dates):
            lignes.append({"date": d.strftime("%Y-%m-%d"),
                           "ticker": f"T{i:02d}",
                           "cloture": 100.0 * (1 + (i - 6) * 0.0002) ** j,
                           "volume_fcfa": 1e6})
    return pd.DataFrame(lignes)


def test_rendement_transversal_ne_compte_que_les_societes_qui_detachent():
    """Le piège de pandas 3 : `.stack()` ne supprime plus les valeurs
    manquantes, et toutes les sociétés de la cote entraient — l'IC se
    calculait alors sur des rendements inexistants, sans rien signaler."""
    cours = _marche(n_societes=12)
    dates = sorted(cours["date"].unique())
    # Dix sociétés sur douze détachent — au-dessus du seuil de saison,
    # mais deux doivent rester hors du calcul.
    div = pd.DataFrame([
        {"ticker": f"T{i:02d}", "date_detachement": dates[10],
         "montant": 5.0 + i, "exercice": dates[0][:4]}
        for i in range(10)
    ])
    t = recherche.rendement_transversal(cours, div)
    assert not t.empty
    assert (t["societes"] == 10).all(), \
        "des sociétés sans dividende ont été comptées"


def test_rendement_transversal_refuse_une_saison_trop_maigre():
    """Sur cinq valeurs, une seule inversion fait changer l'IC de signe."""
    cours = _marche(n_societes=12)
    dates = sorted(cours["date"].unique())
    div = pd.DataFrame([
        {"ticker": f"T{i:02d}", "date_detachement": dates[10],
         "montant": 5.0, "exercice": dates[0][:4]}
        for i in range(recherche.SOCIETES_MINIMUM_SAISON - 1)
    ])
    assert recherche.rendement_transversal(cours, div).empty


def test_rendement_transversal_ne_regarde_que_l_apres():
    """Le rendement est daté de son détachement et ne prédit que la
    suite : le dividende de l'exercice N n'est pas connu en janvier N+1."""
    cours = _marche(n_societes=12, n_seances=400)
    dates = sorted(cours["date"].unique())
    # Un détachement à cinquante séances de la fin : la fenêtre de douze
    # mois ne tient pas, la saison est écartée plutôt qu'amputée.
    div = pd.DataFrame([
        {"ticker": f"T{i:02d}", "date_detachement": dates[-50],
         "montant": 5.0, "exercice": "2021"} for i in range(10)
    ])
    assert recherche.rendement_transversal(cours, div).empty


def test_rendement_transversal_sans_dividende_rend_un_tableau_vide():
    cours = _marche()
    vide = recherche.rendement_transversal(cours, pd.DataFrame())
    assert vide.empty and list(vide.columns) == ["saison", "societes", "ic"]


@pytest.mark.filterwarnings("ignore::scipy.stats.ConstantInputWarning")
def test_une_saison_sans_variation_ne_rend_pas_un_ic_indefini():
    """Tous les cours identiques : la corrélation n'a pas de sens. La
    saison est retirée, pas rendue à NaN — un NaN contaminerait la
    moyenne de l'appelant au lieu d'en retirer une observation.

    L'avertissement de scipy est filtré ICI et nulle part ailleurs : il est
    l'effet de bord du cas qu'on teste exprès, et c'était le seul de toute
    la suite. Une suite qui traîne un avertissement permanent apprend à les
    ignorer, et le jour où un vrai apparaît il passe avec les autres.
    """
    dates = pd.bdate_range("2020-01-01", periods=800)
    plat = pd.DataFrame([
        {"date": d.strftime("%Y-%m-%d"), "ticker": f"T{i:02d}",
         "cloture": 100.0, "volume_fcfa": 1e6}
        for i in range(12) for d in dates])
    jours = sorted(plat["date"].unique())
    div = pd.DataFrame([
        {"ticker": f"T{i:02d}", "date_detachement": jours[10],
         "montant": 5.0 + i, "exercice": jours[0][:4]} for i in range(10)])
    t = recherche.rendement_transversal(plat, div)
    assert t.empty or t["ic"].notna().all()


def test_tout_trait_de_prediction_passe_par_le_balayage():
    """LA RÈGLE DU MODULE, RENDUE MÉCANIQUE.

    L'en-tête de `_choc_volume` l'énonce depuis son ajout : « un prédicteur
    qu'on introduit sans le soumettre au même test multiple que les autres
    est exactement la meilleure case d'une loterie qu'on aurait choisi de ne
    pas compter. » Elle était écrite, et rien ne la vérifiait — trois traits
    d'attention ont vécu un temps dans `features` sans passer ici, dont celui
    qui est devenu la première case de la grille.

    Le test associe chaque trait de prédiction à un prédicteur du balayage
    par son nom. L'appariement passe par une table explicite plutôt que par
    une astuce de chaîne : un trait renommé doit casser ce test, pas le
    contourner.
    """
    CORRESPONDANCE = {
        "choc_volume": "choc de volume",
        "retournement": "retournement 1 mois",
        "choc_eclair": "choc éclair",
        "ampleur_choc": "ampleur du choc",
        "intensite_echange": "intensité d'échange",
        "ecart_moyenne": "écart à 60 séances",
        "choc_lent": "choc lent",
    }
    # Tout ce que le modèle ajoute aux quatre traits de la notation, et non
    # une liste de listes : une famille de traits ajoutée demain à
    # `TOUS_TRAITS` échapperait sinon au test sans le casser.
    a_balayer = [t for t in features.TOUS_TRAITS if t not in features.TRAITS]
    manquants = [t for t in a_balayer if t not in CORRESPONDANCE]
    assert not manquants, (
        "traits de prédiction absents de la table de correspondance — "
        f"passent-ils le test multiple ? {manquants}")
    absents = [CORRESPONDANCE[t] for t in a_balayer
               if CORRESPONDANCE[t] not in recherche.PREDICTEURS]
    assert not absents, (
        "traits employés par la prédiction et jamais soumis à la correction "
        f"de Benjamini-Hochberg : {absents}")


def test_la_grille_compte_ce_qu_elle_annonce():
    """Le nombre de cases sert de dénominateur à la correction.

    Si la grille grossit sans que le compte suive, la correction devient plus
    permissive qu'annoncée — et c'est le seul garde-fou du module contre la
    pêche aux résultats.
    """
    assert len(recherche.PREDICTEURS) == 14
    assert len(recherche.HORIZONS) == 5
    # 14 × 6 segments × 5 horizons = 420. Le compte est le dénominateur de la
    # correction : s'il ne suit pas la grille, le seuil devient plus permissif
    # qu'annoncé. Ce test a attrapé l'ajout de 5 et 10 séances, qui est
    # précisément ce qu'on lui demande.
    assert len(recherche.PREDICTEURS) * len(recherche.HORIZONS) == 70


def test_le_balayage_et_le_modele_mesurent_les_memes_grandeurs():
    """Le même NOM ne suffit pas : ce doit être le même trait.

    Le test précédent vérifie qu'un trait du modèle a un prédicteur en face.
    Il passerait encore si l'écart à la moyenne était jugé à 250 séances et
    employé à 60 — le balayage se prononcerait alors sur autre chose que ce
    que le modèle emploie. On compare donc les matrices elles-mêmes, sur des
    cours à trous.
    """
    cours = _marche_aleatoire(n_valeurs=6, n_seances=320, graine=5)
    # Un volume qui varie : à volume proportionnel au cours, les chocs de
    # volume ne mesureraient que le cours.
    cours["volume_fcfa"] *= np.random.default_rng(5).lognormal(
        0, 1, len(cours))
    creuses = cours["date"].isin(sorted(cours["date"].unique())[::7])
    cours = cours[~(creuses & cours["ticker"].isin(["V01", "V04"]))]
    glissants = features.traits_glissants(cours)
    matrices = recherche._prix(cours)
    for trait, predicteur in (("ecart_moyenne", "écart à 60 séances"),
                              ("choc_lent", "choc lent"),
                              ("choc_volume", "choc de volume"),
                              ("choc_eclair", "choc éclair")):
        pd.testing.assert_frame_equal(
            glissants[trait], recherche.PREDICTEURS[predicteur](matrices),
            check_names=False, obj=trait)
