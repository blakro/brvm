"""Les mesures montrées sur la fiche d'une action, et leur comparaison.

Ce module vivait dans `streamlit_app.py`, au milieu du HTML. Il en est sorti
le jour où un second onglet, « Comparer », a eu besoin des mêmes nombres :
deux copies d'un seuil finissent toujours par diverger, et une action
« facile à revendre » sur sa fiche doit l'être aussi dans le tableau qui la
compare à une autre.

Rien ici ne met en forme : les phrases restent dans l'app, les nombres et
les niveaux (« bon », « moyen », « attention », « info ») viennent d'ici.

UN HISTORIQUE INSUFFISANT DONNE None, JAMAIS UNE APPROXIMATION — la même
règle que `features.py`. Une société cotée depuis trois mois n'a pas
d'évolution sur un an, et la fiche doit le dire plutôt que d'en afficher une
qui commencerait à son introduction.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

SEANCES_PAR_AN = 250
# Combien de séances en arrière on accepte de chercher un prix de départ,
# quand la valeur n'a pas coté le jour exact où la période commence.
REPORT_MAX = 10


# --- Tout le marché -------------------------------------------------------

def variations(cours: pd.DataFrame, seances: int = 1,
               report: int = REPORT_MAX) -> pd.DataFrame:
    """Les valeurs de la dernière séance, avec leur variation sur la période.

    `volume_fcfa` est le total échangé sur la période, et non celui de la
    seule dernière séance : c'est ce que « argent échangé cette semaine »
    veut dire.

    D'UNE SÉANCE À L'AUTRE, AUCUN REPORT. La variation du jour se mesure
    contre la séance précédente ou ne se mesure pas : une valeur qui n'y
    cotait pas n'a pas « varié depuis hier ». Sur une semaine ou plus, le
    dernier prix connu dans les `report` séances qui précèdent fait un
    départ honnête ; au-delà, la variation reste vide.
    """
    dates = sorted(cours["date"].unique())
    jour = cours[cours["date"] == dates[-1]].copy()
    if len(dates) <= seances:
        jour["variation"] = float("nan")
        return jour
    repere = dates[-1 - seances]
    if seances == 1:
        depart = cours[cours["date"] == repere]
    else:
        plancher = dates[max(0, len(dates) - 1 - seances - report)]
        depart = cours[(cours["date"] <= repere) & (cours["date"] >= plancher)]
    precedent = jour["ticker"].map(
        depart.dropna(subset=["cloture"]).sort_values("date")
        .drop_duplicates("ticker", keep="last").set_index("ticker")["cloture"])
    jour["variation"] = jour["cloture"] / precedent.where(precedent > 0) - 1
    echange = (cours[cours["date"] > repere].groupby("ticker")["volume_fcfa"]
               .sum(min_count=1))
    jour["volume_fcfa"] = jour["ticker"].map(echange)
    return jour


def agitations(cours: pd.DataFrame) -> pd.Series:
    """Ampleur habituelle des mouvements d'une semaine, par valeur, sur un an."""
    dates_an = sorted(cours["date"].unique())[-(SEANCES_PAR_AN + 1):]
    an = cours[cours["date"].isin(dates_an)].sort_values("date")
    rendements = an.groupby("ticker")["cloture"].pct_change()
    return (rendements.groupby(an["ticker"]).std() * 5 ** 0.5).dropna()


def plus_echangees(cours: pd.DataFrame, combien: int,
                   parmi: list[str] | None = None,
                   fenetre: int = 60) -> list[str]:
    """Les valeurs les plus échangées un jour ordinaire, la première en tête.

    La MÉDIANE des séances, et non leur somme : un seul bloc de plusieurs
    milliards ferait passer pour liquide une valeur qui ne s'échange pas.
    """
    dates = sorted(cours["date"].unique())[-fenetre:]
    recents = cours[cours["date"].isin(dates)]
    if parmi is not None:
        recents = recents[recents["ticker"].isin(parmi)]
    medianes = recents.groupby("ticker")["volume_fcfa"].median().fillna(0)
    # Le symbole départage les ex æquo : le même ordre à chaque relance.
    ordre = medianes.reset_index().sort_values(
        ["volume_fcfa", "ticker"], ascending=[False, True])
    return ordre["ticker"].head(combien).tolist()


# --- Une valeur -----------------------------------------------------------

def evolution(serie: pd.DataFrame, seances: int) -> float | None:
    """L'évolution du prix sur `seances` séances de CETTE valeur, ou None."""
    if len(serie) <= seances:
        return None
    depart = float(serie["cloture"].iloc[-1 - seances])
    if not depart > 0:
        return None
    return float(serie["cloture"].iloc[-1]) / depart - 1


@dataclass(frozen=True)
class Fiche:
    """Tout ce que la fiche d'une action affiche, avant mise en phrases."""

    ticker: str
    date: str
    prix: float
    variation: float | None

    liquidite: float
    seances_vides: int
    seances_observees: int
    niveau_liquidite: str

    agitation: float | None
    agitation_typique: float | None
    niveau_agitation: str | None

    chute: float | None
    niveau_chute: str | None
    haut_an: float | None
    bas_an: float | None

    dividende: float | None
    exercice: str | None
    rendement: float | None
    annees_payees: int
    annees_connues: int
    niveau_dividende: str | None


def mesurer(cours: pd.DataFrame, fondamentaux: pd.DataFrame, ticker: str,
            agitations_: pd.Series, seuil_liquidite: float) -> Fiche | None:
    """La fiche d'une valeur, ou None si aucun prix n'est connu.

    `agitations_` vient de `agitations(cours)` : elle se calcule une fois
    pour tout le marché, et le niveau d'une valeur se lit contre la valeur
    typique.
    """
    serie = (cours[cours["ticker"] == ticker].dropna(subset=["cloture"])
             .sort_values("date"))
    if serie.empty:
        return None
    prix = float(serie["cloture"].iloc[-1])

    recents = serie.tail(60)
    connus = recents["volume_fcfa"].notna().any()
    liquidite = float(recents["volume_fcfa"].median()) if connus else 0.0
    vides = int((recents["volume_fcfa"].fillna(0) == 0).sum())
    if liquidite >= seuil_liquidite and vides / len(recents) < 0.10:
        niveau_liquidite = "bon"
    elif liquidite >= seuil_liquidite / 3:
        niveau_liquidite = "moyen"
    else:
        niveau_liquidite = "attention"

    agitation = agitations_.get(ticker)
    typique = niveau_agitation = None
    if agitation is None or pd.isna(agitation):
        agitation = None
    else:
        agitation = float(agitation)
        typique = float(agitations_.median())
        rapport = agitation / typique if typique else 1.0
        niveau_agitation = ("bon" if rapport < 0.8 else
                            "moyen" if rapport <= 1.3 else "attention")

    an = serie["cloture"].tail(SEANCES_PAR_AN + 1)
    chute = niveau_chute = haut = bas = None
    if len(an) >= 20:
        chute = float((an / an.cummax() - 1).min())
        niveau_chute = ("bon" if chute > -0.15 else
                        "moyen" if chute > -0.30 else "attention")
        haut, bas = float(an.max()), float(an.min())

    tous = fondamentaux[fondamentaux["indicateur"] == "dividende"]
    annees = int(tous["date"].nunique())
    siens = tous[tous["ticker"] == ticker].sort_values("date")
    payes = int((siens["valeur"] > 0).sum())
    dividende = exercice = rendement = niveau_dividende = None
    if payes:
        dividende = float(siens["valeur"].iloc[-1])
        exercice = str(siens["date"].iloc[-1])[:4]
        rendement = dividende / prix if prix > 0 else None
        niveau_dividende = ("bon" if payes == annees
                            and (rendement or 0) >= 0.05 else "moyen")
    elif annees:
        niveau_dividende = "attention"

    return Fiche(
        ticker=ticker, date=str(serie["date"].iloc[-1]), prix=prix,
        variation=evolution(serie, 1),
        liquidite=liquidite, seances_vides=vides,
        seances_observees=len(recents), niveau_liquidite=niveau_liquidite,
        agitation=agitation, agitation_typique=typique,
        niveau_agitation=niveau_agitation,
        chute=chute, niveau_chute=niveau_chute, haut_an=haut, bas_an=bas,
        dividende=dividende, exercice=exercice, rendement=rendement,
        annees_payees=payes, annees_connues=annees,
        niveau_dividende=niveau_dividende)


# --- Plusieurs valeurs ----------------------------------------------------

def comparer(cours: pd.DataFrame, tickers: list[str],
             seances: int | None = None,
             somme: float = 100_000.0) -> pd.DataFrame:
    """Ce que `somme` serait devenue dans chaque valeur, depuis le même jour.

    Une colonne par valeur, une ligne par séance. Prix seul : ni dividendes,
    ni frais.

    LE MÊME DÉPART POUR TOUTES. Si l'une n'est cotée que depuis trois mois,
    la comparaison entière commence à son introduction : partir de dates
    différentes comparerait des époques, pas des actions. L'appelant voit la
    date réelle dans l'index et peut le dire.
    """
    calendrier = sorted(cours["date"].unique())
    prix = (cours[cours["ticker"].isin(tickers)]
            .pivot_table(index="date", columns="ticker", values="cloture",
                         aggfunc="last")
            .reindex(calendrier).ffill())
    prix = prix.where(prix > 0)[[t for t in tickers if t in prix.columns]]
    if seances:
        prix = prix.iloc[-(seances + 1):]
    prix = prix.dropna()
    if len(prix) < 2 or prix.shape[1] == 0:
        return pd.DataFrame(columns=list(tickers), dtype=float)
    return somme * prix / prix.iloc[0]
