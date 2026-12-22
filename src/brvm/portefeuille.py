"""Le portefeuille du lecteur : ce qu'il vaut, ce qu'il rapporte, ses risques.

RIEN N'EST ENREGISTRÉ, ET C'EST UN CHOIX. L'app n'écrit rien : ni base, ni
fichier, ni adresse. L'adresse surtout — l'onglet et la société y voyagent
pour qu'une fiche se partage par son lien, et y mettre aussi le portefeuille
l'enverrait à quiconque reçoit ce lien. Le lecteur garde donc le sien dans
un fichier CSV, qu'il télécharge et redépose lui-même.

Ce fichier revient de l'extérieur : `depuis_csv` le traite comme une saisie,
jamais comme une donnée sûre. Un symbole inconnu, une quantité négative ou
un prix illisible sont écartés ET SIGNALÉS ; une ligne qui disparaîtrait en
silence fausserait le total sans que personne ne le voie.
"""

from __future__ import annotations

import csv
import io

import pandas as pd

COLONNES = ["ticker", "quantite", "prix_achat"]
ENTETES = ["symbole", "nombre", "prix_achat_fcfa"]
TAILLE_MAX = 200_000  # octets : des milliers de lignes, et rien au-delà

# Les repères de diversification. Ce sont des conventions de prudence, pas
# des lois : elles ne prédisent rien, elles disent où l'on dépend d'un seul
# accident.
PART_LIGNE = 0.40
PART_SECTEUR = 0.60
SOCIETES_MIN = 5


def vide() -> pd.DataFrame:
    return pd.DataFrame({"ticker": pd.Series(dtype="object"),
                         "quantite": pd.Series(dtype="float64"),
                         "prix_achat": pd.Series(dtype="float64")})


def nettoyer(saisie: pd.DataFrame, connus) -> tuple[pd.DataFrame, list[str]]:
    """Les lignes utilisables, et ce qui a été écarté, en clair.

    Une ligne encore incomplète (action choisie, nombre pas encore tapé)
    n'est pas une erreur : elle est ignorée sans bruit. Deux lignes de la
    même action sont réunies, au prix d'achat moyen PONDÉRÉ par le nombre
    d'actions — et sans prix d'achat dès qu'une des deux n'en a pas, puisque
    la moyenne des seules lignes connues serait celle d'un autre achat.
    """
    connus = set(connus)
    rejets: list[str] = []
    gardees = []
    for ligne in saisie.reindex(columns=COLONNES).itertuples(index=False):
        ticker = ligne.ticker
        if ticker is None or pd.isna(ticker) or not str(ticker).strip():
            continue
        ticker = str(ticker).strip().upper()
        if ticker not in connus:
            rejets.append(f"« {ticker[:20]} » : symbole inconnu à la BRVM")
            continue
        quantite = pd.to_numeric(ligne.quantite, errors="coerce")
        if pd.isna(quantite):
            continue
        if not 0 < quantite < float("inf") or quantite != int(quantite):
            rejets.append(f"{ticker} : le nombre d'actions doit être un "
                          "nombre entier positif")
            continue
        achat = pd.to_numeric(ligne.prix_achat, errors="coerce")
        if pd.notna(achat) and not 0 < achat < float("inf"):
            rejets.append(f"{ticker} : prix d'achat illisible, ligne gardée "
                          "sans lui")
            achat = float("nan")
        gardees.append((ticker, float(quantite), float(achat)))
    if not gardees:
        return vide(), rejets
    lignes = pd.DataFrame(gardees, columns=COLONNES)
    lignes["cout"] = lignes["quantite"] * lignes["prix_achat"]
    reunies = lignes.groupby("ticker", sort=False).agg(
        quantite=("quantite", "sum"),
        cout=("cout", lambda c: c.sum(skipna=False))).reset_index()
    reunies["prix_achat"] = reunies["cout"] / reunies["quantite"]
    return reunies[COLONNES], rejets


def evaluer(lignes: pd.DataFrame, prix: pd.Series, dividendes: pd.Series,
            frais: float) -> pd.DataFrame:
    """Chaque ligne au prix du jour. `frais` : une fraction, par opération.

    `gain` est ce qui resterait en poche en revendant tout aujourd'hui, une
    fois payés les frais de l'achat ET ceux de la vente — la même convention
    que « prix pour ne rien perdre » sur la fiche d'une action. Une plus-value
    affichée hors frais annoncerait un gain sur une ligne qui en perd.
    """
    detail = lignes.copy()
    detail["prix"] = detail["ticker"].map(prix).astype(float)
    detail["valeur"] = detail["quantite"] * detail["prix"]
    total = detail["valeur"].sum()
    detail["poids"] = detail["valeur"] / total if total > 0 else float("nan")
    detail["cout"] = detail["quantite"] * detail["prix_achat"] * (1 + frais)
    detail["gain"] = detail["valeur"] * (1 - frais) - detail["cout"]
    detail["gain_pct"] = detail["gain"] / detail["cout"]
    detail["dividende_an"] = (detail["quantite"]
                              * detail["ticker"].map(dividendes).astype(float))
    return detail


def resumer(detail: pd.DataFrame) -> dict:
    """Les totaux. Le gain ne porte que sur les lignes au prix d'achat connu,
    et `sans_prix` dit combien n'en ont pas."""
    connues = detail.dropna(subset=["cout"])
    cout = float(connues["cout"].sum())
    gain = float(connues["gain"].sum())
    valeur = float(detail["valeur"].sum())
    dividendes = float(detail["dividende_an"].sum(skipna=True))
    return {
        "valeur": valeur,
        "gain": gain if len(connues) else None,
        "gain_pct": gain / cout if cout > 0 else None,
        "sans_prix": len(detail) - len(connues),
        "dividendes": dividendes,
        "rendement": dividendes / valeur if valeur > 0 else None,
        "sans_dividende": detail.loc[~(detail["dividende_an"] > 0),
                                     "ticker"].tolist(),
    }


def concentration(detail: pd.DataFrame, secteurs: pd.Series) -> dict:
    """De quoi dépend ce portefeuille : sa plus grosse ligne, son plus gros
    secteur, et si l'une ou l'autre dépasse les repères de prudence."""
    grosse = detail.sort_values("poids", ascending=False).iloc[0]
    noms = detail["ticker"].map(secteurs).fillna("Secteur inconnu")
    par_secteur = (detail.groupby(noms)["poids"].sum()
                   .sort_values(ascending=False))
    return {
        "societes": len(detail),
        "ligne": str(grosse["ticker"]),
        "part_ligne": float(grosse["poids"]),
        "ligne_lourde": bool(grosse["poids"] > PART_LIGNE),
        "secteur": str(par_secteur.index[0]),
        "part_secteur": float(par_secteur.iloc[0]),
        "secteur_lourd": bool(par_secteur.iloc[0] > PART_SECTEUR),
        "peu_de_societes": len(detail) < SOCIETES_MIN,
        "par_secteur": par_secteur,
    }


def vers_csv(lignes: pd.DataFrame) -> bytes:
    """Le fichier que le lecteur garde : point-virgule et virgule décimale,
    comme l'attend un tableur réglé en français."""
    def nombre(valeur) -> str:
        if pd.isna(valeur):
            return ""
        return f"{valeur:.2f}".rstrip("0").rstrip(".").replace(".", ",")

    texte = "\n".join(
        [";".join(ENTETES)]
        + [f"{ligne.ticker};{nombre(ligne.quantite)};{nombre(ligne.prix_achat)}"
           for ligne in lignes.itertuples()]) + "\n"
    # L'indicateur UTF-8 en tête : sans lui, Excel lit les accents de travers.
    return texte.encode("utf-8-sig")


def _nombre(texte: str) -> float:
    """« 1 250,5 », « 1250.5 » ou vide. Illisible → NaN."""
    # `split` coupe aussi sur les espaces insécables d'un tableur français.
    propre = "".join(str(texte).split()).replace(",", ".")
    try:
        return float(propre)
    except ValueError:
        return float("nan")


def depuis_csv(contenu: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Relit un fichier de `vers_csv`, ou un tableau qui lui ressemble.

    Rend les lignes et ce qui n'a pas pu être lu. Un nombre d'actions
    illisible se signale ICI : plus loin, `nettoyer` prendrait la case vide
    pour une ligne en cours de saisie et l'ignorerait sans un mot.

    Accepte le point-virgule et la virgule comme séparateurs, et retrouve les
    colonnes par leur nom. Lève ValueError, avec une phrase affichable, quand
    le fichier n'est pas un portefeuille.
    """
    if len(contenu) > TAILLE_MAX:
        raise ValueError("ce fichier est trop gros pour être un portefeuille")
    try:
        texte = contenu.decode("utf-8-sig")
    except UnicodeDecodeError:
        texte = contenu.decode("cp1252", errors="replace")
    premiere = texte.partition("\n")[0]
    separateur = ";" if ";" in premiere else ","
    try:
        rangees = [r for r in csv.reader(io.StringIO(texte),
                                         delimiter=separateur) if any(r)]
    except csv.Error as erreur:
        raise ValueError("ce fichier n'est pas un tableau CSV") from erreur
    if not rangees:
        raise ValueError("ce fichier est vide")
    entetes = [e.strip().lower() for e in rangees[0]]

    def colonne(*candidats: str) -> int | None:
        return next((entetes.index(c) for c in candidats if c in entetes), None)

    i_ticker = colonne("symbole", "ticker")
    i_nombre = colonne("nombre", "quantite", "quantité")
    i_achat = colonne("prix_achat_fcfa", "prix_achat", "prix d'achat")
    if i_ticker is None or i_nombre is None:
        raise ValueError("il faut au moins les colonnes « symbole » et "
                         "« nombre »")

    def cellule(rangee: list[str], i: int | None) -> str:
        return rangee[i] if i is not None and i < len(rangee) else ""

    if len(rangees) < 2:
        raise ValueError("ce fichier ne contient aucune ligne")
    lignes, illisibles = [], []
    for r in rangees[1:]:
        ticker = cellule(r, i_ticker).strip().upper()
        nombre = _nombre(cellule(r, i_nombre))
        if pd.isna(nombre):
            illisibles.append(f"{ticker[:20] or 'une ligne sans symbole'} : "
                              "nombre d'actions illisible")
            continue
        lignes.append((ticker, nombre, _nombre(cellule(r, i_achat))))
    return (pd.DataFrame(lignes, columns=COLONNES) if lignes else vide(),
            illisibles)
