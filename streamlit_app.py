"""BRVM — la bourse d'Afrique de l'Ouest, expliquée simplement.

Point d'entrée de Streamlit Community Cloud. L'app ne lit que les CSV
versionnés du dépôt (`data/`) et, sur demande, la cote du jour sur
brvm.org. Elle n'écrit rien.

Sept onglets, pensés pour quelqu'un qui veut le maximum d'informations
avant d'acheter ou de vendre une action :

1. Aujourd'hui  — ce qui s'est passé à la dernière séance, ou sur la
                  semaine, le mois, les six mois ou l'année ;
2. Une action   — la fiche d'une société, avec une liste de vérifications
                  avant d'acheter ou de vendre et un simulateur de frais ;
3. Comparer     — deux à quatre actions côte à côte, mêmes mesures ;
4. Portefeuille — ce que valent les actions du lecteur, ce qu'elles
                  rapportent, et de quoi elles dépendent. Rien n'est
                  enregistré : voir `brvm.portefeuille` ;
5. Prédictions  — le modèle de `prediction.py`, présenté sans exagération :
                  ce qu'il prévoit pour le mois et le trimestre qui
                  viennent, combien de fois il a eu raison, et pourquoi
                  les frais mangent son avance ;
6. Dividendes   — ce qui rapporte vraiment sur ce marché, et quand ;
7. Comprendre   — un guide pour débuter, les règles, un glossaire.

Les analyses plus poussées (classement, backtest, seuil de frais)
restent en ligne de commande : `brvm --help`.
"""

from __future__ import annotations

import html
import unicodedata

import altair as alt
import pandas as pd
import streamlit as st

from brvm import (db, fiche, fractionnement, pedagogie, portefeuille,
                  prediction, qualite)
from brvm.config import DEFAUTS, charger
from brvm.ingestion import brvm_org

st.set_page_config(page_title="BRVM — la bourse expliquée simplement",
                   page_icon="📈", layout="wide")


# --- Couleurs -------------------------------------------------------------

def _sombre() -> bool:
    """Thème actif côté navigateur, si Streamlit sait le dire."""
    try:
        return getattr(st.context.theme, "type", "light") == "dark"
    except Exception:  # noqa: BLE001 — hors runtime, ou version ancienne
        return False


SOMBRE = _sombre()

# Hausse et baisse gardent toujours une flèche ▲ ▼ à côté de la couleur :
# un lecteur qui confond le vert et le rouge lit quand même le sens.
HAUSSE, BAISSE, STABLE = "#10b981", "#f43f5e", "#94a3b8"
VIOLET, BLEU, CYAN, ORANGE, ROSE, AMBRE, TURQUOISE = (
    "#8b5cf6", "#3b82f6", "#06b6d4", "#f97316", "#ec4899", "#f59e0b",
    "#14b8a6")

if SOMBRE:
    FOND, SURFACE, ENCRE, DOUX = "#0b1020", "#141a2e", "#f1f5f9", "#a3b0c5"
    BORDURE = "rgba(255,255,255,0.10)"
else:
    FOND, SURFACE, ENCRE, DOUX = "#f6f7fb", "#ffffff", "#0f172a", "#54627a"
    BORDURE = "rgba(15,23,42,0.10)"

# UNE COULEUR QUI SE VOIT N'EST PAS UNE COULEUR QUI SE LIT. Les teintes vives
# ci-dessus vont bien à une barre ou à un liseré ; en texte sur fond blanc, le
# vert de hausse n'avait que 2,5 de contraste et l'ambre 2,2, quand il en faut
# 4,5 pour être lu sans effort. Chaque teinte a donc une encre du même ton,
# foncée en mode clair, claire en mode sombre. Voir `_encre`.
ENCRES = ({HAUSSE: "#34d399", BAISSE: "#fb7185", STABLE: "#cbd5e1",
           VIOLET: "#a78bfa", BLEU: "#60a5fa", CYAN: "#22d3ee",
           ORANGE: "#fb923c", ROSE: "#f472b6", AMBRE: "#fbbf24",
           TURQUOISE: "#2dd4bf", "#6366f1": "#a5b4fc"} if SOMBRE else
          {HAUSSE: "#047857", BAISSE: "#be123c", STABLE: "#475569",
           VIOLET: "#6d28d9", BLEU: "#1d4ed8", CYAN: "#0e7490",
           ORANGE: "#c2410c", ROSE: "#be185d", AMBRE: "#a14308",
           TURQUOISE: "#0f766e", "#6366f1": "#4338ca"})

# Les dégradés des cartes colorées, sous un texte blanc : les deux bouts
# passent 4,5 de contraste. Les anciens finissaient sur un vert et un orange
# clairs où la fin des phrases s'effaçait.
D_BLEU, D_VERT, D_ROUGE = (("#1d4ed8", "#0e7490"), ("#047857", "#0f766e"),
                           ("#9f1239", "#e11d48"))
D_VIOLET, D_ORANGE, D_CYAN = (("#6d28d9", "#be185d"), ("#c2410c", "#a14308"),
                              ("#0e7490", "#0f766e"))

# Les courbes de l'onglet Comparer, dans cet ordre. Vérifiées par le calcul,
# dans les deux modes : distinctes deux à deux, y compris pour un lecteur qui
# confond le rouge et le vert, et à plus de 3 de contraste sur le fond.
COURBES = (["#8b5cf6", "#ea580c", "#0891b2", "#db2777"] if SOMBRE else
           ["#7c3aed", "#ea580c", "#0891b2", "#be185d"])

SECTEURS = {
    "Services Financiers": ("🏦", "#6366f1"),
    "Télécommunications": ("📡", CYAN),
    "Consommation de Base": ("🛒", AMBRE),
    "Consommation Discrétionnaire": ("🛍️", ROSE),
    "Industriels": ("🏭", VIOLET),
    "Energie": ("⚡", ORANGE),
    "Services Publics": ("💡", TURQUOISE),
}

# Les niveaux d'un point de la fiche « avant d'acheter » : une couleur ET
# un symbole, pour ne jamais confier le sens à la couleur seule.
NIVEAUX = {
    "bon": ("✅", HAUSSE, "Point fort"),
    "moyen": ("🟡", AMBRE, "Correct"),
    "attention": ("⚠️", BAISSE, "Vigilance"),
    "info": ("ℹ️", BLEU, "À savoir"),
}

# Frais d'un passage (achat OU vente) : courtage et commissions, plus
# l'écart entre le prix affiché et le prix obtenu. Mêmes valeurs que la
# configuration du backtest — environ 3 % pour un aller-retour.
FRAIS_PAR_SENS = (float(DEFAUTS["backtest"]["frais_pourcent"])
                  + float(DEFAUTS["backtest"]["impact_pourcent"]))
SEUIL_LIQUIDITE = float(DEFAUTS["analyse"]["volume_median_min_fcfa"])
LIMITE_SEANCE = 0.075

# Les deux échéances de la météo du devin, en séances (environ 250 par an).
# Le modèle est RÉENTRAÎNÉ pour chacune, sur le rendement des 20 ou des 60
# séances suivantes : rebaptiser « le mois qui vient » sa prévision à cinq
# séances serait annoncer ce qu'elle ne mesure pas.
#
# PAS LA SEMAINE, ALORS QUE C'EST LÀ QUE LE MODÈLE ORDONNE LE MIEUX LA COTE.
# La configuration garde cinq séances pour la ligne de commande, où la
# question est « à quel horizon prévoit-il le mieux ? ». L'app s'adresse à
# quelqu'un qui va acheter, et une météo de la semaine l'invite à passer un
# ordre par semaine : c'est la cadence que les frais punissent le plus. Aux
# deux échéances affichées, le modèle tient encore — 53 bonnes réponses sur
# 100, neuf et huit années sur dix au-dessus de la pièce —, mais l'avance de ses
# favorites n'est plus démontrée au trimestre, ce que l'onglet Prédictions
# et la fiche d'une action disent quand c'est le cas.
#
# Les deux rendements du piège des frais sont les seuls chiffres de l'onglet
# qui ne se recalculent pas : un rejeu coûte plusieurs minutes. Rejeu du
# modèle de CETTE échéance, ses favorites rachetées à la même cadence, prix
# seul, écart annuel contre le marché en moyenne sur plusieurs calendriers
# décalés, sans frais puis à 1,50 % par sens :
#
#     échéance          calendriers   sans frais   1,50 % par sens
#      5 (semaine)           5          +10,1 %        -35,0 %
#     20 (mois)              7           +5,2 %        -12,5 %
#     60 (trimestre)         6           +3,9 %         -3,4 %
#
# Archive arrêtée au 21 décembre 2026, modèle à onze traits. À REFAIRE CHAQUE
# FOIS QUE LE MODÈLE CHANGE : avant les deux traits de fond, la même archive
# rendait +4,7 / -14,4 % au mois et +2,4 / -4,6 % au trimestre. Les commandes
# qui refont chaque ligne sont dans docs/technique.md.
HORIZONS = {
    20: {"bouton": "🗓️ Le mois qui vient", "mots": "le mois qui vient",
         "unite": "mois", "unites": "mois", "un": "un mois",
         "sans_frais": 0.0515, "avec_frais": -0.1250},
    60: {"bouton": "🔭 Le trimestre qui vient",
         "mots": "le trimestre qui vient",
         "unite": "trimestre", "unites": "trimestres", "un": "un trimestre",
         "sans_frais": 0.0392, "avec_frais": -0.0339},
}
HORIZON_DEFAUT = 20
ARCHIVE_DU_REJEU = "21 décembre 2026"


def _secteur(nom) -> tuple[str, str]:
    return SECTEURS.get(nom, ("🏢", BLEU))


# Où couper un nom de secteur trop long pour sa carte. Sept cartes côte à
# côte laissent une douzaine de lettres par ligne, et le navigateur coupait
# « Télécommunicatio / ns » là où le mot débordait, sans trait d'union. Une
# césure conditionnelle (U+00AD) ne se voit que si la ligne casse, et la
# fait casser à une syllabe, avec son tiret. Seulement les mots qui ne
# tiennent pas seuls sur une ligne : le navigateur remplit chaque ligne au
# plus loin, et une césure dans « Financiers » donnait « Services Finan- /
# ciers » là où « Services / Financiers » tenait.
CESURES = {"Télécommunications": "Télé­commu­nications",
           "Consommation": "Consom­mation",
           "Discrétionnaire": "Discré­tionnaire"}


def _cesure(nom: str) -> str:
    return " ".join(CESURES.get(mot, mot) for mot in nom.split(" "))


def _encre(couleur: str) -> str:
    """La version lisible d'une teinte vive, pour écrire avec."""
    return ENCRES.get(couleur, couleur)


def _rgba(couleur: str, alpha: float) -> str:
    c = couleur.lstrip("#")
    r, v, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{v},{b},{alpha})"


def _sens(valeur) -> int:
    if valeur is None or pd.isna(valeur) or valeur == 0:
        return 0
    return 1 if valeur > 0 else -1


def _couleur(valeur) -> str:
    return {1: HAUSSE, -1: BAISSE, 0: STABLE}[_sens(valeur)]


def _fleche(valeur) -> str:
    return {1: "▲", -1: "▼", 0: "●"}[_sens(valeur)]


def _texte(valeur, defaut: str = "") -> str:
    """Une cellule en texte sûr : NaN devient `defaut`, pas « nan »."""
    return defaut if valeur is None or pd.isna(valeur) else html.escape(str(valeur))


def _pastille(valeur) -> str:
    """« ▲ +2,1 % » dans une pastille colorée."""
    c = _couleur(valeur)
    return (f'<span class="pastille" style="background:{_rgba(c, .14)};'
            f'color:{_encre(c)}">{_fleche(valeur)} '
            f'{pedagogie.pourcentage(valeur, signe=_sens(valeur) != 0)}</span>')


def _pct(valeur, signe: bool = False) -> str:
    return pedagogie.pourcentage(valeur, signe=signe)


def _part(valeur: float) -> str:
    """« 40 % » : un repère ou une part arrondie, sans décimale inutile."""
    return f"{valeur:.0%}".replace("%", "\u202f%")


# --- Habillage ------------------------------------------------------------

# Le rose foncé des dégradés, le même dans les deux modes : il porte du blanc.
ENCRE_ROSE = "#be185d"


def _habiller() -> None:
    st.markdown(f"""<style>
@property --n {{ syntax: '<integer>'; initial-value: 0; inherits: false; }}

.stApp {{
  background:
    radial-gradient(900px 500px at 0% 0%, {_rgba(VIOLET, .12)}, transparent 60%),
    radial-gradient(900px 500px at 100% 0%, {_rgba(CYAN, .12)}, transparent 60%),
    radial-gradient(900px 600px at 50% 100%, {_rgba(ROSE, .08)}, transparent 60%),
    {FOND};
  background-attachment: fixed;
}}
.block-container {{ padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1280px; }}
/* Le bandeau blanc de Streamlit coupait le dégradé de la page. */
[data-testid="stHeader"] {{ background: {_rgba(FOND, .72)}; backdrop-filter: blur(10px); }}

/* --- Animations ------------------------------------------------------- */
@keyframes monte {{ from {{ opacity: 0; transform: translateY(18px); }}
                    to {{ opacity: 1; transform: none; }} }}
@keyframes degrade {{ 0% {{ background-position: 0% 50%; }}
                      50% {{ background-position: 100% 50%; }}
                      100% {{ background-position: 0% 50%; }} }}
@keyframes flotte {{ 0%,100% {{ transform: translateY(0); }}
                     50% {{ transform: translateY(-8px); }} }}
@keyframes pousse {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes pouls {{ 0% {{ box-shadow: 0 0 0 0 {_rgba(HAUSSE, .6)}; }}
                    70% {{ box-shadow: 0 0 0 10px {_rgba(HAUSSE, 0)}; }}
                    100% {{ box-shadow: 0 0 0 0 {_rgba(HAUSSE, 0)}; }} }}
@keyframes compte {{ from {{ --n: 0; }} to {{ --n: var(--cible); }} }}
@keyframes brille {{ from {{ left: -60%; }} to {{ left: 130%; }} }}
@keyframes tourne {{ 0% {{ transform: rotateY(0); }} 100% {{ transform: rotateY(360deg); }} }}
@keyframes lueur {{ 0%,100% {{ filter: drop-shadow(0 0 6px {_rgba(VIOLET, .6)}); }}
                    50% {{ filter: drop-shadow(0 0 22px {_rgba(CYAN, .9)}); }} }}
@keyframes glisse {{ from {{ left: 50%; }} to {{ left: var(--pos); }} }}

.anime {{ animation: monte .6s cubic-bezier(.2,.8,.2,1) both; }}
.d1 {{ animation-delay: .05s; }} .d2 {{ animation-delay: .12s; }}
.d3 {{ animation-delay: .19s; }} .d4 {{ animation-delay: .26s; }}
.d5 {{ animation-delay: .33s; }} .d6 {{ animation-delay: .40s; }}
.d7 {{ animation-delay: .47s; }}

/* LA VALEUR FINALE EST LA VALEUR DE BASE ; l'animation ne fait que partir
   de zéro. Quand le système demande « moins de mouvement », la règle du bas
   coupe l'animation : `--n` gardait alors sa valeur initiale, et l'accueil
   annonçait « 0 actions en hausse » au-dessus d'une barre qui en comptait 9,
   l'onglet Prédictions « 0 année au-dessus de 50 % » à côté d'un graphique
   qui en montrait 9. */
.compteur {{ --n: var(--cible); counter-reset: n var(--n);
            animation: compte 1.4s cubic-bezier(.2,.8,.2,1) forwards; }}
.compteur::after {{ content: counter(n); }}
/* Lu par les lecteurs d'écran, invisible à l'œil : le chiffre qui défile
   est un dessin, celui-ci est le texte. */
.lecteur {{ position: absolute; width: 1px; height: 1px; padding: 0;
           margin: -1px; overflow: hidden; clip: rect(0 0 0 0);
           white-space: nowrap; border: 0; }}

/* --- Bandeau d'accueil ------------------------------------------------ */
.bandeau {{
  position: relative; overflow: hidden; border-radius: 24px;
  padding: 1.8rem 2rem; color: #fff;
  background: linear-gradient(120deg, #6d28d9, #1d4ed8, #0e7490, #be185d, #6d28d9);
  background-size: 300% 300%; animation: degrade 14s ease infinite;
  box-shadow: 0 20px 45px -20px {_rgba(VIOLET, .7)}; margin-bottom: 1rem;
}}
.bandeau::after {{
  content: ""; position: absolute; top: 0; bottom: 0; width: 40%;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,.18), transparent);
  transform: skewX(-20deg); animation: brille 6s ease-in-out infinite;
}}
.bandeau h1 {{ color: #fff !important; font-size: 2.1rem !important;
              font-weight: 800 !important; margin: 0 !important;
              padding: 0 !important; letter-spacing: -.02em; }}
.bandeau p {{ margin: .35rem 0 0; opacity: .92; font-size: 1.02rem; }}
.bandeau .emoji {{ font-size: 3rem; display: inline-block;
                  animation: flotte 3.5s ease-in-out infinite; }}
.puce {{ display: inline-flex; align-items: center; gap: .4rem;
        background: rgba(255,255,255,.18); backdrop-filter: blur(6px);
        border: 1px solid rgba(255,255,255,.25); border-radius: 999px;
        padding: .28rem .8rem; font-size: .82rem; font-weight: 600;
        margin: .8rem .4rem 0 0; }}
.point-direct {{ width: 9px; height: 9px; border-radius: 50%;
                background: #34d399; animation: pouls 1.8s infinite; }}

/* --- La grille --------------------------------------------------------
   Toutes les cartes d'une rangée ont la même hauteur, et leur nombre par
   ligne suit la largeur de l'écran. Les colonnes de Streamlit ne font ni
   l'un ni l'autre : une carte plus bavarde dépassait de ses voisines, et sur
   un téléphone tout s'empilait — sept secteurs, sept écrans.

   La marge du bas compense le `-1rem` que Streamlit retire sous chaque bloc
   de texte ; sans elle, la légende qui suit se collait sous les cartes. */
.grille {{ display: grid; gap: 1rem; margin-bottom: 1rem;
          grid-template-columns: repeat(var(--mode), minmax(min(100%, var(--mini)), 1fr)); }}
.grille > div {{ min-width: 0; }}
.bloc {{ margin-bottom: 1rem; }}
.cellule {{ display: flex; flex-direction: column; }}
.cellule > .carte {{ flex: 1; height: auto; }}

/* --- Cartes ----------------------------------------------------------- */
.carte {{
  background: {SURFACE}; border: 1px solid {BORDURE}; border-radius: 20px;
  padding: 1.1rem 1.25rem; height: 100%; color: {ENCRE};
  box-shadow: 0 10px 30px -18px rgba(15,23,42,.35);
  transition: transform .25s ease, box-shadow .25s ease;
}}
.carte:hover {{ transform: translateY(-4px);
               box-shadow: 0 18px 40px -18px rgba(15,23,42,.45); }}
.stat {{ color: #fff; border: none; position: relative; overflow: hidden; }}
/* L'icône en haut, à droite du libellé : en bas, elle passait sous la fin
   de la note et la brouillait. */
.stat .icone {{ position: absolute; right: .8rem; top: .55rem;
               font-size: 1.7rem; opacity: .55; }}
.stat .label, .stat .valeur, .stat .note {{ position: relative; z-index: 1; }}
.stat .label {{ font-size: .78rem; font-weight: 700; text-transform: uppercase;
               letter-spacing: .06em; opacity: .95; padding-right: 2.2rem; }}
.stat {{ --taille: 1.85rem; container-type: inline-size; }}
.stat .valeur {{ font-size: var(--taille); font-weight: 800; line-height: 1.15;
                letter-spacing: -.02em; margin-top: .2rem; }}
/* LE CHIFFRE TIENT SUR UNE LIGNE, QUELLE QUE SOIT LA CARTE. « +302 554 FCFA »
   se coupait en « FCF » et « A » sur une carte étroite. La taille suit donc la
   largeur de la carte et la longueur du texte : un caractère de cette police
   occupe environ 0,57 fois sa hauteur. */
@supports (width: 1cqi) {{
  .stat .valeur {{ font-size: min(var(--taille),
                                  calc(100cqi / (var(--lettres) * .57)));
                  white-space: nowrap; }}
}}
.stat .note {{ font-size: .82rem; opacity: .95; margin-top: .25rem; line-height: 1.4; }}

.titre {{ font-size: 1.25rem; font-weight: 800; color: {ENCRE};
         margin: 1.8rem 0 .8rem; display: flex; align-items: center; gap: .5rem; }}
.titre .barre {{ width: 6px; height: 1.3rem; border-radius: 4px;
                background: linear-gradient(180deg, {VIOLET}, {CYAN}); }}
.sous {{ color: {DOUX}; font-size: .95rem; margin: -.5rem 0 1rem; }}

.pastille {{ display: inline-block; padding: .18rem .6rem; border-radius: 999px;
            font-weight: 700; font-size: .85rem; white-space: nowrap; }}

.ligne {{ display: flex; align-items: center; gap: .75rem; padding: .6rem .2rem;
         border-bottom: 1px dashed {BORDURE}; }}
.ligne:last-child {{ border-bottom: none; }}
.rang {{ width: 2rem; height: 2rem; border-radius: 50%; display: grid;
        place-items: center; font-weight: 800; flex: 0 0 auto; }}
.nom {{ flex: 1; min-width: 0; }}
.nom b, .carte b, .carte h4 {{ font-weight: 700 !important; }}
.nom b {{ color: {ENCRE}; }}
.nom small {{ color: {DOUX}; display: block; white-space: nowrap;
             overflow: hidden; text-overflow: ellipsis; }}
.jauge {{ height: 10px; border-radius: 999px; background: {_rgba(STABLE, .2)};
         overflow: hidden; display: flex; }}
.jauge > div {{ height: 100%; transform-origin: left;
               animation: pousse 1.1s cubic-bezier(.2,.8,.2,1) both; }}

.secteur {{ border-top: 5px solid; text-align: center; }}
.secteur .emo {{ font-size: 1.9rem; }}
.secteur .nomsec {{ font-size: .78rem; font-weight: 700; color: {DOUX};
                   min-height: 2.4em; line-height: 1.2; margin: .2rem 0;
                   hyphens: manual; }}

.meteo {{ display: flex; align-items: center; gap: 1.1rem; }}
.meteo .emoji {{ font-size: 3.6rem; animation: flotte 4s ease-in-out infinite; }}
.meteo h3 {{ margin: 0 !important; padding: 0 !important; color: {ENCRE};
            font-size: 1.5rem !important; font-weight: 800 !important; }}
.meteo p {{ margin: .2rem 0 0; color: {DOUX}; }}
.typique {{ margin-left: auto; text-align: right; }}
.typique .echeance {{ margin-bottom: .3rem; }}
.echeance {{ font-size: .78rem; font-weight: 800; text-transform: uppercase;
            letter-spacing: .06em; color: {DOUX}; margin-bottom: .6rem; }}

.lecon {{ border-radius: 20px; padding: 1.2rem 1.4rem; color: #fff;
         background: linear-gradient(120deg, {D_ORANGE[0]}, {ENCRE_ROSE});
         box-shadow: 0 18px 40px -20px {_rgba(ROSE, .8)}; line-height: 1.55;
         margin-bottom: 1rem; }}
.lecon b {{ font-size: 1.1rem; }}

.mot {{ border-left: 6px solid; }}
.mot h4 {{ margin: 0 0 .3rem !important; padding: 0 !important;
          color: {ENCRE}; font-size: 1.05rem !important; }}
.mot p {{ margin: 0; color: {DOUX}; font-size: .92rem; line-height: 1.5; }}

.point {{ border-left: 6px solid; }}
.point .entete {{ display: flex; justify-content: space-between;
                 align-items: center; gap: .5rem; }}
.point .quoi {{ font-weight: 800; color: {ENCRE}; font-size: 1rem; }}
.point .chiffre {{ font-size: 1.45rem; font-weight: 800; margin: .35rem 0 .2rem; }}
.point p {{ margin: 0; color: {DOUX}; font-size: .88rem; line-height: 1.45; }}

.etape {{ display: flex; gap: .9rem; align-items: flex-start; }}
.etape .num {{ width: 2.4rem; height: 2.4rem; border-radius: 50%; flex: 0 0 auto;
              display: grid; place-items: center; color: #fff; font-weight: 800; }}
.etape h4 {{ margin: 0 0 .2rem !important; padding: 0 !important;
            color: {ENCRE}; font-size: 1rem !important; }}
.etape p {{ margin: 0; color: {DOUX}; font-size: .9rem; line-height: 1.45; }}

/* --- Prédictions ------------------------------------------------------ */
.boule {{ font-size: 4.2rem; display: inline-block;
         animation: flotte 3.2s ease-in-out infinite, lueur 3.2s ease-in-out infinite; }}
.piece {{ font-size: 3.4rem; display: inline-block;
         animation: tourne 2.6s linear infinite; }}
.oracle {{ border-radius: 24px; padding: 1.4rem 1.6rem; color: #fff;
          background: linear-gradient(135deg, #1e1b4b, #4c1d95 45%, #0e7490);
          box-shadow: 0 22px 50px -24px {_rgba(VIOLET, .9)};
          display: flex; gap: 1.4rem; align-items: center; flex-wrap: wrap; }}
.oracle h3 {{ color: #fff !important; margin: 0 !important; padding: 0 !important;
             font-size: 1.5rem !important; font-weight: 800 !important; }}
.oracle {{ margin-bottom: 1rem; }}
.oracle p {{ margin: .35rem 0 0; opacity: .92; line-height: 1.55; }}
.regle-piece {{ position: relative; height: 22px; border-radius: 999px; margin: 1.6rem 0 .4rem;
               background: linear-gradient(90deg, {BAISSE}, {STABLE} 50%, {HAUSSE}); }}
.regle-piece .milieu {{ position: absolute; left: 50%; top: -6px; bottom: -6px;
                       width: 2px; background: {ENCRE}; opacity: .5; }}
.regle-piece .curseur {{ position: absolute; top: 50%; left: var(--pos);
  transform: translate(-50%, -50%); width: 34px; height: 34px; border-radius: 50%;
  background: {SURFACE}; border: 3px solid {ENCRE}; display: grid; place-items: center;
  font-size: 1rem; animation: glisse 1.6s cubic-bezier(.2,.8,.2,1) both;
  box-shadow: 0 6px 16px -6px rgba(0,0,0,.5); }}
.graduation {{ display: flex; justify-content: space-between; color: {DOUX};
              font-size: .78rem; font-weight: 700; }}
.puce-valeur {{ display: inline-flex; align-items: center; gap: .35rem;
               border-radius: 999px; padding: .3rem .7rem; margin: .2rem .15rem;
               font-weight: 700; font-size: .85rem; }}

/* --- Onglets : des pilules ------------------------------------------- */
.stTabs [role="tablist"] {{
  gap: .25rem; background: {SURFACE}; padding: .4rem; border-radius: 999px;
  border: 1px solid {BORDURE}; width: fit-content; max-width: 100%;
  overflow-x: auto; box-shadow: 0 8px 24px -16px rgba(15,23,42,.4);
}}
/* Le trait que Streamlit glisse sous l'onglet actif : la pilule le dit déjà. */
.stTabs [role="tablist"] > *:not([role="tab"]),
.stTabs [role="tab"] > *:not([data-testid="stMarkdownContainer"]) {{ display: none; }}
.stTabs [role="tab"] {{
  border-radius: 999px; padding: .55rem .95rem !important; font-weight: 700;
  transition: background .25s ease, color .25s ease, transform .2s ease;
  border: none !important; height: auto; margin: 0 !important;
}}
.stTabs [role="tab"] p {{ font-weight: 700; font-size: .92rem; white-space: nowrap; }}
.stTabs [role="tab"]:hover {{ background: {_rgba(VIOLET, .1)}; transform: translateY(-1px); }}
.stTabs [role="tab"][aria-selected="true"] {{
  background: linear-gradient(120deg, #7c3aed, #2563eb) !important;
  color: #fff !important; box-shadow: 0 8px 18px -8px {_rgba(VIOLET, .9)};
}}
.stTabs [role="tab"][aria-selected="true"] p {{ color: #fff !important; }}
.stTabs [role="tabpanel"] {{ animation: monte .5s ease both; }}

/* Les boutons de l'app seulement : la barre d'outils de Streamlit et les
   petites icônes des champs gardent leur allure. */
:is(.stButton, .stDownloadButton) button {{
  border-radius: 999px !important; font-weight: 700; border: none !important;
  color: #fff !important; padding: .6rem 1rem !important;
  background: linear-gradient(120deg, #7c3aed, #2563eb) !important;
  transition: transform .2s ease, box-shadow .2s ease;
}}
:is(.stButton, .stDownloadButton) button p {{ color: #fff !important; font-weight: 700; }}
:is(.stButton, .stDownloadButton) button:hover {{ transform: translateY(-2px);
  box-shadow: 0 10px 24px -10px {_rgba(VIOLET, .9)}; }}
/* Qui navigue au clavier doit voir où il est. */
:is(.stButton, .stDownloadButton) button:focus-visible, .stTabs [role="tab"]:focus-visible {{
  outline: 3px solid {_rgba(VIOLET, .75)} !important; outline-offset: 2px; }}
[data-testid="stExpander"] details {{ border-radius: 16px;
  background: {SURFACE}; border: 1px solid {BORDURE}; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 20px; }}

/* --- Comparer --------------------------------------------------------- */
.defile {{ overflow-x: auto; margin-bottom: 1rem; border-radius: 20px;
          border: 1px solid {BORDURE}; background: {SURFACE};
          box-shadow: 0 10px 30px -18px rgba(15,23,42,.35); }}
.comparatif {{ border-collapse: separate; border-spacing: 0; width: 100%; color: {ENCRE};
              margin: 0 !important; }}
.comparatif th, .comparatif td {{ padding: .7rem 1rem !important; text-align: left;
  border: none !important; border-bottom: 1px solid {BORDURE} !important;
  vertical-align: top; min-width: 9.5rem; }}
.comparatif tr:last-child > * {{ border-bottom: none !important; }}
.comparatif tbody th {{ position: sticky; left: 0; background: {SURFACE};
  font-weight: 700; color: {DOUX}; font-size: .88rem; z-index: 1; min-width: 8.5rem; }}
.comparatif thead th {{ font-weight: 800; }}
.comparatif thead small {{ display: block; color: {DOUX}; font-weight: 500; font-size: .76rem; }}
.comparatif td b {{ font-size: 1.02rem; }}
.comparatif td small {{ display: block; color: {DOUX}; font-size: .78rem; line-height: 1.35; }}
.trait {{ display: inline-block; width: 1.1rem; height: .28rem; border-radius: 3px;
         vertical-align: middle; margin-right: .4rem; }}

/* --- Pied de page ----------------------------------------------------- */
.pied {{ margin-top: 2rem; padding: 1.1rem 0 .4rem; border-top: 1px solid {BORDURE};
        color: {DOUX}; font-size: .84rem; line-height: 1.6; }}
.pied a {{ color: {_encre(VIOLET)}; }}

@media (max-width: 1100px) {{
  .stTabs [role="tab"] {{ padding: .5rem .62rem !important; }}
  .stTabs [role="tab"] p {{ font-size: .86rem; }}
  /* Sept onglets ne tiennent plus sur une ligne : ils passent à la suivante
     plutôt que de défiler hors de l'écran, où rien ne dit qu'ils existent. */
  .stTabs [role="tablist"] {{ flex-wrap: wrap; justify-content: center;
                             border-radius: 24px; width: 100%; }}
}}
@media (max-width: 640px) {{
  .bandeau {{ padding: 1.2rem; }} .bandeau h1 {{ font-size: 1.4rem !important; }}
  .bandeau .emoji {{ font-size: 2.2rem; }} .bandeau p {{ font-size: .92rem; }}
  .puce {{ font-size: .74rem; padding: .2rem .6rem; margin: .6rem .25rem 0 0; }}
  /* Deux petites cartes par ligne, au lieu d'une par écran. */
  .grille {{ gap: .7rem; grid-template-columns:
    repeat(var(--mode), minmax(min(100%, var(--mini-tel)), 1fr)); }}
  .carte {{ padding: .9rem 1rem; border-radius: 16px; }}
  .stat {{ --taille: 1.25rem; }}
  .stat .label {{ font-size: .7rem; }} .stat .note {{ font-size: .76rem; }}
  .stat .icone {{ font-size: 1.3rem; }}
  .meteo .emoji {{ font-size: 2.6rem; }} .meteo h3 {{ font-size: 1.2rem !important; }}
  .meteo p {{ font-size: .92rem; }}
  .meteo:has(.typique) {{ flex-wrap: wrap; row-gap: .5rem; }}
  .meteo:has(.typique) > div:not(.typique) {{ flex: 1; min-width: 0; }}
  .typique {{ width: 100%; display: flex; justify-content: space-between;
             align-items: center; }}
  .typique .echeance {{ margin: 0; }}
  /* Un podium suffit ici : le tableau du bas a tout le monde. */
  .palmares .ligne:nth-child(n+4) {{ display: none; }}
  .titre {{ font-size: 1.12rem; }}
  .secteur .nomsec {{ min-height: 0; }}
  .stTabs [role="tab"] {{ padding: .4rem .6rem !important; }}
  .stTabs [role="tab"] p {{ font-size: .82rem; }}
  .comparatif th, .comparatif td {{ padding: .55rem .7rem !important; min-width: 7.6rem; }}
  .comparatif tbody th {{ min-width: 6.4rem; }}
}}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
</style>""", unsafe_allow_html=True)


def _html(code: str) -> None:
    # Le « % » reste avec son nombre : coupé en fin de ligne, il ouvrait la
    # suivante tout seul. (La feuille de style ne passe pas par ici.)
    st.markdown(code.replace(" %", "\u00a0%"), unsafe_allow_html=True)


def _bloc(code: str) -> None:
    """Un bloc HTML isolé, à bonne distance de ce qui le suit."""
    _html(f'<div class="bloc">{code}</div>')


def _grille(cartes: list[str], mini: int = 240, telephone: int | None = None,
            etirer: bool = True) -> None:
    """Des cartes de même hauteur, autant par ligne que la largeur en permet.

    `mini` : la largeur sous laquelle une carte passe à la ligne, en pixels ;
    `telephone` : la même, sur un petit écran. `etirer=False` garde leur
    taille aux cartes quand elles ne remplissent pas la ligne — un seul mot
    trouvé dans le glossaire n'a pas à barrer la page.
    """
    _html(f'<div class="grille" style="--mini:{mini}px;'
          f'--mini-tel:{telephone or mini}px;'
          f'--mode:{"auto-fit" if etirer else "auto-fill"}">'
          + "".join(cartes) + '</div>')


def _titre(texte: str, sous: str = "") -> None:
    _html(_titre_html(texte)
          + (f'<div class="sous">{sous}</div>' if sous else ""))


def _titre_html(texte: str) -> str:
    return f'<div class="titre anime"><span class="barre"></span>{texte}</div>'


def _stat(label: str, valeur: str, note: str, couleurs: tuple,
          icone: str, delai: int = 1, nombre: int | None = None) -> str:
    """Une carte colorée. `nombre` : un entier qui défile de 0 à sa valeur."""
    # `aria-label` sur un <span> sans rôle n'est pas lu de façon fiable, et
    # le chiffre dessiné par `::after` peut l'être à mi-course (« 3 »). Le
    # dessin est donc caché aux lecteurs d'écran, et le nombre leur est
    # donné en texte.
    contenu = (f'<span class="compteur" style="--cible:{int(nombre)}" '
               f'aria-hidden="true"></span><span class="lecteur">{int(nombre)}'
               '</span>' if nombre is not None else valeur)
    lettres = max(1, len(valeur if nombre is None else str(int(nombre))))
    return (
        f'<div class="carte stat anime d{min(delai, 7)}" style="background:'
        f'linear-gradient(135deg,{couleurs[0]},{couleurs[1]});'
        f'box-shadow:0 16px 36px -18px {couleurs[0]}">'
        f'<span class="icone" aria-hidden="true">{icone}</span>'
        f'<div class="label">{label}</div>'
        f'<div class="valeur" style="--lettres:{lettres}">{contenu}'
        '</div>'
        f'<div class="note">{note}</div></div>')


def _mot(icone: str, titre: str, texte: str, teinte: str, delai: int) -> str:
    """Une carte à liseré : une icône, un titre, deux lignes."""
    return (f'<div class="carte mot anime d{min(delai, 7)}" style="'
            f'border-left-color:{teinte};background:linear-gradient('
            f'120deg,{_rgba(teinte, .12)},{SURFACE} 70%)">'
            f'<div style="font-size:2rem">{icone}</div><h4>{titre}</h4>'
            f'<p>{texte}</p></div>')


def _legende(*lignes: str) -> None:
    """Comment lire l'onglet : couleurs, icônes et chiffres, en clair."""
    with st.expander("🗺️ Légende — comment lire cette page"):
        st.markdown("\n".join(f"- {ligne}" for ligne in lignes))


# Graphiques : fond transparent, grille discrète, et les nombres et les
# dates à la française (« 1 800 », « 3,5 », « oct. 2026 »).
#
# TOUT TIENT SOUS « config ». Posées à la racine, ces clés ne disent rien à
# Vega, qui les ignore sans un mot : l'axe des prix écrivait « 4.8k » au lieu
# de « 4 800 », et aucun réglage de cette fonction ne s'appliquait.
@alt.theme.register("brvm_couleurs", enable=True)
def _theme_graphiques() -> alt.theme.ThemeConfig:
    return alt.theme.ThemeConfig({"config": {
        "background": "transparent",
        "view": {"stroke": "transparent"},
        "font": "Plus Jakarta Sans, system-ui, sans-serif",
        "axis": {"labelColor": DOUX, "titleColor": DOUX, "gridColor": BORDURE,
                 "domain": False, "tickColor": BORDURE, "labelFontSize": 12},
        "legend": {"labelColor": ENCRE, "titleColor": DOUX},
        "bar": {"color": VIOLET},
        "padding": {"left": 0, "right": 4, "top": 4, "bottom": 4},
        "locale": {
            "number": {"decimal": ",", "thousands": " ",
                       "grouping": [3], "currency": ["", " FCFA"]},
            "time": {
                "dateTime": "%A %e %B %Y à %X", "date": "%d/%m/%Y",
                "time": "%H:%M:%S", "periods": ["AM", "PM"],
                "days": ["dimanche", "lundi", "mardi", "mercredi", "jeudi",
                         "vendredi", "samedi"],
                "shortDays": ["dim.", "lun.", "mar.", "mer.", "jeu.", "ven.",
                              "sam."],
                "months": pedagogie.MOIS,
                "shortMonths": ["janv.", "févr.", "mars", "avr.", "mai", "juin",
                                "juil.", "août", "sept.", "oct.", "nov.",
                                "déc."],
            },
        },
    }})


# --- Données --------------------------------------------------------------

@st.cache_data(ttl=900)
def charger_archive():
    return (db.charger_archive("cours"), db.charger_archive("referentiel"),
            db.charger_archive("dividendes"), db.charger_archive("fondamentaux"),
            db.charger_archive("fractionnements"))


@st.cache_data(ttl=900, show_spinner="Lecture de brvm.org…")
def lire_en_direct():
    """Séance publiée sur brvm.org. (cote, erreur) — l'un vaut None.

    Affichée seulement, jamais archivée.
    """
    try:
        return brvm_org.lire_cote(), None
    except Exception as erreur:  # noqa: BLE001
        detail = str(erreur).splitlines()[0][:110]
        return None, f"{type(erreur).__name__} — {detail}"


# Les tables passent en `_table` : Streamlit ne les hache pas (cent mille
# lignes à chaque appel coûteraient une partie de ce qu'on économise). C'est
# `cle`, l'empreinte de l'archive, qui distingue les entrées du cache, avec
# l'échéance. Quatre entrées : les deux échéances, pour l'archive seule et
# pour l'archive complétée par la séance lue en direct.
@st.cache_data(max_entries=4, show_spinner=(
    "🔮 Le devin relit onze ans d'historique… (une quinzaine de secondes par "
    "échéance, la première fois seulement)"))
def prevoir(_cours, _referentiel, cle, horizon: int) -> dict:
    """La prévision du modèle à `horizon` séances, et sa fiabilité à ce terme.

    Le modèle est validé et entraîné pour l'échéance demandée : chacune a
    son propre bilan, sa propre avance et son propre calibrage, que rien ne
    permet de transposer de l'une à l'autre. Seules les pièces affichées
    sont gardées : la validation complète porte des matrices et des modèles
    dont l'app n'a pas l'usage.

    QUAND LE MODÈLE ÉCHOUE À SA PORTE DE PRODUCTION, LE DEVIN SE TAIT.
    `valider` rend alors « composite », et `predire` se rabat sur ce score
    sans apprentissage — utile à la ligne de commande, qui doit bien classer
    quelque chose, mais dont les dix premières ont fait moins bien que le
    marché sur l'archive, aux deux échéances (-0,12 % par mois, -0,27 % par
    trimestre en octobre 2026). L'afficher ici sous le nom du devin, à côté
    du bilan du modèle, mêlerait deux classements sans le dire. `echoue` le
    signale, les probabilités restent vides, et tout ce qui est rendu —
    bilan comme avance — est celui du modèle : c'est lui que la page juge.
    """
    reglages = charger()
    reglages["prediction"]["horizon"] = int(horizon)
    validation = prediction.valider(_cours, reglages, referentiel=_referentiel)
    if validation["periodes"].empty:
        return {"pret": False, "horizon": validation.get("horizon"),
                "lignes": validation.get("lignes", 0),
                "minimum": validation.get("lignes_minimum", 0)}
    echoue = validation.get("retenue") != "combinaison"
    probas = (pd.DataFrame(columns=["ticker", "probabilite", "incertitude",
                                    "rang_combine", "calibree"])
              if echoue else
              prediction.predire(_cours, reglages, referentiel=_referentiel,
                                 validation=validation))
    stabilite = validation.get("stabilite") or {}
    # L'avance du MODÈLE, et non celle de ce qui part en production : les
    # deux sont la même tant que la porte s'ouvre — vérifié —, et quand elle
    # se ferme, c'est celle du modèle qui explique pourquoi.
    modele = (validation.get("sources") or {}).get("combinaison") or {}
    return {
        "pret": True,
        "horizon": int(validation["horizon"]),
        "echoue": echoue,
        "ic": float(stabilite.get("ic", float("nan"))),
        "probas": probas,
        "periodes": validation["periodes"][["periode", "precision"]].copy(),
        "avantage": modele.get("avantage") or validation.get("avantage") or {},
        "stabilite": stabilite,
        "retenue": validation.get("retenue"),
        "motif": validation.get("motif"),
    }


@st.cache_data(ttl=900, max_entries=2, show_spinner=False)
def ajuster_fractionnements(_cours, _dividendes, _fondamentaux, _registre,
                            cle) -> dict:
    """Les trois tables en actions d'aujourd'hui — voir `fractionnement`.

    Un cinquième de seconde à chaque clic sinon : la détection relit toute
    l'archive. `cle` porte l'empreinte des cours BRUTS et le registre ; la
    même échéance que `charger_archive` couvre dividendes et fondamentaux.
    """
    return fractionnement.ajuster(_cours, _dividendes, _fondamentaux,
                                  _registre)


@st.cache_data(max_entries=2, show_spinner=False)
def agitation_du_marche(_cours, cle) -> pd.Series:
    """`fiche.agitations`, calculée une fois par archive."""
    return fiche.agitations(_cours)


(cours, referentiel, dividendes, fondamentaux,
 registre_fractionnements) = charger_archive()
if referentiel.empty:
    referentiel = brvm_org.referentiel_amorce()

_habiller()

# La cote relue sur le site doit rester affichée d'une relance à l'autre :
# c'est l'INTENTION qui est retenue dans la session, et `lire_en_direct`
# garde la réponse un quart d'heure, donc la rejouer ne coûte rien.
haut_1, haut_2 = st.columns([5, 1], vertical_alignment="bottom")
with haut_2:
    if st.button("🔄 Actualiser", width="stretch",
                 help="Relire la cote publiée sur brvm.org"):
        lire_en_direct.clear()
        st.session_state["en_direct"] = True

direct, echec = (None, None)
if cours.empty or st.session_state.get("en_direct"):
    direct, echec = lire_en_direct()

# UNE PAGE DATÉE DU JOUR N'EST PAS ENCORE UNE SÉANCE. Avant l'ouverture,
# brvm.org porte déjà la date du jour avec les cours de la veille et des
# volumes nuls ; un jour de fermeture, il peut republier la veille sous la
# date du jour. Versée telle quelle, l'une ou l'autre devenait la « séance
# du jour » de l'accueil : 0 hausse, 0 baisse, tout stable, 0 FCFA — c'est
# l'utilisateur qui l'a vu, le 04/11/2026 à 9 h 30. Le contrôle est celui
# de l'archive (`qualite.seances_republiees`), face à la dernière séance
# close ; la page est alors écartée, et l'accueil dit pourquoi.
attente = None
if (direct is not None and not direct.empty and not cours.empty
        and str(direct["date"].max()) > str(cours["date"].max())):
    _temoin = pd.concat([cours[cours["date"] == cours["date"].max()], direct],
                        ignore_index=True)
    _vaines = qualite.seances_republiees(_temoin)
    _vaines = _vaines[_vaines["date"] == str(direct["date"].max())]
    if not _vaines.empty:
        attente = (str(direct["date"].max()),
                   direct.attrs.get("heure_mise_a_jour"),
                   _vaines["motif"].iloc[0])
        direct = None

if direct is not None and not direct.empty:
    cours = (pd.concat([cours, direct], ignore_index=True)
             .drop_duplicates(subset=["date", "ticker"], keep="last"))

if cours.empty:
    st.warning("**Aucune donnée.** L'archive est vide et brvm.org n'a pas "
               "répondu" + (f" — {echec}." if echec else "."))
    st.stop()

# LES FRACTIONNEMENTS, APRÈS LA SÉANCE EN DIRECT ET AVANT TOUT LE RESTE.
# Le 26/10/2026, une action SNTS est devenue dix : lue brute, la série
# chute de 89 % en une séance et le dernier dividende rapporte 40 %. Tout
# l'historique est donc exprimé en actions d'aujourd'hui — registre et
# détection automatique, voir `fractionnement`. Après la séance en direct,
# pour qu'un fractionnement du jour même soit déjà pris en compte.
_ajuste = ajuster_fractionnements(
    cours, dividendes, fondamentaux, registre_fractionnements,
    (len(cours), cours["date"].max(), float(cours["cloture"].sum(skipna=True)),
     registre_fractionnements.to_csv(index=False)))
cours, dividendes, fondamentaux = (_ajuste["cours"], _ajuste["dividendes"],
                                   _ajuste["fondamentaux"])
fractionnements = _ajuste["evenements"]

dates = sorted(cours["date"].unique())
derniere = dates[-1]
en_direct = direct is not None and not direct.empty
cotees_du_jour = cours.loc[cours["date"] == derniere, "ticker"].nunique()
CLE = (len(cours), derniere, float(cours["cloture"].sum(skipna=True)))

with haut_1:
    _html(
        '<div class="bandeau anime"><div style="display:flex;gap:1.1rem;'
        'align-items:center;position:relative;z-index:1">'
        '<span class="emoji">📈</span><div>'
        '<h1>La Bourse d\'Afrique de l\'Ouest</h1>'
        f'<p>Les {cotees_du_jour} sociétés cotées à la BRVM, expliquées '
        'simplement — tout savoir avant d\'acheter ou de vendre.</p></div></div>'
        '<div style="position:relative;z-index:1">'
        + (f'<span class="puce"><span class="point-direct"></span>En direct · '
           f'{pedagogie.jour(derniere)}</span>' if en_direct else
           f'<span class="puce">📅 Dernière séance : '
           f'{pedagogie.jour(derniere)}</span>')
        + '<span class="puce">🌍 8 pays · 1 bourse</span>'
          '<span class="puce">⚠️ Pas un conseil d\'investissement</span>'
          '</div></div>')

if echec:
    st.caption(f"brvm.org injoignable ({echec}) — affichage de l'archive.")
if attente:
    _jour_attendu, _heure, _motif = attente
    _quand = f" à {_heure}" if _heure else ""
    st.info(
        (f"⏳ **La séance du {pedagogie.jour(_jour_attendu)} n'a pas encore "
         f"commencé** : brvm.org n'affiche encore aucun échange{_quand}. "
         f"Voici la dernière séance close, celle du {pedagogie.jour(derniere)}"
         " ; réessayez « Actualiser » après les premiers échanges."
         if _motif == "aucune valeur échangée" else
         f"⏳ **Pas de séance le {pedagogie.jour(_jour_attendu)}** : brvm.org "
         f"republie la séance précédente{_quand}, sans aucun échange nouveau "
         "— la bourse est sans doute fermée ce jour-là. Voici la dernière "
         f"séance close, celle du {pedagogie.jour(derniere)}."))

# --- Onglets --------------------------------------------------------------
# `key` garde l'onglet ouvert d'une relance à l'autre ; `on_change="rerun"`
# permet de ne calculer que l'onglet visible. L'onglet voyage aussi dans
# l'URL (`?onglet=action`), pour survivre à un rechargement de la page.
ONGLETS = {"aujourdhui": "🏠 Aujourd'hui", "action": "🔎 Une action",
           "comparer": "⚖️ Comparer", "portefeuille": "💼 Portefeuille",
           "predictions": "🔮 Prédictions", "dividendes": "💰 Dividendes",
           "comprendre": "🎓 Comprendre"}
PAR_LIBELLE = {v: k for k, v in ONGLETS.items()}

_demande = st.query_params.get("onglet")
if "onglet" not in st.session_state and _demande in ONGLETS:
    st.session_state["onglet"] = ONGLETS[_demande]

# UNE LIGNE CLIQUÉE DANS UN TABLEAU OUVRE LA FICHE DE SA SOCIÉTÉ. Le tableau
# est rendu DANS un onglet, donc après `st.tabs` : il ne peut plus changer
# l'onglet ouvert au passage où on clique. Il dépose la destination et
# relance (`_ouvrir_la_fiche`) ; c'est ici, avant que les onglets et la
# liste des sociétés existent, qu'elle s'applique.
_destination = st.session_state.pop("aller_a", None)
if _destination is not None:
    st.session_state["onglet"] = ONGLETS["action"]
    st.session_state["valeur"] = _destination

onglets = dict(zip(ONGLETS, st.tabs(list(ONGLETS.values()), key="onglet",
                                    on_change="rerun")))

_actuel = PAR_LIBELLE.get(st.session_state["onglet"], "aujourdhui")
if st.query_params.get("onglet") != _actuel:
    st.query_params["onglet"] = _actuel

noms = referentiel.set_index("ticker")["nom"]
secteurs_par_valeur = referentiel.set_index("ticker")["secteur"]
COTEES = sorted(cours["ticker"].unique())


def _nom(ticker) -> str:
    nom = noms.get(ticker)
    return str(ticker) if nom is None or pd.isna(nom) else str(nom)


def _choix(ticker) -> str:
    """Comment une société s'écrit dans une liste déroulante."""
    return f"{ticker} — {_nom(ticker)}"


def _sans_accent(texte: str) -> str:
    """« Télécommunications » → « telecommunications », pour chercher."""
    return "".join(c for c in unicodedata.normalize("NFD", str(texte).lower())
                   if not unicodedata.combining(c))


def _entier(valeur) -> str:
    """12345 → « 12 345 »."""
    return f"{valeur:,.0f}".replace(",", "\u202f")


def _palmares(lignes: pd.DataFrame, couleur: str, mesure: str = "variation",
              etiquette=_pastille) -> str:
    """Cinq valeurs, chacune avec sa pastille et une jauge qui pousse."""
    plafond = max(lignes[mesure].abs().max(), 1e-9)
    morceaux = []
    for i, ligne in enumerate(lignes.itertuples(), start=1):
        part = abs(getattr(ligne, mesure)) / plafond
        morceaux.append(
            f'<div class="ligne anime d{i}">'
            f'<div class="rang" style="background:{_rgba(couleur, .16)};'
            f'color:{_encre(couleur)}">{i}</div>'
            f'<div class="nom"><b>{_texte(ligne.ticker)}</b>'
            f'<small>{_texte(ligne.nom)}</small>'
            f'<div class="jauge" style="margin-top:.35rem"><div style="'
            f'width:{max(part, .04):.0%};background:linear-gradient(90deg,'
            f'{_rgba(couleur, .5)},{couleur});animation-delay:{.1 * i:.1f}s">'
            f'</div></div></div>{etiquette(getattr(ligne, mesure))}</div>')
    return "".join(morceaux)


def _point(icone: str, quoi: str, chiffre: str, niveau: str, texte: str,
           delai: int = 1) -> str:
    """Un point à regarder : son niveau, son chiffre, ce qu'il veut dire."""
    symbole, teinte, mot = NIVEAUX[niveau]
    return (f'<div class="carte point anime d{min(delai, 7)}" style="'
            f'border-left-color:{teinte};background:linear-gradient('
            f'120deg,{_rgba(teinte, .10)},{SURFACE} 60%)">'
            f'<div class="entete"><span class="quoi">{icone} {quoi}'
            f'</span><span class="pastille" style="background:'
            f'{_rgba(teinte, .15)};color:{_encre(teinte)}">{symbole} '
            f'{mot}</span></div>'
            f'<div class="chiffre" style="color:{_encre(teinte)}">{chiffre}'
            f'</div><p>{texte}</p></div>')


def _cle_tableau(nom: str) -> str:
    """La clé d'un tableau cliquable, renouvelée à chaque fiche ouverte.

    Sans elle, la ligne cliquée resterait sélectionnée au retour sur
    l'onglet — et la cliquer de nouveau ne ferait plus rien, puisqu'elle
    l'est déjà."""
    return f"{nom}_{st.session_state.get('fiches_ouvertes', 0)}"


def _ouvrir_la_fiche(evenement, symboles: list) -> None:
    """Si une ligne a été cliquée, ouvre la fiche de sa société.

    UNE CELLULE SUFFIT. En sélection de lignes seule, il fallait viser la
    petite case à gauche de la ligne ; un clic sur le nom ou le prix ne
    faisait rien, et rien ne disait pourquoi. Les tableaux acceptent donc
    aussi la sélection d'une cellule, et la cellule désigne sa ligne.

    `rows` comme `cells` donnent la position de la ligne dans la table
    PASSÉE à `st.dataframe`, et non dans l'ordre affiché : un tri fait à la
    souris ne la déplace pas. La destination est appliquée au passage
    suivant, avant les onglets — voir `_destination`.
    """
    try:
        selection = evenement["selection"]
    except (KeyError, TypeError):
        return
    lignes = list(selection.get("rows") or [])
    lignes += [cellule[0] for cellule in selection.get("cells") or []]
    if not lignes or not 0 <= int(lignes[0]) < len(symboles):
        return
    lignes = [int(lignes[0])]
    st.session_state["aller_a"] = str(symboles[lignes[0]])
    st.session_state["fiches_ouvertes"] = (
        st.session_state.get("fiches_ouvertes", 0) + 1)
    st.rerun()


def _derniers_dividendes() -> pd.DataFrame:
    """Le dernier dividende net connu de chaque valeur : `valeur`, `date`."""
    return (fondamentaux[fondamentaux["indicateur"] == "dividende"]
            .sort_values("date").groupby("ticker").last())


def _comparer_au_secteur(ticker: str) -> None:
    """Ouvre l'onglet Comparer sur cette action et deux de son secteur.

    Les deux PLUS ÉCHANGÉES du secteur : ce sont celles qu'on pourrait
    vraiment acheter à la place. Un secteur trop petit est complété par les
    plus échangées du marché. Appelée en `on_click`, donc avant la relance :
    c'est le seul moment où un onglet se change depuis un autre.
    """
    secteur_ = secteurs_par_valeur.get(ticker)
    voisines = [t for t in COTEES
                if t != ticker and secteurs_par_valeur.get(t) == secteur_]
    choisies = fiche.plus_echangees(cours, 2, voisines)
    if len(choisies) < 2:
        choisies += [t for t in fiche.plus_echangees(cours, 5)
                     if t != ticker and t not in choisies]
    st.session_state["comparees"] = [ticker] + choisies[:2]
    st.session_state["onglet"] = ONGLETS["comparer"]


# --- Graphiques -----------------------------------------------------------

# Les montants d'un axe : « 850 M » ou « 1,2 Md », pas le « 1.2G » de Vega.
AXE_MONTANT = ("datum.value >= 1e9 ? format(datum.value / 1e9, ',.1~f') + ' Md'"
               " : datum.value >= 1e6 ? format(datum.value / 1e6, ',.0f') + ' M'"
               " : format(datum.value, ',.0f')")
# La même place pour les nombres de deux graphiques posés l'un sous l'autre :
# sans elle, leurs dates ne tombent pas en face.
MARGE_AXE = {"minExtent": 60, "maxExtent": 60}


def _titre_axe(texte: str) -> alt.TitleParams:
    """L'unité au-dessus de l'axe, à l'endroit, plutôt que couchée à côté."""
    return alt.TitleParams(texte, anchor="start", fontSize=12, color=DOUX,
                           fontWeight=600, offset=10)


def _format_dates(debut, fin) -> str:
    """Le jour sur un an, le mois au-delà."""
    return "%-d %b" if (fin - debut).days <= 400 else "%b %Y"


def _graphique_prix(vue: pd.DataFrame, detachements: pd.DataFrame):
    """La courbe du prix : ses deux extrêmes nommés, ses dividendes marqués."""
    couleur = (HAUSSE if vue["cloture"].iloc[-1] >= vue["cloture"].iloc[0]
               else BAISSE)
    vue = vue[["jour", "cloture"]]
    debut, fin = vue["jour"].iloc[0], vue["jour"].iloc[-1]
    bas, haut = float(vue["cloture"].min()), float(vue["cloture"].max())
    marge = (haut - bas) or haut * 0.05 or 1.0
    survol = alt.selection_point(nearest=True, on="pointermove",
                                 fields=["jour"], empty=False)
    base = alt.Chart(vue).encode(
        x=alt.X("jour:T", title=None,
                scale=alt.Scale(domain=[debut.isoformat(), fin.isoformat()]),
                axis=alt.Axis(format=_format_dates(debut, fin), tickCount=7,
                              grid=False, labelFlush=True, labelOverlap=True)),
        # `stack=None` : une aire est empilée par défaut, ce qui ramène
        # l'axe à zéro et écrase la courbe tout en haut.
        y=alt.Y("cloture:Q", title=None, stack=None,
                scale=alt.Scale(domain=[max(0, bas - .12 * marge),
                                        haut + .12 * marge],
                                zero=False, nice=False),
                axis=alt.Axis(format=",.0f", tickCount=6, **MARGE_AXE)))
    # `round` : Vega réserve sinon la place de la pointe des angles, 5 px de
    # chaque côté, et la courbe ne tombe plus au-dessus des barres du dessous.
    aire = base.mark_area(
        line={"color": couleur, "strokeWidth": 2.5, "strokeJoin": "round"},
        interpolate="monotone",
        color=alt.Gradient(
            gradient="linear", x1=1, x2=1, y1=1, y2=0,
            stops=[alt.GradientStop(color=_rgba(couleur, 0), offset=0),
                   alt.GradientStop(color=_rgba(couleur, .35), offset=1)]))

    couches = [aire]
    if haut > bas:
        reperes = []
        for position, mot, decalage in ((vue["cloture"].idxmax(), "plus haut", -12),
                                        (vue["cloture"].idxmin(), "plus bas", 18)):
            ligne = vue.loc[position]
            part = (ligne["jour"] - debut) / (fin - debut)
            # Près d'un bord, le texte s'écrit vers l'intérieur.
            reperes.append((ligne, f"{mot} · {_entier(ligne['cloture'])}", decalage,
                            "left" if part < .12 else
                            "right" if part > .88 else "center"))
        for ligne, mot, decalage, cote in reperes:
            repere = alt.Chart(pd.DataFrame([{**ligne, "mot": mot}])).encode(
                x="jour:T", y="cloture:Q")
            couches += [
                repere.mark_point(size=55, filled=True, color=couleur,
                                  stroke=FOND, strokeWidth=2, opacity=1),
                repere.mark_text(dy=decalage, align=cote, color=ENCRE,
                                 fontSize=12, fontWeight="bold").encode(
                                     text="mot:N")]

    curseur = base.mark_rule(color=DOUX, strokeWidth=1).transform_filter(survol)
    point = base.mark_point(size=110, filled=True, color=couleur, stroke=FOND,
                            strokeWidth=2, opacity=1).transform_filter(survol)
    capteur = base.mark_rule(strokeWidth=20, opacity=0).encode(
        tooltip=[alt.Tooltip("jour:T", title="Date", format="%d/%m/%Y"),
                 alt.Tooltip("cloture:Q", title="Prix (FCFA)", format=",.0f")]
    ).add_params(survol)
    couches += [curseur, point, capteur]

    if not detachements.empty:
        verse = alt.Chart(detachements).encode(
            x="jour:T",
            tooltip=[alt.Tooltip("jour:T", title="Détachement", format="%d/%m/%Y"),
                     alt.Tooltip("montant:Q", title="Dividende (FCFA)",
                                 format=",.1~f")])
        couches += [
            verse.mark_rule(color=_encre(AMBRE), strokeDash=[3, 4],
                            strokeWidth=1.5, opacity=.8),
            # « height » et non un nombre : la hauteur demandée comprend le
            # titre et les dates, et le bas du tracé est donc plus haut.
            verse.mark_text(text="💰", fontSize=16, dy=-12).encode(
                y=alt.value("height"))]
    return alt.layer(*couches).properties(
        height=360, title=_titre_axe("Prix d'une action (FCFA)"))


def _graphique_echanges(vue: pd.DataFrame):
    """L'argent échangé, sous la courbe du prix et sur les mêmes dates.

    Un second graphique, et non un second axe sur le premier : deux échelles
    superposées font voir des liens qui dépendent du seul cadrage. Au-delà de
    deux ans, par mois : deux mille barres d'un tiers de pixel ne se lisent
    pas.
    """
    debut, fin = vue["jour"].iloc[0], vue["jour"].iloc[-1]
    par_mois = len(vue) > 500
    barres = vue[["jour", "volume_fcfa"]]
    if par_mois:
        barres = (barres.groupby(barres["jour"].dt.to_period("M"))["volume_fcfa"]
                  .sum().rename_axis("jour").reset_index())
        barres["jour"] = barres["jour"].dt.to_timestamp().clip(lower=debut)
    return alt.Chart(barres).mark_bar(
        color=STABLE, size=max(1.0, min(14.0, 640 / len(barres)))).encode(
        x=alt.X("jour:T", title=None, axis=None,
                scale=alt.Scale(domain=[debut.isoformat(), fin.isoformat()])),
        y=alt.Y("volume_fcfa:Q", title=None,
                axis=alt.Axis(labelExpr=AXE_MONTANT, tickCount=3, **MARGE_AXE)),
        tooltip=[alt.Tooltip("jour:T", title="Mois" if par_mois else "Date",
                             format="%B %Y" if par_mois else "%d/%m/%Y"),
                 alt.Tooltip("volume_fcfa:Q", title="Échangé (FCFA)",
                             format=",.0f")]
    ).properties(height=130, title=_titre_axe(
        "Argent échangé par " + ("mois" if par_mois else "séance") + " (FCFA)"))


def _barres_etiquetees(table: pd.DataFrame, valeur: str, categorie: str,
                       texte: str, couleur: str, infos: list, hauteur: int = 26):
    """Des barres couchées, une seule teinte, la valeur écrite au bout.

    La longueur dit déjà la grandeur : une couleur qui la répète n'ajoute
    rien, et l'axe devient inutile dès que chaque barre porte son nombre.
    """
    plafond = float(table[valeur].max()) or 1.0
    base = alt.Chart(table).encode(
        x=alt.X(f"{valeur}:Q", title=None, axis=None,
                scale=alt.Scale(domain=[0, plafond * 1.14])),
        y=alt.Y(f"{categorie}:N", sort=None, title=None,
                axis=alt.Axis(labelOverlap=False, labelColor=ENCRE,
                              labelLimit=190, ticks=False, labelPadding=8)),
        tooltip=infos)
    return (base.mark_bar(cornerRadiusEnd=4, height=.68 * hauteur, color=couleur)
            + base.mark_text(align="left", dx=6, color=ENCRE, fontSize=12,
                             fontWeight=600).encode(text=f"{texte}:N")
            ).properties(height=hauteur * len(table) + 8)


def _horizon_en_mots(horizon: int) -> str:
    """« le mois qui vient (20 séances) » : glissant, pas le mois du
    calendrier — la prévision part de la dernière clôture."""
    if horizon in HORIZONS:
        return f"{HORIZONS[horizon]['mots']} ({horizon} séances)"
    return f"les {horizon} prochaines séances"


def _silence(devin: dict) -> str:
    """Pourquoi le devin se tait à une échéance, dans les mots du lecteur.

    Les deux causes sont celles de la porte de `prediction.valider` : un IC
    négatif, ou des favorites qui ont perdu contre le marché. La troisième
    phrase couvre une avance qu'on n'a pas pu mesurer.
    """
    ic = devin.get("ic", float("nan"))
    ecart = (devin.get("avantage") or {}).get("avantage", float("nan"))
    if pd.notna(ic) and ic <= 0:
        return ("son classement n'a pas fait mieux que le hasard sur les "
                "années qu'il n'avait jamais vues")
    if pd.notna(ecart) and ecart <= 0:
        return ("ses dix favorites ont fait moins bien que le marché sur les "
                "années qu'il n'avait jamais vues")
    return "il n'a pas fait ses preuves sur les années qu'il n'avait jamais vues"


def _phrase(texte: str) -> str:
    """Une majuscule en tête, sans toucher au reste, contrairement à
    `str.capitalize`."""
    return texte[:1].upper() + texte[1:]


def _meteo_prevision(rang: float) -> tuple[str, str, str]:
    """Le tiers du classement du modèle, dit comme une météo."""
    if rang >= 2 / 3:
        return "☀️", "Plutôt favorable", HAUSSE
    if rang >= 1 / 3:
        return "⛅", "Neutre", AMBRE
    return "🌧️", "Plutôt défavorable", BAISSE


def _regle_piece(probabilite: float) -> str:
    """Une règle de 40 % à 60 % : la pièce au milieu, l'action à sa place."""
    position = min(max((probabilite - 0.40) / 0.20, 0.02), 0.98)
    return (
        f'<div class="regle-piece"><div class="milieu"></div>'
        f'<div class="curseur" style="--pos:{position:.1%}">🎯</div></div>'
        '<div class="graduation"><span>40 %</span>'
        '<span>🪙 50 % = pile ou face</span><span>60 %</span></div>')


# --- 🏠 Aujourd'hui ---------------------------------------------------------
# La page suit la période choisie : la météo, les palmarès, les secteurs et le
# tableau d'un mois ne se lisent pas avec le titre d'une journée.
PERIODES = {
    1: ("Dernière séance", "Belle journée sur le marché",
        "Journée difficile sur le marché", "Journée partagée"),
    5: ("1 semaine", "Belle semaine sur le marché",
        "Semaine difficile sur le marché", "Semaine partagée"),
    21: ("1 mois", "Bon mois sur le marché",
         "Mois difficile sur le marché", "Mois partagé"),
    125: ("6 mois", "Bon semestre sur le marché",
          "Semestre difficile sur le marché", "Semestre partagé"),
    250: ("1 an", "Belle année sur le marché",
          "Année difficile sur le marché", "Année partagée"),
}

if onglets["aujourdhui"].open:
    with onglets["aujourdhui"]:
        recul = st.segmented_control(
            "Période", list(PERIODES), default=1, required=True,
            format_func=lambda p: PERIODES[p][0], key="periode_accueil",
            persist_state="session", label_visibility="collapsed")
        _, beau, difficile, partage = PERIODES[recul]
        jour = fiche.variations(cours, recul)
        jour["nom"] = jour["ticker"].map(noms)
        jour["secteur"] = jour["ticker"].map(secteurs_par_valeur)
        connues = jour.dropna(subset=["variation"])
        hausses = int((connues["variation"] > 0).sum())
        baisses = int((connues["variation"] < 0).sum())
        stables = len(connues) - hausses - baisses
        echange = float(jour["volume_fcfa"].sum(skipna=True))
        mediane = connues["variation"].median() if not connues.empty else None

        # La météo du marché : une image que tout le monde comprend.
        if connues.empty:
            meteo = ("🌤️", "Une seule séance en archive" if len(dates) < 2 else
                     "Pas assez d'historique",
                     "Les variations apparaîtront dès la deuxième."
                     if len(dates) < 2 else
                     "L'archive ne remonte pas encore aussi loin.")
        elif hausses > 1.5 * max(baisses, 1) and (mediane or 0) >= 0:
            meteo = ("☀️", beau,
                     f"La majorité des actions a monté : {hausses} en hausse "
                     f"contre {baisses} en baisse.")
        elif baisses > 1.5 * max(hausses, 1) and (mediane or 0) <= 0:
            meteo = ("🌧️", difficile,
                     f"La majorité des actions a baissé : {baisses} en baisse "
                     f"contre {hausses} en hausse.")
        else:
            meteo = ("⛅", partage,
                     f"{hausses} actions montent, {baisses} baissent, "
                     f"{stables} ne bougent pas.")
        typique = ("" if mediane is None else
                   '<div class="typique"><div class="echeance">Action typique'
                   f'</div>{_pastille(mediane)}</div>')
        _bloc(f'<div class="carte meteo anime"><span class="emoji">{meteo[0]}'
              f'</span><div><h3>{meteo[1]}</h3><p>{meteo[2]}</p></div>'
              f'{typique}</div>')

        _grille([
            _stat("Séance", pedagogie.jour(derniere),
                  f"{_entier(len(dates))} séances en archive"
                  if recul == 1 or len(dates) <= recul else
                  f"comparée à celle du {pedagogie.jour(dates[-1 - recul])}",
                  D_BLEU, "📅", 1),
            _stat("Montent", "", "actions en hausse", D_VERT, "🚀", 2,
                  nombre=hausses),
            _stat("Baissent", "", "actions en baisse", D_ROUGE, "📉", 3,
                  nombre=baisses),
            _stat("Argent échangé", pedagogie.montant(echange),
                  "sur toute la séance" if recul == 1 else
                  f"en {recul} séances", D_VIOLET, "💸", 4),
        ], mini=240, telephone=150)

        if not connues.empty:
            total = max(len(connues), 1)
            _bloc(
                '<div class="carte anime d5">'
                f'<div style="display:flex;justify-content:space-between;'
                f'font-weight:700;margin-bottom:.5rem;gap:.5rem;flex-wrap:wrap">'
                f'<span style="color:{_encre(HAUSSE)}">▲ {hausses} en hausse</span>'
                f'<span style="color:{DOUX}">● {stables} stables</span>'
                f'<span style="color:{_encre(BAISSE)}">▼ {baisses} en baisse</span></div>'
                '<div class="jauge" style="height:16px;gap:3px;background:none">'
                f'<div style="flex:{hausses / total} 0 0;background:{HAUSSE};'
                'border-radius:999px"></div>'
                f'<div style="flex:{stables / total} 0 0;background:{STABLE};'
                'border-radius:999px;animation-delay:.15s"></div>'
                f'<div style="flex:{baisses / total} 0 0;background:{BAISSE};'
                'border-radius:999px;animation-delay:.3s"></div></div></div>')
            if recul > 1:
                absentes = len(jour) - len(connues)
                st.caption(
                    "Prix seuls : un dividende versé entre-temps n'est pas "
                    "compté, alors qu'il fait baisser le prix le jour où il est "
                    "détaché."
                    + (f" {absentes} action{'s' if absentes > 1 else ''} trop "
                       f"récente{'s' if absentes > 1 else ''} pour cette période "
                       f"{'sont laissées' if absentes > 1 else 'est laissée'} de "
                       "côté." if absentes else ""))

            montee = connues[connues["variation"] > 0].nlargest(5, "variation")
            descente = connues[connues["variation"] < 0].nsmallest(5, "variation")
            actives = jour[jour["volume_fcfa"] > 0].nlargest(5, "volume_fcfa")
            _grille([
                f'<div class="cellule">{_titre_html(titre)}'
                f'<div class="carte palmares anime">{contenu}</div></div>'
                for titre, contenu in (
                    ("🚀 Les plus fortes hausses",
                     _palmares(montee, HAUSSE) if not montee.empty
                     else f'<p style="color:{DOUX}">Aucune hausse.</p>'),
                    ("📉 Les plus fortes baisses",
                     _palmares(descente, BAISSE) if not descente.empty
                     else f'<p style="color:{DOUX}">Aucune baisse.</p>'),
                    ("💸 Les plus échangées",
                     _palmares(actives, VIOLET, "volume_fcfa", lambda v: (
                         f'<span class="pastille" style="background:'
                         f'{_rgba(VIOLET, .14)};color:{_encre(VIOLET)}">'
                         f'{pedagogie.montant(v, "")}</span>'))
                     if not actives.empty
                     else f'<p style="color:{DOUX}">Aucun échange.</p>'))
            ], mini=300)

            if connues["secteur"].notna().any():
                _titre("🧭 Les secteurs",
                       "La variation typique (médiane) des actions de chaque "
                       "famille de métiers.")
                par_secteur = (connues.dropna(subset=["secteur"])
                               .groupby("secteur")["variation"].median()
                               .sort_values(ascending=False))
                cartes = []
                for i, (nom, var) in enumerate(par_secteur.items(), start=1):
                    emo, teinte = _secteur(nom)
                    cartes.append(
                        f'<div class="carte secteur anime d{min(i, 7)}" '
                        f'style="border-top-color:{teinte};background:'
                        f'linear-gradient(180deg,{_rgba(teinte, .14)},{SURFACE} 70%)">'
                        f'<div class="emo">{emo}</div>'
                        f'<div class="nomsec">{_cesure(html.escape(nom))}</div>'
                        f'{_pastille(var)}</div>')
                _grille(cartes, mini=140, telephone=140)

        _titre("📋 Toutes les actions",
               "Cliquez sur un titre de colonne pour trier, ou sur une ligne "
               "pour ouvrir la fiche de la société.")
        c = st.columns([2, 2, 1], vertical_alignment="bottom")
        cherche = _sans_accent(c[0].text_input(
            "Chercher une société", placeholder="🔍 nom, symbole ou secteur",
            key="cherche_societe").strip())
        voulus = c[1].multiselect(
            "Secteurs", sorted(jour["secteur"].dropna().unique()),
            placeholder="Tous les secteurs", key="filtre_secteurs")
        tableau = jour[["ticker", "nom", "secteur", "cloture", "variation",
                        "volume_fcfa"]].sort_values("variation", ascending=False)
        if cherche:
            tableau = tableau[[
                cherche in _sans_accent(f"{t} {_nom(t)} {secteurs_par_valeur.get(t)}")
                for t in tableau["ticker"]]]
        if voulus:
            tableau = tableau[tableau["secteur"].isin(voulus)]
        c[2].download_button(
            "⬇️ Tableur", tableau.set_axis(
                ["symbole", "societe", "secteur", "prix_fcfa", "variation",
                 "echange_fcfa"], axis=1).to_csv(
                     index=False, sep=";", decimal=",").encode("utf-8-sig"),
            file_name=f"brvm_{derniere}.csv", mime="text/csv", width="stretch",
            on_click="ignore",
            help="Le tableau ci-dessous, à ouvrir dans un tableur.")
        if tableau.empty:
            st.info("Aucune action ne correspond. Effacez la recherche ou "
                    "choisissez un autre secteur.")
        else:
            recents = cours[cours["date"].isin(dates[-60:])]
            courbes = (recents.dropna(subset=["cloture"]).sort_values("date")
                       .groupby("ticker")["cloture"].apply(list))
            tableau.insert(5, "tendance", tableau["ticker"].map(courbes))
            choisie = st.dataframe(
                tableau.style.map(
                    lambda v: f"color:{_encre(_couleur(v))};font-weight:700",
                    subset=["variation"]),
                width="stretch", hide_index=True,
                height=min(420, 38 + 35 * len(tableau)),
                key=_cle_tableau("seance"), on_select="rerun",
                selection_mode=["single-row", "single-cell"],
                column_config={
                    "ticker": st.column_config.TextColumn("Symbole"),
                    "nom": st.column_config.TextColumn("Société"),
                    "secteur": st.column_config.TextColumn("Secteur"),
                    "cloture": st.column_config.NumberColumn(
                        "Prix (FCFA)", format="localized"),
                    "variation": st.column_config.NumberColumn(
                        "Variation", format="percent",
                        help="Du prix de clôture, sur la période choisie en "
                             "haut de la page."),
                    "tendance": st.column_config.LineChartColumn(
                        "3 derniers mois",
                        help="La forme de la courbe sur 60 séances. Chaque "
                             "courbe a sa propre échelle : elles ne se "
                             "comparent pas entre elles."),
                    "volume_fcfa": st.column_config.NumberColumn(
                        "Échangé (FCFA)", format="localized",
                        help="Montant total des achats et ventes de la "
                             "période."),
                })
            _ouvrir_la_fiche(choisie, tableau["ticker"].tolist())
        _legende(
            "**La période** en haut de la page change tout ce qui suit : la "
            "météo, les palmarès, les secteurs et le tableau. Une semaine "
            "compte 5 séances, un mois 21, six mois 125, un an 250.",
            "**Météo** ☀️ / ⛅ / 🌧️ : plus d'actions en hausse, autant des deux, "
            "ou plus d'actions en baisse.",
            "**Action typique** : la variation *médiane* — la moitié des actions "
            "a fait mieux, l'autre moitié moins bien. Même lecture pour les "
            "secteurs.",
            "**Vert ▲** = le prix a monté sur la période, "
            "**rouge ▼** = il a baissé, **gris ●** = il n'a pas bougé.",
            "**Barre tricolore** : la part des actions qui montent, ne bougent "
            "pas, ou baissent.",
            "**Jauges des palmarès** : la première du classement remplit la "
            "barre, les autres se mesurent à elle.",
            "**Argent échangé** : la somme de tous les achats. "
            "Une séance calme n'est pas une mauvaise séance.",
        )


# --- 🔎 Une action ----------------------------------------------------------
if onglets["action"].open:
    with onglets["action"]:
        # La société choisie va dans l'URL : une fiche se partage par son
        # lien, `?onglet=action&valeur=SNTS`.
        _demandee = st.query_params.get("valeur")
        if "valeur" not in st.session_state and _demandee in COTEES:
            st.session_state["valeur"] = _demandee
        g, d = st.columns([4, 1.3], vertical_alignment="bottom")
        choix = g.selectbox(
            "Choisissez une société (tapez son nom pour la chercher)", COTEES,
            format_func=_choix, key="valeur", persist_state="session")
        if st.query_params.get("valeur") != choix:
            st.query_params["valeur"] = choix
        d.button("⚖️ Comparer", key="vers_comparer", width="stretch",
                 on_click=_comparer_au_secteur, args=(choix,),
                 help="La mettre à côté de deux actions du même secteur.")

        serie = (cours[cours["ticker"] == choix].dropna(subset=["cloture"])
                 .sort_values("date"))
        mesures = fiche.mesurer(cours, fondamentaux, choix,
                                agitation_du_marche(cours, CLE), SEUIL_LIQUIDITE)
        if mesures is None:
            st.warning("Aucun prix connu pour cette société.")
            st.stop()
        prix, variation = mesures.prix, mesures.variation
        secteur = secteurs_par_valeur.get(choix)
        emo, teinte = _secteur(secteur)
        nom = _nom(choix)

        if mesures.date != derniere:
            st.warning(f"⚠️ Pas de prix pour {choix} à la dernière séance : le "
                       f"dernier connu date du {pedagogie.jour(mesures.date)}.")

        _bloc(
            f'<div class="carte anime" style="border-left:8px '
            f'solid {teinte};background:linear-gradient(120deg,'
            f'{_rgba(teinte, .16)},{SURFACE} 65%)">'
            '<div style="display:flex;flex-wrap:wrap;gap:1rem;'
            'align-items:center;justify-content:space-between">'
            '<div style="display:flex;gap:1rem;align-items:center">'
            f'<div style="font-size:2.6rem">{emo}</div>'
            f'<div><div style="font-size:1.5rem;font-weight:800;line-height:1.2">'
            f'{html.escape(nom)}</div>'
            f'<div style="color:{DOUX};font-weight:600">{html.escape(choix)} · '
            f'{_texte(secteur, "secteur inconnu")}</div></div></div>'
            '<div>'
            f'<div class="echeance" style="margin-bottom:.1rem">'
            f'Prix d\'une action</div>'
            f'<div style="font-size:2.4rem;font-weight:800;line-height:1.15;'
            f'letter-spacing:-.02em">{pedagogie.montant(prix)}</div>'
            + (_pastille(variation) + f' <span style="color:{DOUX}">'
               'sur la séance</span>' if variation is not None else "")
            + '</div></div></div>')

        # Ce que seraient devenus 100 000 FCFA placés il y a 1 mois, 1 an, 5 ans.
        cartes = []
        for i, (pas, mot, couleurs, icone) in enumerate((
                (21, "1 mois", D_BLEU, "🗓️"), (250, "1 an", D_VIOLET, "📆"),
                (1250, "5 ans", D_ORANGE, "⏳")), start=1):
            evol = fiche.evolution(serie, pas)
            cartes.append(
                _stat(f"Sur {mot}", "—", "pas assez d'historique", couleurs,
                      icone, i) if evol is None else
                _stat(f"Sur {mot}",
                      f"{_fleche(evol)} {pedagogie.pourcentage(evol)}",
                      "100 000 FCFA seraient devenus "
                      f"{pedagogie.montant(100_000 * (1 + evol))}",
                      couleurs, icone, i))
        _grille(cartes, mini=260, telephone=150)
        st.caption("Évolution du prix seul : sans les dividendes reçus et sans "
                   "les frais d'achat et de vente. Le passé ne dit pas l'avenir.")

        # Dit en clair, parce que le lecteur a connu l'ancien prix : SNTS
        # valait 43 850 FCFA la veille, et la courbe affiche 4 385.
        for _e in fractionnements[fractionnements["ticker"] == choix] \
                .itertuples():
            _rapport = float(_e.rapport)
            st.info(
                f"✂️ **Action fractionnée le {pedagogie.jour(_e.date)}** : "
                f"{fractionnement.decrire(_e)}. "
                + (f"Chaque action a été remplacée par {_rapport:g} actions "
                   f"{_rapport:g} fois moins chères : la valeur détenue n'a "
                   "pas changé. " if _rapport >= 1 else
                   f"{1 / _rapport:g} actions ont été regroupées en une, "
                   f"{1 / _rapport:g} fois plus chère : la valeur détenue "
                   "n'a pas changé. ")
                + "Pour que les prix restent comparables, ceux d'avant "
                "cette date sont "
                + (f"divisés par {_rapport:g}" if _rapport >= 1 else
                   f"multipliés par {1 / _rapport:g}")
                + ", et les dividendes aussi — comme s'il y avait toujours "
                "eu autant d'actions qu'aujourd'hui.")

        versements = (dividendes[dividendes["ticker"] == choix]
                      if not dividendes.empty else pd.DataFrame())
        if len(serie) >= 2:
            _titre("📈 L'évolution du prix")
            periodes = {"1 mois": 21, "6 mois": 125, "1 an": 250,
                        "5 ans": 1250, "Tout": None}
            periode = st.segmented_control(
                "Période", list(periodes), default="1 an", required=True,
                key="periode", persist_state="session",
                label_visibility="collapsed")
            n = periodes[periode]
            vue = serie.tail(n + 1) if n else serie
            vue = vue.assign(jour=pd.to_datetime(vue["date"])) \
                .reset_index(drop=True)
            detachements = pd.DataFrame()
            if not versements.empty:
                detachements = versements.assign(
                    jour=pd.to_datetime(versements["date_detachement"]))
                detachements = detachements.loc[
                    detachements["jour"].between(vue["jour"].iloc[0],
                                                 vue["jour"].iloc[-1]),
                    ["jour", "montant"]]
            st.altair_chart(_graphique_prix(vue, detachements), width="stretch")
            if vue["volume_fcfa"].fillna(0).sum() > 0:
                st.altair_chart(_graphique_echanges(vue), width="stretch")
            st.caption("Survolez la courbe pour lire le prix d'un jour. Verte "
                       "si le prix a monté sur la période choisie, rouge sinon."
                       + ("" if detachements.empty else
                          " 💰 marque le jour où un dividende a été détaché : "
                          "le prix baisse souvent d'autant ce jour-là."))

        # --- La fiche avant d'acheter ou de vendre ------------------------
        _titre("🧭 Avant d'acheter ou de vendre : la fiche",
               "Six points à regarder. ✅ point fort · 🟡 correct · "
               "⚠️ vigilance · ℹ️ à savoir.")

        phrase = {
            "bon": "S'échange presque tous les jours : on achète et on revend "
                   "sans trop attendre.",
            "moyen": "S'échange régulièrement, mais pas en grande quantité : un "
                     "gros ordre peut prendre plusieurs séances.",
            "attention": "Très peu échangée : vous pourriez attendre longtemps "
                         "pour revendre, ou devoir baisser votre prix.",
        }[mesures.niveau_liquidite]
        points = [(
            "💧", "Facile à revendre ?",
            f"{pedagogie.montant(mesures.liquidite)} / séance",
            mesures.niveau_liquidite,
            f"{phrase} "
            + (f"Échangée à chacune des {mesures.seances_observees} dernières "
               "séances." if not mesures.seances_vides else
               f"Aucun échange lors de {mesures.seances_vides} des "
               f"{mesures.seances_observees} dernières séances."))]

        if mesures.agitation is not None:
            comparaison = {"bon": "plus calme que", "moyen": "comparable à",
                           "attention": "plus agité que"}[mesures.niveau_agitation]
            points.append((
                "🎢", "Prix agité ?", f"±\u00a0{_pct(mesures.agitation)}",
                mesures.niveau_agitation,
                f"En une semaine ordinaire, son prix varie d'environ "
                f"±\u00a0{_pct(mesures.agitation)}. C'est {comparaison} l'action "
                f"typique (±\u00a0{_pct(mesures.agitation_typique)})."))

        if mesures.chute is not None:
            points.append((
                "🪂", "Pire chute (1 an)", _pct(mesures.chute, signe=True),
                mesures.niveau_chute,
                "Au pire moment de l'année écoulée, une personne qui avait "
                f"acheté au plus haut perdait {_pct(-mesures.chute)}. C'est le "
                "genre de baisse qu'il faut être prêt à supporter."))
            points.append((
                "🏔️", "Sur un an",
                f"{_pct(prix / mesures.haut_an - 1, signe=True)} du plus haut",
                "info",
                f"Plus haut de l'année : {pedagogie.montant(mesures.haut_an)}, "
                f"plus bas : {pedagogie.montant(mesures.bas_an)}. Un prix proche "
                "du plus bas n'est pas forcément une bonne affaire, ni "
                "l'inverse."))

        if mesures.annees_connues and mesures.annees_payees:
            complet = mesures.annees_payees == mesures.annees_connues
            points.append((
                "💰", "Dividendes ?", f"{_pct(mesures.rendement)} par an",
                mesures.niveau_dividende,
                f"Un dividende est connu pour {mesures.annees_payees} des "
                f"{mesures.annees_connues} dernières années. Le plus récent "
                f"({pedagogie.montant(mesures.dividende)} net par action) "
                "rapporte ce pourcentage au prix actuel."
                + ("" if complet else
                   " Une année absente peut venir d'un trou dans la "
                   "source, pas forcément d'une absence de versement.")))
        elif mesures.annees_connues:
            points.append((
                "💰", "Dividendes ?", "aucun connu", "attention",
                f"Aucun dividende trouvé pour les {mesures.annees_connues} "
                "dernières années. Si elle n'en verse pas, tout le gain devra "
                "venir de la hausse du prix, la partie la moins prévisible."))

        aller_retour = (1 + FRAIS_PAR_SENS / 100) / (1 - FRAIS_PAR_SENS / 100) - 1
        points.append((
            "💸", "Frais", f"≈ {_pct(aller_retour)}",
            "info",
            f"Un achat puis une revente coûtent environ {_pct(aller_retour)} "
            "(courtage, commissions, écart de prix). Le prix doit donc monter "
            "d'au moins autant pour que vous ne perdiez rien."))
        _grille([_point(*point, i) for i, point in enumerate(points, start=1)],
                mini=300)

        # --- Le simulateur ------------------------------------------------
        _titre("🧮 Simuler un achat",
               "Ce que vous payez vraiment, et à partir de quel prix vous "
               "commencez à gagner.")
        with st.container(border=True):
            g, d = st.columns(2)
            somme = g.number_input(
                "Somme que vous voulez investir (FCFA)", min_value=10_000,
                max_value=1_000_000_000, value=500_000, step=50_000,
                key="sim_somme")
            frais = d.slider(
                "Frais par opération (%)", 0.0, 3.0, FRAIS_PAR_SENS, 0.1,
                key="sim_frais",
                help="Demandez le tarif exact à votre SGI. Il est payé à "
                     "l'achat ET à la vente.") / 100
            unitaire = prix * (1 + frais)
            actions = int(somme // unitaire) if unitaire > 0 else 0
            depense = actions * unitaire
            equilibre = prix * (1 + frais) / (1 - frais) if frais < 1 else prix
            _grille([
                _stat("Actions achetées", _entier(actions),
                      f"pour {pedagogie.montant(depense)} frais compris",
                      D_BLEU, "🧾", 1),
                _stat("Prix pour ne rien perdre", pedagogie.montant(equilibre),
                      f"à la revente, soit {_pct(equilibre / prix - 1, signe=True)}",
                      D_ORANGE, "⚖️", 2),
                _stat("Demain, au plus bas",
                      pedagogie.montant(prix * (1 - LIMITE_SEANCE)),
                      "−7,5 % : la baisse maximale autorisée en une séance",
                      D_ROUGE, "🧱", 3),
                _stat("Demain, au plus haut",
                      pedagogie.montant(prix * (1 + LIMITE_SEANCE)),
                      "+7,5 % : la hausse maximale autorisée en une séance",
                      D_VERT, "🚀", 4),
            ], mini=230, telephone=140)
            if actions == 0:
                st.warning("Cette somme ne suffit pas pour acheter une seule "
                           "action à ce prix, frais compris.")
            st.caption("💡 Conseil de prudence : passez un ordre « à cours "
                       "limité » (vous fixez le prix maximum à l'achat, ou "
                       "minimum à la vente), surtout sur une action peu "
                       "échangée.")

        par_an = fondamentaux[(fondamentaux["ticker"] == choix)
                              & (fondamentaux["indicateur"] == "dividende")]
        if not par_an.empty:
            _titre("💰 Les dividendes versés",
                   "Le dividende net (après impôt) d'une action, au titre de "
                   "chaque année — source : sikafinance.")
            par_an = par_an.assign(
                annee="Exercice " + par_an["date"].str[:4],
                texte=par_an["valeur"].map(pedagogie.montant)) \
                .sort_values("date")
            st.altair_chart(_barres_etiquetees(
                par_an, "valeur", "annee", "texte", VIOLET,
                [alt.Tooltip("annee:N", title="Année"),
                 alt.Tooltip("valeur:Q", title="Dividende net (FCFA)",
                             format=",.1~f")], hauteur=34), width="stretch")
        if not versements.empty:
            dernier_v = versements.sort_values("date_detachement").iloc[-1]
            st.info(f"📅 Dernier détachement connu : le "
                    f"**{pedagogie.jour(dernier_v['date_detachement'])}**, "
                    f"{pedagogie.montant(dernier_v['montant'])} par action "
                    "selon brvm.org. Ce montant peut différer du dividende net "
                    "ci-dessus : brvm.org annonce parfois le montant avant "
                    "impôt, ou un versement en plusieurs fois. Pour toucher un "
                    "dividende, il faut détenir l'action **avant** le jour du "
                    "détachement — la vendre juste avant, c'est y renoncer.")
        elif par_an.empty:
            st.info("Aucun dividende connu pour cette société dans l'archive.")

        # --- La prévision, en dernier : c'est le calcul le plus long ------
        _titre("🔮 Et dans les mois qui viennent ?",
               "L'avis du modèle de prévision, à un mois et à un trimestre — "
               "un indice, pas une promesse.")
        devins = {h: prevoir(cours, referentiel, CLE, h) for h in HORIZONS}
        # Trois issues par échéance : un avis sur cette action, le silence
        # d'un devin qui a échoué, ou rien — l'action n'est pas notée.
        avis, silences = {}, {}
        for horizon, devin in devins.items():
            if not devin["pret"]:
                continue
            if devin["echoue"]:
                silences[horizon] = devin
                continue
            ligne = devin["probas"][devin["probas"]["ticker"] == choix]
            if not ligne.empty:
                avis[horizon] = (ligne.iloc[0], len(devin["probas"]))
        if not any(devin["pret"] for devin in devins.values()):
            st.info("Pas encore assez d'historique pour une prévision.")
        elif not avis and not silences:
            st.info(f"Pas de prévision pour {choix} : le modèle ne note que "
                    "les actions échangées à la dernière séance, et dont "
                    "l'historique est assez long.")
        else:
            cartes = []
            for i, horizon in enumerate(HORIZONS, start=1):
                regle = ""
                if horizon in silences:
                    symbole, titre_m, teinte_m = "🤐", "Le devin se tait", STABLE
                    texte = (f"{_phrase(_silence(silences[horizon]))} : il ne "
                             "donne pas d'avis à cette échéance tant que c'est "
                             "le cas.")
                elif horizon not in avis:
                    symbole, titre_m, teinte_m = "➖", "Pas de prévision", STABLE
                    texte = "Le modèle ne note pas cette action à cette échéance."
                else:
                    ligne, notees = avis[horizon]
                    symbole, titre_m, teinte_m = _meteo_prevision(
                        float(ligne["rang_combine"]))
                    texte = (
                        f'<b>{pedagogie.ordinal(int(ligne.name) + 1)}</b> sur '
                        f'{notees} au classement du modèle. Il estime à '
                        f'<b>{_pct(ligne["probabilite"])}</b> ses chances de '
                        'faire mieux que la moitié des actions du marché.')
                    regle = _regle_piece(float(ligne["probabilite"]))
                cartes.append(
                    f'<div class="carte anime d{i}" style="border-left:8px '
                    f'solid {teinte_m};background:linear-gradient(120deg,'
                    f'{_rgba(teinte_m, .14)},{SURFACE} 60%)">'
                    f'<div class="echeance">{HORIZONS[horizon]["bouton"]} · '
                    f'{horizon} séances</div>'
                    f'<div class="meteo"><span class="emoji">{symbole}</span>'
                    f'<div><h3>{titre_m}</h3><p>{texte}</p></div></div>'
                    f'{regle}</div>')
            _grille(cartes, mini=360)
            # La réserve de l'onglet Prédictions vaut aussi ici : sans elle, une
            # carte ☀️ au trimestre se lirait comme un avis aussi solide que
            # celui du mois.
            fragiles = [HORIZONS[h]["un"] for h, devin in devins.items()
                        if h in avis and devin["avantage"].get("dates")
                        and not devin["avantage"].get("significatif")]
            phrases = []
            if avis:
                phrases.append("Une pièce de monnaie ferait 50 %. Le modèle ne "
                               "s'en écarte que de quelques points : c'est un "
                               "léger penchant, pas une certitude.")
            if len(avis) > 1:
                phrases.append("Il est entraîné à part pour chaque échéance, "
                               "d'où deux avis qui peuvent différer.")
            if fragiles:
                jointes = " et d'".join(fragiles)
                phrases.append(f"À l'échéance d'{jointes}, même l'avance de ses "
                               "favorites n'est pas démontrée.")
            phrases.append("Tous les détails dans l'onglet 🔮 Prédictions.")
            st.caption(" ".join(phrases))

        _legende(
            "**Les 100 000 FCFA** : ce qu'aurait donné un achat il y a 1 mois, "
            "1 an ou 5 ans, au prix seul (sans dividendes ni frais).",
            "**La courbe** : « plus haut » et « plus bas » sont ceux de la "
            "période choisie, 💰 un jour de détachement de dividende.",
            "**L'argent échangé** : ce qui s'est acheté et vendu ce jour-là, "
            "ou ce mois-là au-delà de deux ans. De longs creux annoncent une "
            "action difficile à revendre.",
            "**La fiche** : ✅ point fort, 🟡 correct, ⚠️ point de vigilance, "
            "ℹ️ simple information. Aucun point ne suffit à décider seul.",
            "**Facile à revendre ?** : le montant échangé un jour ordinaire "
            "(médiane des 60 dernières séances). Sous "
            f"{pedagogie.montant(SEUIL_LIQUIDITE)}, revendre peut être lent.",
            "**Prix agité ?** : l'écart habituel du prix sur "
            "une semaine, mesuré sur un an, comparé à l'action typique.",
            "**Prix pour ne rien perdre** : le prix de revente qui rembourse "
            "exactement vos frais d'achat et de vente.",
            "**±7,5 %** : la BRVM interdit à un prix de varier de plus de 7,5 % "
            "en une séance.",
            "**✂️ Action fractionnée** : la société a découpé chaque action en "
            "plusieurs, moins chères. Les prix et les dividendes d'avant sont "
            "ramenés à l'action d'aujourd'hui, pour que la courbe ne montre "
            "pas une chute qui n'a pas eu lieu.",
            "**La météo de la prévision** : ☀️ dans le tiers le mieux placé "
            "par le modèle, ⛅ dans le tiers du milieu, 🌧️ dans le dernier "
            "tiers. La règle colorée place l'action entre 40 % et 60 % de "
            "chances, autour du 🪙 50 % d'un pile ou face.",
            "**Le mois / le trimestre qui vient** : les 20 ou 60 prochaines "
            "séances de bourse à partir de la dernière clôture, et non le "
            "mois du calendrier.",
            "**🤐 Le devin se tait** : à une échéance où il n'a pas fait ses "
            "preuves sur les années qu'il n'avait jamais vues, il ne donne "
            "pas d'avis plutôt qu'un avis qu'il ne peut pas défendre.",
        )


# --- ⚖️ Comparer ------------------------------------------------------------
def _teintes_comparees(choisies: list[str]) -> dict[str, str]:
    """Une couleur par action, qui ne change pas quand on en retire une autre.

    La couleur suit l'action et non sa place dans la liste : retirer la
    première ferait sinon passer la deuxième du orange au violet, et le
    lecteur suivrait la mauvaise courbe.
    """
    places = {t: p for t, p in st.session_state.get("places", {}).items()
              if t in choisies}
    for ticker in choisies:
        if ticker not in places:
            places[ticker] = next(p for p in range(len(COURBES))
                                  if p not in places.values())
    st.session_state["places"] = places
    return {t: COURBES[places[t]] for t in choisies}


def _ecarter(valeurs: pd.Series, minimum: float) -> pd.Series:
    """Des étiquettes assez espacées pour ne pas s'écrire l'une sur l'autre."""
    rangees = valeurs.sort_values()
    places, precedente = {}, -float("inf")
    for cle, valeur in rangees.items():
        precedente = max(float(valeur), precedente + minimum)
        places[cle] = precedente
    # Le paquet a été poussé vers le haut : on le recentre sur les courbes.
    places = pd.Series(places)
    return places - (places - rangees).mean()


def _graphique_comparaison(valeurs: pd.DataFrame, teintes: dict[str, str]):
    """100 000 FCFA dans chaque action, depuis le même jour."""
    large = valeurs.reset_index().rename(columns={"index": "date"})
    large["jour"] = pd.to_datetime(large["date"])
    longue = large.melt(id_vars=["jour"], value_vars=list(teintes),
                        var_name="ticker", value_name="valeur")
    debut, fin = large["jour"].iloc[0], large["jour"].iloc[-1]
    bas, haut = float(longue["valeur"].min()), float(longue["valeur"].max())
    marge = .06 * ((haut - bas) or 1)
    couleurs = alt.Color("ticker:N", legend=None, scale=alt.Scale(
        domain=list(teintes), range=list(teintes.values())))
    # Un peu de place à droite, pour nommer chaque courbe à son extrémité.
    x = alt.X("jour:T", title=None,
              scale=alt.Scale(domain=[debut.isoformat(),
                                      (fin + (fin - debut) * .1).isoformat()]),
              axis=alt.Axis(
                  # Rien d'écrit sous cette place : ce serait une date à venir.
                  labelExpr=f"datum.value <= {fin.timestamp() * 1000:.0f} ? "
                            "timeFormat(datum.value, "
                            f"'{_format_dates(debut, fin)}') : ''",
                  tickCount=7, grid=False, ticks=False, labelOverlap=True))
    y = alt.Y("valeur:Q", title=None,
              scale=alt.Scale(domain=[bas - marge, haut + marge], zero=False,
                              nice=False),
              axis=alt.Axis(format=",.0f", tickCount=6, **MARGE_AXE))
    courbes = alt.Chart(longue).mark_line(
        strokeWidth=2.5, interpolate="monotone").encode(x=x, y=y, color=couleurs)
    depart = alt.Chart(pd.DataFrame({"y": [100_000]})).mark_rule(
        color=DOUX, strokeDash=[5, 4]).encode(y="y:Q")

    hauteur = 360
    bouts = valeurs.iloc[-1].rename("valeur")
    places = _ecarter(bouts, 19 / hauteur * (haut - bas + 2 * marge))
    etiquettes = pd.DataFrame({
        "ticker": places.index, "valeur": places.to_numpy(),
        "jour": fin + (fin - debut) * .018})
    noms_ = alt.Chart(etiquettes).encode(x="jour:T", y="valeur:Q")

    survol = alt.selection_point(nearest=True, on="pointermove",
                                 fields=["jour"], empty=False)
    curseur = alt.Chart(large).mark_rule(color=DOUX, strokeWidth=1).encode(
        x="jour:T").transform_filter(survol)
    points = alt.Chart(longue).mark_point(
        size=80, filled=True, stroke=FOND, strokeWidth=2, opacity=1).encode(
        x="jour:T", y="valeur:Q", color=couleurs).transform_filter(survol)
    capteur = alt.Chart(large).mark_rule(strokeWidth=20, opacity=0).encode(
        x="jour:T",
        tooltip=[alt.Tooltip("jour:T", title="Date", format="%d/%m/%Y")]
        + [alt.Tooltip(f"{t}:Q", title=t, format=",.0f") for t in teintes]
    ).add_params(survol)
    return alt.layer(
        depart, courbes,
        noms_.mark_point(shape="square", size=70, filled=True, opacity=1)
        .encode(color=couleurs),
        noms_.mark_text(align="left", dx=8, color=ENCRE, fontSize=12,
                        fontWeight="bold").encode(text="ticker:N"),
        curseur, points, capteur
    ).properties(height=hauteur,
                 title=_titre_axe("Ce que 100 000 FCFA seraient devenus"))


if onglets["comparer"].open:
    with onglets["comparer"]:
        # Comme la fiche, une comparaison se partage par son lien :
        # `?onglet=comparer&comparer=SNTS,ORAC`.
        if "comparees" not in st.session_state:
            _demandees = list(dict.fromkeys(
                t for t in (st.query_params.get("comparer") or "").split(",")
                if t in COTEES))[:len(COURBES)]
            st.session_state["comparees"] = (
                _demandees or fiche.plus_echangees(cours, 3))
        comparees = st.multiselect(
            f"Choisissez 2 à {len(COURBES)} sociétés", COTEES,
            format_func=_choix, max_selections=len(COURBES), key="comparees",
            persist_state="session", placeholder="Tapez un nom ou un symbole")
        if st.query_params.get("comparer") != ",".join(comparees):
            st.query_params["comparer"] = ",".join(comparees)

        if len(comparees) < 2:
            st.info("⚖️ Choisissez au moins deux sociétés pour les comparer. "
                    "Astuce : le bouton « Comparer » de la fiche d'une action "
                    "la met à côté de deux autres du même secteur.")
        else:
            teintes = _teintes_comparees(comparees)
            toutes = {t: fiche.mesurer(cours, fondamentaux, t,
                                       agitation_du_marche(cours, CLE),
                                       SEUIL_LIQUIDITE) for t in comparees}

            _titre("📈 Même somme, même jour de départ",
                   "Ce qu'un achat de 100 000 FCFA dans chacune vaudrait "
                   "aujourd'hui, au prix seul.")
            reculs = {"1 mois": 21, "6 mois": 125, "1 an": 250,
                      "5 ans": 1250, "Tout": None}
            recul_c = st.segmented_control(
                "Période", list(reculs), default="1 an", required=True,
                key="periode_comparer", persist_state="session",
                label_visibility="collapsed")
            valeurs = fiche.comparer(cours, comparees, reculs[recul_c])
            if len(valeurs) < 2:
                st.info("Pas assez de séances communes à ces actions pour "
                        "tracer une comparaison.")
            else:
                st.altair_chart(_graphique_comparaison(valeurs, teintes),
                                width="stretch")
                # Une action récente raccourcit la comparaison de toutes : on
                # le dit, sans quoi « 5 ans » annoncerait trois mois.
                voulu = reculs[recul_c]
                attendu = dates[-1 - voulu] if voulu and len(dates) > voulu \
                    else dates[0]
                depart_reel = str(valeurs.index[0])
                if depart_reel > attendu:
                    recente = max(comparees, key=lambda t: cours.loc[
                        cours["ticker"] == t, "date"].min())
                    st.caption(
                        f"⏱️ La comparaison commence le "
                        f"{pedagogie.jour(depart_reel)} : {recente} n'a pas de "
                        "prix avant, et partir de dates différentes "
                        "comparerait des époques plutôt que des actions.")
                else:
                    st.caption(
                        f"Départ le {pedagogie.jour(depart_reel)}. Ni "
                        "dividendes ni frais : une action qui verse beaucoup "
                        "part avec un désavantage sur cette courbe.")

            # Ce qui les distingue, avant le détail.
            _titre("🏅 Ce qui les distingue")

            def _meilleure(valeur, plus_grand: bool = True):
                notes = {t: valeur(m) for t, m in toutes.items()
                         if valeur(m) is not None}
                if len(notes) < 2:
                    return None
                return (max if plus_grand else min)(notes, key=notes.get)

            distinctions = []
            t = _meilleure(lambda m: m.liquidite)
            if t:
                distinctions.append((
                    "💧", f"{t}, la plus facile à revendre",
                    f"{pedagogie.montant(toutes[t].liquidite)} échangés lors "
                    "d'une séance ordinaire.", BLEU))
            t = _meilleure(lambda m: m.agitation, plus_grand=False)
            if t:
                distinctions.append((
                    "🧘", f"{t}, la plus calme",
                    f"Son prix varie d'environ ±\u00a0{_pct(toutes[t].agitation)} "
                    "en une semaine ordinaire.", TURQUOISE))
            t = _meilleure(lambda m: m.rendement)
            if t:
                distinctions.append((
                    "💰", f"{t}, le plus gros dividende",
                    f"{_pct(toutes[t].rendement)} du prix actuel, au titre de "
                    f"l'exercice {toutes[t].exercice}.", AMBRE))
            t = _meilleure(lambda m: m.chute)
            if t:
                distinctions.append((
                    "🪂", f"{t}, la moins secouée",
                    f"Sa pire chute de l'année : {_pct(toutes[t].chute, signe=True)}.",
                    VIOLET))
            _grille([_mot(*d, i) for i, d in enumerate(distinctions, start=1)],
                    mini=240)

            _titre("📋 Côte à côte",
                   "Les mêmes mesures que sur la fiche de chaque action : ✅ "
                   "point fort, 🟡 correct, ⚠️ vigilance.")

            def _cellule(valeur, niveau: str | None = None, note: str = "") -> str:
                marque = f" {NIVEAUX[niveau][0]}" if niveau else ""
                return (f"<td><b>{valeur}</b>{marque}"
                        + (f"<small>{note}</small>" if note else "") + "</td>")

            def _evolution(ticker: str, pas: int) -> str:
                evol = fiche.evolution(
                    cours[cours["ticker"] == ticker]
                    .dropna(subset=["cloture"]).sort_values("date"), pas)
                return (_cellule("—", note="pas assez d'historique")
                        if evol is None else f"<td>{_pastille(evol)}</td>")

            rangees = [
                ("Prix d'une action",
                 [_cellule(pedagogie.montant(m.prix)) for m in toutes.values()]),
                ("Secteur",
                 [_cellule(_texte(secteurs_par_valeur.get(t), "inconnu"))
                  for t in toutes]),
                ("Sur 1 mois", [_evolution(t, 21) for t in toutes]),
                ("Sur 1 an", [_evolution(t, 250) for t in toutes]),
                ("Sur 5 ans", [_evolution(t, 1250) for t in toutes]),
                ("💧 Facile à revendre ?",
                 [_cellule(pedagogie.montant(m.liquidite), m.niveau_liquidite,
                           "échangés par séance ordinaire")
                  for m in toutes.values()]),
                ("🎢 Prix agité ?",
                 [_cellule("—") if m.agitation is None else
                  _cellule(f"±\u00a0{_pct(m.agitation)}", m.niveau_agitation,
                           "en une semaine ordinaire")
                  for m in toutes.values()]),
                ("🪂 Pire chute (1 an)",
                 [_cellule("—") if m.chute is None else
                  _cellule(_pct(m.chute, signe=True), m.niveau_chute)
                  for m in toutes.values()]),
                ("💰 Dividende",
                 [_cellule("aucun connu", m.niveau_dividende)
                  if m.rendement is None else
                  _cellule(f"{_pct(m.rendement)} par an", m.niveau_dividende,
                           f"{pedagogie.montant(m.dividende)} net, "
                           f"exercice {m.exercice}")
                  for m in toutes.values()]),
            ]
            _html('<div class="defile" tabindex="0" role="region" '
                  'aria-label="Comparaison des actions choisies">'
                  '<table class="comparatif"><thead><tr><td></td>'
                  + "".join(f'<th scope="col"><span class="trait" style="'
                            f'background:{teintes[t]}"></span>{html.escape(t)}'
                            f'<small>{html.escape(_nom(t))}</small></th>'
                            for t in toutes)
                  + '</tr></thead><tbody>'
                  + "".join(f'<tr><th scope="row">{quoi}</th>{"".join(cellules)}'
                            '</tr>' for quoi, cellules in rangees)
                  + '</tbody></table></div>')
            st.caption("Aucune colonne ne « gagne » : une action calme, une "
                       "action généreuse et une action facile à revendre ne "
                       "répondent pas au même besoin.")
        _legende(
            "**La courbe** : la même somme placée le même jour dans chaque "
            "action. Au-dessus du pointillé, elle a pris de la valeur ; en "
            "dessous, elle en a perdu.",
            "**Une couleur par action**, la même dans la courbe et dans le "
            "tableau ; elle ne change pas quand vous en retirez une autre.",
            "**Côte à côte** : mêmes calculs et mêmes seuils que la fiche. "
            "Un ⚠️ n'interdit rien, il demande de regarder.",
            "**Le lien de la page** contient les actions choisies : copiez-le "
            "pour partager la comparaison.",
        )


# --- 💼 Portefeuille --------------------------------------------------------
def _remplacer_portefeuille(lignes: pd.DataFrame) -> None:
    """Charge un autre portefeuille, dans un éditeur neuf.

    Un nouveau numéro de version, donc une nouvelle clé : l'éditeur garde
    sinon les modifications faites sur l'ancien tableau et les réapplique,
    ligne pour ligne, au nouveau.
    """
    st.session_state["mes_lignes"] = lignes.reset_index(drop=True)
    st.session_state["version_portefeuille"] = (
        st.session_state.get("version_portefeuille", 0) + 1)


def _exemple_de_portefeuille() -> None:
    """Trois lignes fictives : les plus échangées, au prix d'il y a un an."""
    lignes = []
    for ticker, nombre in zip(fiche.plus_echangees(cours, 3), (100, 20, 50)):
        serie_ = cours[cours["ticker"] == ticker].sort_values("date")
        lignes.append((ticker, float(nombre),
                       float(serie_["cloture"].iloc[max(-251, -len(serie_))])))
    _remplacer_portefeuille(
        pd.DataFrame(lignes, columns=portefeuille.COLONNES))


if onglets["portefeuille"].open:
    with onglets["portefeuille"]:
        _titre("💼 Mes actions",
               "Une ligne par société : combien d'actions vous avez, et le "
               "prix payé pour chacune (hors frais). Le prix est facultatif.")
        version = st.session_state.get("version_portefeuille", 0)
        cle_editeur = f"editeur_{version}"
        # L'éditeur perd ses modifications quand son onglet se ferme. Il
        # repart donc du dernier état connu à chaque ouverture ; tant qu'il
        # est affiché, son point de départ ne bouge pas, sans quoi chaque
        # frappe serait appliquée deux fois.
        if cle_editeur not in st.session_state:
            st.session_state["depart_editeur"] = st.session_state.get(
                "mes_lignes", portefeuille.vide())
        saisie = st.data_editor(
            st.session_state["depart_editeur"], key=cle_editeur,
            num_rows="dynamic", hide_index=True, width="stretch",
            column_config={
                "ticker": st.column_config.SelectboxColumn(
                    "Action", options=COTEES, format_func=_choix, width="large"),
                "quantite": st.column_config.NumberColumn(
                    "Nombre d'actions", min_value=1, step=1, format="localized"),
                "prix_achat": st.column_config.NumberColumn(
                    "Prix d'achat (FCFA)", min_value=0, format="localized",
                    help="Le prix payé pour UNE action, sans les frais. "
                         "Laissez vide si vous ne le connaissez plus."),
            })
        st.session_state["mes_lignes"] = saisie.reset_index(drop=True)
        lignes, rejets = portefeuille.nettoyer(saisie, COTEES)

        c = st.columns([1, 1, 2], vertical_alignment="center")
        c[0].download_button(
            "⬇️ Garder mon fichier", portefeuille.vers_csv(lignes),
            file_name="mon_portefeuille_brvm.csv", mime="text/csv",
            width="stretch", disabled=lignes.empty, on_click="ignore",
            help="Un petit fichier à redéposer ici la prochaine fois.")
        if lignes.empty:
            c[1].button("✨ Voir un exemple", key="exemple", width="stretch",
                        on_click=_exemple_de_portefeuille)
        else:
            c[1].button("🗑️ Tout effacer", key="effacer", width="stretch",
                        on_click=_remplacer_portefeuille,
                        args=(portefeuille.vide(),))
        c[2].caption("🔒 Rien n'est enregistré, ni ici ni dans l'adresse de la "
                     "page : tout disparaît quand vous fermez l'onglet du "
                     "navigateur. Gardez votre fichier pour revenir.")

        with st.expander("📂 Reprendre un fichier gardé"):
            depot = st.file_uploader(
                "Fichier CSV", type=["csv"], key=f"depot_{version}",
                label_visibility="collapsed")
            if depot is not None:
                try:
                    lues, illisibles = portefeuille.depuis_csv(depot.getvalue())
                except ValueError as erreur:
                    st.error(f"Impossible de lire « {depot.name} » : {erreur}.")
                else:
                    st.session_state["notes_import"] = illisibles
                    _remplacer_portefeuille(lues)
                    st.rerun()
        rejets = st.session_state.get("notes_import", []) + rejets
        if rejets:
            st.warning("**Lignes à vérifier** — "
                       + " ; ".join(html.escape(r) for r in rejets) + ".")

        if lignes.empty:
            st.info("💼 Ajoutez une première ligne dans le tableau ci-dessus, ou "
                    "regardez l'exemple : vous verrez ce que vos actions "
                    "valent, ce qu'elles rapportent et de quoi elles "
                    "dépendent.")
        else:
            # Le lecteur compte peut-être encore ses actions d'avant.
            for _e in fractionnements[fractionnements["ticker"].isin(
                    lignes["ticker"])].itertuples():
                _rapport = float(_e.rapport)
                if _rapport > 1:
                    st.info(
                        f"✂️ **{_e.ticker} a été fractionnée le "
                        f"{pedagogie.jour(_e.date)}** : 1 action en est devenue "
                        f"{_rapport:g}. Si vous l'aviez achetée avant, comptez "
                        f"{_rapport:g} fois plus d'actions et divisez votre "
                        f"prix d'achat par {_rapport:g}.")

            frais = FRAIS_PAR_SENS / 100
            connus = cours.dropna(subset=["cloture"]).sort_values("date")
            derniers_prix = connus.groupby("ticker")["cloture"].last()
            derniers_div = _derniers_dividendes()
            detail = portefeuille.evaluer(
                lignes, derniers_prix, derniers_div["valeur"], frais)
            total = portefeuille.resumer(detail)

            seance = fiche.variations(cours).set_index("ticker")["variation"]
            var = detail["ticker"].map(seance)
            veille = float((detail["valeur"] / (1 + var.fillna(0))).sum())
            mouvement = total["valeur"] / veille - 1 if veille > 0 else None

            nb_secteurs = detail["ticker"].map(secteurs_par_valeur).nunique()
            _titre("📊 Où j'en suis")
            if total["gain"] is None:
                carte_gain = _stat(
                    "Si vous vendiez tout", "—",
                    "indiquez vos prix d'achat pour le savoir", D_ORANGE, "⚖️", 2)
            else:
                sans = total["sans_prix"]
                carte_gain = _stat(
                    "Si vous vendiez tout",
                    ("+" if total["gain"] > 0 else "")
                    + pedagogie.montant(total["gain"]),
                    f"soit {_pct(total['gain_pct'], signe=True)}, frais d'achat "
                    "et de vente payés"
                    + (f" · {sans} ligne{'s' if sans > 1 else ''} sans prix "
                       "d'achat non comptée" + ("s" if sans > 1 else "")
                       if sans else ""),
                    D_VERT if total["gain"] >= 0 else D_ROUGE, "⚖️", 2)
            _grille([
                _stat("Valeur aujourd'hui", pedagogie.montant(total["valeur"]),
                      f"{_fleche(mouvement)} {pedagogie.pourcentage(mouvement)} "
                      "sur la séance", D_BLEU, "💼", 1),
                carte_gain,
                _stat("Dividendes par an", pedagogie.montant(total["dividendes"]),
                      f"soit {_pct(total['rendement'])} de la valeur, si les "
                      "derniers se répètent", D_VIOLET, "💰", 3),
                _stat("Sociétés", "",
                      f"dans {nb_secteurs} secteur"
                      + ("s" if nb_secteurs > 1 else ""), D_CYAN, "🧺", 4, nombre=len(detail)),
            ], mini=240, telephone=150)

            # --- De quoi il dépend ----------------------------------------
            poids = portefeuille.concentration(detail, secteurs_par_valeur)
            mesurees = {t: fiche.mesurer(cours, fondamentaux, t,
                                         agitation_du_marche(cours, CLE),
                                         SEUIL_LIQUIDITE)
                        for t in detail["ticker"]}
            dures = [t for t, m in mesurees.items()
                     if m.niveau_liquidite == "attention"]
            _titre("🧺 De quoi dépend votre argent ?",
                   "Répartir ne fait pas gagner plus : cela évite qu'un seul "
                   "accident emporte tout.")
            _grille([
                _point("🧺", "Nombre de sociétés", str(poids["societes"]),
                       "attention" if poids["societes"] < 3 else
                       "moyen" if poids["peu_de_societes"] else "bon",
                       f"Avec {portefeuille.SOCIETES_MIN} sociétés ou plus, "
                       "une seule mauvaise nouvelle pèse moins lourd.", 1),
                _point("🎯", "La plus grosse ligne", _pct(poids["part_ligne"]),
                       "attention" if poids["ligne_lourde"] else "bon",
                       f"{html.escape(poids['ligne'])} pèse cette part du total. "
                       f"Au-delà de {_part(portefeuille.PART_LIGNE)}, le "
                       "portefeuille suit surtout cette société.", 2),
                _point("🧭", "Le plus gros secteur", _pct(poids["part_secteur"]),
                       "attention" if poids["secteur_lourd"] else "bon",
                       f"{html.escape(poids['secteur'])}. Les sociétés d'un même "
                       "secteur montent et baissent souvent pour les mêmes "
                       "raisons.", 3),
                _point("💧", "Lentes à revendre", str(len(dures)),
                       "attention" if dures else "bon",
                       ("Très peu échangées : " + ", ".join(dures) + ". Prévoyez "
                        "du temps pour les vendre." if dures else
                        "Toutes vos actions s'échangent régulièrement."), 4),
            ], mini=250)

            g, d = st.columns(2)
            par_ligne = detail.sort_values("poids", ascending=False).assign(
                texte=lambda t: t["poids"].map(_pct),
                nom=lambda t: t["ticker"].map(_nom))
            par_secteur = poids["par_secteur"].rename_axis("secteur") \
                .reset_index(name="poids")
            par_secteur["texte"] = par_secteur["poids"].map(_pct)
            for colonne, quoi, table, categorie, teinte_g in (
                    (g, "société", par_ligne, "ticker", VIOLET),
                    (d, "secteur", par_secteur, "secteur", CYAN)):
                with colonne:
                    _html(f'<div class="echeance">Par {quoi}</div>')
                    st.altair_chart(_barres_etiquetees(
                        table, "poids", categorie, "texte", teinte_g,
                        [alt.Tooltip(f"{categorie}:N", title=quoi.capitalize()),
                         alt.Tooltip("poids:Q", title="Part", format=".1%")],
                        hauteur=30), width="stretch")

            _titre("📋 Ligne par ligne",
                   "Cliquez sur une ligne pour ouvrir la fiche de la société.")
            table = par_ligne[["ticker", "nom", "quantite", "prix_achat", "prix",
                               "valeur", "gain", "gain_pct", "dividende_an"]] \
                .round({"valeur": 0, "gain": 0, "dividende_an": 0})
            choisie = st.dataframe(
                table.style.map(
                    lambda v: f"color:{_encre(_couleur(v))};font-weight:700",
                    subset=["gain", "gain_pct"]),
                width="stretch", hide_index=True, key=_cle_tableau("mes_lignes_"),
                on_select="rerun", selection_mode=["single-row", "single-cell"],
                placeholder="—",
                column_config={
                    "ticker": st.column_config.TextColumn("Symbole"),
                    "nom": st.column_config.TextColumn("Société"),
                    "quantite": st.column_config.NumberColumn(
                        "Actions", format="localized"),
                    "prix_achat": st.column_config.NumberColumn(
                        "Payée (FCFA)", format="localized"),
                    "prix": st.column_config.NumberColumn(
                        "Vaut (FCFA)", format="localized"),
                    "valeur": st.column_config.NumberColumn(
                        "Valeur (FCFA)", format="localized"),
                    "gain": st.column_config.NumberColumn(
                        "Gain net (FCFA)", format="localized",
                        help="Ce qui resterait en vendant aujourd'hui, frais "
                             "d'achat et de vente payés."),
                    "gain_pct": st.column_config.NumberColumn(
                        "Gain net", format="percent"),
                    "dividende_an": st.column_config.NumberColumn(
                        "Dividende par an (FCFA)", format="localized"),
                })
            _ouvrir_la_fiche(choisie, table["ticker"].tolist())
            st.caption(
                f"Au prix de clôture du {pedagogie.jour(derniere)}, avec des "
                f"frais de {_pct(frais)} à l'achat et autant à la vente. Les "
                "dividendes déjà reçus ne sont pas comptés dans le gain."
                + (f" Aucun dividende connu pour "
                   f"{', '.join(total['sans_dividende'])}."
                   if total["sans_dividende"] else ""))
        _legende(
            "**Valeur aujourd'hui** : le nombre d'actions multiplié par le "
            "dernier prix de clôture.",
            "**Si vous vendiez tout** : ce qui vous resterait en plus (ou en "
            "moins) de ce que vous avez payé, une fois réglés les frais "
            f"d'achat et de vente ({_pct(FRAIS_PAR_SENS / 100)} chacun).",
            "**Dividendes par an** : le dernier dividende net connu de chaque "
            "société. Rien ne garantit qu'il sera le même l'an prochain.",
            f"**Les repères** ({portefeuille.SOCIETES_MIN} sociétés, "
            f"{_part(portefeuille.PART_LIGNE)} par ligne, "
            f"{_part(portefeuille.PART_SECTEUR)} par secteur) sont des habitudes "
            "de prudence, pas des règles : ils disent où regarder.",
            "**Votre fichier** s'ouvre dans un tableur. Vous pouvez aussi "
            "l'écrire vous-même, avec les colonnes « symbole », « nombre » et "
            "« prix_achat_fcfa ».",
        )


# --- 🔮 Prédictions ---------------------------------------------------------
if onglets["predictions"].open:
    with onglets["predictions"]:
        # Toute la page suit l'échéance choisie : le bilan, la météo, l'avance
        # et les frais d'un mois ne se lisent pas avec ceux d'un trimestre.
        choisi = st.segmented_control(
            "Prévoir pour", list(HORIZONS),
            format_func=lambda h: HORIZONS[h]["bouton"],
            default=HORIZON_DEFAUT, required=True, key="horizon",
            persist_state="session", label_visibility="collapsed")
        mots = HORIZONS[choisi]
        devin = prevoir(cours, referentiel, CLE, choisi)
        if not devin["pret"]:
            st.info(
                "🔮 Le devin a besoin de plus d'historique : "
                f"{devin.get('lignes', 0)} observations sur les "
                f"{devin.get('minimum', 0)} nécessaires.")
        else:
            horizon = devin["horizon"]
            probas = devin["probas"]
            periodes = devin["periodes"]
            avantage = devin["avantage"]
            echoue = devin["echoue"]
            precision = float(periodes["precision"].mean())
            annees_gagnees = int((periodes["precision"] > 0.5).sum())
            calibree = bool(probas["calibree"].all()) if not probas.empty else False

            _html(
                '<div class="oracle anime">'
                '<div><span class="boule">🔮</span></div>'
                '<div style="flex:1;min-width:260px">'
                '<h3>La boule de cristal… honnête</h3>'
                '<p>Notre « devin » est un modèle statistique entraîné sur '
                'onze ans de séances. Il ne devine pas les prix : il classe les '
                f'actions selon leurs chances de <b>faire mieux que la moitié '
                f'du marché</b> pendant {_horizon_en_mots(horizon)}. '
                'Prévoir la bourse, c\'est presque jouer à pile ou face — et '
                + ('voici exactement ce qu\'il vaut face à une pièce.' if echoue
                   else 'voici exactement de combien il fait mieux qu\'une '
                   'pièce.')
                + '</p></div><div><span class="piece">🪙</span></div></div>')

            # LE GARDE-FOU. Quand le modèle échoue à sa porte de production,
            # `prevoir` ne rend aucune probabilité : la météo, le favori et le
            # piège des frais disparaissent de cette échéance, et le bilan
            # reste — c'est lui qui montre pourquoi. Voir `prevoir`.
            if echoue:
                st.warning(
                    f"**À l'échéance d'{mots['un']}, le devin se tait.** "
                    f"{_phrase(_silence(devin))}. Plutôt que d'afficher un "
                    "classement qu'il ne peut pas défendre, il ne donne pas de "
                    "météo à cette échéance tant que c'est le cas ; son bilan "
                    "ci-dessous montre pourquoi.")
            if devin.get("motif"):
                st.info(devin["motif"])
            if not calibree and not echoue:
                st.warning("Calibrage indisponible : les pourcentages ci-dessous "
                           "sont des rangs, pas des probabilités.")

            _titre("🎯 Le devin a-t-il eu raison par le passé ?",
                   "Testé honnêtement : chaque année, il n'avait jamais vu les "
                   "séances sur lesquelles on le juge.")
            demontree = bool(avantage.get("significatif"))
            if avantage.get("dates"):
                sens = ("de mieux que le marché" if avantage["avantage"] >= 0
                        else "d'écart avec le marché")
                carte_avance = _stat(
                    "Avance de ses 10 favorites",
                    _pct(avantage["avantage"], signe=True),
                    f"{sens}, par {mots['unite']}, en moyenne"
                    + ("" if demontree or echoue else " — pas démontrée"),
                    D_CYAN, "🚀", 3)
            else:
                carte_avance = _stat("Avance de ses favorites", "—",
                                     "pas encore mesurable", D_CYAN, "🚀", 3)
            aller_retour = 2 * FRAIS_PAR_SENS / 100
            _grille([
                _stat("Bonnes réponses", _pct(precision),
                      "en moyenne · une pièce : 50 %", D_VIOLET, "🎯", 1),
                _stat("Années au-dessus de 50\u00a0%", "",
                      f"sur {len(periodes)} années de test", D_VERT, "🏆", 2,
                      nombre=annees_gagnees),
                carte_avance,
                _stat("Frais d'un aller-retour", f"≈ {_pct(aller_retour)}",
                      "achat + revente, chez une SGI", D_ROUGE, "💸", 4),
            ], mini=240, telephone=150)

            # Plus l'échéance est longue, moins l'archive contient de périodes
            # indépendantes pour juger : une quarantaine de trimestres en onze
            # ans. L'avance peut alors rester positive sans sortir de sa marge
            # d'erreur — c'est le cas au trimestre sur l'archive d'octobre
            # 2026 —, et l'afficher sans le dire la ferait passer pour acquise.
            if avantage.get("dates") and not demontree and not echoue:
                st.warning(
                    f"**À l'échéance d'{mots['un']}, l'avance des favorites "
                    "n'est pas démontrée.** Le bilan ne repose que sur "
                    f"{avantage.get('blocs', 0)} {mots['unites']} "
                    "indépendants, et l'écart mesuré "
                    f"({_pct(avantage['avantage'], signe=True)}) reste dans sa "
                    "marge d'erreur (± "
                    f"{_pct(2 * avantage.get('erreur_type', float('nan')))}) : "
                    "il peut n'être que du hasard.")

            precisions = periodes.assign(
                annee=periodes["periode"].str[-10:-6],
                juste=periodes["precision"] > 0.5)
            # Les barres partent de la ligne des 50 % : au-dessus, le devin
            # bat la pièce ; en dessous, il fait moins bien qu'elle. L'axe
            # s'élargit plutôt que de couper une barre qui en sortirait : au
            # trimestre, la pire année frôle déjà les 46 %.
            bas = min(0.46, float(precisions["precision"].min()) - 0.01)
            haut = max(0.58, float(precisions["precision"].max()) + 0.01)
            barres = alt.Chart(precisions).transform_calculate(
                piece="0.5").mark_bar(size=34, clip=True).encode(
                x=alt.X("annee:N", title="année de test",
                        axis=alt.Axis(labelAngle=0)),
                y=alt.Y("precision:Q", title="bonnes réponses",
                        scale=alt.Scale(domain=[bas, haut], zero=False),
                        axis=alt.Axis(format=".0%", tickCount=6)),
                y2="piece:Q",
                color=alt.condition(alt.datum.precision > 0.5,
                                    alt.value(HAUSSE), alt.value(BAISSE)),
                tooltip=[alt.Tooltip("periode:N", title="Période"),
                         alt.Tooltip("precision:Q", title="Bonnes réponses",
                                     format=".1%")])
            piece = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(
                color=ENCRE, strokeDash=[6, 4], strokeWidth=2).encode(y="y:Q")
            etiquette = alt.Chart(pd.DataFrame(
                {"y": [0.5], "t": ["🪙 pile ou face"]})).mark_text(
                align="left", dx=4, dy=-8, color=ENCRE, fontWeight="bold",
                fontSize=13).encode(y="y:Q", x=alt.value(0), text="t:N")
            st.altair_chart((barres + piece + etiquette).properties(height=300),
                            width="stretch")
            st.caption(
                f"Chaque barre : la part de fois où le devin a eu raison en "
                f"disant si une action ferait mieux ou moins bien que la "
                f"moitié du marché sur {horizon} séances. Au-dessus du "
                "pointillé, il bat la pièce de monnaie ; en dessous, il fait moins "
                "bien qu'elle. L'axe est resserré pour que les écarts se "
                "voient : ils sont petits.")

            # Le devin qui se tait n'a ni météo, ni favori, ni frais à
            # faire payer : ces sections supposent un classement à suivre.
            if not echoue:
                # --- La météo de l'échéance choisie -------------------------
                _titre(f"🌦️ La météo du devin pour {_horizon_en_mots(horizon)}",
                       "Les actions échangées à la dernière séance, rangées en "
                       "trois groupes égaux selon l'avis du modèle. C'est un "
                       "classement relatif : même les ☀️ restent autour de 50 %.")
                cartes = []
                groupes = [
                    ("☀️", "Plutôt favorable", HAUSSE, lambda r: r >= 2 / 3),
                    ("⛅", "Neutre", AMBRE, lambda r: 1 / 3 <= r < 2 / 3),
                    ("🌧️", "Plutôt défavorable", BAISSE, lambda r: r < 1 / 3)]
                for i, (symbole, mot, teinte_g, regle) in enumerate(groupes):
                    membres = probas[probas["rang_combine"].map(regle)]
                    puces = "".join(
                        f'<span class="puce-valeur" title="{html.escape(_nom(t))}" '
                        f'style="background:{_rgba(teinte_g, .14)};'
                        f'color:{_encre(teinte_g)}">'
                        f'{html.escape(t)} · {_pct(p)}</span>'
                        for t, p in zip(membres["ticker"], membres["probabilite"]))
                    cartes.append(
                        f'<div class="carte anime d{i + 1}" style="border-top:6px '
                        f'solid {teinte_g};background:linear-gradient(180deg,'
                        f'{_rgba(teinte_g, .12)},{SURFACE} 55%)">'
                        f'<div style="font-size:2.4rem">{symbole}</div>'
                        f'<div style="font-weight:800;font-size:1.15rem">{mot}</div>'
                        f'<div style="color:{DOUX};font-size:.85rem;'
                        f'margin-bottom:.4rem">{len(membres)} actions</div>'
                        f'{puces}</div>')
                _grille(cartes, mini=300)

                if not probas.empty:
                    meilleure = probas.iloc[0]
                    pire = probas.iloc[-1]
                    _bloc(
                        '<div class="carte anime">'
                        f'<b>🥇 Le favori du devin : {html.escape(meilleure["ticker"])}'
                        f'</b> ({html.escape(_nom(meilleure["ticker"]))}), avec '
                        f'<b>{_pct(meilleure["probabilite"])}</b> de chances. '
                        f'Le moins bien placé, {html.escape(pire["ticker"])}, en a '
                        f'<b>{_pct(pire["probabilite"])}</b>. Entre le premier et le '
                        'dernier, l\'écart tient en quelques points : <b>même le '
                        'favori perd presque une fois sur deux</b>.'
                        f'{_regle_piece(float(meilleure["probabilite"]))}</div>')

                    with st.expander("📊 Le détail, action par action"):
                        detail = probas.assign(
                            nom=probas["ticker"].map(_nom),
                            meteo=probas["rang_combine"].map(
                                lambda r: " ".join(_meteo_prevision(r)[:2])))
                        st.altair_chart(
                            alt.Chart(detail).mark_bar(
                                cornerRadiusEnd=4, height=12).encode(
                                x=alt.X("probabilite:Q", title="chances de faire "
                                        "mieux que la moitié du marché",
                                        scale=alt.Scale(domain=[0.4, 0.6]),
                                        axis=alt.Axis(format=".0%")),
                                y=alt.Y("ticker:N", sort="-x", title=None,
                                        axis=alt.Axis(labelOverlap=False)),
                                color=alt.Color("rang_combine:Q", legend=None,
                                                scale=alt.Scale(range=[
                                                    BAISSE, AMBRE, HAUSSE])),
                                tooltip=[alt.Tooltip("ticker:N", title="Symbole"),
                                         alt.Tooltip("nom:N", title="Société"),
                                         alt.Tooltip("probabilite:Q",
                                                     title="Chances", format=".1%"),
                                         alt.Tooltip("meteo:N", title="Météo")])
                            .properties(height=max(260, 17 * len(detail)))
                            + alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(
                                color=ENCRE, strokeDash=[6, 4]).encode(x="x:Q"),
                            width="stretch")
                        st.caption("Cliquez sur une ligne pour ouvrir la fiche "
                                   "de la société.")
                        choisie = st.dataframe(
                            detail[["ticker", "nom", "meteo", "probabilite",
                                    "incertitude"]],
                            width="stretch", hide_index=True,
                            key=_cle_tableau("detail"), on_select="rerun",
                            selection_mode=["single-row", "single-cell"],
                            column_config={
                                "ticker": st.column_config.TextColumn("Symbole"),
                                "nom": st.column_config.TextColumn("Société"),
                                "meteo": st.column_config.TextColumn("Météo"),
                                "probabilite": st.column_config.NumberColumn(
                                    "Chances", format="percent"),
                                "incertitude": st.column_config.NumberColumn(
                                    "± incertitude", format="percent",
                                    help="De combien l'estimation bougerait avec "
                                         "un autre historique. L'incertitude du "
                                         "marché lui-même est bien plus grande."),
                            })
                        _ouvrir_la_fiche(choisie, detail["ticker"].tolist())

                # --- Le piège des frais -------------------------------------
                _titre("🪤 Le piège des frais",
                       "Pourquoi suivre le devin à la lettre ferait perdre de "
                       "l'argent.")
                _grille([
                    _stat("Sans aucun frais",
                          f"{_pct(mots['sans_frais'], signe=True)} / an",
                          "de mieux que le marché, en suivant ses favorites "
                          f"chaque {mots['unite']}", D_VERT, "😃", 1),
                    _stat("Avec des frais réalistes (1,5 % par opération)",
                          f"{_pct(mots['avec_frais'], signe=True)} / an",
                          "de moins bien que le marché : les frais dévorent "
                          "l'avance", D_ROUGE, "😱", 2),
                ], mini=320)
                if avantage.get("dates") and avantage.get("avantage", 0) > 0:
                    a_rembourser = max(1, round(aller_retour / avantage["avantage"]))
                    duree = (f"{a_rembourser} "
                             + (mots["unite"] if a_rembourser == 1
                                else mots["unites"]))
                    _html(
                        '<div class="lecon anime">'
                        '<b>🧮 Le calcul qui tue :</b> ses favorites prennent en '
                        f'moyenne <b>{_pct(avantage["avantage"], signe=True)}</b> '
                        f'd\'avance sur le marché en {mots["un"]}. Un achat suivi '
                        f'd\'une revente coûte environ <b>{_pct(aller_retour)}</b>. '
                        f'Il faudrait donc environ <b>{duree}</b> '
                        'd\'avance pour rembourser les frais d\'une seule '
                        'opération… alors que la prévision ne vaut que pour '
                        f'{mots["un"]}.</div>')
                st.caption(
                    "Les deux rendements annuels viennent du rejeu de la stratégie "
                    "— le modèle de cette échéance, ses favorites rachetées chaque "
                    f"{mots['unite']} — sur le prix seul (hors dividendes), en "
                    "moyenne sur plusieurs calendriers, sur l'archive arrêtée au "
                    f"{ARCHIVE_DU_REJEU} (détails et commandes pour le refaire dans "
                    "docs/technique.md). L'avance mesurée plus haut compte chaque "
                    "séance, au prix du jour de la décision ; le rejeu, lui, "
                    "achète à la séance suivante et seulement une fois par "
                    f"{mots['unite']}, comme on le ferait vraiment : il en garde "
                    "moins. Le reste de la page est recalculé sur les données du "
                    "jour.")

                _titre("🤔 Alors, à quoi sert le devin ?")
                usages = [
                    ("✅", "Un indice de plus", "Pour départager deux actions qui "
                     "vous plaisent pour d'autres raisons (dividende, facilité de "
                     "revente).", HAUSSE),
                    ("🚫", "Pas un signal d'achat", "Acheter et vendre chaque "
                     f"{mots['unite']} selon ses favorites coûte plus en frais que "
                     "ça ne rapporte.", BAISSE),
                    ("🧘", "La patience paie mieux", "Sur ce marché, ce qui rapporte "
                     "régulièrement, ce sont les dividendes d'actions gardées "
                     "longtemps.", VIOLET),
                ]
                _grille([_mot(*usage, i) for i, usage in enumerate(usages, start=1)],
                        mini=300)

            _legende(
                "**Faire mieux que la moitié du marché** : sur la période, "
                "l'action monte plus (ou baisse moins) que l'action du milieu "
                "du classement. Une action peut « faire mieux » et baisser, si "
                "tout le marché baisse davantage.",
                "**Bonnes réponses** : la part de fois où le devin a eu raison "
                "sur ce point, testée sur des années qu'il n'avait jamais vues.",
                "**Chances** : estimées à partir de ce qui s'est réellement "
                "produit par le passé pour les actions classées au même rang. "
                "C'est pour cela qu'elles restent proches de 50 %.",
                "**Météo** ☀️ / ⛅ / 🌧️ : le tiers du classement du devin où "
                "se trouve l'action. C'est un classement *relatif* : il y a "
                "toujours un tiers d'actions ☀️, même quand tout le marché "
                "baisse.",
                "**Avance de ses 10 favorites** : ce que les dix actions les "
                "mieux classées (parmi celles qui s'échangent assez) ont gagné "
                f"de plus que la moyenne du marché, par {mots['unite']}. "
                "« Pas démontrée » : l'écart reste dans sa marge d'erreur, il "
                "peut n'être que du hasard.",
                "**± incertitude** : de combien l'estimation bougerait si "
                "l'historique avait été un peu différent.",
                "**Le mois / le trimestre qui vient** : les 20 ou 60 prochaines "
                "séances de bourse à partir de la dernière clôture, et non le "
                "mois du calendrier. Le devin est entraîné à part pour chaque "
                "échéance : son bilan, sa météo et ses frais changent avec "
                "elle.",
                "**🤐 Le devin se tait** : à une échéance où il n'a pas fait "
                "ses preuves sur les années qu'il n'avait jamais vues, il ne "
                "donne pas de météo plutôt qu'une météo qu'il ne peut pas "
                "défendre. Son bilan reste affiché : c'est lui qui dit pourquoi.",
            )


# --- 💰 Dividendes ----------------------------------------------------------
if onglets["dividendes"].open:
    with onglets["dividendes"]:
        _html(
            '<div class="lecon anime"><b>💡 Le secret de la BRVM : '
            'les dividendes.</b><br>Chaque année, beaucoup de sociétés cotées '
            'reversent une partie de leurs bénéfices à leurs actionnaires. Sur '
            'ce marché, c\'est la partie <strong>la plus régulière</strong> du '
            'gain : en général 7 à 10 % du prix de l\'action par an ces '
            'dernières années, alors que les prix, eux, montent et descendent '
            'sans prévenir.</div>')

        rendements = fondamentaux[fondamentaux["indicateur"] == "rendement"]
        if rendements.empty:
            st.info("Aucun rendement de dividende en archive pour l'instant.")
        else:
            # Le rendement typique, exercice par exercice.
            typique = (rendements.groupby("date")["valeur"].median()
                       .reset_index())
            typique["annee"] = typique["date"].str[:4]
            _titre("📊 Le rendement typique, année après année",
                   "Rendement médian : la moitié des sociétés font mieux, "
                   "l'autre moitié moins bien.")
            palette = [D_BLEU, D_VIOLET, D_ORANGE, D_VERT, D_ROUGE]
            _grille([
                _stat(f"Exercice {ligne.annee}", _pct(ligne.valeur / 100),
                      "de rendement médian", palette[i % len(palette)], "💰",
                      i + 1)
                for i, ligne in enumerate(typique.itertuples())
            ], mini=200, telephone=140)

            exercice = rendements["date"].max()
            recent = (rendements[rendements["date"] == exercice]
                      .assign(nom=lambda t: t["ticker"].map(_nom),
                              secteur=lambda t: t["ticker"].map(secteurs_par_valeur),
                              texte=lambda t: t["valeur"].map(
                                  lambda v: _pct(v / 100)))
                      .sort_values("valeur", ascending=False))
            _titre(f"🏆 Les plus généreuses — exercice {exercice[:4]}",
                   "Dividende de l'année divisé par le prix de l'action.")
            st.altair_chart(_barres_etiquetees(
                recent.head(15), "valeur", "ticker", "texte", AMBRE,
                [alt.Tooltip("ticker:N", title="Symbole"),
                 alt.Tooltip("nom:N", title="Société"),
                 alt.Tooltip("valeur:Q", title="Rendement (%)", format=".2f"),
                 alt.Tooltip("secteur:N", title="Secteur")]), width="stretch")
            st.caption("⚠️ Un rendement très élevé peut aussi venir d'un prix "
                       "qui s'est effondré, ou d'un versement exceptionnel. "
                       "Regardez toujours la fiche de la société avant de "
                       "conclure.")

        if not dividendes.empty:
            # --- Le calendrier : quand, dans l'année ----------------------
            mois_div = pd.to_datetime(dividendes["date_detachement"]).dt.month
            par_mois = (mois_div.value_counts()
                        .reindex(range(1, 13), fill_value=0))
            # Les trois mois de suite les plus chargés.
            fenetres = {m: int(par_mois.loc[m:m + 2].sum()) for m in range(1, 11)}
            debut_f = max(fenetres, key=fenetres.get)
            part_f = fenetres[debut_f] / max(int(par_mois.sum()), 1)
            _titre("📆 Quand tombent les dividendes ?",
                   f"Sur {len(dividendes)} détachements depuis "
                   f"{dividendes['date_detachement'].min()[:4]}, {_part(part_f)} "
                   f"ont eu lieu entre {pedagogie.MOIS[debut_f - 1]} et "
                   f"{pedagogie.MOIS[debut_f + 1]}.")
            calendrier = pd.DataFrame({
                "mois": pedagogie.MOIS, "nombre": par_mois.to_numpy(),
                "haut": [debut_f <= m <= debut_f + 2 for m in range(1, 13)],
                "court": ["janv.", "févr.", "mars", "avr.", "mai", "juin",
                          "juil.", "août", "sept.", "oct.", "nov.", "déc."]})
            base_c = alt.Chart(calendrier).encode(
                x=alt.X("court:N", sort=None, title=None,
                        axis=alt.Axis(labelAngle=0, ticks=False,
                                      labelOverlap=False)),
                y=alt.Y("nombre:Q", title=None, axis=None,
                        scale=alt.Scale(domain=[0, 1.12 * float(par_mois.max())])),
                tooltip=[alt.Tooltip("mois:N", title="Mois"),
                         alt.Tooltip("nombre:Q", title="Détachements")])
            st.altair_chart((
                base_c.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                width=alt.RelativeBandSize(.62)).encode(
                    color=alt.condition(alt.datum.haut, alt.value(AMBRE),
                                        alt.value(_rgba(STABLE, .55))))
                + base_c.transform_filter("datum.nombre > 0").mark_text(
                    dy=-8, color=ENCRE, fontSize=12, fontWeight=600).encode(
                        text="nombre:Q")).properties(height=210),
                width="stretch")

            _titre("📅 Les derniers versements",
                   "Les dix détachements les plus récents, montants annoncés "
                   "par brvm.org (parfois avant impôt : ils peuvent différer "
                   "du dividende net des fiches).")
            derniers_v = (dividendes.sort_values("date_detachement",
                                                 ascending=False).head(10))
            cartes = []
            for i, v in enumerate(derniers_v.itertuples(), start=1):
                teinte_v = _secteur(secteurs_par_valeur.get(v.ticker))[1]
                cartes.append(
                    f'<div class="carte anime d{min(i, 7)}" style="border-top:'
                    f'5px solid {teinte_v};text-align:center;display:flex;'
                    f'flex-direction:column"><div style="font-weight:800;'
                    f'font-size:1.1rem">{_texte(v.ticker)}</div>'
                    f'<div style="color:{DOUX};font-size:.75rem;flex:1">'
                    f'{html.escape(_nom(v.ticker))}</div>'
                    f'<div style="font-size:1.25rem;font-weight:800;'
                    f'margin-top:.4rem">{pedagogie.montant(v.montant)}</div>'
                    f'<div style="color:{DOUX};font-size:.8rem">par action, '
                    f'le {pedagogie.jour(v.date_detachement)}</div></div>')
            _grille(cartes, mini=190, telephone=140)

        # Le calculateur : la question que se pose vraiment un débutant.
        _titre("🧮 Combien rapporterait mon épargne ?",
               "Une estimation à partir du dernier dividende net connu.")
        tous_div = _derniers_dividendes()
        prix_jour = (cours[cours["date"] == derniere]
                     .set_index("ticker")["cloture"])
        candidates = sorted(set(tous_div.index) & set(prix_jour.dropna().index))
        if candidates:
            with st.container(border=True):
                g, d = st.columns(2)
                societe = g.selectbox(
                    "Société", candidates, format_func=_choix,
                    key="calc_societe")
                somme = d.number_input("Somme investie (FCFA)", min_value=10_000,
                                       max_value=1_000_000_000, value=500_000,
                                       step=50_000, key="calc_somme")
                p = float(prix_jour[societe])
                div = float(tous_div.loc[societe, "valeur"])
                annee_div = str(tous_div.loc[societe, "date"])[:4]
                # Les frais d'achat se paient dès le départ : on achète moins
                # d'actions que la somme divisée par le prix.
                unitaire = p * (1 + FRAIS_PAR_SENS / 100)
                actions = int(somme // unitaire) if unitaire > 0 else 0
                gain = actions * div
                _grille([
                    _stat("Actions achetées", _entier(actions),
                          f"à {pedagogie.montant(p)} l'une, frais d'achat compris",
                          D_BLEU, "🧾", 1),
                    _stat("Dividende par an", pedagogie.montant(gain),
                          f"{pedagogie.montant(div)} net par action (exercice "
                          f"{annee_div})", D_VERT, "💵", 2),
                    _stat("Rendement", _pct(gain / somme if somme else 0),
                          "de la somme investie", D_VIOLET, "📈", 3),
                ], mini=240, telephone=150)
                st.caption("Dividende net d'impôt, tel que publié par "
                           "sikafinance. Rien ne garantit qu'il sera le même "
                           "l'an prochain : il dépend des bénéfices de la "
                           "société.")

        _legende(
            "**Rendement du dividende** : le dividende de l'année divisé par le "
            "prix de l'action. 8 % = 8 000 FCFA par an pour 100 000 FCFA "
            "investis.",
            "**Dividende net** : ce qui arrive réellement sur votre compte, "
            "après l'impôt prélevé à la source. Les montants annoncés par "
            "brvm.org sont parfois bruts (avant impôt) : de petits écarts "
            "entre les deux sont normaux.",
            "**Exercice** : l'année comptable dont les bénéfices sont "
            "distribués. Le versement a lieu l'année suivante.",
            "**Détachement** : le jour où le dividende quitte l'action pour "
            "votre compte. Le prix baisse d'autant ce jour-là : ce n'est pas "
            "une perte.",
            "**Quand tombent les dividendes ?** : le nombre de détachements par "
            "mois, toutes années réunies. En couleur, les trois mois de suite "
            "les plus chargés. C'est une habitude, pas un calendrier : chaque "
            "société annonce sa date.",
        )


# --- 🎓 Comprendre ----------------------------------------------------------
LEXIQUE = [
    ("Action", "📄", "Un petit morceau d'une entreprise. En posséder, c'est en "
     "être un peu propriétaire.", BLEU),
    ("BRVM", "🌍", "Bourse Régionale des Valeurs Mobilières : la bourse "
     "commune aux huit pays de l'UEMOA, installée à Abidjan.", VIOLET),
    ("Séance", "🔔", "Une journée de bourse — environ 250 par an, ni week-ends "
     "ni jours fériés.", CYAN),
    ("Prix de clôture", "🏁", "Le prix de l'action à la fin de la séance. "
     "C'est celui qu'affiche cette application.", VIOLET),
    ("Variation", "↕️", "L'écart entre le prix de clôture du jour et celui de "
     "la séance précédente, en pourcentage.", HAUSSE),
    ("Dividende", "💰", "La part du bénéfice que la société reverse chaque "
     "année à ses actionnaires.", HAUSSE),
    ("Rendement", "📈", "Le dividende divisé par le prix de l'action. 8 % veut "
     "dire 8 000 FCFA par an pour 100 000 investis.", AMBRE),
    ("Détachement", "✂️", "Le jour où le dividende est versé. Le prix baisse "
     "d'autant ce jour-là : ce n'est pas une perte.", ORANGE),
    ("Exercice", "📒", "L'année comptable d'une société. Le dividende d'un "
     "exercice est versé l'année suivante.", AMBRE),
    ("SGI", "🏦", "Société de Gestion et d'Intermédiation : l'intermédiaire "
     "agréé par qui il faut passer pour acheter ou vendre.", ROSE),
    ("Compte-titres", "🗂️", "Le compte ouvert chez une SGI où sont rangées "
     "vos actions.", ROSE),
    ("Ordre à cours limité", "🎚️", "Un ordre où vous fixez le prix maximum "
     "d'achat (ou minimum de vente). Il protège des mauvaises surprises.",
     BLEU),
    ("Frais", "💸", "Ce que vous payez à chaque achat et vente : courtage, "
     "commissions, taxes. Environ 3 % pour un aller-retour.", BAISSE),
    ("Aller-retour", "🔁", "Un achat suivi d'une revente. Les frais se paient "
     "deux fois.", BAISSE),
    ("Liquidité", "💧", "La facilité à acheter ou revendre. Une action peu "
     "liquide peut être difficile à revendre au prix voulu.", TURQUOISE),
    ("Volatilité", "🎢", "L'ampleur habituelle des mouvements du prix. Plus "
     "elle est forte, plus le prix peut monter ou chuter vite.", ORANGE),
    ("Limite de ±7,5 %", "🧱", "Sur la BRVM, un prix ne peut pas monter ni "
     "baisser de plus de 7,5 % en une seule séance.", VIOLET),
    ("Secteur", "🧭", "La famille de métiers d'une société : banque, "
     "télécoms, énergie…", CYAN),
    ("Médiane", "⚖️", "La valeur du milieu : la moitié fait mieux, l'autre "
     "moitié moins bien. Moins trompeuse qu'une moyenne.", DOUX),
    ("Prédiction", "🔮", "Ici : l'estimation des chances qu'une action fasse "
     "mieux que la moitié du marché, pas le prix futur.", VIOLET),
    ("Probabilité", "🎲", "Un pourcentage de chances. 52 % veut dire : sur 100 "
     "situations semblables, environ 52 se sont bien passées.", BLEU),
    ("Pire chute", "🪂", "La plus forte baisse depuis un plus haut. Elle "
     "montre le risque qu'on a réellement dû supporter.", BAISSE),
    ("Diversifier", "🧺", "Répartir son argent sur plusieurs actions et "
     "secteurs, pour ne pas tout perdre si une société va mal.", HAUSSE),
    ("Portefeuille", "💼", "L'ensemble des actions que vous possédez. Voyez ce "
     "qu'il vaut dans l'onglet du même nom.", VIOLET),
    ("Plus-value", "⚖️", "Ce que vous gagnez en revendant plus cher que vous "
     "n'avez payé, une fois les frais retirés. Plus bas, c'est une "
     "moins-value.", HAUSSE),
    ("Capitalisation", "🏢", "La valeur totale d'une société en bourse : prix "
     "d'une action × nombre d'actions.", BLEU),
]

if onglets["comprendre"].open:
    with onglets["comprendre"]:
        _titre("🌍 La BRVM, c'est quoi ?")
        _bloc(
            '<div class="carte anime"><p style="font-size:1.05rem;line-height:1.7;'
            'margin:0">La <b>Bourse Régionale des Valeurs Mobilières</b> est la '
            'bourse commune à huit pays d\'Afrique de l\'Ouest. Elle est '
            'installée à Abidjan. On y achète et on y vend des <b>actions</b> : '
            'de petits morceaux de grandes entreprises comme Sonatel, Orange CI '
            'ou la SGBCI.</p>'
            '<div style="font-size:2rem;margin-top:.8rem;letter-spacing:.3rem">'
            '🇧🇯 🇧🇫 🇨🇮 🇬🇼 🇲🇱 🇳🇪 🇸🇳 🇹🇬</div></div>')

        _titre("🚀 Acheter sa première action, en 6 étapes")
        etapes = [
            ("Choisir une SGI", "Un intermédiaire agréé par le régulateur du "
             "marché (l'AMF-UMOA). Comparez leurs frais : ils varient.", BLEU),
            ("Ouvrir un compte-titres", "Avec une pièce d'identité et un "
             "justificatif de domicile. C'est là que seront rangées vos "
             "actions.", CYAN),
            ("Déposer de l'argent", "Commencez avec une somme que vous "
             "n'aurez pas besoin de récupérer avant plusieurs années.",
             VIOLET),
            ("Bien choisir", "Regardez la fiche de l'action dans cette "
             "application : dividendes, facilité de revente, pire chute.",
             ROSE),
            ("Passer un ordre", "Dites quelle action, combien, et à quel prix "
             "maximum (« ordre à cours limité »).", ORANGE),
            ("Patienter", "L'ordre s'exécute quand un vendeur accepte votre "
             "prix. Ensuite, encaissez les dividendes chaque année.", HAUSSE),
        ]
        _grille([
            f'<div class="carte etape anime d{i}"><div class="num" style="'
            f'background:{_encre(teinte_e) if not SOMBRE else _rgba(teinte_e, .55)}'
            f'">{i}</div><div><h4>{titre}</h4><p>{texte}</p></div></div>'
            for i, (titre, texte, teinte_e) in enumerate(etapes, start=1)
        ], mini=300)
        st.caption("Pour vendre, c'est le même chemin : un ordre de vente à "
                   "votre SGI, de préférence à cours limité.")

        _titre("📌 Trois règles à connaître")
        regles = [
            ("🏁", "Le prix de clôture fait foi",
             "Le prix bouge pendant la séance, mais c'est le prix de fin de "
             "séance qui sert de référence — c'est lui que montre cette "
             "application.", BLEU),
            ("🧱", "±7,5 % maximum par séance",
             "Un prix ne peut ni monter ni baisser de plus de 7,5 % en une "
             "séance. Une forte chute peut donc s'étaler sur plusieurs jours.",
             VIOLET),
            ("💸", "Des frais à chaque passage",
             "Acheter puis revendre coûte environ 2,5 à 3,5 %, et passe "
             "obligatoirement par une SGI.", ORANGE),
        ]
        _grille([_mot(*regle, i) for i, regle in enumerate(regles, start=1)],
                mini=300)

        _titre("🧠 Ce que onze ans de données nous apprennent")
        _html(
            '<div class="lecon anime" style="background:linear-gradient(120deg,'
            '#6d28d9,#1d4ed8)"><b>Personne ne sait prédire les prix avec '
            'certitude.</b><br>Des centaines de méthodes ont été testées sur '
            'l\'historique depuis 2015. La meilleure — le devin de l\'onglet '
            '🔮 Prédictions — fait un peu mieux qu\'une pièce de monnaie, mais '
            'pas assez pour payer les frais si on la suit, chaque mois comme '
            'chaque trimestre. Ce qui '
            'rapporte de façon régulière, ce sont les <b>dividendes</b> '
            'd\'actions gardées longtemps.</div>')

        _titre("📖 Le glossaire",
               f"{len(LEXIQUE)} mots expliqués simplement. Tapez un mot pour "
               "le retrouver.")
        cherche = _sans_accent(st.text_input(
            "Chercher un mot", placeholder="🔍 ex. : dividende, SGI, volatilité…",
            label_visibility="collapsed", key="glossaire").strip())
        trouves = [m for m in LEXIQUE
                   if not cherche or cherche in _sans_accent(m[0])
                   or cherche in _sans_accent(m[2])]
        if not trouves:
            st.info("Aucun mot ne correspond. Essayez un autre terme.")
        else:
            _grille([
                f'<div class="carte mot anime d{min(i, 7)}" '
                f'style="border-left-color:{teinte_l}">'
                f'<h4 style="color:{_encre(teinte_l)} !important">{emo} {mot}</h4>'
                f'<p>{definition}</p></div>'
                for i, (mot, emo, definition, teinte_l) in enumerate(trouves, start=1)
            ], mini=250, etirer=False)

        _titre("🎨 Les couleurs et symboles de l'application")
        symboles = [
            ("▲", "Hausse", "Le prix a monté.", HAUSSE),
            ("▼", "Baisse", "Le prix a baissé.", BAISSE),
            ("●", "Stable", "Le prix n'a pas bougé.", STABLE),
            ("✅", "Point fort", "Dans la fiche d'une action.", HAUSSE),
            ("🟡", "Correct", "Ni force, ni faiblesse.", AMBRE),
            ("⚠️", "Vigilance", "Un risque à connaître avant d'acheter.", BAISSE),
            ("☀️⛅🌧️", "Météo", "Du marché du jour, ou de la prévision.", BLEU),
            ("🪙", "Pile ou face", "50 % : le hasard, la référence à battre.",
             VIOLET),
            ("💰", "Détachement", "Un dividende versé, sur la courbe d'un prix.",
             AMBRE),
        ]
        _grille([
            f'<div class="carte anime d{min(i, 7)}" style="'
            f'display:flex;gap:.8rem;align-items:center">'
            f'<div style="font-size:1.6rem;color:{_encre(teinte_s)};'
            f'font-weight:800;min-width:2.2rem;text-align:center">'
            f'{signe}</div><div><b>{mot}</b><div style="color:{DOUX};'
            f'font-size:.85rem">{texte}</div></div></div>'
            for i, (signe, mot, texte, teinte_s) in enumerate(symboles, start=1)
        ], mini=300)

        st.warning("**Ceci n'est pas un conseil en investissement.** Cette "
                   "application décrit ce qui s'est passé et donne des "
                   "estimations prudentes ; elle ne dit pas ce qui va se "
                   "passer. Les données viennent de brvm.org et sont archivées "
                   "chaque soir de séance. Avant tout achat, parlez-en à votre "
                   "SGI.")


# --- Pied de page ---------------------------------------------------------
_html(
    '<div class="pied">Prix de clôture relevés sur brvm.org et archivés chaque '
    f'soir de séance, depuis le {pedagogie.jour(dates[0])} ; dividendes nets : '
    'sikafinance. <b>Ceci n\'est pas un conseil en investissement.</b><br>'
    'Code et données ouverts : '
    '<a href="https://github.com/blakro/brvm" target="_blank" rel="noopener">'
    'github.com/blakro/brvm</a></div>')
