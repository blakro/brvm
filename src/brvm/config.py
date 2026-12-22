"""Configuration du projet : racine sur le disque et réglages.

Un fichier de configuration est facultatif. Tous les réglages ont un défaut
utilisable, parce qu'un projet qui refuse de démarrer sans `config.toml`
oblige à recopier un exemple avant de pouvoir seulement lancer le
diagnostic — et c'est le diagnostic qu'on veut lancer en premier quand
quelque chose ne va pas.

TOML plutôt que YAML : `tomllib` est dans la bibliothèque standard depuis
Python 3.11, là où YAML ajouterait une dépendance pour lire une vingtaine
de lignes.

Deux variables d'environnement priment sur le fichier :

    BRVM_CONFIG   chemin d'un autre fichier de configuration
    BRVM_BASE     chemin de la base SQLite

`BRVM_BASE` existe pour les tests et les exécutions jetables : sans elle,
une suite de tests qui appelle `ingerer_jour()` écrirait dans la base du
projet.
"""

from __future__ import annotations

import os
import tomllib
from copy import deepcopy
from pathlib import Path

# src/brvm/config.py → src/brvm → src → racine du dépôt.
RACINE = Path(__file__).resolve().parents[2]

DEFAUTS: dict[str, dict] = {
    "ingestion": {
        # Un agent identifiable : si le scraping gêne brvm.org, autant
        # qu'ils sachent qui appeler plutôt que de bloquer une plage d'IP.
        "user_agent": "brvm-conseil/0.1 (+https://github.com/blakro/brvm)",
        # Politesse entre deux requêtes. La cote tient en une requête et le
        # secteur en sept ; ralentir de 1,5 s ne coûte rien ici.
        "delai_entre_requetes_s": 1.5,
        # Heure à partir de laquelle une séance du jour est considérée
        # close. Sert de garde-fou dans `ingerer_jour` : avant elle, la
        # colonne « Cours Clôture » de brvm.org porte le dernier cours
        # traité, pas la clôture.
        "heure_cloture_seance": "15:00",
    },
    "base": {
        "chemin": "data/brvm.db",
        # Source de vérité versionnée. La base SQLite en est dérivée et se
        # reconstruit par `brvm importer` : c'est le CSV qui est sauvegardé
        # par git, pas le binaire.
        "archive_cours": "data/cours.csv",
        "archive_referentiel": "data/referentiel.csv",
        "archive_dividendes": "data/dividendes.csv",
        "archive_fondamentaux": "data/fondamentaux.csv",
        "archive_exogenes": "data/exogenes.csv",
        # Fractionnements et regroupements déclarés — voir `fractionnement`.
        "archive_fractionnements": "data/fractionnements.csv",
    },
    "analyse": {
        # Seuil de liquidité, en FCFA de volume médian quotidien. Une
        # valeur qui ne s'échange pas ne se vend pas non plus : la scorer
        # reviendrait à recommander une position dont on ne sortira pas.
        #
        # À CALIBRER. 1 million de FCFA (~1 500 €) est un ordre de grandeur
        # bas, choisi pour ne presque rien écarter tant que la série est
        # courte. Le relever demande de savoir combien de valeurs restent
        # éligibles sur plusieurs mois — donc d'attendre les données.
        "volume_median_min_fcfa": 1_000_000,
        # Momentum « 12-1 » : rendement sur un an, en sautant le dernier
        # mois. Le saut n'est pas un détail — voir features.momentum.
        "fenetre_momentum": 250,
        "saut_momentum": 20,
        "fenetre_volatilite": 60,
        "fenetre_liquidite": 60,
        "moyenne_courte": 20,
        "moyenne_longue": 100,
        # En deçà, un secteur est trop peu peuplé pour que comparer ses
        # membres entre eux ait un sens : « Services Publics » compte deux
        # sociétés. Ceux-là sont notés face au marché entier.
        "min_par_secteur": 5,
    },
    "prediction": {
        # Horizon en séances — environ une semaine de cotation.
        #
        # PAS UN HORIZON JOURNALIER, ET C'EST STRUCTUREL. La BRVM cote par
        # fixing, avec une limite de variation de ±7,5 % et des lignes qui
        # ne s'échangent parfois que quelques fois par semaine. Sur des
        # cours ainsi figés, un modèle apprend « demain ≈ aujourd'hui », en
        # tire un R² magnifique, et produit un backtest brillant et
        # inexécutable. Le signal exploitable est à un à six mois.
        #
        # CINQ SÉANCES. Mesuré sur le rendement de COURS seul, sur les
        # seules valeurs négociables (médiane de volume au moins 1 M FCFA),
        # avec le modèle livré et les deux moitiés d'archive pour juges :
        #
        #   horizon      IC      IR   périodes+   avantage/an   1re moit.  2nde
        #         5  +0,0768  +1,84      10/10      +15,50 %     +16,5 %  +14,5 %
        #        10  +0,0705  +1,40       8/10      +10,95 %     +11,4 %  +10,5 %
        #        20  +0,0738  +1,51       9/10       +7,72 %      +9,1 %   +6,3 %
        #        40  +0,0483  +0,99       8/10       +4,13 %      +5,3 %   +2,9 %
        #        60  +0,0599  +0,88       9/10       +3,61 %      +4,2 %   +3,1 %
        #
        # (Mesuré avec neuf traits. Les deux traits de fond, entrés depuis,
        # rendent +16,6, +7,8 et +5,8 % l'an à 5, 20 et 60 séances sur
        # l'archive du 21 décembre 2026 : l'ordre est le même, mais l'IC ne
        # distingue plus cinq de vingt séances, +0,086 et +0,087.)
        #
        # Cinq séances gagne sur TOUTES les colonnes comparables entre
        # horizons — l'IC par période, l'IR, le nombre de périodes positives,
        # et l'équilibre entre les deux moitiés. Le `t` n'en fait pas partie :
        # il croît en racine de l'inverse de l'horizon, puisque l'erreur-type
        # se calcule sur `dates / horizon` blocs disjoints. À cinq séances il
        # y a quatre fois plus de blocs qu'à vingt, donc quatre fois plus de
        # puissance à effet égal.
        #
        # PAS JOURNALIER POUR AUTANT, et la raison est structurelle. La BRVM
        # cote par fixing avec une limite de ±7,5 % et des lignes qui ne
        # s'échangent parfois que quelques fois par semaine. Sur des cours
        # ainsi figés, un modèle entraîné sur le lendemain apprend « demain ≈
        # aujourd'hui », en tire un R² magnifique et produit un backtest
        # brillant et inexécutable.
        #
        # DEUX CONTRÔLES DÉCIDENT QUE CINQ N'EST PAS CE PIÈGE-LÀ.
        #
        # Le délai d'exécution d'abord : on ne peut pas acheter au cours qui
        # a servi à décider, il est connu après la clôture. Avantage annualisé
        # selon la séance d'entrée, le modèle étant réentraîné pour chaque
        # délai k sur le rendement de t+k à t+k+5 :
        #
        #   horizon    t+0       t+1       t+2       t+3
        #         5  +15,50 %  +12,05 %   +9,20 %   +7,12 %
        #        20   +7,72 %   +6,94 %   +6,17 %   +5,20 %
        #
        # Cinq séances avec TROIS séances de retard égale encore vingt séances
        # sans retard. Un effet de rebond de fourchette se serait effondré dès
        # la première.
        #
        # Les cours reportés ensuite : 5,3 % des étiquettes en reposent sur
        # un, et restreindre la mesure aux cours réellement traités en t+H ne
        # change rien (+15,40 % contre +15,50 %). Ce n'est donc pas un
        # artefact de cours figé.
        #
        # CE QUI A ÉTÉ CORRIGÉ EN CHEMIN. L'horizon a d'abord été fixé à
        # vingt, en partie parce que le balayage de `recherche.py` désignait
        # le choc de volume « à vingt séances » : deux analyses indépendantes,
        # disait-on, pointaient le même horizon. Or la grille du balayage
        # était (20, 60, 120) — vingt était le plus court horizon qu'on lui
        # autorisait, et il ne pouvait pas en désigner un autre. L'argument
        # était circulaire. La grille contient désormais 5 et 10, et le
        # balayage place ses cases les plus fortes à cinq séances.
        #
        # À NE PAS CONFONDRE AVEC `pas_rebalancement`, qui dit à quelle
        # fréquence on ACHÈTE et que les frais commandent — voir plus bas.
        # Prévoir à une semaine n'oblige pas à tourner toutes les semaines.
        #
        # L'APP N'Y LIT PAS SON ÉCHÉANCE. Sa météo du devin prévoit à vingt
        # et à soixante séances, le mois et le trimestre qui viennent, et
        # réentraîne le modèle pour chacune : changer cette valeur change la
        # ligne de commande, pas l'app — voir `HORIZONS` dans
        # streamlit_app.py.
        "horizon": 5,
        # Périodes de test successives de la validation glissante.
        #
        # DIX ET NON QUATRE, ET C'ÉTAIT UN DÉFAUT DE MESURE. Avec quatre
        # découpes, l'IC d'une période à l'autre allait de +0,29 à -0,28 sur
        # l'archive : on concluait sur quatre tirages d'une variable dont
        # l'écart-type dépasse la moyenne d'un ordre de grandeur, et la
        # conclusion changeait à chaque séance versée. Dix découpes ne
        # rendent pas la mesure précise — rien ne peut — mais elles rendent
        # sa DISPERSION visible, et c'est elle qu'il faut lire.
        "decoupes": 10,
        # En deçà, on ne valide ni ne prédit.
        "lignes_minimum": 400,
        # Exigence de preuve du rétrécissement des poids par trait : le poids
        # d'un trait vaut son IC × t²/(t² + exigence). À 4, un trait au seuil
        # usuel de signification (t = 2) garde la moitié de son poids, et un
        # trait sans preuve n'en garde rien. Voir apprentissage.poids_fiabilite.
        "exigence_preuve": 4.0,
        # Membres du sac de régressions. Il ne sert PAS à la précision —
        # mesuré, il ne la change pas d'un millième — mais à chiffrer
        # l'incertitude de chaque probabilité par la dispersion entre
        # membres. Huit suffisent à un écart-type lisible ; au-delà on paie
        # du temps de calcul pour une décimale.
        "membres_sac": 8,
    },
    "exogenes": {
        # Variation mesurée sur ~3 mois, décalée de ~2 mois.
        #
        # Le décalage n'est pas un réglage fin : une hausse du caoutchouc
        # n'atteint pas le cours de la SAPH le lendemain, elle passe
        # d'abord dans les marges puis dans des résultats publiés
        # trimestriellement. Un à trois mois était l'hypothèse de travail ;
        # testée sur les prix mensuels de la Banque mondiale, ni ce réglage
        # ni la variation du dernier mois n'améliorent le modèle de prix à
        # cinq séances — voir `exogene`.
        "fenetre_variation": 60,
        "retard": 40,
        # Série → valeurs qu'elle concerne. Une série absente de la base est
        # simplement ignorée ; ce tableau décrit l'intention, pas l'état.
        #
        # DES LISTES DE VALEURS, PLUS DES SECTEURS. Le modèle appris compare
        # chaque valeur à son secteur : une série versée à tout un secteur y
        # vaut la même chose pour tous ses membres et n'apprend rien. Les
        # entrées « eur_usd » et « taux_bceao », qui visaient un secteur
        # entier, sont retirées pour cette raison — voir `exogene`.
        #
        # Les noms de séries sont libres : ce sont ceux qu'on emploiera en
        # important les CSV. La « Pink Sheet » mensuelle de la Banque mondiale
        # les fournit toutes ; MESURÉES à l'horizon de cinq séances, elles
        # n'améliorent pas le modèle de prix (détail dans `exogene`).
        #
        # PAS DE BRENT, et pour la même raison que les secteurs : il viserait
        # Vivo, les deux TotalEnergies et SMB, soit tout le secteur Énergie,
        # et s'y annulerait. Mesuré à la place contre le marché, il donne un
        # signal faible et régulier qui ne bouge pas le classement — voir
        # `exogene`.
        "correspondance": {
            "caoutchouc_tsr20": ["SPHC", "SOGC"],
            "huile_palme": ["PALC", "SOGC"],
            "sucre": ["SCRC"],
            "cacao": ["NTLC"],
            "cafe_robusta": ["NTLC"],
            "coton": ["UNXC"],
            "cuivre": ["CABC"],
            "huile_coco": ["SICC"],
        },
    },
    "backtest": {
        "positions": 10,
        # ~un trimestre entre deux rééquilibrages.
        #
        # LES FRAIS COMMANDENT CETTE VALEUR, PAS LA FINESSE DU SIGNAL. Le
        # courtage SGI va de 0,5 % à 1,2 % selon l'intermédiaire, plus une
        # rétrocession BRVM de 0,2 %, les frais DC/BR et les taxes : de 2,5
        # à 3,5 % l'aller-retour. Un rééquilibrage mensuel les paie douze
        # fois l'an, soit plus de trente points de performance à rattraper
        # avant de gagner un centime. Quatre fois par an est déjà
        # ambitieux ; c'est le plancher qu'impose ce marché.
        #
        # SOIXANTE ALORS QUE LE MODÈLE PRÉDIT À CINQ, ET CE N'EST PAS LE
        # SIGNAL QUI LE JUSTIFIE. Ce commentaire affirmait que le signal
        # « se conserve » au trimestre : rejeu à +8,0 % l'an sans frais, seuil
        # de rentabilité de 1,40 % par sens, à portée des 1,50 % facturés.
        # Ces chiffres ne se reproduisent pas, pas même au commit qui les a
        # écrits (c3995bc) sur ses propres données : le même rejeu y rend
        # -3,7 % sans frais, et aucun seuil.
        #
        # UN SEUL CALENDRIER EST UN SEUL TIRAGE. Tourner toutes les soixante
        # séances ne tire que 42 dates de décision notées hors échantillon,
        # et le résultat dépend de LESQUELLES : décaler le calendrier de dix
        # en dix séances fait passer le modèle livré de -4,0 % à +5,4 % l'an
        # sans frais. Rejeu du modèle livré sur le COURS SEUL — scores hors
        # échantillon de `prediction.valider`, `backtest.seuil_frais`, entrée
        # à t+1, à partir de la première date notée —, écart annuel contre
        # l'univers, EN MOYENNE sur des calendriers décalés, et le seuil de
        # chaque calendrier :
        #
        #     pas  calendriers  frais nuls   0,25 %   1,50 %   seuil
        #       5            5     +10,3 %   +0,9 %  -36,1 %   0,19 à 0,36 %
        #      20            7      +4,9 %   +1,3 %  -15,1 %   0,05 à 0,76 %
        #      60            6      +0,7 %   -0,6 %   -6,9 %   aucun à 1,05 %
        #
        # (« aucun » : trois calendriers trimestriels sur six ne battent pas
        # l'univers, même sans frais.)
        #
        # REFAIT AVEC LES DEUX TRAITS DE FOND, archive arrêtée au 21 décembre
        # 2026 ; les chiffres cités plus bas restent ceux du tableau ci-dessus :
        #
        #       5            5     +10,1 %   +1,0 %  -35,0 %   0,21 à 0,37 %
        #      20            7      +4,2 %   +0,9 %  -14,2 %   0,16 à 0,48 %
        #      60            6      +2,4 %   +1,0 %   -5,5 %   aucun à 0,89 %
        #
        # Chaque ligne se refait depuis le dépôt, `--pas` et `--calendriers`
        # pris dans les deux premières colonnes :
        #
        #     python -m brvm backtester --signal modele --seuil-frais \
        #         --hors-dividende --pas 60 --calendriers 6
        #
        # LA PREMIÈRE VERSION DE CE TABLEAU N'ÉTAIT PAS CELLE DU MODÈLE SEUL.
        # Le modèle ne note rien pendant sa première tranche d'apprentissage,
        # et le rejeu y laissait décider le composite : 5 décisions sur 47 au
        # trimestre, 13 sur 140 au mois, 52 sur 558 à la semaine. Le rejeu
        # commence désormais à la première date notée. Sans frais, le modèle
        # seul fait un peu mieux (+10,3 % contre +9,3 % à la semaine) ; à
        # 1,50 %, il perd davantage (-6,9 % contre -6,3 % au trimestre, -36,1 %
        # contre -34,0 % à la semaine), parce qu'il tourne plus que le
        # composite (58 % des lignes par rééquilibrage au trimestre, contre
        # 44 %). Les seuils et le verdict ne bougent pas.
        #
        # Le classement garde un avantage au trimestre — mesuré sur toutes
        # les dates plutôt que sur 42, ses dix premières achetables battent
        # l'univers de +2,4 % l'an avant frais, sur chaque moitié de
        # l'archive — mais c'est le cinquième de ce qu'il rend à la semaine,
        # et les 1,50 % facturés en sont à un ordre de grandeur, pas à
        # « quelques dixièmes ».
        #
        # La valeur reste soixante pour la raison du paragraphe précédent,
        # qui, elle, tient : aux frais réels, tourner moins souvent perd moins
        # (-6,9 % contre -15,1 % et -36,1 %). Aucune cadence ne bat l'univers
        # à ces frais. Et c'est même au trimestre que le seuil MOYEN est le
        # plus bas — environ 0,13 % par sens, contre 0,28 % à la semaine et
        # 0,35 % au mois : ce qu'il rend avant frais y est déjà presque nul.
        "pas_rebalancement": 60,
        # On décide sur la clôture de t et on achète à celle de t+1. Se
        # servir du même cours pour décider et pour exécuter suppose de
        # passer un ordre à un cours déjà connu : c'est le regard en avant
        # le plus courant, et il embellit les résultats sans bruit.
        "delai_execution": 1,
        # ORDRES DE GRANDEUR, À VÉRIFIER AUPRÈS DE VOTRE SGI. Les
        # commissions de la BRVM se comptent en pourcents, pas en points de
        # base comme sur les places développées — un backtest qui les
        # ignore est une fiction, d'autant plus qu'un portefeuille
        # rééquilibré tous les mois les paie douze fois par an.
        "frais_pourcent": 1.0,
        # Écart entre le cours affiché et le cours réellement obtenu, sur
        # des lignes qui ne s'échangent parfois pas tous les jours.
        "impact_pourcent": 0.5,
        # Zone tampon : une ligne détenue est conservée tant qu'elle reste
        # dans les `positions × tampon` premiers, au lieu d'être vendue dès
        # qu'elle quitte les `positions` premiers. À 1, pas de tampon.
        #
        # LE DÉFAUT RESTE 1, ET C'EST UN RÉSULTAT, PAS UNE OMISSION. Le
        # tampon réduit bien la rotation — de 64 % à 17 % à 3,0 — mais
        # l'avantage baisse avec elle, et aucun réglage n'est positif hors
        # échantillon : celui que la première moitié de l'archive désigne
        # (3,0) est parmi les pires sur la seconde. Le détail chiffré est
        # dans `backtest.backtester`, à l'endroit où le tampon s'applique.
        # Le réglage existe pour qu'on puisse refaire la mesure.
        "tampon": 1.0,
    },
    # Contribution de chaque trait au score. Le signe compte : la
    # volatilité pénalise.
    #
    # CES POIDS SONT UN POINT DE DÉPART, PAS UNE STRATÉGIE VALIDÉE. Ils
    # traduisent un parti pris ordinaire — suivre la tendance, préférer le
    # calme — et n'ont été calibrés sur rien : la base ne contient pas
    # encore d'historique à backtester.
    "ponderations": {
        "momentum": 0.5,
        "tendance": 0.3,
        "volatilite": -0.2,
    },
}


def _fichier() -> Path:
    return Path(os.environ.get("BRVM_CONFIG") or RACINE / "config.toml")


def charger() -> dict:
    """Réglages effectifs : défauts, écrasés section par section.

    La fusion est faite clé à clé et non section à section : déclarer un
    seul réglage d'`ingestion` dans le fichier ne doit pas faire perdre les
    autres.
    """
    reglages = deepcopy(DEFAUTS)

    fichier = _fichier()
    if fichier.exists():
        with fichier.open("rb") as flux:
            lu = tomllib.load(flux)
        for section, valeurs in lu.items():
            if isinstance(valeurs, dict):
                reglages.setdefault(section, {}).update(valeurs)
            else:
                reglages[section] = valeurs

    return reglages


def chemin_base() -> Path:
    """Chemin de la base SQLite, absolu.

    `BRVM_BASE` l'emporte sur la configuration, qui l'emporte sur le
    défaut. Un chemin relatif est résolu depuis la racine du dépôt, pas
    depuis le répertoire courant : le cron ne s'exécute pas forcément
    depuis la racine, et une base créée au hasard des répertoires est une
    base perdue.
    """
    brut = os.environ.get("BRVM_BASE") or charger()["base"]["chemin"]
    chemin = Path(brut).expanduser()
    return chemin if chemin.is_absolute() else RACINE / chemin
