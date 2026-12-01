"""
CHoCH Scanner — build de production (version : voir SCANNER_VERSION).

Fichier unique (compatible Streamlit Cloud), organise en couches strictes :
    1. Constantes et registre des regles (figes, versionnes)
    2. Logging JSON structure
    3. Configuration et ressources (credentials, client OANDA, pool)
    4. Couche domaine (deterministe ; le parsing des bougies y log
       cependant quelques avertissements, cf. _candles_to_df)
    5. Couche I/O (OANDA : retry, annulation)
    6. Orchestration (scan = fonction pure de ses entrees)
    7. Contrat JSON et exports (JSON / CSV / PDF / PNG)
    8. Couche UI (presentation uniquement)
    9. Entree Streamlit

Invariants :
    - Une seule source de verite par champ de signal (UI == JSON).
    - Une seule source de verite pour la version : SCANNER_VERSION (le
      docstring ne porte volontairement aucun numero).
    - signal_id deterministe et reproductible.
    - Tout payload emis est auto-coherent : score, distances, session,
      statut, confirmation_time et age_minutes sont RECALCULABLES depuis
      le payload lui-meme et verifies par le validateur (fail-closed).
      Note : le statut Invalidated depend des bougies completes
      posterieures a la detection (CLOTURE au-dela du niveau + marge ATR,
      cf. r12) ; il est coherent mais n'est pas recalculable depuis les
      seuls champs du payload.
    - Couverture : somme des compteurs exclusifs == 132, et
      pairs_failed == failed, sinon echec bruyant.
    - Coupure as-of : toute bougie dont la cloture est posterieure a
      scan_time est ecartee avant detection (cf. 5.25), de sorte qu'un
      signal emis ne peut jamais avoir confirmation_time > generated_at.
    - Le pool de threads et le cache des bougies sont partages entre
      sessions Streamlit (ressources globales, par construction).
      Deux scans concurrents peuvent donc se attendre mutuellement.
    - L'invalidation ne considere que les bougies COMPLETES d'un
      timeframe : un signal Weekly peut rester Fresh tant que la
      semaine n'est pas close, meme si un prix H1 passe sous le niveau.
      C'est la causalite du detecteur, pas un bug (cf. audit M1).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

# pylint: disable=wrong-import-position
import hashlib
import io
import json
import logging
import math
import os
import re
import sys
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from typing import (Any, Callable, Final, Literal, Mapping, Optional,
                    Sequence, TypedDict, cast)
from xml.sax.saxutils import escape as _xml_escape
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st
from matplotlib.figure import Figure
from oandapyV20 import API
from oandapyV20.endpoints import instruments
from oandapyV20.exceptions import V20Error
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

# =====================================================================
# SECTION 1 — CONSTANTES & REGISTRE DES REGLES
# =====================================================================

SCANNER_VERSION: Final[str] = "5.31"
RULE_VERSION: Final[str] = "choch.v58.r14"
SCHEMA_VERSION: Final[str] = "3.2.0"
# 5.31 (LOT C : EXPORTS PNG/PDF SEULEMENT -> aucun changement de regle,
#   RULE_VERSION r14, SCHEMA_VERSION 3.2.0 et signal_id IDENTIQUES a 5.30 ;
#   seul scanner_version change dans le JSON) :
#   C-19 PNG : largeurs de colonnes proportionnelles au contenu (avant :
#        largeurs uniformes, « Confirmation (UTC) » et signal_id se
#        chevauchaient, signal_id etait tronque au bord de l'image).
#   PDF  : largeurs calculees avec les metriques reelles de la police (avant :
#        largeurs fixes, en-tetes et valeurs coupes en milieu de mot :
#        « Instrumen/t », « CHoC/H », « -36.20%_Sque/eze »).
#   Aucun contenu de cellule modifie ; tableau Streamlit, CSV et JSON
#   inchanges.
# 5.30 (LOT B2 : D2/D10, UI SEULEMENT -> aucun changement de regle, JSON
#   3.2.0 et bytes du pipeline inchanges par rapport au lot B1) :
#   O3 : si les precisions d'affichage viennent de la table figee (API des
#        instruments indisponible), un avertissement l'indique a l'ecran
#        (information seulement ; aucun changement de regle).
#   D2 : colonne « Re-cassure » dans le tableau Streamlit : le niveau du
#        signal a deja ete franchi en cloture dans le meme sens depuis son
#        pivot (C-09). Information seulement : aucun filtrage, aucun champ
#        JSON, aucun export modifie.
#   D10 : colonne « Age prix ref. » : age, a l'heure du scan, de la derniere
#        cloture du timeframe utilisee comme prix de reference (le prix
#        « actuel » n'est pas un prix temps reel). Information seulement.
# 5.30 (LOT B1 : D3 troncature a l'ancre du signal -> RULE_VERSION r14 ;
#   SCHEMA_VERSION 3.2.0 inchange, aucun champ JSON ajoute/retire, signal_id
#   change par construction avec RULE_VERSION) :
#   D3 : pivots, tendance et ATR sont recalcules sur df.iloc[:idx+1] pour
#        chaque ancre idx examinee. L'evaluation de la bougie (prix courant,
#        invalidation, anciennete) continue de voir la serie complete, donc
#        aucun signal a l'offset 0 n'est modifie. Effet mesure sur le golden :
#        33 ecarts / 18 400 (32 ajouts Weekly aux offsets 1-5, 1 Stale retire),
#        aucun ecart H1/H4/D1. Effet reel : 0 signal ajoute/retire, 0 signal
#        modifie (hors rule_version/signal_id) sur les campagnes practice.
#   D4 : plafond BOS D1/Weekly conserve ; toute justification par un backtest
#        causal non reproductible est retiree des commentaires.
# 5.29 (LOT A : securisation SANS changement de regle -> RULE_VERSION r13,
#   SCHEMA_VERSION 3.2.0 et signal_id IDENTIQUES a 5.28 ; seul scanner_version
#   change dans le JSON ; signaux, scores, statuts, niveaux inchanges) :
#   C-01 couverture incomplete (no_data / failed / aborted / timed_out)
#        signalee a l'ecran : avertissement, rouge au-dela de 10 % des unites.
#        "Aucun signal" n'est plus affiche seul quand la couverture est
#        incomplete.
#   C-02 flux fige : age de la derniere bougie complete par unite compare a
#        FEED_MAX_AGE_HOURS ; ALERTE seulement (aucun signal filtre).
#   C-04 horodatage du scan et environnement affiches ; l'ancien tableau est
#        retire des qu'un nouveau scan demarre (plus de tableau perime sous
#        une erreur).
#   C-06 bougie non finie journalisee ; prix <= 0 ecarte et journalise
#        (donnee invalide, jamais un prix de marche).
#   C-13 CHOCH_PRECISION_POLICY inconnue : ConfigError (plus de repli
#        silencieux sur une faute de frappe).
#   C-14 AccountInstruments vide ou incomplet : leve (non mis en cache) ; le
#        repli de politique s'applique.
#   N-1  un export (CSV/PNG/PDF) en panne n'efface plus le tableau.
# 5.28 (relecture experte du rapport final ; corrections de classe A/B ;
#   AUCUN changement de regle -> RULE_VERSION r13 et signal_id identiques) :
#   B4 message UI : si le pipeline JSON a echoue (tableau vide par B2),
#      _render_results n'affiche plus "Aucun signal CHoCH/BOS qualifie"
#      (inexact) mais un message renvoyant vers json_error.
#   B5 payload : normalisation du zero negatif de bb_width_pct (aligne sur
#      le label UI de B1) : round(x, 2) + 0.0 -> 0.0 au lieu de -0.0.
#   A7a historique : le changelog 5.21 affirmait "C1 valide empiriquement,
#      backtest n=509" SANS reserve -> reserve NON VERIFIE AJOUTEE (le
#      texte d'origine est conserve : c'est une addition, pas une reecriture).
#   A7b historique : l'entree T8 de la 5.23 avait ete REECRITE pour annoncer
#      le retrait de la constante -> RESTAUREE a son texte d'origine (on ne
#      reecrit pas l'historique ; le retrait est documente en 5.27).
#   G9 typage : 4 erreurs mypy 2.3.1 corrigees sans changer la logique
#      (cast Literal apres le garde OANDA_ENV ; extraction de prec_inst
#      dans run_scan, ce qui supprime un doublon de precision.get() ;
#      narrowing de prec dans le validateur). mypy : "Success".
#      Note : mypy crash en UNC (cache SQLite verrouille) -> --cache-dir
#      local necessaire.
# 5.27 (AUDIT LEDGER phase 4 : documentation et cosmetique ; AUCUN changement
#   de regle -> RULE_VERSION r13 et signal_id IDENTIQUES a 5.26 ; signaux et
#   payloads inchanges, prouves par la non-regression) :
#   A1 docstring compute_bb_width : "affichage UI inchange" etait FAUX depuis
#      F7 (format_bb_width affiche 2 decimales).
#   A2 docstring detect_swing_points : "dedup par INDEX (jamais par prix)"
#      etait inexact depuis R13-2 (fusion sur egalite de prix).
#   A3 doublon du commentaire C1 supprime : version complete conservee.
#   A4 commentaire _PDF_WIDTHS : 801,89 pt exactement -> mise a l'echelle
#      proportionnelle a chaque fois (~0,14 %, inoffensif).
#   A5 commentaire _fetch_with_retry : pourquoi le 401 n'est pas journalise
#      (delegue a _scan_one_inner / ScanControl).
#   A6 expander Definitions des colonnes : bonus sweep CHoCH-only ;
#      Stale prioritaire sur Invalidated (R11-2).
#   B1 format_bb_width : fini le label "-0.00%" (zero negatif, 6.2.13).
#   B2 _build_stored_scan : si doc is None, le tableau UI est vide (aligne
#      sur les exports deja vides) -> invariant UI==JSON (6.2.12).
#   B3 run_scan : rows/payloads tries a la source -> output determine quel
#      que soit l'ordre de fin des workers.
#   CODE MORT retire : OANDA_MAX_ATTEMPTS (jamais lu) ; parametre inst de
#      _published (jamais utilise).
# 5.26 (sorties modifiees -> nouveau RULE_VERSION r13, signal_id changes ;
#   schema et colonnes inchanges) :
#   R13-1 BUG (audit remarque #4) : dist_atr etait calcule par le domaine avec
#      l'ATR brut, alors que le validateur le recalcule depuis l'ATR publie
#      (arrondi a precision+2). Mesure sur OANDA practice (33 instruments x 4
#      timeframes, 5728 candidats structurels) : ~0,07 % (4/5728) etaient
#      emis puis REJETES par le contrat (invalid_contract) sur un ecart de
#      0,01 ATR : un signal valide etait perdu silencieusement. dist_atr est
#      desormais calcule depuis les valeurs PUBLIEES ; domaine et validateur
#      trouvent exactement la meme valeur. Filtre 1,8 ATR, bonus de score et
#      MIN_SCORE s'appliquent sur cette valeur publique : zero rejet
#      contractuel possible, zero signal valide perdu.
#   R13-2 BUG (audit remarque #5) : deux pivots au plus haut (ou plus bas)
#      STRICTEMENT egal, espaces de <= lookback barres, formaient deux
#      swings distincts : le second etait etiquete LH/LL sans aucun mouvement
#      de prix, pouvant fausser la tendance (mesure : 12/132 unites
#      concernees, tendance changee dans 1 cas ; 0 signal emis modifie).
#      Deduplication : un seul swing, le premier (etablissement du niveau).
#   F7 BUG (audit remarque #7) : le label BB affichait l'entier tronque
#      (ex. "-25%_Normal") alors que le regime est calcule sur l'arrondi a 2
#      decimales : ~1 % des labels contredisaient le regime affiche. Le label
#      affiche desormais la valeur publiee a 2 decimales.
#   DOC (audit remarques #2, #3, #6) : le commentaire C1 n'affirme plus un
#      backtest n=509 non reproductible depuis le depot (statut NON VERIFIE ;
#      la decision de regle est CONSERVEE) ; Force et Volatilite sont
#      documentes pour ce qu'ils mesurent ; les seuils non backtestes sont
#      signales explicitement dans le code.
#   AUDIT : pyflakes + analyse AST : zero code mort, zero import inutilise.
# 5.25 (regles inchangees : RULE_VERSION r12 et signal_id identiques a 5.24 ;
#   schema et colonnes inchanges ; sorties identiques hors cas ci-dessous) :
#   H1 Coupure as-of (trim_to_asof) : scan_time est pris au debut du scan
#      mais les bougies sont lues plus tard. Une bougie qui se cloturait
#      entre les deux etait retenue (complete=True) alors que sa
#      confirmation_time depassait generated_at : signal legitime rejete
#      par le validateur (invalid_contract). Ces bougies sont desormais
#      ecartees AVANT detection ; le signal apparait au scan suivant.
#      Seul effet : scans lances juste avant une cloture de bougie.
#   H2 Section 9 encapsulee dans main() + garde __main__ : importer le
#      module (tests) ne lance plus l'UI. `streamlit run` execute le
#      script en tant que __main__ : usage inchange.
#   H3 `assert prec is not None` (supprime par python -O) remplace par un
#      controle explicite leve dans la frontiere du compte (_handle).
# 5.24 (sorties modifiees -> nouveau RULE_VERSION r12, signal_id changes ;
#   schema et colonnes inchanges) :
#   R12-1 Invalidation sur CLOTURE et non plus sur simple meche : un signal
#         n'est invalide que si une bougie complete posterieure CLOTURE
#         au-dela du niveau casse + INVALIDATION_BUFFER_ATR x ATR. Une meche
#         qui revient clore du bon cote (sweep / retest) n'est plus un echec.
#         Mettre INVALIDATION_BUFFER_ATR = 0.0 pour une cloture stricte.
#   F5  run_scan : counts/errors/rows/payloads/handled etaient utilises
#       dans la boucle de soumission AVANT d'etre definis (UnboundLocalError
#       des qu'un instrument n'avait pas de precision connue : API
#       partielle ou politique strict). Declares avant la boucle.
#   F6  Version : le docstring portait "v5.22" alors que la constante
#       valait 5.23. Le docstring ne porte plus de numero.
# 5.23 (regles inchangees : RULE_VERSION et signal_id identiques a 5.22) :
#   T1 validateur : bb_width_pct doit etre arrondi a 2 decimales (m2).
#   T2 bougie retenue seulement si complete is True (bool strict).
#   T3 cle de cache : empreinte SHA-256 tronquee du token (jamais le token).
#   T4 precision : AccountInstruments.displayPrecision, repli EXPLICITE
#      sur la table figee (politique CHOCH_PRECISION_POLICY), trace en meta.
#   T5 validateur : prix representables a la precision de l'instrument.
#   T6 validateur : generated_at du payload == meta.generated_at.
#   T7 confirmation_time D1/Weekly : prochaine frontiere 17:00
#      America/New_York (zoneinfo) ; avant : +86400/+604800 s, faux d'1 h
#      aux transitions DST. signal_id/score/statut non affectes.
#   T8 OANDA_MAX_ATTEMPTS documente (= retries + 1) ; nombre inchange.
#   T9 _handle : robuste a une exception de fut.result().
# schema 3.2.0 (additif) : meta.environment, meta.precision.
# CHANGELOG
# 5.22 (regles inchangees : RULE_VERSION et signal_id identiques a 5.21) :
#   F1 as_completed leve concurrent.futures.TimeoutError, qui n'est l'alias
#      du TimeoutError builtin qu'a partir de Python 3.11. Le except cible
#      desormais FuturesTimeoutError (scan partiel au lieu d'un crash).
#   F2 Validateur (AUD-08) : le controle "bb_regime coherent avec
#      bb_width_pct" etait imbrique dans `if bb is not None` et ne
#      s'executait donc jamais pour le cas None ; il est sorti du if.
#   F3 Regime BB calcule sur la valeur ARRONDIE a 2 decimales, comme le
#      payload : plus de rejet contractuel pour un pct de type 24.996.
#      (Seul effet possible : le libelle du regime sur ce cas limite ;
#      score, statut et signal_id ne dependent pas du regime.)
#   F4 UI : la colonne signal_id n'est plus affichee dans le tableau
#      Streamlit ; elle reste dans le DataFrame (filtrage UI == JSON) et
#      dans les exports CSV/PDF/PNG et le JSON.
# 5.21 (aucun signal modifie) : parsing des bougies en un seul passage
#   (BUG-01), suppression du garde-fou scanning inatteignable (BUG-02),
#   hash du signal_id recalcule par le validateur.
#   Audit mandate (lecture seule) : A6 frontiere du compte dans _handle
#   (un bug de serialisation ne perd plus le scan), E1 invariant
#   UI == JSON (exports filtres sur les signaux valides), E2 pairs_failed
#   ne compte que failed. Aucun signal emis modifie.
#   C1 valide empiriquement : le plafond BOS D1/Weekly a 60 (< MIN_SCORE)
#   est une DECISION DE REGLE, pas un bug. Backtest causal n=509.
#   [reserve ajoutee en 5.28 sur relecture experte : ce backtest n'est PAS
#   reproductible a partir des artefacts du depot -> statut NON VERIFIE (cf.
#   le bareme C1 et le bloc 5.26). Le plafond reste une decision de regle.]
#   Aucun signal emis modifie.
# r12 : invalidation sur cloture + marge ATR (cf. 5.24 / R12-1).
# r11 (sorties modifiees -> nouveau RULE_VERSION, signal_id tous changes) :
#   R11-1 Fenetre de detection DERIVEE de TF_STATUT (Aged + 2). Avant, la
#         fenetre (H1 5, H4 5, D1 3, W 3) etait plus courte que le seuil
#         Aged : Stale etait inatteignable, Aged quasi inatteignable, et un
#         signal disparaissait sans trace apres 3-5 bougies (defaut 2,
#         NZD/CAD H1). Desormais : Fresh -> Aged -> Stale (1 bougie,
#         visible, non emis) -> sortie de fenetre.
#   R11-2 Stale prioritaire sur Invalidated : un signal expire n'est plus
#         emis, quel que soit l'etat de son niveau.
#   R11-3 distance_atr_multiple arrondi a 2 decimales AVANT filtre et score :
#         le score est recalculable exactement depuis le payload.
#   R11-4 distance_pct / current_distance_pct calcules depuis les prix
#         PUBLIES (arrondis a displayPrecision) : recalcul exact, plus de
#         tolerance.
# schema 3.1.0 (additif) : meta.status_counts. Aucun champ de signal modifie.
#   Validateur : recalcul exact du score, has_sweep interdit pour BOS,
#   confirmation_time == signal_time + 1 barre, statut coherent avec
#   candles_elapsed, age_minutes exact, unicite des signal_id.
# r10 : Invalidated emis (V3), session DailyClose coherente avec le score.
# r9  : tendance/ATR causaux, BOS emis, session DailyClose.

INSTRUMENTS: Final[tuple[str, ...]] = (
    "EUR_USD", "GBP_USD", "USD_JPY", "USD_CHF", "USD_CAD", "AUD_USD", "NZD_USD",
    "EUR_GBP", "EUR_JPY", "EUR_CHF", "EUR_AUD", "EUR_CAD", "EUR_NZD",
    "GBP_JPY", "GBP_CHF", "GBP_AUD", "GBP_CAD", "GBP_NZD",
    "AUD_JPY", "AUD_CAD", "AUD_CHF", "AUD_NZD", "CAD_JPY", "CAD_CHF", "CHF_JPY",
    "NZD_JPY", "NZD_CAD", "NZD_CHF",
    "DE30_EUR", "XAU_USD", "SPX500_USD", "NAS100_USD", "US30_USD",
)

VOLATILITY_STATIC: Final[Mapping[str, str]] = {
    "EUR_USD": "Basse", "GBP_USD": "Basse", "USD_JPY": "Basse",
    "USD_CHF": "Basse", "USD_CAD": "Basse", "AUD_USD": "Moyenne",
    "NZD_USD": "Moyenne", "EUR_GBP": "Moyenne", "EUR_JPY": "Moyenne",
    "EUR_CHF": "Moyenne", "EUR_AUD": "Moyenne", "EUR_CAD": "Moyenne",
    "EUR_NZD": "Moyenne", "GBP_JPY": "Haute", "GBP_CHF": "Haute",
    "GBP_AUD": "Haute", "GBP_CAD": "Haute", "GBP_NZD": "Haute",
    "AUD_JPY": "Haute", "AUD_CAD": "Moyenne", "AUD_CHF": "Haute",
    "AUD_NZD": "Moyenne", "CAD_JPY": "Haute", "CAD_CHF": "Haute",
    "CHF_JPY": "Haute", "NZD_JPY": "Haute", "NZD_CAD": "Moyenne",
    "NZD_CHF": "Haute", "DE30_EUR": "Très Haute", "XAU_USD": "Très Haute",
    "SPX500_USD": "Très Haute", "NAS100_USD": "Très Haute",
    "US30_USD": "Très Haute",
}

# Nom de timeframe -> granularite OANDA
TIMEFRAMES: Final[Mapping[str, str]] = {
    "H1": "H1", "H4": "H4", "D1": "D", "Weekly": "W",
}
BAR_SECONDS: Final[Mapping[str, int]] = {
    "H1": 3600, "H4": 14400, "D1": 86400, "Weekly": 604800,
}
SWING_LOOKBACK: Final[Mapping[str, int]] = {
    "H1": 5, "H4": 5, "D1": 4, "Weekly": 3,
}
SWING_HISTORY: Final[Mapping[str, int]] = {
    "H1": 120, "H4": 90, "D1": 60, "Weekly": 26,
}
GRAN_COUNT: Final[Mapping[str, int]] = {
    "H1": 400, "H4": 300, "D": 200, "W": 120,
}
MIN_CANDLES: Final[int] = 50

TF_STATUT: Final[Mapping[str, Mapping[str, int]]] = {
    "H1":     {"Fresh": 4, "Aged": 12},
    "H4":     {"Fresh": 3, "Aged": 8},
    "D1":     {"Fresh": 2, "Aged": 5},
    "Weekly": {"Fresh": 2, "Aged": 4},
}
# R11-1 : offsets 0..Aged+1 -> Fresh, Aged et Stale (Aged+1) atteignables.
DETECTION_LOOKBACK: Final[Mapping[str, int]] = {
    tf: thr["Aged"] + 2 for tf, thr in TF_STATUT.items()
}
EMITTED_STATUSES: Final[tuple[str, ...]] = ("Fresh", "Aged", "Invalidated")

# Bareme de confluence (max 25+10+20+15+15 = 85)
# DECISION DE REGLE C1 — GARDER FILTRE : sous DailyClose (D1/Weekly, session
#   forcee cf. get_session) un BOS plafonne a 25+10+10+15 = 60 < MIN_SCORE ->
#   les BOS D1/Weekly ne sont JAMAIS emis. Ce plafond est INTENTIONNEL et
#   CONSERVE.
#   HONNETETE (audit M2, remarque #2) : la justification historique par un
#   backtest causal n'est PAS reproductible a partir des artefacts du depot :
#   son statut empirique est NON VERIFIE. Il ne faut donc PAS lire ce
#   commentaire comme une preuve. C'est une decision de regle conservative
#   (ne pas emettre de BOS D1/Weekly) dont les consequences sur les signaux
#   emis sont exactement nulles (le filtre ne retire que des signaux qui
#   n'atteignent pas MIN_SCORE).
#   Pour reouvrir : backtest causal n>=1000 + non-inferiorite robuste sur
#   >=3 definitions de win, artefacts versionnes dans le depot.
SCORE_BASE: Final[int] = 25
SCORE_TYPE_BONUS: Final[int] = 10          # CHoCH et BOS (D7-a)
SCORE_DIST_BONUS: Final[int] = 15
SCORE_DIST_BONUS_MAX_ATR: Final[float] = 1.0
SCORE_SWEEP_BONUS: Final[int] = 15         # CHoCH uniquement
SESSION_BONUS: Final[Mapping[str, int]] = {
    "London_NY_Overlap": 20, "London": 20, "NewYork": 20,
    "DailyClose": 10, "Tokyo": 0, "Off": 0,
}
MIN_SCORE: Final[int] = 65
ATR_DIST_MULT: Final[float] = 1.8
# R12-1 : marge d'invalidation (en multiple d'ATR), meme valeur que la marge
# du sweep. Un signal n'est invalide que si une bougie complete posterieure
# CLOTURE au-dela de niveau -/+ marge. 0.0 = cloture stricte.
INVALIDATION_BUFFER_ATR: Final[float] = 0.25
# STATUT EMPIRIQUE DES SEUILS (audit, remarque #3) : BB +/-25, corps 0.40 /
#   0.60, ATR_DIST_MULT 1.8, INVALIDATION_BUFFER_ATR 0.25, TF_STATUT et
#   MIN_SCORE ne sont PAS etablis par un backtest versionne dans le depot.
#   Ces valeurs sont raisonnables et stables, mais NON PROUVEES : toute
#   modification doit etre precedee d'un backtest causal (cf. C1 pour la
#   methodologie). Ne pas modifier sans artefacts.

SCAN_GLOBAL_TIMEOUT: Final[int] = 180
SCAN_MAX_WORKERS: Final[int] = 6
OANDA_REQUEST_TIMEOUT: Final[int] = 12
CANDLES_CACHE_TTL_SECONDS: Final[int] = 60
MAX_AUTH_FAILURES: Final[int] = 3
OANDA_MAX_RETRIES: Final[int] = 2
OANDA_BACKOFF_BASE: Final[float] = 0.25
# m3 : OANDA_MAX_RETRIES compte les REESSAIS ; tentatives totales = +1.
#   (OANDA_MAX_ATTEMPTS a ete retire : constante jamais lue, code mort.)
# T7 : alignement explicite = valeurs par defaut documentees par OANDA.
OANDA_ALIGNMENT_TZ: Final[str] = "America/New_York"
OANDA_DAILY_ALIGNMENT: Final[int] = 17
OANDA_WEEKLY_ALIGNMENT: Final[str] = "Friday"
PRECISION_CACHE_TTL_SECONDS: Final[int] = 3600
PINNED_PRECISION_SOURCE: Final[str] = "pinned:2026-09-25"
PNG_ROWS_PER_PAGE: Final[int] = 40
# 5.29 (lot A) : seuils d'ALERTE (jamais de filtrage de signal). Choix de
# conception NON backteste : marge large pour couvrir week-end, ferie et
# pauses CFD (ex. long week-end de Paques) sans calendrier ; un flux fige de
# plusieurs jours est signale. Une fausse alerte orange reste possible sur
# quelques CFD un jour ferie : elle n'efface ni ne modifie aucun signal.
COVERAGE_ALERT_RED_RATIO: Final[float] = 0.10
FEED_MAX_AGE_HOURS: Final[Mapping[str, int]] = {
    "H1": 120, "H4": 120, "D1": 120, "Weekly": 240,
}
VALID_PRECISION_POLICIES: Final[tuple[str, ...]] = ("pinned_fallback", "strict")

DISPLAY_COLS: Final[tuple[str, ...]] = (
    "Instrument", "Timeframe", "Type", "Ordre", "Signal",
    "Niveau", "Distance%", "Distance actuelle %", "Score",
    "Volatilité", "Force", "BB_Width", "Statut",
    "Ouverture bougie (UTC)", "Confirmation (UTC)", "signal_id",
)
_STATUS_RANK: Final[Mapping[str, int]] = {
    "Fresh": 0, "Aged": 1, "Stale": 2, "Invalidated": 3,
}

TrendT = Literal["Bullish", "Bearish", "Range"]
DirectionT = Literal["Bullish", "Bearish"]
SigTypeT = Literal["CHoCH", "BOS"]
StatusT = Literal["Fresh", "Aged", "Stale", "Invalidated"]
SessionT = Literal[
    "London_NY_Overlap", "London", "NewYork", "Tokyo", "Off", "DailyClose",
]
OutcomeT = Literal["no_signal", "no_data", "failed", "aborted"]


# =====================================================================
# SECTION 2 — LOGGING JSON STRUCTURE
# =====================================================================

class _JsonFormatter(logging.Formatter):
    """Formatter JSON sans dependance ; ne fait jamais crasher le process."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(
                record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key.startswith("ctx_"):
                payload[key[4:]] = value
        try:
            return json.dumps(payload, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return json.dumps({"ts": payload["ts"], "level": "ERROR",
                               "msg": "log_serialization_failure"})


def _configure_root_logger() -> logging.Logger:
    root = logging.getLogger("choch")
    if getattr(root, "_choch_configured", False):
        return root
    level_name = os.environ.get("CHOCH_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, None)
    if not isinstance(level, int):
        print(f"CHOCH_LOG_LEVEL inconnu : '{level_name}' — repli sur INFO",
              file=sys.stderr)
        level = logging.INFO
    root.setLevel(level)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    root.handlers.clear()
    root.addHandler(handler)
    root.propagate = False
    setattr(root, "_choch_configured", True)
    return root


logger = _configure_root_logger()


def _log(level: int, msg: str, **ctx: Any) -> None:
    logger.log(level, msg, extra={f"ctx_{k}": v for k, v in ctx.items()})


# =====================================================================
# SECTION 3 — CONFIGURATION & RESSOURCES
# =====================================================================

class ConfigError(Exception):
    """Configuration invalide (token, environnement)."""


@dataclass(frozen=True)
class OandaCredentials:
    token: str = field(repr=False)
    env: Literal["practice", "live"]
    source: str


def _secret(key: str) -> Optional[str]:
    """Lecture tolerante de st.secrets (absence de secrets.toml != crash)."""
    try:
        value = st.secrets.get(key)
    except Exception:  # noqa: BLE001 — fichier de secrets absent/illisible
        return None
    return None if value is None else str(value)


def resolve_credentials() -> OandaCredentials:
    """Resolu UNE fois par scan dans le thread principal (jamais en worker)."""
    env = (os.environ.get("OANDA_ENV", "").strip().lower()
           or (_secret("OANDA_ENV") or "practice").strip().lower())
    if env not in ("practice", "live"):
        raise ConfigError(
            f"OANDA_ENV invalide : {env!r} (attendu practice|live)")
    # mypy : le garde ci-dessus garantit practice|live mais ne restreint
    # pas le type de env ; on le restreint explicitement (G9, v5.28).
    env_typed = cast(Literal["practice", "live"], env)
    test_token = os.environ.get("CHOCH_TEST_TOKEN")
    if test_token:
        if env == "live":
            raise ConfigError(
                "CHOCH_TEST_TOKEN refuse en OANDA_ENV=live : un token de "
                "test ne doit jamais atteindre le compte reel")
        _log(logging.WARNING, "test_token_actif",
             detail="CHOCH_TEST_TOKEN remplace OANDA_ACCESS_TOKEN")
        return OandaCredentials(test_token, env_typed, "CHOCH_TEST_TOKEN")
    token = _secret("OANDA_ACCESS_TOKEN")
    if not token:
        raise ConfigError("Clé API OANDA manquante (OANDA_ACCESS_TOKEN).")
    return OandaCredentials(token, env_typed, "OANDA_ACCESS_TOKEN")


@lru_cache(maxsize=8)
def _tz(name: str) -> ZoneInfo:
    return ZoneInfo(name)


_thread_local = threading.local()


def _get_oanda_api(creds: OandaCredentials) -> API:
    """Un client par thread ET par credentials : requests.Session n'est pas
    garanti thread-safe, et un changement de token ne reutilise jamais un
    client construit avec l'ancien."""
    clients: Optional[dict[OandaCredentials, API]] = getattr(
        _thread_local, "clients", None)
    if clients is None:
        clients = {}
        _thread_local.clients = clients
    api = clients.get(creds)
    if api is None:
        api = API(access_token=creds.token, environment=creds.env,
                  request_params={"timeout": OANDA_REQUEST_TIMEOUT})
        clients[creds] = api
        _log(logging.INFO, "oanda_api_init", env=creds.env,
             source=creds.source)
    return api


@st.cache_resource(show_spinner=False)
def _get_scan_executor() -> ThreadPoolExecutor:
    """Pool unique par process. Limite connue : apres un timeout global, les
    requetes HTTP deja parties occupent un worker jusqu'a
    OANDA_REQUEST_TIMEOUT."""
    return ThreadPoolExecutor(max_workers=SCAN_MAX_WORKERS,
                              thread_name_prefix="choch-scan")


# =====================================================================
# SECTION 4 — COUCHE DOMAINE PURE
# =====================================================================

class SwingDict(TypedDict):
    idx: int
    price: float
    kind: Literal["HH", "LH", "HL", "LL"]


@dataclass(frozen=True)
class SignalCore:
    """Source de verite unique d'un signal (UI et JSON en derivent)."""
    sig_type: SigTypeT
    direction: DirectionT
    level: float
    close_price: float
    current_price: float
    has_sweep: bool
    atr_val: float
    volatilite: str            # regime d'ATR : atr / mediane des True Range
                               # des 100 dernieres barres de la MEME paire
                               # et timeframe (cf. calc_atr_bundle). Ce n'est
                               # ni la volatilite implicite, ni un volume.
    trend: TrendT
    force: Literal["Fort", "Moyen"]  # ratio corps/range de la BOUGIE DE
                               # SIGNAL (>= 0.60 = Fort). Mesure la
                               # conviction de la bougie de cassure, PAS la
                               # robustesse de la cassure structurelle.
    dist_atr: float            # arrondi a 2 decimales ; calcule depuis les
                               # valeurs PUBLIEES (R13-1)
    score: int
    bb_width_pct: Optional[float]
    bb_regime: str
    signal_time_utc: datetime  # OUVERTURE de la bougie de cassure
    session: SessionT
    statut: StatusT
    candles_elapsed: int


# ---- 4.1 utilitaires numeriques -------------------------------------------

def _compute_true_range_vec(data: pd.DataFrame) -> np.ndarray:
    """True Range vectorise ; (high-low) seul a travers les gaps anormaux
    (> 2 x delta median), pour ne pas gonfler l'ATR sur les week-ends."""
    if len(data) < 2:
        return np.empty(0, dtype=np.float64)
    high = data["high"].to_numpy(dtype=np.float64)
    low = data["low"].to_numpy(dtype=np.float64)
    close = data["close"].to_numpy(dtype=np.float64)
    deltas = np.diff(
        data.index.values.astype("datetime64[s]").astype(np.int64))
    typical = max(float(np.median(deltas)), 1.0)
    hl = high[1:] - low[1:]
    hc = np.abs(high[1:] - close[:-1])
    lc = np.abs(low[1:] - close[:-1])
    tr = np.maximum(hl, np.maximum(hc, lc))
    return np.where(deltas > 2 * typical, hl, tr)


def calc_atr_bundle(data: pd.DataFrame, inst: str,
                    period: int = 14) -> tuple[float, str]:
    """(atr, regime). EWM alpha=1/14 sur les 100 derniers TR (~99,9 % de
    convergence apres ~66 periodes)."""
    fallback = VOLATILITY_STATIC[inst]
    tr = _compute_true_range_vec(data)
    if tr.size < period * 3:
        return float("nan"), fallback
    window = tr[-100:]
    atr_val = float(pd.Series(window).ewm(
        alpha=1.0 / period, adjust=False).mean().iloc[-1])
    if not math.isfinite(atr_val):
        return float("nan"), fallback
    median_tr = float(np.median(window))
    if not math.isfinite(median_tr) or median_tr < 1e-10:
        return atr_val, fallback
    ratio = atr_val / median_tr
    if ratio >= 1.8:
        return atr_val, "Très Haute"
    if ratio >= 1.2:
        return atr_val, "Haute"
    if ratio >= 0.7:
        return atr_val, "Moyenne"
    return atr_val, "Basse"


# displayPrecision OANDA figee (AccountInstruments, compte practice,
# releve du 2026-09-25) ; regles JPY=3 / autres=5 pour le reste.
_PRECISION_OANDA: Final[Mapping[str, int]] = {
    "DE30_EUR": 1, "XAU_USD": 3, "SPX500_USD": 1,
    "NAS100_USD": 1, "US30_USD": 1,
}


def instrument_precision(inst: str) -> int:
    if inst in _PRECISION_OANDA:
        return _PRECISION_OANDA[inst]
    return 3 if "JPY" in inst else 5


def calc_distance_pct(niveau: float, prix: float) -> Optional[float]:
    if not (math.isfinite(niveau) and math.isfinite(prix)):
        return None
    if abs(niveau) < 1e-12:
        return None
    dist = abs(prix - niveau) / abs(niveau) * 100.0
    return dist if dist <= 100.0 else None


def _round4(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(v, 4)


def format_distance(dist_pct: Optional[float]) -> str:
    return "N/A" if dist_pct is None else f"{dist_pct:.3f}%"


def get_session(dt: datetime, tf: str) -> SessionT:
    """Session de la bougie (heure d'OUVERTURE). D1/Weekly -> DailyClose."""
    if tf in ("D1", "Weekly"):
        return "DailyClose"
    london_h = dt.astimezone(_tz("Europe/London")).hour
    ny_h = dt.astimezone(_tz("America/New_York")).hour
    tokyo_h = dt.astimezone(_tz("Asia/Tokyo")).hour
    london = 8 <= london_h < 17
    ny = 9 <= ny_h < 17
    if london and ny:
        return "London_NY_Overlap"
    if london:
        return "London"
    if ny:
        return "NewYork"
    if 9 <= tokyo_h < 18:
        return "Tokyo"
    return "Off"


def compute_confluence_score(dist_atr: float, session: str,
                             has_sweep: bool) -> int:
    """Bareme unique, utilise par le domaine ET par le validateur."""
    score = SCORE_BASE + SCORE_TYPE_BONUS + SESSION_BONUS[session]
    if dist_atr <= SCORE_DIST_BONUS_MAX_ATR:
        score += SCORE_DIST_BONUS
    if has_sweep:
        score += SCORE_SWEEP_BONUS
    return score


def status_for_elapsed(candles_elapsed: int, tf: str) -> StatusT:
    thr = TF_STATUT[tf]
    if candles_elapsed <= thr["Fresh"]:
        return "Fresh"
    if candles_elapsed <= thr["Aged"]:
        return "Aged"
    return "Stale"


class AlignmentError(Exception):
    """Bougie D1/Weekly non alignee sur 17:00 America/New_York."""


def confirmation_time(signal_time: datetime, tf: str) -> datetime:
    """Cloture de la bougie de cassure. H1/H4 : ouverture + 1 barre.
    D1/Weekly : prochaine frontiere 17:00 New York (DST-correct). Fail-closed
    si l'ouverture n'est pas sur la frontiere attendue."""
    if tf in ("H1", "H4"):
        return signal_time + timedelta(seconds=BAR_SECONDS[tf])
    ny = _tz(OANDA_ALIGNMENT_TZ)
    local = signal_time.astimezone(ny)
    if (local.hour, local.minute, local.second) != (
            OANDA_DAILY_ALIGNMENT, 0, 0):
        raise AlignmentError(
            f"{tf} ouverture {signal_time.isoformat()} hors alignement")
    days = 1 if tf == "D1" else 7
    nxt = datetime.combine(local.date() + timedelta(days=days),
                           local.time().replace(tzinfo=None), tzinfo=ny)
    return nxt.astimezone(timezone.utc)


def age_minutes(signal_time: datetime, tf: str, scan_time: datetime) -> int:
    delta = (scan_time - confirmation_time(signal_time, tf)).total_seconds()
    return int(max(0.0, delta) // 60)


def candle_close_time(open_time: datetime, tf: str) -> datetime:
    """Cloture d'une bougie complete (meme definition que confirmation_time).
    Repli sur ouverture + 1 barre si l'ouverture D1/Weekly est hors
    alignement : le defaut d'alignement reste signale en aval, a la
    construction du signal, jamais masque ici."""
    try:
        return confirmation_time(open_time, tf)
    except AlignmentError:
        return open_time + timedelta(seconds=BAR_SECONDS[tf])


def trim_to_asof(df: pd.DataFrame, tf: str, as_of: datetime) -> pd.DataFrame:
    """Coupure causale (5.25 H1) : ecarte les bougies dont la cloture est
    posterieure a as_of (tz-aware UTC). Pure ; ne modifie pas df ; renvoie
    df lui-meme (meme objet) si rien n'est ecarte. Seule la queue de la
    serie peut etre concernee."""
    keep = len(df)
    while keep > 0 and candle_close_time(
            df.index[keep - 1].to_pydatetime(), tf) > as_of:
        keep -= 1
    return df if keep == len(df) else df.iloc[:keep]


# ---- 4.2 parsing des bougies ----------------------------------------------

def _candles_to_df(raw: Sequence[Mapping[str, Any]], inst: str,
                   gran: str) -> pd.DataFrame:
    """Parsing en un seul passage (BUG-01) : un seul pd.to_datetime
    vectorise pour toutes les bougies. Ne renvoie jamais None ; leve
    InsufficientDataError si moins de MIN_CANDLES bougies exploitables."""
    times: list[str] = []
    cols: dict[str, list[float]] = {"open": [], "high": [], "low": [],
                                    "close": []}
    for c in raw:
        try:
            mid = c["mid"]
            o, h, lo, cl = (float(mid["o"]), float(mid["h"]),
                            float(mid["l"]), float(mid["c"]))
            t = str(c["time"])
        except (KeyError, ValueError, TypeError) as exc:
            _log(logging.WARNING, "candle_malformed", instrument=inst,
                 granularity=gran, err=str(exc))
            continue
        if not all(math.isfinite(v) for v in (o, h, lo, cl)):
            _log(logging.WARNING, "candle_nonfinite", instrument=inst,
                 granularity=gran, t=t)
            continue
        if min(o, h, lo, cl) <= 0:
            _log(logging.WARNING, "candle_nonpositive", instrument=inst,
                 granularity=gran, t=t)
            continue
        if not (h >= lo and h >= max(o, cl) and lo <= min(o, cl)):
            _log(logging.WARNING, "candle_inconsistent", instrument=inst,
                 granularity=gran, t=t)
            continue
        times.append(t)
        for k, v in zip(cols, (o, h, lo, cl)):
            cols[k].append(v)
    # AUD-07 : on deduplique AVANT le seuil MIN_CANDLES. Avant, 50 bougies
    # au meme timestamp etaient comptees comme valides, ne laissant qu'une
    # seule bougie apres dedup sans declencher InsufficientDataError.
    index = pd.DatetimeIndex(pd.to_datetime(times, utc=True), name="time")
    df = pd.DataFrame(cols, index=index).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if len(df) < MIN_CANDLES:
        raise InsufficientDataError(
            f"{inst} {gran} : {len(df)} bougies exploitables uniques "
            f"(< {MIN_CANDLES}, {len(raw)} recues)")
    return df


# ---- 4.3 pivots & tendance -------------------------------------------------

def _classify_swings(
    pivots: Sequence[tuple[int, float, str]],
) -> list[SwingDict]:
    swings: list[SwingDict] = []
    prev_h: Optional[float] = None
    prev_l: Optional[float] = None
    for idx, price, k in pivots:
        if k == "H":
            kind: Literal["HH", "LH", "HL", "LL"] = (
                "HH" if prev_h is None or price > prev_h else "LH")
            prev_h = price
        else:
            kind = "HL" if prev_l is None or price > prev_l else "LL"
            prev_l = price
        swings.append({"idx": idx, "price": price, "kind": kind})
    return swings


def detect_swing_points(data: pd.DataFrame, tf: str) -> list[SwingDict]:
    """Pivots sur fenetre centree ; dedup par INDEX, puis R13-2 : fusion des
    pivots de meme type au prix STRICTEMENT egal espaces de <= lookback
    barres (on garde le plus ancien, cf. la boucle de fusion ci-dessous).

    ``start`` est ancre sur n (fin de la serie recue) : sur une serie
    complete, des pivots anciens sortent de la fenetre quand la serie glisse
    (C-03). Depuis 5.30 (D3), ``detect_choch`` appelle cette fonction sur
    ``df.iloc[:idx+1]`` pour chaque ancre, ce qui supprime ce residu pour la
    detection ; il reste vrai pour tout appel sur une serie complete.
    """
    lookback = SWING_LOOKBACK[tf]
    history = SWING_HISTORY[tf]
    n = len(data)
    if n < 2 * lookback + 1:
        return []
    win = 2 * lookback + 1
    high_s = data["high"].reset_index(drop=True)
    low_s = data["low"].reset_index(drop=True)
    h_mask = (high_s == high_s.rolling(win, center=True,
                                       min_periods=win).max()).to_numpy()
    l_mask = (low_s == low_s.rolling(win, center=True,
                                     min_periods=win).min()).to_numpy()
    high_arr = high_s.to_numpy()
    low_arr = low_s.to_numpy()
    pivots: list[tuple[int, float, str]] = []
    # dernier pivot confirmable : i = n-1-lookback (range exclut end)
    for i in range(max(lookback, n - history - lookback), n - lookback):
        if h_mask[i]:
            pivots.append((i, float(high_arr[i]), "H"))
        elif l_mask[i]:
            # un index a la fois max ET min (plat degenere) -> high seul
            pivots.append((i, float(low_arr[i]), "L"))
    # R13-2 : deux bougies au plus haut (ou plus bas) STRICTEMENT egal,
    # espacees de <= lookback barres, forment UN SEUL swing : meme niveau de
    # liquidite teste deux fois. Sans cette deduplication, le second pivot
    # etait etiquete LH/LL sans aucun mouvement de prix, pouvant fausser la
    # tendance (mesure OANDA practice : 12/132 unites concernees, tendance
    # changee dans 1 cas ; 0 signal emis modifie). On garde le PREMIER
    # (etablissement du niveau).
    kept: list[tuple[int, float, str]] = []
    last_of_kind: dict[str, tuple[int, float, str]] = {}
    for piv in pivots:
        prev = last_of_kind.get(piv[2])
        if prev is not None and prev[1] == piv[1] \
                and piv[0] - prev[0] <= lookback:
            continue
        kept.append(piv)
        last_of_kind[piv[2]] = piv
    return _classify_swings(kept)


def get_structural_trend(swings: Sequence[SwingDict]) -> TrendT:
    if len(swings) < 4:
        return "Range"
    recent = swings[-6:]
    highs = [s["kind"] for s in recent if s["kind"] in ("HH", "LH")]
    lows = [s["kind"] for s in recent if s["kind"] in ("HL", "LL")]
    if not highs or not lows:
        return "Range"
    if highs[-1] == "HH" and lows[-1] == "HL":
        return "Bullish"
    if highs[-1] == "LH" and lows[-1] == "LL":
        return "Bearish"
    return "Range"


# ---- 4.4 resolution du signal ---------------------------------------------

_SigResult = tuple[Optional[SigTypeT], Optional[DirectionT], Optional[float]]
_NONE_SIG: Final[_SigResult] = (None, None, None)


def _last_of_kind(swings: Sequence[SwingDict],
                  kind: str) -> Optional[SwingDict]:
    """Dernier pivot du type demande.

    NB (B4, OUVERT) : le constat B4 — un pivot plus recent d'un AUTRE type
    existe apres le pivot choisi — n'est PAS traite par cette fonction. La
    selection est inchangee depuis r8 ; la corriger est une decision de
    regle en attente.
    """
    for s in reversed(swings):
        if s["kind"] == kind:
            return s
    return None


def _resolve_signal(trend: TrendT, close_arr: np.ndarray, idx: int,
                    swings: Sequence[SwingDict]) -> _SigResult:
    c0, c1 = close_arr[idx], close_arr[idx - 1]
    if trend == "Bullish":
        hl = _last_of_kind(swings, "HL")
        if hl is not None and c0 < hl["price"] <= c1:
            return "CHoCH", "Bearish", hl["price"]
        hh = _last_of_kind(swings, "HH")
        if hh is not None and c1 <= hh["price"] < c0:
            return "BOS", "Bullish", hh["price"]
    elif trend == "Bearish":
        lh = _last_of_kind(swings, "LH")
        if lh is not None and c1 <= lh["price"] < c0:
            return "CHoCH", "Bullish", lh["price"]
        ll = _last_of_kind(swings, "LL")
        if ll is not None and c0 < ll["price"] <= c1:
            return "BOS", "Bearish", ll["price"]
    return _NONE_SIG


def _detect_liquidity_sweep(high_arr: np.ndarray, low_arr: np.ndarray,
                            idx: int, swings: Sequence[SwingDict],
                            atr_val: float, direction: DirectionT) -> bool:
    """Seuls les 3 pivots les plus recents constituent des pools actifs."""
    margin = atr_val * 0.25
    if direction == "Bearish":
        pools = [s for s in swings if s["kind"] in ("HH", "LH")][-3:]
        return any(high_arr[idx] - s["price"] > margin for s in pools)
    pools = [s for s in swings if s["kind"] in ("HL", "LL")][-3:]
    return any(s["price"] - low_arr[idx] > margin for s in pools)


# ---- 4.5 largeur des Bollinger --------------------------------------------

def compute_bb_width(data: pd.DataFrame, length: int = 20,
                     std: int = 2) -> tuple[Optional[float], str]:
    """(pct brut, regime). F3 : le regime est calcule sur la valeur arrondie
    a 2 decimales, exactement celle publiee dans le payload, pour que le
    validateur retrouve le meme regime. Le pct renvoye reste la valeur
    BRUTE : le label UI est formate separement par format_bb_width (F7),
    qui arrondit elle-meme a 2 decimales (l'affichage UI n'est donc PAS
    la valeur brute)."""
    close = data["close"]
    if len(close) < length * 2:
        return None, "N/A"
    sma = close.rolling(length).mean()
    std_dev = close.rolling(length).std()
    bb_w = (2 * std * std_dev) / sma.where(sma.abs() > 1e-12)
    bb_avg = bb_w.rolling(length).mean()
    pct_val = ((bb_w - bb_avg) / bb_avg.where(bb_avg.abs() > 1e-12)
               * 100.0).iloc[-1]
    if pd.isna(pct_val) or not math.isfinite(pct_val):
        return None, "N/A"
    published = round(float(pct_val), 2)
    if published <= -25:
        return float(pct_val), "Squeeze"
    if published >= 25:
        return float(pct_val), "Expansion"
    return float(pct_val), "Normal"


def format_bb_width(pct: Optional[float], regime: str) -> str:
    """F7 : affiche la valeur PUBLIEE (arrondie a 2 decimales, exactement
    celle du payload) et non l'entier tronque. Avant, un pct brut de -24,97
    s'affichait "-25%_Normal" alors que le regime (calcule sur l'arrondi a 2
    decimales, cf. compute_bb_width) est Normal : le label contredisait le
    regime qu'il affichait lui-meme (mesure : ~1 % des signaux)."""
    if pct is None:
        return "N/A"
    # + 0.0 normalise le zero negatif : round(-0.001, 2) == -0.0 aurait donne
    # un label trompeur "-0.00%_Normal" ; en IEEE 754, -0.0 + 0.0 == +0.0
    # (defaut 6.2.13 de l'audit).
    published = round(pct, 2) + 0.0
    return f"{published:+.2f}%_{regime}"


# ---- 4.6 construction du SignalCore ---------------------------------------

@dataclass(frozen=True)
class _Ohlc:
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


def _evaluate_candle(*, idx: int, df: pd.DataFrame, ohlc: _Ohlc,
                     swings: Sequence[SwingDict], atr_val: float,
                     atr_regime: str, trend: TrendT,
                     tf: str, prec: int) -> Optional[SignalCore]:
    sig_type, direction, level = _resolve_signal(trend, ohlc.close, idx,
                                                 swings)
    if sig_type is None or direction is None or level is None:
        return None

    rng_v = ohlc.high[idx] - ohlc.low[idx]
    if rng_v <= 0:
        return None
    body_ratio = abs(ohlc.close[idx] - ohlc.open[idx]) / rng_v
    if body_ratio < 0.40:
        return None
    force: Literal["Fort", "Moyen"] = "Fort" if body_ratio >= 0.60 else "Moyen"

    # R13-1 : dist_atr (pilote le filtre 1,8 ATR, le bonus de score et donc
    # MIN_SCORE) est calcule depuis les valeurs PUBLIEES : prix arrondis a
    # displayPrecision et ATR arrondi a precision+2, exactement ce que le
    # validateur recalcule depuis le payload. Avant (R11-3), le domaine
    # utilisait l'ATR brut alors que le validateur utilisait l'ATR publie :
    # ~0,07 % des candidats (4/5728 mesures) etaient emis puis REJETES par le
    # contrat sur un ecart de 0,01 ATR (signal valide perdu silencieusement).
    # Les prix OANDA mid etant deja a displayPrecision, ce calcul est en
    # pratique identique au brut ; seules les frontieres d'arrondi changent.
    close_pub = round(float(ohlc.close[idx]), prec)
    level_pub = round(float(level), prec)
    atr_pub = round(atr_val, prec + 2)
    dist_atr = round(abs(close_pub - level_pub) / atr_pub, 2)
    if dist_atr > ATR_DIST_MULT:
        return None

    candle_time = df.index[idx].to_pydatetime()
    session = get_session(candle_time, tf)
    has_sweep = sig_type == "CHoCH" and _detect_liquidity_sweep(
        ohlc.high, ohlc.low, idx, swings, atr_val, direction)
    score = compute_confluence_score(dist_atr, session, has_sweep)
    if score < MIN_SCORE:
        return None

    n = ohlc.close.size
    elapsed = (n - 1) - idx
    # R12-1 — Invalidation sur CLOTURE (et non sur simple meche) : niveau
    # perdu APRES la confirmation (bougies idx+1..), avec une marge ATR.
    #  Bullish : ancienne resistance cassee ; echec si une cloture < level - marge.
    #  Bearish : ancien support casse ; echec si une cloture > level + marge.
    # Une meche qui revient clore du bon cote (sweep / retest) n'invalide pas.
    buf = INVALIDATION_BUFFER_ATR * atr_val
    if direction == "Bullish":
        invalidated = bool((ohlc.close[idx + 1:] < level - buf).any())
    else:
        invalidated = bool((ohlc.close[idx + 1:] > level + buf).any())
    base_status = status_for_elapsed(elapsed, tf)
    # R11-2 : Stale prioritaire (un signal expire n'est jamais emis)
    statut: StatusT = ("Invalidated"
                       if invalidated and base_status != "Stale"
                       else base_status)

    bb_pct, bb_regime = compute_bb_width(
        df.iloc[max(0, idx + 1 - 40): idx + 1])

    return SignalCore(
        sig_type=sig_type, direction=direction, level=float(level),
        close_price=float(ohlc.close[idx]),
        current_price=float(ohlc.close[-1]),
        has_sweep=bool(has_sweep), atr_val=float(atr_val),
        volatilite=atr_regime, trend=trend, force=force,
        dist_atr=float(dist_atr), score=int(score),
        bb_width_pct=bb_pct, bb_regime=bb_regime,
        signal_time_utc=candle_time, session=session, statut=statut,
        candles_elapsed=int(elapsed),
    )


def detect_choch(df: pd.DataFrame, tf: str, inst: str,
                 prec: int) -> Optional[SignalCore]:
    """Detection causale par offset, avec TRONCATURE A L'ANCRE (D3).

    Pour chaque idx examine, les pivots, la tendance et l'ATR ne voient que
    ``df.iloc[:idx+1]``. L'evaluation de la bougie garde la serie complete
    (prix courant = derniere cloture, invalidation sur les clotures
    posterieures, anciennete) : c'est la condition pour ne pas modifier les
    signaux a l'offset 0. Le premier match (le plus recent) gagne.

    `prec` (displayPrecision OANDA) n'est utilise que pour le calcul de
    dist_atr (R13-1) : c'est la precision de PUBLICATION, qui doit etre la
    meme dans le domaine et dans le validateur."""
    n = len(df)
    lookback = SWING_LOOKBACK[tf]
    ohlc = _Ohlc(
        open=df["open"].to_numpy(dtype=np.float64),
        high=df["high"].to_numpy(dtype=np.float64),
        low=df["low"].to_numpy(dtype=np.float64),
        close=df["close"].to_numpy(dtype=np.float64),
    )
    for offset in range(DETECTION_LOOKBACK[tf]):
        idx = n - 1 - offset
        if idx < 1:
            break
        # D3 : tout ce qui determine le niveau et le filtre est recalcule sur
        # le prefixe ferme a idx. La serie complete reste utilisee pour
        # _evaluate_candle (current_price, invalidation, candles_elapsed).
        window = df.iloc[: idx + 1]
        swings = detect_swing_points(window, tf)
        # pivot i confirme a la bougie i+lookback, qui doit etre <= idx-1
        prev_swings = [s for s in swings if s["idx"] <= idx - (lookback + 1)]
        trend = get_structural_trend(prev_swings)
        if trend == "Range":
            continue
        atr_val, atr_regime = calc_atr_bundle(window, inst)
        if not (math.isfinite(atr_val) and atr_val > 0):
            continue
        sig = _evaluate_candle(idx=idx, df=df, ohlc=ohlc,
                               swings=prev_swings, atr_val=atr_val,
                               atr_regime=atr_regime, trend=trend, tf=tf,
                               prec=prec)
        if sig is not None:
            return sig
    return None


# ---- 4.7 projections (ligne UI / payload JSON) ----------------------------

def _make_signal_id(inst: str, tf: str, signal_time: datetime,
                    sig_type: str, direction: str) -> str:
    stamp = signal_time.strftime("%Y%m%dT%H%M")
    raw = f"{inst}|{tf}|{stamp}Z|{sig_type}|{direction}|{RULE_VERSION}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{inst}__{tf}__{stamp}__{digest}"


def _signal_id(inst: str, tf: str, sig: SignalCore) -> str:
    return _make_signal_id(inst, tf, sig.signal_time_utc, sig.sig_type,
                           sig.direction)


@dataclass(frozen=True)
class _Published:
    """Prix publies (arrondis a displayPrecision) et distances derivees."""
    prec: int
    level: float
    close_price: float
    current_price: float
    distance_pct: Optional[float]
    current_distance_pct: Optional[float]


def _published(sig: SignalCore, prec: int) -> _Published:
    level = round(sig.level, prec)
    close_p = round(sig.close_price, prec)
    current_p = round(sig.current_price, prec)
    return _Published(
        prec=prec, level=level, close_price=close_p, current_price=current_p,
        distance_pct=_round4(calc_distance_pct(level, close_p)),
        current_distance_pct=_round4(calc_distance_pct(level, current_p)),
    )


def signal_to_row(inst: str, tf: str, sig: SignalCore,
                       prec: int) -> dict[str, Any]:
    pub = _published(sig, prec)
    return {
        "Instrument": inst.replace("_", "/"),
        "Timeframe": tf,
        "Type": sig.sig_type,
        "Ordre": "Achat" if sig.direction == "Bullish" else "Vente",
        "Signal": f"{sig.direction} {sig.sig_type}",
        "Niveau": f"{pub.level:.{pub.prec}f}",
        "Distance%": format_distance(pub.distance_pct),
        "Distance actuelle %": format_distance(pub.current_distance_pct),
        "Score": int(sig.score),
        "Volatilité": sig.volatilite,
        "Force": sig.force,
        "BB_Width": format_bb_width(sig.bb_width_pct, sig.bb_regime),
        "Statut": sig.statut,
        "Ouverture bougie (UTC)": sig.signal_time_utc.strftime(
            "%Y-%m-%d %H:%M"),
        "Confirmation (UTC)": confirmation_time(
            sig.signal_time_utc, tf).strftime("%Y-%m-%d %H:%M"),
        "signal_id": _signal_id(inst, tf, sig),
        "_time_sort": sig.signal_time_utc,
        "_status_rank": _STATUS_RANK[sig.statut],
    }


def signal_to_payload(inst: str, tf: str, sig: SignalCore,
                      scan_time: datetime,
                      prec: int) -> dict[str, Any]:
    pub = _published(sig, prec)
    return {
        "signal_id": _signal_id(inst, tf, sig),
        "scanner_version": SCANNER_VERSION,
        "rule_version": RULE_VERSION,
        "generated_at": scan_time.isoformat(),
        "pair": inst.replace("_", "/"),
        "pair_oanda": inst,
        "timeframe": tf,
        "type": sig.sig_type,
        "direction": sig.direction,
        "is_bullish": sig.direction == "Bullish",
        "order": "buy" if sig.direction == "Bullish" else "sell",
        "trend": sig.trend,
        "is_choch": sig.sig_type == "CHoCH",
        "status": sig.statut,
        "confluence_score": int(sig.score),
        "level": pub.level,
        "close_price": pub.close_price,
        "current_price": pub.current_price,
        "distance_pct": pub.distance_pct,
        "current_distance_pct": pub.current_distance_pct,
        "distance_atr_multiple": sig.dist_atr,
        "volatility": sig.volatilite,
        "force": sig.force,
        # B5 (v5.28) : + 0.0 normalise le zero negatif (cf. B1) pour que le
        # payload JSON et le label UI disent la meme chose (0.0, pas -0.0).
        "bb_width_pct": (None if sig.bb_width_pct is None
                         else round(sig.bb_width_pct, 2) + 0.0),
        "bb_regime": sig.bb_regime,
        "session": sig.session,
        "signal_time": sig.signal_time_utc.isoformat(),
        "candles_elapsed": int(sig.candles_elapsed),
        "has_sweep": bool(sig.has_sweep),
        "atr": round(sig.atr_val, pub.prec + 2),
        "confirmation_time": confirmation_time(
            sig.signal_time_utc, tf).isoformat(),
        "age_minutes": age_minutes(sig.signal_time_utc, tf, scan_time),
    }


# =====================================================================
# SECTION 5 — COUCHE I/O (OANDA)
# =====================================================================

class InsufficientDataError(Exception):
    """Reponse OANDA valide mais < MIN_CANDLES bougies exploitables
    (comptee en no_data, jamais en failed)."""


class ScanCancelled(Exception):
    """Annulation demandee (timeout global ou abandon auth) avant retry."""


def _fetch_candles_raw(inst: str, gran: str,
                       creds: OandaCredentials) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"count": GRAN_COUNT[gran],
                               "granularity": gran, "price": "M",
                               "alignmentTimezone": OANDA_ALIGNMENT_TZ,
                               "dailyAlignment": OANDA_DAILY_ALIGNMENT}
    if gran == "W":
        params["weeklyAlignment"] = OANDA_WEEKLY_ALIGNMENT
    req = instruments.InstrumentsCandles(instrument=inst, params=params)
    _get_oanda_api(creds).request(req)
    resp = req.response if isinstance(req.response, dict) else {}
    candles = resp.get("candles", [])
    if not isinstance(candles, list):
        return []
    return [c for c in candles
            if isinstance(c, dict) and c.get("complete") is True]


def _token_fingerprint(creds: OandaCredentials) -> str:
    return hashlib.sha256(creds.token.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class PrecisionSnapshot:
    source: str                       # "api" | PINNED_PRECISION_SOURCE | "none"
    values: Mapping[str, int]
    drift: tuple[str, ...]            # instruments ou api != table figee
    error: Optional[str]

    def get(self, inst: str) -> Optional[int]:
        return self.values.get(inst)


@st.cache_data(ttl=PRECISION_CACHE_TTL_SECONDS, show_spinner=False,
               max_entries=8)
def _fetch_precisions(env: str, token_fp: str, cache_bust: int,
                      _creds: OandaCredentials) -> dict[str, int]:
    """Lecture seule : AccountList (si OANDA_ACCOUNT_ID absent) puis
    AccountInstruments. Leve en cas d'echec (non mis en cache)."""
    from oandapyV20.endpoints import accounts
    api = _get_oanda_api(_creds)
    acc_id = (os.environ.get("OANDA_ACCOUNT_ID")
              or _secret("OANDA_ACCOUNT_ID"))
    if not acc_id:
        r_list = accounts.AccountList()
        api.request(r_list)
        accs = r_list.response.get("accounts", [])
        if not accs:
            raise ConfigError("aucun compte pour ce token")
        acc_id = str(accs[0]["id"])
    req = accounts.AccountInstruments(
        accountID=acc_id, params={"instruments": ",".join(INSTRUMENTS)})
    api.request(req)
    out: dict[str, int] = {}
    for item in req.response.get("instruments", []):
        name, prec = item.get("name"), item.get("displayPrecision")
        if isinstance(name, str) and _is_int(prec) and 0 <= prec <= 10:
            out[name] = prec
    # C-14 : une reponse vide ou incomplete n'est PAS un succes : elle leve
    # (donc n'est pas mise en cache 1 h) et resolve_precision applique la
    # politique de repli.
    missing = [i for i in INSTRUMENTS if i not in out]
    if missing:
        raise ConfigError(
            f"AccountInstruments incomplet : {len(out)}/{len(INSTRUMENTS)} "
            f"instruments exploitables (manquants : {', '.join(missing[:5])})")
    return out


def resolve_precision(creds: OandaCredentials,
                      cache_bust: int) -> PrecisionSnapshot:
    """Politique (CHOCH_PRECISION_POLICY) :
      pinned_fallback (defaut, zero regression) : API sinon table figee,
        source tracee en meta ;
      strict : API obligatoire ; sinon AUCUNE precision -> unites failed."""
    policy = (os.environ.get("CHOCH_PRECISION_POLICY")
              or "pinned_fallback").strip().lower()
    if policy not in VALID_PRECISION_POLICIES:     # C-13 : jamais de repli muet
        raise ConfigError(
            f"CHOCH_PRECISION_POLICY invalide : {policy!r} (attendu "
            f"{'|'.join(VALID_PRECISION_POLICIES)})")
    pinned = {i: instrument_precision(i) for i in INSTRUMENTS}
    try:
        api_vals = _fetch_precisions(creds.env, _token_fingerprint(creds),
                                     cache_bust, _creds=creds)
    except Exception as exc:  # noqa: BLE001 - repli explicite
        err = f"{type(exc).__name__}"
        _log(logging.WARNING, "precision_api_unavailable", err=err,
             policy=policy, env=creds.env)
        if policy == "strict":
            return PrecisionSnapshot("none", {}, (), err)
        return PrecisionSnapshot(PINNED_PRECISION_SOURCE, pinned, (), err)
    drift = tuple(sorted(i for i in INSTRUMENTS
                         if i in api_vals and api_vals[i] != pinned[i]))
    if drift:
        _log(logging.WARNING, "precision_drift", instruments=list(drift))
    vals = {i: api_vals[i] for i in INSTRUMENTS if i in api_vals}
    return PrecisionSnapshot("api", vals, drift, None)


def _fetch_with_retry(inst: str, gran: str, creds: OandaCredentials,
                      cancel_event: threading.Event) -> list[dict[str, Any]]:
    """Retry sur 429, 5xx et erreurs reseau ; 401 et 4xx remontent tout de
    suite. L'annulation est testee avant chaque backoff."""
    attempt = 0
    while True:
        try:
            return _fetch_candles_raw(inst, gran, creds)
        except V20Error as exc:
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt >= OANDA_MAX_RETRIES:
                # 401 n'est pas journalise ici : l'echec d'auth est logge en
                # amont par _scan_one_inner (oanda_auth_failure), qui compte
                # les echecs et peut annuler le scan (ScanControl).
                if exc.code != 401:
                    _log(logging.WARNING, "oanda_v20_error", instrument=inst,
                         granularity=gran, code=exc.code, err=str(exc))
                raise
        except requests.RequestException as exc:
            if attempt >= OANDA_MAX_RETRIES:
                _log(logging.WARNING, "oanda_network_error", instrument=inst,
                     granularity=gran, err=str(exc))
                raise
        if cancel_event.is_set():
            raise ScanCancelled(f"annulation demandee pour {inst} {gran}")
        time.sleep(OANDA_BACKOFF_BASE * (2 ** attempt))
        attempt += 1


@st.cache_data(ttl=CANDLES_CACHE_TTL_SECONDS, show_spinner=False,
               max_entries=512)
def get_candles_cached(inst: str, gran: str, env: str, token_fp: str,
                       cache_bust: int, _creds: OandaCredentials,
                       _cancel_event: threading.Event) -> pd.DataFrame:
    """Cle de cache : (inst, gran, env, token_fp, cache_bust). Les arguments
    prefixes par _ ne sont pas hashes (credentials, Event). Ne renvoie jamais
    None : toute panne ou reponse insuffisante LEVE (les exceptions ne sont
    pas mises en cache)."""
    return _candles_to_df(
        _fetch_with_retry(inst, gran, _creds, _cancel_event), inst, gran)


# =====================================================================
# SECTION 6 — ORCHESTRATION
# =====================================================================

class ScanControl:
    """Etat d'annulation PROPRE A UN SCAN (jamais partage entre scans :
    des workers attardes d'un scan expire ne voient pas le scan suivant)."""

    def __init__(self) -> None:
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._auth_failures = 0
        self._auth_aborted = False

    def record_auth_failure(self) -> int:
        with self._lock:
            self._auth_failures += 1
            if self._auth_failures >= MAX_AUTH_FAILURES:
                self._auth_aborted = True
                self.cancel_event.set()
            return self._auth_failures

    @property
    def auth_aborted(self) -> bool:
        with self._lock:
            return self._auth_aborted

    def cancel(self) -> None:
        self.cancel_event.set()

    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()


@dataclass(frozen=True)
class UnitOutcome:
    inst: str
    tf: str
    sig: Optional[SignalCore] = None
    kind: OutcomeT = "no_signal"    # ignore si sig is not None
    detail: str = ""
    # C-02 : cloture de la derniere bougie complete retenue (apres as-of) ;
    # None si l'unite n'a pas atteint la detection.
    last_close: Optional[datetime] = None
    # D2 (lot B2) : marquage UI seulement, jamais dans le JSON.
    recassure: bool = False


@dataclass
class ScanResult:
    rows: list[dict[str, Any]]
    payloads: list[dict[str, Any]]
    errors: list[str]
    scan_time: datetime
    auth_aborted: bool
    # Compteurs EXCLUSIFS ; somme == 132 (verifiee par serialize_pipeline)
    coverage_counts: dict[str, int]
    env: str = "practice"
    precision: Optional[PrecisionSnapshot] = None
    # C-02 : unites dont la derniere bougie depasse FEED_MAX_AGE_HOURS
    # (alerte seulement ; aucun signal n'est filtre).
    stale_feed: list[str] = field(default_factory=list)
    # D2/D10 (lot B2) : metadonnees d'affichage, hors JSON et hors exports.
    recassure: dict[str, bool] = field(default_factory=dict)
    ref_age_hours: dict[str, float] = field(default_factory=dict)


def _is_recassure(df: pd.DataFrame, tf: str, sig: SignalCore) -> bool:
    """D2 (C-09) : le niveau a-t-il deja ete franchi en CLOTURE dans le meme
    sens entre son pivot et la bougie de signal ?

    Mesure d'information pour l'UI uniquement : ne filtre rien, n'entre ni
    dans le JSON ni dans les exports. Reproduit la definition de la mesure
    C-09 : dernier pivot de meme prix avant l'ancre, puis au moins un
    franchissement sur deux clotures consecutives.
    """
    try:
        idx = int(df.index.get_loc(sig.signal_time_utc))
    except (KeyError, TypeError):
        return False
    level = float(sig.level)
    # Meme fenetre que detect_choch (D3) : prefixe ferme a l'ancre. Sur la
    # serie complete, le pivot du niveau peut etre sorti de la fenetre.
    swings = detect_swing_points(df.iloc[: idx + 1], tf)
    pivots = [s for s in swings
              if s["idx"] < idx and round(float(s["price"]), 5) == round(level, 5)]
    if not pivots:
        _log(logging.WARNING, "recassure_pivot_missing",
             signal_time=str(sig.signal_time_utc), tf=tf)
        return False
    start = pivots[-1]["idx"]
    closes = df["close"].to_numpy(dtype=np.float64)
    seg = closes[start:idx]
    if seg.size < 2:
        return False
    up = sig.direction == "Bullish"
    for a, b in zip(seg[:-1], seg[1:]):
        if ((a <= level < b) if up else (b < level <= a)):
            return True
    return False


def _scan_one_inner(inst: str, tf: str, gran: str, cache_bust: int,
                    creds: OandaCredentials, control: ScanControl,
                    as_of: datetime, prec: int) -> UnitOutcome:
    if control.is_cancelled():
        return UnitOutcome(inst, tf, kind="aborted")
    try:
        df = get_candles_cached(inst, gran, creds.env,
                                _token_fingerprint(creds), cache_bust,
                                _creds=creds,
                                _cancel_event=control.cancel_event)
    except V20Error as exc:
        if exc.code == 401:
            n = control.record_auth_failure()
            _log(logging.ERROR, "oanda_auth_failure", instrument=inst,
                 granularity=gran, count=n)
            return UnitOutcome(inst, tf, kind="aborted",
                               detail=f"auth 401 #{n}")
        return UnitOutcome(inst, tf, kind="failed",
                           detail=f"failed:v20:{exc.code}")
    except ScanCancelled:
        return UnitOutcome(inst, tf, kind="aborted")
    except requests.RequestException as exc:
        _log(logging.ERROR, "oanda_network_failure", instrument=inst,
             granularity=gran, err=str(exc))
        return UnitOutcome(inst, tf, kind="failed",
                           detail=f"failed:net:{type(exc).__name__}")
    except InsufficientDataError as exc:
        _log(logging.WARNING, "oanda_insufficient_data", instrument=inst,
             granularity=gran, err=str(exc))
        return UnitOutcome(inst, tf, kind="no_data", detail="no_data")
    if control.is_cancelled():
        return UnitOutcome(inst, tf, kind="aborted")
    n_raw = len(df)
    df = trim_to_asof(df, tf, as_of)
    if len(df) != n_raw:
        _log(logging.INFO, "asof_trim", instrument=inst, granularity=gran,
             dropped=n_raw - len(df))
    if len(df) < MIN_CANDLES:
        _log(logging.WARNING, "oanda_insufficient_data_asof",
             instrument=inst, granularity=gran, n=len(df))
        return UnitOutcome(inst, tf, kind="no_data", detail="no_data")
    last_close = candle_close_time(df.index[-1].to_pydatetime(), tf)
    sig = detect_choch(df, tf, inst, prec)
    recassure = False if sig is None else _is_recassure(df, tf, sig)
    return UnitOutcome(inst, tf, sig=sig, last_close=last_close,
                       recassure=recassure)


def _scan_one(inst: str, tf: str, gran: str, cache_bust: int,
              creds: OandaCredentials, control: ScanControl,
              as_of: datetime, prec: int) -> UnitOutcome:
    """Frontiere du worker : aucune exception ne remonte a fut.result()."""
    try:
        return _scan_one_inner(inst, tf, gran, cache_bust, creds, control,
                               as_of, prec)
    except Exception as exc:  # noqa: BLE001 — frontiere defensive
        _log(logging.ERROR, "scan_one_unexpected", instrument=inst,
             granularity=gran, err=repr(exc))
        return UnitOutcome(inst, tf, kind="failed",
                           detail=f"failed:unexpected:{type(exc).__name__}")


def run_scan(creds: OandaCredentials, cache_bust: int,
             progress_callback: Optional[Callable[[str, str], None]] = None,
             ) -> ScanResult:
    correlation_id = uuid.uuid4().hex[:12]
    scan_time = datetime.now(timezone.utc)
    control = ScanControl()
    t0 = time.perf_counter()
    _log(logging.INFO, "scan_start", correlation_id=correlation_id,
         env=creds.env, scanner_version=SCANNER_VERSION,
         rule_version=RULE_VERSION, schema_version=SCHEMA_VERSION,
         instruments=len(INSTRUMENTS), timeframes=len(TIMEFRAMES))
    precision = resolve_precision(creds, cache_bust)

    # F5 : tous les accumulateurs sont declares AVANT la boucle de
    # soumission (qui incremente counts/errors pour les unites sans
    # precision connue).
    rows: list[dict[str, Any]] = []
    payloads: list[dict[str, Any]] = []
    errors: list[str] = []
    counts: dict[str, int] = {
        "ok_signal": 0, "ok_no_signal": 0, "ok_not_emitted": 0,
        "invalid_contract": 0, "no_data": 0, "failed": 0, "aborted": 0,
        "timed_out": 0,
    }
    handled: set[Future[UnitOutcome]] = set()
    stale_feed: list[str] = []      # C-02 (alerte seulement)
    recassure: dict[str, bool] = {}  # D2 (UI seulement)
    ref_age_hours: dict[str, float] = {}  # D10 (UI seulement)

    executor = _get_scan_executor()
    futures: dict[Future[UnitOutcome], tuple[str, str, str]] = {}
    for inst in INSTRUMENTS:
        for tf, gran in TIMEFRAMES.items():
            prec_inst = precision.get(inst)
            if prec_inst is None:   # fail-closed, aucun appel reseau
                counts["failed"] += 1
                errors.append(f"{inst}/{tf}: failed:precision_unknown")
                if progress_callback is not None:
                    progress_callback(inst, tf)
                continue
            futures[executor.submit(_scan_one, inst, tf, gran, cache_bust,
                                    creds, control, scan_time,
                                    prec_inst)] = (inst, tf, gran)

    def _handle(fut: Future[UnitOutcome]) -> None:
        handled.add(fut)
        inst, tf, gran = futures[fut]
        try:
            o = fut.result()
        except Exception as exc:  # noqa: BLE001 - T9
            counts["failed"] += 1
            errors.append(f"{inst}/{tf}: failed:result:{type(exc).__name__}")
            if progress_callback is not None:
                progress_callback(inst, tf)
            return
        if o.last_close is not None:    # C-02 : fraicheur du flux (alerte)
            age_h = (scan_time - o.last_close).total_seconds() / 3600.0
            if age_h > FEED_MAX_AGE_HOURS[o.tf]:
                stale_feed.append(f"{o.inst}/{o.tf}")
        try:
            if o.sig is not None:
                # AUD-04 : atomicite row+payload. On construit les DEUX
                # representations en variables locales et on n'append qu'une
                # fois les deux reussies. Avant, rows.append precedait
                # signal_to_payload : si le payload levait, la row restait
                # dans l'UI (comptee failed et absente du JSON).
                prec = precision.get(o.inst)
                if prec is None:  # garanti a la soumission (fail-closed)
                    raise RuntimeError("precision absente apres soumission")
                row = signal_to_row(o.inst, o.tf, o.sig, prec)
                sid = row["signal_id"]
                if o.recassure:
                    recassure[sid] = True
                if o.last_close is not None:
                    ref_age_hours[sid] = max(
                        0.0, (scan_time - o.last_close).total_seconds() / 3600.0)
                if o.sig.statut in EMITTED_STATUSES:
                    payload = signal_to_payload(o.inst, o.tf, o.sig,
                                                scan_time, prec)
                    rows.append(row)
                    payloads.append(payload)
                    counts["ok_signal"] += 1
                else:
                    rows.append(row)
                    counts["ok_not_emitted"] += 1  # Stale : visible, non emis
            elif o.kind == "no_signal":
                counts["ok_no_signal"] += 1
            else:
                counts[o.kind] += 1
                # E2 : errors (-> pairs_failed) ne concerne que failed.
                # Avant, no_data et aborted-401 y etaient aussi ajoutes,
                # et un meme evenement etait compte 2 fois sous 2 noms.
                if o.kind == "failed":
                    errors.append(
                        f"{o.inst}/{o.tf}: {o.detail or 'failed'}")
        except Exception as exc:  # noqa: BLE001 — frontiere du compte
            # A6 : un bug dans signal_to_row/signal_to_payload ne doit
            # JAMAIS perdre le scan entier. L'unite est comptee en failed.
            _log(logging.ERROR, "handle_unexpected", instrument=o.inst,
                 granularity=gran, err=repr(exc))
            counts["failed"] += 1
            kind = ("alignment" if isinstance(exc, AlignmentError)
                    else f"handle:{type(exc).__name__}")
            errors.append(f"{o.inst}/{o.tf}: failed:{kind}")
        finally:
            if progress_callback is not None:
                progress_callback(o.inst, o.tf)

    try:
        for fut in as_completed(futures, timeout=SCAN_GLOBAL_TIMEOUT):
            _handle(fut)
    except FuturesTimeoutError:
        # F1 : concurrent.futures.TimeoutError n'est l'alias du TimeoutError
        # builtin qu'a partir de Python 3.11.
        control.cancel()
    # Race : des futures peuvent finir entre le TimeoutError et ce balayage.
    for fut in futures:
        if fut in handled:
            continue
        if fut.done():
            _handle(fut)
        else:
            fut.cancel()
            counts["timed_out"] += 1

    _log(logging.INFO, "scan_end", correlation_id=correlation_id,
         env=creds.env, signals=len(rows), pipeline=len(payloads),
         errors=len(errors), timed_out=counts["timed_out"],
         auth_aborted=control.auth_aborted, precision_source=precision.source,
         precision_drift=list(precision.drift), counts=counts,
         stale_feed=len(stale_feed),
         total_ms=round((time.perf_counter() - t0) * 1000, 1))
    if stale_feed:
        _log(logging.WARNING, "feed_possibly_frozen", units=len(stale_feed),
             examples=sorted(stale_feed)[:5])
    stale_feed.sort()
    # B3 : determinisme de l'output. L'ordre de rows/payloads depend de
    # l'ordre de completion des workers (as_completed) ; on trie a la source
    # pour qu'un consommateur de ScanResult ait un output stable. L'UI
    # re-trie elle-meme (mergesort) et serialize_pipeline trie par signal_id
    # : aucun changement pour elles.
    rows.sort(key=lambda r: (r["Instrument"], r["Timeframe"], r["signal_id"]))
    payloads.sort(key=lambda p: p["signal_id"])
    return ScanResult(rows=rows, payloads=payloads, errors=errors,
                      scan_time=scan_time, auth_aborted=control.auth_aborted,
                      coverage_counts=counts, env=creds.env,
                      precision=precision, stale_feed=stale_feed,
                      recassure=recassure, ref_age_hours=ref_age_hours)


# =====================================================================
# SECTION 7 — CONTRAT JSON & EXPORTS
# =====================================================================

_RE_SIGNAL_ID = re.compile(
    r"^[A-Z0-9_]{2,20}__(H1|H4|D1|Weekly)__\d{8}T\d{4}__[0-9a-f]{12}$")
_RE_PAIR = re.compile(r"^[A-Z0-9]{2,8}/[A-Z0-9]{2,8}$")
_RE_PAIR_OANDA = re.compile(r"^[A-Z0-9]{2,8}_[A-Z0-9]{2,8}$")
_RE_ISO_UTC = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?\+00:00$")
_SIGNAL_ENUMS: Final[Mapping[str, frozenset[str]]] = {
    "timeframe": frozenset(TIMEFRAMES),
    "type": frozenset({"CHoCH", "BOS"}),
    "direction": frozenset({"Bullish", "Bearish"}),
    "order": frozenset({"buy", "sell"}),
    "trend": frozenset({"Bullish", "Bearish"}),
    "status": frozenset(EMITTED_STATUSES),
    "volatility": frozenset({"Très Haute", "Haute", "Moyenne", "Basse"}),
    "force": frozenset({"Fort", "Moyen"}),
    "bb_regime": frozenset({"Squeeze", "Expansion", "Normal", "N/A"}),
    "session": frozenset(SESSION_BONUS),
}
_SIGNAL_REQUIRED: Final[tuple[str, ...]] = (
    "signal_id", "scanner_version", "rule_version", "generated_at", "pair",
    "pair_oanda", "timeframe", "type", "direction", "is_bullish", "order",
    "trend", "is_choch", "status", "confluence_score", "level", "close_price",
    "current_price", "distance_pct", "current_distance_pct",
    "distance_atr_multiple", "volatility", "force", "bb_width_pct",
    "bb_regime", "session", "signal_time", "candles_elapsed", "has_sweep",
    "atr", "confirmation_time", "age_minutes",
)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate_signal(s: Mapping[str, Any],
                         precision: Optional[Mapping[str, int]] = None,
                         expected_generated_at: Optional[str] = None
                         ) -> Optional[str]:
    """Contrat d'un signal. Renvoie la raison du rejet, ou None."""
    try:
        extra = set(s) - set(_SIGNAL_REQUIRED)
        if extra:
            return f"cles en trop: {sorted(extra)}"
        missing = [k for k in _SIGNAL_REQUIRED if k not in s]
        if missing:
            return f"cles requises manquantes: {missing}"
        if s["scanner_version"] != SCANNER_VERSION:
            return "scanner_version incoherent"
        if s["rule_version"] != RULE_VERSION:
            return "rule_version incoherent"
        if not _RE_SIGNAL_ID.match(s["signal_id"]):
            return "signal_id: pattern invalide"
        if not (_RE_PAIR.match(s["pair"])
                and _RE_PAIR_OANDA.match(s["pair_oanda"])):
            return "pair/pair_oanda: pattern invalide"
        if s["pair"] != s["pair_oanda"].replace("_", "/"):
            return "pair != pair_oanda"
        for k, allowed in _SIGNAL_ENUMS.items():
            if s[k] not in allowed:
                return f"{k}: valeur hors enum ({s[k]!r})"
        tf = s["timeframe"]
        for k in ("is_bullish", "is_choch", "has_sweep"):
            if not isinstance(s[k], bool):
                return f"{k}: pas un booleen"
        if s["is_bullish"] != (s["direction"] == "Bullish"):
            return "is_bullish != (direction == 'Bullish')"
        if s["order"] != ("buy" if s["is_bullish"] else "sell"):
            return "order != is_bullish"
        if s["is_choch"] != (s["type"] == "CHoCH"):
            return "is_choch != (type == 'CHoCH')"
        if s["type"] == "CHoCH" and s["trend"] == s["direction"]:
            return "CHoCH : trend == direction"
        if s["type"] == "BOS" and s["trend"] != s["direction"]:
            return "BOS : trend != direction"
        if s["type"] == "BOS" and s["has_sweep"]:
            return "BOS : has_sweep interdit"
        for k in ("level", "close_price", "current_price", "atr"):
            if not _is_num(s[k]) or not (math.isfinite(s[k]) and s[k] > 0):
                return f"{k}: valeur invalide"
        if precision is not None:
            prec = precision.get(s["pair_oanda"])
            if not _is_int(prec):
                return "precision instrument inconnue"
            # mypy : _is_int est un garde mais ne restreint pas le type ;
            # prec est un int ici (rejette les bool, cf. _is_int).
            assert isinstance(prec, int)
            for k in ("level", "close_price", "current_price"):
                if round(s[k], prec) != s[k]:
                    return f"{k} non represente a displayPrecision={prec}"
            if round(s["atr"], prec + 2) != s["atr"]:
                return "atr non arrondi a precision+2"
        dam = s["distance_atr_multiple"]
        if not _is_num(dam) or not (0.0 <= dam <= ATR_DIST_MULT):
            return "distance_atr_multiple invalide ou hors borne"
        if round(dam, 2) != dam:
            return "distance_atr_multiple non arrondi a 2 decimales"
        # AUD-01 : recalcul EXACT depuis les prix publies. Avant, dam etait
        # seulement verifie en borne : un payload avec ratio reel 96.0 et
        # dam=0.68 passait le validateur (bonus de distance indu).
        expected_dam = round(
            abs(s["close_price"] - s["level"]) / s["atr"], 2)
        if dam != expected_dam:
            return ("distance_atr_multiple non recalculable depuis "
                    "close_price/level/atr")
        # AUD-06 : la direction doit etre coherente avec la cassure.
        # Bullish : clôture AU-DESSUS du niveau casse ; Bearish : en dessous.
        # On autorise l'egalite (arrondi de publication).
        if s["direction"] == "Bullish" and s["close_price"] < s["level"]:
            return "Bullish mais close_price < level"
        if s["direction"] == "Bearish" and s["close_price"] > s["level"]:
            return "Bearish mais close_price > level"
        # AUD-08 / F2 : regime BB coherent avec bb_width_pct. Le controle
        # de coherence None <-> "N/A" est HORS du `if bb is not None`
        # (avant : imbrique donc mort). Le regime attendu est calcule sur
        # la valeur publiee (arrondie a 2 decimales, cf. compute_bb_width).
        bb = s["bb_width_pct"]
        if (bb is None) != (s["bb_regime"] == "N/A"):
            return "bb_regime incoherent avec bb_width_pct"
        if bb is not None:
            if not (_is_num(bb) and math.isfinite(bb)):
                return "bb_width_pct invalide"
            if round(bb, 2) != bb:
                return "bb_width_pct non arrondi a 2 decimales"
            expected_regime = ("Squeeze" if bb <= -25 else
                               "Expansion" if bb >= 25 else "Normal")
            if s["bb_regime"] != expected_regime:
                return (f"bb_regime {s['bb_regime']} incoherent avec "
                        f"bb_width_pct={bb}")
        # Distances : recalcul EXACT depuis les prix publies (R11-4)
        for k_dist, k_px in (("distance_pct", "close_price"),
                             ("current_distance_pct", "current_price")):
            if _round4(calc_distance_pct(s["level"], s[k_px])) != s[k_dist]:
                return f"{k_dist} non recalculable depuis level/{k_px}"
        # Score : recalcul EXACT (R11-3)
        if not _is_int(s["confluence_score"]):
            return "confluence_score: pas un entier"
        expected_score = compute_confluence_score(
            dam, s["session"], s["has_sweep"])
        if s["confluence_score"] != expected_score:
            return (f"confluence_score {s['confluence_score']} != "
                    f"bareme {expected_score}")
        if s["confluence_score"] < MIN_SCORE:
            return "confluence_score < MIN_SCORE"
        # Horodatages
        for k in ("generated_at", "signal_time", "confirmation_time"):
            if not _RE_ISO_UTC.match(str(s[k])):
                return f"{k}: pas ISO 8601 UTC"
        if (expected_generated_at is not None
                and s["generated_at"] != expected_generated_at):
            return "generated_at != meta.generated_at"
        sig_t = datetime.fromisoformat(s["signal_time"])
        conf_t = datetime.fromisoformat(s["confirmation_time"])
        gen_t = datetime.fromisoformat(s["generated_at"])
        # AUD-05 : chronologie. Un signal ne peut pas etre confirme APRES
        # sa generation. Avant, max(0.0, ...) masquait ce cas et age_minutes
        # valait 0 pour un signal "confirme dans le futur".
        if conf_t > gen_t:
            return "confirmation_time posterieur a generated_at"
        if s["signal_id"] != _make_signal_id(
                s["pair_oanda"], tf, sig_t, s["type"], s["direction"]):
            return "signal_id non recalculable (hash/paire/tf/instant)"
        if conf_t != confirmation_time(sig_t, tf):
            return "confirmation_time != signal_time + 1 barre"
        if s["session"] != get_session(sig_t, tf):
            return "session incoherente avec signal_time/timeframe"
        if not _is_int(s["age_minutes"]) or s["age_minutes"] != int(
                max(0.0, (gen_t - conf_t).total_seconds()) // 60):
            return "age_minutes incoherent avec confirmation_time"
        # Statut <-> candles_elapsed
        elapsed = s["candles_elapsed"]
        if not _is_int(elapsed) or elapsed < 0:
            return "candles_elapsed: entier >= 0 attendu"
        base = status_for_elapsed(elapsed, tf)
        if base == "Stale":
            return "signal expire (Stale) emis"
        if s["status"] == "Invalidated":
            if elapsed < 1:
                return "Invalidated sans bougie posterieure"
        elif s["status"] != base:
            return f"status {s['status']} != {base} (candles_elapsed)"
    except Exception as exc:  # noqa: BLE001 — frontiere fail-closed
        return f"validateur: {type(exc).__name__}"
    return None


def _json_default(obj: Any) -> Any:
    """Convertisseur strict : tout type inattendu leve (fail-loud)."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
    raise TypeError(f"objet non serialisable : {type(obj).__name__}")


def _sanitize_json(obj: Any) -> Any:
    """Float non fini -> None AVANT dumps (allow_nan=False leverait)."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not math.isfinite(obj):
        return None
    return obj


_COVERAGE_KEYS: Final[tuple[str, ...]] = (
    "ok_signal", "ok_no_signal", "ok_not_emitted", "invalid_contract",
    "no_data", "failed", "aborted", "timed_out",
)


def serialize_pipeline(payloads: Sequence[Mapping[str, Any]],
                          scan_time: datetime, errors: Sequence[str],
                          coverage_counts: Mapping[str, int],
                          precision: Optional[PrecisionSnapshot] = None,
                          env: Optional[str] = None) -> bytes:
    """Document JSON du pipeline. Fail-closed par signal (rejete + trace),
    fail-loud sur les invariants du document (RuntimeError)."""
    valid: list[Mapping[str, Any]] = []
    invalid: list[str] = []
    for p in payloads:
        reason = _validate_signal(
            p, None if precision is None else precision.values,
            scan_time.isoformat())
        if reason is None:
            valid.append(p)
        else:
            sid = p.get("signal_id", "<sans-id>")
            invalid.append(f"{sid}: {reason}")
            _log(logging.ERROR, "signal_rejete_contrat", signal_id=sid,
                 raison=reason)

    ids = [p["signal_id"] for p in valid]
    if len(ids) != len(set(ids)):
        raise RuntimeError("invariant viole : signal_id duplique")

    cov: dict[str, Any] = {
        "pairs_requested": len(INSTRUMENTS) * len(TIMEFRAMES)}
    for k in _COVERAGE_KEYS:
        # AUD-02 : compteurs strictement entiers et non negatifs.
        # Avant, int(...) acceptait -1 ou des floats sans controler.
        value = coverage_counts[k]
        if not _is_int(value) or value < 0:
            raise RuntimeError(
                f"compteur de couverture invalide: {k}={value!r}")
        cov[k] = value
    cov["ok_signal"] -= len(invalid)
    cov["invalid_contract"] += len(invalid)
    total = sum(cov[k] for k in _COVERAGE_KEYS)
    if total != cov["pairs_requested"]:
        raise RuntimeError(
            f"invariant de couverture viole : {total} != "
            f"{cov['pairs_requested']} "
            f"({ {k: cov[k] for k in _COVERAGE_KEYS} })")
    if cov["ok_signal"] != len(valid):
        raise RuntimeError(
            f"invariant viole : ok_signal={cov['ok_signal']} != {len(valid)}")
    cov["pairs_failed"] = len(errors)
    cov["pairs_timed_out"] = cov["timed_out"]
    # AUD-02 : pairs_failed doit valoir EXACTEMENT failed. Sans ce
    # croisement, un doc avec failed=1 et errors=[] (pairs_failed=0)
    # etait emis silencieusement, mentant sur la sante du scan.
    if cov["pairs_failed"] != cov["failed"]:
        raise RuntimeError(
            f"invariant viole : pairs_failed={cov['pairs_failed']} != "
            f"failed={cov['failed']}")
    cov["failures"] = list(errors[:50])

    doc = {
        "meta": {
            "schema_version": SCHEMA_VERSION,
            "scanner_version": SCANNER_VERSION,
            "rule_version": RULE_VERSION,
            "environment": env,
            "precision": (None if precision is None else {
                "source": precision.source,
                "drift": list(precision.drift),
                "error": precision.error}),
            "generated_at": scan_time.isoformat(),
            "signal_count": len(valid),
            "status_counts": {
                st_: sum(1 for p in valid if p["status"] == st_)
                for st_ in EMITTED_STATUSES
            },
            "coverage": cov,
            "invalid_signals": invalid[:50],
        },
        "signals": sorted(valid, key=lambda p: p["signal_id"]),
    }
    return json.dumps(_sanitize_json(doc), ensure_ascii=False, indent=2,
                      default=_json_default, allow_nan=False).encode("utf-8")


# PDF : largeur utile 801,89 pt (A4 paysage 842 - 2 x 20 de marge), police
# 6.5 pt, toutes les cellules en Paragraph. 5.31 : largeurs calculees par
# _pdf_col_widths (les largeurs fixes de la 5.30 coupaient des mots).
_PDF_USABLE_WIDTH: Final[float] = A4[1] - 40
_PDF_CELL_PAD: Final[float] = 3.0
_PDF_FONT_SIZE: Final[float] = 6.5


def _pdf_col_widths(cols: Sequence[str], df: pd.DataFrame) -> list[float]:
    """5.31 : largeur minimale par colonne = plus long mot insecable (en-tete
    en gras, cellules en police normale) + marges ; l'excedent est reparti
    proportionnellement. Si la somme depasse la largeur utile (cas
    improbable), mise a l'echelle proportionnelle (repli de la 5.30)."""
    need: list[float] = []
    for c in cols:
        words = [w for w in str(c).split() if w] or [""]
        w_head = max(stringWidth(w, "Helvetica-Bold", _PDF_FONT_SIZE)
                     for w in words)
        w_cells = 0.0
        for v in df[c].astype(str):
            toks = [w for w in v.split() if w] or [""]
            w_cells = max(w_cells, max(stringWidth(w, "Helvetica",
                                                   _PDF_FONT_SIZE)
                                       for w in toks))
        need.append(max(w_head, w_cells) + 2 * _PDF_CELL_PAD + 1.0)
    total = sum(need)
    if total <= 0:
        return [_PDF_USABLE_WIDTH / max(len(cols), 1)] * len(cols)
    return [w * _PDF_USABLE_WIDTH / total for w in need]


def create_pdf(df_export: pd.DataFrame, scan_time: datetime) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), leftMargin=20,
                            rightMargin=20, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    cell = ParagraphStyle("cell", fontName="Helvetica", fontSize=6.5,
                          leading=8, alignment=1)
    head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold",
                          textColor=colors.white)
    cols = [c for c in DISPLAY_COLS if c in df_export.columns]
    widths = _pdf_col_widths(cols, df_export)
    data: list[list[Any]] = [[Paragraph(_xml_escape(c), head) for c in cols]]
    for row in df_export[cols].itertuples(index=False):
        data.append([Paragraph(_xml_escape(str(v)), cell) for v in row])
    if len(data) == 1:
        data.append([Paragraph("(aucun signal)", cell)]
                    + [Paragraph("", cell)] * (len(cols) - 1))
    table = Table(data, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e40af")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.beige]),
        ("LEFTPADDING", (0, 0), (-1, -1), _PDF_CELL_PAD),
        ("RIGHTPADDING", (0, 0), (-1, -1), _PDF_CELL_PAD),
    ]))
    doc.build([
        Paragraph(f"Rapport des Signaux CHoCH v{SCANNER_VERSION} "
                  f"({RULE_VERSION})", styles["Title"]),
        Paragraph(f"Généré le {scan_time.strftime('%d/%m/%Y à %H:%M')} UTC",
                  styles["Normal"]),
        Spacer(1, 20),
        table,
    ])
    return buffer.getvalue()


def _build_png_figure(page: pd.DataFrame) -> Figure:
    """5.31 : une page du PNG. Largeurs de colonnes proportionnelles au
    plus long texte (en-tete ou cellule) ; la largeur de la figure suit le
    nombre total de caracteres, pour qu'aucun texte ne deborde."""
    chars = [max([len(str(c))] + [len(str(v)) for v in page[c]]) + 2
             for c in page.columns]
    total = float(sum(chars))
    fig = Figure(figsize=(max(8.0, total * 0.095),
                          min(max(1.5, (len(page) + 1) * 0.32), 30)))
    fig.subplots_adjust(0, 0, 1, 1)
    ax = fig.add_subplot(111)
    ax.axis("off")
    tbl = ax.table(cellText=page.values, colLabels=page.columns,
                   cellLoc="center", loc="center",
                   colWidths=[c / total for c in chars])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.0, 1.8)
    return fig


def generate_png(data: pd.DataFrame) -> bytes:
    """PNG pagine (PNG_ROWS_PER_PAGE lignes/page), pages empilees."""
    cols = [c for c in DISPLAY_COLS if c in data.columns]
    disp = data[cols]
    if disp.empty:
        disp = pd.DataFrame([["(aucun signal)"] + [""] * (len(cols) - 1)],
                            columns=cols)
    images: list[bytes] = []
    for start in range(0, len(disp), PNG_ROWS_PER_PAGE):
        page = disp.iloc[start:start + PNG_ROWS_PER_PAGE]
        fig = _build_png_figure(page)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
        images.append(buf.getvalue())
    if len(images) == 1:
        return images[0]
    from PIL import Image  # dependance epinglee dans requirements.txt
    pages = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
    canvas = Image.new("RGB", (max(p.width for p in pages),
                               sum(p.height for p in pages)), "white")
    y = 0
    for p in pages:
        canvas.paste(p, (0, y))
        y += p.height
    out = io.BytesIO()
    canvas.save(out, format="png")
    return out.getvalue()


# =====================================================================
# SECTION 8 — COUCHE UI
# =====================================================================

@dataclass
class StoredScan:
    """Tout ce que l'UI affiche vient d'ici ; construit UNE fois par scan."""
    scan_time: datetime
    df: pd.DataFrame
    json_bytes: Optional[bytes]
    doc: Optional[dict[str, Any]]
    json_error: Optional[str]
    errors: list[str]
    timed_out: int
    auth_aborted: bool
    exports: dict[str, bytes] = field(default_factory=dict)
    # 5.29 (lot A) : donnees d'alerte et de contexte d'affichage.
    coverage: dict[str, int] = field(default_factory=dict)
    stale_feed: list[str] = field(default_factory=list)
    env: str = ""
    # 5.30 (lot B2) : metadonnees d'affichage (jamais dans le JSON/export).
    recassure: dict[str, bool] = field(default_factory=dict)
    ref_age_hours: dict[str, float] = field(default_factory=dict)
    # 5.30 : source de la precision d'affichage (api | pinned:... | none).
    precision_source: str = ""
    precision_error: str = ""


def _build_stored_scan(result: ScanResult) -> StoredScan:
    if result.rows:
        df = (pd.DataFrame(result.rows)
              .sort_values(["_status_rank", "_time_sort", "Instrument",
                            "Timeframe"],
                           ascending=[True, False, True, True],
                           kind="mergesort")
              .loc[:, list(DISPLAY_COLS)]
              .reset_index(drop=True))
    else:
        df = pd.DataFrame(columns=list(DISPLAY_COLS))
    json_bytes: Optional[bytes] = None
    doc: Optional[dict[str, Any]] = None
    json_error: Optional[str] = None
    try:
        json_bytes = serialize_pipeline(result.payloads, result.scan_time,
                                        result.errors,
                                        result.coverage_counts,
                                        result.precision, result.env)
        doc = json.loads(json_bytes)
    except (RuntimeError, TypeError, ValueError) as exc:
        json_error = str(exc)
        _log(logging.ERROR, "pipeline_json_failed", err=json_error)
    # E1 : invariant UI == JSON. Les EXPORTS (CSV/PDF/PNG) doivent
    # contenir EXACTEMENT les signaux valides du pipeline JSON. Avant,
    # df_export filtrait seulement sur Statut : un signal rejete par le
    # contrat (Invalidated) y restait, brisant l'invariant.
    # AUD-03 : on filtre en LISTE BLANCHE (valid_ids + Stale), pas en
    # liste noire sur invalid_signals, car cette derniere est tronquee
    # a 50 en serialize_pipeline -> au-dela, des rejets restaient affiches.
    # Les Stale restent affiches (visibles, non emis) : comportement
    # documente l.1640-1643 preserve.
    if doc is not None and not df.empty:
        valid_ids = {s["signal_id"] for s in doc["signals"]}
        n_before = len(df)
        df = df[
            df["signal_id"].isin(valid_ids) | (df["Statut"] == "Stale")
            ].reset_index(drop=True)
        n_dropped = n_before - len(df)
        if n_dropped:
            _log(logging.WARNING, "ui_json_desync",
                 dropped=n_dropped,
                 raison="signaux rejetes par le contrat retires du tableau")
    elif doc is None:
        # Invariant UI==JSON : sans document contractuel, rien ne garantit
        # que les rows sont valides. _render_results exporte deja un contenu
        # vide (df_export = df_all.iloc[0:0]) ; on aligne le tableau UI pour
        # ne pas afficher des lignes non validees (defaut 6.2.12).
        df = df.iloc[0:0].reset_index(drop=True)
    return StoredScan(
        scan_time=result.scan_time, df=df, json_bytes=json_bytes, doc=doc,
        json_error=json_error, errors=list(result.errors),
        timed_out=result.coverage_counts["timed_out"],
        auth_aborted=result.auth_aborted,
        coverage=dict(result.coverage_counts),
        stale_feed=list(result.stale_feed), env=result.env,
        recassure=dict(result.recassure),
        ref_age_hours=dict(result.ref_age_hours),
        precision_source=(result.precision.source
                          if result.precision is not None else ""),
        precision_error=((result.precision.error or "")
                         if result.precision is not None else ""),
    )


def _style_bb(val: object) -> str:
    s = str(val)
    if "Squeeze" in s:
        return "color:#ff9800;font-weight:bold"
    if "Expansion" in s:
        return "color:#ab47bc;font-weight:bold"
    return "color:#90a4ae"


def _style_distance(val: object) -> str:
    try:
        v = float(str(val).replace("%", ""))
    except ValueError:
        return "color:#90a4ae"
    if v <= 0.15:
        return "color:#00c853;font-weight:bold"
    if v <= 0.40:
        return "color:#ff9800;font-weight:bold"
    return "color:#ff5252;font-weight:bold"


_STATUS_STYLE: Final[Mapping[str, str]] = {
    "Fresh": "color:#00c853;font-weight:bold",
    "Aged": "color:#ff9800;font-weight:bold",
    "Stale": "color:#ff5252;font-weight:bold",
    "Invalidated": "color:#9e9e9e;text-decoration:line-through",
}


def _format_ref_age(hours: Optional[float]) -> str:
    """D10 : age lisible du prix de reference (derniere cloture du TF)."""
    if hours is None or not math.isfinite(hours):
        return "N/A"
    if hours < 1.0:
        return f"{hours * 60.0:.0f} min"
    return f"{hours:.1f} h"


def _render_dataframe(df_all: pd.DataFrame,
                      recassure: Optional[dict[str, bool]] = None,
                      ref_age_hours: Optional[dict[str, float]] = None) -> None:
    # F4 : signal_id reste dans df_all (filtrage UI == JSON, exports) mais
    # n'est pas affiche dans le tableau Streamlit.
    # D2/D10 : colonnes ajoutees UNIQUEMENT a la vue Streamlit, apres calcul
    # des metadonnees ; df_all, les exports et le JSON restent inchanges.
    df_view = df_all.copy()
    if "signal_id" in df_view.columns:
        if recassure is not None:
            df_view["Re-cassure"] = df_view["signal_id"].map(
                lambda sid: "re-cassure" if recassure.get(sid) else "")
        if ref_age_hours is not None:
            df_view["Âge prix réf."] = df_view["signal_id"].map(
                lambda sid: _format_ref_age(ref_age_hours.get(sid)))
    df_view = df_view.drop(columns=["signal_id"], errors="ignore")
    cols = list(df_view.columns)
    if "Re-cassure" in cols:
        cols.remove("Re-cassure")
        pos = cols.index("Statut") + 1 if "Statut" in cols else len(cols)
        cols.insert(pos, "Re-cassure")
    if "Âge prix réf." in cols:
        cols.remove("Âge prix réf.")
        pos = (cols.index("Distance actuelle %") + 1
               if "Distance actuelle %" in cols else len(cols))
        cols.insert(pos, "Âge prix réf.")
    df_view = df_view[cols]
    styled = (
        df_view.style
        .map(lambda x: "color:#e879f9;font-weight:bold" if x == "CHoCH"
             else "color:#94a3b8", subset=["Type"])
        .map(lambda x: "color:#00c853;font-weight:bold" if x == "Achat"
             else "color:#ff5252;font-weight:bold", subset=["Ordre"])
        .map(lambda x: "color:#00c853" if str(x).startswith("Bull")
             else "color:#ff5252", subset=["Signal"])
        .map(lambda x: "color:#00c853;font-weight:bold" if x == "Fort"
             else "color:#ff9800", subset=["Force"])
        .map(_style_bb, subset=["BB_Width"])
        .map(_style_distance, subset=["Distance%"])
        .map(lambda x: _STATUS_STYLE.get(str(x), ""), subset=["Statut"])
    )
    if "Re-cassure" in df_view.columns:
        styled = styled.map(
            lambda x: "color:#ff9800;font-weight:bold"
            if x == "re-cassure" else "", subset=["Re-cassure"])
    st.dataframe(styled, hide_index=True, width="stretch")


def _render_downloads(scan: StoredScan, df_export: pd.DataFrame) -> None:
    ts = scan.scan_time.strftime("%Y%m%d_%H%M%S")
    failed: dict[str, str] = {}

    def _ensure(key: str, build: Callable[[], bytes]) -> None:
        # N-1 : un export en panne ne doit pas faire perdre le tableau.
        if key in scan.exports:
            return
        try:
            scan.exports[key] = build()
        except Exception as exc:  # noqa: BLE001 — frontiere d'export
            _log(logging.ERROR, "export_failed", kind=key, err=repr(exc))
            failed[key] = type(exc).__name__

    # to_csv() sans chemin renvoie une chaine : on encode en utf-8-sig
    # pour que la BOM soit presente (Excel, accents).
    _ensure("csv", lambda: df_export.to_csv(index=False).encode("utf-8-sig"))
    _ensure("png", lambda: generate_png(df_export))
    _ensure("pdf", lambda: create_pdf(df_export, scan.scan_time))
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if "csv" in scan.exports:
            st.download_button("CSV", scan.exports["csv"], f"choch_{ts}.csv",
                               "text/csv", key=f"dl_csv_{ts}")
        else:
            st.error(f"Export CSV indisponible ({failed.get('csv', '?')})")
    with c2:
        if "png" in scan.exports:
            st.download_button("PNG", scan.exports["png"],
                               f"choch_{ts}.png", "image/png",
                               key=f"dl_png_{ts}")
        else:
            st.error(f"Export PNG indisponible ({failed.get('png', '?')})")
    with c3:
        if "pdf" in scan.exports:
            st.download_button("PDF", scan.exports["pdf"],
                               f"choch_signaux_{ts}.pdf", "application/pdf",
                               key=f"dl_pdf_{ts}")
        else:
            st.error(f"Export PDF indisponible ({failed.get('pdf', '?')})")
    with c4:
        if scan.json_bytes is not None:
            st.download_button("JSON", scan.json_bytes,
                               f"choch_pipeline_{ts}.json",
                               "application/json", key=f"dl_json_{ts}")
        else:
            st.error(f"JSON non généré (invariant violé) : {scan.json_error}")


def _scan_alerts(scan: StoredScan) -> list[tuple[str, str]]:
    """C-01 / C-02 : (niveau, message), niveau 'error' ou 'warning'.
    ALERTES seulement : aucun signal n'est filtre ni modifie."""
    total = len(INSTRUMENTS) * len(TIMEFRAMES)
    alerts: list[tuple[str, str]] = []
    cov = scan.coverage
    gap_keys = ("no_data", "failed", "aborted", "timed_out")
    gaps = sum(cov.get(k, 0) for k in gap_keys)
    if gaps:
        level = "error" if gaps / total > COVERAGE_ALERT_RED_RATIO \
            else "warning"
        detail = ", ".join(f"{k} {cov.get(k, 0)}" for k in gap_keys)
        alerts.append((level,
                       f"Couverture incomplète : {gaps}/{total} unités non "
                       f"analysées ({detail}). Pour ces unités, l'absence "
                       "de signal n'est pas fiable."))
    n_stale = len(scan.stale_feed)
    if n_stale:
        level = "error" if n_stale / total > COVERAGE_ALERT_RED_RATIO \
            else "warning"
        ex = ", ".join(scan.stale_feed[:5]) + ("…" if n_stale > 5 else "")
        lim = ", ".join(f"{tf} {h} h" for tf, h in FEED_MAX_AGE_HOURS.items())
        alerts.append((level,
                       f"Flux possiblement figé : {n_stale}/{total} unité(s) "
                       "dont la dernière bougie complète dépasse l'âge "
                       f"toléré ({lim}) : {ex}. Les signaux affichés "
                       "peuvent être périmés."))
    return alerts


def _render_results(scan: StoredScan) -> None:
    env_txt = "LIVE" if scan.env == "live" else (scan.env or "inconnu")
    st.caption(f"Scan du {scan.scan_time.strftime('%Y-%m-%d %H:%M')} UTC — "
               f"environnement OANDA : {env_txt}")
    if scan.precision_source.startswith("pinned"):
        # O3 : repli silencieux jusqu'ici. Information seulement.
        st.warning("Précisions d'affichage : table figée "
                   f"({scan.precision_source}) car l'API des instruments est "
                   f"indisponible ({scan.precision_error or 'erreur inconnue'}). "
                   "Aucun signal n'est filtré.")
    alerts = _scan_alerts(scan)
    if scan.auth_aborted:
        st.error("Scan interrompu — trop d'erreurs d'authentification "
                 "OANDA. Vérifiez le token.")
    if scan.timed_out:
        st.warning(f"Timeout global — {scan.timed_out} requête(s) "
                   "non terminée(s), résultats partiels.")
    if scan.errors:
        st.warning(f"{len(scan.errors)} erreur(s) : "
                   f"{'; '.join(scan.errors[:5])}")
    for level, message in alerts:
        (st.error if level == "error" else st.warning)(message)
    df_all = scan.df
    # E1 : les exports ne contiennent que les signaux VALIDES du pipeline
    # JSON. AUD-03/m3 : si le JSON a echoue (doc is None), on n'exporte
    # RIEN (echec ferme) : exporter un CSV non valide brisait l'invariant
    # UI == JSON et livrait des donnees non contractuelles.
    if scan.doc is not None:
        valid_ids = {s["signal_id"] for s in scan.doc["signals"]}
        df_export = df_all[df_all["signal_id"].isin(valid_ids)]
    else:
        df_export = df_all.iloc[0:0]   # vide : pas d'export non valide
    _render_downloads(scan, df_export)

    if scan.doc is not None:
        meta = scan.doc["meta"]
        cov = meta["coverage"]
        sc = meta["status_counts"]
        n_invalid = len(meta["invalid_signals"])
        st.caption(
            f"Pipeline JSON : {meta['signal_count']} signal(s) "
            f"(Fresh {sc['Fresh']}, Aged {sc['Aged']}, "
            f"Invalidated {sc['Invalidated']})"
            + (f", {n_invalid} rejeté(s) par le contrat" if n_invalid else "")
            + f" | schema {meta['schema_version']} | rule "
            f"{meta['rule_version']} | couverture {cov['pairs_requested']} = "
            f"{cov['ok_signal']} signal + {cov['ok_no_signal']} sans signal"
            f" + {cov['ok_not_emitted']} Stale + "
            f"{cov['invalid_contract']} rejetés + {cov['no_data']} no_data"
            f" + {cov['failed']} failed + {cov['aborted']} aborted + "
            f"{cov['timed_out']} timed_out"
        )

    if df_all.empty:
        if scan.json_error:
            # B4 (v5.28) : le tableau est vide parce que le pipeline JSON a
            # echoue (B2 a vide df pour preserver l'invariant UI==JSON). Ce
            # ne sont PAS des signaux absents : ils n'ont pas ete valides.
            st.info("Tableau suspendu — le pipeline JSON n'a pas pu être "
                    f"validé ({scan.json_error}). Les signaux non validés "
                    "ne sont ni affichés ni exportés.")
        elif alerts:
            # C-01 : pas de « aucun signal » rassurant sur une couverture
            # incomplete ou un flux douteux.
            st.warning("Aucun signal affiché, mais ce n'est PAS une absence "
                       "de signal confirmée : voir les alertes ci-dessus.")
        else:
            st.info(f"Aucun signal CHoCH/BOS qualifié (Score ≥ {MIN_SCORE}).")
        return
    n_stale = int((df_all["Statut"] == "Stale").sum())
    if n_stale:
        st.info(f"{n_stale} signal(s) Stale visible(s) dans le tableau — "
                "exclus des exports et du pipeline JSON.")
    with st.expander("Définitions des colonnes"):
        st.caption(
            "**Force** : ratio corps/range de la bougie de signal (≥ 0,60 = "
            "Fort) — conviction de la bougie, pas la robustesse de la "
            "cassure. **Volatilité** : régime d'ATR (ATR / médiane des True "
            "Range des 100 dernières barres de la même paire et timeframe). "
            "**BB_Width** : largeur des bandes de Bollinger en % vs sa "
            "moyenne mobile 20 (Squeeze ≤ -25 %, Expansion ≥ +25 %). "
            "**Score** : barème de confluence (base + type + session + "
            "proximité ≤ 1 ATR + sweep, ce dernier bonus étant réservé aux "
            "CHoCH). **Statut** : Fresh/Aged/Stale selon l'âge en bougies "
            "complètes ; un signal expiré (Stale) n'est jamais émis, même "
            "invalidé (priorité Stale > Invalidated, R11-2) ; Invalidated sur "
            "clôture au-delà du niveau ± 0,25 ATR. "
            "**Re-cassure** : le niveau a déjà été franchi en clôture dans le "
            "même sens depuis son pivot (C-09) ; c'est une information, aucun "
            "signal n'est filtré. **Âge prix réf.** : ancienneté, à l'heure du "
            "scan, de la dernière clôture du timeframe utilisée comme prix de "
            "référence ; ce n'est pas un prix temps réel."
        )
    _render_dataframe(df_all, scan.recassure, scan.ref_age_hours)
    if scan.doc is not None and scan.doc["signals"]:
        with st.expander("Aperçu JSON Pipeline (premier signal)"):
            st.json(scan.doc["signals"][0])


def _init_session_state() -> None:
    for k, v in {"cache_bust": 0, "scan": None}.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _trigger_scan() -> None:
    # C-04 : un nouveau scan retire l'ancien resultat ; en cas d'echec, aucun
    # tableau perime ne reste affiche sous le message d'erreur.
    st.session_state.scan = None
    try:
        creds = resolve_credentials()
    except ConfigError as exc:
        st.error(str(exc))
        return
    pb = st.progress(0.0, text="Initialisation du scan…")
    info = st.empty()
    t0 = time.monotonic()
    total = len(INSTRUMENTS) * len(TIMEFRAMES)
    done = 0

    def _tick(inst: str, tf: str) -> None:
        nonlocal done
        done += 1
        elapsed = time.monotonic() - t0
        eta = elapsed / done * (total - done)
        pb.progress(done / total,
                    text=f"[{done}/{total}] {inst.replace('_', '/')} "
                         f"({tf}) — ETA {int(eta)}s")
        info.caption(f"Workers: {SCAN_MAX_WORKERS} | Timeout: "
                     f"{SCAN_GLOBAL_TIMEOUT}s | Écoulé: {elapsed:.1f}s")

    try:
        result = run_scan(creds, st.session_state.cache_bust,
                          progress_callback=_tick)
    except Exception as exc:  # noqa: BLE001 — barriere finale
        _log(logging.ERROR, "scan_fatal", err=repr(exc))
        st.error(f"Erreur critique du scan : {exc}")
        return
    finally:
        pb.empty()
        info.empty()
    st.session_state.scan = _build_stored_scan(result)


# =====================================================================
# SECTION 9 — POINT D'ENTREE STREAMLIT
# =====================================================================

def main() -> None:
    """Point d'entree Streamlit (5.25 H2)."""
    st.set_page_config(page_title=f"CHoCH Scanner v{SCANNER_VERSION}",
                       layout="wide")
    st.title(f"Scanner Change of Character (CHoCH) — v{SCANNER_VERSION} "
             f"({RULE_VERSION})")
    _init_session_state()

    col_a, col_b = st.columns([3, 1])
    with col_a:
        scan_clicked = st.button("Lancer le Scan", type="primary",
                                 width="stretch", key="btn_scan")
    with col_b:
        force_refresh = st.button("Force refresh (bust cache)", width="stretch",
                                  key="btn_force_refresh")

    if force_refresh:
        # Nouvelle cle de cache pour CETTE session ; n'efface pas le cache des
        # autres sessions (pas de get_candles_cached.clear() global).
        st.session_state.cache_bust += 1
        st.toast("Le prochain scan rechargera les bougies depuis OANDA.")

    if scan_clicked:
        _trigger_scan()

    if st.session_state.scan is not None:
        _render_results(st.session_state.scan)


if __name__ == "__main__":
    main()
