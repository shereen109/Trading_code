"""
╔══════════════════════════════════════════════════════════════════════════╗
║              FOREX TRADING SIGNAL API  —  COMPLETE SINGLE FILE           ║
║  Pairs  : AUDUSD · EURUSD · USDJPY  . gpbusd . usdchf . usdcad                                  
║  Schools: classic (patterns) · technical  · smc · ict  . harmonic        ║
║  Langs  : ar · en · fr · de · tr                                         ║
║  Port   : 8002                                                           ║
╠══════════════════════════════════════════════════════════════════════════╣
║  LOCAL  : uvicorn forex:app --host 0.0.0.0 --port 8002                   ║
║  SERVER : same command — paths auto-switch to ./models/...               ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

# ═══════════════════════════════════════════════════════════════
# IMPORTS
# ═══════════════════════════════════════════════════════════════
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional

import uvicorn
import joblib
import os
import sys
import logging
import warnings
import requests

import pandas as pd
import numpy as np
from datetime import datetime

warnings.filterwarnings("ignore")
np.random.seed(42)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


try:
    import xgboost  # noqa: F401
except ImportError:
    logging.warning("⚠️ حزمة xgboost غير مثبتة — تحميل موديلات .pkl هيفشل. "
                     "ثبّتها بـ: pip install xgboost")

# ═══════════════════════════════════════════════════════════════
#   CUSTOM MODEL CLASSES  (مطلوبة قبل joblib.load)
#   joblib لما يحمّل ملف .pkl محتاج يلاقي الكلاسات المخصصة
#   معرّفة في نفس بيئة Python — لو مش موجودة يطلع:
#   "Can't get attribute 'EnsembleModel' on <module '__main__'>"
# ═══════════════════════════════════════════════════════════════
import sys as _sys

try:
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.preprocessing import RobustScaler
    import numpy as _np_em

    # ── EnsembleModel ────────────────────────────────────────
    # الكلاس الأصلي اللي اتعرّف في نوتبوك التدريب AUD_classic
    # بيجمع عدة موديلات (XGBoost + LightGBM + RandomForest ...)
    # ويعمل Weighted Voting على الـ predict_proba
    class EnsembleModel(BaseEstimator, ClassifierMixin):
        """
        Exact replica of EnsembleModel from training notebooks.
        Handles ANY attribute layout found in saved .pkl files.
        __init__ takes NO arguments — attributes set dynamically by old training code.
        """

        # ── init بدون arguments — ───────
        def __init__(self):
            pass

        # ── _get_models: يستخرج الموديلات من أي layout ────────
        # From log: attrs = ['xgb', 'rf', 'xgb_w', 'rf_w']
        def _get_models(self):
            pairs = []
            # ★ EXACT layout from pkl log: xgb/rf + xgb_w/rf_w
            if hasattr(self, "xgb") and hasattr(self, "rf"):
                xgb_w = getattr(self, "xgb_w", 0.65)
                rf_w  = getattr(self, "rf_w",  0.35)
                pairs = [(self.xgb, xgb_w), (self.rf, rf_w)]
                return pairs
            # Layout 2: self.models + self.weights
            if hasattr(self, "models") and self.models:
                weights = getattr(self, "weights", None) or [1.0]*len(self.models)
                return list(zip(self.models, weights))
            # Layout 3: self.estimators_
            if hasattr(self, "estimators_") and self.estimators_:
                weights = getattr(self, "weights", None) or [1.0]*len(self.estimators_)
                return list(zip(self.estimators_, weights))
            # Layout 4: named sub-models (any attr with predict_proba)
            named = [(a, getattr(self,a)) for a in vars(self)
                     if not a.endswith("_w") and not a.startswith("_")
                     and hasattr(getattr(self,a,None), "predict_proba")]
            if named:
                total = sum(getattr(self, f"{a}_w", 1.0) for a,_ in named) or 1.0
                return [(m, getattr(self, f"{a}_w", 1.0)/total) for a,m in named]
            return pairs

        # ── predict_proba ─────────────────────────────────────
        def predict_proba(self, X):
            pairs = self._get_models()

            # لو مفيش موديلات — fallback على أي attribute اسمه يشبه model
            if not pairs:
                for attr in dir(self):
                    if attr.startswith("_"):
                        continue
                    val = getattr(self, attr, None)
                    if val is not None and hasattr(val, "predict_proba"):
                        return val.predict_proba(X)
                # آخر حل — return 0.5
                n = X.shape[0] if hasattr(X, "shape") else len(X)
                return _np_em.full((n, 2), 0.5)

            total_w = sum(w for _, w in pairs) or 1.0
            proba   = None
            for mdl, w in pairs:
                p = mdl.predict_proba(X)
                if p.shape[1] != 2:
                    tmp = _np_em.zeros((p.shape[0], 2))
                    tmp[:, 1] = p[:, -1]
                    tmp[:, 0] = 1.0 - tmp[:, 1]
                    p = tmp
                proba = p * (w / total_w) if proba is None else proba + p * (w / total_w)
            return proba

        # ── predict ───────────────────────────────────────────
        def predict(self, X):
            return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

        # ── classes_ ──────────────────────────────────────────
        @property
        def classes_(self):
            return _np_em.array([0, 1])

        # ── __repr__ ──────────────────────────────────────────
        def __repr__(self):
            pairs = self._get_models()
            return f"EnsembleModel(n_models={len(pairs)})"

        # ── __getstate__ / __setstate__ ── pickle compatibility
        def __getstate__(self):
            return self.__dict__

        def __setstate__(self, state):
            self.__dict__.update(state)

    # ── Aliases ──────────────────────────────────────────────
    class StackingModel(EnsembleModel):
        pass

    class WeightedEnsemble(EnsembleModel):
        pass

    class VotingEnsemble(EnsembleModel):
        pass

    class BlendingModel(EnsembleModel):
        pass

    # ── تسجيل الكلاسات في __main__ حتى يلاقيها joblib ───────
    import __main__ as _main_module
    for _cls in [EnsembleModel, StackingModel, WeightedEnsemble, VotingEnsemble]:
        if not hasattr(_main_module, _cls.__name__):
            setattr(_main_module, _cls.__name__, _cls)

    # كمان نسجّلها في الـ module الحالي
    _current_module = _sys.modules[__name__]
    for _cls in [EnsembleModel, StackingModel, WeightedEnsemble, VotingEnsemble]:
        if not hasattr(_current_module, _cls.__name__):
            setattr(_current_module, _cls.__name__, _cls)

except ImportError as _e:
    # لو sklearn مش موجودة نكمل بدون EnsembleModel
    import logging as _log
    _log.warning(f"sklearn not found — EnsembleModel not registered: {_e}")


# ═══════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("forex_api.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
# ①  TRANSLATIONS
# ═══════════════════════════════════════════════════════════════
TRANSLATIONS: Dict[str, dict] = {
    "ar": {
        "buy": "شراء 📈", "sell": "بيع 📉", "hold": "انتظار ⏳",
        "sl": "وقف الخسارة", "tp": "الهدف", "entry": "نقطة الدخول",
        "error": "خطأ", "classic": "المدرسة الكلاسيكية",
        "technical": "المدرسة التقنية والرقمية",
        "smc": "مدرسة السيولة الذكية (SMC)", "ict": "مدرسة ICT (Inner Circle Trader)",
        "harmonic": "مدرسة الأنماط التوافقية (Harmonic)",
        "harmonic_gartley": "نمط جارتلي", "harmonic_butterfly": "نمط الفراشة",
        "harmonic_bat": "نمط الوطواط", "harmonic_crab": "نمط السلطعون",
        "harmonic_shark": "نمط القرش", "harmonic_cypher": "نمط سايفر",
        "harmonic_in_prz": "السعر داخل منطقة الانعكاس (PRZ) ✅",
        "harmonic_no_pattern": "لا يوجد نمط توافقي مؤكد",
        "harmonic_confirm": "نمط توافقي يؤكد الاتجاه 🎯",
        "harmonic_conflict": "النمط التوافقي يعارض الاتجاه ⚠️",
        "conf_strong": "إشارة قوية جداً 🔥", "conf_medium": "إشارة متوسطة 📊",
        "conf_weak": "إشارة ضعيفة ⚠️", "conf_neutral": "لا إشارة واضحة ❌",
        "no_pattern": "لم يتم رصد نمط واضح",
        "pattern_double": "نمط القمة/القاع المزدوج", "pattern_hs": "نمط الرأس والكتفين",
        "pattern_triangle": "نمط المثلث", "pattern_flag": "نمط العلم",
        "pattern_wedge": "نمط الوتد", "pattern_cup": "نمط الكوب والمقبض",
        "pattern_harmonic": "نمط هارمونيك", "pattern_elliott": "موجة إليوت",
        "pattern_rectangle": "نمط المستطيل",
        "structure_bullish": "هيكل سوق صاعد (HH/HL)", "structure_bearish": "هيكل سوق هابط (LH/LL)",
        "bos_up": "كسر هيكل للأعلى (BOS ▲)", "bos_down": "كسر هيكل للأسفل (BOS ▼)",
        "choch_bullish": "تغيّر طابع السوق للصاعد (CHoCH ▲)",
        "choch_bearish": "تغيّر طابع السوق للهابط (CHoCH ▼)",
        "premium_zone": "منطقة تسعير مرتفعة (Premium)", "discount_zone": "منطقة تسعير منخفضة (Discount)",
        "uptrend": "اتجاه صاعد (EMA50>200)", "downtrend": "اتجاه هابط (EMA50<200)",
        "tf_label": "الفريم الزمني", "school_label": "المدرسة التحليلية",
        "current_price": "السعر الحالي", "rr": "نسبة المخاطرة/المكافأة",
        "analysis": "التحليل", "recommendation": "التوصية",
    },
    "en": {
        "buy": "Buy 📈", "sell": "Sell 📉", "hold": "Wait ⏳",
        "sl": "Stop Loss", "tp": "Take Profit", "entry": "Entry Point",
        "error": "Error", "classic": "Classic School", "technical": "Technical & Digital School",
        "smc": "Smart Money Concepts (SMC)", "ict": "ICT (Inner Circle Trader)",
        "harmonic": "Harmonic Patterns School",
        "harmonic_gartley": "Gartley Pattern", "harmonic_butterfly": "Butterfly Pattern",
        "harmonic_bat": "Bat Pattern", "harmonic_crab": "Crab Pattern",
        "harmonic_shark": "Shark Pattern", "harmonic_cypher": "Cypher Pattern",
        "harmonic_in_prz": "Price inside PRZ ✅",
        "harmonic_no_pattern": "No confirmed harmonic pattern",
        "harmonic_confirm": "Harmonic pattern confirms direction 🎯",
        "harmonic_conflict": "Harmonic pattern conflicts direction ⚠️",
        "conf_strong": "Very Strong Signal 🔥", "conf_medium": "Medium Signal 📊",
        "conf_weak": "Weak Signal ⚠️", "conf_neutral": "No Clear Signal ❌",
        "no_pattern": "No clear pattern detected",
        "pattern_double": "Double Top/Bottom", "pattern_hs": "Head & Shoulders",
        "pattern_triangle": "Triangle", "pattern_flag": "Flag",
        "pattern_wedge": "Wedge", "pattern_cup": "Cup & Handle",
        "pattern_harmonic": "Harmonic Pattern", "pattern_elliott": "Elliott Wave",
        "pattern_rectangle": "Rectangle",
        "structure_bullish": "Bullish Structure (HH/HL)", "structure_bearish": "Bearish Structure (LH/LL)",
        "bos_up": "Break of Structure Up (BOS ▲)", "bos_down": "Break of Structure Down (BOS ▼)",
        "choch_bullish": "Change of Character Up (CHoCH ▲)",
        "choch_bearish": "Change of Character Down (CHoCH ▼)",
        "premium_zone": "Premium Zone", "discount_zone": "Discount Zone",
        "uptrend": "Uptrend (EMA50>200)", "downtrend": "Downtrend (EMA50<200)",
        "tf_label": "Timeframe", "school_label": "Analysis School",
        "current_price": "Current Price", "rr": "Risk/Reward Ratio",
        "analysis": "Analysis", "recommendation": "Recommendation",
    },
    "fr": {
        "buy": "Acheter 📈", "sell": "Vendre 📉", "hold": "Attendre ⏳",
        "sl": "Stop Loss", "tp": "Objectif", "entry": "Entrée",
        "error": "Erreur", "classic": "École Classique", "technical": "École Technique & Numérique",
        "smc": "Smart Money Concepts (SMC)", "ict": "ICT (Inner Circle Trader)",
        "harmonic": "École des figures harmoniques",
        "harmonic_gartley": "Figure Gartley", "harmonic_butterfly": "Figure Papillon",
        "harmonic_bat": "Figure Chauve-souris", "harmonic_crab": "Figure Crabe",
        "harmonic_shark": "Figure Requin", "harmonic_cypher": "Figure Cypher",
        "harmonic_in_prz": "Prix dans la PRZ ✅",
        "harmonic_no_pattern": "Aucune figure harmonique",
        "harmonic_confirm": "Figure harmonique confirme 🎯",
        "harmonic_conflict": "Figure harmonique en conflit ⚠️",
        "conf_strong": "Signal très fort 🔥", "conf_medium": "Signal moyen 📊",
        "conf_weak": "Signal faible ⚠️", "conf_neutral": "Aucun signal clair ❌",
        "no_pattern": "Aucun pattern détecté",
        "pattern_double": "Double Sommet/Creux", "pattern_hs": "Tête et Épaules",
        "pattern_triangle": "Triangle", "pattern_flag": "Drapeau",
        "pattern_wedge": "Biseau", "pattern_cup": "Coupe et Anse",
        "pattern_harmonic": "Harmonique", "pattern_elliott": "Vague d'Elliott",
        "pattern_rectangle": "Rectangle",
        "structure_bullish": "Structure haussière", "structure_bearish": "Structure baissière",
        "bos_up": "Rupture haussière (BOS ▲)", "bos_down": "Rupture baissière (BOS ▼)",
        "choch_bullish": "Changement de caractère haussier (CHoCH ▲)",
        "choch_bearish": "Changement de caractère baissier (CHoCH ▼)",
        "premium_zone": "Zone Premium", "discount_zone": "Zone Discount",
        "uptrend": "Tendance haussière", "downtrend": "Tendance baissière",
        "tf_label": "Unité de temps", "school_label": "École d'analyse",
        "current_price": "Prix actuel", "rr": "Ratio Risque/Récompense",
        "analysis": "Analyse", "recommendation": "Recommandation",
    },
    "de": {
        "buy": "Kaufen 📈", "sell": "Verkaufen 📉", "hold": "Warten ⏳",
        "sl": "Stop-Loss", "tp": "Gewinnziel", "entry": "Einstieg",
        "error": "Fehler", "classic": "Klassische Schule", "technical": "Technische Schule",
        "smc": "Smart Money Concepts (SMC)", "ict": "ICT (Inner Circle Trader)",
        "harmonic": "Harmonische Muster Schule",
        "harmonic_gartley": "Gartley-Muster", "harmonic_butterfly": "Schmetterling-Muster",
        "harmonic_bat": "Fledermaus-Muster", "harmonic_crab": "Krabben-Muster",
        "harmonic_shark": "Hai-Muster", "harmonic_cypher": "Cypher-Muster",
        "harmonic_in_prz": "Preis in PRZ ✅",
        "harmonic_no_pattern": "Kein harmonisches Muster",
        "harmonic_confirm": "Harmonisches Muster bestätigt 🎯",
        "harmonic_conflict": "Harmonisches Muster im Konflikt ⚠️",
        "conf_strong": "Sehr starkes Signal 🔥", "conf_medium": "Mittleres Signal 📊",
        "conf_weak": "Schwaches Signal ⚠️", "conf_neutral": "Kein klares Signal ❌",
        "no_pattern": "Kein Muster erkannt",
        "pattern_double": "Doppeltes Top/Boden", "pattern_hs": "Kopf-Schulter",
        "pattern_triangle": "Dreieck", "pattern_flag": "Flagge",
        "pattern_wedge": "Keil", "pattern_cup": "Tasse mit Henkel",
        "pattern_harmonic": "Harmonisch", "pattern_elliott": "Elliott-Welle",
        "pattern_rectangle": "Rechteck",
        "structure_bullish": "Bullische Struktur", "structure_bearish": "Bärische Struktur",
        "bos_up": "Strukturbruch oben (BOS ▲)", "bos_down": "Strukturbruch unten (BOS ▼)",
        "choch_bullish": "Charakterwechsel aufwärts (CHoCH ▲)",
        "choch_bearish": "Charakterwechsel abwärts (CHoCH ▼)",
        "premium_zone": "Premium-Zone", "discount_zone": "Discount-Zone",
        "uptrend": "Aufwärtstrend", "downtrend": "Abwärtstrend",
        "tf_label": "Zeitrahmen", "school_label": "Analyseschule",
        "current_price": "Aktueller Preis", "rr": "Risiko/Gewinn",
        "analysis": "Analyse", "recommendation": "Empfehlung",
    },
    "tr": {
        "buy": "Al 📈", "sell": "Sat 📉", "hold": "Bekle ⏳",
        "sl": "Zarar Durdur", "tp": "Kâr Al", "entry": "Giriş",
        "error": "Hata", "classic": "Klasik Okul", "technical": "Teknik & Dijital Okul",
        "smc": "Akıllı Para Konsepti (SMC)", "ict": "ICT (Inner Circle Trader)",
        "harmonic": "Harmonik Formasyon Okulu",
        "harmonic_gartley": "Gartley Formasyonu", "harmonic_butterfly": "Kelebek Formasyonu",
        "harmonic_bat": "Yarasa Formasyonu", "harmonic_crab": "Yengeç Formasyonu",
        "harmonic_shark": "Köpekbalığı Formasyonu", "harmonic_cypher": "Cypher Formasyonu",
        "harmonic_in_prz": "Fiyat PRZ içinde ✅",
        "harmonic_no_pattern": "Onaylı harmonik formasyon yok",
        "harmonic_confirm": "Harmonik formasyon yönü onaylıyor 🎯",
        "harmonic_conflict": "Harmonik formasyon çelişkili ⚠️",
        "conf_strong": "Çok Güçlü Sinyal 🔥", "conf_medium": "Orta Sinyal 📊",
        "conf_weak": "Zayıf Sinyal ⚠️", "conf_neutral": "Net Sinyal Yok ❌",
        "no_pattern": "Formasyon tespit edilmedi",
        "pattern_double": "Çift Tepe/Dip", "pattern_hs": "Baş ve Omuzlar",
        "pattern_triangle": "Üçgen", "pattern_flag": "Bayrak",
        "pattern_wedge": "Kama", "pattern_cup": "Fincan ve Kulp",
        "pattern_harmonic": "Harmonik", "pattern_elliott": "Elliott Dalgası",
        "pattern_rectangle": "Dikdörtgen",
        "structure_bullish": "Yükseliş Yapısı", "structure_bearish": "Düşüş Yapısı",
        "bos_up": "Yapı Kırılımı Yukarı (BOS ▲)", "bos_down": "Yapı Kırılımı Aşağı (BOS ▼)",
        "choch_bullish": "Karakter Değişimi Yukarı (CHoCH ▲)",
        "choch_bearish": "Karakter Değişimi Aşağı (CHoCH ▼)",
        "premium_zone": "Premium Bölge", "discount_zone": "Discount Bölge",
        "uptrend": "Yükseliş Trendi", "downtrend": "Düşüş Trendi",
        "tf_label": "Zaman Dilimi", "school_label": "Analiz Okulu",
        "current_price": "Güncel Fiyat", "rr": "Risk/Ödül Oranı",
        "analysis": "Analiz", "recommendation": "Öneri",
    },
}

VALID_LANGS = list(TRANSLATIONS.keys())

def get_t(lang: str) -> dict:
    return TRANSLATIONS.get(lang, TRANSLATIONS["ar"])


# ═══════════════════════════════════════════════════════════════
# ②  PATHS — LOCAL + SERVER AUTO-DETECT
# ═══════════════════════════════════════════════════════════════
_BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
_IS_WINDOWS  = sys.platform.startswith("win")

# مسارات المحلي (Windows)
_LOCAL_CLASSIC_ROOT   = r"C:\Users\Hp\Documents\Trading\forex\models\classic"
_LOCAL_TECHNICAL_ROOT = r"C:\Users\Hp\Documents\Trading\forex\models\technical"
_LOCAL_SMC_ROOT       = r"C:\Users\Hp\Documents\Trading\forex\models\smc"
_LOCAL_ICT_ROOT       = r"C:\Users\Hp\Documents\Trading\forex\models\ict"

# مسارات السيرفر (Linux) — بجانب الملف مباشرة
_SERVER_CLASSIC_ROOT   = os.path.join(_BASE_DIR, "models", "classic")
_SERVER_TECHNICAL_ROOT = os.path.join(_BASE_DIR, "models", "technical")
_SERVER_SMC_ROOT       = os.path.join(_BASE_DIR, "models", "smc")
_SERVER_ICT_ROOT       = os.path.join(_BASE_DIR, "models", "ict")

def _resolve_dir(local_path: str, server_path: str) -> Optional[str]:
    """Return first existing directory, local first then server."""
    if os.path.exists(local_path):
        return local_path
    if os.path.exists(server_path):
        return server_path
    return None   # not found → warning will be logged


PAIR_CONFIG = {
    "AUDUSD": {
        "symbol":        "AUD/USD",
        "decimal_places": 5,
        "spread_bps":    3,
        "atr_sl_mult":   1.4,
        "atr_tp_mult":   2.2,
        "pip_size":      0.0001,
        "classic_version": "v2",
        "classic_local":   os.path.join(_LOCAL_CLASSIC_ROOT,   "audusd_patterns_v2"),
        "classic_server":  os.path.join(_SERVER_CLASSIC_ROOT,  "audusd_patterns_v2"),
        "tech_local":      os.path.join(_LOCAL_TECHNICAL_ROOT, "audusd_technical"),
        "tech_server":     os.path.join(_SERVER_TECHNICAL_ROOT,"audusd_technical"),
        "smc_local":       os.path.join(_LOCAL_SMC_ROOT,       "smc_audusd"),
        "smc_server":      os.path.join(_SERVER_SMC_ROOT,      "smc_audusd"),
        "ict_local":       os.path.join(_LOCAL_ICT_ROOT,       "ict_audusd"),
        "ict_server":      os.path.join(_SERVER_ICT_ROOT,      "ict_audusd"),
    },
    "EURUSD": {
        "symbol":        "EUR/USD",
        "decimal_places": 5,
        "spread_bps":    2,
        "atr_sl_mult":   1.5,
        "atr_tp_mult":   2.5,
        "pip_size":      0.0001,
        "classic_version": "v4",
        "classic_local":   os.path.join(_LOCAL_CLASSIC_ROOT,   "eurusd_patterns_v4"),
        "classic_server":  os.path.join(_SERVER_CLASSIC_ROOT,  "eurusd_patterns_v4"),
        "tech_local":      os.path.join(_LOCAL_TECHNICAL_ROOT, "eurusd_technical"),
        "tech_server":     os.path.join(_SERVER_TECHNICAL_ROOT,"eurusd_technical"),
        "smc_local":       os.path.join(_LOCAL_SMC_ROOT,       "smc_eurusd"),
        "smc_server":      os.path.join(_SERVER_SMC_ROOT,      "smc_eurusd"),
        "ict_local":       os.path.join(_LOCAL_ICT_ROOT,       "ict_eurusd"),
        "ict_server":      os.path.join(_SERVER_ICT_ROOT,      "ict_eurusd"),
    },
    "USDJPY": {
        "symbol":        "USD/JPY",
        "decimal_places": 3,
        "spread_bps":    1.8,
        "atr_sl_mult":   1.5,
        "atr_tp_mult":   2.8,
        "pip_size":      0.01,
        "classic_version": "v4",
        "classic_local":   os.path.join(_LOCAL_CLASSIC_ROOT,   "usdjpy_patterns_v4"),
        "classic_server":  os.path.join(_SERVER_CLASSIC_ROOT,  "usdjpy_patterns_v4"),
        "tech_local":      os.path.join(_LOCAL_TECHNICAL_ROOT, "usdjpy_technical"),
        "tech_server":     os.path.join(_SERVER_TECHNICAL_ROOT,"usdjpy_technical"),
        "smc_local":       os.path.join(_LOCAL_SMC_ROOT,       "smc_usdjpy"),
        "smc_server":      os.path.join(_SERVER_SMC_ROOT,      "smc_usdjpy"),
        "ict_local":       os.path.join(_LOCAL_ICT_ROOT,       "ict_usdjpy"),
        "ict_server":      os.path.join(_SERVER_ICT_ROOT,      "ict_usdjpy"),
    },
    "GBPUSD": {
        "symbol":        "GBP/USD",
        "decimal_places": 5,
        "spread_bps":    1.5,
        "atr_sl_mult":   1.7,
        "atr_tp_mult":   2.8,
        "pip_size":      0.0001,
        "classic_version": "v5",
        "classic_local":   os.path.join(_LOCAL_CLASSIC_ROOT,   "gbpusd_patterns_v5"),
        "classic_server":  os.path.join(_SERVER_CLASSIC_ROOT,  "gbpusd_patterns_v5"),
        "tech_local":      os.path.join(_LOCAL_TECHNICAL_ROOT, "gbpusd_technical"),
        "tech_server":     os.path.join(_SERVER_TECHNICAL_ROOT,"gbpusd_technical"),
        "smc_local":       os.path.join(_LOCAL_SMC_ROOT,       "smc_gbpusd"),
        "smc_server":      os.path.join(_SERVER_SMC_ROOT,      "smc_gbpusd"),
        "ict_local":       os.path.join(_LOCAL_ICT_ROOT,       "ict_gbpusd"),
        "ict_server":      os.path.join(_SERVER_ICT_ROOT,      "ict_gbpusd"),
    },
    "USDCAD": {
        "symbol":        "USD/CAD",
        "decimal_places": 5,
        "spread_bps":    1.8,
        "atr_sl_mult":   1.3,
        "atr_tp_mult":   2.2,
        "pip_size":      0.0001,
        "classic_version": "cad",
        "classic_local":   os.path.join(_LOCAL_CLASSIC_ROOT,   "classic_USDCAD"),
        "classic_server":  os.path.join(_SERVER_CLASSIC_ROOT,  "classic_USDCAD"),
        "tech_local":      os.path.join(_LOCAL_TECHNICAL_ROOT, "technical_USDCAD"),
        "tech_server":     os.path.join(_SERVER_TECHNICAL_ROOT,"technical_USDCAD"),
        "smc_local":       os.path.join(_LOCAL_SMC_ROOT,       "smc_USDCAD"),
        "smc_server":      os.path.join(_SERVER_SMC_ROOT,      "smc_USDCAD"),
        "ict_local":       os.path.join(_LOCAL_ICT_ROOT,       "ict_USDCAD"),
        "ict_server":      os.path.join(_SERVER_ICT_ROOT,      "ict_USDCAD"),
    },
    "USDCHF": {
        "symbol":        "USD/CHF",
        "decimal_places": 5,
        "spread_bps":    1.8,
        "atr_sl_mult":   1.3,
        "atr_tp_mult":   2.2,
        "pip_size":      0.0001,
        "classic_version": "v4",
        "classic_local":   os.path.join(_LOCAL_CLASSIC_ROOT,   "usdchf_patterns_v4"),
        "classic_server":  os.path.join(_SERVER_CLASSIC_ROOT,  "usdchf_patterns_v4"),
        "tech_local":      os.path.join(_LOCAL_TECHNICAL_ROOT, "usdchf_technical"),
        "tech_server":     os.path.join(_SERVER_TECHNICAL_ROOT,"usdchf_technical"),
        "smc_local":       os.path.join(_LOCAL_SMC_ROOT,       "smc_usdchf"),
        "smc_server":      os.path.join(_SERVER_SMC_ROOT,      "smc_usdchf"),
        "ict_local":       os.path.join(_LOCAL_ICT_ROOT,       "ict_usdchf_v3"),
        "ict_server":      os.path.join(_SERVER_ICT_ROOT,      "ict_usdchf_v3"),
    },
}

VALID_PAIRS      = list(PAIR_CONFIG.keys())
VALID_SCHOOLS    = ["classic", "technical", "smc", "ict", "harmonic"]
VALID_TIMEFRAMES = ["5min", "15min", "45min", "1h", "2h", "4h", "1d", "1W"]

TF_TO_TWELVE = {
    "5min": "5min", "15min": "15min", "45min": "45min",
    "1h": "1h", "2h": "2h", "4h": "4h",
    "1d": "1day", "1W": "1week",
}

TF_ALIAS = {
    "5m":"5min","15m":"15min","45m":"45min",
    "1h":"1h","2h":"2h","4h":"4h",
    "1d":"1d","1w":"1W","1week":"1W",
}

# Reduced 5min/15min to avoid TwelveData timeout
# These TFs have enough signal with 250-300 candles
CANDLES_NEEDED = {
    "5min": 250, "15min": 300, "45min": 300,
    "1h":   350, "2h":    300, "4h":   250,
    "1d":   200, "1W":    120,
}

# ★ SMC/ICT محتاجين نافذة تاريخية أكبر من classic/technical — الفيتشورز
# بتاعتهم (Order Blocks، FVGs، Liquidity Pools، EMA200، Swing Points على
# مدى بعيد) محتاجة سياق أطول عشان تستقر وتديك قراءة صحيحة، مش مجرد نافذة
# صغيرة كافية للمؤشرات الكلاسيكية البسيطة. القيم دي مطابقة لـ min_candles
# المستخدمة وقت التدريب.
CANDLES_NEEDED_SMICT = {
    "5min": 1500, "15min": 1000, "45min": 700,
    "1h":   700,  "2h":    500,  "4h":    400,
    "1d":   300,  "1W":    150,
}

# ★ الفيتشورز اللي بتتنقل من الفريم الأعلى (HTF) للفريم الحالي في
# موديلات SMC/ICT — نفس القايمة المستخدمة في نوتبوكات التدريب بالظبط
# (MultiTimeframeBuilder.HTF_FEATURES). أي تعديل هنا لازم يتطابق مع
# التدريب وإلا هتبقى أعمدة htf_* فاضية/غلط وقت الاستدلال المباشر.
HTF_FEATURES = [
    "market_structure_trend", "trend_filter", "pd_position",
    "is_premium", "is_discount", "atr_pct", "bos_up", "bos_down",
    "choch_bullish", "choch_bearish",
]

# ── TIMEFRAME_CONFIG ─────────────────────────────────────────────────────
# Fallback defaults — PKL config overrides in generate() via {**api_default, **pkl_config}
# Calibrated from real log data (May 2026)
# Technical models: prob range ~0.40-0.62 → need lower thresholds
# Classic models:   prob range ~0.35-0.80 → PKL thresholds used directly
# SMC/ICT models:   calibrated thresholds saved in PKL are reliable (same
#                   calibration methodology as classic) → PKL overrides directly
# ── TIMEFRAME_CONFIG ─────────────────────────────────────────────
# API fallback defaults — PKL config overrides in generate()
# ★ KEY INSIGHT from log analysis (Jun 2026):
#   Classic PKL thresholds: buy=0.51-0.62, sell=0.38-0.49  (correct, used directly)
#   Technical PKL thresholds: buy=0.57-0.62 (TOO HIGH — tech prob only 0.35-0.57)
#   Solution: API defaults = 0.50/0.50 → PKL overrides classic, tech uses API fallback
#   This means ONLY Technical uses these fallbacks (classic/smc/ict use PKL values)
TIMEFRAME_CONFIG = {
    "5min": {
        "buy_threshold": 0.50, "sell_threshold": 0.50,   # tech fallback: symmetric
        "atr_sl_mult": 1.2,    "atr_tp_mult": 2.5,
        "htf_resample": "1h",  "pattern_window": 30,
        "pattern_max_age": 20, "zigzag_pct":     0.010,
        "confirmation_bars": 2,"adx_min": 0,
        "require_htf_align": False,
    },
    "15min": {
        "buy_threshold": 0.50, "sell_threshold": 0.50,
        "atr_sl_mult": 1.2,    "atr_tp_mult": 2.6,
        "htf_resample": "1h",  "pattern_window": 20,
        "pattern_max_age": 20, "zigzag_pct":     0.010,
        "confirmation_bars": 2,"adx_min": 0,
        "require_htf_align": False,
    },
    "45min": {
        "buy_threshold": 0.50, "sell_threshold": 0.50,
        "atr_sl_mult": 1.1,    "atr_tp_mult": 2.6,
        "htf_resample": "4h",  "pattern_window": 15,
        "pattern_max_age": 20, "zigzag_pct":     0.010,
        "confirmation_bars": 2,"adx_min": 0,
        "require_htf_align": False,
    },
    "1h": {
        "buy_threshold": 0.50, "sell_threshold": 0.50,
        "atr_sl_mult": 1.1,    "atr_tp_mult": 2.8,
        "htf_resample": "4h",  "pattern_window": 15,
        "pattern_max_age": 20, "zigzag_pct":     0.010,
        "confirmation_bars": 2,"adx_min": 0,
        "require_htf_align": False,
    },
    "2h": {
        "buy_threshold": 0.50, "sell_threshold": 0.50,
        "atr_sl_mult": 1.1,    "atr_tp_mult": 2.8,
        "htf_resample": "1d",  "pattern_window": 12,
        "pattern_max_age": 20, "zigzag_pct":     0.010,
        "confirmation_bars": 2,"adx_min": 0,
        "require_htf_align": False,
    },
    "4h": {
        "buy_threshold": 0.50, "sell_threshold": 0.50,
        "atr_sl_mult": 1.0,    "atr_tp_mult": 2.6,
        "htf_resample": "1d",  "pattern_window": 12,
        "pattern_max_age": 20, "zigzag_pct":     0.010,
        "confirmation_bars": 2,"adx_min": 0,
        "require_htf_align": False,
    },
    "1d": {
        "buy_threshold": 0.50, "sell_threshold": 0.50,
        "atr_sl_mult": 1.0,    "atr_tp_mult": 3.0,
        "htf_resample": "W-FRI","pattern_window": 10,
        "pattern_max_age": 25, "zigzag_pct":     0.010,
        "confirmation_bars": 1,"adx_min": 0,
        "require_htf_align": False,
    },
    "1W": {
        "buy_threshold": 0.50, "sell_threshold": 0.50,
        "atr_sl_mult": 0.9,    "atr_tp_mult": 3.5,
        "htf_resample": None,  "pattern_window": 8,
        "pattern_max_age": 20, "zigzag_pct":     0.010,
        "confirmation_bars": 1,"adx_min": 0,
        "require_htf_align": False,
    },
}

TWELVE_DATA_API_KEY = (
    os.getenv("TWELVE_DATA_API") or "31b3550b76484fad8b725995dd895e11"
).strip().strip('"').strip("'")


# ═══════════════════════════════════════════════════════════════
# ③  ZIGZAG HELPER
# ═══════════════════════════════════════════════════════════════
def zigzag_swings(high, low, pct_thresh=0.01, confirmation_bars=2):
    highs = high.values if hasattr(high, "values") else np.asarray(high)
    lows  = low.values  if hasattr(low,  "values") else np.asarray(low)
    n = len(highs)
    if n < confirmation_bars + 3:
        return np.array([], dtype=int), np.array([], dtype=int)
    peak_idx, trough_idx = [], []
    direction = 1; last_high = 0; last_low = 0
    confirmed_h = -1; confirmed_l = -1
    for i in range(1, n):
        if direction == 1:
            if highs[i] > highs[last_high]: last_high = i
            if lows[i] < highs[last_high] * (1.0 - pct_thresh) and i - last_high >= confirmation_bars:
                if last_high > confirmed_h:
                    peak_idx.append(last_high); confirmed_h = last_high
                direction = -1; last_low = i
        else:
            if lows[i] < lows[last_low]: last_low = i
            if highs[i] > lows[last_low] * (1.0 + pct_thresh) and i - last_low >= confirmation_bars:
                if last_low > confirmed_l:
                    trough_idx.append(last_low); confirmed_l = last_low
                direction = 1; last_high = i
    return np.array(peak_idx, dtype=int), np.array(trough_idx, dtype=int)


# ═══════════════════════════════════════════════════════════════
# ④  TECHNICAL FEATURE ENGINEERS
# ═══════════════════════════════════════════════════════════════
class _TechnicalFEBase:
    PIP = 0.0001

    def __init__(self):
        self.feature_columns = None

    # ── Time Features ────────────────────────────────────────
    def add_time_features(self, df):
        df = df.copy()
        df["hour"]        = df["datetime"].dt.hour
        df["day_of_week"] = df["datetime"].dt.dayofweek
        df["month"]       = df["datetime"].dt.month
        df["hour_sin"]    = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"]    = np.cos(2 * np.pi * df["hour"] / 24)
        df["dow_sin"]     = np.sin(2 * np.pi * df["day_of_week"] / 5)
        df["dow_cos"]     = np.cos(2 * np.pi * df["day_of_week"] / 5)
        h = df["hour"]
        df["is_london"]  = ((h >= 8)  & (h < 16)).astype(int)
        df["is_ny"]      = ((h >= 13) & (h < 22)).astype(int)
        df["is_overlap"] = ((h >= 13) & (h < 17)).astype(int)
        df["is_friday"]  = (df["day_of_week"] == 4).astype(int)
        df["is_monday"]  = (df["day_of_week"] == 0).astype(int)
        df["session_momentum"] = (
            df["is_london"] * 2.0 + df["is_ny"] * 2.0 + df["is_overlap"] * 3.0
        )
        df["is_pre_news"] = ((h == 8) | (h == 13) | (h == 14)).astype(int)
        return df

    # ── Core Indicators ──────────────────────────────────────
    def compute_indicators(self, df):
        df = df.copy()
        c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
        n = len(df)
        p14  = min(14, max(3, n // 6))
        p20  = min(20, max(4, n // 5))
        p50  = min(50, max(5, n // 4))
        p200 = min(200, max(10, n // 2))

        df["ema_9"]   = c.ewm(span=9,   adjust=False).mean()
        df["ema_21"]  = c.ewm(span=21,  adjust=False).mean()
        df["ema_50"]  = c.ewm(span=p50, adjust=False).mean()
        df["ema_100"] = c.ewm(span=min(100, max(8, n // 3)), adjust=False).mean()
        df["ema_200"] = c.ewm(span=p200, adjust=False).mean()
        df["sma_20"]  = c.rolling(p20).mean()
        df["sma_50"]  = c.rolling(p50).mean()

        delta = c.diff()
        gain  = delta.clip(lower=0).rolling(p14).mean()
        loss  = (-delta.clip(upper=0)).rolling(p14).mean()
        df["rsi"] = 100 - (100 / (1 + gain / (loss + 1e-9)))
        rsi_min = df["rsi"].rolling(p14).min()
        rsi_max = df["rsi"].rolling(p14).max()
        df["stoch_rsi"] = (df["rsi"] - rsi_min) / (rsi_max - rsi_min + 1e-9)

        ema12 = c.ewm(span=min(12, max(3, n // 8)), adjust=False).mean()
        ema26 = c.ewm(span=min(26, max(5, n // 5)), adjust=False).mean()
        macd  = ema12 - ema26
        sig   = macd.ewm(span=min(9, max(3, n // 10)), adjust=False).mean()
        df["macd"] = macd; df["macd_signal"] = sig; df["macd_hist"] = macd - sig

        tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        df["atr"]      = tr.rolling(p14).mean()
        df["atr_pct"]  = df["atr"] / (c + 1e-9)
        df["atr_pips"] = df["atr"] / self.PIP

        bb_mid = c.rolling(p20).mean(); bb_std = c.rolling(p20).std()
        df["bb_upper"] = bb_mid + 2 * bb_std; df["bb_lower"] = bb_mid - 2 * bb_std
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (bb_mid + 1e-9)
        df["bb_pct"]   = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)

        tp = (h + l + c) / 3
        df["cci"] = (tp - tp.rolling(p20).mean()) / (0.015 * tp.rolling(p20).std() + 1e-9)
        hh14 = h.rolling(p14).max(); ll14 = l.rolling(p14).min()
        df["williams_r"] = -100 * (hh14 - c) / (hh14 - ll14 + 1e-9)

        pos_mf = (tp * v).where(tp > tp.shift(1), 0).rolling(p14).sum()
        neg_mf = (tp * v).where(tp < tp.shift(1), 0).rolling(p14).sum()
        df["mfi"] = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-9)))

        plus_dm  = (h - h.shift(1)).clip(lower=0)
        minus_dm = (l.shift(1) - l).clip(lower=0)
        plus_dm  = plus_dm.where(plus_dm  > minus_dm, 0)
        minus_dm = minus_dm.where(minus_dm > plus_dm, 0)
        atr14    = tr.rolling(p14).mean()
        pdi      = 100 * plus_dm.rolling(p14).mean() / (atr14 + 1e-9)
        mdi      = 100 * minus_dm.rolling(p14).mean() / (atr14 + 1e-9)
        dx       = (pdi - mdi).abs() / (pdi + mdi + 1e-9) * 100
        df["adx"] = dx.rolling(p14).mean(); df["adx_plus"] = pdi; df["adx_minus"] = mdi

        s5 = min(5, max(1, n // 15)); s10 = min(10, max(2, n // 10))
        df["momentum_5"]      = c - c.shift(s5)
        df["momentum_10"]     = c - c.shift(s10)
        df["roc_5"]           = c.pct_change(s5)
        df["roc_10"]          = c.pct_change(s10)
        df["roc_20"]          = c.pct_change(min(20, max(3, n // 7)))
        df["momentum_5_pips"]  = df["momentum_5"]  / self.PIP
        df["momentum_10_pips"] = df["momentum_10"] / self.PIP

        body = (c - o).abs(); range_ = (h - l).clip(lower=1e-9)
        df["body_ratio"] = body / range_
        df["upper_wick"] = (h - c.clip(lower=o)) / range_
        df["lower_wick"] = (c.clip(upper=o) - l) / range_
        df["candle_dir"] = np.sign(c - o)

        df["vol_regime"]       = c.pct_change().rolling(p20).std()
        df["vol_ratio"]        = df["atr"] / (df["atr"].rolling(p50).mean() + 1e-9)
        df["daily_range_pips"] = (h - l) / self.PIP
        df["pip_volatility"]   = df["vol_regime"] / self.PIP
        return df

    # ── Advanced Volume ──────────────────────────────────────
    def add_advanced_volume(self, df):
        df = df.copy()
        c, v, h, l = df["close"], df["volume"], df["high"], df["low"]
        df["volume_delta"]   = v * np.sign(c.diff())
        df["cvd"]            = df["volume_delta"].cumsum()
        df["cvd_slope"]      = df["cvd"].diff(5) / (df["cvd"].abs() + 1e-9)
        df["cvd_divergence"] = np.where(df["cvd_slope"] * c.pct_change() < 0, 1, 0)
        df["vpt"]            = (v * c.pct_change()).cumsum()
        df["vpt_slope"]      = df["vpt"].diff(5) / (df["vpt"].abs() + 1e-9)
        vol_ma20 = v.rolling(20).mean(); vol_ma50 = v.rolling(50).mean()
        df["vol_ratio_20"] = v / (vol_ma20 + 1e-9)
        df["vol_ratio_50"] = v / (vol_ma50 + 1e-9)
        df["volume_surge"] = (v > vol_ma20 * 2).astype(int)
        bull_vol = v.where(c > c.shift(1), 0); bear_vol = v.where(c < c.shift(1), 0)
        df["vol_zone_bull"] = bull_vol.rolling(20).mean() / (vol_ma20 + 1e-9)
        df["vol_zone_bear"] = bear_vol.rolling(20).mean() / (vol_ma20 + 1e-9)
        df["vol_imbalance"] = (
            (bull_vol.rolling(10).sum() - bear_vol.rolling(10).sum())
            / (v.rolling(10).sum() + 1e-9)
        )
        price_up = (c.diff() > 0).astype(int); vol_up = (v.diff() > 0).astype(int)
        df["volume_divergence"] = np.where(price_up != vol_up, 1, 0)
        df["eom"]     = ((h + l) / 2 - (h.shift(1) + l.shift(1)) / 2) / (v / (h - l + 1e-9) + 1e-9)
        df["eom_sma"] = df["eom"].rolling(14).mean()
        return df

    # ── Price Action ─────────────────────────────────────────
    def add_price_action(self, df):
        df = df.copy()
        o, h, l, c = df["open"], df["high"], df["low"], df["close"]
        body = (c - o).abs(); range_ = (h - l + 1e-9)
        uw   = h - c.clip(lower=o); lw = c.clip(upper=o) - l
        df["pinbar_bull"]   = ((lw / range_ > 0.6) & (body / range_ < 0.3)).astype(int)
        df["pinbar_bear"]   = ((uw / range_ > 0.6) & (body / range_ < 0.3)).astype(int)
        df["pinbar"]        = (df["pinbar_bull"] | df["pinbar_bear"]).astype(int)
        df["engulfing_bull"]= ((c.shift(1) < o.shift(1)) & (c > o) & (o <= c.shift(1)) & (c >= o.shift(1))).astype(int)
        df["engulfing_bear"]= ((c.shift(1) > o.shift(1)) & (c < o) & (o >= c.shift(1)) & (c <= o.shift(1))).astype(int)
        df["engulfing"]     = (df["engulfing_bull"] | df["engulfing_bear"]).astype(int)
        df["inside_bar"]    = ((h < h.shift(1)) & (l > l.shift(1))).astype(int)
        df["outside_bar"]   = ((h > h.shift(1)) & (l < l.shift(1))).astype(int)
        df["doji"]          = (body / range_ < 0.1).astype(int)
        df["three_white_soldiers"] = (
            (c > o) & (c.shift(1) > o.shift(1)) & (c.shift(2) > o.shift(2))
            & (c > c.shift(1)) & (c.shift(1) > c.shift(2))
        ).astype(int)
        df["three_black_crows"] = (
            (c < o) & (c.shift(1) < o.shift(1)) & (c.shift(2) < o.shift(2))
            & (c < c.shift(1)) & (c.shift(1) < c.shift(2))
        ).astype(int)
        df["gap_up"]      = (o > h.shift(1)).astype(int)
        df["gap_down"]    = (o < l.shift(1)).astype(int)
        df["price_accel"] = c.diff().diff()
        return df

    # ── Trend Filter ─────────────────────────────────────────
    def add_trend_filter(self, df):
        df = df.copy(); c = df["close"]
        df["trend_filter"]     = (df["ema_50"]  > df["ema_200"]).astype(int)
        df["trend_filter_9"]   = (df["ema_9"]   > df["ema_21"]).astype(int)
        df["ema_slope_50"]     = df["ema_50"].diff(3)  / (c + 1e-9)
        df["ema_slope_200"]    = df["ema_200"].diff(3) / (c + 1e-9)
        df["price_vs_ema50"]   = (c > df["ema_50"]).astype(int)
        df["price_vs_ema200"]  = (c > df["ema_200"]).astype(int)
        df["price_vs_ema9"]    = (c > df["ema_9"]).astype(int)
        df["trend_strength"]   = (df["ema_50"]  - df["ema_200"]) / (c + 1e-9)
        df["trend_strength_9"] = (df["ema_9"]   - df["ema_21"])  / (c + 1e-9)
        df["ema_alignment"]    = (
            (df["ema_9"] > df["ema_21"]).astype(int)
            + (df["ema_21"] > df["ema_50"]).astype(int)
            + (df["ema_50"] > df["ema_100"]).astype(int)
            + (df["ema_100"] > df["ema_200"]).astype(int)
        ) / 4.0
        return df

    # ── Market Structure ─────────────────────────────────────
    def add_market_structure(self, df, window=10):
        df = df.copy()
        high, low, c = df["high"], df["low"], df["close"]
        rh = high.rolling(window).max(); rl = low.rolling(window).min()
        prh = rh.shift(window);          prl = rl.shift(window)
        df["hh"] = (rh > prh).astype(int); df["hl"] = (rl > prl).astype(int)
        df["lh"] = (rh < prh).astype(int); df["ll"] = (rl < prl).astype(int)
        df["market_structure"] = np.where(
            (df["hh"] == 1) & (df["hl"] == 1),  1,
            np.where((df["lh"] == 1) & (df["ll"] == 1), -1, 0)
        )
        df["bos_up"]    = (c > rh.shift(1)).astype(int)
        df["bos_down"]  = (c < rl.shift(1)).astype(int)
        df["swing_high"]= ((high > high.shift(1)) & (high > high.shift(-1)) & (high > high.shift(2)) & (high > high.shift(-2))).astype(int)
        df["swing_low"] = ((low  < low.shift(1))  & (low  < low.shift(-1))  & (low  < low.shift(2))  & (low  < low.shift(-2))).astype(int)
        return df

    # ── Support & Resistance ─────────────────────────────────
    def add_support_resistance(self, df, window=20):
        df = df.copy(); c = df["close"]
        w = min(window, max(5, len(df) // 6)); w50 = min(50, max(5, len(df) // 4))
        df["resistance"]         = df["high"].rolling(w).max()
        df["support"]            = df["low"].rolling(w).min()
        df["dist_to_resistance"] = (df["resistance"] - c) / (c + 1e-9)
        df["dist_to_support"]    = (c - df["support"]) / (c + 1e-9)
        df["near_resistance"]    = (df["dist_to_resistance"] < 0.0005).astype(int)
        df["near_support"]       = (df["dist_to_support"]    < 0.0005).astype(int)
        sr_range = df["resistance"] - df["support"]
        df["sr_dist"]      = (c - df["support"]) / (sr_range + 1e-9)
        df["resistance_50"]= df["high"].rolling(w50).max()
        df["support_50"]   = df["low"].rolling(w50).min()
        df["sr_dist_50"]   = (c - df["support_50"]) / (df["resistance_50"] - df["support_50"] + 1e-9)
        df["dist_to_resistance_pips"] = df["dist_to_resistance"] * c / self.PIP
        df["dist_to_support_pips"]    = df["dist_to_support"]    * c / self.PIP
        return df

    # ── Volume Profile ────────────────────────────────────────
    def add_volume_profile(self, df):
        df = df.copy(); c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
        tp = (h + l + c) / 3
        vwap_w = min(144, max(5, len(df) // 4)); obv_w = min(20, max(3, len(df) // 10))
        df["vwap"]      = (tp * v).rolling(vwap_w).sum() / (v.rolling(vwap_w).sum() + 1e-9)
        df["dist_to_vwap"]  = (c - df["vwap"]) / (df["vwap"] + 1e-9)
        df["price_vs_vwap"] = (c > df["vwap"]).astype(int)
        vwap_std = (tp - df["vwap"]).rolling(vwap_w).std()
        df["vwap_upper1"] = df["vwap"] + 1.0 * vwap_std; df["vwap_lower1"] = df["vwap"] - 1.0 * vwap_std
        df["vwap_upper2"] = df["vwap"] + 2.0 * vwap_std; df["vwap_lower2"] = df["vwap"] - 2.0 * vwap_std
        df["vwap_band_pct"] = (c - df["vwap_lower2"]) / (df["vwap_upper2"] - df["vwap_lower2"] + 1e-9)
        obv_dir = np.sign(c.diff())
        df["obv"]        = (v * obv_dir).cumsum()
        df["obv_sma"]    = df["obv"].rolling(obv_w).mean()
        df["obv_slope"]  = df["obv"].diff(min(5, len(df) // 8)) / (df["obv"].abs() + 1e-9)
        df["obv_vs_sma"] = (df["obv"] > df["obv_sma"]).astype(int)
        return df

    # ── Digital Indicators ────────────────────────────────────
    def add_digital_indicators(self, df):
        df = df.copy(); c, h, l = df["close"], df["high"], df["low"]
        n = len(df)
        t9  = min(9, max(3, n // 8)); t26 = min(26, max(5, n // 5)); t52 = min(52, max(8, n // 3))
        tenkan   = (h.rolling(t9).max()  + l.rolling(t9).min())  / 2
        kijun    = (h.rolling(t26).max() + l.rolling(t26).min()) / 2
        shift26  = min(26, max(3, n // 6))
        senkou_a = ((tenkan + kijun) / 2).shift(shift26)
        senkou_b = ((h.rolling(t52).max() + l.rolling(t52).min()) / 2).shift(shift26)
        df["ichi_tenkan"]         = tenkan;     df["ichi_kijun"]          = kijun
        df["ichi_senkou_a"]       = senkou_a;   df["ichi_senkou_b"]       = senkou_b
        df["ichi_cloud_bull"]     = (senkou_a > senkou_b).astype(int)
        df["ichi_above_cloud"]    = ((c > senkou_a) & (c > senkou_b)).astype(int)
        df["ichi_tk_cross"]       = ((tenkan > kijun) & (tenkan.shift(1) <= kijun.shift(1))).astype(int)
        df["ichi_price_vs_kijun"] = (c > kijun).astype(int)

        cmo_p = min(14, max(3, n // 6)); d_ = c.diff()
        df["cmo"] = 100 * (d_.clip(lower=0).rolling(cmo_p).sum() - (-d_.clip(upper=0)).rolling(cmo_p).sum()) / (
            d_.clip(lower=0).rolling(cmo_p).sum() + (-d_.clip(upper=0)).rolling(cmo_p).sum() + 1e-9
        )

        er_p = min(10, max(3, n // 8)); fsc = 2/(2+1); ssc = 2/(30+1)
        er   = c.diff(er_p).abs() / (c.diff().abs().rolling(er_p).sum() + 1e-9)
        sc   = (er * (fsc - ssc) + ssc) ** 2
        kama = c.to_numpy(dtype=float).copy()
        for i in range(er_p, len(kama)):
            kama[i] = kama[i-1] + sc.iloc[i] * (kama[i] - kama[i-1])
        df["kama"] = kama; df["price_vs_kama"] = (c > df["kama"]).astype(int)
        df["kama_slope"] = pd.Series(kama, index=c.index).diff(min(3, max(1, n//12))) / (c + 1e-9)

        zl_p = min(21, max(5, n // 5)); lag_ = (zl_p - 1) // 2
        df["zlema"]          = (c + (c - c.shift(lag_))).ewm(span=zl_p, adjust=False).mean()
        df["price_vs_zlema"] = (c > df["zlema"]).astype(int)
        df["zlema_slope"]    = df["zlema"].diff(min(3, max(1, n//12))) / (c + 1e-9)
        fd_n = min(20, max(4, n // 5))
        df["fractal_dim"] = (h.rolling(fd_n).max() - l.rolling(fd_n).min()) / (df["atr"] * np.sqrt(fd_n) + 1e-9)
        return df

    # ── HTF Alignment ────────────────────────────────────────
    def add_htf_alignment(self, df):
        df = df.copy(); idx = df.index
        def _g(col): return df[col] if col in df.columns else pd.Series(0.0, index=idx)
        df["confirmation_score"] = (
            0.25 * _g("trend_filter")
            + 0.20 * _g("market_structure").clip(-1, 1) * 0.5
            + 0.12 * _g("cvd_slope").clip(-1, 1)
            + 0.08 * (1 - _g("volume_divergence"))
            + 0.15 * (_g("adx") / 100).clip(0, 1)
            + 0.10 * _g("ema_alignment")
            + 0.10 * _g("session_momentum") / 4.0
        )
        df["signal_strength"] = (
            df["confirmation_score"] * 0.4
            + _g("trend_strength").clip(-1, 1) * 0.3
            + _g("vol_imbalance").clip(-1, 1)  * 0.3
        )

        # ★ Compute per-TF HTF features expected by technical pkl models
        # htf_Xh_rsi, htf_Xh_trend_filter, htf_Xh_market_structure, htf_Xh_ema_alignment
        HTF_MAP = {
            "1h":  "4h",   "2h":  "4h",  "3h":  "1d",
            "4h":  "1d",   "6h":  "1d",  "8h":  "1d",
            "12h": "1W",   "1d":  "1W",
        }
        # Compute for common HTF prefixes expected in technical models
        for htf_label in ["1h", "4h", "1d", "1W"]:
            pfx = f"htf_{htf_label}"
            smooth_w = {"1h": 4, "4h": 16, "1d": 48, "1W": 120}.get(htf_label, 8)
            smooth_w = min(smooth_w, max(3, len(df) // 4))
            rsi_smooth = _g("rsi").rolling(smooth_w).mean()
            df[f"{pfx}_rsi"]              = rsi_smooth
            df[f"{pfx}_trend_filter"]     = (_g("ema_50") > _g("ema_200")).astype(int).rolling(smooth_w).mean().round()
            df[f"{pfx}_market_structure"] = _g("market_structure").rolling(smooth_w).mean().clip(-1,1)
            df[f"{pfx}_sr_dist"]          = _g("sr_dist").rolling(smooth_w).mean() if "sr_dist" in df.columns else pd.Series(0.5, index=idx)
            df[f"{pfx}_ema_alignment"]    = _g("ema_alignment").rolling(smooth_w).mean()
            df[f"{pfx}_atr_pct"]          = _g("atr_pct").rolling(smooth_w).mean()
            df[f"{pfx}_macd_hist"]        = _g("macd_hist").rolling(smooth_w).mean()
            df[f"{pfx}_session_momentum"] = _g("session_momentum").rolling(smooth_w).mean()
            # ★ ADX smoothed (was missing for AUD tech 5min)
            df[f"{pfx}_adx"]              = _g("adx").rolling(smooth_w).mean()

        # ★ htf_trend proxy (technical FE has no add_htf_trend)
        # Derive from EMA alignment: if ema50>ema200 = uptrend = +1
        if "ema_50" in df.columns and "ema_200" in df.columns:
            df["htf_trend"] = np.sign(df["ema_50"] - df["ema_200"])
        else:
            df["htf_trend"] = 0.0
        return df

    # ── Regime Features ──────────────────────────────────────
    def add_regime_features(self, df):
        df = df.copy(); c = df["close"]; n = len(df)
        p20 = min(20, max(4, n // 5)); p50 = min(50, max(5, n // 4))
        cur_vol = c.pct_change().rolling(p20).std()
        his_vol = c.pct_change().rolling(p50).std()
        df["vol_regime_ratio"] = cur_vol / (his_vol + 1e-9)
        df["is_high_vol"] = (df["vol_regime_ratio"] > 1.3).astype(int)
        df["is_low_vol"]  = (df["vol_regime_ratio"] < 0.75).astype(int)
        if "adx" in df.columns:
            df["adx_strong"]  = (df["adx"] > 25).astype(int)
            df["adx_ranging"] = (df["adx"] < 20).astype(int)
        w = min(20, max(5, n // 6))
        df["pct_from_high"] = (df["high"].rolling(w).max() - c) / (c + 1e-9)
        df["pct_from_low"]  = (c - df["low"].rolling(w).min())  / (c + 1e-9)
        if "rsi" in df.columns:
            df["rsi_overbought"]  = (df["rsi"] > 70).astype(int)
            df["rsi_oversold"]    = (df["rsi"] < 30).astype(int)
            df["rsi_mid_bullish"] = ((df["rsi"] > 50) & (df["rsi"] <= 70)).astype(int)
            df["rsi_mid_bearish"] = ((df["rsi"] < 50) & (df["rsi"] >= 30)).astype(int)
        return df

    def _compute_features_no_shift(self, df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
        """Build features WITHOUT shift — for reading live adx/htf_trend"""
        df = df.copy().reset_index(drop=True)
        df = self.add_time_features(df)
        df = self.compute_indicators(df)
        df = self.add_advanced_volume(df)
        df = self.add_price_action(df)
        df = self.add_trend_filter(df)
        df = self.add_market_structure(df)
        df = self.add_support_resistance(df)
        df = self.add_volume_profile(df)
        df = self.add_digital_indicators(df)
        df = self.add_htf_alignment(df)
        df = self.add_regime_features(df)
        # Normalize cumulative cols (prevents std=millions)
        for col in ["obv", "cvd", "vpt", "volume_delta"]:
            if col in df.columns:
                s = df[col]; s_std = s.std()
                if s_std > 0: df[col] = (s - s.mean()) / (s_std + 1e-9)
        df = df.ffill().fillna(0)
        df.replace([np.inf, -np.inf], 0, inplace=True)
        return df

    # ── build ─────────────────────────────────────────────────
    def build(self, df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
        df = df.copy().reset_index(drop=True)
        df = self.add_time_features(df)
        df = self.compute_indicators(df)
        df = self.add_advanced_volume(df)
        df = self.add_price_action(df)
        df = self.add_trend_filter(df)
        df = self.add_market_structure(df)
        df = self.add_support_resistance(df)
        df = self.add_volume_profile(df)
        df = self.add_digital_indicators(df)
        df = self.add_htf_alignment(df)
        df = self.add_regime_features(df)
        # ★ Normalize cumulative indicators (OBV, CVD, VPT) before shift
        # These build up to millions and break the scaler
        cumulative_cols = ["obv", "cvd", "vpt", "volume_delta"]
        for col in cumulative_cols:
            if col in df.columns:
                s = df[col]
                s_std = s.std()
                if s_std > 1e3:   # normalize to z-score if too large
                    df[col] = (s - s.mean()) / (s_std + 1e-9)
                elif s_std > 0:
                    df[col] = (s - s.mean()) / (s_std + 1e-9)

        excl = {"datetime","open","high","low","close","volume"}
        df[[c for c in df.columns if c not in excl]] = df[[c for c in df.columns if c not in excl]].shift(1)
        df = df.ffill().fillna(0); df.replace([np.inf, -np.inf], 0, inplace=True)
        warmup = max(10, min(60, len(df) // 10)); df = df.iloc[warmup:].copy()
        df = df.ffill().fillna(0); df.replace([np.inf, -np.inf], 0, inplace=True)
        ex2 = {"datetime","open","high","low","close","volume","future_close","pct_change","target"}
        self.feature_columns = [c for c in df.columns if c not in ex2]
        return df


class FeatureEngineerEUR(_TechnicalFEBase):
    """Technical FE — EUR/USD: London هي الأهم"""
    PIP = 0.0001
    def add_time_features(self, df):
        df = super().add_time_features(df)
        h  = df["hour"]
        df["session_momentum"] = (df["is_london"] * 3.0 + df["is_ny"] * 2.0 + df["is_overlap"] * 4.0)
        # ★ is_asia expected by some EUR technical models
        df["is_asia"] = ((h >= 0) & (h < 9)).astype(int)
        return df


class FeatureEngineerAUD(_TechnicalFEBase):
    """Technical FE — AUD/USD: Sydney + RBA + China"""
    PIP = 0.0001
    def add_time_features(self, df):
        df = df.copy()
        df["hour"] = df["datetime"].dt.hour; df["day_of_week"] = df["datetime"].dt.dayofweek
        df["month"] = df["datetime"].dt.month
        df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24); df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)
        df["dow_sin"]  = np.sin(2*np.pi*df["day_of_week"]/5); df["dow_cos"]  = np.cos(2*np.pi*df["day_of_week"]/5)
        h = df["hour"]
        df["is_sydney"]   = ((h >= 22) | (h < 7)).astype(int)
        df["is_tokyo"]    = ((h >= 0)  & (h < 9)).astype(int)
        df["is_asia"]     = ((h >= 0)  & (h < 8)).astype(int)
        df["is_london"]   = ((h >= 8)  & (h < 16)).astype(int)
        df["is_ny"]       = ((h >= 13) & (h < 22)).astype(int)
        df["is_overlap"]  = ((h >= 13) & (h < 17)).astype(int)
        df["is_friday"]   = (df["day_of_week"] == 4).astype(int)
        df["is_monday"]   = (df["day_of_week"] == 0).astype(int)
        df["is_tuesday"]  = (df["day_of_week"] == 1).astype(int)  # RBA
        df["session_momentum"] = (
            df["is_sydney"] * 3.0 + df["is_tokyo"] * 2.0 + df["is_london"] * 2.0
            + df["is_ny"] * 1.5 + df["is_overlap"] * 3.0 + df["is_asia"] * 1.0
        )
        df["is_rba_risk"]    = df["is_tuesday"].astype(int)
        df["is_china_data"]  = ((h >= 1) & (h < 3)).astype(int)
        df["is_pre_news"]    = ((h == 13) | (h == 14) | (h == 8) | (h == 1)).astype(int)
        return df


class FeatureEngineerJPY(_TechnicalFEBase):
    """Technical FE — USD/JPY: Tokyo + Round Numbers + Risk Sentiment"""
    PIP = 0.01
    def add_time_features(self, df):
        df = df.copy()
        df["hour"] = df["datetime"].dt.hour; df["day_of_week"] = df["datetime"].dt.dayofweek
        df["month"] = df["datetime"].dt.month
        df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24); df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)
        df["dow_sin"]  = np.sin(2*np.pi*df["day_of_week"]/5); df["dow_cos"]  = np.cos(2*np.pi*df["day_of_week"]/5)
        h = df["hour"]
        df["is_tokyo"]        = ((h >= 0) & (h < 9)).astype(int)
        df["is_tokyo_london"] = ((h >= 7) & (h < 10)).astype(int)
        df["is_london"]       = ((h >= 8) & (h < 16)).astype(int)
        df["is_ny"]           = ((h >= 13) & (h < 22)).astype(int)
        df["is_overlap"]      = ((h >= 13) & (h < 17)).astype(int)
        df["is_friday"]       = (df["day_of_week"] == 4).astype(int)
        df["is_monday"]       = (df["day_of_week"] == 0).astype(int)
        df["session_momentum"] = (
            df["is_tokyo"] * 3.0 + df["is_tokyo_london"] * 4.0
            + df["is_london"] * 2.0 + df["is_ny"] * 2.0 + df["is_overlap"] * 3.0
        )
        df["is_pre_news"] = ((h == 0) | (h == 8) | (h == 13)).astype(int)
        return df

    def add_support_resistance(self, df, window=20):
        df = super().add_support_resistance(df, window)
        c = df["close"]; rd = c % 1.0
        df["near_round_number"] = ((rd < 0.15) | (rd > 0.85)).astype(int)
        df["dist_to_round"]     = np.minimum(rd, 1.0 - rd) / (df["atr"] + 1e-9)
        return df

    def add_regime_features(self, df):
        df = super().add_regime_features(df)
        if "rsi" in df.columns and "vol_regime_ratio" in df.columns:
            df["risk_off_signal"] = ((df["rsi"] > 60) & (df["vol_regime_ratio"] > 1.5)).astype(int)
        else:
            df["risk_off_signal"] = 0
        return df


# ═══════════════════════════════════════════════════════════════
# ⑤  CLASSIC FEATURE ENGINEERS
# ═══════════════════════════════════════════════════════════════
class _ClassicFEBase:
    PIP = 0.0001
    def __init__(self): self.feature_columns = None

    def add_base_features(self, df):
        df = df.copy()
        c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
        n = len(df)
        p14  = min(14, max(3, n//6)); p20  = min(20, max(4, n//5))
        p50  = min(50, max(5, n//4)); p200 = min(200, max(10, n//2))

        df["hour"] = df["datetime"].dt.hour; df["dow"] = df["datetime"].dt.dayofweek
        hc = df["hour"]
        df["is_london"]  = ((hc >= 7)  & (hc <= 16)).astype(float)
        df["is_ny"]      = ((hc >= 13) & (hc <= 22)).astype(float)
        df["is_overlap"] = ((hc >= 13) & (hc <= 16)).astype(float)

        df["ema_5"]   = c.ewm(span=5,   adjust=False).mean()
        df["ema_20"]  = c.ewm(span=p20, adjust=False).mean()
        df["ema_50"]  = c.ewm(span=p50, adjust=False).mean()
        df["ema_200"] = c.ewm(span=p200,adjust=False).mean()
        df["trend"]   = np.sign(df["ema_20"] - df["ema_50"])

        tr = pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],axis=1).max(axis=1)
        df["atr"]     = tr.rolling(p14).mean()
        df["atr_pct"] = df["atr"] / (c + 1e-9)

        delta = c.diff(); ag = delta.clip(lower=0).rolling(p14).mean()
        al    = (-delta.clip(upper=0)).rolling(p14).mean().clip(lower=1e-9)
        df["rsi"] = 100 - (100 / (1 + ag / al))

        ema12 = c.ewm(span=min(12,max(3,n//8)),adjust=False).mean()
        ema26 = c.ewm(span=min(26,max(5,n//5)),adjust=False).mean()
        macd  = ema12 - ema26; sig = macd.ewm(span=min(9,max(3,n//10)),adjust=False).mean()
        df["macd"] = macd; df["macd_sig"] = sig; df["macd_hist"] = macd - sig

        sma20 = c.rolling(p20).mean(); std20 = c.rolling(p20).std()
        df["bb_upper"] = sma20 + 2*std20; df["bb_lower"] = sma20 - 2*std20
        df["bb_pctb"]  = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (sma20 + 1e-9)

        tp = (h+l+c)/3
        pos_mf = (tp*v).where(tp>tp.shift(1),0).rolling(p14).sum()
        neg_mf = (tp*v).where(tp<tp.shift(1),0).rolling(p14).sum()
        df["mfi"] = 100 - (100 / (1 + pos_mf/(neg_mf+1e-9)))

        plus_dm  = (h-h.shift(1)).clip(lower=0); minus_dm = (l.shift(1)-l).clip(lower=0)
        plus_dm  = plus_dm.where(plus_dm>minus_dm,0); minus_dm = minus_dm.where(minus_dm>plus_dm,0)
        pdi = 100*plus_dm.rolling(p14).mean()/(tr.rolling(p14).mean()+1e-9)
        mdi = 100*minus_dm.rolling(p14).mean()/(tr.rolling(p14).mean()+1e-9)
        df["adx"]      = ((pdi-mdi).abs()/(pdi+mdi+1e-9)*100).rolling(p14).mean()
        df["di_plus"]  = pdi; df["di_minus"] = mdi; df["di_diff"] = pdi - mdi

        vol_ma = v.rolling(p20).mean().shift(1).fillna(v.rolling(p20).mean())
        df["vol_ratio"] = v / (vol_ma + 1e-9)
        df["vol_surge"] = (df["vol_ratio"] > 2.0).astype(float)

        vwap_w = min(144, max(5, n//4))
        df["vwap"]      = (tp*v).rolling(vwap_w,min_periods=1).sum() / (v.rolling(vwap_w,min_periods=1).sum()+1e-9)
        df["dist_vwap"] = (c - df["vwap"]) / (df["atr"] + 1e-9)

        df["returns"]    = c.pct_change()
        df["returns_5"]  = c.pct_change(min(5,max(1,n//15)))
        df["volatility"] = df["returns"].rolling(p20).std()
        df["body_pct"]   = (c-o).abs() / (h-l+1e-9)
        df["upper_wick"] = (h-c.clip(upper=o)) / (h-l+1e-9)
        df["lower_wick"] = (c.clip(lower=o)-l) / (h-l+1e-9)

        hw = h.rolling(p14).max(); lw = l.rolling(p14).min()
        df["stoch_k"] = (c-lw)/(hw-lw+1e-9)*100; df["stoch_d"] = df["stoch_k"].rolling(3).mean()
        df["williams_r"] = (hw-c)/(hw-lw+1e-9)*-100

        kc_ema = c.ewm(span=p20,adjust=False).mean()
        df["kc_upper"] = kc_ema + 2*df["atr"]; df["kc_lower"] = kc_ema - 2*df["atr"]
        df["kc_pctk"]  = (c-df["kc_lower"])/(df["kc_upper"]-df["kc_lower"]+1e-9)
        df["squeeze_momentum"] = (df["bb_width"] < (df["kc_upper"]-df["kc_lower"])/(kc_ema+1e-9)).astype(float)
        df["trend_consistency"] = (df["ema_5"] > df["ema_20"]).rolling(p14).mean()

        df["mom_3"] = c.pct_change(3); df["mom_5"] = c.pct_change(5); df["mom_10"] = c.pct_change(10)
        df["mom_divergence"] = df["mom_5"] - df["mom_10"]
        bull_mask = (c > o).astype(float)
        df["bull_sequence"] = bull_mask.rolling(5).sum()/5
        df["bear_sequence"] = (1-bull_mask).rolling(5).sum()/5
        df["momentum_score"] = ((df["rsi"]-50)/50 + df["macd_hist"].clip(-0.01,0.01)/0.01 + (df["bb_pctb"]-0.5))/3
        obv = (np.sign(c.diff())*v).fillna(0).cumsum()
        df["obv_slope"] = obv.diff(min(5,max(1,n//15))) / (obv.shift(5).abs()+1e-9)
        return df

    def add_htf_trend(self, df, htf_resample=None):
        htf_cols = ["htf_trend","htf_ema_slope","htf_rsi","htf_above_ema200","htf_volatility","htf_dist_ema20"]
        for col in htf_cols: df[col] = 0.0
        if not htf_resample: return df
        try:
            df_s = df.sort_values("datetime").reset_index(drop=True)
            htf  = (df_s.set_index("datetime").resample(htf_resample)
                    .agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"})
                    .dropna().reset_index())
            if len(htf) < 5: return df
            if "datetime" not in htf.columns: htf = htf.rename(columns={htf.columns[0]:"datetime"})
            ch = htf["close"]; nh = len(htf)
            sp20=min(20,max(4,nh//5)); sp50=min(50,max(5,nh//4)); sp200=min(200,max(10,nh//2))
            htf["e20"]=ch.ewm(span=sp20,adjust=False).mean()
            htf["e50"]=ch.ewm(span=sp50,adjust=False).mean()
            htf["e200"]=ch.ewm(span=sp200,adjust=False).mean()
            htf["htf_trend"]        = np.sign(htf["e50"]-htf["e200"])
            htf["htf_ema_slope"]    = htf["e50"].diff(min(3,max(1,nh//15)))/(htf["e50"].shift(3)+1e-9)
            htf["htf_above_ema200"] = (ch>htf["e200"]).astype(float)
            htf["htf_dist_ema20"]   = (ch-htf["e20"])/(ch.rolling(sp20).std()+1e-9)
            htf["htf_volatility"]   = ch.pct_change().rolling(sp20).std()
            p14h=min(14,max(3,nh//6)); d=ch.diff()
            g=d.clip(lower=0).rolling(p14h).mean(); ls=(-d.clip(upper=0)).rolling(p14h).mean().clip(lower=1e-9)
            htf["htf_rsi"] = 100-(100/(1+g/ls))
            slim   = htf[["datetime"]+htf_cols].sort_values("datetime").reset_index(drop=True)
            merged = pd.merge_asof(df_s,slim,on="datetime",direction="backward")
            for col in htf_cols:
                if col in merged.columns: df_s[col] = merged[col].fillna(0).values
            for col in htf_cols: df[col] = df_s[col].fillna(0).values
        except Exception: pass
        return df

    def add_regime_features(self, df):
        df["adx_regime"] = (df["atr"]/(df["close"]+1e-9)*500).clip(0,100)
        n = len(df)
        vr = df["atr"].rolling(min(100,max(10,n//3)),min_periods=5).rank(pct=True)
        df["volatility_regime"] = np.select([vr<0.33,vr>0.66],[0,2],default=1)
        df["trend_strength_rg"] = df["adx_regime"]/50.0
        df["market_regime"]     = (df["adx_regime"]>20).astype(float)
        return df

    def add_order_flow(self, df):
        n = len(df); w = min(21,max(5,n//8))
        mfv = (((df["close"]-df["low"])-(df["high"]-df["close"]))/(df["high"]-df["low"]+1e-9)*df["volume"])
        df["cmf"] = mfv.rolling(w).sum()/(df["volume"].rolling(w).sum()+1e-9)
        return df

    def detect_classic_patterns(self, df, window=20, zigzag_pct=0.01, max_age=20, confirmation_bars=2):
        df = df.copy(); n=len(df)
        hi=df["high"].values; lo=df["low"].values; cl=df["close"].values; vl=df["volume"].values
        pcols = ["hs_pattern","hs_direction","hs_strength","hs_valid",
                 "double_pattern","double_direction","double_strength","double_valid",
                 "triple_pattern","triple_direction","triple_strength",
                 "triangle_pattern","triangle_direction","triangle_strength",
                 "flag_pattern","flag_direction","flag_strength","wedge_pattern","wedge_direction","wedge_strength",
                 "rectangle_pattern","rectangle_direction","rectangle_strength",
                 "cup_handle_pattern","cup_handle_strength","pattern_age","pattern_volume_confirm","pattern_intensity"]
        for col in pcols: df[col] = 0.0
        vol_ma = pd.Series(vl).rolling(20,min_periods=3).mean().shift(1).fillna(pd.Series(vl).rolling(20,min_periods=3).mean()).values
        atr_v  = df["atr"].values
        hi_idx, lo_idx = zigzag_swings(df["high"],df["low"],pct_thresh=zigzag_pct,confirmation_bars=confirmation_bars)
        swings = sorted([{"idx":i,"price":hi[i],"type":"H"} for i in hi_idx]+[{"idx":i,"price":lo[i],"type":"L"} for i in lo_idx],key=lambda x:x["idx"])
        for si in range(2,len(swings)):
            pts=swings[:si+1]; i=pts[-1]["idx"]
            if i>=n or i+1>=n: continue
            a=max(atr_v[i],1e-9); types=[p["type"] for p in pts]; prices=[p["price"] for p in pts]
            vc=float(vl[i]/(vol_ma[i]+1e-9)>1.2)
            if len(pts)>=5:
                t5=types[-5:]; p5=prices[-5:]
                if t5==["H","L","H","L","H"]:
                    sh_l,neck_l,head,neck_r,sh_r=p5; neck=(neck_l+neck_r)/2
                    if head>sh_l*1.005 and head>sh_r*1.005:
                        s=min(1.0,(head-max(sh_l,sh_r))/(a*3))*(1.3 if vc else 0.8)
                        df.at[i,"hs_pattern"]=1.0;df.at[i,"hs_direction"]=-1.0;df.at[i,"hs_strength"]=s;df.at[i,"hs_valid"]=float(cl[i]<neck)
                if t5==["L","H","L","H","L"]:
                    sh_l,neck_l,head,neck_r,sh_r=p5; neck=(neck_l+neck_r)/2
                    if head<sh_l*0.995 and head<sh_r*0.995:
                        s=min(1.0,(min(sh_l,sh_r)-head)/(a*3))*(1.3 if vc else 0.8)
                        df.at[i,"hs_pattern"]=1.0;df.at[i,"hs_direction"]=1.0;df.at[i,"hs_strength"]=s;df.at[i,"hs_valid"]=float(cl[i]>neck)
            if len(pts)>=4:
                t4=types[-4:]; p4=prices[-4:]
                if t4==["H","L","H","L"]:
                    p1,v1,p2,v2=p4
                    if abs(p1-p2)/(a*2)<0.5:
                        s=min(1.0,(max(p1,p2)-min(v1,v2))/(a*4))*(1.3 if vc else 0.8)
                        df.at[i,"double_pattern"]=1.0;df.at[i,"double_direction"]=-1.0;df.at[i,"double_strength"]=s;df.at[i,"double_valid"]=float(cl[i]<min(v1,v2))
                if t4==["L","H","L","H"]:
                    p1,v1,p2,v2=p4
                    if abs(p1-p2)/(a*2)<0.5:
                        s=min(1.0,(max(v1,v2)-min(p1,p2))/(a*4))*(1.3 if vc else 0.8)
                        df.at[i,"double_pattern"]=1.0;df.at[i,"double_direction"]=1.0;df.at[i,"double_strength"]=s;df.at[i,"double_valid"]=float(cl[i]>max(v1,v2))
        df["pattern_volume_confirm"] = (df["vol_ratio"]>1.5).astype(float)
        df["pattern_intensity"]      = df[["hs_strength","double_strength"]].max(axis=1)
        return df

    def detect_harmonic_patterns(self, df, zigzag_pct=0.01, confirmation_bars=2):
        df["harmonic_pattern"]=0.0;df["harmonic_direction"]=0.0;df["harmonic_strength"]=0.0
        hi_idx,lo_idx=zigzag_swings(df["high"],df["low"],pct_thresh=zigzag_pct,confirmation_bars=confirmation_bars)
        hi=df["high"].values;lo=df["low"].values;n=len(df)
        swings=sorted([{"idx":i,"price":hi[i],"type":"H"} for i in hi_idx]+[{"idx":i,"price":lo[i],"type":"L"} for i in lo_idx],key=lambda x:x["idx"])
        for si in range(4,len(swings)):
            pts=swings[si-4:si+1]
            if len(pts)<5: continue
            i=pts[-1]["idx"]
            if i>=n: continue
            prices=[p["price"] for p in pts]; X,A,B,C,D=prices
            XA=abs(A-X);AB=abs(B-A);BC=abs(C-B);CD=abs(D-C)
            if XA<1e-9: continue
            ab=AB/XA; bc=BC/(AB+1e-9); cd=CD/(BC+1e-9)
            if 0.58<=ab<=0.64 and 0.38<=bc<=0.88 and 1.13<=cd<=1.62:
                df.at[i,"harmonic_pattern"]=1.0;df.at[i,"harmonic_direction"]=1.0 if D<X else -1.0;df.at[i,"harmonic_strength"]=0.8
            elif 0.38<=ab<=0.50 and 0.38<=bc<=0.88 and 1.62<=cd<=2.62:
                df.at[i,"harmonic_pattern"]=1.0;df.at[i,"harmonic_direction"]=1.0 if D<X else -1.0;df.at[i,"harmonic_strength"]=0.85
        return df

    def detect_elliott_wave(self, df, zigzag_pct=0.01, confirmation_bars=2):
        df["elliott_impulse"]=0.0;df["elliott_direction"]=0.0
        hi_idx,lo_idx=zigzag_swings(df["high"],df["low"],pct_thresh=zigzag_pct,confirmation_bars=confirmation_bars)
        hi=df["high"].values;lo=df["low"].values;n=len(df)
        swings=sorted([{"idx":i,"price":hi[i],"type":"H"} for i in hi_idx]+[{"idx":i,"price":lo[i],"type":"L"} for i in lo_idx],key=lambda x:x["idx"])
        for si in range(4,len(swings)):
            pts=swings[si-4:si+1]
            if len(pts)<5: continue
            i=pts[-1]["idx"]
            if i>=n: continue
            types=[p["type"] for p in pts];prices=[p["price"] for p in pts]
            if types==["L","H","L","H","L"]:
                w1,w2,w3,w4,w5=prices
                if w3>w1 and w4>w2 and w5>w3: df.at[i,"elliott_impulse"]=1.0;df.at[i,"elliott_direction"]=1.0
            elif types==["H","L","H","L","H"]:
                w1,w2,w3,w4,w5=prices
                if w3<w1 and w4<w2 and w5<w3: df.at[i,"elliott_impulse"]=1.0;df.at[i,"elliott_direction"]=-1.0
        return df

    def add_pattern_meta(self, df, max_age=20):
        exist=[c for c in ["hs_pattern","double_pattern","harmonic_pattern","elliott_impulse"] if c in df.columns]
        df["any_pattern"] = (df[exist].max(axis=1)>0).astype(float) if exist else 0.0
        dirs=[df[c] for c in ["hs_direction","double_direction","harmonic_direction","elliott_direction"] if c in df.columns]
        df["direction_consensus"] = pd.concat(dirs,axis=1).mean(axis=1) if dirs else 0.0
        strs=[df[c] for c in ["hs_strength","double_strength","harmonic_strength"] if c in df.columns]
        df["pattern_score"] = pd.concat(strs,axis=1).max(axis=1) if strs else 0.0
        return df

    def _add_pair_sr(self, df):
        """S/R zones — shared across all classic pairs"""
        c=df["close"];h=df["high"];l=df["low"];n=len(df)
        p50=min(50,max(5,n//4)); sr_w=min(p50,max(5,n//4))
        res=h.shift(1).rolling(sr_w,min_periods=1).max()
        sup=l.shift(1).rolling(sr_w,min_periods=1).min()
        df["dist_to_resistance"]=(res-c)/(df["atr"]+1e-9)
        df["dist_to_support"]=(c-sup)/(df["atr"]+1e-9)
        df["near_breakout"]=((df["dist_to_resistance"]<0.5)|(df["dist_to_support"]<0.5)).astype(float)
        df["sr_position"]=(c-sup)/(res-sup+1e-9)
        vol_rank=df["atr"].rolling(min(100,max(10,n//3)),min_periods=5).rank(pct=True)
        df["vol_regime"]=np.select([vol_rank<0.33,vol_rank>0.66],[0,2],default=1)
        return df

    def _get_lag_cols(self):
        return ["rsi","macd_hist","mfi","bb_pctb","volatility",
                "pattern_score","direction_consensus","adx",
                "cmf","momentum_score","vol_ratio","di_diff",
                "stoch_k","williams_r","kc_pctk","trend_consistency"]

    def build(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        """Exact replica of PatternFeatureEngineer.create_features(shift=True)"""
        w  = config.get("pattern_window",    20)
        hr = config.get("htf_resample",      None)
        zp = config.get("zigzag_pct",        0.01)   # ★ 0.01 = notebook default
        ma = config.get("pattern_max_age",   20)
        cb = config.get("confirmation_bars",  2)
        df = df.reset_index(drop=True).copy()
        df = self.add_base_features(df)
        df = self.add_htf_trend(df, htf_resample=hr)
        df = self.add_regime_features(df)
        df = self.add_order_flow(df)
        df = self.detect_classic_patterns(df,window=w,zigzag_pct=zp,max_age=ma,confirmation_bars=cb)
        df = self.detect_harmonic_patterns(df,zigzag_pct=zp,confirmation_bars=cb)
        df = self.detect_elliott_wave(df,zigzag_pct=zp,confirmation_bars=cb)
        df = self.add_pattern_meta(df,max_age=ma)
        # ★ lag1 + lag3 (notebook uses lag3 not lag2)
        for col in self._get_lag_cols():
            if col in df.columns:
                df[f"{col}_lag1"] = df[col].shift(1)
                df[f"{col}_lag3"] = df[col].shift(3)
        excl = {"datetime","open","high","low","close","volume","hour","dow","month"}
        for col in [c for c in df.columns if c not in excl]:
            df[col] = df[col].shift(1)
        df = df.ffill().fillna(0)
        df.replace([np.inf,-np.inf], 0, inplace=True)
        warmup = max(10, min(80, len(df) // 8))   # ★ exact notebook warmup
        df = df.iloc[warmup:].copy()
        thresh = int(len(df) * 0.3)
        df = df.dropna(axis=1, thresh=thresh)
        df = df.ffill().fillna(0)
        df.replace([np.inf,-np.inf], 0, inplace=True)
        ex2 = {"datetime","open","high","low","close","volume",
               "future_close","pct_change","target"}
        self.feature_columns = [c for c in df.columns if c not in ex2]
        return df


# Fibonacci tolerance for harmonic patterns
FIB_TOL = 0.10

class ClassicFEAUD(_ClassicFEBase):
    """
    Classic FE for AUD/USD.
    Exact replica of PatternFeatureEngineerAUD from AUD_USD_classic.ipynb
    """
    PIP = 0.0001

    def add_base_features(self, df):
        df = df.copy()
        df = super().add_base_features(df)
        c, h, l, o, v = (df['close'], df['high'], df['low'], df['open'], df['volume'])
        n = len(df)

        p5   = min(5,   max(2, n // 20))
        p14  = min(14,  max(3, n // 8))
        p20  = min(20,  max(4, n // 6))
        p50  = min(50,  max(6, n // 4))
        p100 = min(100, max(8, n // 3))
        p200 = min(200, max(10, n // 2))

        df['ema_5']   = c.ewm(span=p5,   adjust=False).mean()
        df['ema_20']  = c.ewm(span=p20,  adjust=False).mean()
        df['ema_50']  = c.ewm(span=p50,  adjust=False).mean()
        df['ema_100'] = c.ewm(span=p100, adjust=False).mean()
        df['ema_200'] = c.ewm(span=p200, adjust=False).mean()
        # ★ Dynamic EMAs — exact spans computed same way as training
        # Training used n//3 for a medium EMA; we add common values
        for _span in [120, 150, 163, 165, 180]:
            _s = min(_span, max(5, len(df) // 3))
            df[f'ema_{_span}'] = c.ewm(span=_s, adjust=False).mean()
        df['trend']         = np.sign(df['ema_20'] - df['ema_50'])
        df['trend_20_100']  = np.sign(df['ema_20'] - df['ema_100'])

        c_s = c.shift(1)
        tr  = pd.concat([h-l, (h-c_s).abs(), (l-c_s).abs()], axis=1).max(axis=1)
        df['atr']            = tr.rolling(p14).mean()
        df['atr_pct']        = df['atr'] / (c + 1e-9)
        df['atr_normalized'] = df['atr'] / (df['atr'].rolling(p50).mean() + 1e-9)

        delta = c.diff()
        ag = delta.clip(lower=0).rolling(p14).mean()
        al = (-delta.clip(upper=0)).rolling(p14).mean().clip(lower=1e-9)
        df['rsi']       = 100 - (100 / (1 + ag / al))
        df['rsi_slope'] = df['rsi'].diff(3)
        rsi_roll = df['rsi'].rolling(p14)
        df['stoch_rsi'] = (df['rsi'] - rsi_roll.min()) / (rsi_roll.max() - rsi_roll.min() + 1e-9)

        ema12 = c.ewm(span=min(12,max(3,n//8)),adjust=False).mean()
        ema26 = c.ewm(span=min(26,max(5,n//5)),adjust=False).mean()
        df['macd']       = ema12 - ema26
        df['macd_sig']   = df['macd'].ewm(span=min(9,max(3,n//10)),adjust=False).mean()
        df['macd_hist']  = df['macd'] - df['macd_sig']
        df['macd_cross'] = np.sign(df['macd_hist']).diff()

        sma20 = c.rolling(p20).mean(); std20 = c.rolling(p20).std()
        df['bb_upper']   = sma20 + 2*std20
        df['bb_lower']   = sma20 - 2*std20
        df['bb_mid']     = sma20
        df['bb_pctb']    = (c-df['bb_lower'])/(df['bb_upper']-df['bb_lower']+1e-9)
        df['bb_width']   = (df['bb_upper']-df['bb_lower'])/(sma20+1e-9)
        df['bb_squeeze'] = (df['bb_width'] < df['bb_width'].rolling(p50).mean()*0.75).astype(float)

        typ_p  = (h+l+c)/3; raw_mf = typ_p*v
        mf_dir = np.where(typ_p>typ_p.shift(1),1,-1)
        pos_mf = (raw_mf*(mf_dir>0)).rolling(p14).sum()
        neg_mf = (raw_mf*(mf_dir<0)).rolling(p14).sum()
        df['mfi'] = 100-(100/(1+pos_mf/(neg_mf+1e-9)))

        ccw = min(20,max(5,n//6)); mean_tp = typ_p.rolling(ccw).mean()
        mean_dev = (typ_p-mean_tp).abs().rolling(ccw).mean()
        df['cci'] = (typ_p-mean_tp)/(0.015*mean_dev+1e-9)

        vol_ma = v.rolling(p20).mean().shift(1).fillna(v.rolling(p20).mean())
        df['vol_ratio'] = v/(vol_ma+1e-9)
        df['vol_surge'] = (df['vol_ratio']>2.0).astype(float)
        df['vol_trend'] = v.rolling(p5).mean()/(v.rolling(p20).mean()+1e-9)

        vwap_w = min(200,max(5,n//3))
        df['vwap']       = ((typ_p*v).rolling(vwap_w,min_periods=1).sum()
                           /(v.rolling(vwap_w,min_periods=1).sum()+1e-9))
        df['dist_vwap']  = (c-df['vwap'])/(df['atr']+1e-9)
        df['above_vwap'] = (c>df['vwap']).astype(float)

        obv = (np.sign(c.diff())*v).fillna(0).cumsum()
        s5  = min(5,max(1,n//15))
        df['obv_slope']  = obv.diff(s5)/(obv.shift(s5).abs()+1e-9)
        df['obv_ma']     = obv.rolling(p20).mean()
        df['obv_signal'] = np.sign(obv-df['obv_ma'])

        df['returns']    = c.pct_change()
        df['returns_5']  = c.pct_change(5)
        df['returns_10'] = c.pct_change(10)
        df['volatility'] = df['returns'].rolling(p20).std()
        df['vol_of_vol'] = df['volatility'].rolling(p20).std()

        df['body_pct']           = (c-o).abs()/(h-l+1e-9)
        df['upper_wick']         = (h-c.clip(upper=o))/(h-l+1e-9)
        df['lower_wick']         = (c.clip(lower=o)-l)/(h-l+1e-9)
        df['body_size_ma']       = df['body_pct'].rolling(p20).mean()
        df['wick_ratio']         = (df['upper_wick']+df['lower_wick'])/(df['body_pct']+1e-9)
        df['is_bullish_candle']  = (c>o).astype(float)
        df['candle_range_ratio'] = (h-l)/(df['atr']+1e-9)

        high_n = h.rolling(p50).max(); low_n = l.rolling(p50).min()
        df['price_position'] = (c-low_n)/(high_n-low_n+1e-9)
        df['near_high_50']   = (c>high_n*0.98).astype(float)
        df['near_low_50']    = (c<low_n*1.02).astype(float)

        df['hour']      = df['datetime'].dt.hour
        df['dow']       = df['datetime'].dt.dayofweek
        df['month']     = df['datetime'].dt.month
        df['hour_sin']  = np.sin(2*np.pi*df['hour']/24)
        df['hour_cos']  = np.cos(2*np.pi*df['hour']/24)
        df['dow_sin']   = np.sin(2*np.pi*df['dow']/5)
        df['month_sin'] = np.sin(2*np.pi*df['month']/12)

        df['is_sydney']    = (((df['hour']>=21)|(df['hour']<6))).astype(float)
        df['is_tokyo']     = ((df['hour']>=0)&(df['hour']<9)).astype(float)
        df['is_asia']      = (((df['hour']>=21)|(df['hour']<9))).astype(float)
        df['is_asian']     = df['is_asia'].copy()  # alias for JPY models
        df['is_london']    = ((df['hour']>=7)&(df['hour']<=16)).astype(float)
        df['is_ny']        = ((df['hour']>=13)&(df['hour']<=22)).astype(float)
        df['is_overlap']   = ((df['hour']>=13)&(df['hour']<=16)).astype(float)
        df['is_asia_open'] = ((df['hour']>=21)|(df['hour']<=2)).astype(float)
        df['is_rba_day']   = (df['dow']==1).astype(float)

        sr_w = min(p50,max(5,n//4))
        res  = h.shift(1).rolling(sr_w,min_periods=1).max()
        sup  = l.shift(1).rolling(sr_w,min_periods=1).min()
        df['dist_to_resistance'] = (res-c)/(df['atr']+1e-9)
        df['dist_to_support']    = (c-sup)/(df['atr']+1e-9)
        df['near_breakout']      = ((df['dist_to_resistance']<0.5)|(df['dist_to_support']<0.5)).astype(float)
        df['sr_position']        = (c-sup)/(res-sup+1e-9)

        vol_rank = df['atr'].rolling(min(100,max(10,n//3)),min_periods=5).rank(pct=True)
        df['vol_regime'] = np.select([vol_rank<0.33,vol_rank>0.66],[0,2],default=1)

        df['momentum_score'] = (
            (df['rsi']-50)/50
            + df['macd_hist'].clip(-0.01,0.01)/0.01
            + (df['bb_pctb']-0.5)
        )/3

        kc_ema = c.ewm(span=p20,adjust=False).mean()
        df['kc_upper'] = kc_ema+2*df['atr']; df['kc_lower'] = kc_ema-2*df['atr']
        df['kc_pctk']  = (c-df['kc_lower'])/(df['kc_upper']-df['kc_lower']+1e-9)
        df['squeeze_momentum'] = (df['bb_width']<(df['kc_upper']-df['kc_lower'])/(kc_ema+1e-9)).astype(float)

        hw = h.rolling(p14).max(); lw = l.rolling(p14).min()
        df['williams_r'] = (hw-c)/(hw-lw+1e-9)*-100
        df['stoch_k']    = (c-lw)/(hw-lw+1e-9)*100
        df['stoch_d']    = df['stoch_k'].rolling(3).mean()

        df['trend_consistency'] = (df['ema_5']>df['ema_20']).rolling(p14).mean()
        df['mom_3']  = c.pct_change(3); df['mom_5']  = c.pct_change(5)
        df['mom_10'] = c.pct_change(10); df['mom_divergence'] = df['mom_5']-df['mom_10']

        bull_mask = (c>o).astype(float)
        df['bull_sequence'] = bull_mask.rolling(5).sum()/5
        df['bear_sequence'] = (1-bull_mask).rolling(5).sum()/5
        df['rr_potential']  = df['atr']*3.0/(df['atr']*1.5+1e-9)

        df['risk_proxy'] = (
            (df['rsi']>55).astype(float)
            +(df['trend']>0).astype(float)
            +(df['vol_ratio']>1.0).astype(float)
        )/3
        df['commodity_momentum'] = df['returns_5'].rolling(5).mean()

        # ★ COMPUTED DERIVED FEATURES — training notebook v2.5+ (35 extra cols)
        df['rsi_overbought']     = (df['rsi'] > 70).astype(float)
        df['rsi_oversold']       = (df['rsi'] < 30).astype(float)
        df['rsi_neutral']        = ((df['rsi'] >= 40) & (df['rsi'] <= 60)).astype(float)
        df['rsi_bullish']        = ((df['rsi'] > 50) & (df['rsi'] <= 70)).astype(float)
        df['rsi_bearish']        = ((df['rsi'] < 50) & (df['rsi'] >= 30)).astype(float)

        df['macd_increasing']    = (df['macd_hist'] > df['macd_hist'].shift(1)).astype(float)
        df['macd_strong']        = (df['macd_hist'].abs() > df['macd_hist'].abs().rolling(p20).mean()).astype(float)
        df['macd_positive']      = (df['macd_hist'] > 0).astype(float)
        df['macd_cross_up']      = ((df['macd_hist'] > 0) & (df['macd_hist'].shift(1) <= 0)).astype(float)
        df['macd_cross_down']    = ((df['macd_hist'] < 0) & (df['macd_hist'].shift(1) >= 0)).astype(float)

        df['bb_expanding']       = (df['bb_width'] > df['bb_width'].shift(1)).astype(float)
        df['bb_contracting']     = (df['bb_width'] < df['bb_width'].shift(1)).astype(float)
        df['bb_overbought']      = (df['bb_pctb'] > 0.9).astype(float)
        df['bb_oversold_bb']     = (df['bb_pctb'] < 0.1).astype(float)
        df['bb_mid_cross_up']    = ((c > df['bb_mid']) & (c.shift(1) <= df['bb_mid'])).astype(float)

        vol_ma_q                 = df['vol_ratio'].rolling(p50).mean()
        df['vol_quality']        = (df['vol_ratio'] > vol_ma_q).astype(float)
        df['vol_increasing']     = (df['vol_ratio'] > df['vol_ratio'].shift(1)).astype(float)
        df['vol_high']           = (df['vol_ratio'] > 1.5).astype(float)
        df['vol_low']            = (df['vol_ratio'] < 0.7).astype(float)

        df['ema_alignment']      = ((df['ema_5']>df['ema_20'])&(df['ema_20']>df['ema_50'])&(df['ema_50']>df['ema_200'])).astype(float)
        df['ema_bear_align']     = ((df['ema_5']<df['ema_20'])&(df['ema_20']<df['ema_50'])&(df['ema_50']<df['ema_200'])).astype(float)
        df['ema_5_cross_20_up']  = ((df['ema_5']>df['ema_20'])&(df['ema_5'].shift(1)<=df['ema_20'].shift(1))).astype(float)
        df['ema_5_cross_20_dn']  = ((df['ema_5']<df['ema_20'])&(df['ema_5'].shift(1)>=df['ema_20'].shift(1))).astype(float)
        df['price_above_all_ema']= ((c>df['ema_5'])&(c>df['ema_20'])&(c>df['ema_50'])&(c>df['ema_200'])).astype(float)

        atr_ma                   = df['atr'].rolling(p20).mean()
        df['atr_expansion']      = (df['atr'] > atr_ma * 1.2).astype(float)
        df['atr_contraction']    = (df['atr'] < atr_ma * 0.8).astype(float)
        df['atr_extreme']        = (df['atr'] > atr_ma * 2.0).astype(float)

        df['momentum_positive']  = (df['momentum_score'] > 0).astype(float)
        df['momentum_strong']    = (df['momentum_score'].abs() > 0.3).astype(float)
        df['price_acceleration'] = c.diff().diff()
        df['trend_up']           = (df['trend'] > 0).astype(float)
        df['trend_down']         = (df['trend'] < 0).astype(float)

        df['big_candle']         = (df['body_pct'] > df['body_pct'].rolling(p20).mean()*1.5).astype(float)
        df['small_candle']       = (df['body_pct'] < df['body_pct'].rolling(p20).mean()*0.5).astype(float)
        df['bullish_candle']     = (c > o).astype(float)
        df['bearish_candle']     = (c < o).astype(float)

        # ★ COMPOSITE / MULTI-CONFIRM FEATURES (notebook v3+)
        df['candle_quality']      = (df['body_pct'] * df['vol_ratio']).clip(0, 3)
        df['asia_momentum']       = df['returns_5'] * df['is_asia']
        df['asia_vol_ratio']      = df['vol_ratio'] * df['is_asia']
        df['sydney_momentum']     = df['returns_5'] * df['is_sydney']

        # Multi-confirm signals
        bull_conf = (
            (df['rsi'] > 50).astype(float)
            + (df['macd_hist'] > 0).astype(float)
            + (df['bb_pctb'] > 0.5).astype(float)
            + (df['trend'] > 0).astype(float)
            + (df['vol_ratio'] > 1.0).astype(float)
        )
        bear_conf = (
            (df['rsi'] < 50).astype(float)
            + (df['macd_hist'] < 0).astype(float)
            + (df['bb_pctb'] < 0.5).astype(float)
            + (df['trend'] < 0).astype(float)
            + (df['vol_ratio'] > 1.0).astype(float)
        )
        df['multi_confirm_bull']  = bull_conf / 5.0
        df['multi_confirm_bear']  = bear_conf / 5.0
        df['multi_confirm_score'] = (bull_conf - bear_conf) / 5.0

        # Regime composite
        df['trending_strong']     = ((df['vol_regime'] == 2) & (df['trend'] != 0)).astype(float)
        df['ranging_low_vol']     = ((df['vol_regime'] == 0)).astype(float)
        df['breakout_signal']     = (df['near_breakout'] * df['vol_surge']).clip(0, 1)
        df['momentum_quality']    = (df['momentum_score'].abs() * df['vol_ratio']).clip(0, 3)
        df['rr_quality']          = (df['rr_potential'] * df['multi_confirm_bull']).clip(0, 3)

        # Price action composite
        df['clean_trend_up']      = ((df['trend_consistency'] > 0.7) & (df['trend'] > 0)).astype(float)
        df['clean_trend_down']    = ((df['trend_consistency'] > 0.7) & (df['trend'] < 0)).astype(float)
        df['ema_fan_bull']        = ((df['ema_5'] > df['ema_20']) & (df['ema_20'] > df['ema_50']) & (df['ema_50'] > df['ema_100'])).astype(float)
        df['ema_fan_bear']        = ((df['ema_5'] < df['ema_20']) & (df['ema_20'] < df['ema_50']) & (df['ema_50'] < df['ema_100'])).astype(float)
        df['near_key_level']      = ((df['dist_to_resistance'] < 1.0) | (df['dist_to_support'] < 1.0)).astype(float)

        # Session quality
        df['london_quality']      = (df['is_london'] * df['vol_ratio']).clip(0, 3)
        df['ny_quality']          = (df['is_ny'] * df['vol_ratio']).clip(0, 3)
        df['overlap_quality']     = (df['is_overlap'] * df['vol_ratio']).clip(0, 3)

        # Volatility quality
        df['vol_regime_bull']     = ((df['vol_regime'] > 0) & (df['trend'] > 0)).astype(float)
        df['vol_regime_bear']     = ((df['vol_regime'] > 0) & (df['trend'] < 0)).astype(float)
        df['vol_expansion_bull']  = (df['atr_expansion'] * (df['trend'] > 0).astype(float))
        df['vol_expansion_bear']  = (df['atr_expansion'] * (df['trend'] < 0).astype(float))
        df['high_vol_trend']      = (df['atr_extreme'] * (df['trend'] != 0).astype(float))

        # ★ SEQUENCE / MOMENTUM FEATURES (notebook v3.5)
        bull_bar = (c > o).astype(float)
        bear_bar = (c < o).astype(float)
        # Consecutive bull/bear bars
        bull_run = bull_bar.rolling(5).sum()
        bear_run = bear_bar.rolling(5).sum()
        df['consec_bull_bars']     = bull_run
        df['consec_bear_bars']     = bear_run
        df['consec_bull_3']        = (bull_run >= 3).astype(float)
        df['consec_bear_3']        = (bear_run >= 3).astype(float)

        # Price vs EMA percentage distance
        df['price_vs_ema20_pct']   = (c - df['ema_20']) / (df['ema_20'] + 1e-9)
        df['price_vs_ema50_pct']   = (c - df['ema_50']) / (df['ema_50'] + 1e-9)
        df['price_vs_ema100_pct']  = (c - df['ema_100']) / (df['ema_100'] + 1e-9)
        df['price_vs_ema200_pct']  = (c - df['ema_200']) / (df['ema_200'] + 1e-9)

        # ADX direction
        df['adx_rising']           = (df['adx'] > df['adx'].shift(3)).astype(float)
        df['adx_falling']          = (df['adx'] < df['adx'].shift(3)).astype(float)
        df['adx_strong']           = (df['adx'] > 25).astype(float)
        df['adx_very_strong']      = (df['adx'] > 40).astype(float)
        df['adx_weak']             = (df['adx'] < 20).astype(float)

        # RSI momentum
        df['rsi_rising']           = (df['rsi'] > df['rsi'].shift(3)).astype(float)
        df['rsi_falling']          = (df['rsi'] < df['rsi'].shift(3)).astype(float)
        df['rsi_above_50']         = (df['rsi'] > 50).astype(float)

        # Price position vs range
        hw20 = df['high'].rolling(p20).max(); lw20 = df['low'].rolling(p20).min()
        df['price_position_20']    = (c - lw20) / (hw20 - lw20 + 1e-9)
        df['near_20bar_high']      = (c > hw20 * 0.99).astype(float)
        df['near_20bar_low']       = (c < lw20 * 1.01).astype(float)

        # Candle body analysis
        avg_body = df['body_pct'].rolling(p20).mean()
        df['body_above_avg']       = (df['body_pct'] > avg_body).astype(float)
        df['strong_bull_candle']   = ((c > o) & (df['body_pct'] > avg_body * 1.5)).astype(float)
        df['strong_bear_candle']   = ((c < o) & (df['body_pct'] > avg_body * 1.5)).astype(float)

        # Volatility percentile
        df['vol_pct_rank']         = df['atr'].rolling(min(100, max(10, n//3)), min_periods=5).rank(pct=True)
        df['in_low_vol_zone']      = (df['vol_pct_rank'] < 0.25).astype(float)
        df['in_high_vol_zone']     = (df['vol_pct_rank'] > 0.75).astype(float)

        # VWAP signals
        df['above_vwap_bull']      = ((df['above_vwap'] == 1) & (df['trend'] > 0)).astype(float)
        df['below_vwap_bear']      = ((df['above_vwap'] == 0) & (df['trend'] < 0)).astype(float)
        df['vwap_cross_up']        = ((df['above_vwap'] == 1) & (df['above_vwap'].shift(1) == 0)).astype(float)
        df['vwap_cross_down']      = ((df['above_vwap'] == 0) & (df['above_vwap'].shift(1) == 1)).astype(float)
        df = self.add_order_flow(df)
        return df

    def add_regime_features(self, df):
        df = df.copy(); n = len(df)
        hi, lo, cl = df['high'], df['low'], df['close']
        up   = hi.diff(); down = -lo.diff()
        pdm  = np.where((up>down)&(up>0), up, 0.0)
        ndm  = np.where((down>up)&(down>0), down, 0.0)
        tr   = pd.concat([(hi-lo),(hi-cl.shift()).abs(),(lo-cl.shift()).abs()],axis=1).max(axis=1)
        p14  = min(14,max(3,n//6))
        atr14 = tr.ewm(span=p14,adjust=False).mean()
        pdi14 = pd.Series(pdm,index=df.index).ewm(span=p14,adjust=False).mean()/(atr14+1e-9)*100
        ndi14 = pd.Series(ndm,index=df.index).ewm(span=p14,adjust=False).mean()/(atr14+1e-9)*100
        dx    = ((pdi14-ndi14).abs()/(pdi14+ndi14+1e-9)*100)
        df['adx']      = dx.ewm(span=p14,adjust=False).mean()
        df['pdi']      = pdi14; df['ndi'] = ndi14; df['di_diff'] = pdi14-ndi14
        vol_win  = min(100,max(10,n//3))
        atr_rank = df['atr'].rolling(vol_win,min_periods=5).rank(pct=True)
        df['volatility_regime'] = np.select([atr_rank<0.33,atr_rank>0.66],[0,2],default=1)
        df['trend_strength']    = df['adx']/50.0
        df['market_regime']     = (df['adx']>20).astype(float)
        df['trending_market']   = (df['adx']>25).astype(float)
        df['ranging_market']    = (df['adx']<20).astype(float)
        return df

    def add_order_flow(self, df):
        df = df.copy(); n = len(df)
        cmf_win = min(21,max(5,n//8))
        mfv = (((df['close']-df['low'])-(df['high']-df['close']))
               /(df['high']-df['low']+1e-9)*df['volume'])
        df['cmf']         = mfv.rolling(cmf_win).sum()/(df['volume'].rolling(cmf_win).sum()+1e-9)
        df['cmf_signal']  = np.sign(df['cmf'])
        df['buy_pressure']  = (df['close']-df['low'])/(df['high']-df['low']+1e-9)
        df['sell_pressure'] = (df['high']-df['close'])/(df['high']-df['low']+1e-9)
        df['pressure_diff'] = df['buy_pressure']-df['sell_pressure']
        # ★ إضافة الـ Moving Averages (اللي كانت ناقصة)
        df['buy_pressure_ma']   = df['buy_pressure'].rolling(14, min_periods=1).mean()
        df['sell_pressure_ma']  = df['sell_pressure'].rolling(14, min_periods=1).mean()
        df['pressure_trend']    = (df['buy_pressure_ma'] > df['sell_pressure_ma']).astype(float)
        
        # Strength combos
        df['bull_strength_combo'] = (df['buy_pressure'] * df['vol_ratio']).clip(0, 3)
        df['bear_strength_combo'] = (df['sell_pressure'] * df['vol_ratio']).clip(0, 3)
        
        # CMF
        mfv = (((df['close']-df['low'])-(df['high']-df['close'])) / 
               (df['high']-df['low']+1e-9) * df['volume'])
        df['cmf'] = mfv.rolling(cmf_win).sum() / (df['volume'].rolling(cmf_win).sum() + 1e-9)
        df['cmf_signal'] = np.sign(df['cmf'])
        return df

    def detect_classic_patterns(self, df, window=20, zigzag_pct=0.01, max_age=20, confirmation_bars=2):
        df = df.copy(); n=len(df)
        hi=df['high'].values; lo=df['low'].values; cl=df['close'].values; vl=df['volume'].values
        cols = ['hs_pattern','hs_direction','hs_strength','hs_valid',
                'double_pattern','double_direction','double_strength','double_valid',
                'triple_pattern','triple_direction','triple_strength','triple_valid',
                'triangle_pattern','triangle_direction','triangle_strength',
                'flag_pattern','flag_direction','flag_strength',
                'wedge_pattern','wedge_direction','wedge_strength',
                'channel_pattern','channel_direction','channel_strength',
                'cup_handle_pattern','cup_handle_strength','cup_handle_valid',
                'rectangle_pattern','rectangle_direction','rectangle_strength',
                'pattern_age','pattern_volume_confirm','pattern_intensity']
        for col in cols: df[col]=0.0
        vol_s  = pd.Series(vl)
        vol_ma = (vol_s.rolling(20,min_periods=3).mean().shift(1)
                  .fillna(vol_s.rolling(20,min_periods=3).mean()).values)
        atr_v  = df['atr'].values
        hi_idx,lo_idx = zigzag_swings(df['high'],df['low'],pct_thresh=zigzag_pct,confirmation_bars=confirmation_bars)
        swings = sorted([{'idx':i,'price':hi[i],'type':'H'} for i in hi_idx]
                       +[{'idx':i,'price':lo[i],'type':'L'} for i in lo_idx],key=lambda x:x['idx'])

        for si in range(2,len(swings)):
            pts=swings[:si+1]; i=pts[-1]['idx']
            if i>=n or i+1>=n: continue
            a=max(atr_v[i],1e-9); types=[p['type'] for p in pts]; prices=[p['price'] for p in pts]
            vc=float(vl[i]/(vol_ma[i]+1e-9)>1.2)

            if len(pts)>=5:
                t5=types[-5:]; p5=prices[-5:]
                if t5==['H','L','H','L','H']:
                    sh_l,nk_l,head,nk_r,sh_r=p5; neck=(nk_l+nk_r)/2
                    if head>sh_l*1.002 and head>sh_r*1.002:
                        s=min(1.0,(head-max(sh_l,sh_r))/(a*2))*(1.3 if vc else 0.9)
                        df.at[i,'hs_pattern']=1.0;df.at[i,'hs_direction']=-1.0;df.at[i,'hs_strength']=min(1.0,s);df.at[i,'hs_valid']=float(cl[i]<neck)
                elif t5==['L','H','L','H','L']:
                    sh_l,nk_l,head,nk_r,sh_r=p5; neck=(nk_l+nk_r)/2
                    if head<sh_l*0.998 and head<sh_r*0.998:
                        s=min(1.0,(min(sh_l,sh_r)-head)/(a*2))*(1.3 if vc else 0.9)
                        df.at[i,'hs_pattern']=1.0;df.at[i,'hs_direction']=1.0;df.at[i,'hs_strength']=min(1.0,s);df.at[i,'hs_valid']=float(cl[i]>neck)

            if len(pts)>=3:
                t3=types[-3:]; p3=prices[-3:]
                if t3==['H','L','H']:
                    h1,valley,h2=p3
                    if abs(h1-h2)/a<2.0:
                        s=(1.0-abs(h1-h2)/(a*2.0+1e-9))*(1.2 if vc else 0.9)
                        df.at[i,'double_pattern']=1.0;df.at[i,'double_direction']=-1.0;df.at[i,'double_strength']=min(1.0,s);df.at[i,'double_valid']=float(cl[i]<valley)
                elif t3==['L','H','L']:
                    l1,peak,l2=p3
                    if abs(l1-l2)/a<2.0:
                        s=(1.0-abs(l1-l2)/(a*2.0+1e-9))*(1.2 if vc else 0.9)
                        df.at[i,'double_pattern']=1.0;df.at[i,'double_direction']=1.0;df.at[i,'double_strength']=min(1.0,s);df.at[i,'double_valid']=float(cl[i]>peak)

            if len(pts)>=5:
                t5=types[-5:]; p5=prices[-5:]
                if t5==['H','L','H','L','H']:
                    h1,v1,h2,v2,h3=p5
                    if abs(h1-h2)/a<2.0 and abs(h2-h3)/a<2.0:
                        neck=min(v1,v2); s=max(0.0,1.0-(abs(h1-h2)+abs(h2-h3))/(a*4))*(1.2 if vc else 0.9)
                        df.at[i,'triple_pattern']=1.0;df.at[i,'triple_direction']=-1.0;df.at[i,'triple_strength']=min(1.0,s);df.at[i,'triple_valid']=float(cl[i]<neck)
                elif t5==['L','H','L','H','L']:
                    l1,p1,l2,p2,l3=p5
                    if abs(l1-l2)/a<2.0 and abs(l2-l3)/a<2.0:
                        neck=max(p1,p2); s=max(0.0,1.0-(abs(l1-l2)+abs(l2-l3))/(a*4))*(1.2 if vc else 0.9)
                        df.at[i,'triple_pattern']=1.0;df.at[i,'triple_direction']=1.0;df.at[i,'triple_strength']=min(1.0,s);df.at[i,'triple_valid']=float(cl[i]>neck)

            lh2=[p for p in pts if p['type']=='H'][-2:]; ll2=[p for p in pts if p['type']=='L'][-2:]
            if len(lh2)==2 and len(ll2)==2:
                h_dx=max(1,lh2[-1]['idx']-lh2[-2]['idx']); l_dx=max(1,ll2[-1]['idx']-ll2[-2]['idx'])
                h_sl=(lh2[-1]['price']-lh2[-2]['price'])/h_dx; l_sl=(ll2[-1]['price']-ll2[-2]['price'])/l_dx
                if h_sl<-1e-6 and l_sl>1e-6:
                    df.at[i,'triangle_pattern']=1.0;df.at[i,'triangle_direction']=0.0;df.at[i,'triangle_strength']=0.6*(1.1 if vc else 0.9)
                elif abs(h_sl)<1e-6 and l_sl>1e-6:
                    df.at[i,'triangle_pattern']=1.0;df.at[i,'triangle_direction']=1.0;df.at[i,'triangle_strength']=0.75*(1.2 if vc else 0.8)
                elif h_sl<-1e-6 and abs(l_sl)<1e-6:
                    df.at[i,'triangle_pattern']=1.0;df.at[i,'triangle_direction']=-1.0;df.at[i,'triangle_strength']=0.75*(1.2 if vc else 0.8)
                elif h_sl>1e-6 and l_sl>1e-6 and l_sl>h_sl:
                    df.at[i,'wedge_pattern']=1.0;df.at[i,'wedge_direction']=-1.0;df.at[i,'wedge_strength']=min(1.0,abs(l_sl-h_sl)/a*50*(1.2 if vc else 0.8))
                elif h_sl<-1e-6 and l_sl<-1e-6 and l_sl>h_sl:
                    df.at[i,'wedge_pattern']=1.0;df.at[i,'wedge_direction']=1.0;df.at[i,'wedge_strength']=min(1.0,abs(h_sl-l_sl)/a*50*(1.2 if vc else 0.8))
                sd=abs(h_sl-l_sl)/a
                if sd<0.5 and df.at[i,'triangle_pattern']==0 and df.at[i,'wedge_pattern']==0:
                    df.at[i,'channel_pattern']=1.0;df.at[i,'channel_direction']=(1.0 if h_sl>0 else (-1.0 if h_sl<0 else 0.0));df.at[i,'channel_strength']=max(0.0,1.0-sd)*(1.1 if vc else 0.9)

            if i>=window:
                pm=abs(cl[i]-cl[i-window])/a; rr=(max(hi[max(0,i-5):i+1])-min(lo[max(0,i-5):i+1]))/a
                if pm>3 and rr<2.5:
                    df.at[i,'flag_pattern']=1.0;df.at[i,'flag_direction']=1.0 if cl[i]>cl[i-window] else -1.0;df.at[i,'flag_strength']=min(1.0,pm/8)*(1.2 if vc else 0.8)

            if len(pts)>=3:
                t3=types[-3:]; p3=prices[-3:]
                if t3==['H','L','H']:
                    lhh,cup_l,rhh=p3; depth=(min(lhh,rhh)-cup_l)/a; rdiff=abs(lhh-rhh)/a
                    if depth>2 and rdiff<3 and cl[i]>cup_l*1.005:
                        rim=max(lhh,rhh); df.at[i,'cup_handle_pattern']=1.0;df.at[i,'cup_handle_strength']=min(1.0,depth/8)*(1.3 if vc else 0.8);df.at[i,'cup_handle_valid']=float(cl[i]>rim)

            l3h=[p['price'] for p in pts if p['type']=='H'][-3:]; l3l=[p['price'] for p in pts if p['type']=='L'][-3:]
            if len(l3h)==3 and len(l3l)==3:
                hs2=np.std(l3h); ls2=np.std(l3l); ha=np.mean(l3h); la=np.mean(l3l)
                if hs2/a<1.5 and ls2/a<1.5 and la<cl[i]<ha:
                    df.at[i,'rectangle_pattern']=1.0;df.at[i,'rectangle_direction']=0.0;df.at[i,'rectangle_strength']=max(0.0,1.0-(hs2+ls2)/(a*3+1e-9))
            df.at[i,'pattern_volume_confirm']=vc

        df['pattern_intensity']=(df['hs_pattern']*1.5+df['double_pattern']*1.2+df['triple_pattern']*1.3
                                 +df['triangle_pattern']*0.8+df['wedge_pattern']*0.9+df['flag_pattern']*1.0
                                 +df['channel_pattern']*0.6+df['cup_handle_pattern']*1.2+df['rectangle_pattern']*0.5)
        has_any=(df['hs_pattern']+df['double_pattern']+df['triple_pattern']+df['triangle_pattern']
                 +df['wedge_pattern']+df['flag_pattern']+df['channel_pattern']
                 +df['cup_handle_pattern']+df['rectangle_pattern'])>0
        count=999; bars=[]
        for v_ in has_any: count=0 if v_ else min(count+1,999); bars.append(count)
        df['pattern_age']=bars
        return df

    def detect_harmonic_patterns(self, df, zigzag_pct=0.01, confirmation_bars=2):
        df = df.copy(); n=len(df)
        for col in ['harmonic_pattern','harmonic_type','harmonic_direction',
                    'harmonic_strength','harmonic_prz','harmonic_prz_high',
                    'harmonic_prz_low','harmonic_valid']:
            df[col]=0.0
        PATS={
            'gartley':   {'AB_XA':(0.618,0.618),'BC_AB':(0.382,0.886),'CD_BC':(1.272,1.618),'AD_XA':(0.786,0.786),'sc':4,'prz_fib':0.786},
            'butterfly': {'AB_XA':(0.786,0.786),'BC_AB':(0.382,0.886),'CD_BC':(1.618,2.618),'AD_XA':(1.272,1.618),'sc':3,'prz_fib':1.272},
            'bat':       {'AB_XA':(0.382,0.500),'BC_AB':(0.382,0.886),'CD_BC':(1.618,2.618),'AD_XA':(0.886,0.886),'sc':3,'prz_fib':0.886},
            'crab':      {'AB_XA':(0.382,0.618),'BC_AB':(0.382,0.886),'CD_BC':(2.240,3.618),'AD_XA':(1.618,1.618),'sc':2,'prz_fib':1.618},
            'shark':     {'AB_XA':(0.446,0.618),'BC_AB':(1.130,1.618),'CD_BC':(0.886,1.130),'AD_XA':(0.886,1.130),'sc':2,'prz_fib':0.886},
            'cypher':    {'AB_XA':(0.382,0.618),'BC_AB':(1.130,1.414),'CD_BC':(0.786,0.786),'AD_XA':(0.786,0.786),'sc':2,'prz_fib':0.786},
        }
        hi_idx,lo_idx=zigzag_swings(df['high'],df['low'],pct_thresh=zigzag_pct,confirmation_bars=confirmation_bars)
        swings=sorted([{'idx':i,'price':df['high'].iloc[i],'type':'H'} for i in hi_idx]
                     +[{'idx':i,'price':df['low'].iloc[i],'type':'L'}  for i in lo_idx],key=lambda x:x['idx'])
        closes=df['close'].values
        t=FIB_TOL
        for idx in range(4,len(swings)):
            pts=swings[idx-4:idx+1]; types=[p['type'] for p in pts]; prices=[p['price'] for p in pts]; idxs=[p['idx'] for p in pts]
            Di=idxs[4]
            if Di>=n: continue
            is_bear=(types==['H','L','H','L','H']); is_bull=(types==['L','H','L','H','L'])
            if not(is_bear or is_bull): continue
            X,A,B,C,D=prices
            XA=abs(A-X);AB=abs(B-A);BC=abs(C-B);CD=abs(D-C);AD=abs(D-A)
            if any(v<1e-9 for v in [XA,AB,BC,CD]): continue
            ab_xa=XA/(AB+1e-9); bc_ab=AB/(BC+1e-9); cd_bc=BC/(CD+1e-9); ad_xa=XA/(AD+1e-9)
            for pn,r in PATS.items():
                la,ha=r['AB_XA']; lb,hb=r['BC_AB']; lc,hc=r['CD_BC']; ld,hd=r['AD_XA']
                if (la-t<=ab_xa<=ha+t and lb-t<=bc_ab<=hb+t and lc-t<=cd_bc<=hc+t and ld-t<=ad_xa<=hd+t):
                    acc=1.0-((abs(ab_xa-(la+ha)/2)/((ha-la)+0.01)+abs(bc_ab-(lb+hb)/2)/((hb-lb)+0.01)+abs(cd_bc-(lc+hc)/2)/((hc-lc)+0.01))/3)
                    prz_c=(X+(A-X)*r['prz_fib'] if is_bull else X-(X-A)*r['prz_fib'])
                    atr_d=max(df['atr'].iloc[Di],1e-9)
                    df.at[Di,'harmonic_pattern']=1.0; df.at[Di,'harmonic_type']=float(r['sc'])
                    df.at[Di,'harmonic_direction']=-1.0 if is_bear else 1.0
                    df.at[Di,'harmonic_strength']=max(0.0,min(1.0,acc))
                    df.at[Di,'harmonic_prz']=1.0
                    df.at[Di,'harmonic_prz_high']=prz_c+atr_d*0.5
                    df.at[Di,'harmonic_prz_low']=prz_c-atr_d*0.5
                    df.at[Di,'harmonic_valid']=float((prz_c-atr_d*0.5)<=closes[Di]<=(prz_c+atr_d*0.5))
                    break
        return df

    def detect_elliott_wave(self, df, zigzag_pct=0.01, confirmation_bars=2):
        df=df.copy(); n=len(df)
        ew_cols=['elliott_impulse','elliott_wave_num','elliott_corrective',
                 'elliott_wave3','elliott_bullish','elliott_strength',
                 'elliott_extended_w3','elliott_diagonal','elliott_valid',
                 'elliott_w1_len','elliott_w3_len','elliott_w5_len']
        for col in ew_cols: df[col]=0.0
        hi_idx,lo_idx=zigzag_swings(df['high'],df['low'],pct_thresh=zigzag_pct,confirmation_bars=confirmation_bars)
        swings=sorted([{'idx':i,'price':df['high'].iloc[i],'type':'H'} for i in hi_idx]
                     +[{'idx':i,'price':df['low'].iloc[i],'type':'L'}  for i in lo_idx],key=lambda x:x['idx'])
        atr=df['atr'].values
        for idx in range(4,len(swings)):
            pts=swings[idx-4:idx+1]; types=[p['type'] for p in pts]; prices=[p['price'] for p in pts]; idxs=[p['idx'] for p in pts]
            if types==['L','H','L','H','L']:
                w0,w1,w2,w3,w4=prices; l1=w1-w0; l2=w1-w2; l3=w3-w2; l4=w3-w4; l5=abs(prices[4]-w4)
                valid=(l1>0 and l3>0 and w2>w0 and w4>w1 and l3>=l1*0.8 and 0.236<=(l2/(l1+1e-9))<=0.886)
                if valid:
                    ext=l3>l1*1.618; w4_r=l4/(l3+1e-9); alt=not((l2/(l1+1e-9))>0.5 and w4_r>0.5)
                    qb=1.0+(0.20 if ext else 0)+(0.15 if alt else 0)
                    ci=idxs[-1]
                    if ci<n:
                        ai=max(atr[ci],1e-9)
                        df.at[ci,'elliott_impulse']=1.0; df.at[ci,'elliott_bullish']=1.0
                        df.at[ci,'elliott_valid']=1.0;   df.at[ci,'elliott_wave_num']=5.0
                        df.at[ci,'elliott_strength']=min(1.0,l3/(ai*5)*qb)
                        df.at[ci,'elliott_w1_len']=l1/ai; df.at[ci,'elliott_w3_len']=l3/ai; df.at[ci,'elliott_w5_len']=l5/ai
        return df

    def add_pattern_meta(self, df, max_age=20):
        df=df.copy()
        def _s(col,w=1.0,vcol=None):
            base=df[col].fillna(0) if col in df.columns else pd.Series(0.0,index=df.index)
            if vcol:
                vv=df[vcol].fillna(0) if vcol in df.columns else pd.Series(1.0,index=df.index)
                return base*w*vv
            return base*w
        pcols=['hs_pattern','double_pattern','triple_pattern','triangle_pattern',
               'flag_pattern','wedge_pattern','channel_pattern',
               'cup_handle_pattern','rectangle_pattern',
               'harmonic_pattern','elliott_impulse','elliott_corrective']
        df['pattern_count']=df[[c for c in pcols if c in df.columns]].clip(0,1).sum(axis=1)
        ew3  = df['elliott_wave3'].clip(0,1)       if 'elliott_wave3'       in df.columns else pd.Series(0.0,index=df.index)
        ewx3 = df['elliott_extended_w3'].clip(0,1) if 'elliott_extended_w3' in df.columns else pd.Series(0.0,index=df.index)
        df['pattern_cluster']=(_s('harmonic_pattern')+_s('hs_pattern')+_s('double_pattern')+_s('triple_pattern')+ew3+ewx3)
        d_mean=df[[c for c in ['hs_direction','double_direction','triple_direction','harmonic_direction'] if c in df.columns]].mean(axis=1).abs()
        df['cluster_boost']=(df['pattern_cluster']*(1.0+d_mean)).fillna(df['pattern_cluster'])
        df['strong_cluster']=(df['cluster_boost']>=1.5).astype(float)
        df['pattern_quality']=(
            _s('harmonic_strength',3.0,'harmonic_valid')+_s('hs_strength',2.5,'hs_valid')
            +_s('elliott_strength',2.0,'elliott_valid')+_s('triple_strength',1.8,'triple_valid')
            +_s('cup_handle_strength',1.6,'cup_handle_valid')+_s('double_strength',1.4,'double_valid')
            +_s('triangle_strength',1.2)+_s('flag_strength',1.0)+_s('wedge_strength',1.0)
            +_s('channel_strength',0.8)+_s('rectangle_strength',0.5)
        )
        qmax=df['pattern_quality'].max(); df['pattern_quality']=df['pattern_quality']/(qmax+1e-9)
        vcols=[c for c in ['hs_valid','double_valid','triple_valid','cup_handle_valid','harmonic_valid','elliott_valid'] if c in df.columns]
        df['pattern_valid']=((df[vcols].sum(axis=1)>0).astype(float) if vcols else pd.Series(0.0,index=df.index))
        dcols=[c for c in ['hs_direction','double_direction','triple_direction','triangle_direction','harmonic_direction','elliott_bullish'] if c in df.columns]
        df['direction_consensus']=df[dcols].mean(axis=1) if dcols else 0.0
        df['bars_since_pattern']=df['pattern_age']; df['pattern_freshness']=1.0/(df['bars_since_pattern']+1)
        df['pattern_expired']=(df['pattern_age']>max_age).astype(float)
        htf_trend_col=df['htf_trend'] if 'htf_trend' in df.columns else pd.Series(0,index=df.index)
        df['pattern_htf_aligned']=(((df['direction_consensus']>0)&(htf_trend_col>0))|((df['direction_consensus']<0)&(htf_trend_col<0))).astype(float)
        df['pattern_with_volume']=((df['pattern_count']>=1)&(df['pattern_volume_confirm']==1)).astype(float) if 'pattern_volume_confirm' in df.columns else 0.0
        df['pattern_score']=(df['pattern_quality']*df['pattern_freshness']
                             *(1.0+df['pattern_htf_aligned']*0.5)*(1.0+df['pattern_with_volume']*0.3)*(1.0+df['pattern_valid']*0.4))
        if 'harmonic_prz_high' in df.columns:
            prz_h=df['harmonic_prz_high'].shift(1).fillna(0.0); prz_l=df['harmonic_prz_low'].shift(1).fillna(0.0)
            df['in_prz']=((df['close']>=prz_l)&(df['close']<=prz_h)&(prz_h>0)).astype(float)
            df['dist_to_prz']=(df['close']-(prz_h+prz_l)/2).abs()/(df['atr']+1e-9)
        else:
            df['in_prz']=0.0; df['dist_to_prz']=0.0
        return df

    def add_htf_trend(self, df, htf_resample=None):
        df=df.copy()
        htf_cols=['htf_trend','htf_ema_slope','htf_rsi','htf_above_ema200',
                  'htf_volatility','htf_dist_ema20','htf_momentum','htf_vol_regime']
        for col in htf_cols: df[col]=0.0
        if htf_resample is None: return df
        try:
            df_s=df.sort_values('datetime').reset_index(drop=True)
            htf=(df_s.set_index('datetime').resample(htf_resample)
                 .agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'})
                 .dropna().reset_index())
            if 'datetime' not in htf.columns: htf=htf.rename(columns={htf.columns[0]:'datetime'})
            htf['datetime']=pd.to_datetime(htf['datetime'])
            if len(htf)<5: return df
            c_h=htf['close']; nh=len(htf)
            sp20=min(20,max(4,nh//5)); sp50=min(50,max(5,nh//4)); sp200=min(200,max(10,nh//2))
            htf['e20']=c_h.ewm(span=sp20,adjust=False).mean()
            htf['e50']=c_h.ewm(span=sp50,adjust=False).mean()
            htf['e200']=c_h.ewm(span=sp200,adjust=False).mean()
            htf['htf_trend']=np.sign(htf['e50']-htf['e200'])
            htf['htf_ema_slope']=htf['e50'].diff(min(3,max(1,nh//15)))/(htf['e50'].shift(3)+1e-9)
            htf['htf_above_ema200']=(c_h>htf['e200']).astype(float)
            htf['htf_dist_ema20']=(c_h-htf['e20'])/(c_h.rolling(sp20).std()+1e-9)
            htf['htf_volatility']=c_h.pct_change().rolling(sp20).std()
            htf['htf_momentum']=c_h.pct_change(min(5,nh//10))
            atr_rank_h=(htf['high']-htf['low']).rolling(min(50,nh//3),min_periods=3).rank(pct=True)
            htf['htf_vol_regime']=np.select([atr_rank_h<0.33,atr_rank_h>0.66],[0,2],default=1)
            p14h=min(14,max(3,nh//6)); d=c_h.diff()
            g=d.clip(lower=0).rolling(p14h).mean(); ls=(-d.clip(upper=0)).rolling(p14h).mean().clip(lower=1e-9)
            htf['htf_rsi']=100-(100/(1+g/ls))
            slim=htf[['datetime']+htf_cols].sort_values('datetime').reset_index(drop=True)
            merged=pd.merge_asof(df_s,slim,on='datetime',direction='backward')
            for col in htf_cols:
                if col in merged.columns: df_s[col]=merged[col].fillna(0).values
            for col in htf_cols: df[col]=df_s[col].fillna(0).values
        except Exception as e:
            logger.warning(f"HTF error: {e}")
        return df

    def _get_lag_cols(self):
        return ['rsi','macd_hist','mfi','bb_pctb','volatility',
                'pattern_score','direction_consensus','adx',
                'cmf','momentum_score','vol_ratio','di_diff',
                'stoch_k','williams_r','kc_pctk','trend_consistency',
                'risk_proxy','is_asia']

    def _compute_features_no_shift(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        """Build features WITHOUT shift — for reading live pattern_score/adx/htf_trend"""
        w  = config.get('pattern_window',    20)
        hr = config.get('htf_resample',      None)
        zp = config.get('zigzag_pct',        0.01)
        ma = config.get('pattern_max_age',   20)
        cb = config.get('confirmation_bars',  2)
        df = df.reset_index(drop=True).copy()
        df = self.add_base_features(df)
        df = self.add_htf_trend(df, htf_resample=hr)
        df = self.add_regime_features(df)
        df = self.add_order_flow(df)
        df = self.detect_classic_patterns(df, window=w, zigzag_pct=zp, max_age=ma, confirmation_bars=cb)
        df = self.detect_harmonic_patterns(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.detect_elliott_wave(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.add_pattern_meta(df, max_age=ma)
        df = df.ffill().fillna(0)
        df.replace([np.inf, -np.inf], 0, inplace=True)
        return df

    def build(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        w  = config.get('pattern_window',    20)
        hr = config.get('htf_resample',      None)
        zp = config.get('zigzag_pct',        0.01)
        ma = config.get('pattern_max_age',   20)
        cb = config.get('confirmation_bars',  2)
        
        df = df.reset_index(drop=True).copy()
        df = self.add_base_features(df)
        df = self.add_htf_trend(df, htf_resample=hr)
        df = self.add_regime_features(df)
        df = self.add_order_flow(df)
        df = self.detect_classic_patterns(df, window=w, zigzag_pct=zp, max_age=ma, confirmation_bars=cb)
        df = self.detect_harmonic_patterns(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.detect_elliott_wave(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.add_pattern_meta(df, max_age=ma)

        # ====================== الحل الجديد هنا ======================
        # إنشاء الفيتشرز قبل عملية الـ Lag
        # multi_confirm + ema_alignment (لإصلاح الـ 14 missing cols)

        bull_conf = (
            (df['rsi'] > 50).astype(float) +
            (df['macd_hist'] > 0).astype(float) +
            (df.get('bb_pctb', 0.5) > 0.5).astype(float) +
            (df['trend'] > 0).astype(float) +
            (df.get('vol_ratio', 1.0) > 1.0).astype(float)
        )
        bear_conf = (
            (df['rsi'] < 50).astype(float) +
            (df['macd_hist'] < 0).astype(float) +
            (df.get('bb_pctb', 0.5) < 0.5).astype(float) +
            (df['trend'] < 0).astype(float) +
            (df.get('vol_ratio', 1.0) > 1.0).astype(float)
        )

        df['multi_confirm_bull']  = bull_conf / 5.0
        df['multi_confirm_bear']  = bear_conf / 5.0
        df['multi_confirm_score'] = (bull_conf - bear_conf) / 5.0

        # ema_alignment
        if all(col in df.columns for col in ['ema_5', 'ema_20', 'ema_50', 'ema_100', 'ema_200']):
            df['ema_alignment'] = (
                (df['ema_5'] > df['ema_20']).astype(float) +
                (df['ema_20'] > df['ema_50']).astype(float) +
                (df['ema_50'] > df['ema_100']).astype(float) +
                (df['ema_100'] > df['ema_200']).astype(float)
            ) / 4.0
        else:
            df['ema_alignment'] = 0.5

        # ====================== نهاية الحل ======================

        lag_cols = self._get_lag_cols()
        for col in lag_cols:
            if col in df.columns:
                df[f'{col}_lag1'] = df[col].shift(1)
                df[f'{col}_lag3'] = df[col].shift(3)

        excl = {'datetime','open','high','low','close','volume','hour','dow','month'}
        for col in [c for c in df.columns if c not in excl]:
            df[col] = df[col].shift(1)

        df = df.ffill().fillna(0)
        df.replace([np.inf, -np.inf], 0, inplace=True)
        
        warmup = max(10, min(80, len(df)//8))
        df = df.iloc[warmup:].copy()
        
        thresh = int(len(df) * 0.3)
        df = df.dropna(axis=1, thresh=thresh)
        
        df = df.ffill().fillna(0)
        df.replace([np.inf, -np.inf], 0, inplace=True)
        
        excl_f = {'datetime','open','high','low','close','volume','future_close','pct_change','target'}
        self.feature_columns = [c for c in df.columns if c not in excl_f]
        return df


class ClassicFEEUR(ClassicFEAUD):
    """Classic FE — EUR/USD (PatternFeatureEngineerV4)
    Inherits ClassicFEAUD (same feature set as AUD v2 notebook)
    EUR PKL models expect same 203 features from PatternFeatureEngineer
    """
    PIP = 0.0001
    def add_base_features(self, df):
        df = super().add_base_features(df)
        hc = df["hour"]
        df["is_frankfurt"] = ((hc >= 7) & (hc < 8)).astype(float)
        df = self._add_pair_sr(df)
        df["rr_potential"] = df["atr"] * 2.5 / (df["atr"] * 1.5 + 1e-9)
        return df

    def _compute_features_no_shift(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        w  = config.get("pattern_window", 20); hr = config.get("htf_resample", None)
        zp = config.get("zigzag_pct", 0.01);   ma = config.get("pattern_max_age", 20)
        cb = config.get("confirmation_bars", 2)
        df = df.reset_index(drop=True).copy()
        df = self.add_base_features(df)
        df = self.add_htf_trend(df, htf_resample=hr)
        df = self.add_regime_features(df)
        df = self.add_order_flow(df)
        df = self.detect_classic_patterns(df, window=w, zigzag_pct=zp, max_age=ma, confirmation_bars=cb)
        df = self.detect_harmonic_patterns(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.detect_elliott_wave(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.add_pattern_meta(df, max_age=ma)
        df = df.ffill().fillna(0); df.replace([np.inf, -np.inf], 0, inplace=True)
        return df


class ClassicFEJPY(ClassicFEAUD):
    """Classic FE — USD/JPY (PatternFeatureEngineerV4JPY)
    Inherits ClassicFEAUD (same feature set as AUD v2 notebook)
    JPY PKL models expect same 225 features from PatternFeatureEngineer
    """
    PIP = 0.01
    def add_base_features(self, df):
        df = super().add_base_features(df)
        c=df["close"];h=df["high"];l=df["low"];n=len(df)
        hc = df["hour"]
        df["is_tokyo"]        = ((hc >= 0) & (hc < 9)).astype(float)
        df["is_tokyo_london"] = ((hc >= 7) & (hc < 10)).astype(float)
        df = self._add_pair_sr(df)
        rd = c % 1.0
        df["near_round_number"] = ((rd < 0.15) | (rd > 0.85)).astype(float)
        df["dist_to_round"]     = np.minimum(rd, 1.0 - rd) / (df["atr"] + 1e-9)
        df["risk_momentum"]     = df["returns_5"] * df["vol_ratio"]
        df["risk_off_signal"]   = ((df["rsi"] > 60) & (df["vol_ratio"] > 1.5)).astype(float)
        ic_p9=min(9,max(3,n//12)); ic_p26=min(26,max(5,n//8))
        tenkan=(h.rolling(ic_p9).max()+l.rolling(ic_p9).min())/2
        kijun =(h.rolling(ic_p26).max()+l.rolling(ic_p26).min())/2
        df["ichimoku_tenkan"]      = tenkan;  df["ichimoku_kijun"]  = kijun
        df["ichimoku_tk_cross"]    = np.sign(tenkan-kijun)
        df["ichimoku_above_cloud"] = (c>kijun).astype(float)
        df["ichimoku_dist"]        = (c-kijun)/(df["atr"]+1e-9)
        df["ichimoku_tk_dist"]     = (tenkan-kijun)/(df["atr"]+1e-9)
        df["rr_potential"] = df["atr"] * 2.5 / (df["atr"] * 1.2 + 1e-9)
        # ★ JPY-specific missing cols
        df["is_friday_late"]          = ((df["dow"] == 4) & (df["hour"] >= 20)).astype(float)
        df["near_intervention_zone"]  = 0.0   # placeholder (BoJ intervention zones change)
        return df
    def _compute_features_no_shift(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        w  = config.get("pattern_window", 20); hr = config.get("htf_resample", None)
        zp = config.get("zigzag_pct", 0.01);   ma = config.get("pattern_max_age", 20)
        cb = config.get("confirmation_bars", 2)
        df = df.reset_index(drop=True).copy()
        df = self.add_base_features(df)
        df = self.add_htf_trend(df, htf_resample=hr)
        df = self.add_regime_features(df)
        df = self.add_order_flow(df)
        df = self.detect_classic_patterns(df, window=w, zigzag_pct=zp, max_age=ma, confirmation_bars=cb)
        df = self.detect_harmonic_patterns(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.detect_elliott_wave(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.add_pattern_meta(df, max_age=ma)
        df = df.ffill().fillna(0); df.replace([np.inf, -np.inf], 0, inplace=True)
        return df

    def _get_lag_cols(self):
        return super()._get_lag_cols() + ["ichimoku_tk_dist","ichimoku_dist","near_round_number","risk_momentum"]


# ═══════════════════════════════════════════════════════════════
# ⑤.5  SMC & ICT FEATURE ENGINEERS
# ═══════════════════════════════════════════════════════════════
# نسخة طبق الأصل من الكلاسات المستخدمة في نوتبوكات التدريب
# (SMCFeatureEngineer / ICTFeatureEngineer لكل زوج على حدة) — لازم
# تتطابق تماماً مع اللي دربنا بيه، وإلا الموديل المحفوظ (scaler +
# feature_columns) هيدّي نتايج غلط أو يرمي خطأ "missing feature".
#
# كل كلاس فيه ".build(df, config)" كـ alias لـ create_features(shift=True)
# عشان يتوافق مع نفس الواجهة اللي بيستخدمها ForexSignalEngine لباقي
# المدارس (classic/technical).
# ═══════════════════════════════════════════════════════════════


class SMCFeatureEngineerAUD:
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted = False

    # ── 1) Time / Sessions / Kill Zones (بتوقيت UTC — الفريمات
    #        كلها جايه من مصدر واحد فالتوقيت النسبي متسق) ──────
    def add_sessions_and_killzones(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        # AUD/USD sessions — سيدني/طوكيو هي الأهم لأن AUD عملة آسيا-باسيفيك
        df["is_sydney"] = ((h >= 21) | (h < 6)).astype(int)   # Sydney 21-06 UTC
        df["is_asia"]   = ((h >= 0) & (h < 7)).astype(int)    # Tokyo overlap
        df["is_london"] = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]     = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]= ((h >= 12) & (h < 16)).astype(int)
        df["is_aud_prime"] = (((h >= 21) | (h < 3)) | ((h >= 0) & (h < 7))).astype(int)  # Sydney+Tokyo

        # ICT Kill Zones التقريبية (UTC) — لو عايز دقة بالثانية اربطها
        # بتوقيت نيويورك الفعلي مع مراعاة DST.
        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = ((h == 14)).astype(int)   # 10-11 NY ≈ 14 UTC
        df["kz_silver_bullet_pm"] = ((h == 19)).astype(int)   # 2-3 NY PM ≈ 19 UTC
        df["is_friday"] = (df["day_of_week"] == 4).astype(int)

        # Asian session range (لسبب Judas Swing عند لندن) — لكل يوم
        df["date_only"] = dt.dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan
        df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"] = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(
            lambda s: s.ffill().bfill()
        )
        df["asia_low"] = df.groupby("date_only")["asia_low"].transform(
            lambda s: s.ffill().bfill()
        )
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df

    # ── 2) Base indicators لازمة للـ confluence (ATR أساسي لكل حاجة) ──
    def compute_base_indicators(self, df):
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]

        tr = pd.concat([
            h - l, (h - c.shift()).abs(), (l - c.shift()).abs()
        ], axis=1).max(axis=1)
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c

        df["ema_50"] = c.ewm(span=50).mean()
        df["ema_200"] = c.ewm(span=200).mean()
        df["trend_filter"] = (df["ema_50"] > df["ema_200"]).astype(int)

        df["body_size"] = (c - o).abs()
        df["candle_range"] = (h - l)
        df["upper_wick"] = h - c.where(c >= o, o)
        df["lower_wick"] = c.where(c <= o, o) - l
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["returns"] = c.pct_change()
        return df

    # ── 3) Swing Points (fractals) — نقاط تأكدت فعلاً (لا lookahead) ──
    def add_swing_points(self, df, lookback=5):
        df = df.copy()
        h, l = df["high"], df["low"]
        n = len(df)
        is_sw_high = np.zeros(n, dtype=int)
        is_sw_low  = np.zeros(n, dtype=int)

        for i in range(lookback, n - lookback):
            window_h = h.iloc[i - lookback:i + lookback + 1]
            window_l = l.iloc[i - lookback:i + lookback + 1]
            if h.iloc[i] == window_h.max() and (window_h == h.iloc[i]).sum() == 1:
                is_sw_high[i] = 1
            if l.iloc[i] == window_l.min() and (window_l == l.iloc[i]).sum() == 1:
                is_sw_low[i] = 1

        # التأكيد بيحصل فعلياً بعد `lookback` شمعة إضافية (لازم نشوف يمين
        # النقطة عشان نتأكد إنها قمة/قاع) — نزيح العلم لقدام بمقدار lookback
        # عشان الفيتشور يبقى معروف "وقت" التأكيد الحقيقي، مش وقت حدوثه.
        confirmed_high = pd.Series(is_sw_high, index=df.index).shift(lookback).fillna(0).astype(int)
        confirmed_low  = pd.Series(is_sw_low,  index=df.index).shift(lookback).fillna(0).astype(int)

        df["swing_high_flag"] = confirmed_high
        df["swing_low_flag"] = confirmed_low
        # قيمة آخر سوينج مؤكد (ffill) — يمثل آخر قمة/قاع "معروفة" في وقتها
        df["last_swing_high"] = df["high"].where(confirmed_high == 1).ffill()
        df["last_swing_low"]  = df["low"].where(confirmed_low == 1).ffill()
        return df

    # ── 4) Market Structure: BOS / CHoCH على أساس السوينجات المؤكدة ──
    def add_market_structure_ict(self, df):
        df = df.copy()
        c = df["close"]
        prev_sw_high = df["last_swing_high"].shift(1)
        prev_sw_low  = df["last_swing_low"].shift(1)

        df["bos_up"]   = (c > prev_sw_high).astype(int)
        df["bos_down"] = (c < prev_sw_low).astype(int)

        # تتبع الاتجاه الحالي: 1 صاعد / -1 هابط / 0 غير محدد
        structure = np.zeros(len(df), dtype=int)
        cur = 0
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        for i in range(len(df)):
            if bos_up[i] == 1:
                cur = 1
            elif bos_down[i] == 1:
                cur = -1
            structure[i] = cur
        df["market_structure_trend"] = structure

        # CHoCH = كسر عكس اتجاه الترند الحالي (تغيير الشخصية)
        prev_trend = pd.Series(structure, index=df.index).shift(1).fillna(0)
        df["choch_bullish"] = ((df["bos_up"] == 1) & (prev_trend == -1)).astype(int)
        df["choch_bearish"] = ((df["bos_down"] == 1) & (prev_trend == 1)).astype(int)

        df["dist_to_last_swing_high"] = (df["last_swing_high"] - c) / (c + 1e-9)
        df["dist_to_last_swing_low"]  = (c - df["last_swing_low"]) / (c + 1e-9)
        return df

    # ── 5) Fair Value Gaps (3-candle imbalance) ──
    def add_fair_value_gaps(self, df):
        df = df.copy()
        h, l, c, o = df["high"].values, df["low"].values, df["close"].values, df["open"].values
        atr = df["atr"].values
        n = len(df)
        fvg_bull = np.zeros(n); fvg_bear = np.zeros(n)
        fvg_bull_top = np.full(n, np.nan); fvg_bull_bot = np.full(n, np.nan)
        fvg_bear_top = np.full(n, np.nan); fvg_bear_bot = np.full(n, np.nan)
        fvg_bull_quality_at_formation = np.full(n, np.nan)
        fvg_bear_quality_at_formation = np.full(n, np.nan)

        for i in range(2, n):
            a = atr[i] if not np.isnan(atr[i]) and atr[i] > 0 else np.nan
            if l[i] > h[i - 2]:                      # Bullish FVG
                fvg_bull[i] = 1
                fvg_bull_top[i] = l[i]
                fvg_bull_bot[i] = h[i - 2]
                if not np.isnan(a):
                    gap_size_atr = (l[i] - h[i - 2]) / a
                    # الشمعة اللي كوّنت الفجوة (i-1 عادة) كانت إزاحة حقيقية
                    # (جسم كبير) ولا حركة عادية؟ فجوة من إزاحة أقوى بكتير.
                    origin_body = abs(c[i - 1] - o[i - 1])
                    is_disp_origin = 1.0 if origin_body > 1.5 * a else 0.5
                    fvg_bull_quality_at_formation[i] = min(gap_size_atr, 2.0) / 2.0 * is_disp_origin
            if h[i] < l[i - 2]:                       # Bearish FVG
                fvg_bear[i] = 1
                fvg_bear_top[i] = l[i - 2]
                fvg_bear_bot[i] = h[i]
                if not np.isnan(a):
                    gap_size_atr = (l[i - 2] - h[i]) / a
                    origin_body = abs(c[i - 1] - o[i - 1])
                    is_disp_origin = 1.0 if origin_body > 1.5 * a else 0.5
                    fvg_bear_quality_at_formation[i] = min(gap_size_atr, 2.0) / 2.0 * is_disp_origin

        df["fvg_bullish"] = fvg_bull.astype(int)
        df["fvg_bearish"] = fvg_bear.astype(int)

        # آخر FVG معروف (ffill) + نسبة امتلائه بالسعر الحالي
        last_bull_top = pd.Series(fvg_bull_top, index=df.index).ffill()
        last_bull_bot = pd.Series(fvg_bull_bot, index=df.index).ffill()
        last_bear_top = pd.Series(fvg_bear_top, index=df.index).ffill()
        last_bear_bot = pd.Series(fvg_bear_bot, index=df.index).ffill()
        last_bull_quality = pd.Series(fvg_bull_quality_at_formation, index=df.index).ffill().fillna(0)
        last_bear_quality = pd.Series(fvg_bear_quality_at_formation, index=df.index).ffill().fillna(0)

        c_s = df["close"]
        bull_range = (last_bull_top - last_bull_bot).replace(0, np.nan)
        bear_range = (last_bear_top - last_bear_bot).replace(0, np.nan)
        df["dist_to_bull_fvg"] = (c_s - last_bull_bot) / (c_s + 1e-9)
        df["dist_to_bear_fvg"] = (last_bear_top - c_s) / (c_s + 1e-9)
        df["bull_fvg_fill_pct"] = ((last_bull_top - c_s) / bull_range).clip(0, 1).fillna(0)
        df["bear_fvg_fill_pct"] = ((c_s - last_bear_bot) / bear_range).clip(0, 1).fillna(0)

        # FVG Quality Score: يدمج حجم الفجوة نسبة لـ ATR (فجوة كبيرة =
        # اختلال أوضح)، حداثة الامتلاء (فجوة اتلمت 90% ضعيفة)، ومصدر
        # الفجوة (اتكونت من شمعة إزاحة قوية ولا حركة عادية).
        df["fvg_bull_quality"] = (last_bull_quality * (1 - df["bull_fvg_fill_pct"])).clip(0, 1)
        df["fvg_bear_quality"] = (last_bear_quality * (1 - df["bear_fvg_fill_pct"])).clip(0, 1)
        return df

    # ── 6) Order Blocks (آخر شمعة معاكسة قبل حركة إزاحة تكسر الهيكل) ──
    def add_order_blocks(self, df, disp_mult=1.5, max_lookback=6):
        """
        نسخة محسّنة عن الأول: بدل ما ناخد الشمعة اللي قبل الإزاحة مباشرة
        (اللي ممكن تكون مش الـ OB الحقيقي لو فيه أكتر من شمعة بنفس
        الاتجاه قبل الانعكاس)، بندور فعلياً على *آخر* شمعة معاكسة قبل
        شمعة الإزاحة (زي تعريف ICT الأصلي)، وبنضيف:
          - ob_strength: قوة الـ OB نسبة لحجم شمعة الإزاحة اللي كوّنته
          - mitigated: هل السعر رجع لمنطقة الـ OB بعد تكوينه
          - breaker: OB اتـ mitigated وبعدين السعر قفل خارجها بالكامل
            (يعني اتكسر فعلاً وممكن يتحول لدعم/مقاومة معاكسة)
        """
        df = df.copy()
        o, c, h, l = df["open"].values, df["close"].values, df["high"].values, df["low"].values
        atr = df["atr"].values
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        n = len(df)

        bull_ob_top = np.full(n, np.nan); bull_ob_bot = np.full(n, np.nan)
        bear_ob_top = np.full(n, np.nan); bear_ob_bot = np.full(n, np.nan)
        bull_ob_strength = np.full(n, np.nan); bear_ob_strength = np.full(n, np.nan)
        bull_mitigated = np.zeros(n, dtype=int); bear_mitigated = np.zeros(n, dtype=int)
        bull_breaker = np.zeros(n, dtype=int); bear_breaker = np.zeros(n, dtype=int)
        bull_ob_age = np.full(n, np.nan); bear_ob_age = np.full(n, np.nan)
        bull_breaker_strength = np.full(n, np.nan); bear_breaker_strength = np.full(n, np.nan)

        cur_bull_top = cur_bull_bot = np.nan
        cur_bear_top = cur_bear_bot = np.nan
        cur_bull_mitigated = cur_bear_mitigated = False
        cur_bull_broken = cur_bear_broken = False
        cur_bull_formed_at = cur_bear_formed_at = None
        cur_bull_breaker_strength = cur_bear_breaker_strength = np.nan

        for i in range(1, n):
            body = abs(c[i] - o[i])
            is_displacement = (not np.isnan(atr[i])) and atr[i] > 0 and body > disp_mult * atr[i]

            # Bullish OB: امسح لورا لحد آخر شمعة هابطة حقيقية قبل الإزاحة
            if bos_up[i] == 1 and is_displacement and c[i] > o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] < o[j]:  # أول شمعة هابطة نلاقيها بالرجوع للخلف
                        cur_bull_top, cur_bull_bot = h[j], l[j]
                        cur_bull_mitigated, cur_bull_broken = False, False
                        cur_bull_formed_at = i
                        cur_bull_breaker_strength = np.nan
                        break
                    if c[j] > o[j] and back > 1:
                        # سلسلة شموع صاعدة متتالية — نوقف الدوران، مفيش OB واضح
                        break

            # Bearish OB: نفس المنطق بس معكوس
            if bos_down[i] == 1 and is_displacement and c[i] < o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] > o[j]:
                        cur_bear_top, cur_bear_bot = h[j], l[j]
                        cur_bear_mitigated, cur_bear_broken = False, False
                        cur_bear_formed_at = i
                        cur_bear_breaker_strength = np.nan
                        break
                    if c[j] < o[j] and back > 1:
                        break

            # تتبع الـ mitigation: هل السعر الحالي رجع لمنطقة الـ OB بعد تكوينه؟
            if not np.isnan(cur_bull_bot) and l[i] <= cur_bull_top and not cur_bull_mitigated:
                cur_bull_mitigated = True
            if not np.isnan(cur_bear_top) and h[i] >= cur_bear_bot and not cur_bear_mitigated:
                cur_bear_mitigated = True

            # Breaker: اتـ mitigated وبعدين السعر قفل بره المنطقة بالكامل (اتكسر فعلاً)
            # القوة = مسافة الإغلاق وراء حدود الـ OB نسبة لـ ATR — كسر
            # بمسافة كبيرة (زخم قوي) أقوى بكتير من كسر بالكاد عدّى الحد.
            if cur_bull_mitigated and not np.isnan(cur_bull_bot) and c[i] < cur_bull_bot:
                cur_bull_broken = True
                if not np.isnan(atr[i]) and atr[i] > 0:
                    cur_bull_breaker_strength = min((cur_bull_bot - c[i]) / atr[i], 3.0) / 3.0
            if cur_bear_mitigated and not np.isnan(cur_bear_top) and c[i] > cur_bear_top:
                cur_bear_broken = True
                if not np.isnan(atr[i]) and atr[i] > 0:
                    cur_bear_breaker_strength = min((c[i] - cur_bear_top) / atr[i], 3.0) / 3.0

            bull_ob_top[i], bull_ob_bot[i] = cur_bull_top, cur_bull_bot
            bear_ob_top[i], bear_ob_bot[i] = cur_bear_top, cur_bear_bot
            if not np.isnan(atr[i]) and atr[i] > 0:
                if not np.isnan(cur_bull_top):
                    bull_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
                if not np.isnan(cur_bear_top):
                    bear_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
            bull_mitigated[i] = int(cur_bull_mitigated)
            bear_mitigated[i] = int(cur_bear_mitigated)
            bull_breaker[i] = int(cur_bull_broken)
            bear_breaker[i] = int(cur_bear_broken)
            bull_ob_age[i] = (i - cur_bull_formed_at) if cur_bull_formed_at is not None else np.nan
            bear_ob_age[i] = (i - cur_bear_formed_at) if cur_bear_formed_at is not None else np.nan
            bull_breaker_strength[i] = cur_bull_breaker_strength
            bear_breaker_strength[i] = cur_bear_breaker_strength

        c_s = df["close"]
        df["bull_ob_top"] = bull_ob_top
        df["bull_ob_bot"] = bull_ob_bot
        df["bear_ob_top"] = bear_ob_top
        df["bear_ob_bot"] = bear_ob_bot
        df["bull_ob_strength"] = bull_ob_strength
        df["bear_ob_strength"] = bear_ob_strength
        df["bull_ob_mitigated"] = bull_mitigated
        df["bear_ob_mitigated"] = bear_mitigated
        df["bull_breaker_block"] = bull_breaker
        df["bear_breaker_block"] = bear_breaker
        df["dist_to_bull_ob"] = (c_s - df["bull_ob_bot"]) / (c_s + 1e-9)
        df["dist_to_bear_ob"] = (df["bear_ob_top"] - c_s) / (c_s + 1e-9)
        df["price_inside_bull_ob"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 0)
        ).astype(int)
        df["price_inside_bear_ob"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 0)
        ).astype(int)

        # Mitigation Block: OB اتلمس قبل كده (mitigated) — منطقة رجعة
        # شائعة قبل الاستمرار، مختلفة عن OB الطازج. بنعلّم لو السعر حالياً
        # راجع داخل منطقة OB اتلمست قبل كده (إعادة اختبار).
        df["in_mitigation_zone_bull"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 1)
        ).astype(int)
        df["in_mitigation_zone_bear"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 1)
        ).astype(int)

        # Breaker Block: مسافة السعر عن أقرب Breaker — لو قريب منها،
        # ده منطقة يُتوقع تتحول لدعم/مقاومة معاكسة للـ OB الأصلي.
        bull_breaker_level = pd.Series(
            np.where(bull_breaker == 1, bull_ob_bot, np.nan), index=df.index
        ).ffill()
        bear_breaker_level = pd.Series(
            np.where(bear_breaker == 1, bear_ob_top, np.nan), index=df.index
        ).ffill()
        df["dist_to_bull_breaker"] = ((c_s - bull_breaker_level) / (c_s + 1e-9)).fillna(0)
        df["dist_to_bear_breaker"] = ((bear_breaker_level - c_s) / (c_s + 1e-9)).fillna(0)

        # Order Block Age/Freshness: OB لسه عمره قليل (شمعات قليلة من
        # تكوينه) أقوى بكتير من OB عدى عليه وقت طويل من غير ما يتلمس أو
        # يتكسر — الفريشنس بتتناقص أسّياً مع الوقت (half-life ~20 شمعة).
        df["bull_ob_age"] = pd.Series(bull_ob_age, index=df.index).fillna(999)
        df["bear_ob_age"] = pd.Series(bear_ob_age, index=df.index).fillna(999)
        df["bull_ob_freshness"] = np.exp(-df["bull_ob_age"] / 20.0)
        df["bear_ob_freshness"] = np.exp(-df["bear_ob_age"] / 20.0)

        # Breaker Block Strength: مسافة الكسر الفعلي وراء حدود OB نسبة
        # لـ ATR — بيفرّق بين breaker قوي (زخم واضح خلف الكسر) وbreaker
        # ضعيف (بالكاد عدّى الحد ممكن يرجع تاني بسهولة).
        df["bull_breaker_strength"] = pd.Series(bull_breaker_strength, index=df.index).fillna(0)
        df["bear_breaker_strength"] = pd.Series(bear_breaker_strength, index=df.index).fillna(0)
        return df

    # ── 7) Liquidity: Equal Highs/Lows + Sweeps (صيد الوقف) ──
    def add_liquidity(self, df, eq_tol=0.0005, sweep_lookback=20):
        df = df.copy()
        h, l, c = df["high"], df["low"], df["close"]

        roll_high = h.rolling(sweep_lookback).max()
        roll_low = l.rolling(sweep_lookback).min()

        # Equal highs/lows: القمة الحالية قريبة جداً من أعلى قمة بالنافذة
        df["eq_highs"] = ((roll_high - h).abs() / (c + 1e-9) < eq_tol).astype(int)
        df["eq_lows"]  = ((roll_low - l).abs() / (c + 1e-9) < eq_tol).astype(int)

        prev_roll_high = roll_high.shift(1)
        prev_roll_low = roll_low.shift(1)
        # Sweep up: كسر أعلى القمم بالفتيل ثم إغلاق تحتها (صيد سيولة شراء)
        df["liquidity_sweep_up"] = (
            (h > prev_roll_high) & (c < prev_roll_high)
        ).astype(int)
        # Sweep down: كسر أدنى القيعان بالفتيل ثم إغلاق فوقها
        df["liquidity_sweep_down"] = (
            (l < prev_roll_low) & (c > prev_roll_low)
        ).astype(int)

        df["dist_to_buyside_liquidity"] = (roll_high - c) / (c + 1e-9)
        df["dist_to_sellside_liquidity"] = (c - roll_low) / (c + 1e-9)
        return df

    # ── 8) Premium / Discount + OTE (61.8%-79% فيبوناتشي) ──
    def add_premium_discount(self, df):
        df = df.copy()
        c = df["close"]
        swing_high = df["last_swing_high"]
        swing_low = df["last_swing_low"]
        rng = (swing_high - swing_low).replace(0, np.nan)

        pos = (c - swing_low) / rng
        df["pd_position"] = pos.clip(0, 1).fillna(0.5)
        df["is_premium"] = (df["pd_position"] > 0.5).astype(int)
        df["is_discount"] = (df["pd_position"] <= 0.5).astype(int)
        # OTE: منطقة الدخول المثلى — خصم عميق (شراء) أو خصم علوي (بيع)
        df["in_ote_bullish"] = ((df["pd_position"] >= 0.21) & (df["pd_position"] <= 0.38)).astype(int)
        df["in_ote_bearish"] = ((df["pd_position"] >= 0.62) & (df["pd_position"] <= 0.79)).astype(int)
        return df

    # ── 9) Displacement candles (حركة إزاحة مؤسساتية) ──
    def add_displacement(self, df, mult=1.5):
        df = df.copy()
        body = df["body_size"]
        df["displacement"] = (body > mult * df["atr"]).astype(int)
        df["displacement_bullish"] = (
            (df["displacement"] == 1) & (df["close"] > df["open"])
        ).astype(int)
        df["displacement_bearish"] = (
            (df["displacement"] == 1) & (df["close"] < df["open"])
        ).astype(int)

        # Displacement Confirmation: شمعة الإزاحة لوحدها ممكن تكون فخ —
        # التأكيد الحقيقي إن الشمعة اللي بعدها تكمل نفس الاتجاه (مش ترجع
        # فوراً). ده بيفرّق بين إزاحة مؤسساتية حقيقية وحركة عابرة.
        next_close = df["close"].shift(-1)
        next_open = df["open"].shift(-1)
        df["displacement_confirmed_bull"] = (
            (df["displacement_bullish"] == 1) & (next_close > next_open) &
            (next_close > df["close"])
        ).astype(int)
        df["displacement_confirmed_bear"] = (
            (df["displacement_bearish"] == 1) & (next_close < next_open) &
            (next_close < df["close"])
        ).astype(int)
        return df

    # ── 10) Inducement / Fakeout: كسر وهمي لمستوى ثانوي (سوينج صغير)
    #         بيجذب المتداولين قبل الحركة الحقيقية، ثم السعر بيرتد فوراً
    #         من غير استمرار — ده مختلف عن الـ BOS الحقيقي على السوينج
    #         الرئيسي. ──
    def add_inducement(self, df, minor_lookback=2, revert_window=3):
        df = df.copy()
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        is_minor_high = np.zeros(n, dtype=int)
        is_minor_low = np.zeros(n, dtype=int)
        for i in range(minor_lookback, n - minor_lookback):
            wh = h[i - minor_lookback:i + minor_lookback + 1]
            wl = l[i - minor_lookback:i + minor_lookback + 1]
            if h[i] == wh.max() and (wh == h[i]).sum() == 1:
                is_minor_high[i] = 1
            if l[i] == wl.min() and (wl == l[i]).sum() == 1:
                is_minor_low[i] = 1
        confirmed_minor_high = pd.Series(is_minor_high, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        confirmed_minor_low = pd.Series(is_minor_low, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        last_minor_high = df["high"].where(confirmed_minor_high == 1).ffill()
        last_minor_low = df["low"].where(confirmed_minor_low == 1).ffill()

        inducement_bull = np.zeros(n, dtype=int)  # كسر وهمي لقاع ثانوي ثم ارتداد صاعد
        inducement_bear = np.zeros(n, dtype=int)  # كسر وهمي لقمة ثانوية ثم ارتداد هابط
        lml = last_minor_low.values
        lmh = last_minor_high.values
        for i in range(revert_window, n):
            # هل حصل كسر لقاع ثانوي في الشمعات الأخيرة، وبعدها السعر
            # رجع فوق المستوى بسرعة (خلال revert_window) من غير استمرار هبوط؟
            if not np.isnan(lml[i - revert_window]) and l[i - revert_window:i].min() < lml[i - revert_window] and c[i] > lml[i - revert_window]:
                inducement_bull[i] = 1
            if not np.isnan(lmh[i - revert_window]) and h[i - revert_window:i].max() > lmh[i - revert_window] and c[i] < lmh[i - revert_window]:
                inducement_bear[i] = 1

        df["inducement_bull"] = inducement_bull
        df["inducement_bear"] = inducement_bear
        return df

    # ── 11) Liquidity Void / Raid: فراغ سعري (منطقة اتقطعت بسرعة من غير
    #          تداول كافي فيها — شبيهة بالـ FVG لكن أوسع) + Raid (اختراق
    #          عنيف لمنطقة سيولة، أقوى من مجرد sweep عادي). ──
    def add_liquidity_void_raid(self, df, void_atr_mult=2.0, raid_atr_mult=0.5):
        df = df.copy()
        atr_safe = df["atr"].replace(0, np.nan)
        # Void: شمعة واحدة بحركة ضخمة (أكبر من FVG العادي) بتسيب فراغ
        # سعري خلفها لسه ما اتلمسش.
        df["liquidity_void"] = (df["candle_range"] > void_atr_mult * df["atr"]).astype(int)
        void_top = df["high"].where(df["liquidity_void"] == 1).ffill()
        void_bot = df["low"].where(df["liquidity_void"] == 1).ffill()
        df["dist_to_liquidity_void"] = ((df["close"] - void_bot) / (df["close"] + 1e-9)).fillna(0)
        # Void Strength: مش بس "فيه فراغ ولا لأ" — حجم الفراغ نفسه نسبة
        # لـ ATR، فراغ 4×ATR أقوى بكتير من فراغ 2.1×ATR بالكاد.
        df["liquidity_void_strength"] = ((df["candle_range"] / atr_safe).fillna(0) / void_atr_mult).clip(0, 3)

        # Raid: sweep عنيف (الفتيل تعدى مستوى السيولة بمسافة معتبرة نسبة
        # لـ ATR، مش مجرد تعدي بسيط) — يميّز صيد سيولة قوي عن اختراق ضعيف.
        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        df["liquidity_raid_up"] = (
            (df.get("liquidity_sweep_up", 0) == 1) & (upper_wick_atr > raid_atr_mult)
        ).astype(int)
        df["liquidity_raid_down"] = (
            (df.get("liquidity_sweep_down", 0) == 1) & (lower_wick_atr > raid_atr_mult)
        ).astype(int)
        # Raid Strength: قوة الاختراق الفعلية (مش بس تحقق شرط أدنى) —
        # فتيل 2×ATR أقوى بكتير من فتيل 0.51×ATR بالكاد عدّى العتبة.
        df["liquidity_raid_up_strength"] = (df["liquidity_raid_up"] * upper_wick_atr).clip(0, 3)
        df["liquidity_raid_down_strength"] = (df["liquidity_raid_down"] * lower_wick_atr).clip(0, 3)

        # Liquidity Grab Confirmation: صيد السيولة (Raid/Sweep) لوحده
        # ممكن يكون ضجيج — التأكيد الحقيقي إن حركة انعكاس فعلية (CHoCH
        # أو إزاحة مؤكدة) بتتبعه خلال شمعات قليلة، مش مجرد فتيل عابر.
        confirm_window = 3
        raid_down_recent = df.get("liquidity_raid_down", pd.Series(0, index=df.index)).rolling(
            confirm_window, min_periods=1).max()
        raid_up_recent = df.get("liquidity_raid_up", pd.Series(0, index=df.index)).rolling(
            confirm_window, min_periods=1).max()
        reversal_signal_bull = (
            (df.get("choch_bullish", 0) == 1) | (df.get("displacement_confirmed_bull", 0) == 1)
        ).astype(int)
        reversal_signal_bear = (
            (df.get("choch_bearish", 0) == 1) | (df.get("displacement_confirmed_bear", 0) == 1)
        ).astype(int)
        df["liquidity_grab_confirmed_bull"] = (
            (raid_down_recent == 1) & (reversal_signal_bull == 1)
        ).astype(int)
        df["liquidity_grab_confirmed_bear"] = (
            (raid_up_recent == 1) & (reversal_signal_bear == 1)
        ).astype(int)
        return df

    # ── 12) Session Momentum: زخم السعر من بداية الجلسة الحالية (آسيا/
    #          لندن/نيويورك) — يفيد في تأكيد اتجاه الجلسة الحالية. ──
    def add_session_momentum(self, df):
        df = df.copy()
        df["_date_only"] = df["datetime"].dt.date
        df["_session_id"] = (
            df["_date_only"].astype(str) + "_" +
            np.where(df["is_asia"] == 1, "asia",
            np.where(df["is_london"] == 1, "london",
            np.where(df["is_ny"] == 1, "ny", "other")))
        )
        session_open = df.groupby("_session_id")["open"].transform("first")
        df["session_momentum"] = ((df["close"] - session_open) / (session_open + 1e-9))
        df["session_momentum_atr"] = (df["close"] - session_open) / (df["atr"].replace(0, np.nan) + 1e-9)
        df["session_momentum_atr"] = df["session_momentum_atr"].fillna(0)
        df.drop(columns=["_date_only", "_session_id"], inplace=True)
        return df

    # ── 10) Confluence Score: دمج كل إشارات SMC في مقياس واحد لكل اتجاه.
    #         بدل ما الموديل يحاول يوازن بين عشرات الأعلام المنفصلة بنفسه،
    #         بنديله مقياس مُجمَّع جاهز بيعبّر عن "قد إيه الإعداد قوي" —
    #         ده بيقلل الحمل على الموديل ويوضحله الإشارة المركّبة. ──
    def add_confluence_score(self, df):
        df = df.copy()
        fresh_bull_ob = (df.get("price_inside_bull_ob", 0) == 1).astype(int)
        fresh_bear_ob = (df.get("price_inside_bear_ob", 0) == 1).astype(int)
        ob_strength_bull = df.get("bull_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5
        ob_strength_bear = df.get("bear_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5

        # FVG بتفقد قيمتها كإشارة كل ما اتلمت أكتر — فجوة اتلمت 80% مش
        # نفس قوة فجوة لسه طازجة 100%. بنستخدم fvg_bull/bear_quality
        # المُحسوبة مسبقاً (بتدمج حجم الفجوة نسبة لـ ATR + الحداثة +
        # مصدر التكوين) بدل مقياس تقريبي محدود.
        fvg_bull_component = df.get("fvg_bull_quality", pd.Series(0, index=df.index)).fillna(0)
        fvg_bear_component = df.get("fvg_bear_quality", pd.Series(0, index=df.index)).fillna(0)

        # اتفاق مع Premium/Discount: شراء في Discount وبيع في Premium بيقوّي
        # الإعداد؛ شراء في Premium (عكس المنطق) بيضعّفه بدل ما يتجاهل.
        pd_pos = df.get("pd_position", pd.Series(0.5, index=df.index))
        pd_align_bull = (1 - pd_pos).clip(0, 1)   # كل ما كنا في خصم أعمق كل ما أحسن للشراء
        pd_align_bear = pd_pos.clip(0, 1)         # كل ما كنا في علاوة أعلى كل ما أحسن للبيع

        # قوة الـ liquidity sweep نفسها (مش بس حصل ولا لأ) عن طريق حجم
        # الفتيل نسبة للـ ATR — sweep بفتيل كبير أقوى من sweep بفتيل بسيط.
        atr_safe = df.get("atr", pd.Series(np.nan, index=df.index)).replace(0, np.nan)
        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        sweep_down_strength = df.get("liquidity_sweep_down", 0) * (0.5 + 0.5 * lower_wick_atr)
        sweep_up_strength = df.get("liquidity_sweep_up", 0) * (0.5 + 0.5 * upper_wick_atr)

        # Liquidity Grab Probability: مقياس SMC مركزي — احتمالية إن السعر
        # حالياً في منطقة صيد سيولة (قرب EQH/EQL + فتيل قوي + قرب حد
        # أعلى/أدنى نطاق حديث). ده جوهر "نموذج رسم السيولة" في SMC —
        # السعر بيتحرك بحثاً عن سيولة قبل الحركة الحقيقية، فالاحتمال ده
        # بيوضح "هل احنا في منطقة صيد محتملة دلوقتي؟"
        eq_component = (df.get("eq_highs", 0).astype(float) + df.get("eq_lows", 0).astype(float)).clip(0, 1)
        dist_buyside = df.get("dist_to_buyside_liquidity", pd.Series(0, index=df.index)).abs()
        dist_sellside = df.get("dist_to_sellside_liquidity", pd.Series(0, index=df.index)).abs()
        proximity_score = (1 - (dist_buyside.clip(0, 0.01) / 0.01)).clip(0, 1) * 0.5 + \
                           (1 - (dist_sellside.clip(0, 0.01) / 0.01)).clip(0, 1) * 0.5
        df["liquidity_grab_probability"] = (
            0.4 * eq_component + 0.3 * proximity_score +
            0.15 * (upper_wick_atr + lower_wick_atr).clip(0, 1) +
            0.15 * (df.get("liquidity_raid_up", 0) + df.get("liquidity_raid_down", 0)).clip(0, 1)
        ).clip(0, 1)

        # OB الطازج بقى موزون بحداثته (Freshness) — نفس الـ OB لكن عمره
        # 40 شمعة من غير أي لمسة أضعف من نفس الـ OB عمره شمعتين بس.
        ob_freshness_bull = df.get("bull_ob_freshness", pd.Series(1.0, index=df.index)).fillna(1.0)
        ob_freshness_bear = df.get("bear_ob_freshness", pd.Series(1.0, index=df.index)).fillna(1.0)

        # مقياس سيولة مُجمَّع (Liquidity component) — بيدمج قوة الـ sweep،
        # قوة الـ raid، وقوة الـ void كلهم في مكوّن واحد بوزن أعلى، بدل
        # ما يتوزعوا مبعثرين بأوزان صغيرة منفصلة.
        void_strength = df.get("liquidity_void_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        raid_down_s = df.get("liquidity_raid_down_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        raid_up_s = df.get("liquidity_raid_up_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        liquidity_component_bull = (0.5 * sweep_down_strength + 0.3 * raid_down_s + 0.2 * void_strength).clip(0, 1)
        liquidity_component_bear = (0.5 * sweep_up_strength + 0.3 * raid_up_s + 0.2 * void_strength).clip(0, 1)
        # Grab لوحده أضعف من Grab متأكد بحركة انعكاس فعلية بعده — بنضيف
        # bonus بدل ما نعتمد على الـ raid الخام بس.
        liquidity_component_bull = (
            liquidity_component_bull + 0.3 * df.get("liquidity_grab_confirmed_bull", 0)
        ).clip(0, 1)
        liquidity_component_bear = (
            liquidity_component_bear + 0.3 * df.get("liquidity_grab_confirmed_bear", 0)
        ).clip(0, 1)
        breaker_component_bull = df.get("bull_breaker_strength", pd.Series(0, index=df.index)).fillna(0)
        breaker_component_bear = df.get("bear_breaker_strength", pd.Series(0, index=df.index)).fillna(0)
        df["smc_confluence_bull"] = (
            0.12 * fvg_bull_component
            + 0.20 * (fresh_bull_ob * ob_freshness_bull)
            + 0.09 * ob_strength_bull
            + 0.07 * df.get("in_ote_bullish", 0)
            + 0.05 * pd_align_bull
            + 0.09 * (df.get("displacement_confirmed_bull", df.get("displacement_bullish", 0)) * df.get("bos_up", 0))
            + 0.19 * liquidity_component_bull
            + 0.04 * df.get("choch_bullish", 0)
            + 0.05 * df.get("inducement_bull", 0)
            + 0.04 * df.get("in_mitigation_zone_bull", 0)
            + 0.06 * breaker_component_bull
        ).clip(0, 1.5)

        df["smc_confluence_bear"] = (
            0.12 * fvg_bear_component
            + 0.20 * (fresh_bear_ob * ob_freshness_bear)
            + 0.09 * ob_strength_bear
            + 0.07 * df.get("in_ote_bearish", 0)
            + 0.05 * pd_align_bear
            + 0.09 * (df.get("displacement_confirmed_bear", df.get("displacement_bearish", 0)) * df.get("bos_down", 0))
            + 0.19 * liquidity_component_bear
            + 0.04 * df.get("choch_bearish", 0)
            + 0.05 * df.get("inducement_bear", 0)
            + 0.04 * df.get("in_mitigation_zone_bear", 0)
            + 0.06 * breaker_component_bear
        ).clip(0, 1.5)

        df["smc_confluence_net"] = df["smc_confluence_bull"] - df["smc_confluence_bear"]
        # بوابة جودة: هل الإعداد قوي بما يكفي (≥3 عناصر متفقة تقريباً)؟
        # ده فيتشور مباشر يقدر الموديل يستخدمه كفلتر بدل ما يستنتجه بنفسه.
        df["smc_high_quality_bull"] = (df["smc_confluence_bull"] >= 0.6).astype(int)
        df["smc_high_quality_bear"] = (df["smc_confluence_bear"] >= 0.6).astype(int)
        return df

    # ── MAIN PIPELINE ──
    def create_features(self, df, config, shift=True):
        df = self.add_sessions_and_killzones(df)
        df = self.compute_base_indicators(df)
        df = self.add_swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self.add_market_structure_ict(df)
        df = self.add_fair_value_gaps(df)
        df = self.add_order_blocks(df)
        df = self.add_liquidity(df)
        df = self.add_premium_discount(df)
        df = self.add_displacement(df)
        df = self.add_inducement(df)
        df = self.add_liquidity_void_raid(df)
        df = self.add_session_momentum(df)
        df = self.add_confluence_score(df)

        exclude_from_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap", "is_friday",
            "kz_london_open", "kz_ny_am", "kz_london_close",
            "kz_silver_bullet_am", "kz_silver_bullet_pm",
        ]
        tech_cols = [c for c in df.columns if c not in exclude_from_shift]
        if shift:
            for col in tech_cols:
                df[col] = df[col].shift(1)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        warmup = max(50, len(df) // 20)
        df = df.iloc[warmup:].copy()
        df = df.ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                          "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    def create_target(self, df, horizon=1, min_atr_mult=None, threshold=None):
        """
        بدل ما نصنّف كل شمعة كـ up/down حتى لو الحركة تافهة (ضجيج)،
        بنفلتر بـ min_atr_mult: أي حركة أصغر من (min_atr_mult × ATR وقت
        الإشارة) بتتشال خالص من عينة التدريب — مش بتتحسب up ولا down.
        ده بيقلل noise الهدف بشكل كبير ويخلي الموديل يتعلم بس من حركات
        واضحة فعلاً، مش تذبذب عشوائي حوالي الصفر.
        """
        df = df.copy()
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        move = df["future_close"] - df["close"]

        if threshold is not None:
            df["target"] = np.where(df["pct_change"] > threshold, 2,
                            np.where(df["pct_change"] < -threshold, 0, 1))
            df.dropna(subset=["future_close"], inplace=True)
            df["target"] = df["target"].astype(int)
            return df

        if min_atr_mult and "atr" in df.columns:
            move_thresh = min_atr_mult * df["atr"]
            raw_target = np.where(move > move_thresh, 1,
                          np.where(move < -move_thresh, 0, -1))  # -1 = ضجيج، هيتشال
            df["target"] = raw_target
            n_before = len(df)
            df = df[df["target"] != -1].copy()
            n_after = len(df)
            logging.info(f"فلترة الهدف بـ ATR×{min_atr_mult}: اتشال {n_before - n_after} "
                          f"صف ضجيج من أصل {n_before} ({(n_before-n_after)/max(n_before,1)*100:.1f}%)")
        else:
            df["target"] = (df["future_close"] > df["close"]).astype(int)

        df.dropna(subset=["future_close"], inplace=True)
        df["target"] = df["target"].astype(int)
        return df

    def create_target_triple_barrier(self, df, horizon, atr_sl_mult, atr_tp_mult):
        """
        Triple-barrier labeling (زي طريقة López de Prado المعروفة في الكمّي):
        بدل ما نسأل "هل السعر أعلى بعد N شمعة؟" (سؤال ضعيف وضجيج عالي)،
        بنسأل السؤال اللي فعلاً بيحصل وقت التداول: "لو فتحنا صفقة شراء
        دلوقتي بنفس TP/SL اللي الباك تيستر هيستخدمهم، هل TP هيتحقق قبل
        SL خلال أفق الأفق الزمني ده؟"
        - target=1: TP اتحقق الأول (صفقة رابحة)
        - target=0: SL اتحقق الأول (صفقة خسرانة)
        - بيتشال (مش 1 ولا 0): مفيش حسم واضح خلال الأفق — حالة غامضة
          مالهاش لازمة تتعلم منها.
        ده بيخلي هدف التدريب مطابق تماماً لآلية التداول الفعلية، مش
        مقياس منفصل عنها.
        """
        df = df.copy()
        c = df["close"].values
        h = df["high"].values
        l = df["low"].values
        atr = df["atr"].values
        n = len(df)
        target = np.full(n, -1, dtype=int)

        for i in range(n - 1):
            a = atr[i]
            if np.isnan(a) or a <= 0:
                continue
            entry = c[i]
            tp = entry + atr_tp_mult * a
            sl = entry - atr_sl_mult * a
            end = min(i + 1 + horizon, n)
            for j in range(i + 1, end):
                if h[j] >= tp:
                    target[i] = 1
                    break
                if l[j] <= sl:
                    target[i] = 0
                    break

        df["target"] = target
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        n_before = len(df)
        df = df[df["target"] != -1].copy()
        n_after = len(df)
        logging.info(f"Triple-barrier target: اتشال {n_before - n_after} صف غامض "
                      f"(مفيش TP ولا SL اتحقق خلال {horizon} شمعة) من أصل {n_before} "
                      f"({(n_before-n_after)/max(n_before,1)*100:.1f}%) — الباقي حسم واضح")
        df["target"] = df["target"].astype(int)
        return df

    def fit_scaler(self, X):
        self.scaler.fit(X)
        self.scaler_fitted = True
        if isinstance(X, pd.DataFrame):
            self.feature_columns = list(X.columns)

    def transform(self, X):
        if not self.scaler_fitted:
            raise RuntimeError("الـ scaler لازم يتدرب أولاً (fit_scaler)")
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_columns]
        return self.scaler.transform(X)

    def fit_transform(self, X):
        self.fit_scaler(X)
        return self.transform(X)


    # ── build() — alias موحّد يستخدمه ForexSignalEngine لكل المدارس ──
    def build(self, df, config):
        return self.create_features(df, config, shift=True)


class SMCFeatureEngineerEUR:
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted = False

    # ── 1) Time / Sessions / Kill Zones (بتوقيت UTC — الفريمات
    #        كلها جايه من مصدر واحد فالتوقيت النسبي متسق) ──────
    def add_sessions_and_killzones(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        # EUR/USD sessions — لندن ولندن-نيويورك overlap هما جوهر الحركة
        df["is_asia"]   = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"] = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]     = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]= ((h >= 12) & (h < 16)).astype(int)
        df["is_eu_data_window"] = ((h >= 7) & (h < 10)).astype(int)   # بيانات ألمانيا/منطقة اليورو
        df["is_london_ny_prime"] = ((h >= 12) & (h < 16)).astype(int)  # ذروة السيولة الفعلية

        # ICT Kill Zones التقريبية (UTC) — لو عايز دقة بالثانية اربطها
        # بتوقيت نيويورك الفعلي مع مراعاة DST.
        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = ((h == 14)).astype(int)   # 10-11 NY ≈ 14 UTC
        df["kz_silver_bullet_pm"] = ((h == 19)).astype(int)   # 2-3 NY PM ≈ 19 UTC
        df["is_friday"] = (df["day_of_week"] == 4).astype(int)

        # Asian session range (لسبب Judas Swing عند لندن) — لكل يوم
        df["date_only"] = dt.dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan
        df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"] = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(
            lambda s: s.ffill().bfill()
        )
        df["asia_low"] = df.groupby("date_only")["asia_low"].transform(
            lambda s: s.ffill().bfill()
        )
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df

    # ── 2) Base indicators لازمة للـ confluence (ATR أساسي لكل حاجة) ──
    def compute_base_indicators(self, df):
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]

        tr = pd.concat([
            h - l, (h - c.shift()).abs(), (l - c.shift()).abs()
        ], axis=1).max(axis=1)
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c

        df["ema_50"] = c.ewm(span=50).mean()
        df["ema_200"] = c.ewm(span=200).mean()
        df["trend_filter"] = (df["ema_50"] > df["ema_200"]).astype(int)

        df["body_size"] = (c - o).abs()
        df["candle_range"] = (h - l)
        df["upper_wick"] = h - c.where(c >= o, o)
        df["lower_wick"] = c.where(c <= o, o) - l
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["returns"] = c.pct_change()
        return df

    # ── 3) Swing Points (fractals) — نقاط تأكدت فعلاً (لا lookahead) ──
    def add_swing_points(self, df, lookback=5):
        df = df.copy()
        h, l = df["high"], df["low"]
        n = len(df)
        is_sw_high = np.zeros(n, dtype=int)
        is_sw_low  = np.zeros(n, dtype=int)

        for i in range(lookback, n - lookback):
            window_h = h.iloc[i - lookback:i + lookback + 1]
            window_l = l.iloc[i - lookback:i + lookback + 1]
            if h.iloc[i] == window_h.max() and (window_h == h.iloc[i]).sum() == 1:
                is_sw_high[i] = 1
            if l.iloc[i] == window_l.min() and (window_l == l.iloc[i]).sum() == 1:
                is_sw_low[i] = 1

        # التأكيد بيحصل فعلياً بعد `lookback` شمعة إضافية (لازم نشوف يمين
        # النقطة عشان نتأكد إنها قمة/قاع) — نزيح العلم لقدام بمقدار lookback
        # عشان الفيتشور يبقى معروف "وقت" التأكيد الحقيقي، مش وقت حدوثه.
        confirmed_high = pd.Series(is_sw_high, index=df.index).shift(lookback).fillna(0).astype(int)
        confirmed_low  = pd.Series(is_sw_low,  index=df.index).shift(lookback).fillna(0).astype(int)

        df["swing_high_flag"] = confirmed_high
        df["swing_low_flag"] = confirmed_low
        # قيمة آخر سوينج مؤكد (ffill) — يمثل آخر قمة/قاع "معروفة" في وقتها
        df["last_swing_high"] = df["high"].where(confirmed_high == 1).ffill()
        df["last_swing_low"]  = df["low"].where(confirmed_low == 1).ffill()
        return df

    # ── 4) Market Structure: BOS / CHoCH على أساس السوينجات المؤكدة ──
    def add_market_structure_ict(self, df):
        df = df.copy()
        c = df["close"]
        prev_sw_high = df["last_swing_high"].shift(1)
        prev_sw_low  = df["last_swing_low"].shift(1)

        df["bos_up"]   = (c > prev_sw_high).astype(int)
        df["bos_down"] = (c < prev_sw_low).astype(int)

        # تتبع الاتجاه الحالي: 1 صاعد / -1 هابط / 0 غير محدد
        structure = np.zeros(len(df), dtype=int)
        cur = 0
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        for i in range(len(df)):
            if bos_up[i] == 1:
                cur = 1
            elif bos_down[i] == 1:
                cur = -1
            structure[i] = cur
        df["market_structure_trend"] = structure

        # CHoCH = كسر عكس اتجاه الترند الحالي (تغيير الشخصية)
        prev_trend = pd.Series(structure, index=df.index).shift(1).fillna(0)
        df["choch_bullish"] = ((df["bos_up"] == 1) & (prev_trend == -1)).astype(int)
        df["choch_bearish"] = ((df["bos_down"] == 1) & (prev_trend == 1)).astype(int)

        df["dist_to_last_swing_high"] = (df["last_swing_high"] - c) / (c + 1e-9)
        df["dist_to_last_swing_low"]  = (c - df["last_swing_low"]) / (c + 1e-9)
        return df

    # ── 5) Fair Value Gaps (3-candle imbalance) ──
    def add_fair_value_gaps(self, df):
        df = df.copy()
        h, l, c, o = df["high"].values, df["low"].values, df["close"].values, df["open"].values
        atr = df["atr"].values
        n = len(df)
        fvg_bull = np.zeros(n); fvg_bear = np.zeros(n)
        fvg_bull_top = np.full(n, np.nan); fvg_bull_bot = np.full(n, np.nan)
        fvg_bear_top = np.full(n, np.nan); fvg_bear_bot = np.full(n, np.nan)
        fvg_bull_quality_at_formation = np.full(n, np.nan)
        fvg_bear_quality_at_formation = np.full(n, np.nan)

        for i in range(2, n):
            a = atr[i] if not np.isnan(atr[i]) and atr[i] > 0 else np.nan
            if l[i] > h[i - 2]:                      # Bullish FVG
                fvg_bull[i] = 1
                fvg_bull_top[i] = l[i]
                fvg_bull_bot[i] = h[i - 2]
                if not np.isnan(a):
                    gap_size_atr = (l[i] - h[i - 2]) / a
                    # الشمعة اللي كوّنت الفجوة (i-1 عادة) كانت إزاحة حقيقية
                    # (جسم كبير) ولا حركة عادية؟ فجوة من إزاحة أقوى بكتير.
                    origin_body = abs(c[i - 1] - o[i - 1])
                    is_disp_origin = 1.0 if origin_body > 1.5 * a else 0.5
                    fvg_bull_quality_at_formation[i] = min(gap_size_atr, 2.0) / 2.0 * is_disp_origin
            if h[i] < l[i - 2]:                       # Bearish FVG
                fvg_bear[i] = 1
                fvg_bear_top[i] = l[i - 2]
                fvg_bear_bot[i] = h[i]
                if not np.isnan(a):
                    gap_size_atr = (l[i - 2] - h[i]) / a
                    origin_body = abs(c[i - 1] - o[i - 1])
                    is_disp_origin = 1.0 if origin_body > 1.5 * a else 0.5
                    fvg_bear_quality_at_formation[i] = min(gap_size_atr, 2.0) / 2.0 * is_disp_origin

        df["fvg_bullish"] = fvg_bull.astype(int)
        df["fvg_bearish"] = fvg_bear.astype(int)

        # آخر FVG معروف (ffill) + نسبة امتلائه بالسعر الحالي
        last_bull_top = pd.Series(fvg_bull_top, index=df.index).ffill()
        last_bull_bot = pd.Series(fvg_bull_bot, index=df.index).ffill()
        last_bear_top = pd.Series(fvg_bear_top, index=df.index).ffill()
        last_bear_bot = pd.Series(fvg_bear_bot, index=df.index).ffill()
        last_bull_quality = pd.Series(fvg_bull_quality_at_formation, index=df.index).ffill().fillna(0)
        last_bear_quality = pd.Series(fvg_bear_quality_at_formation, index=df.index).ffill().fillna(0)

        c_s = df["close"]
        bull_range = (last_bull_top - last_bull_bot).replace(0, np.nan)
        bear_range = (last_bear_top - last_bear_bot).replace(0, np.nan)
        df["dist_to_bull_fvg"] = (c_s - last_bull_bot) / (c_s + 1e-9)
        df["dist_to_bear_fvg"] = (last_bear_top - c_s) / (c_s + 1e-9)
        df["bull_fvg_fill_pct"] = ((last_bull_top - c_s) / bull_range).clip(0, 1).fillna(0)
        df["bear_fvg_fill_pct"] = ((c_s - last_bear_bot) / bear_range).clip(0, 1).fillna(0)

        # FVG Quality Score: يدمج حجم الفجوة نسبة لـ ATR (فجوة كبيرة =
        # اختلال أوضح)، حداثة الامتلاء (فجوة اتلمت 90% ضعيفة)، ومصدر
        # الفجوة (اتكونت من شمعة إزاحة قوية ولا حركة عادية).
        df["fvg_bull_quality"] = (last_bull_quality * (1 - df["bull_fvg_fill_pct"])).clip(0, 1)
        df["fvg_bear_quality"] = (last_bear_quality * (1 - df["bear_fvg_fill_pct"])).clip(0, 1)
        return df

    # ── 6) Order Blocks (آخر شمعة معاكسة قبل حركة إزاحة تكسر الهيكل) ──
    def add_order_blocks(self, df, disp_mult=1.5, max_lookback=6):
        """
        نسخة محسّنة عن الأول: بدل ما ناخد الشمعة اللي قبل الإزاحة مباشرة
        (اللي ممكن تكون مش الـ OB الحقيقي لو فيه أكتر من شمعة بنفس
        الاتجاه قبل الانعكاس)، بندور فعلياً على *آخر* شمعة معاكسة قبل
        شمعة الإزاحة (زي تعريف ICT الأصلي)، وبنضيف:
          - ob_strength: قوة الـ OB نسبة لحجم شمعة الإزاحة اللي كوّنته
          - mitigated: هل السعر رجع لمنطقة الـ OB بعد تكوينه
          - breaker: OB اتـ mitigated وبعدين السعر قفل خارجها بالكامل
            (يعني اتكسر فعلاً وممكن يتحول لدعم/مقاومة معاكسة)
        """
        df = df.copy()
        o, c, h, l = df["open"].values, df["close"].values, df["high"].values, df["low"].values
        atr = df["atr"].values
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        n = len(df)

        bull_ob_top = np.full(n, np.nan); bull_ob_bot = np.full(n, np.nan)
        bear_ob_top = np.full(n, np.nan); bear_ob_bot = np.full(n, np.nan)
        bull_ob_strength = np.full(n, np.nan); bear_ob_strength = np.full(n, np.nan)
        bull_mitigated = np.zeros(n, dtype=int); bear_mitigated = np.zeros(n, dtype=int)
        bull_breaker = np.zeros(n, dtype=int); bear_breaker = np.zeros(n, dtype=int)
        bull_ob_age = np.full(n, np.nan); bear_ob_age = np.full(n, np.nan)
        bull_breaker_strength = np.full(n, np.nan); bear_breaker_strength = np.full(n, np.nan)

        cur_bull_top = cur_bull_bot = np.nan
        cur_bear_top = cur_bear_bot = np.nan
        cur_bull_mitigated = cur_bear_mitigated = False
        cur_bull_broken = cur_bear_broken = False
        cur_bull_formed_at = cur_bear_formed_at = None
        cur_bull_breaker_strength = cur_bear_breaker_strength = np.nan

        for i in range(1, n):
            body = abs(c[i] - o[i])
            is_displacement = (not np.isnan(atr[i])) and atr[i] > 0 and body > disp_mult * atr[i]

            # Bullish OB: امسح لورا لحد آخر شمعة هابطة حقيقية قبل الإزاحة
            if bos_up[i] == 1 and is_displacement and c[i] > o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] < o[j]:  # أول شمعة هابطة نلاقيها بالرجوع للخلف
                        cur_bull_top, cur_bull_bot = h[j], l[j]
                        cur_bull_mitigated, cur_bull_broken = False, False
                        cur_bull_formed_at = i
                        cur_bull_breaker_strength = np.nan
                        break
                    if c[j] > o[j] and back > 1:
                        # سلسلة شموع صاعدة متتالية — نوقف الدوران، مفيش OB واضح
                        break

            # Bearish OB: نفس المنطق بس معكوس
            if bos_down[i] == 1 and is_displacement and c[i] < o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] > o[j]:
                        cur_bear_top, cur_bear_bot = h[j], l[j]
                        cur_bear_mitigated, cur_bear_broken = False, False
                        cur_bear_formed_at = i
                        cur_bear_breaker_strength = np.nan
                        break
                    if c[j] < o[j] and back > 1:
                        break

            # تتبع الـ mitigation: هل السعر الحالي رجع لمنطقة الـ OB بعد تكوينه؟
            if not np.isnan(cur_bull_bot) and l[i] <= cur_bull_top and not cur_bull_mitigated:
                cur_bull_mitigated = True
            if not np.isnan(cur_bear_top) and h[i] >= cur_bear_bot and not cur_bear_mitigated:
                cur_bear_mitigated = True

            # Breaker: اتـ mitigated وبعدين السعر قفل بره المنطقة بالكامل (اتكسر فعلاً)
            # القوة = مسافة الإغلاق وراء حدود الـ OB نسبة لـ ATR — كسر
            # بمسافة كبيرة (زخم قوي) أقوى بكتير من كسر بالكاد عدّى الحد.
            if cur_bull_mitigated and not np.isnan(cur_bull_bot) and c[i] < cur_bull_bot:
                cur_bull_broken = True
                if not np.isnan(atr[i]) and atr[i] > 0:
                    cur_bull_breaker_strength = min((cur_bull_bot - c[i]) / atr[i], 3.0) / 3.0
            if cur_bear_mitigated and not np.isnan(cur_bear_top) and c[i] > cur_bear_top:
                cur_bear_broken = True
                if not np.isnan(atr[i]) and atr[i] > 0:
                    cur_bear_breaker_strength = min((c[i] - cur_bear_top) / atr[i], 3.0) / 3.0

            bull_ob_top[i], bull_ob_bot[i] = cur_bull_top, cur_bull_bot
            bear_ob_top[i], bear_ob_bot[i] = cur_bear_top, cur_bear_bot
            if not np.isnan(atr[i]) and atr[i] > 0:
                if not np.isnan(cur_bull_top):
                    bull_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
                if not np.isnan(cur_bear_top):
                    bear_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
            bull_mitigated[i] = int(cur_bull_mitigated)
            bear_mitigated[i] = int(cur_bear_mitigated)
            bull_breaker[i] = int(cur_bull_broken)
            bear_breaker[i] = int(cur_bear_broken)
            bull_ob_age[i] = (i - cur_bull_formed_at) if cur_bull_formed_at is not None else np.nan
            bear_ob_age[i] = (i - cur_bear_formed_at) if cur_bear_formed_at is not None else np.nan
            bull_breaker_strength[i] = cur_bull_breaker_strength
            bear_breaker_strength[i] = cur_bear_breaker_strength

        c_s = df["close"]
        df["bull_ob_top"] = bull_ob_top
        df["bull_ob_bot"] = bull_ob_bot
        df["bear_ob_top"] = bear_ob_top
        df["bear_ob_bot"] = bear_ob_bot
        df["bull_ob_strength"] = bull_ob_strength
        df["bear_ob_strength"] = bear_ob_strength
        df["bull_ob_mitigated"] = bull_mitigated
        df["bear_ob_mitigated"] = bear_mitigated
        df["bull_breaker_block"] = bull_breaker
        df["bear_breaker_block"] = bear_breaker
        df["dist_to_bull_ob"] = (c_s - df["bull_ob_bot"]) / (c_s + 1e-9)
        df["dist_to_bear_ob"] = (df["bear_ob_top"] - c_s) / (c_s + 1e-9)
        df["price_inside_bull_ob"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 0)
        ).astype(int)
        df["price_inside_bear_ob"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 0)
        ).astype(int)

        # Mitigation Block: OB اتلمس قبل كده (mitigated) — منطقة رجعة
        # شائعة قبل الاستمرار، مختلفة عن OB الطازج. بنعلّم لو السعر حالياً
        # راجع داخل منطقة OB اتلمست قبل كده (إعادة اختبار).
        df["in_mitigation_zone_bull"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 1)
        ).astype(int)
        df["in_mitigation_zone_bear"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 1)
        ).astype(int)

        # Breaker Block: مسافة السعر عن أقرب Breaker — لو قريب منها،
        # ده منطقة يُتوقع تتحول لدعم/مقاومة معاكسة للـ OB الأصلي.
        bull_breaker_level = pd.Series(
            np.where(bull_breaker == 1, bull_ob_bot, np.nan), index=df.index
        ).ffill()
        bear_breaker_level = pd.Series(
            np.where(bear_breaker == 1, bear_ob_top, np.nan), index=df.index
        ).ffill()
        df["dist_to_bull_breaker"] = ((c_s - bull_breaker_level) / (c_s + 1e-9)).fillna(0)
        df["dist_to_bear_breaker"] = ((bear_breaker_level - c_s) / (c_s + 1e-9)).fillna(0)

        # Order Block Age/Freshness: OB لسه عمره قليل (شمعات قليلة من
        # تكوينه) أقوى بكتير من OB عدى عليه وقت طويل من غير ما يتلمس أو
        # يتكسر — الفريشنس بتتناقص أسّياً مع الوقت (half-life ~20 شمعة).
        df["bull_ob_age"] = pd.Series(bull_ob_age, index=df.index).fillna(999)
        df["bear_ob_age"] = pd.Series(bear_ob_age, index=df.index).fillna(999)
        df["bull_ob_freshness"] = np.exp(-df["bull_ob_age"] / 20.0)
        df["bear_ob_freshness"] = np.exp(-df["bear_ob_age"] / 20.0)

        # Breaker Block Strength: مسافة الكسر الفعلي وراء حدود OB نسبة
        # لـ ATR — بيفرّق بين breaker قوي (زخم واضح خلف الكسر) وbreaker
        # ضعيف (بالكاد عدّى الحد ممكن يرجع تاني بسهولة).
        df["bull_breaker_strength"] = pd.Series(bull_breaker_strength, index=df.index).fillna(0)
        df["bear_breaker_strength"] = pd.Series(bear_breaker_strength, index=df.index).fillna(0)
        return df

    # ── 7) Liquidity: Equal Highs/Lows + Sweeps (صيد الوقف) ──
    def add_liquidity(self, df, eq_tol=0.0004, sweep_lookback=20):
        df = df.copy()
        h, l, c = df["high"], df["low"], df["close"]

        roll_high = h.rolling(sweep_lookback).max()
        roll_low = l.rolling(sweep_lookback).min()

        # Equal highs/lows: القمة الحالية قريبة جداً من أعلى قمة بالنافذة
        df["eq_highs"] = ((roll_high - h).abs() / (c + 1e-9) < eq_tol).astype(int)
        df["eq_lows"]  = ((roll_low - l).abs() / (c + 1e-9) < eq_tol).astype(int)

        prev_roll_high = roll_high.shift(1)
        prev_roll_low = roll_low.shift(1)
        # Sweep up: كسر أعلى القمم بالفتيل ثم إغلاق تحتها (صيد سيولة شراء)
        df["liquidity_sweep_up"] = (
            (h > prev_roll_high) & (c < prev_roll_high)
        ).astype(int)
        # Sweep down: كسر أدنى القيعان بالفتيل ثم إغلاق فوقها
        df["liquidity_sweep_down"] = (
            (l < prev_roll_low) & (c > prev_roll_low)
        ).astype(int)

        df["dist_to_buyside_liquidity"] = (roll_high - c) / (c + 1e-9)
        df["dist_to_sellside_liquidity"] = (c - roll_low) / (c + 1e-9)
        return df

    # ── 8) Premium / Discount + OTE (61.8%-79% فيبوناتشي) ──
    def add_premium_discount(self, df):
        df = df.copy()
        c = df["close"]
        swing_high = df["last_swing_high"]
        swing_low = df["last_swing_low"]
        rng = (swing_high - swing_low).replace(0, np.nan)

        pos = (c - swing_low) / rng
        df["pd_position"] = pos.clip(0, 1).fillna(0.5)
        df["is_premium"] = (df["pd_position"] > 0.5).astype(int)
        df["is_discount"] = (df["pd_position"] <= 0.5).astype(int)
        # OTE: منطقة الدخول المثلى — خصم عميق (شراء) أو خصم علوي (بيع)
        df["in_ote_bullish"] = ((df["pd_position"] >= 0.21) & (df["pd_position"] <= 0.38)).astype(int)
        df["in_ote_bearish"] = ((df["pd_position"] >= 0.62) & (df["pd_position"] <= 0.79)).astype(int)
        return df

    # ── 9) Displacement candles (حركة إزاحة مؤسساتية) ──
    def add_displacement(self, df, mult=1.5):
        df = df.copy()
        body = df["body_size"]
        df["displacement"] = (body > mult * df["atr"]).astype(int)
        df["displacement_bullish"] = (
            (df["displacement"] == 1) & (df["close"] > df["open"])
        ).astype(int)
        df["displacement_bearish"] = (
            (df["displacement"] == 1) & (df["close"] < df["open"])
        ).astype(int)

        # Displacement Confirmation: شمعة الإزاحة لوحدها ممكن تكون فخ —
        # التأكيد الحقيقي إن الشمعة اللي بعدها تكمل نفس الاتجاه (مش ترجع
        # فوراً). ده بيفرّق بين إزاحة مؤسساتية حقيقية وحركة عابرة.
        next_close = df["close"].shift(-1)
        next_open = df["open"].shift(-1)
        df["displacement_confirmed_bull"] = (
            (df["displacement_bullish"] == 1) & (next_close > next_open) &
            (next_close > df["close"])
        ).astype(int)
        df["displacement_confirmed_bear"] = (
            (df["displacement_bearish"] == 1) & (next_close < next_open) &
            (next_close < df["close"])
        ).astype(int)
        return df

    # ── 10) Inducement / Fakeout: كسر وهمي لمستوى ثانوي (سوينج صغير)
    #         بيجذب المتداولين قبل الحركة الحقيقية، ثم السعر بيرتد فوراً
    #         من غير استمرار — ده مختلف عن الـ BOS الحقيقي على السوينج
    #         الرئيسي. ──
    def add_inducement(self, df, minor_lookback=2, revert_window=3):
        df = df.copy()
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        is_minor_high = np.zeros(n, dtype=int)
        is_minor_low = np.zeros(n, dtype=int)
        for i in range(minor_lookback, n - minor_lookback):
            wh = h[i - minor_lookback:i + minor_lookback + 1]
            wl = l[i - minor_lookback:i + minor_lookback + 1]
            if h[i] == wh.max() and (wh == h[i]).sum() == 1:
                is_minor_high[i] = 1
            if l[i] == wl.min() and (wl == l[i]).sum() == 1:
                is_minor_low[i] = 1
        confirmed_minor_high = pd.Series(is_minor_high, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        confirmed_minor_low = pd.Series(is_minor_low, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        last_minor_high = df["high"].where(confirmed_minor_high == 1).ffill()
        last_minor_low = df["low"].where(confirmed_minor_low == 1).ffill()

        inducement_bull = np.zeros(n, dtype=int)  # كسر وهمي لقاع ثانوي ثم ارتداد صاعد
        inducement_bear = np.zeros(n, dtype=int)  # كسر وهمي لقمة ثانوية ثم ارتداد هابط
        lml = last_minor_low.values
        lmh = last_minor_high.values
        for i in range(revert_window, n):
            # هل حصل كسر لقاع ثانوي في الشمعات الأخيرة، وبعدها السعر
            # رجع فوق المستوى بسرعة (خلال revert_window) من غير استمرار هبوط؟
            if not np.isnan(lml[i - revert_window]) and l[i - revert_window:i].min() < lml[i - revert_window] and c[i] > lml[i - revert_window]:
                inducement_bull[i] = 1
            if not np.isnan(lmh[i - revert_window]) and h[i - revert_window:i].max() > lmh[i - revert_window] and c[i] < lmh[i - revert_window]:
                inducement_bear[i] = 1

        df["inducement_bull"] = inducement_bull
        df["inducement_bear"] = inducement_bear
        return df

    # ── 11) Liquidity Void / Raid: فراغ سعري (منطقة اتقطعت بسرعة من غير
    #          تداول كافي فيها — شبيهة بالـ FVG لكن أوسع) + Raid (اختراق
    #          عنيف لمنطقة سيولة، أقوى من مجرد sweep عادي). ──
    def add_liquidity_void_raid(self, df, void_atr_mult=2.0, raid_atr_mult=0.5):
        df = df.copy()
        atr_safe = df["atr"].replace(0, np.nan)
        # Void: شمعة واحدة بحركة ضخمة (أكبر من FVG العادي) بتسيب فراغ
        # سعري خلفها لسه ما اتلمسش.
        df["liquidity_void"] = (df["candle_range"] > void_atr_mult * df["atr"]).astype(int)
        void_top = df["high"].where(df["liquidity_void"] == 1).ffill()
        void_bot = df["low"].where(df["liquidity_void"] == 1).ffill()
        df["dist_to_liquidity_void"] = ((df["close"] - void_bot) / (df["close"] + 1e-9)).fillna(0)
        # Void Strength: مش بس "فيه فراغ ولا لأ" — حجم الفراغ نفسه نسبة
        # لـ ATR، فراغ 4×ATR أقوى بكتير من فراغ 2.1×ATR بالكاد.
        df["liquidity_void_strength"] = ((df["candle_range"] / atr_safe).fillna(0) / void_atr_mult).clip(0, 3)

        # Raid: sweep عنيف (الفتيل تعدى مستوى السيولة بمسافة معتبرة نسبة
        # لـ ATR، مش مجرد تعدي بسيط) — يميّز صيد سيولة قوي عن اختراق ضعيف.
        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        df["liquidity_raid_up"] = (
            (df.get("liquidity_sweep_up", 0) == 1) & (upper_wick_atr > raid_atr_mult)
        ).astype(int)
        df["liquidity_raid_down"] = (
            (df.get("liquidity_sweep_down", 0) == 1) & (lower_wick_atr > raid_atr_mult)
        ).astype(int)
        # Raid Strength: قوة الاختراق الفعلية (مش بس تحقق شرط أدنى) —
        # فتيل 2×ATR أقوى بكتير من فتيل 0.51×ATR بالكاد عدّى العتبة.
        df["liquidity_raid_up_strength"] = (df["liquidity_raid_up"] * upper_wick_atr).clip(0, 3)
        df["liquidity_raid_down_strength"] = (df["liquidity_raid_down"] * lower_wick_atr).clip(0, 3)

        # Liquidity Grab Confirmation: صيد السيولة (Raid/Sweep) لوحده
        # ممكن يكون ضجيج — التأكيد الحقيقي إن حركة انعكاس فعلية (CHoCH
        # أو إزاحة مؤكدة) بتتبعه خلال شمعات قليلة، مش مجرد فتيل عابر.
        confirm_window = 3
        raid_down_recent = df.get("liquidity_raid_down", pd.Series(0, index=df.index)).rolling(
            confirm_window, min_periods=1).max()
        raid_up_recent = df.get("liquidity_raid_up", pd.Series(0, index=df.index)).rolling(
            confirm_window, min_periods=1).max()
        reversal_signal_bull = (
            (df.get("choch_bullish", 0) == 1) | (df.get("displacement_confirmed_bull", 0) == 1)
        ).astype(int)
        reversal_signal_bear = (
            (df.get("choch_bearish", 0) == 1) | (df.get("displacement_confirmed_bear", 0) == 1)
        ).astype(int)
        df["liquidity_grab_confirmed_bull"] = (
            (raid_down_recent == 1) & (reversal_signal_bull == 1)
        ).astype(int)
        df["liquidity_grab_confirmed_bear"] = (
            (raid_up_recent == 1) & (reversal_signal_bear == 1)
        ).astype(int)
        return df

    # ── 12) Session Momentum: زخم السعر من بداية الجلسة الحالية (آسيا/
    #          لندن/نيويورك) — يفيد في تأكيد اتجاه الجلسة الحالية. ──
    def add_session_momentum(self, df):
        df = df.copy()
        df["_date_only"] = df["datetime"].dt.date
        df["_session_id"] = (
            df["_date_only"].astype(str) + "_" +
            np.where(df["is_asia"] == 1, "asia",
            np.where(df["is_london"] == 1, "london",
            np.where(df["is_ny"] == 1, "ny", "other")))
        )
        session_open = df.groupby("_session_id")["open"].transform("first")
        df["session_momentum"] = ((df["close"] - session_open) / (session_open + 1e-9))
        df["session_momentum_atr"] = (df["close"] - session_open) / (df["atr"].replace(0, np.nan) + 1e-9)
        df["session_momentum_atr"] = df["session_momentum_atr"].fillna(0)
        df.drop(columns=["_date_only", "_session_id"], inplace=True)
        return df

    # ── 10) Confluence Score: دمج كل إشارات SMC في مقياس واحد لكل اتجاه.
    #         بدل ما الموديل يحاول يوازن بين عشرات الأعلام المنفصلة بنفسه،
    #         بنديله مقياس مُجمَّع جاهز بيعبّر عن "قد إيه الإعداد قوي" —
    #         ده بيقلل الحمل على الموديل ويوضحله الإشارة المركّبة. ──
    def add_confluence_score(self, df):
        df = df.copy()
        fresh_bull_ob = (df.get("price_inside_bull_ob", 0) == 1).astype(int)
        fresh_bear_ob = (df.get("price_inside_bear_ob", 0) == 1).astype(int)
        ob_strength_bull = df.get("bull_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5
        ob_strength_bear = df.get("bear_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5

        # FVG بتفقد قيمتها كإشارة كل ما اتلمت أكتر — فجوة اتلمت 80% مش
        # نفس قوة فجوة لسه طازجة 100%. بنستخدم fvg_bull/bear_quality
        # المُحسوبة مسبقاً (بتدمج حجم الفجوة نسبة لـ ATR + الحداثة +
        # مصدر التكوين) بدل مقياس تقريبي محدود.
        fvg_bull_component = df.get("fvg_bull_quality", pd.Series(0, index=df.index)).fillna(0)
        fvg_bear_component = df.get("fvg_bear_quality", pd.Series(0, index=df.index)).fillna(0)

        # اتفاق مع Premium/Discount: شراء في Discount وبيع في Premium بيقوّي
        # الإعداد؛ شراء في Premium (عكس المنطق) بيضعّفه بدل ما يتجاهل.
        pd_pos = df.get("pd_position", pd.Series(0.5, index=df.index))
        pd_align_bull = (1 - pd_pos).clip(0, 1)   # كل ما كنا في خصم أعمق كل ما أحسن للشراء
        pd_align_bear = pd_pos.clip(0, 1)         # كل ما كنا في علاوة أعلى كل ما أحسن للبيع

        # قوة الـ liquidity sweep نفسها (مش بس حصل ولا لأ) عن طريق حجم
        # الفتيل نسبة للـ ATR — sweep بفتيل كبير أقوى من sweep بفتيل بسيط.
        atr_safe = df.get("atr", pd.Series(np.nan, index=df.index)).replace(0, np.nan)
        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        sweep_down_strength = df.get("liquidity_sweep_down", 0) * (0.5 + 0.5 * lower_wick_atr)
        sweep_up_strength = df.get("liquidity_sweep_up", 0) * (0.5 + 0.5 * upper_wick_atr)

        # Liquidity Grab Probability: مقياس SMC مركزي — احتمالية إن السعر
        # حالياً في منطقة صيد سيولة (قرب EQH/EQL + فتيل قوي + قرب حد
        # أعلى/أدنى نطاق حديث). ده جوهر "نموذج رسم السيولة" في SMC —
        # السعر بيتحرك بحثاً عن سيولة قبل الحركة الحقيقية، فالاحتمال ده
        # بيوضح "هل احنا في منطقة صيد محتملة دلوقتي؟"
        eq_component = (df.get("eq_highs", 0).astype(float) + df.get("eq_lows", 0).astype(float)).clip(0, 1)
        dist_buyside = df.get("dist_to_buyside_liquidity", pd.Series(0, index=df.index)).abs()
        dist_sellside = df.get("dist_to_sellside_liquidity", pd.Series(0, index=df.index)).abs()
        proximity_score = (1 - (dist_buyside.clip(0, 0.01) / 0.01)).clip(0, 1) * 0.5 + \
                           (1 - (dist_sellside.clip(0, 0.01) / 0.01)).clip(0, 1) * 0.5
        df["liquidity_grab_probability"] = (
            0.4 * eq_component + 0.3 * proximity_score +
            0.15 * (upper_wick_atr + lower_wick_atr).clip(0, 1) +
            0.15 * (df.get("liquidity_raid_up", 0) + df.get("liquidity_raid_down", 0)).clip(0, 1)
        ).clip(0, 1)

        # OB الطازج بقى موزون بحداثته (Freshness) — نفس الـ OB لكن عمره
        # 40 شمعة من غير أي لمسة أضعف من نفس الـ OB عمره شمعتين بس.
        ob_freshness_bull = df.get("bull_ob_freshness", pd.Series(1.0, index=df.index)).fillna(1.0)
        ob_freshness_bear = df.get("bear_ob_freshness", pd.Series(1.0, index=df.index)).fillna(1.0)

        # مقياس سيولة مُجمَّع (Liquidity component) — بيدمج قوة الـ sweep،
        # قوة الـ raid، وقوة الـ void كلهم في مكوّن واحد بوزن أعلى، بدل
        # ما يتوزعوا مبعثرين بأوزان صغيرة منفصلة.
        void_strength = df.get("liquidity_void_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        raid_down_s = df.get("liquidity_raid_down_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        raid_up_s = df.get("liquidity_raid_up_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        liquidity_component_bull = (0.5 * sweep_down_strength + 0.3 * raid_down_s + 0.2 * void_strength).clip(0, 1)
        liquidity_component_bear = (0.5 * sweep_up_strength + 0.3 * raid_up_s + 0.2 * void_strength).clip(0, 1)
        # Grab لوحده أضعف من Grab متأكد بحركة انعكاس فعلية بعده — بنضيف
        # bonus بدل ما نعتمد على الـ raid الخام بس.
        liquidity_component_bull = (
            liquidity_component_bull + 0.3 * df.get("liquidity_grab_confirmed_bull", 0)
        ).clip(0, 1)
        liquidity_component_bear = (
            liquidity_component_bear + 0.3 * df.get("liquidity_grab_confirmed_bear", 0)
        ).clip(0, 1)
        breaker_component_bull = df.get("bull_breaker_strength", pd.Series(0, index=df.index)).fillna(0)
        breaker_component_bear = df.get("bear_breaker_strength", pd.Series(0, index=df.index)).fillna(0)
        df["smc_confluence_bull"] = (
            0.12 * fvg_bull_component
            + 0.20 * (fresh_bull_ob * ob_freshness_bull)
            + 0.09 * ob_strength_bull
            + 0.07 * df.get("in_ote_bullish", 0)
            + 0.05 * pd_align_bull
            + 0.09 * (df.get("displacement_confirmed_bull", df.get("displacement_bullish", 0)) * df.get("bos_up", 0))
            + 0.19 * liquidity_component_bull
            + 0.04 * df.get("choch_bullish", 0)
            + 0.05 * df.get("inducement_bull", 0)
            + 0.04 * df.get("in_mitigation_zone_bull", 0)
            + 0.06 * breaker_component_bull
        ).clip(0, 1.5)

        df["smc_confluence_bear"] = (
            0.12 * fvg_bear_component
            + 0.20 * (fresh_bear_ob * ob_freshness_bear)
            + 0.09 * ob_strength_bear
            + 0.07 * df.get("in_ote_bearish", 0)
            + 0.05 * pd_align_bear
            + 0.09 * (df.get("displacement_confirmed_bear", df.get("displacement_bearish", 0)) * df.get("bos_down", 0))
            + 0.19 * liquidity_component_bear
            + 0.04 * df.get("choch_bearish", 0)
            + 0.05 * df.get("inducement_bear", 0)
            + 0.04 * df.get("in_mitigation_zone_bear", 0)
            + 0.06 * breaker_component_bear
        ).clip(0, 1.5)

        df["smc_confluence_net"] = df["smc_confluence_bull"] - df["smc_confluence_bear"]
        # بوابة جودة: هل الإعداد قوي بما يكفي (≥3 عناصر متفقة تقريباً)؟
        # ده فيتشور مباشر يقدر الموديل يستخدمه كفلتر بدل ما يستنتجه بنفسه.
        df["smc_high_quality_bull"] = (df["smc_confluence_bull"] >= 0.6).astype(int)
        df["smc_high_quality_bear"] = (df["smc_confluence_bear"] >= 0.6).astype(int)
        return df

    # ── MAIN PIPELINE ──
    def create_features(self, df, config, shift=True):
        df = self.add_sessions_and_killzones(df)
        df = self.compute_base_indicators(df)
        df = self.add_swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self.add_market_structure_ict(df)
        df = self.add_fair_value_gaps(df)
        df = self.add_order_blocks(df)
        df = self.add_liquidity(df)
        df = self.add_premium_discount(df)
        df = self.add_displacement(df)
        df = self.add_inducement(df)
        df = self.add_liquidity_void_raid(df)
        df = self.add_session_momentum(df)
        df = self.add_confluence_score(df)

        exclude_from_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap", "is_friday",
            "kz_london_open", "kz_ny_am", "kz_london_close",
            "kz_silver_bullet_am", "kz_silver_bullet_pm",
        ]
        tech_cols = [c for c in df.columns if c not in exclude_from_shift]
        if shift:
            for col in tech_cols:
                df[col] = df[col].shift(1)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        warmup = max(50, len(df) // 20)
        df = df.iloc[warmup:].copy()
        df = df.ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                          "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    def create_target(self, df, horizon=1, min_atr_mult=None, threshold=None):
        """
        بدل ما نصنّف كل شمعة كـ up/down حتى لو الحركة تافهة (ضجيج)،
        بنفلتر بـ min_atr_mult: أي حركة أصغر من (min_atr_mult × ATR وقت
        الإشارة) بتتشال خالص من عينة التدريب — مش بتتحسب up ولا down.
        ده بيقلل noise الهدف بشكل كبير ويخلي الموديل يتعلم بس من حركات
        واضحة فعلاً، مش تذبذب عشوائي حوالي الصفر.
        """
        df = df.copy()
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        move = df["future_close"] - df["close"]

        if threshold is not None:
            df["target"] = np.where(df["pct_change"] > threshold, 2,
                            np.where(df["pct_change"] < -threshold, 0, 1))
            df.dropna(subset=["future_close"], inplace=True)
            df["target"] = df["target"].astype(int)
            return df

        if min_atr_mult and "atr" in df.columns:
            move_thresh = min_atr_mult * df["atr"]
            raw_target = np.where(move > move_thresh, 1,
                          np.where(move < -move_thresh, 0, -1))  # -1 = ضجيج، هيتشال
            df["target"] = raw_target
            n_before = len(df)
            df = df[df["target"] != -1].copy()
            n_after = len(df)
            logging.info(f"فلترة الهدف بـ ATR×{min_atr_mult}: اتشال {n_before - n_after} "
                          f"صف ضجيج من أصل {n_before} ({(n_before-n_after)/max(n_before,1)*100:.1f}%)")
        else:
            df["target"] = (df["future_close"] > df["close"]).astype(int)

        df.dropna(subset=["future_close"], inplace=True)
        df["target"] = df["target"].astype(int)
        return df

    def create_target_triple_barrier(self, df, horizon, atr_sl_mult, atr_tp_mult):
        """
        Triple-barrier labeling (زي طريقة López de Prado المعروفة في الكمّي):
        بدل ما نسأل "هل السعر أعلى بعد N شمعة؟" (سؤال ضعيف وضجيج عالي)،
        بنسأل السؤال اللي فعلاً بيحصل وقت التداول: "لو فتحنا صفقة شراء
        دلوقتي بنفس TP/SL اللي الباك تيستر هيستخدمهم، هل TP هيتحقق قبل
        SL خلال أفق الأفق الزمني ده؟"
        - target=1: TP اتحقق الأول (صفقة رابحة)
        - target=0: SL اتحقق الأول (صفقة خسرانة)
        - بيتشال (مش 1 ولا 0): مفيش حسم واضح خلال الأفق — حالة غامضة
          مالهاش لازمة تتعلم منها.
        ده بيخلي هدف التدريب مطابق تماماً لآلية التداول الفعلية، مش
        مقياس منفصل عنها.
        """
        df = df.copy()
        c = df["close"].values
        h = df["high"].values
        l = df["low"].values
        atr = df["atr"].values
        n = len(df)
        target = np.full(n, -1, dtype=int)

        for i in range(n - 1):
            a = atr[i]
            if np.isnan(a) or a <= 0:
                continue
            entry = c[i]
            tp = entry + atr_tp_mult * a
            sl = entry - atr_sl_mult * a
            end = min(i + 1 + horizon, n)
            for j in range(i + 1, end):
                if h[j] >= tp:
                    target[i] = 1
                    break
                if l[j] <= sl:
                    target[i] = 0
                    break

        df["target"] = target
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        n_before = len(df)
        df = df[df["target"] != -1].copy()
        n_after = len(df)
        logging.info(f"Triple-barrier target: اتشال {n_before - n_after} صف غامض "
                      f"(مفيش TP ولا SL اتحقق خلال {horizon} شمعة) من أصل {n_before} "
                      f"({(n_before-n_after)/max(n_before,1)*100:.1f}%) — الباقي حسم واضح")
        df["target"] = df["target"].astype(int)
        return df

    def fit_scaler(self, X):
        self.scaler.fit(X)
        self.scaler_fitted = True
        if isinstance(X, pd.DataFrame):
            self.feature_columns = list(X.columns)

    def transform(self, X):
        if not self.scaler_fitted:
            raise RuntimeError("الـ scaler لازم يتدرب أولاً (fit_scaler)")
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_columns]
        return self.scaler.transform(X)

    def fit_transform(self, X):
        self.fit_scaler(X)
        return self.transform(X)


    # ── build() — alias موحّد يستخدمه ForexSignalEngine لكل المدارس ──
    def build(self, df, config):
        return self.create_features(df, config, shift=True)


class SMCFeatureEngineerJPY:
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted = False

    # ── 1) Time / Sessions / Kill Zones (بتوقيت UTC — الفريمات
    #        كلها جايه من مصدر واحد فالتوقيت النسبي متسق) ──────
    def add_sessions_and_killzones(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        # USD/JPY sessions — طوكيو ولندن-نيويورك overlap كلاهما نشيط
        # (بيان اقتصادي ياباني + BoJ في نصف الأول، Fed/US data في التاني)
        df["is_tokyo"]  = ((h >= 0) & (h < 6)).astype(int)   # جلسة طوكيو 00-06 UTC
        df["is_asia"]   = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"] = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]     = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]= ((h >= 12) & (h < 16)).astype(int)
        df["is_boj_window"] = ((h >= 2) & (h < 4)).astype(int)   # نافذة قرارات BoJ
        df["is_us_data_window"] = ((h >= 12) & (h < 14)).astype(int)  # NFP/CPI الأمريكي
        df["is_tokyo_fix"] = ((h == 0) & (dt.dt.minute < 30)).astype(int)  # Tokyo fixing 09:55 JST
        df["is_london_ny_prime"] = ((h >= 12) & (h < 16)).astype(int)

        # ICT Kill Zones التقريبية (UTC) — لو عايز دقة بالثانية اربطها
        # بتوقيت نيويورك الفعلي مع مراعاة DST.
        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = ((h == 14)).astype(int)   # 10-11 NY ≈ 14 UTC
        df["kz_silver_bullet_pm"] = ((h == 19)).astype(int)   # 2-3 NY PM ≈ 19 UTC
        df["is_friday"] = (df["day_of_week"] == 4).astype(int)

        # Asian session range (لسبب Judas Swing عند لندن) — لكل يوم
        df["date_only"] = dt.dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan
        df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"] = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(
            lambda s: s.ffill().bfill()
        )
        df["asia_low"] = df.groupby("date_only")["asia_low"].transform(
            lambda s: s.ffill().bfill()
        )
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df

    # ── 2) Base indicators لازمة للـ confluence (ATR أساسي لكل حاجة) ──
    def compute_base_indicators(self, df):
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]

        tr = pd.concat([
            h - l, (h - c.shift()).abs(), (l - c.shift()).abs()
        ], axis=1).max(axis=1)
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c

        df["ema_50"] = c.ewm(span=50).mean()
        df["ema_200"] = c.ewm(span=200).mean()
        df["trend_filter"] = (df["ema_50"] > df["ema_200"]).astype(int)

        df["body_size"] = (c - o).abs()
        df["candle_range"] = (h - l)
        df["upper_wick"] = h - c.where(c >= o, o)
        df["lower_wick"] = c.where(c <= o, o) - l
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["returns"] = c.pct_change()
        return df

    # ── 3) Swing Points (fractals) — نقاط تأكدت فعلاً (لا lookahead) ──
    def add_swing_points(self, df, lookback=5):
        df = df.copy()
        h, l = df["high"], df["low"]
        n = len(df)
        is_sw_high = np.zeros(n, dtype=int)
        is_sw_low  = np.zeros(n, dtype=int)

        for i in range(lookback, n - lookback):
            window_h = h.iloc[i - lookback:i + lookback + 1]
            window_l = l.iloc[i - lookback:i + lookback + 1]
            if h.iloc[i] == window_h.max() and (window_h == h.iloc[i]).sum() == 1:
                is_sw_high[i] = 1
            if l.iloc[i] == window_l.min() and (window_l == l.iloc[i]).sum() == 1:
                is_sw_low[i] = 1

        # التأكيد بيحصل فعلياً بعد `lookback` شمعة إضافية (لازم نشوف يمين
        # النقطة عشان نتأكد إنها قمة/قاع) — نزيح العلم لقدام بمقدار lookback
        # عشان الفيتشور يبقى معروف "وقت" التأكيد الحقيقي، مش وقت حدوثه.
        confirmed_high = pd.Series(is_sw_high, index=df.index).shift(lookback).fillna(0).astype(int)
        confirmed_low  = pd.Series(is_sw_low,  index=df.index).shift(lookback).fillna(0).astype(int)

        df["swing_high_flag"] = confirmed_high
        df["swing_low_flag"] = confirmed_low
        # قيمة آخر سوينج مؤكد (ffill) — يمثل آخر قمة/قاع "معروفة" في وقتها
        df["last_swing_high"] = df["high"].where(confirmed_high == 1).ffill()
        df["last_swing_low"]  = df["low"].where(confirmed_low == 1).ffill()
        return df

    # ── 4) Market Structure: BOS / CHoCH على أساس السوينجات المؤكدة ──
    def add_market_structure_ict(self, df):
        df = df.copy()
        c = df["close"]
        prev_sw_high = df["last_swing_high"].shift(1)
        prev_sw_low  = df["last_swing_low"].shift(1)

        df["bos_up"]   = (c > prev_sw_high).astype(int)
        df["bos_down"] = (c < prev_sw_low).astype(int)

        # تتبع الاتجاه الحالي: 1 صاعد / -1 هابط / 0 غير محدد
        structure = np.zeros(len(df), dtype=int)
        cur = 0
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        for i in range(len(df)):
            if bos_up[i] == 1:
                cur = 1
            elif bos_down[i] == 1:
                cur = -1
            structure[i] = cur
        df["market_structure_trend"] = structure

        # CHoCH = كسر عكس اتجاه الترند الحالي (تغيير الشخصية)
        prev_trend = pd.Series(structure, index=df.index).shift(1).fillna(0)
        df["choch_bullish"] = ((df["bos_up"] == 1) & (prev_trend == -1)).astype(int)
        df["choch_bearish"] = ((df["bos_down"] == 1) & (prev_trend == 1)).astype(int)

        df["dist_to_last_swing_high"] = (df["last_swing_high"] - c) / (c + 1e-9)
        df["dist_to_last_swing_low"]  = (c - df["last_swing_low"]) / (c + 1e-9)
        return df

    # ── 5) Fair Value Gaps (3-candle imbalance) ──
    def add_fair_value_gaps(self, df):
        df = df.copy()
        h, l, c, o = df["high"].values, df["low"].values, df["close"].values, df["open"].values
        atr = df["atr"].values
        n = len(df)
        fvg_bull = np.zeros(n); fvg_bear = np.zeros(n)
        fvg_bull_top = np.full(n, np.nan); fvg_bull_bot = np.full(n, np.nan)
        fvg_bear_top = np.full(n, np.nan); fvg_bear_bot = np.full(n, np.nan)
        fvg_bull_quality_at_formation = np.full(n, np.nan)
        fvg_bear_quality_at_formation = np.full(n, np.nan)

        for i in range(2, n):
            a = atr[i] if not np.isnan(atr[i]) and atr[i] > 0 else np.nan
            if l[i] > h[i - 2]:                      # Bullish FVG
                fvg_bull[i] = 1
                fvg_bull_top[i] = l[i]
                fvg_bull_bot[i] = h[i - 2]
                if not np.isnan(a):
                    gap_size_atr = (l[i] - h[i - 2]) / a
                    # الشمعة اللي كوّنت الفجوة (i-1 عادة) كانت إزاحة حقيقية
                    # (جسم كبير) ولا حركة عادية؟ فجوة من إزاحة أقوى بكتير.
                    origin_body = abs(c[i - 1] - o[i - 1])
                    is_disp_origin = 1.0 if origin_body > 1.5 * a else 0.5
                    fvg_bull_quality_at_formation[i] = min(gap_size_atr, 2.0) / 2.0 * is_disp_origin
            if h[i] < l[i - 2]:                       # Bearish FVG
                fvg_bear[i] = 1
                fvg_bear_top[i] = l[i - 2]
                fvg_bear_bot[i] = h[i]
                if not np.isnan(a):
                    gap_size_atr = (l[i - 2] - h[i]) / a
                    origin_body = abs(c[i - 1] - o[i - 1])
                    is_disp_origin = 1.0 if origin_body > 1.5 * a else 0.5
                    fvg_bear_quality_at_formation[i] = min(gap_size_atr, 2.0) / 2.0 * is_disp_origin

        df["fvg_bullish"] = fvg_bull.astype(int)
        df["fvg_bearish"] = fvg_bear.astype(int)

        # آخر FVG معروف (ffill) + نسبة امتلائه بالسعر الحالي
        last_bull_top = pd.Series(fvg_bull_top, index=df.index).ffill()
        last_bull_bot = pd.Series(fvg_bull_bot, index=df.index).ffill()
        last_bear_top = pd.Series(fvg_bear_top, index=df.index).ffill()
        last_bear_bot = pd.Series(fvg_bear_bot, index=df.index).ffill()
        last_bull_quality = pd.Series(fvg_bull_quality_at_formation, index=df.index).ffill().fillna(0)
        last_bear_quality = pd.Series(fvg_bear_quality_at_formation, index=df.index).ffill().fillna(0)

        c_s = df["close"]
        bull_range = (last_bull_top - last_bull_bot).replace(0, np.nan)
        bear_range = (last_bear_top - last_bear_bot).replace(0, np.nan)
        df["dist_to_bull_fvg"] = (c_s - last_bull_bot) / (c_s + 1e-9)
        df["dist_to_bear_fvg"] = (last_bear_top - c_s) / (c_s + 1e-9)
        df["bull_fvg_fill_pct"] = ((last_bull_top - c_s) / bull_range).clip(0, 1).fillna(0)
        df["bear_fvg_fill_pct"] = ((c_s - last_bear_bot) / bear_range).clip(0, 1).fillna(0)

        # FVG Quality Score: يدمج حجم الفجوة نسبة لـ ATR (فجوة كبيرة =
        # اختلال أوضح)، حداثة الامتلاء (فجوة اتلمت 90% ضعيفة)، ومصدر
        # الفجوة (اتكونت من شمعة إزاحة قوية ولا حركة عادية).
        df["fvg_bull_quality"] = (last_bull_quality * (1 - df["bull_fvg_fill_pct"])).clip(0, 1)
        df["fvg_bear_quality"] = (last_bear_quality * (1 - df["bear_fvg_fill_pct"])).clip(0, 1)
        return df

    # ── 6) Order Blocks (آخر شمعة معاكسة قبل حركة إزاحة تكسر الهيكل) ──
    def add_order_blocks(self, df, disp_mult=1.5, max_lookback=6):
        """
        نسخة محسّنة عن الأول: بدل ما ناخد الشمعة اللي قبل الإزاحة مباشرة
        (اللي ممكن تكون مش الـ OB الحقيقي لو فيه أكتر من شمعة بنفس
        الاتجاه قبل الانعكاس)، بندور فعلياً على *آخر* شمعة معاكسة قبل
        شمعة الإزاحة (زي تعريف ICT الأصلي)، وبنضيف:
          - ob_strength: قوة الـ OB نسبة لحجم شمعة الإزاحة اللي كوّنته
          - mitigated: هل السعر رجع لمنطقة الـ OB بعد تكوينه
          - breaker: OB اتـ mitigated وبعدين السعر قفل خارجها بالكامل
            (يعني اتكسر فعلاً وممكن يتحول لدعم/مقاومة معاكسة)
        """
        df = df.copy()
        o, c, h, l = df["open"].values, df["close"].values, df["high"].values, df["low"].values
        atr = df["atr"].values
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        n = len(df)

        bull_ob_top = np.full(n, np.nan); bull_ob_bot = np.full(n, np.nan)
        bear_ob_top = np.full(n, np.nan); bear_ob_bot = np.full(n, np.nan)
        bull_ob_strength = np.full(n, np.nan); bear_ob_strength = np.full(n, np.nan)
        bull_mitigated = np.zeros(n, dtype=int); bear_mitigated = np.zeros(n, dtype=int)
        bull_breaker = np.zeros(n, dtype=int); bear_breaker = np.zeros(n, dtype=int)
        bull_ob_age = np.full(n, np.nan); bear_ob_age = np.full(n, np.nan)
        bull_breaker_strength = np.full(n, np.nan); bear_breaker_strength = np.full(n, np.nan)

        cur_bull_top = cur_bull_bot = np.nan
        cur_bear_top = cur_bear_bot = np.nan
        cur_bull_mitigated = cur_bear_mitigated = False
        cur_bull_broken = cur_bear_broken = False
        cur_bull_formed_at = cur_bear_formed_at = None
        cur_bull_breaker_strength = cur_bear_breaker_strength = np.nan

        for i in range(1, n):
            body = abs(c[i] - o[i])
            is_displacement = (not np.isnan(atr[i])) and atr[i] > 0 and body > disp_mult * atr[i]

            # Bullish OB: امسح لورا لحد آخر شمعة هابطة حقيقية قبل الإزاحة
            if bos_up[i] == 1 and is_displacement and c[i] > o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] < o[j]:  # أول شمعة هابطة نلاقيها بالرجوع للخلف
                        cur_bull_top, cur_bull_bot = h[j], l[j]
                        cur_bull_mitigated, cur_bull_broken = False, False
                        cur_bull_formed_at = i
                        cur_bull_breaker_strength = np.nan
                        break
                    if c[j] > o[j] and back > 1:
                        # سلسلة شموع صاعدة متتالية — نوقف الدوران، مفيش OB واضح
                        break

            # Bearish OB: نفس المنطق بس معكوس
            if bos_down[i] == 1 and is_displacement and c[i] < o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] > o[j]:
                        cur_bear_top, cur_bear_bot = h[j], l[j]
                        cur_bear_mitigated, cur_bear_broken = False, False
                        cur_bear_formed_at = i
                        cur_bear_breaker_strength = np.nan
                        break
                    if c[j] < o[j] and back > 1:
                        break

            # تتبع الـ mitigation: هل السعر الحالي رجع لمنطقة الـ OB بعد تكوينه؟
            if not np.isnan(cur_bull_bot) and l[i] <= cur_bull_top and not cur_bull_mitigated:
                cur_bull_mitigated = True
            if not np.isnan(cur_bear_top) and h[i] >= cur_bear_bot and not cur_bear_mitigated:
                cur_bear_mitigated = True

            # Breaker: اتـ mitigated وبعدين السعر قفل بره المنطقة بالكامل (اتكسر فعلاً)
            # القوة = مسافة الإغلاق وراء حدود الـ OB نسبة لـ ATR — كسر
            # بمسافة كبيرة (زخم قوي) أقوى بكتير من كسر بالكاد عدّى الحد.
            if cur_bull_mitigated and not np.isnan(cur_bull_bot) and c[i] < cur_bull_bot:
                cur_bull_broken = True
                if not np.isnan(atr[i]) and atr[i] > 0:
                    cur_bull_breaker_strength = min((cur_bull_bot - c[i]) / atr[i], 3.0) / 3.0
            if cur_bear_mitigated and not np.isnan(cur_bear_top) and c[i] > cur_bear_top:
                cur_bear_broken = True
                if not np.isnan(atr[i]) and atr[i] > 0:
                    cur_bear_breaker_strength = min((c[i] - cur_bear_top) / atr[i], 3.0) / 3.0

            bull_ob_top[i], bull_ob_bot[i] = cur_bull_top, cur_bull_bot
            bear_ob_top[i], bear_ob_bot[i] = cur_bear_top, cur_bear_bot
            if not np.isnan(atr[i]) and atr[i] > 0:
                if not np.isnan(cur_bull_top):
                    bull_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
                if not np.isnan(cur_bear_top):
                    bear_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
            bull_mitigated[i] = int(cur_bull_mitigated)
            bear_mitigated[i] = int(cur_bear_mitigated)
            bull_breaker[i] = int(cur_bull_broken)
            bear_breaker[i] = int(cur_bear_broken)
            bull_ob_age[i] = (i - cur_bull_formed_at) if cur_bull_formed_at is not None else np.nan
            bear_ob_age[i] = (i - cur_bear_formed_at) if cur_bear_formed_at is not None else np.nan
            bull_breaker_strength[i] = cur_bull_breaker_strength
            bear_breaker_strength[i] = cur_bear_breaker_strength

        c_s = df["close"]
        df["bull_ob_top"] = bull_ob_top
        df["bull_ob_bot"] = bull_ob_bot
        df["bear_ob_top"] = bear_ob_top
        df["bear_ob_bot"] = bear_ob_bot
        df["bull_ob_strength"] = bull_ob_strength
        df["bear_ob_strength"] = bear_ob_strength
        df["bull_ob_mitigated"] = bull_mitigated
        df["bear_ob_mitigated"] = bear_mitigated
        df["bull_breaker_block"] = bull_breaker
        df["bear_breaker_block"] = bear_breaker
        df["dist_to_bull_ob"] = (c_s - df["bull_ob_bot"]) / (c_s + 1e-9)
        df["dist_to_bear_ob"] = (df["bear_ob_top"] - c_s) / (c_s + 1e-9)
        df["price_inside_bull_ob"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 0)
        ).astype(int)
        df["price_inside_bear_ob"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 0)
        ).astype(int)

        # Mitigation Block: OB اتلمس قبل كده (mitigated) — منطقة رجعة
        # شائعة قبل الاستمرار، مختلفة عن OB الطازج. بنعلّم لو السعر حالياً
        # راجع داخل منطقة OB اتلمست قبل كده (إعادة اختبار).
        df["in_mitigation_zone_bull"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 1)
        ).astype(int)
        df["in_mitigation_zone_bear"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 1)
        ).astype(int)

        # Breaker Block: مسافة السعر عن أقرب Breaker — لو قريب منها،
        # ده منطقة يُتوقع تتحول لدعم/مقاومة معاكسة للـ OB الأصلي.
        bull_breaker_level = pd.Series(
            np.where(bull_breaker == 1, bull_ob_bot, np.nan), index=df.index
        ).ffill()
        bear_breaker_level = pd.Series(
            np.where(bear_breaker == 1, bear_ob_top, np.nan), index=df.index
        ).ffill()
        df["dist_to_bull_breaker"] = ((c_s - bull_breaker_level) / (c_s + 1e-9)).fillna(0)
        df["dist_to_bear_breaker"] = ((bear_breaker_level - c_s) / (c_s + 1e-9)).fillna(0)

        # Order Block Age/Freshness: OB لسه عمره قليل (شمعات قليلة من
        # تكوينه) أقوى بكتير من OB عدى عليه وقت طويل من غير ما يتلمس أو
        # يتكسر — الفريشنس بتتناقص أسّياً مع الوقت (half-life ~20 شمعة).
        df["bull_ob_age"] = pd.Series(bull_ob_age, index=df.index).fillna(999)
        df["bear_ob_age"] = pd.Series(bear_ob_age, index=df.index).fillna(999)
        df["bull_ob_freshness"] = np.exp(-df["bull_ob_age"] / 20.0)
        df["bear_ob_freshness"] = np.exp(-df["bear_ob_age"] / 20.0)

        # Breaker Block Strength: مسافة الكسر الفعلي وراء حدود OB نسبة
        # لـ ATR — بيفرّق بين breaker قوي (زخم واضح خلف الكسر) وbreaker
        # ضعيف (بالكاد عدّى الحد ممكن يرجع تاني بسهولة).
        df["bull_breaker_strength"] = pd.Series(bull_breaker_strength, index=df.index).fillna(0)
        df["bear_breaker_strength"] = pd.Series(bear_breaker_strength, index=df.index).fillna(0)
        return df

    # ── 7) Liquidity: Equal Highs/Lows + Sweeps (صيد الوقف) ──
    def add_liquidity(self, df, eq_tol=0.04, sweep_lookback=20):
        df = df.copy()
        h, l, c = df["high"], df["low"], df["close"]

        roll_high = h.rolling(sweep_lookback).max()
        roll_low = l.rolling(sweep_lookback).min()

        # Equal highs/lows: القمة الحالية قريبة جداً من أعلى قمة بالنافذة
        df["eq_highs"] = ((roll_high - h).abs() / (c + 1e-9) < eq_tol).astype(int)
        df["eq_lows"]  = ((roll_low - l).abs() / (c + 1e-9) < eq_tol).astype(int)

        prev_roll_high = roll_high.shift(1)
        prev_roll_low = roll_low.shift(1)
        # Sweep up: كسر أعلى القمم بالفتيل ثم إغلاق تحتها (صيد سيولة شراء)
        df["liquidity_sweep_up"] = (
            (h > prev_roll_high) & (c < prev_roll_high)
        ).astype(int)
        # Sweep down: كسر أدنى القيعان بالفتيل ثم إغلاق فوقها
        df["liquidity_sweep_down"] = (
            (l < prev_roll_low) & (c > prev_roll_low)
        ).astype(int)

        df["dist_to_buyside_liquidity"] = (roll_high - c) / (c + 1e-9)
        df["dist_to_sellside_liquidity"] = (c - roll_low) / (c + 1e-9)
        return df

    # ── 8) Premium / Discount + OTE (61.8%-79% فيبوناتشي) ──
    def add_premium_discount(self, df):
        df = df.copy()
        c = df["close"]
        swing_high = df["last_swing_high"]
        swing_low = df["last_swing_low"]
        rng = (swing_high - swing_low).replace(0, np.nan)

        pos = (c - swing_low) / rng
        df["pd_position"] = pos.clip(0, 1).fillna(0.5)
        df["is_premium"] = (df["pd_position"] > 0.5).astype(int)
        df["is_discount"] = (df["pd_position"] <= 0.5).astype(int)
        # OTE: منطقة الدخول المثلى — خصم عميق (شراء) أو خصم علوي (بيع)
        df["in_ote_bullish"] = ((df["pd_position"] >= 0.21) & (df["pd_position"] <= 0.38)).astype(int)
        df["in_ote_bearish"] = ((df["pd_position"] >= 0.62) & (df["pd_position"] <= 0.79)).astype(int)
        return df

    # ── 9) Displacement candles (حركة إزاحة مؤسساتية) ──
    def add_displacement(self, df, mult=1.5):
        df = df.copy()
        body = df["body_size"]
        df["displacement"] = (body > mult * df["atr"]).astype(int)
        df["displacement_bullish"] = (
            (df["displacement"] == 1) & (df["close"] > df["open"])
        ).astype(int)
        df["displacement_bearish"] = (
            (df["displacement"] == 1) & (df["close"] < df["open"])
        ).astype(int)

        # Displacement Confirmation: شمعة الإزاحة لوحدها ممكن تكون فخ —
        # التأكيد الحقيقي إن الشمعة اللي بعدها تكمل نفس الاتجاه (مش ترجع
        # فوراً). ده بيفرّق بين إزاحة مؤسساتية حقيقية وحركة عابرة.
        next_close = df["close"].shift(-1)
        next_open = df["open"].shift(-1)
        df["displacement_confirmed_bull"] = (
            (df["displacement_bullish"] == 1) & (next_close > next_open) &
            (next_close > df["close"])
        ).astype(int)
        df["displacement_confirmed_bear"] = (
            (df["displacement_bearish"] == 1) & (next_close < next_open) &
            (next_close < df["close"])
        ).astype(int)
        return df

    # ── 10) Inducement / Fakeout: كسر وهمي لمستوى ثانوي (سوينج صغير)
    #         بيجذب المتداولين قبل الحركة الحقيقية، ثم السعر بيرتد فوراً
    #         من غير استمرار — ده مختلف عن الـ BOS الحقيقي على السوينج
    #         الرئيسي. ──
    def add_inducement(self, df, minor_lookback=2, revert_window=3):
        df = df.copy()
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        is_minor_high = np.zeros(n, dtype=int)
        is_minor_low = np.zeros(n, dtype=int)
        for i in range(minor_lookback, n - minor_lookback):
            wh = h[i - minor_lookback:i + minor_lookback + 1]
            wl = l[i - minor_lookback:i + minor_lookback + 1]
            if h[i] == wh.max() and (wh == h[i]).sum() == 1:
                is_minor_high[i] = 1
            if l[i] == wl.min() and (wl == l[i]).sum() == 1:
                is_minor_low[i] = 1
        confirmed_minor_high = pd.Series(is_minor_high, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        confirmed_minor_low = pd.Series(is_minor_low, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        last_minor_high = df["high"].where(confirmed_minor_high == 1).ffill()
        last_minor_low = df["low"].where(confirmed_minor_low == 1).ffill()

        inducement_bull = np.zeros(n, dtype=int)  # كسر وهمي لقاع ثانوي ثم ارتداد صاعد
        inducement_bear = np.zeros(n, dtype=int)  # كسر وهمي لقمة ثانوية ثم ارتداد هابط
        lml = last_minor_low.values
        lmh = last_minor_high.values
        for i in range(revert_window, n):
            # هل حصل كسر لقاع ثانوي في الشمعات الأخيرة، وبعدها السعر
            # رجع فوق المستوى بسرعة (خلال revert_window) من غير استمرار هبوط؟
            if not np.isnan(lml[i - revert_window]) and l[i - revert_window:i].min() < lml[i - revert_window] and c[i] > lml[i - revert_window]:
                inducement_bull[i] = 1
            if not np.isnan(lmh[i - revert_window]) and h[i - revert_window:i].max() > lmh[i - revert_window] and c[i] < lmh[i - revert_window]:
                inducement_bear[i] = 1

        df["inducement_bull"] = inducement_bull
        df["inducement_bear"] = inducement_bear
        return df

    # ── 11) Liquidity Void / Raid: فراغ سعري (منطقة اتقطعت بسرعة من غير
    #          تداول كافي فيها — شبيهة بالـ FVG لكن أوسع) + Raid (اختراق
    #          عنيف لمنطقة سيولة، أقوى من مجرد sweep عادي). ──
    def add_liquidity_void_raid(self, df, void_atr_mult=2.0, raid_atr_mult=0.5):
        df = df.copy()
        atr_safe = df["atr"].replace(0, np.nan)
        # Void: شمعة واحدة بحركة ضخمة (أكبر من FVG العادي) بتسيب فراغ
        # سعري خلفها لسه ما اتلمسش.
        df["liquidity_void"] = (df["candle_range"] > void_atr_mult * df["atr"]).astype(int)
        void_top = df["high"].where(df["liquidity_void"] == 1).ffill()
        void_bot = df["low"].where(df["liquidity_void"] == 1).ffill()
        df["dist_to_liquidity_void"] = ((df["close"] - void_bot) / (df["close"] + 1e-9)).fillna(0)
        # Void Strength: مش بس "فيه فراغ ولا لأ" — حجم الفراغ نفسه نسبة
        # لـ ATR، فراغ 4×ATR أقوى بكتير من فراغ 2.1×ATR بالكاد.
        df["liquidity_void_strength"] = ((df["candle_range"] / atr_safe).fillna(0) / void_atr_mult).clip(0, 3)

        # Raid: sweep عنيف (الفتيل تعدى مستوى السيولة بمسافة معتبرة نسبة
        # لـ ATR، مش مجرد تعدي بسيط) — يميّز صيد سيولة قوي عن اختراق ضعيف.
        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        df["liquidity_raid_up"] = (
            (df.get("liquidity_sweep_up", 0) == 1) & (upper_wick_atr > raid_atr_mult)
        ).astype(int)
        df["liquidity_raid_down"] = (
            (df.get("liquidity_sweep_down", 0) == 1) & (lower_wick_atr > raid_atr_mult)
        ).astype(int)
        # Raid Strength: قوة الاختراق الفعلية (مش بس تحقق شرط أدنى) —
        # فتيل 2×ATR أقوى بكتير من فتيل 0.51×ATR بالكاد عدّى العتبة.
        df["liquidity_raid_up_strength"] = (df["liquidity_raid_up"] * upper_wick_atr).clip(0, 3)
        df["liquidity_raid_down_strength"] = (df["liquidity_raid_down"] * lower_wick_atr).clip(0, 3)

        # Liquidity Grab Confirmation: صيد السيولة (Raid/Sweep) لوحده
        # ممكن يكون ضجيج — التأكيد الحقيقي إن حركة انعكاس فعلية (CHoCH
        # أو إزاحة مؤكدة) بتتبعه خلال شمعات قليلة، مش مجرد فتيل عابر.
        confirm_window = 3
        raid_down_recent = df.get("liquidity_raid_down", pd.Series(0, index=df.index)).rolling(
            confirm_window, min_periods=1).max()
        raid_up_recent = df.get("liquidity_raid_up", pd.Series(0, index=df.index)).rolling(
            confirm_window, min_periods=1).max()
        reversal_signal_bull = (
            (df.get("choch_bullish", 0) == 1) | (df.get("displacement_confirmed_bull", 0) == 1)
        ).astype(int)
        reversal_signal_bear = (
            (df.get("choch_bearish", 0) == 1) | (df.get("displacement_confirmed_bear", 0) == 1)
        ).astype(int)
        df["liquidity_grab_confirmed_bull"] = (
            (raid_down_recent == 1) & (reversal_signal_bull == 1)
        ).astype(int)
        df["liquidity_grab_confirmed_bear"] = (
            (raid_up_recent == 1) & (reversal_signal_bear == 1)
        ).astype(int)
        return df

    # ── 12) Session Momentum: زخم السعر من بداية الجلسة الحالية (آسيا/
    #          لندن/نيويورك) — يفيد في تأكيد اتجاه الجلسة الحالية. ──
    def add_session_momentum(self, df):
        df = df.copy()
        df["_date_only"] = df["datetime"].dt.date
        df["_session_id"] = (
            df["_date_only"].astype(str) + "_" +
            np.where(df["is_asia"] == 1, "asia",
            np.where(df["is_london"] == 1, "london",
            np.where(df["is_ny"] == 1, "ny", "other")))
        )
        session_open = df.groupby("_session_id")["open"].transform("first")
        df["session_momentum"] = ((df["close"] - session_open) / (session_open + 1e-9))
        df["session_momentum_atr"] = (df["close"] - session_open) / (df["atr"].replace(0, np.nan) + 1e-9)
        df["session_momentum_atr"] = df["session_momentum_atr"].fillna(0)
        df.drop(columns=["_date_only", "_session_id"], inplace=True)
        return df

    # ── 10) Confluence Score: دمج كل إشارات SMC في مقياس واحد لكل اتجاه.
    #         بدل ما الموديل يحاول يوازن بين عشرات الأعلام المنفصلة بنفسه،
    #         بنديله مقياس مُجمَّع جاهز بيعبّر عن "قد إيه الإعداد قوي" —
    #         ده بيقلل الحمل على الموديل ويوضحله الإشارة المركّبة. ──
    def add_confluence_score(self, df):
        df = df.copy()
        fresh_bull_ob = (df.get("price_inside_bull_ob", 0) == 1).astype(int)
        fresh_bear_ob = (df.get("price_inside_bear_ob", 0) == 1).astype(int)
        ob_strength_bull = df.get("bull_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5
        ob_strength_bear = df.get("bear_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5

        # FVG بتفقد قيمتها كإشارة كل ما اتلمت أكتر — فجوة اتلمت 80% مش
        # نفس قوة فجوة لسه طازجة 100%. بنستخدم fvg_bull/bear_quality
        # المُحسوبة مسبقاً (بتدمج حجم الفجوة نسبة لـ ATR + الحداثة +
        # مصدر التكوين) بدل مقياس تقريبي محدود.
        fvg_bull_component = df.get("fvg_bull_quality", pd.Series(0, index=df.index)).fillna(0)
        fvg_bear_component = df.get("fvg_bear_quality", pd.Series(0, index=df.index)).fillna(0)

        # اتفاق مع Premium/Discount: شراء في Discount وبيع في Premium بيقوّي
        # الإعداد؛ شراء في Premium (عكس المنطق) بيضعّفه بدل ما يتجاهل.
        pd_pos = df.get("pd_position", pd.Series(0.5, index=df.index))
        pd_align_bull = (1 - pd_pos).clip(0, 1)   # كل ما كنا في خصم أعمق كل ما أحسن للشراء
        pd_align_bear = pd_pos.clip(0, 1)         # كل ما كنا في علاوة أعلى كل ما أحسن للبيع

        # قوة الـ liquidity sweep نفسها (مش بس حصل ولا لأ) عن طريق حجم
        # الفتيل نسبة للـ ATR — sweep بفتيل كبير أقوى من sweep بفتيل بسيط.
        atr_safe = df.get("atr", pd.Series(np.nan, index=df.index)).replace(0, np.nan)
        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        sweep_down_strength = df.get("liquidity_sweep_down", 0) * (0.5 + 0.5 * lower_wick_atr)
        sweep_up_strength = df.get("liquidity_sweep_up", 0) * (0.5 + 0.5 * upper_wick_atr)

        # Liquidity Grab Probability: مقياس SMC مركزي — احتمالية إن السعر
        # حالياً في منطقة صيد سيولة (قرب EQH/EQL + فتيل قوي + قرب حد
        # أعلى/أدنى نطاق حديث). ده جوهر "نموذج رسم السيولة" في SMC —
        # السعر بيتحرك بحثاً عن سيولة قبل الحركة الحقيقية، فالاحتمال ده
        # بيوضح "هل احنا في منطقة صيد محتملة دلوقتي؟"
        eq_component = (df.get("eq_highs", 0).astype(float) + df.get("eq_lows", 0).astype(float)).clip(0, 1)
        dist_buyside = df.get("dist_to_buyside_liquidity", pd.Series(0, index=df.index)).abs()
        dist_sellside = df.get("dist_to_sellside_liquidity", pd.Series(0, index=df.index)).abs()
        proximity_score = (1 - (dist_buyside.clip(0, 0.01) / 0.01)).clip(0, 1) * 0.5 + \
                           (1 - (dist_sellside.clip(0, 0.01) / 0.01)).clip(0, 1) * 0.5
        df["liquidity_grab_probability"] = (
            0.4 * eq_component + 0.3 * proximity_score +
            0.15 * (upper_wick_atr + lower_wick_atr).clip(0, 1) +
            0.15 * (df.get("liquidity_raid_up", 0) + df.get("liquidity_raid_down", 0)).clip(0, 1)
        ).clip(0, 1)

        # OB الطازج بقى موزون بحداثته (Freshness) — نفس الـ OB لكن عمره
        # 40 شمعة من غير أي لمسة أضعف من نفس الـ OB عمره شمعتين بس.
        ob_freshness_bull = df.get("bull_ob_freshness", pd.Series(1.0, index=df.index)).fillna(1.0)
        ob_freshness_bear = df.get("bear_ob_freshness", pd.Series(1.0, index=df.index)).fillna(1.0)

        # مقياس سيولة مُجمَّع (Liquidity component) — بيدمج قوة الـ sweep،
        # قوة الـ raid، وقوة الـ void كلهم في مكوّن واحد بوزن أعلى، بدل
        # ما يتوزعوا مبعثرين بأوزان صغيرة منفصلة.
        void_strength = df.get("liquidity_void_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        raid_down_s = df.get("liquidity_raid_down_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        raid_up_s = df.get("liquidity_raid_up_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        liquidity_component_bull = (0.5 * sweep_down_strength + 0.3 * raid_down_s + 0.2 * void_strength).clip(0, 1)
        liquidity_component_bear = (0.5 * sweep_up_strength + 0.3 * raid_up_s + 0.2 * void_strength).clip(0, 1)
        # Grab لوحده أضعف من Grab متأكد بحركة انعكاس فعلية بعده — بنضيف
        # bonus بدل ما نعتمد على الـ raid الخام بس.
        liquidity_component_bull = (
            liquidity_component_bull + 0.3 * df.get("liquidity_grab_confirmed_bull", 0)
        ).clip(0, 1)
        liquidity_component_bear = (
            liquidity_component_bear + 0.3 * df.get("liquidity_grab_confirmed_bear", 0)
        ).clip(0, 1)
        breaker_component_bull = df.get("bull_breaker_strength", pd.Series(0, index=df.index)).fillna(0)
        breaker_component_bear = df.get("bear_breaker_strength", pd.Series(0, index=df.index)).fillna(0)
        df["smc_confluence_bull"] = (
            0.12 * fvg_bull_component
            + 0.20 * (fresh_bull_ob * ob_freshness_bull)
            + 0.09 * ob_strength_bull
            + 0.07 * df.get("in_ote_bullish", 0)
            + 0.05 * pd_align_bull
            + 0.09 * (df.get("displacement_confirmed_bull", df.get("displacement_bullish", 0)) * df.get("bos_up", 0))
            + 0.19 * liquidity_component_bull
            + 0.04 * df.get("choch_bullish", 0)
            + 0.05 * df.get("inducement_bull", 0)
            + 0.04 * df.get("in_mitigation_zone_bull", 0)
            + 0.06 * breaker_component_bull
        ).clip(0, 1.5)

        df["smc_confluence_bear"] = (
            0.12 * fvg_bear_component
            + 0.20 * (fresh_bear_ob * ob_freshness_bear)
            + 0.09 * ob_strength_bear
            + 0.07 * df.get("in_ote_bearish", 0)
            + 0.05 * pd_align_bear
            + 0.09 * (df.get("displacement_confirmed_bear", df.get("displacement_bearish", 0)) * df.get("bos_down", 0))
            + 0.19 * liquidity_component_bear
            + 0.04 * df.get("choch_bearish", 0)
            + 0.05 * df.get("inducement_bear", 0)
            + 0.04 * df.get("in_mitigation_zone_bear", 0)
            + 0.06 * breaker_component_bear
        ).clip(0, 1.5)

        df["smc_confluence_net"] = df["smc_confluence_bull"] - df["smc_confluence_bear"]
        # بوابة جودة: هل الإعداد قوي بما يكفي (≥3 عناصر متفقة تقريباً)؟
        # ده فيتشور مباشر يقدر الموديل يستخدمه كفلتر بدل ما يستنتجه بنفسه.
        df["smc_high_quality_bull"] = (df["smc_confluence_bull"] >= 0.6).astype(int)
        df["smc_high_quality_bear"] = (df["smc_confluence_bear"] >= 0.6).astype(int)
        return df

    # ── MAIN PIPELINE ──
    def create_features(self, df, config, shift=True):
        df = self.add_sessions_and_killzones(df)
        df = self.compute_base_indicators(df)
        df = self.add_swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self.add_market_structure_ict(df)
        df = self.add_fair_value_gaps(df)
        df = self.add_order_blocks(df)
        df = self.add_liquidity(df)
        df = self.add_premium_discount(df)
        df = self.add_displacement(df)
        df = self.add_inducement(df)
        df = self.add_liquidity_void_raid(df)
        df = self.add_session_momentum(df)
        df = self.add_confluence_score(df)

        exclude_from_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap", "is_friday",
            "kz_london_open", "kz_ny_am", "kz_london_close",
            "kz_silver_bullet_am", "kz_silver_bullet_pm",
        ]
        tech_cols = [c for c in df.columns if c not in exclude_from_shift]
        if shift:
            for col in tech_cols:
                df[col] = df[col].shift(1)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        warmup = max(50, len(df) // 20)
        df = df.iloc[warmup:].copy()
        df = df.ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                          "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    def create_target(self, df, horizon=1, min_atr_mult=None, threshold=None):
        """
        بدل ما نصنّف كل شمعة كـ up/down حتى لو الحركة تافهة (ضجيج)،
        بنفلتر بـ min_atr_mult: أي حركة أصغر من (min_atr_mult × ATR وقت
        الإشارة) بتتشال خالص من عينة التدريب — مش بتتحسب up ولا down.
        ده بيقلل noise الهدف بشكل كبير ويخلي الموديل يتعلم بس من حركات
        واضحة فعلاً، مش تذبذب عشوائي حوالي الصفر.
        """
        df = df.copy()
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        move = df["future_close"] - df["close"]

        if threshold is not None:
            df["target"] = np.where(df["pct_change"] > threshold, 2,
                            np.where(df["pct_change"] < -threshold, 0, 1))
            df.dropna(subset=["future_close"], inplace=True)
            df["target"] = df["target"].astype(int)
            return df

        if min_atr_mult and "atr" in df.columns:
            move_thresh = min_atr_mult * df["atr"]
            raw_target = np.where(move > move_thresh, 1,
                          np.where(move < -move_thresh, 0, -1))  # -1 = ضجيج، هيتشال
            df["target"] = raw_target
            n_before = len(df)
            df = df[df["target"] != -1].copy()
            n_after = len(df)
            logging.info(f"فلترة الهدف بـ ATR×{min_atr_mult}: اتشال {n_before - n_after} "
                          f"صف ضجيج من أصل {n_before} ({(n_before-n_after)/max(n_before,1)*100:.1f}%)")
        else:
            df["target"] = (df["future_close"] > df["close"]).astype(int)

        df.dropna(subset=["future_close"], inplace=True)
        df["target"] = df["target"].astype(int)
        return df

    def create_target_triple_barrier(self, df, horizon, atr_sl_mult, atr_tp_mult):
        """
        Triple-barrier labeling (زي طريقة López de Prado المعروفة في الكمّي):
        بدل ما نسأل "هل السعر أعلى بعد N شمعة؟" (سؤال ضعيف وضجيج عالي)،
        بنسأل السؤال اللي فعلاً بيحصل وقت التداول: "لو فتحنا صفقة شراء
        دلوقتي بنفس TP/SL اللي الباك تيستر هيستخدمهم، هل TP هيتحقق قبل
        SL خلال أفق الأفق الزمني ده؟"
        - target=1: TP اتحقق الأول (صفقة رابحة)
        - target=0: SL اتحقق الأول (صفقة خسرانة)
        - بيتشال (مش 1 ولا 0): مفيش حسم واضح خلال الأفق — حالة غامضة
          مالهاش لازمة تتعلم منها.
        ده بيخلي هدف التدريب مطابق تماماً لآلية التداول الفعلية، مش
        مقياس منفصل عنها.
        """
        df = df.copy()
        c = df["close"].values
        h = df["high"].values
        l = df["low"].values
        atr = df["atr"].values
        n = len(df)
        target = np.full(n, -1, dtype=int)

        for i in range(n - 1):
            a = atr[i]
            if np.isnan(a) or a <= 0:
                continue
            entry = c[i]
            tp = entry + atr_tp_mult * a
            sl = entry - atr_sl_mult * a
            end = min(i + 1 + horizon, n)
            for j in range(i + 1, end):
                if h[j] >= tp:
                    target[i] = 1
                    break
                if l[j] <= sl:
                    target[i] = 0
                    break

        df["target"] = target
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        n_before = len(df)
        df = df[df["target"] != -1].copy()
        n_after = len(df)
        logging.info(f"Triple-barrier target: اتشال {n_before - n_after} صف غامض "
                      f"(مفيش TP ولا SL اتحقق خلال {horizon} شمعة) من أصل {n_before} "
                      f"({(n_before-n_after)/max(n_before,1)*100:.1f}%) — الباقي حسم واضح")
        df["target"] = df["target"].astype(int)
        return df

    def fit_scaler(self, X):
        self.scaler.fit(X)
        self.scaler_fitted = True
        if isinstance(X, pd.DataFrame):
            self.feature_columns = list(X.columns)

    def transform(self, X):
        if not self.scaler_fitted:
            raise RuntimeError("الـ scaler لازم يتدرب أولاً (fit_scaler)")
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_columns]
        return self.scaler.transform(X)

    def fit_transform(self, X):
        self.fit_scaler(X)
        return self.transform(X)


    # ── build() — alias موحّد يستخدمه ForexSignalEngine لكل المدارس ──
    def build(self, df, config):
        return self.create_features(df, config, shift=True)


class ICTFeatureEngineerAUD:
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted = False

    def add_sessions_and_killzones(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        # AUD/USD sessions — سيدني/طوكيو هي الأهم
        df["is_sydney"] = ((h >= 21) | (h < 6)).astype(int)
        df["is_asia"]   = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"] = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]     = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]= ((h >= 12) & (h < 16)).astype(int)
        df["is_aud_prime"] = (((h >= 21) | (h < 3)) | ((h >= 0) & (h < 7))).astype(int)

        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = ((h == 14)).astype(int)
        df["kz_silver_bullet_pm"] = ((h == 19)).astype(int)
        df["is_friday"] = (df["day_of_week"] == 4).astype(int)

        df["date_only"] = dt.dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan
        df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"] = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(
            lambda s: s.ffill().bfill()
        )
        df["asia_low"] = df.groupby("date_only")["asia_low"].transform(
            lambda s: s.ffill().bfill()
        )
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df

    def compute_base_indicators(self, df):
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]

        tr = pd.concat([
            h - l, (h - c.shift()).abs(), (l - c.shift()).abs()
        ], axis=1).max(axis=1)
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c

        df["ema_50"] = c.ewm(span=50).mean()
        df["ema_200"] = c.ewm(span=200).mean()
        df["trend_filter"] = (df["ema_50"] > df["ema_200"]).astype(int)

        df["body_size"] = (c - o).abs()
        df["candle_range"] = (h - l)
        df["upper_wick"] = h - c.where(c >= o, o)
        df["lower_wick"] = c.where(c <= o, o) - l
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["returns"] = c.pct_change()
        return df

    def add_gold_silver_ratio(self, df):
        df = df.copy()
        if "xau_close" not in df.columns:
            return df
        silver_close_safe = df["close"].replace(0, np.nan)
        ratio = df["xau_close"] / silver_close_safe
        ratio_ma = ratio.rolling(50, min_periods=10).mean()
        ratio_std = ratio.rolling(50, min_periods=10).std()

        df["gold_silver_ratio"] = ratio
        df["gold_silver_ratio_ma50"] = ratio_ma
        df["gold_silver_ratio_z"] = ((ratio - ratio_ma) / (ratio_std + 1e-9)).clip(-4, 4)
        df["gold_silver_ratio_chg_10"] = ratio.pct_change(10)

        if "returns" in df.columns:
            xau_returns = df["xau_close"].pct_change()
            df["gold_silver_return_diff"] = df["returns"] - xau_returns

        df.drop(columns=["xau_close"], inplace=True)
        return df

    def add_swing_points(self, df, lookback=5):
        df = df.copy()
        h, l = df["high"], df["low"]
        n = len(df)
        is_sw_high = np.zeros(n, dtype=int)
        is_sw_low  = np.zeros(n, dtype=int)

        for i in range(lookback, n - lookback):
            window_h = h.iloc[i - lookback:i + lookback + 1]
            window_l = l.iloc[i - lookback:i + lookback + 1]
            if h.iloc[i] == window_h.max() and (window_h == h.iloc[i]).sum() == 1:
                is_sw_high[i] = 1
            if l.iloc[i] == window_l.min() and (window_l == l.iloc[i]).sum() == 1:
                is_sw_low[i] = 1

        confirmed_high = pd.Series(is_sw_high, index=df.index).shift(lookback).fillna(0).astype(int)
        confirmed_low  = pd.Series(is_sw_low,  index=df.index).shift(lookback).fillna(0).astype(int)

        df["swing_high_flag"] = confirmed_high
        df["swing_low_flag"] = confirmed_low
        df["last_swing_high"] = df["high"].where(confirmed_high == 1).ffill()
        df["last_swing_low"]  = df["low"].where(confirmed_low == 1).ffill()
        return df

    def add_market_structure_ict(self, df):
        df = df.copy()
        c = df["close"]
        prev_sw_high = df["last_swing_high"].shift(1)
        prev_sw_low  = df["last_swing_low"].shift(1)

        df["bos_up"]   = (c > prev_sw_high).astype(int)
        df["bos_down"] = (c < prev_sw_low).astype(int)

        structure = np.zeros(len(df), dtype=int)
        cur = 0
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        for i in range(len(df)):
            if bos_up[i] == 1:
                cur = 1
            elif bos_down[i] == 1:
                cur = -1
            structure[i] = cur
        df["market_structure_trend"] = structure

        prev_trend = pd.Series(structure, index=df.index).shift(1).fillna(0)
        df["choch_bullish"] = ((df["bos_up"] == 1) & (prev_trend == -1)).astype(int)
        df["choch_bearish"] = ((df["bos_down"] == 1) & (prev_trend == 1)).astype(int)

        df["dist_to_last_swing_high"] = (df["last_swing_high"] - c) / (c + 1e-9)
        df["dist_to_last_swing_low"]  = (c - df["last_swing_low"]) / (c + 1e-9)
        return df

    def add_fair_value_gaps(self, df):
        df = df.copy()
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        fvg_bull = np.zeros(n); fvg_bear = np.zeros(n)
        fvg_bull_top = np.full(n, np.nan); fvg_bull_bot = np.full(n, np.nan)
        fvg_bear_top = np.full(n, np.nan); fvg_bear_bot = np.full(n, np.nan)

        for i in range(2, n):
            if l[i] > h[i - 2]:
                fvg_bull[i] = 1
                fvg_bull_top[i] = l[i]
                fvg_bull_bot[i] = h[i - 2]
            if h[i] < l[i - 2]:
                fvg_bear[i] = 1
                fvg_bear_top[i] = l[i - 2]
                fvg_bear_bot[i] = h[i]

        df["fvg_bullish"] = fvg_bull.astype(int)
        df["fvg_bearish"] = fvg_bear.astype(int)

        last_bull_top = pd.Series(fvg_bull_top, index=df.index).ffill()
        last_bull_bot = pd.Series(fvg_bull_bot, index=df.index).ffill()
        last_bear_top = pd.Series(fvg_bear_top, index=df.index).ffill()
        last_bear_bot = pd.Series(fvg_bear_bot, index=df.index).ffill()

        c_s = df["close"]
        bull_range = (last_bull_top - last_bull_bot).replace(0, np.nan)
        bear_range = (last_bear_top - last_bear_bot).replace(0, np.nan)
        df["dist_to_bull_fvg"] = (c_s - last_bull_bot) / (c_s + 1e-9)
        df["dist_to_bear_fvg"] = (last_bear_top - c_s) / (c_s + 1e-9)
        df["bull_fvg_fill_pct"] = ((last_bull_top - c_s) / bull_range).clip(0, 1).fillna(0)
        df["bear_fvg_fill_pct"] = ((c_s - last_bear_bot) / bear_range).clip(0, 1).fillna(0)
        return df

    def add_order_blocks(self, df, disp_mult=1.5, max_lookback=6):
        df = df.copy()
        o, c, h, l = df["open"].values, df["close"].values, df["high"].values, df["low"].values
        atr = df["atr"].values
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        n = len(df)

        bull_ob_top = np.full(n, np.nan); bull_ob_bot = np.full(n, np.nan)
        bear_ob_top = np.full(n, np.nan); bear_ob_bot = np.full(n, np.nan)
        bull_ob_strength = np.full(n, np.nan); bear_ob_strength = np.full(n, np.nan)
        bull_mitigated = np.zeros(n, dtype=int); bear_mitigated = np.zeros(n, dtype=int)
        bull_breaker = np.zeros(n, dtype=int); bear_breaker = np.zeros(n, dtype=int)

        cur_bull_top = cur_bull_bot = np.nan
        cur_bear_top = cur_bear_bot = np.nan
        cur_bull_mitigated = cur_bear_mitigated = False
        cur_bull_broken = cur_bear_broken = False

        for i in range(1, n):
            body = abs(c[i] - o[i])
            is_displacement = (not np.isnan(atr[i])) and atr[i] > 0 and body > disp_mult * atr[i]

            if bos_up[i] == 1 and is_displacement and c[i] > o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] < o[j]:
                        cur_bull_top, cur_bull_bot = h[j], l[j]
                        cur_bull_mitigated, cur_bull_broken = False, False
                        break
                    if c[j] > o[j] and back > 1:
                        break

            if bos_down[i] == 1 and is_displacement and c[i] < o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] > o[j]:
                        cur_bear_top, cur_bear_bot = h[j], l[j]
                        cur_bear_mitigated, cur_bear_broken = False, False
                        break
                    if c[j] < o[j] and back > 1:
                        break

            if not np.isnan(cur_bull_bot) and l[i] <= cur_bull_top and not cur_bull_mitigated:
                cur_bull_mitigated = True
            if not np.isnan(cur_bear_top) and h[i] >= cur_bear_bot and not cur_bear_mitigated:
                cur_bear_mitigated = True

            if cur_bull_mitigated and not np.isnan(cur_bull_bot) and c[i] < cur_bull_bot:
                cur_bull_broken = True
            if cur_bear_mitigated and not np.isnan(cur_bear_top) and c[i] > cur_bear_top:
                cur_bear_broken = True

            bull_ob_top[i], bull_ob_bot[i] = cur_bull_top, cur_bull_bot
            bear_ob_top[i], bear_ob_bot[i] = cur_bear_top, cur_bear_bot
            if not np.isnan(atr[i]) and atr[i] > 0:
                if not np.isnan(cur_bull_top):
                    bull_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
                if not np.isnan(cur_bear_top):
                    bear_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
            bull_mitigated[i] = int(cur_bull_mitigated)
            bear_mitigated[i] = int(cur_bear_mitigated)
            bull_breaker[i] = int(cur_bull_broken)
            bear_breaker[i] = int(cur_bear_broken)

        c_s = df["close"]
        df["bull_ob_top"] = bull_ob_top
        df["bull_ob_bot"] = bull_ob_bot
        df["bear_ob_top"] = bear_ob_top
        df["bear_ob_bot"] = bear_ob_bot
        df["bull_ob_strength"] = bull_ob_strength
        df["bear_ob_strength"] = bear_ob_strength
        df["bull_ob_mitigated"] = bull_mitigated
        df["bear_ob_mitigated"] = bear_mitigated
        df["bull_breaker_block"] = bull_breaker
        df["bear_breaker_block"] = bear_breaker
        df["dist_to_bull_ob"] = (c_s - df["bull_ob_bot"]) / (c_s + 1e-9)
        df["dist_to_bear_ob"] = (df["bear_ob_top"] - c_s) / (c_s + 1e-9)
        df["price_inside_bull_ob"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 0)
        ).astype(int)
        df["price_inside_bear_ob"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 0)
        ).astype(int)

        df["in_mitigation_zone_bull"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 1)
        ).astype(int)
        df["in_mitigation_zone_bear"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 1)
        ).astype(int)

        bull_breaker_level = pd.Series(
            np.where(bull_breaker == 1, bull_ob_bot, np.nan), index=df.index
        ).ffill()
        bear_breaker_level = pd.Series(
            np.where(bear_breaker == 1, bear_ob_top, np.nan), index=df.index
        ).ffill()
        df["dist_to_bull_breaker"] = ((c_s - bull_breaker_level) / (c_s + 1e-9)).fillna(0)
        df["dist_to_bear_breaker"] = ((bear_breaker_level - c_s) / (c_s + 1e-9)).fillna(0)
        return df

    def add_liquidity(self, df, eq_tol=0.0005, sweep_lookback=20):
        df = df.copy()
        h, l, c = df["high"], df["low"], df["close"]

        roll_high = h.rolling(sweep_lookback).max()
        roll_low = l.rolling(sweep_lookback).min()

        df["eq_highs"] = ((roll_high - h).abs() / (c + 1e-9) < eq_tol).astype(int)
        df["eq_lows"]  = ((roll_low - l).abs() / (c + 1e-9) < eq_tol).astype(int)

        prev_roll_high = roll_high.shift(1)
        prev_roll_low = roll_low.shift(1)
        df["liquidity_sweep_up"] = (
            (h > prev_roll_high) & (c < prev_roll_high)
        ).astype(int)
        df["liquidity_sweep_down"] = (
            (l < prev_roll_low) & (c > prev_roll_low)
        ).astype(int)

        df["dist_to_buyside_liquidity"] = (roll_high - c) / (c + 1e-9)
        df["dist_to_sellside_liquidity"] = (c - roll_low) / (c + 1e-9)
        return df

    def add_premium_discount(self, df):
        df = df.copy()
        c = df["close"]
        swing_high = df["last_swing_high"]
        swing_low = df["last_swing_low"]
        rng = (swing_high - swing_low).replace(0, np.nan)

        pos = (c - swing_low) / rng
        df["pd_position"] = pos.clip(0, 1).fillna(0.5)
        df["is_premium"] = (df["pd_position"] > 0.5).astype(int)
        df["is_discount"] = (df["pd_position"] <= 0.5).astype(int)
        df["in_ote_bullish"] = ((df["pd_position"] >= 0.21) & (df["pd_position"] <= 0.38)).astype(int)
        df["in_ote_bearish"] = ((df["pd_position"] >= 0.62) & (df["pd_position"] <= 0.79)).astype(int)
        return df

    def add_displacement(self, df, mult=1.5):
        df = df.copy()
        body = df["body_size"]
        df["displacement"] = (body > mult * df["atr"]).astype(int)
        df["displacement_bullish"] = (
            (df["displacement"] == 1) & (df["close"] > df["open"])
        ).astype(int)
        df["displacement_bearish"] = (
            (df["displacement"] == 1) & (df["close"] < df["open"])
        ).astype(int)

        next_close = df["close"].shift(-1)
        next_open = df["open"].shift(-1)
        df["displacement_confirmed_bull"] = (
            (df["displacement_bullish"] == 1) & (next_close > next_open) &
            (next_close > df["close"])
        ).astype(int)
        df["displacement_confirmed_bear"] = (
            (df["displacement_bearish"] == 1) & (next_close < next_open) &
            (next_close < df["close"])
        ).astype(int)
        return df

    def add_inducement(self, df, minor_lookback=2, revert_window=3):
        df = df.copy()
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        is_minor_high = np.zeros(n, dtype=int)
        is_minor_low = np.zeros(n, dtype=int)
        for i in range(minor_lookback, n - minor_lookback):
            wh = h[i - minor_lookback:i + minor_lookback + 1]
            wl = l[i - minor_lookback:i + minor_lookback + 1]
            if h[i] == wh.max() and (wh == h[i]).sum() == 1:
                is_minor_high[i] = 1
            if l[i] == wl.min() and (wl == l[i]).sum() == 1:
                is_minor_low[i] = 1
        confirmed_minor_high = pd.Series(is_minor_high, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        confirmed_minor_low = pd.Series(is_minor_low, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        last_minor_high = df["high"].where(confirmed_minor_high == 1).ffill()
        last_minor_low = df["low"].where(confirmed_minor_low == 1).ffill()

        inducement_bull = np.zeros(n, dtype=int)
        inducement_bear = np.zeros(n, dtype=int)
        lml = last_minor_low.values
        lmh = last_minor_high.values
        for i in range(revert_window, n):
            if not np.isnan(lml[i - revert_window]) and l[i - revert_window:i].min() < lml[i - revert_window] and c[i] > lml[i - revert_window]:
                inducement_bull[i] = 1
            if not np.isnan(lmh[i - revert_window]) and h[i - revert_window:i].max() > lmh[i - revert_window] and c[i] < lmh[i - revert_window]:
                inducement_bear[i] = 1

        df["inducement_bull"] = inducement_bull
        df["inducement_bear"] = inducement_bear
        return df

    def add_liquidity_void_raid(self, df, void_atr_mult=2.0, raid_atr_mult=0.5):
        df = df.copy()
        atr_safe = df["atr"].replace(0, np.nan)
        df["liquidity_void"] = (df["candle_range"] > void_atr_mult * df["atr"]).astype(int)
        void_top = df["high"].where(df["liquidity_void"] == 1).ffill()
        void_bot = df["low"].where(df["liquidity_void"] == 1).ffill()
        df["dist_to_liquidity_void"] = ((df["close"] - void_bot) / (df["close"] + 1e-9)).fillna(0)

        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        df["liquidity_raid_up"] = (
            (df.get("liquidity_sweep_up", 0) == 1) & (upper_wick_atr > raid_atr_mult)
        ).astype(int)
        df["liquidity_raid_down"] = (
            (df.get("liquidity_sweep_down", 0) == 1) & (lower_wick_atr > raid_atr_mult)
        ).astype(int)
        return df

    def add_session_momentum(self, df):
        df = df.copy()
        df["_date_only"] = df["datetime"].dt.date
        df["_session_id"] = (
            df["_date_only"].astype(str) + "_" +
            np.where(df["is_asia"] == 1, "asia",
            np.where(df["is_london"] == 1, "london",
            np.where(df["is_ny"] == 1, "ny", "other")))
        )
        session_open = df.groupby("_session_id")["open"].transform("first")
        df["session_momentum"] = ((df["close"] - session_open) / (session_open + 1e-9))
        df["session_momentum_atr"] = (df["close"] - session_open) / (df["atr"].replace(0, np.nan) + 1e-9)
        df["session_momentum_atr"] = df["session_momentum_atr"].fillna(0)
        df.drop(columns=["_date_only", "_session_id"], inplace=True)
        return df

    def add_confluence_score(self, df):
        df = df.copy()
        fresh_bull_ob = (df.get("price_inside_bull_ob", 0) == 1).astype(int)
        fresh_bear_ob = (df.get("price_inside_bear_ob", 0) == 1).astype(int)
        ob_strength_bull = df.get("bull_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5
        ob_strength_bear = df.get("bear_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5

        fvg_bull_freshness = (1 - df.get("bull_fvg_fill_pct", pd.Series(0, index=df.index)).fillna(0)).clip(0, 1)
        fvg_bear_freshness = (1 - df.get("bear_fvg_fill_pct", pd.Series(0, index=df.index)).fillna(0)).clip(0, 1)
        fvg_bull_component = df.get("fvg_bullish", 0) * 1.0 + (1 - df.get("fvg_bullish", 0)) * (
            0.4 * fvg_bull_freshness * (df.get("dist_to_bull_fvg", pd.Series(0, index=df.index)).abs() < 0.003).astype(int)
        )
        fvg_bear_component = df.get("fvg_bearish", 0) * 1.0 + (1 - df.get("fvg_bearish", 0)) * (
            0.4 * fvg_bear_freshness * (df.get("dist_to_bear_fvg", pd.Series(0, index=df.index)).abs() < 0.003).astype(int)
        )

        pd_pos = df.get("pd_position", pd.Series(0.5, index=df.index))
        pd_align_bull = (1 - pd_pos).clip(0, 1)
        pd_align_bear = pd_pos.clip(0, 1)

        atr_safe = df.get("atr", pd.Series(np.nan, index=df.index)).replace(0, np.nan)
        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        sweep_down_strength = df.get("liquidity_sweep_down", 0) * (0.5 + 0.5 * lower_wick_atr)
        sweep_up_strength = df.get("liquidity_sweep_up", 0) * (0.5 + 0.5 * upper_wick_atr)

        df["ict_confluence_bull"] = (
            0.16 * fvg_bull_component
            + 0.20 * fresh_bull_ob
            + 0.10 * ob_strength_bull
            + 0.12 * df.get("in_ote_bullish", 0)
            + 0.08 * pd_align_bull
            + 0.13 * (df.get("displacement_confirmed_bull", df.get("displacement_bullish", 0)) * df.get("bos_up", 0))
            + 0.10 * sweep_down_strength
            + 0.06 * df.get("choch_bullish", 0)
            + 0.08 * df.get("inducement_bull", 0)
            + 0.05 * df.get("liquidity_raid_down", 0)
            + 0.04 * df.get("in_mitigation_zone_bull", 0)
        ).clip(0, 1.5)

        df["ict_confluence_bear"] = (
            0.16 * fvg_bear_component
            + 0.20 * fresh_bear_ob
            + 0.10 * ob_strength_bear
            + 0.12 * df.get("in_ote_bearish", 0)
            + 0.08 * pd_align_bear
            + 0.13 * (df.get("displacement_confirmed_bear", df.get("displacement_bearish", 0)) * df.get("bos_down", 0))
            + 0.10 * sweep_up_strength
            + 0.06 * df.get("choch_bearish", 0)
            + 0.08 * df.get("inducement_bear", 0)
            + 0.05 * df.get("liquidity_raid_up", 0)
            + 0.04 * df.get("in_mitigation_zone_bear", 0)
        ).clip(0, 1.5)

        df["ict_confluence_net"] = df["ict_confluence_bull"] - df["ict_confluence_bear"]
        df["ict_high_quality_bull"] = (df["ict_confluence_bull"] >= 0.6).astype(int)
        df["ict_high_quality_bear"] = (df["ict_confluence_bear"] >= 0.6).astype(int)
        return df

    def create_features(self, df, config, shift=True):
        df = self.add_sessions_and_killzones(df)
        df = self.compute_base_indicators(df)
        # df = self.add_gold_silver_ratio(df)  # Not applicable for AUD/USD
        df = self.add_swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self.add_market_structure_ict(df)
        df = self.add_fair_value_gaps(df)
        df = self.add_order_blocks(df)
        df = self.add_liquidity(df)
        df = self.add_premium_discount(df)
        df = self.add_displacement(df)
        df = self.add_inducement(df)
        df = self.add_liquidity_void_raid(df)
        df = self.add_session_momentum(df)
        df = self.add_confluence_score(df)

        exclude_from_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap", "is_friday",
            "kz_london_open", "kz_ny_am", "kz_london_close",
            "kz_silver_bullet_am", "kz_silver_bullet_pm",
        ]
        tech_cols = [c for c in df.columns if c not in exclude_from_shift]
        if shift:
            for col in tech_cols:
                df[col] = df[col].shift(1)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        # الفلور الثابت (50 صف) كان مناسب للفريمات الصغيرة (آلاف الصفوف)
        # لكنه بيلتهم نسبة ضخمة من فريم زي 1W (~100-150 صف إجمالي فقط) —
        # وده السبب الأرجح وراء "0 صفقات" اللي ظهرت على 1W: بعد ما نشيل
        # 50 صف من أصل ~100-150، وبعدين نقسم holdout 15% وشريحة معايرة
        # كمان، عملياً مفيش بيانات كافية باقية. أغلب المؤشرات هنا محتاجة
        # نافذة أصغر بكتير من 50 (ATR=14، gold_silver_ratio بـ
        # min_periods=10)، فالفلور الآمن الحقيقي أقرب لـ 20-25 صف.
        warmup = max(20, len(df) // 20)
        df = df.iloc[warmup:].copy()
        df = df.ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                          "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    def create_target(self, df, horizon=1, min_atr_mult=None, threshold=None):
        df = df.copy()
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        move = df["future_close"] - df["close"]

        if threshold is not None:
            df["target"] = np.where(df["pct_change"] > threshold, 2,
                            np.where(df["pct_change"] < -threshold, 0, 1))
            df.dropna(subset=["future_close"], inplace=True)
            df["target"] = df["target"].astype(int)
            return df

        if min_atr_mult and "atr" in df.columns:
            move_thresh = min_atr_mult * df["atr"]
            raw_target = np.where(move > move_thresh, 1,
                          np.where(move < -move_thresh, 0, -1))
            df["target"] = raw_target
            n_before = len(df)
            df = df[df["target"] != -1].copy()
            n_after = len(df)
            logging.info(f"فلترة الهدف بـ ATR×{min_atr_mult}: اتشال {n_before - n_after} "
                          f"صف ضجيج من أصل {n_before} ({(n_before-n_after)/max(n_before,1)*100:.1f}%)")
        else:
            df["target"] = (df["future_close"] > df["close"]).astype(int)

        df.dropna(subset=["future_close"], inplace=True)
        df["target"] = df["target"].astype(int)
        return df

    def create_target_triple_barrier(self, df, horizon, atr_sl_mult, atr_tp_mult):
        df = df.copy()
        c = df["close"].values
        h = df["high"].values
        l = df["low"].values
        atr = df["atr"].values
        n = len(df)
        target = np.full(n, -1, dtype=int)

        for i in range(n - 1):
            a = atr[i]
            if np.isnan(a) or a <= 0:
                continue
            entry = c[i]
            tp = entry + atr_tp_mult * a
            sl = entry - atr_sl_mult * a
            end = min(i + 1 + horizon, n)
            for j in range(i + 1, end):
                if h[j] >= tp:
                    target[i] = 1
                    break
                if l[j] <= sl:
                    target[i] = 0
                    break

        df["target"] = target
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        n_before = len(df)
        df = df[df["target"] != -1].copy()
        n_after = len(df)
        logging.info(f"Triple-barrier target: اتشال {n_before - n_after} صف غامض "
                      f"(مفيش TP ولا SL اتحقق خلال {horizon} شمعة) من أصل {n_before} "
                      f"({(n_before-n_after)/max(n_before,1)*100:.1f}%) — الباقي حسم واضح")
        df["target"] = df["target"].astype(int)
        return df

    def fit_scaler(self, X):
        self.scaler.fit(X)
        self.scaler_fitted = True
        if isinstance(X, pd.DataFrame):
            self.feature_columns = list(X.columns)

    def transform(self, X):
        if not self.scaler_fitted:
            raise RuntimeError("الـ scaler لازم يتدرب أولاً (fit_scaler)")
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_columns]
        return self.scaler.transform(X)

    def fit_transform(self, X):
        self.fit_scaler(X)
        return self.transform(X)


    # ── build() — alias موحّد يستخدمه ForexSignalEngine لكل المدارس ──
    def build(self, df, config):
        return self.create_features(df, config, shift=True)


class ICTFeatureEngineerEUR:
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted = False

    def add_sessions_and_killzones(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        # EUR/USD sessions — لندن ولندن-نيويورك overlap هما جوهر الحركة
        df["is_asia"]   = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"] = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]     = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]= ((h >= 12) & (h < 16)).astype(int)
        df["is_eu_data_window"] = ((h >= 7) & (h < 10)).astype(int)
        df["is_london_ny_prime"] = ((h >= 12) & (h < 16)).astype(int)

        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = ((h == 14)).astype(int)
        df["kz_silver_bullet_pm"] = ((h == 19)).astype(int)
        df["is_friday"] = (df["day_of_week"] == 4).astype(int)

        df["date_only"] = dt.dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan
        df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"] = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(
            lambda s: s.ffill().bfill()
        )
        df["asia_low"] = df.groupby("date_only")["asia_low"].transform(
            lambda s: s.ffill().bfill()
        )
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df

    def compute_base_indicators(self, df):
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]

        tr = pd.concat([
            h - l, (h - c.shift()).abs(), (l - c.shift()).abs()
        ], axis=1).max(axis=1)
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c

        df["ema_50"] = c.ewm(span=50).mean()
        df["ema_200"] = c.ewm(span=200).mean()
        df["trend_filter"] = (df["ema_50"] > df["ema_200"]).astype(int)

        df["body_size"] = (c - o).abs()
        df["candle_range"] = (h - l)
        df["upper_wick"] = h - c.where(c >= o, o)
        df["lower_wick"] = c.where(c <= o, o) - l
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["returns"] = c.pct_change()
        return df

    def add_gold_silver_ratio(self, df):
        df = df.copy()
        if "xau_close" not in df.columns:
            return df
        silver_close_safe = df["close"].replace(0, np.nan)
        ratio = df["xau_close"] / silver_close_safe
        ratio_ma = ratio.rolling(50, min_periods=10).mean()
        ratio_std = ratio.rolling(50, min_periods=10).std()

        df["gold_silver_ratio"] = ratio
        df["gold_silver_ratio_ma50"] = ratio_ma
        df["gold_silver_ratio_z"] = ((ratio - ratio_ma) / (ratio_std + 1e-9)).clip(-4, 4)
        df["gold_silver_ratio_chg_10"] = ratio.pct_change(10)

        if "returns" in df.columns:
            xau_returns = df["xau_close"].pct_change()
            df["gold_silver_return_diff"] = df["returns"] - xau_returns

        df.drop(columns=["xau_close"], inplace=True)
        return df

    def add_swing_points(self, df, lookback=5):
        df = df.copy()
        h, l = df["high"], df["low"]
        n = len(df)
        is_sw_high = np.zeros(n, dtype=int)
        is_sw_low  = np.zeros(n, dtype=int)

        for i in range(lookback, n - lookback):
            window_h = h.iloc[i - lookback:i + lookback + 1]
            window_l = l.iloc[i - lookback:i + lookback + 1]
            if h.iloc[i] == window_h.max() and (window_h == h.iloc[i]).sum() == 1:
                is_sw_high[i] = 1
            if l.iloc[i] == window_l.min() and (window_l == l.iloc[i]).sum() == 1:
                is_sw_low[i] = 1

        confirmed_high = pd.Series(is_sw_high, index=df.index).shift(lookback).fillna(0).astype(int)
        confirmed_low  = pd.Series(is_sw_low,  index=df.index).shift(lookback).fillna(0).astype(int)

        df["swing_high_flag"] = confirmed_high
        df["swing_low_flag"] = confirmed_low
        df["last_swing_high"] = df["high"].where(confirmed_high == 1).ffill()
        df["last_swing_low"]  = df["low"].where(confirmed_low == 1).ffill()
        return df

    def add_market_structure_ict(self, df):
        df = df.copy()
        c = df["close"]
        prev_sw_high = df["last_swing_high"].shift(1)
        prev_sw_low  = df["last_swing_low"].shift(1)

        df["bos_up"]   = (c > prev_sw_high).astype(int)
        df["bos_down"] = (c < prev_sw_low).astype(int)

        structure = np.zeros(len(df), dtype=int)
        cur = 0
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        for i in range(len(df)):
            if bos_up[i] == 1:
                cur = 1
            elif bos_down[i] == 1:
                cur = -1
            structure[i] = cur
        df["market_structure_trend"] = structure

        prev_trend = pd.Series(structure, index=df.index).shift(1).fillna(0)
        df["choch_bullish"] = ((df["bos_up"] == 1) & (prev_trend == -1)).astype(int)
        df["choch_bearish"] = ((df["bos_down"] == 1) & (prev_trend == 1)).astype(int)

        df["dist_to_last_swing_high"] = (df["last_swing_high"] - c) / (c + 1e-9)
        df["dist_to_last_swing_low"]  = (c - df["last_swing_low"]) / (c + 1e-9)
        return df

    def add_fair_value_gaps(self, df):
        df = df.copy()
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        fvg_bull = np.zeros(n); fvg_bear = np.zeros(n)
        fvg_bull_top = np.full(n, np.nan); fvg_bull_bot = np.full(n, np.nan)
        fvg_bear_top = np.full(n, np.nan); fvg_bear_bot = np.full(n, np.nan)

        for i in range(2, n):
            if l[i] > h[i - 2]:
                fvg_bull[i] = 1
                fvg_bull_top[i] = l[i]
                fvg_bull_bot[i] = h[i - 2]
            if h[i] < l[i - 2]:
                fvg_bear[i] = 1
                fvg_bear_top[i] = l[i - 2]
                fvg_bear_bot[i] = h[i]

        df["fvg_bullish"] = fvg_bull.astype(int)
        df["fvg_bearish"] = fvg_bear.astype(int)

        last_bull_top = pd.Series(fvg_bull_top, index=df.index).ffill()
        last_bull_bot = pd.Series(fvg_bull_bot, index=df.index).ffill()
        last_bear_top = pd.Series(fvg_bear_top, index=df.index).ffill()
        last_bear_bot = pd.Series(fvg_bear_bot, index=df.index).ffill()

        c_s = df["close"]
        bull_range = (last_bull_top - last_bull_bot).replace(0, np.nan)
        bear_range = (last_bear_top - last_bear_bot).replace(0, np.nan)
        df["dist_to_bull_fvg"] = (c_s - last_bull_bot) / (c_s + 1e-9)
        df["dist_to_bear_fvg"] = (last_bear_top - c_s) / (c_s + 1e-9)
        df["bull_fvg_fill_pct"] = ((last_bull_top - c_s) / bull_range).clip(0, 1).fillna(0)
        df["bear_fvg_fill_pct"] = ((c_s - last_bear_bot) / bear_range).clip(0, 1).fillna(0)
        return df

    def add_order_blocks(self, df, disp_mult=1.5, max_lookback=6):
        df = df.copy()
        o, c, h, l = df["open"].values, df["close"].values, df["high"].values, df["low"].values
        atr = df["atr"].values
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        n = len(df)

        bull_ob_top = np.full(n, np.nan); bull_ob_bot = np.full(n, np.nan)
        bear_ob_top = np.full(n, np.nan); bear_ob_bot = np.full(n, np.nan)
        bull_ob_strength = np.full(n, np.nan); bear_ob_strength = np.full(n, np.nan)
        bull_mitigated = np.zeros(n, dtype=int); bear_mitigated = np.zeros(n, dtype=int)
        bull_breaker = np.zeros(n, dtype=int); bear_breaker = np.zeros(n, dtype=int)

        cur_bull_top = cur_bull_bot = np.nan
        cur_bear_top = cur_bear_bot = np.nan
        cur_bull_mitigated = cur_bear_mitigated = False
        cur_bull_broken = cur_bear_broken = False

        for i in range(1, n):
            body = abs(c[i] - o[i])
            is_displacement = (not np.isnan(atr[i])) and atr[i] > 0 and body > disp_mult * atr[i]

            if bos_up[i] == 1 and is_displacement and c[i] > o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] < o[j]:
                        cur_bull_top, cur_bull_bot = h[j], l[j]
                        cur_bull_mitigated, cur_bull_broken = False, False
                        break
                    if c[j] > o[j] and back > 1:
                        break

            if bos_down[i] == 1 and is_displacement and c[i] < o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] > o[j]:
                        cur_bear_top, cur_bear_bot = h[j], l[j]
                        cur_bear_mitigated, cur_bear_broken = False, False
                        break
                    if c[j] < o[j] and back > 1:
                        break

            if not np.isnan(cur_bull_bot) and l[i] <= cur_bull_top and not cur_bull_mitigated:
                cur_bull_mitigated = True
            if not np.isnan(cur_bear_top) and h[i] >= cur_bear_bot and not cur_bear_mitigated:
                cur_bear_mitigated = True

            if cur_bull_mitigated and not np.isnan(cur_bull_bot) and c[i] < cur_bull_bot:
                cur_bull_broken = True
            if cur_bear_mitigated and not np.isnan(cur_bear_top) and c[i] > cur_bear_top:
                cur_bear_broken = True

            bull_ob_top[i], bull_ob_bot[i] = cur_bull_top, cur_bull_bot
            bear_ob_top[i], bear_ob_bot[i] = cur_bear_top, cur_bear_bot
            if not np.isnan(atr[i]) and atr[i] > 0:
                if not np.isnan(cur_bull_top):
                    bull_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
                if not np.isnan(cur_bear_top):
                    bear_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
            bull_mitigated[i] = int(cur_bull_mitigated)
            bear_mitigated[i] = int(cur_bear_mitigated)
            bull_breaker[i] = int(cur_bull_broken)
            bear_breaker[i] = int(cur_bear_broken)

        c_s = df["close"]
        df["bull_ob_top"] = bull_ob_top
        df["bull_ob_bot"] = bull_ob_bot
        df["bear_ob_top"] = bear_ob_top
        df["bear_ob_bot"] = bear_ob_bot
        df["bull_ob_strength"] = bull_ob_strength
        df["bear_ob_strength"] = bear_ob_strength
        df["bull_ob_mitigated"] = bull_mitigated
        df["bear_ob_mitigated"] = bear_mitigated
        df["bull_breaker_block"] = bull_breaker
        df["bear_breaker_block"] = bear_breaker
        df["dist_to_bull_ob"] = (c_s - df["bull_ob_bot"]) / (c_s + 1e-9)
        df["dist_to_bear_ob"] = (df["bear_ob_top"] - c_s) / (c_s + 1e-9)
        df["price_inside_bull_ob"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 0)
        ).astype(int)
        df["price_inside_bear_ob"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 0)
        ).astype(int)

        df["in_mitigation_zone_bull"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 1)
        ).astype(int)
        df["in_mitigation_zone_bear"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 1)
        ).astype(int)

        bull_breaker_level = pd.Series(
            np.where(bull_breaker == 1, bull_ob_bot, np.nan), index=df.index
        ).ffill()
        bear_breaker_level = pd.Series(
            np.where(bear_breaker == 1, bear_ob_top, np.nan), index=df.index
        ).ffill()
        df["dist_to_bull_breaker"] = ((c_s - bull_breaker_level) / (c_s + 1e-9)).fillna(0)
        df["dist_to_bear_breaker"] = ((bear_breaker_level - c_s) / (c_s + 1e-9)).fillna(0)
        return df

    def add_liquidity(self, df, eq_tol=0.0004, sweep_lookback=20):
        df = df.copy()
        h, l, c = df["high"], df["low"], df["close"]

        roll_high = h.rolling(sweep_lookback).max()
        roll_low = l.rolling(sweep_lookback).min()

        df["eq_highs"] = ((roll_high - h).abs() / (c + 1e-9) < eq_tol).astype(int)
        df["eq_lows"]  = ((roll_low - l).abs() / (c + 1e-9) < eq_tol).astype(int)

        prev_roll_high = roll_high.shift(1)
        prev_roll_low = roll_low.shift(1)
        df["liquidity_sweep_up"] = (
            (h > prev_roll_high) & (c < prev_roll_high)
        ).astype(int)
        df["liquidity_sweep_down"] = (
            (l < prev_roll_low) & (c > prev_roll_low)
        ).astype(int)

        df["dist_to_buyside_liquidity"] = (roll_high - c) / (c + 1e-9)
        df["dist_to_sellside_liquidity"] = (c - roll_low) / (c + 1e-9)
        return df

    def add_premium_discount(self, df):
        df = df.copy()
        c = df["close"]
        swing_high = df["last_swing_high"]
        swing_low = df["last_swing_low"]
        rng = (swing_high - swing_low).replace(0, np.nan)

        pos = (c - swing_low) / rng
        df["pd_position"] = pos.clip(0, 1).fillna(0.5)
        df["is_premium"] = (df["pd_position"] > 0.5).astype(int)
        df["is_discount"] = (df["pd_position"] <= 0.5).astype(int)
        df["in_ote_bullish"] = ((df["pd_position"] >= 0.21) & (df["pd_position"] <= 0.38)).astype(int)
        df["in_ote_bearish"] = ((df["pd_position"] >= 0.62) & (df["pd_position"] <= 0.79)).astype(int)
        return df

    def add_displacement(self, df, mult=1.5):
        df = df.copy()
        body = df["body_size"]
        df["displacement"] = (body > mult * df["atr"]).astype(int)
        df["displacement_bullish"] = (
            (df["displacement"] == 1) & (df["close"] > df["open"])
        ).astype(int)
        df["displacement_bearish"] = (
            (df["displacement"] == 1) & (df["close"] < df["open"])
        ).astype(int)

        next_close = df["close"].shift(-1)
        next_open = df["open"].shift(-1)
        df["displacement_confirmed_bull"] = (
            (df["displacement_bullish"] == 1) & (next_close > next_open) &
            (next_close > df["close"])
        ).astype(int)
        df["displacement_confirmed_bear"] = (
            (df["displacement_bearish"] == 1) & (next_close < next_open) &
            (next_close < df["close"])
        ).astype(int)
        return df

    def add_inducement(self, df, minor_lookback=2, revert_window=3):
        df = df.copy()
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        is_minor_high = np.zeros(n, dtype=int)
        is_minor_low = np.zeros(n, dtype=int)
        for i in range(minor_lookback, n - minor_lookback):
            wh = h[i - minor_lookback:i + minor_lookback + 1]
            wl = l[i - minor_lookback:i + minor_lookback + 1]
            if h[i] == wh.max() and (wh == h[i]).sum() == 1:
                is_minor_high[i] = 1
            if l[i] == wl.min() and (wl == l[i]).sum() == 1:
                is_minor_low[i] = 1
        confirmed_minor_high = pd.Series(is_minor_high, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        confirmed_minor_low = pd.Series(is_minor_low, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        last_minor_high = df["high"].where(confirmed_minor_high == 1).ffill()
        last_minor_low = df["low"].where(confirmed_minor_low == 1).ffill()

        inducement_bull = np.zeros(n, dtype=int)
        inducement_bear = np.zeros(n, dtype=int)
        lml = last_minor_low.values
        lmh = last_minor_high.values
        for i in range(revert_window, n):
            if not np.isnan(lml[i - revert_window]) and l[i - revert_window:i].min() < lml[i - revert_window] and c[i] > lml[i - revert_window]:
                inducement_bull[i] = 1
            if not np.isnan(lmh[i - revert_window]) and h[i - revert_window:i].max() > lmh[i - revert_window] and c[i] < lmh[i - revert_window]:
                inducement_bear[i] = 1

        df["inducement_bull"] = inducement_bull
        df["inducement_bear"] = inducement_bear
        return df

    def add_liquidity_void_raid(self, df, void_atr_mult=2.0, raid_atr_mult=0.5):
        df = df.copy()
        atr_safe = df["atr"].replace(0, np.nan)
        df["liquidity_void"] = (df["candle_range"] > void_atr_mult * df["atr"]).astype(int)
        void_top = df["high"].where(df["liquidity_void"] == 1).ffill()
        void_bot = df["low"].where(df["liquidity_void"] == 1).ffill()
        df["dist_to_liquidity_void"] = ((df["close"] - void_bot) / (df["close"] + 1e-9)).fillna(0)

        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        df["liquidity_raid_up"] = (
            (df.get("liquidity_sweep_up", 0) == 1) & (upper_wick_atr > raid_atr_mult)
        ).astype(int)
        df["liquidity_raid_down"] = (
            (df.get("liquidity_sweep_down", 0) == 1) & (lower_wick_atr > raid_atr_mult)
        ).astype(int)
        return df

    def add_session_momentum(self, df):
        df = df.copy()
        df["_date_only"] = df["datetime"].dt.date
        df["_session_id"] = (
            df["_date_only"].astype(str) + "_" +
            np.where(df["is_asia"] == 1, "asia",
            np.where(df["is_london"] == 1, "london",
            np.where(df["is_ny"] == 1, "ny", "other")))
        )
        session_open = df.groupby("_session_id")["open"].transform("first")
        df["session_momentum"] = ((df["close"] - session_open) / (session_open + 1e-9))
        df["session_momentum_atr"] = (df["close"] - session_open) / (df["atr"].replace(0, np.nan) + 1e-9)
        df["session_momentum_atr"] = df["session_momentum_atr"].fillna(0)
        df.drop(columns=["_date_only", "_session_id"], inplace=True)
        return df

    def add_confluence_score(self, df):
        df = df.copy()
        fresh_bull_ob = (df.get("price_inside_bull_ob", 0) == 1).astype(int)
        fresh_bear_ob = (df.get("price_inside_bear_ob", 0) == 1).astype(int)
        ob_strength_bull = df.get("bull_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5
        ob_strength_bear = df.get("bear_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5

        fvg_bull_freshness = (1 - df.get("bull_fvg_fill_pct", pd.Series(0, index=df.index)).fillna(0)).clip(0, 1)
        fvg_bear_freshness = (1 - df.get("bear_fvg_fill_pct", pd.Series(0, index=df.index)).fillna(0)).clip(0, 1)
        fvg_bull_component = df.get("fvg_bullish", 0) * 1.0 + (1 - df.get("fvg_bullish", 0)) * (
            0.4 * fvg_bull_freshness * (df.get("dist_to_bull_fvg", pd.Series(0, index=df.index)).abs() < 0.003).astype(int)
        )
        fvg_bear_component = df.get("fvg_bearish", 0) * 1.0 + (1 - df.get("fvg_bearish", 0)) * (
            0.4 * fvg_bear_freshness * (df.get("dist_to_bear_fvg", pd.Series(0, index=df.index)).abs() < 0.003).astype(int)
        )

        pd_pos = df.get("pd_position", pd.Series(0.5, index=df.index))
        pd_align_bull = (1 - pd_pos).clip(0, 1)
        pd_align_bear = pd_pos.clip(0, 1)

        atr_safe = df.get("atr", pd.Series(np.nan, index=df.index)).replace(0, np.nan)
        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        sweep_down_strength = df.get("liquidity_sweep_down", 0) * (0.5 + 0.5 * lower_wick_atr)
        sweep_up_strength = df.get("liquidity_sweep_up", 0) * (0.5 + 0.5 * upper_wick_atr)

        df["ict_confluence_bull"] = (
            0.16 * fvg_bull_component
            + 0.20 * fresh_bull_ob
            + 0.10 * ob_strength_bull
            + 0.12 * df.get("in_ote_bullish", 0)
            + 0.08 * pd_align_bull
            + 0.13 * (df.get("displacement_confirmed_bull", df.get("displacement_bullish", 0)) * df.get("bos_up", 0))
            + 0.10 * sweep_down_strength
            + 0.06 * df.get("choch_bullish", 0)
            + 0.08 * df.get("inducement_bull", 0)
            + 0.05 * df.get("liquidity_raid_down", 0)
            + 0.04 * df.get("in_mitigation_zone_bull", 0)
        ).clip(0, 1.5)

        df["ict_confluence_bear"] = (
            0.16 * fvg_bear_component
            + 0.20 * fresh_bear_ob
            + 0.10 * ob_strength_bear
            + 0.12 * df.get("in_ote_bearish", 0)
            + 0.08 * pd_align_bear
            + 0.13 * (df.get("displacement_confirmed_bear", df.get("displacement_bearish", 0)) * df.get("bos_down", 0))
            + 0.10 * sweep_up_strength
            + 0.06 * df.get("choch_bearish", 0)
            + 0.08 * df.get("inducement_bear", 0)
            + 0.05 * df.get("liquidity_raid_up", 0)
            + 0.04 * df.get("in_mitigation_zone_bear", 0)
        ).clip(0, 1.5)

        df["ict_confluence_net"] = df["ict_confluence_bull"] - df["ict_confluence_bear"]
        df["ict_high_quality_bull"] = (df["ict_confluence_bull"] >= 0.6).astype(int)
        df["ict_high_quality_bear"] = (df["ict_confluence_bear"] >= 0.6).astype(int)
        return df

    def create_features(self, df, config, shift=True):
        df = self.add_sessions_and_killzones(df)
        df = self.compute_base_indicators(df)
        # df = self.add_gold_silver_ratio(df)  # Not applicable for EUR/USD
        df = self.add_swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self.add_market_structure_ict(df)
        df = self.add_fair_value_gaps(df)
        df = self.add_order_blocks(df)
        df = self.add_liquidity(df)
        df = self.add_premium_discount(df)
        df = self.add_displacement(df)
        df = self.add_inducement(df)
        df = self.add_liquidity_void_raid(df)
        df = self.add_session_momentum(df)
        df = self.add_confluence_score(df)

        exclude_from_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap", "is_friday",
            "kz_london_open", "kz_ny_am", "kz_london_close",
            "kz_silver_bullet_am", "kz_silver_bullet_pm",
        ]
        tech_cols = [c for c in df.columns if c not in exclude_from_shift]
        if shift:
            for col in tech_cols:
                df[col] = df[col].shift(1)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        # الفلور الثابت (50 صف) كان مناسب للفريمات الصغيرة (آلاف الصفوف)
        # لكنه بيلتهم نسبة ضخمة من فريم زي 1W (~100-150 صف إجمالي فقط) —
        # وده السبب الأرجح وراء "0 صفقات" اللي ظهرت على 1W: بعد ما نشيل
        # 50 صف من أصل ~100-150، وبعدين نقسم holdout 15% وشريحة معايرة
        # كمان، عملياً مفيش بيانات كافية باقية. أغلب المؤشرات هنا محتاجة
        # نافذة أصغر بكتير من 50 (ATR=14، gold_silver_ratio بـ
        # min_periods=10)، فالفلور الآمن الحقيقي أقرب لـ 20-25 صف.
        warmup = max(20, len(df) // 20)
        df = df.iloc[warmup:].copy()
        df = df.ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                          "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    def create_target(self, df, horizon=1, min_atr_mult=None, threshold=None):
        df = df.copy()
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        move = df["future_close"] - df["close"]

        if threshold is not None:
            df["target"] = np.where(df["pct_change"] > threshold, 2,
                            np.where(df["pct_change"] < -threshold, 0, 1))
            df.dropna(subset=["future_close"], inplace=True)
            df["target"] = df["target"].astype(int)
            return df

        if min_atr_mult and "atr" in df.columns:
            move_thresh = min_atr_mult * df["atr"]
            raw_target = np.where(move > move_thresh, 1,
                          np.where(move < -move_thresh, 0, -1))
            df["target"] = raw_target
            n_before = len(df)
            df = df[df["target"] != -1].copy()
            n_after = len(df)
            logging.info(f"فلترة الهدف بـ ATR×{min_atr_mult}: اتشال {n_before - n_after} "
                          f"صف ضجيج من أصل {n_before} ({(n_before-n_after)/max(n_before,1)*100:.1f}%)")
        else:
            df["target"] = (df["future_close"] > df["close"]).astype(int)

        df.dropna(subset=["future_close"], inplace=True)
        df["target"] = df["target"].astype(int)
        return df

    def create_target_triple_barrier(self, df, horizon, atr_sl_mult, atr_tp_mult):
        df = df.copy()
        c = df["close"].values
        h = df["high"].values
        l = df["low"].values
        atr = df["atr"].values
        n = len(df)
        target = np.full(n, -1, dtype=int)

        for i in range(n - 1):
            a = atr[i]
            if np.isnan(a) or a <= 0:
                continue
            entry = c[i]
            tp = entry + atr_tp_mult * a
            sl = entry - atr_sl_mult * a
            end = min(i + 1 + horizon, n)
            for j in range(i + 1, end):
                if h[j] >= tp:
                    target[i] = 1
                    break
                if l[j] <= sl:
                    target[i] = 0
                    break

        df["target"] = target
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        n_before = len(df)
        df = df[df["target"] != -1].copy()
        n_after = len(df)
        logging.info(f"Triple-barrier target: اتشال {n_before - n_after} صف غامض "
                      f"(مفيش TP ولا SL اتحقق خلال {horizon} شمعة) من أصل {n_before} "
                      f"({(n_before-n_after)/max(n_before,1)*100:.1f}%) — الباقي حسم واضح")
        df["target"] = df["target"].astype(int)
        return df

    def fit_scaler(self, X):
        self.scaler.fit(X)
        self.scaler_fitted = True
        if isinstance(X, pd.DataFrame):
            self.feature_columns = list(X.columns)

    def transform(self, X):
        if not self.scaler_fitted:
            raise RuntimeError("الـ scaler لازم يتدرب أولاً (fit_scaler)")
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_columns]
        return self.scaler.transform(X)

    def fit_transform(self, X):
        self.fit_scaler(X)
        return self.transform(X)


    # ── build() — alias موحّد يستخدمه ForexSignalEngine لكل المدارس ──
    def build(self, df, config):
        return self.create_features(df, config, shift=True)


class ICTFeatureEngineerJPY:
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted = False

    def add_sessions_and_killzones(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        # USD/JPY sessions — طوكيو ولندن-NY overlap كلاهما نشيط
        df["is_tokyo"]  = ((h >= 0) & (h < 6)).astype(int)   # جلسة طوكيو
        df["is_asia"]   = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"] = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]     = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]= ((h >= 12) & (h < 16)).astype(int)
        df["is_boj_window"] = ((h >= 2) & (h < 4)).astype(int)
        df["is_us_data_window"] = ((h >= 12) & (h < 14)).astype(int)
        df["is_tokyo_fix"] = ((h == 0) & (dt.dt.minute < 30)).astype(int)
        df["is_london_ny_prime"] = ((h >= 12) & (h < 16)).astype(int)

        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = ((h == 14)).astype(int)
        df["kz_silver_bullet_pm"] = ((h == 19)).astype(int)
        df["is_friday"] = (df["day_of_week"] == 4).astype(int)

        df["date_only"] = dt.dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan
        df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"] = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(
            lambda s: s.ffill().bfill()
        )
        df["asia_low"] = df.groupby("date_only")["asia_low"].transform(
            lambda s: s.ffill().bfill()
        )
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df

    def compute_base_indicators(self, df):
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]

        tr = pd.concat([
            h - l, (h - c.shift()).abs(), (l - c.shift()).abs()
        ], axis=1).max(axis=1)
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c

        df["ema_50"] = c.ewm(span=50).mean()
        df["ema_200"] = c.ewm(span=200).mean()
        df["trend_filter"] = (df["ema_50"] > df["ema_200"]).astype(int)

        df["body_size"] = (c - o).abs()
        df["candle_range"] = (h - l)
        df["upper_wick"] = h - c.where(c >= o, o)
        df["lower_wick"] = c.where(c <= o, o) - l
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["returns"] = c.pct_change()
        return df

    def add_gold_silver_ratio(self, df):
        df = df.copy()
        if "xau_close" not in df.columns:
            return df
        silver_close_safe = df["close"].replace(0, np.nan)
        ratio = df["xau_close"] / silver_close_safe
        ratio_ma = ratio.rolling(50, min_periods=10).mean()
        ratio_std = ratio.rolling(50, min_periods=10).std()

        df["gold_silver_ratio"] = ratio
        df["gold_silver_ratio_ma50"] = ratio_ma
        df["gold_silver_ratio_z"] = ((ratio - ratio_ma) / (ratio_std + 1e-9)).clip(-4, 4)
        df["gold_silver_ratio_chg_10"] = ratio.pct_change(10)

        if "returns" in df.columns:
            xau_returns = df["xau_close"].pct_change()
            df["gold_silver_return_diff"] = df["returns"] - xau_returns

        df.drop(columns=["xau_close"], inplace=True)
        return df

    def add_swing_points(self, df, lookback=5):
        df = df.copy()
        h, l = df["high"], df["low"]
        n = len(df)
        is_sw_high = np.zeros(n, dtype=int)
        is_sw_low  = np.zeros(n, dtype=int)

        for i in range(lookback, n - lookback):
            window_h = h.iloc[i - lookback:i + lookback + 1]
            window_l = l.iloc[i - lookback:i + lookback + 1]
            if h.iloc[i] == window_h.max() and (window_h == h.iloc[i]).sum() == 1:
                is_sw_high[i] = 1
            if l.iloc[i] == window_l.min() and (window_l == l.iloc[i]).sum() == 1:
                is_sw_low[i] = 1

        confirmed_high = pd.Series(is_sw_high, index=df.index).shift(lookback).fillna(0).astype(int)
        confirmed_low  = pd.Series(is_sw_low,  index=df.index).shift(lookback).fillna(0).astype(int)

        df["swing_high_flag"] = confirmed_high
        df["swing_low_flag"] = confirmed_low
        df["last_swing_high"] = df["high"].where(confirmed_high == 1).ffill()
        df["last_swing_low"]  = df["low"].where(confirmed_low == 1).ffill()
        return df

    def add_market_structure_ict(self, df):
        df = df.copy()
        c = df["close"]
        prev_sw_high = df["last_swing_high"].shift(1)
        prev_sw_low  = df["last_swing_low"].shift(1)

        df["bos_up"]   = (c > prev_sw_high).astype(int)
        df["bos_down"] = (c < prev_sw_low).astype(int)

        structure = np.zeros(len(df), dtype=int)
        cur = 0
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        for i in range(len(df)):
            if bos_up[i] == 1:
                cur = 1
            elif bos_down[i] == 1:
                cur = -1
            structure[i] = cur
        df["market_structure_trend"] = structure

        prev_trend = pd.Series(structure, index=df.index).shift(1).fillna(0)
        df["choch_bullish"] = ((df["bos_up"] == 1) & (prev_trend == -1)).astype(int)
        df["choch_bearish"] = ((df["bos_down"] == 1) & (prev_trend == 1)).astype(int)

        df["dist_to_last_swing_high"] = (df["last_swing_high"] - c) / (c + 1e-9)
        df["dist_to_last_swing_low"]  = (c - df["last_swing_low"]) / (c + 1e-9)
        return df

    def add_fair_value_gaps(self, df):
        df = df.copy()
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        fvg_bull = np.zeros(n); fvg_bear = np.zeros(n)
        fvg_bull_top = np.full(n, np.nan); fvg_bull_bot = np.full(n, np.nan)
        fvg_bear_top = np.full(n, np.nan); fvg_bear_bot = np.full(n, np.nan)

        for i in range(2, n):
            if l[i] > h[i - 2]:
                fvg_bull[i] = 1
                fvg_bull_top[i] = l[i]
                fvg_bull_bot[i] = h[i - 2]
            if h[i] < l[i - 2]:
                fvg_bear[i] = 1
                fvg_bear_top[i] = l[i - 2]
                fvg_bear_bot[i] = h[i]

        df["fvg_bullish"] = fvg_bull.astype(int)
        df["fvg_bearish"] = fvg_bear.astype(int)

        last_bull_top = pd.Series(fvg_bull_top, index=df.index).ffill()
        last_bull_bot = pd.Series(fvg_bull_bot, index=df.index).ffill()
        last_bear_top = pd.Series(fvg_bear_top, index=df.index).ffill()
        last_bear_bot = pd.Series(fvg_bear_bot, index=df.index).ffill()

        c_s = df["close"]
        bull_range = (last_bull_top - last_bull_bot).replace(0, np.nan)
        bear_range = (last_bear_top - last_bear_bot).replace(0, np.nan)
        df["dist_to_bull_fvg"] = (c_s - last_bull_bot) / (c_s + 1e-9)
        df["dist_to_bear_fvg"] = (last_bear_top - c_s) / (c_s + 1e-9)
        df["bull_fvg_fill_pct"] = ((last_bull_top - c_s) / bull_range).clip(0, 1).fillna(0)
        df["bear_fvg_fill_pct"] = ((c_s - last_bear_bot) / bear_range).clip(0, 1).fillna(0)
        return df

    def add_order_blocks(self, df, disp_mult=1.5, max_lookback=6):
        df = df.copy()
        o, c, h, l = df["open"].values, df["close"].values, df["high"].values, df["low"].values
        atr = df["atr"].values
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        n = len(df)

        bull_ob_top = np.full(n, np.nan); bull_ob_bot = np.full(n, np.nan)
        bear_ob_top = np.full(n, np.nan); bear_ob_bot = np.full(n, np.nan)
        bull_ob_strength = np.full(n, np.nan); bear_ob_strength = np.full(n, np.nan)
        bull_mitigated = np.zeros(n, dtype=int); bear_mitigated = np.zeros(n, dtype=int)
        bull_breaker = np.zeros(n, dtype=int); bear_breaker = np.zeros(n, dtype=int)

        cur_bull_top = cur_bull_bot = np.nan
        cur_bear_top = cur_bear_bot = np.nan
        cur_bull_mitigated = cur_bear_mitigated = False
        cur_bull_broken = cur_bear_broken = False

        for i in range(1, n):
            body = abs(c[i] - o[i])
            is_displacement = (not np.isnan(atr[i])) and atr[i] > 0 and body > disp_mult * atr[i]

            if bos_up[i] == 1 and is_displacement and c[i] > o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] < o[j]:
                        cur_bull_top, cur_bull_bot = h[j], l[j]
                        cur_bull_mitigated, cur_bull_broken = False, False
                        break
                    if c[j] > o[j] and back > 1:
                        break

            if bos_down[i] == 1 and is_displacement and c[i] < o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] > o[j]:
                        cur_bear_top, cur_bear_bot = h[j], l[j]
                        cur_bear_mitigated, cur_bear_broken = False, False
                        break
                    if c[j] < o[j] and back > 1:
                        break

            if not np.isnan(cur_bull_bot) and l[i] <= cur_bull_top and not cur_bull_mitigated:
                cur_bull_mitigated = True
            if not np.isnan(cur_bear_top) and h[i] >= cur_bear_bot and not cur_bear_mitigated:
                cur_bear_mitigated = True

            if cur_bull_mitigated and not np.isnan(cur_bull_bot) and c[i] < cur_bull_bot:
                cur_bull_broken = True
            if cur_bear_mitigated and not np.isnan(cur_bear_top) and c[i] > cur_bear_top:
                cur_bear_broken = True

            bull_ob_top[i], bull_ob_bot[i] = cur_bull_top, cur_bull_bot
            bear_ob_top[i], bear_ob_bot[i] = cur_bear_top, cur_bear_bot
            if not np.isnan(atr[i]) and atr[i] > 0:
                if not np.isnan(cur_bull_top):
                    bull_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
                if not np.isnan(cur_bear_top):
                    bear_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
            bull_mitigated[i] = int(cur_bull_mitigated)
            bear_mitigated[i] = int(cur_bear_mitigated)
            bull_breaker[i] = int(cur_bull_broken)
            bear_breaker[i] = int(cur_bear_broken)

        c_s = df["close"]
        df["bull_ob_top"] = bull_ob_top
        df["bull_ob_bot"] = bull_ob_bot
        df["bear_ob_top"] = bear_ob_top
        df["bear_ob_bot"] = bear_ob_bot
        df["bull_ob_strength"] = bull_ob_strength
        df["bear_ob_strength"] = bear_ob_strength
        df["bull_ob_mitigated"] = bull_mitigated
        df["bear_ob_mitigated"] = bear_mitigated
        df["bull_breaker_block"] = bull_breaker
        df["bear_breaker_block"] = bear_breaker
        df["dist_to_bull_ob"] = (c_s - df["bull_ob_bot"]) / (c_s + 1e-9)
        df["dist_to_bear_ob"] = (df["bear_ob_top"] - c_s) / (c_s + 1e-9)
        df["price_inside_bull_ob"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 0)
        ).astype(int)
        df["price_inside_bear_ob"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 0)
        ).astype(int)

        df["in_mitigation_zone_bull"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 1)
        ).astype(int)
        df["in_mitigation_zone_bear"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 1)
        ).astype(int)

        bull_breaker_level = pd.Series(
            np.where(bull_breaker == 1, bull_ob_bot, np.nan), index=df.index
        ).ffill()
        bear_breaker_level = pd.Series(
            np.where(bear_breaker == 1, bear_ob_top, np.nan), index=df.index
        ).ffill()
        df["dist_to_bull_breaker"] = ((c_s - bull_breaker_level) / (c_s + 1e-9)).fillna(0)
        df["dist_to_bear_breaker"] = ((bear_breaker_level - c_s) / (c_s + 1e-9)).fillna(0)
        return df

    def add_liquidity(self, df, eq_tol=0.04, sweep_lookback=20):
        df = df.copy()
        h, l, c = df["high"], df["low"], df["close"]

        roll_high = h.rolling(sweep_lookback).max()
        roll_low = l.rolling(sweep_lookback).min()

        df["eq_highs"] = ((roll_high - h).abs() / (c + 1e-9) < eq_tol).astype(int)
        df["eq_lows"]  = ((roll_low - l).abs() / (c + 1e-9) < eq_tol).astype(int)

        prev_roll_high = roll_high.shift(1)
        prev_roll_low = roll_low.shift(1)
        df["liquidity_sweep_up"] = (
            (h > prev_roll_high) & (c < prev_roll_high)
        ).astype(int)
        df["liquidity_sweep_down"] = (
            (l < prev_roll_low) & (c > prev_roll_low)
        ).astype(int)

        df["dist_to_buyside_liquidity"] = (roll_high - c) / (c + 1e-9)
        df["dist_to_sellside_liquidity"] = (c - roll_low) / (c + 1e-9)
        return df

    def add_premium_discount(self, df):
        df = df.copy()
        c = df["close"]
        swing_high = df["last_swing_high"]
        swing_low = df["last_swing_low"]
        rng = (swing_high - swing_low).replace(0, np.nan)

        pos = (c - swing_low) / rng
        df["pd_position"] = pos.clip(0, 1).fillna(0.5)
        df["is_premium"] = (df["pd_position"] > 0.5).astype(int)
        df["is_discount"] = (df["pd_position"] <= 0.5).astype(int)
        df["in_ote_bullish"] = ((df["pd_position"] >= 0.21) & (df["pd_position"] <= 0.38)).astype(int)
        df["in_ote_bearish"] = ((df["pd_position"] >= 0.62) & (df["pd_position"] <= 0.79)).astype(int)
        return df

    def add_displacement(self, df, mult=1.5):
        df = df.copy()
        body = df["body_size"]
        df["displacement"] = (body > mult * df["atr"]).astype(int)
        df["displacement_bullish"] = (
            (df["displacement"] == 1) & (df["close"] > df["open"])
        ).astype(int)
        df["displacement_bearish"] = (
            (df["displacement"] == 1) & (df["close"] < df["open"])
        ).astype(int)

        next_close = df["close"].shift(-1)
        next_open = df["open"].shift(-1)
        df["displacement_confirmed_bull"] = (
            (df["displacement_bullish"] == 1) & (next_close > next_open) &
            (next_close > df["close"])
        ).astype(int)
        df["displacement_confirmed_bear"] = (
            (df["displacement_bearish"] == 1) & (next_close < next_open) &
            (next_close < df["close"])
        ).astype(int)
        return df

    def add_inducement(self, df, minor_lookback=2, revert_window=3):
        df = df.copy()
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        is_minor_high = np.zeros(n, dtype=int)
        is_minor_low = np.zeros(n, dtype=int)
        for i in range(minor_lookback, n - minor_lookback):
            wh = h[i - minor_lookback:i + minor_lookback + 1]
            wl = l[i - minor_lookback:i + minor_lookback + 1]
            if h[i] == wh.max() and (wh == h[i]).sum() == 1:
                is_minor_high[i] = 1
            if l[i] == wl.min() and (wl == l[i]).sum() == 1:
                is_minor_low[i] = 1
        confirmed_minor_high = pd.Series(is_minor_high, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        confirmed_minor_low = pd.Series(is_minor_low, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        last_minor_high = df["high"].where(confirmed_minor_high == 1).ffill()
        last_minor_low = df["low"].where(confirmed_minor_low == 1).ffill()

        inducement_bull = np.zeros(n, dtype=int)
        inducement_bear = np.zeros(n, dtype=int)
        lml = last_minor_low.values
        lmh = last_minor_high.values
        for i in range(revert_window, n):
            if not np.isnan(lml[i - revert_window]) and l[i - revert_window:i].min() < lml[i - revert_window] and c[i] > lml[i - revert_window]:
                inducement_bull[i] = 1
            if not np.isnan(lmh[i - revert_window]) and h[i - revert_window:i].max() > lmh[i - revert_window] and c[i] < lmh[i - revert_window]:
                inducement_bear[i] = 1

        df["inducement_bull"] = inducement_bull
        df["inducement_bear"] = inducement_bear
        return df

    def add_liquidity_void_raid(self, df, void_atr_mult=2.0, raid_atr_mult=0.5):
        df = df.copy()
        atr_safe = df["atr"].replace(0, np.nan)
        df["liquidity_void"] = (df["candle_range"] > void_atr_mult * df["atr"]).astype(int)
        void_top = df["high"].where(df["liquidity_void"] == 1).ffill()
        void_bot = df["low"].where(df["liquidity_void"] == 1).ffill()
        df["dist_to_liquidity_void"] = ((df["close"] - void_bot) / (df["close"] + 1e-9)).fillna(0)

        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        df["liquidity_raid_up"] = (
            (df.get("liquidity_sweep_up", 0) == 1) & (upper_wick_atr > raid_atr_mult)
        ).astype(int)
        df["liquidity_raid_down"] = (
            (df.get("liquidity_sweep_down", 0) == 1) & (lower_wick_atr > raid_atr_mult)
        ).astype(int)
        return df

    def add_session_momentum(self, df):
        df = df.copy()
        df["_date_only"] = df["datetime"].dt.date
        df["_session_id"] = (
            df["_date_only"].astype(str) + "_" +
            np.where(df["is_asia"] == 1, "asia",
            np.where(df["is_london"] == 1, "london",
            np.where(df["is_ny"] == 1, "ny", "other")))
        )
        session_open = df.groupby("_session_id")["open"].transform("first")
        df["session_momentum"] = ((df["close"] - session_open) / (session_open + 1e-9))
        df["session_momentum_atr"] = (df["close"] - session_open) / (df["atr"].replace(0, np.nan) + 1e-9)
        df["session_momentum_atr"] = df["session_momentum_atr"].fillna(0)
        df.drop(columns=["_date_only", "_session_id"], inplace=True)
        return df

    def add_confluence_score(self, df):
        df = df.copy()
        fresh_bull_ob = (df.get("price_inside_bull_ob", 0) == 1).astype(int)
        fresh_bear_ob = (df.get("price_inside_bear_ob", 0) == 1).astype(int)
        ob_strength_bull = df.get("bull_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5
        ob_strength_bear = df.get("bear_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5

        fvg_bull_freshness = (1 - df.get("bull_fvg_fill_pct", pd.Series(0, index=df.index)).fillna(0)).clip(0, 1)
        fvg_bear_freshness = (1 - df.get("bear_fvg_fill_pct", pd.Series(0, index=df.index)).fillna(0)).clip(0, 1)
        fvg_bull_component = df.get("fvg_bullish", 0) * 1.0 + (1 - df.get("fvg_bullish", 0)) * (
            0.4 * fvg_bull_freshness * (df.get("dist_to_bull_fvg", pd.Series(0, index=df.index)).abs() < 0.003).astype(int)
        )
        fvg_bear_component = df.get("fvg_bearish", 0) * 1.0 + (1 - df.get("fvg_bearish", 0)) * (
            0.4 * fvg_bear_freshness * (df.get("dist_to_bear_fvg", pd.Series(0, index=df.index)).abs() < 0.003).astype(int)
        )

        pd_pos = df.get("pd_position", pd.Series(0.5, index=df.index))
        pd_align_bull = (1 - pd_pos).clip(0, 1)
        pd_align_bear = pd_pos.clip(0, 1)

        atr_safe = df.get("atr", pd.Series(np.nan, index=df.index)).replace(0, np.nan)
        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        sweep_down_strength = df.get("liquidity_sweep_down", 0) * (0.5 + 0.5 * lower_wick_atr)
        sweep_up_strength = df.get("liquidity_sweep_up", 0) * (0.5 + 0.5 * upper_wick_atr)

        df["ict_confluence_bull"] = (
            0.16 * fvg_bull_component
            + 0.20 * fresh_bull_ob
            + 0.10 * ob_strength_bull
            + 0.12 * df.get("in_ote_bullish", 0)
            + 0.08 * pd_align_bull
            + 0.13 * (df.get("displacement_confirmed_bull", df.get("displacement_bullish", 0)) * df.get("bos_up", 0))
            + 0.10 * sweep_down_strength
            + 0.06 * df.get("choch_bullish", 0)
            + 0.08 * df.get("inducement_bull", 0)
            + 0.05 * df.get("liquidity_raid_down", 0)
            + 0.04 * df.get("in_mitigation_zone_bull", 0)
        ).clip(0, 1.5)

        df["ict_confluence_bear"] = (
            0.16 * fvg_bear_component
            + 0.20 * fresh_bear_ob
            + 0.10 * ob_strength_bear
            + 0.12 * df.get("in_ote_bearish", 0)
            + 0.08 * pd_align_bear
            + 0.13 * (df.get("displacement_confirmed_bear", df.get("displacement_bearish", 0)) * df.get("bos_down", 0))
            + 0.10 * sweep_up_strength
            + 0.06 * df.get("choch_bearish", 0)
            + 0.08 * df.get("inducement_bear", 0)
            + 0.05 * df.get("liquidity_raid_up", 0)
            + 0.04 * df.get("in_mitigation_zone_bear", 0)
        ).clip(0, 1.5)

        df["ict_confluence_net"] = df["ict_confluence_bull"] - df["ict_confluence_bear"]
        df["ict_high_quality_bull"] = (df["ict_confluence_bull"] >= 0.6).astype(int)
        df["ict_high_quality_bear"] = (df["ict_confluence_bear"] >= 0.6).astype(int)
        return df

    def create_features(self, df, config, shift=True):
        df = self.add_sessions_and_killzones(df)
        df = self.compute_base_indicators(df)
        # df = self.add_gold_silver_ratio(df)  # Not applicable for USD/JPY
        df = self.add_swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self.add_market_structure_ict(df)
        df = self.add_fair_value_gaps(df)
        df = self.add_order_blocks(df)
        df = self.add_liquidity(df)
        df = self.add_premium_discount(df)
        df = self.add_displacement(df)
        df = self.add_inducement(df)
        df = self.add_liquidity_void_raid(df)
        df = self.add_session_momentum(df)
        df = self.add_confluence_score(df)

        exclude_from_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap", "is_friday",
            "kz_london_open", "kz_ny_am", "kz_london_close",
            "kz_silver_bullet_am", "kz_silver_bullet_pm",
        ]
        tech_cols = [c for c in df.columns if c not in exclude_from_shift]
        if shift:
            for col in tech_cols:
                df[col] = df[col].shift(1)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        # الفلور الثابت (50 صف) كان مناسب للفريمات الصغيرة (آلاف الصفوف)
        # لكنه بيلتهم نسبة ضخمة من فريم زي 1W (~100-150 صف إجمالي فقط) —
        # وده السبب الأرجح وراء "0 صفقات" اللي ظهرت على 1W: بعد ما نشيل
        # 50 صف من أصل ~100-150، وبعدين نقسم holdout 15% وشريحة معايرة
        # كمان، عملياً مفيش بيانات كافية باقية. أغلب المؤشرات هنا محتاجة
        # نافذة أصغر بكتير من 50 (ATR=14، gold_silver_ratio بـ
        # min_periods=10)، فالفلور الآمن الحقيقي أقرب لـ 20-25 صف.
        warmup = max(20, len(df) // 20)
        df = df.iloc[warmup:].copy()
        df = df.ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                          "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    def create_target(self, df, horizon=1, min_atr_mult=None, threshold=None):
        df = df.copy()
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        move = df["future_close"] - df["close"]

        if threshold is not None:
            df["target"] = np.where(df["pct_change"] > threshold, 2,
                            np.where(df["pct_change"] < -threshold, 0, 1))
            df.dropna(subset=["future_close"], inplace=True)
            df["target"] = df["target"].astype(int)
            return df

        if min_atr_mult and "atr" in df.columns:
            move_thresh = min_atr_mult * df["atr"]
            raw_target = np.where(move > move_thresh, 1,
                          np.where(move < -move_thresh, 0, -1))
            df["target"] = raw_target
            n_before = len(df)
            df = df[df["target"] != -1].copy()
            n_after = len(df)
            logging.info(f"فلترة الهدف بـ ATR×{min_atr_mult}: اتشال {n_before - n_after} "
                          f"صف ضجيج من أصل {n_before} ({(n_before-n_after)/max(n_before,1)*100:.1f}%)")
        else:
            df["target"] = (df["future_close"] > df["close"]).astype(int)

        df.dropna(subset=["future_close"], inplace=True)
        df["target"] = df["target"].astype(int)
        return df

    def create_target_triple_barrier(self, df, horizon, atr_sl_mult, atr_tp_mult):
        df = df.copy()
        c = df["close"].values
        h = df["high"].values
        l = df["low"].values
        atr = df["atr"].values
        n = len(df)
        target = np.full(n, -1, dtype=int)

        for i in range(n - 1):
            a = atr[i]
            if np.isnan(a) or a <= 0:
                continue
            entry = c[i]
            tp = entry + atr_tp_mult * a
            sl = entry - atr_sl_mult * a
            end = min(i + 1 + horizon, n)
            for j in range(i + 1, end):
                if h[j] >= tp:
                    target[i] = 1
                    break
                if l[j] <= sl:
                    target[i] = 0
                    break

        df["target"] = target
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        n_before = len(df)
        df = df[df["target"] != -1].copy()
        n_after = len(df)
        logging.info(f"Triple-barrier target: اتشال {n_before - n_after} صف غامض "
                      f"(مفيش TP ولا SL اتحقق خلال {horizon} شمعة) من أصل {n_before} "
                      f"({(n_before-n_after)/max(n_before,1)*100:.1f}%) — الباقي حسم واضح")
        df["target"] = df["target"].astype(int)
        return df

    def fit_scaler(self, X):
        self.scaler.fit(X)
        self.scaler_fitted = True
        if isinstance(X, pd.DataFrame):
            self.feature_columns = list(X.columns)

    def transform(self, X):
        if not self.scaler_fitted:
            raise RuntimeError("الـ scaler لازم يتدرب أولاً (fit_scaler)")
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_columns]
        return self.scaler.transform(X)

    def fit_transform(self, X):
        self.fit_scaler(X)
        return self.transform(X)


    # ── build() — alias موحّد يستخدمه ForexSignalEngine لكل المدارس ──
    def build(self, df, config):
        return self.create_features(df, config, shift=True)




# ═══════════════════════════════════════════════════════════════
# GBP/USD FEATURE ENGINEERS  (Cable — London-dominant)
# ───────────────────────────────────────────────────────────────
# كل كلاس بيرث الكلاس الأساسي الموجود بالفعل (بكل منطق الـ patterns/
# indicators/order-blocks...) ويـoverride بس دوال الجلسات عشان تنتج
# فيتشورز GBP الصح اللي الموديل اتدرب عليها (London/BoE بدل Sydney/RBA).
# الأوزان والنوافذ مطابقة 1:1 لنوتبوكات التدريب:
#   GBPUSD_classic_V5_fixed / GBPUSD_technical_V5 / SMC_GBPUSD / ICT_GBPUSD
# ═══════════════════════════════════════════════════════════════

class ClassicFEGBP(ClassicFEAUD):
    """Classic FE — GBP/USD (Cable). London-dominant sessions (نفس تدريب V5)."""
    PIP = 0.0001

    def add_base_features(self, df):
        df = super().add_base_features(df)
        h = df['hour']
        df['is_london']   = ((h >= 7) & (h <= 16)).astype(float)
        df['is_ny']       = ((h >= 13) & (h <= 22)).astype(float)
        df['is_overlap']  = ((h >= 13) & (h <= 16)).astype(float)
        df['is_asia']     = (((h >= 21) | (h < 7))).astype(float)
        df['is_sydney']   = (((h >= 21) | (h < 6))).astype(float)
        df['is_tokyo']    = ((h >= 0) & (h < 9)).astype(float)
        df['is_london_open']    = (h == 7).astype(float)
        df['is_uk_data_window'] = ((h >= 9) & (h < 10)).astype(float)
        df['is_boe_window']     = ((h >= 11) & (h < 12)).astype(float)
        df['is_london_fix']     = (h == 15).astype(float)
        df['is_us_data_window'] = ((h >= 12) & (h < 14)).astype(float)
        df['is_cable_risky']    = (
            (h == 7) | ((h >= 9) & (h < 12)) | (h == 15)
        ).astype(float)
        df['is_asia_open']      = ((h >= 21) | (h <= 2)).astype(float)
        df['is_boe_day']        = (df['dow'] == 3).astype(float)
        df['is_rba_day']        = 0.0
        return df


class FeatureEngineerGBP(_TechnicalFEBase):
    """Technical FE — GBP/USD (Cable). London-dominant (نفس تدريب V5)."""
    PIP = 0.0001

    def add_time_features(self, df):
        df = df.copy()
        df['hour']        = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['month']       = df['datetime'].dt.month
        df['hour_sin']    = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos']    = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin']     = np.sin(2 * np.pi * df['day_of_week'] / 5)
        df['dow_cos']     = np.cos(2 * np.pi * df['day_of_week'] / 5)
        h = df['hour']
        df['is_london']   = ((h >= 7)  & (h < 16)).astype(int)
        df['is_ny']       = ((h >= 13) & (h < 22)).astype(int)
        df['is_overlap']  = ((h >= 13) & (h < 16)).astype(int)
        df['is_asia']     = ((h >= 0)  & (h < 7)).astype(int)
        df['is_sydney']   = ((h >= 22) | (h < 7)).astype(int)
        df['is_tokyo']    = ((h >= 0)  & (h < 9)).astype(int)
        df['is_london_open']    = (h == 7).astype(int)
        df['is_uk_data_window'] = ((h >= 9) & (h < 10)).astype(int)
        df['is_boe_window']     = ((h >= 11) & (h < 12)).astype(int)
        df['is_london_fix']     = ((h == 15)).astype(int)
        df['is_us_data_window'] = ((h >= 12) & (h < 14)).astype(int)
        df['is_cable_risky']    = (
            ((h == 7)) | ((h >= 9) & (h < 12)) | ((h == 15))
        ).astype(int)
        df['is_friday']   = (df['day_of_week'] == 4).astype(int)
        df['is_monday']   = (df['day_of_week'] == 0).astype(int)
        df['is_tuesday']  = (df['day_of_week'] == 1).astype(int)
        df['is_thursday'] = (df['day_of_week'] == 3).astype(int)
        df['session_momentum'] = (
            df['is_london']    * 3.0
            + df['is_ny']      * 2.0
            + df['is_overlap'] * 3.5
            + df['is_asia']    * 0.5
        )
        df['is_boe_risk']   = df['is_thursday'].astype(int)
        df['is_rba_risk']   = 0
        df['is_china_data'] = 0
        df['is_pre_news']   = (
            (h == 12) | (h == 13) | (h == 8) | (h == 9)
        ).astype(int)
        return df


class SMCFeatureEngineerGBP(SMCFeatureEngineerEUR):
    """SMC FE — GBP/USD (Cable). London-dominant + BoE windows."""

    def add_sessions_and_killzones(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        df["is_asia"]         = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"]       = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]           = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]      = ((h >= 12) & (h < 16)).astype(int)
        df["is_london_open"]  = ((h == 7)).astype(int)
        df["is_uk_data_window"] = ((h >= 9) & (h < 10)).astype(int)
        df["is_boe_window"]   = ((h >= 11) & (h < 12)).astype(int)
        df["is_london_fix"]   = ((h == 15) & (dt.dt.minute >= 55)).astype(int)
        df["is_london_ny_prime"] = ((h >= 12) & (h < 16)).astype(int)
        df["is_cable_risky"]  = (((h == 7)) | ((h >= 9) & (h < 12)) | ((h == 15))).astype(int)

        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = ((h == 14)).astype(int)
        df["kz_silver_bullet_pm"] = ((h == 19)).astype(int)
        df["is_friday"] = (df["day_of_week"] == 4).astype(int)

        df["date_only"] = dt.dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan
        df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"] = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(
            lambda s: s.ffill().bfill())
        df["asia_low"] = df.groupby("date_only")["asia_low"].transform(
            lambda s: s.ffill().bfill())
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df


class ICTFeatureEngineerGBP(ICTFeatureEngineerEUR):
    """ICT FE — GBP/USD (Cable). London-dominant + BoE windows."""

    def add_sessions_and_killzones(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        df["is_asia"]         = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"]       = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]           = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]      = ((h >= 12) & (h < 16)).astype(int)
        df["is_london_open"]  = ((h == 7)).astype(int)
        df["is_uk_data_window"] = ((h >= 9) & (h < 10)).astype(int)
        df["is_boe_window"]   = ((h >= 11) & (h < 12)).astype(int)
        df["is_london_fix"]   = ((h == 15) & (dt.dt.minute >= 55)).astype(int)
        df["is_london_ny_prime"] = ((h >= 12) & (h < 16)).astype(int)
        df["is_cable_risky"]  = (((h == 7)) | ((h >= 9) & (h < 12)) | ((h == 15))).astype(int)

        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = ((h == 14)).astype(int)
        df["kz_silver_bullet_pm"] = ((h == 19)).astype(int)
        df["is_friday"] = (df["day_of_week"] == 4).astype(int)

        df["date_only"] = dt.dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan
        df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"] = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(
            lambda s: s.ffill().bfill())
        df["asia_low"] = df.groupby("date_only")["asia_low"].transform(
            lambda s: s.ffill().bfill())
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df



# ═══════════════════════════════════════════════════════════════
# ⑤.7  USD/CAD FEATURE ENGINEERS (مدموجة — كانت في usdcad_fe.py)
# ───────────────────────────────────────────────────────────────
# كلاسات الـ FE الخاصة بـ USD/CAD مستخرجة حرفياً من نوتبوكات التدريب.
# لازم تكون معرّفة قبل _FE_REGISTRY عشان تتسجّل فيه.
#   CADClassicFE   ← classic + harmonic
#   CADTechnicalFE ← technical
#   CADSMCFE       ← smc
#   CADICTFE       ← ict
# ═══════════════════════════════════════════════════════════════

def _safe_atr(df):
    """
    ATR بأرضية صغيرة نسبة للسعر — يمنع القسمة على صفر في فترات الركود
    اللي السعر فيها ثابت تماماً. الأرضية نسبية للسعر مش رقم مطلق، عشان
    تفضل صحيحة سواء الأصل بيتداول عند 3 دولار أو 3000.
    """
    atr = df["atr"].astype(float)
    floor = df["close"].abs().astype(float) * 1e-6
    floor = floor.where(floor > 0, 1e-9)
    return atr.where(atr > floor, floor)

def _wilder_rma(series, period):
    """تنعيم Wilder (المستخدم في RSI/ADX/ATR الأصليين)."""
    return series.ewm(alpha=1.0 / period, adjust=False).mean()

def _rolling_slope(series, window):
    """
    ميل خط انحدار خطي على نافذة متحركة — محسوب بصيغة مغلقة (vectorized)
    بدل rolling().apply(polyfit) البطيء جداً على آلاف الصفوف.
    الميل مُطبَّع على السعر (نسبة تغير لكل شمعة) عشان يبقى مقارن عبر
    مستويات سعرية مختلفة.
    """
    y = series.astype(float)
    n = window
    t = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    s_y = y.rolling(n, min_periods=n).sum()
    s_ty = (t * y).rolling(n, min_periods=n).sum()
    # مواضع i داخل النافذة = t - (k-n+1) حيث k = فهرس آخر عنصر
    k = t
    s_iy = s_ty - (k - n + 1) * s_y
    sum_i = n * (n - 1) / 2.0
    sum_i2 = (n - 1) * n * (2 * n - 1) / 6.0
    denom = n * sum_i2 - sum_i ** 2
    slope = (n * s_iy - sum_i * s_y) / (denom + 1e-12)
    return slope

def _rolling_r2(series, window, slope):
    """معامل التحديد R² للانحدار أعلاه — قد إيه الحركة خطية فعلاً."""
    var_x = ((window ** 2 - 1) / 12.0)
    var_y = series.astype(float).rolling(window, min_periods=window).var(ddof=0)
    r2 = (slope ** 2) * var_x / (var_y + 1e-12)
    return r2.clip(0, 1)

def _adaptive_quality_gate(score, window=200, pct=0.90, min_periods=50):
    """
    بوابة "إعداد عالي الجودة" نسبية بدل رقم مطلق مخمَّن.

    ليه؟ عتبة ثابتة (مثلاً score ≥ 0.6) بتبقى إما مستحيلة أو تافهة حسب
    المدرسة والفريم والأصل — درجة التوافق مالهاش نفس التوزيع في كل مكان،
    فنفس الرقم ممكن ميتحققش ولا مرة في مدرسة ويتحقق نص الوقت في مدرسة
    تانية، وساعتها الفيتشور بيبقى ميت أو بلا معنى.

    البديل: "الإعداد ده من أقوى 10% من إعدادات آخر 200 شمعة" — مقياس
    نسبي بيفضل معبّر في أي سياق. مهم: الحساب بيستخدم النافذة السابقة
    **بس** (rolling على الماضي)، فمفيش أي تسريب من المستقبل.
    """
    thresh = score.rolling(window, min_periods=min_periods).quantile(pct)
    return ((score >= thresh) & (score > 0)).astype(int)

def _as_missing(arr):
    """
    أي قيمة مش منطقية (inf، أو أكبر من سقف float32 فهتبقى inf عند
    التحويل) بتتحول لـ NaN — يعني "ناقصة"، مش رقم كبير مخترع.
    """
    arr = np.asarray(arr, dtype=np.float64)
    bad = ~np.isfinite(arr) | (np.abs(arr) > np.finfo(np.float32).max)
    if bad.any():
        arr = arr.copy()
        arr[bad] = np.nan
    return arr

def _frame_as_missing(df):
    """الأعمدة الرقمية كمصفوفة float64، والقيم غير المنطقية NaN.

    بيرجع ndarray مش DataFrame: المستدعيان الوحيدان بيمرروا الناتج مباشرةً
    لـ sklearn اللي بيحوّله لمصفوفة على أي حال. الكتابة رجوعاً في الـ
    DataFrame كانت بتكلف ~عمود واحد __setitem__ لكل فيتشور في كل نداء
    (≈35 ألف نداء لكل فريم، ≈30% من زمن التدريب) لإطار بيتم رميه بعدها
    مباشرة. النتيجة الرقمية متطابقة.
    """
    return _as_missing(df.to_numpy(dtype=float, copy=False))

def _fix_degenerate_scale(scaler):
    """
    بيمنع القسمة على مدى ربيعي منهار.

    sklearn بيستبدل الـ scale بـ 1 بس لو كان أصغر من 10×eps (≈2e-15).
    لكن IQR = 1e-13 (عمود شبه ثابت جوه الشريحة) بيعدّي الشرط ده وبيفضل
    مقسوم عليه، فقيمة فرقها 0.001 عن الوسيط بتطلع 1e10. العمود ده
    عملياً ثابت، والتصرف الصح إننا نمركزه بس من غير قسمة.
    """
    scale = np.asarray(scaler.scale_, dtype=np.float64)
    center = np.abs(np.asarray(scaler.center_, dtype=np.float64))
    floor = np.maximum(center, 1.0) * 1e-9
    degenerate = ~np.isfinite(scale) | (scale <= floor)
    if degenerate.any():
        scale = scale.copy()
        scale[degenerate] = 1.0
        scaler.scale_ = scale
    return scaler

def add_cross_oil_features(df, tf_key, config):
    """Adds WTI/USD-relative features to `df`: the USD/CAD vs WTI/USD ratio's rolling
    z-score (mean-reversion signal) and the companion's recent return, both
    as normalized quantities. Returns `df` unchanged if companion data is
    unavailable, too short, or fails to align — never raises."""
    if not ENABLE_CROSS_ASSET_FEATURES:
        return df
    try:
        comp = get_companion_oil_data(tf_key, config)
        if comp.empty or len(comp) < 50:
            return df
        comp = (comp.sort_values("datetime")[["datetime", "close"]]
                     .rename(columns={"close": "_companion_close"}))
        out = pd.merge_asof(df.sort_values("datetime"), comp, on="datetime",
                             direction="backward")
        if out["_companion_close"].isna().mean() > 0.3:
            return df
        ratio = out["close"] / out["_companion_close"]
        roll = max(20, min(200, len(out) // 20))
        ratio_mean = ratio.rolling(roll, min_periods=roll // 2).mean()
        ratio_std = ratio.rolling(roll, min_periods=roll // 2).std()
        out["xoil_ratio_zscore"] = ((ratio - ratio_mean) / ratio_std.replace(0, np.nan)).clip(-5, 5)
        out["xoil_companion_ret"] = out["_companion_close"].pct_change(5)
        out["xoil_own_minus_companion_ret"] = out["close"].pct_change(5) - out["xoil_companion_ret"]
        return out.drop(columns=["_companion_close"]).reset_index(drop=True)
    except Exception as e:
        logging.warning(f"[{tf_key}] cross-oil feature engineering skipped: {e}")
        return df

def _add_regime_features(df):
    """
    نظام تقلّب/اتجاه: نسبة مئوية لـ ATR الحالي مقارنة بتوزيعه على نافذة
    أطول (200 شمعة) + تقريب مبسّط لقوة الاتجاه (ADX-like) من حركة
    high/low النسبية لـ ATR. يميّز "سوق متقلب/متجه" عن "سوق متماسك" —
    غائب عن الفيتشورز الحالية اللي بتركّز على الجلسة/الوقت.
    """
    df = df.copy()
    df["atr_pctrank_200"] = df["atr"].rolling(200, min_periods=50).apply(
        lambda x: (x[-1] > x).mean(), raw=True
    )
    up_move = df["high"].diff().clip(lower=0)
    down_move = (-df["low"].diff()).clip(lower=0)
    tr = df["atr"].replace(0, np.nan)
    plus_di = 100 * up_move.rolling(14).mean() / tr
    minus_di = 100 * down_move.rolling(14).mean() / tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df["adx_proxy_14"] = dx.rolling(14, min_periods=5).mean().fillna(0)
    return df

def _add_long_horizon_momentum_features(df):
    """
    Momentum بمدى أطول (20/50/100 شمعة) — أبطأ من الفيتشورز الحالية
    المرتبطة بالجلسة اليومية، مناسب أكتر للفريمات المتوسطة (1h/2h).
    """
    df = df.copy()
    for n in (20, 50, 100):
        df[f"roc_{n}"] = df["close"].pct_change(n)
    return df

FEATURE_GROUP_BUILDERS = {
    "regime": _add_regime_features,
    "long_momentum": _add_long_horizon_momentum_features,
}



class _CADBaseClassic:
    """
    الأساس المشترك بين المدارس الثلاث (تكنيكل / ICT / كلاسيك):
      • السكيلر وطريقة تقسيم الأعمدة
      • مؤشرات الأساس (ATR/EMA/جسم الشمعة) اللي كل المدارس محتاجاها
      • السوينج بوينتس المؤكدة (بدون lookahead)
      • دوال بناء الهدف (triple-barrier و ATR filter) — واحدة لكل المدارس
        عشان المقارنة بين المدارس تبقى عادلة: نفس تعريف "الصفقة الرابحة"
        بالظبط، والفرق الوحيد هو الفيتشورز اللي الموديل بيشوفها.
    كل مدرسة بترث الكلاس ده وبتضيف create_features الخاصة بيها بس.
    """

    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted = False

    # ── جلسات التداول (بتوقيت UTC) ──────────────────────────────
    def add_sessions(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        df["is_asia"]    = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"]  = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]      = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"] = ((h >= 12) & (h < 16)).astype(int)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_friday"]  = (df["day_of_week"] == 4).astype(int)
        df["is_monday"]  = (df["day_of_week"] == 0).astype(int)
        return df

    # ── مؤشرات الأساس ───────────────────────────────────────────
    def compute_base_indicators(self, df):
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]

        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                       axis=1).max(axis=1)
        df["true_range"] = tr
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c
        # ترتيب التقلب الحالي مقارنة بآخر 100 شمعة — نظام السوق (هادي/عنيف)
        df["atr_percentile"] = df["atr_pct"].rolling(100, min_periods=20).rank(pct=True)

        df["ema_50"] = c.ewm(span=50, adjust=False).mean()
        df["ema_200"] = c.ewm(span=200, adjust=False).mean()
        df["trend_filter"] = (df["ema_50"] > df["ema_200"]).astype(int)

        df["body_size"] = (c - o).abs()
        df["body_pct"] = df["body_size"] / (h - l + 1e-9)
        df["candle_range"] = (h - l)
        df["range_atr"] = (df["candle_range"] / _safe_atr(df)).clip(0, 50)
        df["upper_wick"] = h - np.maximum(c, o)
        df["lower_wick"] = np.minimum(c, o) - l
        df["upper_wick_pct"] = df["upper_wick"] / (df["candle_range"] + 1e-9)
        df["lower_wick_pct"] = df["lower_wick"] / (df["candle_range"] + 1e-9)
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["is_bull_candle"] = (c > o).astype(int)
        df["returns"] = c.pct_change()
        df["returns_3"] = c.pct_change(3)
        df["returns_5"] = c.pct_change(5)
        return df

    # ── الفوليوم (بيرجع محايد تلقائياً لو المزود بيرجّع أصفار) ──
    def add_volume_features(self, df):
        df = df.copy()
        vol = df["volume"].astype(float)
        vol_ma20 = vol.rolling(20, min_periods=5).mean()
        vol_std50 = vol.rolling(50, min_periods=10).std()
        vol_mean50 = vol.rolling(50, min_periods=10).mean()

        df["relative_volume"] = (vol / (vol_ma20 + 1e-9)).clip(0, 10).fillna(1.0)
        df["volume_zscore"] = (
            (vol - vol_mean50) / (vol_std50.replace(0, np.nan))
        ).fillna(0).clip(-4, 4)
        df["high_relative_volume"] = (df["relative_volume"] >= 1.5).astype(int)
        df["volume_trend"] = (vol_ma20 / (vol.rolling(50, min_periods=10).mean() + 1e-9)).fillna(1.0).clip(0, 5)
        df.attrs["has_real_volume"] = bool(vol.sum() > 0)
        return df

    # ── السوينجات المؤكدة (العلم بيتزاح بمقدار lookback = لحظة التأكيد) ──
    def add_swing_points(self, df, lookback=5):
        df = df.copy()
        h, l = df["high"], df["low"]
        n = len(df)
        is_sw_high = np.zeros(n, dtype=int)
        is_sw_low = np.zeros(n, dtype=int)

        hv, lv = h.values, l.values
        # نفس الشرط الأصلي (قمة/قاع فريدة داخل النافذة) بس متجهيًا على كل
        # النوافذ مرة واحدة بدل حلقة بايثون لكل شمعة. النتيجة متطابقة.
        win = 2 * lookback + 1
        if n >= win:
            swv = np.lib.stride_tricks.sliding_window_view
            wh, wl = swv(hv, win), swv(lv, win)
            ch, cl = hv[lookback:n - lookback], lv[lookback:n - lookback]
            is_sw_high[lookback:n - lookback] = (
                (wh.max(1) == ch) & ((wh == ch[:, None]).sum(1) == 1)).astype(int)
            is_sw_low[lookback:n - lookback] = (
                (wl.min(1) == cl) & ((wl == cl[:, None]).sum(1) == 1)).astype(int)

        confirmed_high = pd.Series(is_sw_high, index=df.index).shift(lookback).fillna(0).astype(int)
        confirmed_low = pd.Series(is_sw_low, index=df.index).shift(lookback).fillna(0).astype(int)
        df["swing_high_flag"] = confirmed_high
        df["swing_low_flag"] = confirmed_low
        df["last_swing_high"] = df["high"].shift(lookback).where(confirmed_high == 1).ffill()
        df["last_swing_low"] = df["low"].shift(lookback).where(confirmed_low == 1).ffill()
        # السوينج اللي قبل الأخير — لازم لمقارنة HH/HL في نظرية داو والدايفرجنس
        df["prev_swing_high"] = df["last_swing_high"].where(
            df["last_swing_high"] != df["last_swing_high"].shift(1)).ffill().shift(1).ffill()
        df["prev_swing_low"] = df["last_swing_low"].where(
            df["last_swing_low"] != df["last_swing_low"].shift(1)).ffill().shift(1).ffill()
        df["dist_to_last_swing_high"] = (df["last_swing_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_last_swing_low"] = (df["close"] - df["last_swing_low"]) / (df["close"] + 1e-9)
        return df

    # ── إنهاء البايبلاين: الإزاحة بشمعة + التنضيف + تحديد الفيتشورز ──
    def _finalize(self, df, shift=True, extra_no_shift=None):
        """
        كل فيتشور مُشتق بيتزاح شمعة واحدة لقدام — يعني قرار الشمعة الحالية
        بيتاخد بمعلومات الشمعة اللي قفلت فعلاً قبلها بس. الأعمدة الزمنية
        (الساعة/اليوم/الجلسة) مش بتتزاح لأنها معروفة سلفاً من غير أي
        معلومة مستقبلية.
        """
        no_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap",
            "is_weekend", "is_friday", "is_monday",
        ] + list(extra_no_shift or [])

        tech_cols = [c for c in df.columns if c not in no_shift]
        if shift:
            for col in tech_cols:
                df[col] = df[col].shift(1)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        warmup = max(50, len(df) // 20)
        df = df.iloc[warmup:].copy()
        df = df.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                         "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    # ── الأهداف (مشتركة بين المدارس — نفس تعريف الربح/الخسارة) ──
    def create_target(self, df, horizon=1, min_atr_mult=None, threshold=None):
        """
        بدل ما نصنّف كل شمعة كـ up/down حتى لو الحركة تافهة (ضجيج)،
        بنفلتر بـ min_atr_mult: أي حركة أصغر من (min_atr_mult × ATR وقت
        الإشارة) بتتشال خالص من عينة التدريب.
        """
        df = df.copy()
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        move = df["future_close"] - df["close"]

        if threshold is not None:
            df["target"] = np.where(df["pct_change"] > threshold, 2,
                            np.where(df["pct_change"] < -threshold, 0, 1))
            df["sample_weight"] = 1.0
            df.dropna(subset=["future_close"], inplace=True)
            df["target"] = df["target"].astype(int)
            return df

        if min_atr_mult and "atr" in df.columns:
            move_thresh = min_atr_mult * df["atr"]
            raw_target = np.where(move > move_thresh, 1,
                          np.where(move < -move_thresh, 0, -1))  # -1 = ضجيج، هيتشال
            df["target"] = raw_target
            n_before = len(df)
            df = df[df["target"] != -1].copy()
            n_after = len(df)
            logging.info(f"فلترة الهدف بـ ATR×{min_atr_mult}: اتشال {n_before - n_after} "
                         f"صف ضجيج من أصل {n_before} ({(n_before-n_after)/max(n_before,1)*100:.1f}%)")
        else:
            df["target"] = (df["future_close"] > df["close"]).astype(int)

        df["sample_weight"] = 1.0
        df.dropna(subset=["future_close"], inplace=True)
        df["target"] = df["target"].astype(int)
        return df

    def create_target_triple_barrier(self, df, horizon, atr_sl_mult, atr_tp_mult):
        """
        Triple-barrier labeling (طريقة López de Prado): السؤال اللي فعلاً
        بيحصل وقت التداول — "لو فتحنا صفقة شراء دلوقتي بنفس TP/SL اللي
        الباك تيستر هيستخدمهم، هل TP هيتحقق قبل SL خلال الأفق ده؟"
          target=1: TP الأول | target=0: SL الأول | يتشال: مفيش حسم.
        """
        df = df.copy()
        c = df["close"].values
        h = df["high"].values
        l = df["low"].values
        atr = df["atr"].values
        n = len(df)
        target = np.full(n, -1, dtype=int)

        # نفس منطق الحلقة المزدوجة الأصلية بالظبط، بس متجهيًا: لكل شمعة i
        # بنبص على نافذة [i+1, i+horizon] مرة واحدة لكل الصفوف بدل حلقة
        # بايثون. الحشو بـ ∓inf بيضمن إن الشمعات بعد نهاية البيانات ما
        # بتحققش أي حاجز. التعادل (TP و SL في نفس الشمعة) بيروح لـ TP —
        # زي الأصل بالظبط لأن فحص الـ TP كان بيسبق فحص الـ SL في الحلقة.
        swv = np.lib.stride_tricks.sliding_window_view
        # الحواجز لازم تتحسب من **سعر التنفيذ الحقيقي** مش من الإغلاق الخام.
        # الباك-تيست بيدخل عند close*(1+spread)*(1+slip)، يعني الحاجزين
        # الاتنين بيتزحزحوا لفوق: الاستوب بيقرب من السعر والهدف بيبعد.
        # لما الليبل بيتحسب من close الخام بيطلع متفائل بشكل منهجي —
        # قياس على الداتا الحقيقية: 15min الليبل بيقول 33.2% نجاح والواقع
        # 10.4%، و1h 41.6% مقابل 29.2%. ده كان بيخلي 53% من الصفقات
        # اللي بتضرب استوب في الباك-تيست متسمّية "ربح" في التدريب.
        _entry_px = c * (1.0 + INSTRUMENT_SPREAD_BPS / 10000.0) * (1.0 + INSTRUMENT_SLIPPAGE)
        tp_lvl = _entry_px + atr_tp_mult * atr
        sl_lvl = _entry_px - atr_sl_mult * atr
        h_ext = np.concatenate([h[1:], np.full(horizon, -np.inf)])
        l_ext = np.concatenate([l[1:], np.full(horizon, np.inf)])
        hit_tp = swv(h_ext, horizon)[:n] >= tp_lvl[:, None]
        hit_sl = swv(l_ext, horizon)[:n] <= sl_lvl[:, None]
        any_tp, any_sl = hit_tp.any(1), hit_sl.any(1)
        first_tp, first_sl = hit_tp.argmax(1), hit_sl.argmax(1)
        # التعادل (الهدف والاستوب في نفس الشمعة) بيروح للاستوب — نفس
        # قاعدة الباك-تيست بالظبط، بدل ما كان بيروح للهدف.
        tp_first = any_tp & (~any_sl | (first_tp < first_sl))
        sl_first = any_sl & ~tp_first
        usable = np.isfinite(atr) & (atr > 0)
        usable[n - 1] = False          # الأصل كان بيقف عند n-1
        target[tp_first & usable] = 1
        target[sl_first & usable] = 0

        df["target"] = target
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        n_before = len(df)

        # Rows where neither barrier was touched. Dropping them threw away
        # 14-42% of every timeframe on the XPT side of this engine (same
        # vectorised logic above, same loss). The vertical barrier keeps
        # them by falling back to the sign of the return at the horizon —
        # the third barrier in López de Prado's method, left out originally.
        undecided = df["target"].values == -1
        n_undecided = int(undecided.sum())

        if RECOVER_UNDECIDED_ROWS and n_undecided:
            fwd = df["pct_change"].values
            resolvable = undecided & np.isfinite(fwd)
            # لازم العائد يغطّي تكلفة الذهاب والعودة، مش مجرد يكون موجب.
            # خروج بالحاجز الزمني بعائد +0.1% والتكلفة 0.30% ده **خسارة**
            # فعلية؛ لو سمّيناه "ربح" الموديل بيتدرب على سؤال غير اللي
            # الباك-تيست بيسأله. القياس على الداتا الحقيقية: 74% من صفوف
            # 15min اللي كانت متسمّية ربح كده عائدها تحت التكلفة أصلاً
            # (1h: 41%، 2h: 29%) — وده بيخلي الموديل يتعلّم إشارات
            # مش قابلة للربح فعلياً.
            _rt_cost = 2.0 * (INSTRUMENT_SPREAD_BPS / 10000.0 + INSTRUMENT_SLIPPAGE)
            df.loc[resolvable, "target"] = (fwd[resolvable] > _rt_cost).astype(int)

            # These rows are real but weaker evidence: the move never reached
            # either barrier, so it should not carry the same weight as a
            # decisive one. Weight by how far it did travel, floored so the
            # row still counts for something.
            atr_col = df["atr"].values
            denom = np.where(atr_col > 0, atr_col, np.nan) / df["close"].values
            travelled = np.abs(fwd) / (denom * max(atr_tp_mult, 1e-9))
            w = np.ones(len(df), dtype=float)
            w[resolvable] = np.clip(travelled[resolvable], 0.1, 1.0)
            df["sample_weight"] = np.where(np.isfinite(w), w, 0.1)

            still_missing = undecided & ~np.isfinite(fwd)
            df = df[~still_missing].copy()
            logging.info(
                f"Triple-barrier target: {n_undecided} صف مكانش فيه حسم "
                f"({n_undecided / max(n_before, 1) * 100:.1f}%) — اتصنّفوا بالحاجز "
                f"الرأسي بدل ما يتشالوا (متوسط الوزن "
                f"{df.loc[df['sample_weight'] < 1.0, 'sample_weight'].mean():.2f}). "
                f"اتشال {int(still_missing.sum())} صف بس (أفق ناقص في آخر السلسلة)."
            )
        else:
            df["sample_weight"] = 1.0
            df = df[df["target"] != -1].copy()
            logging.info(f"Triple-barrier target: اتشال {n_before - len(df)} صف غامض "
                         f"(مفيش TP ولا SL اتحقق خلال {horizon} شمعة) من أصل {n_before} "
                         f"({(n_before-len(df))/max(n_before,1)*100:.1f}%) — الباقي حسم واضح")
        df["target"] = df["target"].astype(int)
        return df

    # ── السكيلر ──
    def fit_scaler(self, X):
        # لازم نشيل inf قبل الـ fit: لو دخل، الوسيط والمدى الربيعي
        # المحسوبين هيبقوا غلط والتقييس كله يتلوث بعدها.
        if isinstance(X, pd.DataFrame):
            cols = list(X.columns)
            X = _frame_as_missing(X)
            self.feature_columns = cols
        else:
            X = _as_missing(X)
        self.scaler.fit(X)
        _fix_degenerate_scale(self.scaler)   # يمنع انفجار الأعمدة شبه الثابتة
        self.scaler_fitted = True

    def transform(self, X):
        if not self.scaler_fitted:
            raise RuntimeError("الـ scaler لازم يتدرب أولاً (fit_scaler)")
        if isinstance(X, pd.DataFrame):
            X = _frame_as_missing(X[self.feature_columns])
        else:
            X = _as_missing(X)
        # أي قيمة غير منطقية ناتجة عن التقييس نفسه بتتعامل كناقصة
        return _as_missing(self.scaler.transform(X))

    def fit_transform(self, X):
        self.fit_scaler(X)
        return self.transform(X)


def configure_school(slug, display, htf_features, engineer_cls, models_dir=None):
    """
    Binds a school to the engine. Call once, after defining the school's
    FeatureEngineer subclass and before calling train_all_models().

    slug          filename + metrics key + confluence column prefix
    display       name shown in logs and reports
    htf_features  columns carried down from the higher timeframe as bias context
    engineer_cls  the school's BaseFeatureEngineer subclass
    models_dir    output directory (defaults to models/{slug}/{SYMBOL_SAFE})
    """
    global SCHOOL, SCHOOL_DISPLAY, FeatureEngineer, MODELS_DIR

    if not issubclass(engineer_cls, BaseFeatureEngineer):
        raise TypeError(
            f"engineer_cls must subclass BaseFeatureEngineer, got {engineer_cls!r}. "
            "The SMC notebook's engineer was a standalone class; port it before use."
        )

    SCHOOL = slug
    SCHOOL_DISPLAY = display
    FeatureEngineer = engineer_cls
    MODELS_DIR = models_dir or f"models/{slug}/{SYMBOL_SAFE}"
    MultiTimeframeBuilder.HTF_FEATURES = list(htf_features)

    os.makedirs(MODELS_DIR, exist_ok=True)

    # Swap in a school-specific log file, replacing any previous one.
    root = logging.getLogger()
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler):
            root.removeHandler(h)
            h.close()
    fh = logging.FileHandler(f"training_{slug}_usdcad.log")
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    root.addHandler(fh)

    logging.info(f"School configured: {slug} ({display}) -> {MODELS_DIR}")
    return SCHOOL


class CADClassicFE(_CADBaseClassic):
    """
    ══════════════════════════════════════════════════════════════
    المدرسة الكلاسيكية (Classical Technical Analysis)
    ══════════════════════════════════════════════════════════════
    أقدم مدرسة في التحليل الفني — من نظرية داو (1900) لأعمال إدواردز
    وماجي في "التحليل الفني لاتجاهات الأسهم". الفلسفة: السعر بيتحرك في
    اتجاهات، والاتجاهات بتترك أشكال متكررة على الشارت، والحجم بيأكدها.
    مفيش هنا "نية مؤسسات" ولا مؤشرات رياضية معقدة — الأدوات هي:

      1) نظرية داو   — تسلسل القمم والقيعان (HH/HL مقابل LH/LL)
      2) الدعم والمقاومة — مستويات من السوينجات + قوتها بعدد اللمسات
                            + الأرقام النفسية المستديرة
      3) نقاط البيفوت — Floor Pivots الكلاسيكية (P, R1-R3, S1-S3) يومي وأسبوعي
      4) فيبوناتشي   — تصحيحات 23.6/38.2/50/61.8/78.6 وامتدادات 127/161.8
      5) خطوط الاتجاه والقنوات — انحدار خطي على القمم والقيعان
      6) النماذج السعرية — قمة/قاع مزدوج وثلاثي، رأس وكتفين، مثلثات،
                            أوتاد، مستطيلات، أعلام
      7) الشموع اليابانية — 20+ نموذج (ابتلاع، مطرقة، دوجي، نجمة الصباح…)
      8) الفجوات      — تصنيفها (عادية/كسر/استمرار/إنهاك) وحالة ردمها
      9) تأكيد الحجم  — قاعدة داو: الحجم لازم يمشي مع الاتجاه
    """

    # ══════════════════════════════════════════════════════
    # 1) نظرية داو + الدعم/المقاومة + النماذج السعرية
    # ══════════════════════════════════════════════════════
    def add_price_structure_patterns(self, df, tol_atr=0.6):
        """
        كل النماذج هنا بتتبني على السوينجات **المؤكدة** بس (المُزاحة أصلاً
        بمقدار lookback في add_swing_points)، يعني النموذج بيتعلن بعد ما
        يكتمل فعلاً — بالظبط زي ما المحلل بيرسمه على الشارت الحقيقي،
        من غير أي استفادة من شمعات لسه ماحصلتش.
        """
        df = df.copy()
        n = len(df)
        hv, lv, cv = df["high"].values, df["low"].values, df["close"].values
        atrv = df["atr"].values
        sw_h = df["swing_high_flag"].values
        sw_l = df["swing_low_flag"].values
        lsh = df["last_swing_high"].values
        lsl = df["last_swing_low"].values

        # مخرجات
        dow = np.zeros(n, dtype=int)
        dow_strength = np.zeros(n, dtype=float)
        hh = np.zeros(n, dtype=int); hl = np.zeros(n, dtype=int)
        lh = np.zeros(n, dtype=int); ll = np.zeros(n, dtype=int)
        res_level = np.full(n, np.nan); sup_level = np.full(n, np.nan)
        res_touches = np.zeros(n, dtype=float); sup_touches = np.zeros(n, dtype=float)
        pat = {k: np.zeros(n, dtype=int) for k in (
            "double_top", "double_bottom", "triple_top", "triple_bottom",
            "head_shoulders", "inv_head_shoulders", "triangle_ascending",
            "triangle_descending", "triangle_symmetric", "wedge_rising",
            "wedge_falling", "rectangle_range")}
        pat_age = np.full(n, 999.0)

        highs = []   # (index, price) للسوينجات المؤكدة
        lows = []
        cur_dow, cur_strength = 0, 0.0
        cur_hh = cur_hl = cur_lh = cur_ll = 0
        cur_pat = {k: 0 for k in pat}
        last_pat_idx = None

        for i in range(n):
            a = atrv[i] if (not np.isnan(atrv[i]) and atrv[i] > 0) else np.nan
            tol = tol_atr * a if not np.isnan(a) else np.nan

            new_swing = False
            if sw_h[i] == 1 and not np.isnan(lsh[i]):
                highs.append((i, lsh[i]))
                new_swing = True
            if sw_l[i] == 1 and not np.isnan(lsl[i]):
                lows.append((i, lsl[i]))
                new_swing = True

            if new_swing and not np.isnan(tol):
                # ── نظرية داو: مقارنة آخر قمتين وآخر قاعين ──
                if len(highs) >= 2:
                    cur_hh = 1 if highs[-1][1] > highs[-2][1] else 0
                    cur_lh = 1 if highs[-1][1] < highs[-2][1] else 0
                if len(lows) >= 2:
                    cur_hl = 1 if lows[-1][1] > lows[-2][1] else 0
                    cur_ll = 1 if lows[-1][1] < lows[-2][1] else 0

                if cur_hh and cur_hl:
                    cur_dow, cur_strength = 1, min(cur_strength + 1, 5) if cur_dow == 1 else 1
                elif cur_lh and cur_ll:
                    cur_dow, cur_strength = -1, min(cur_strength + 1, 5) if cur_dow == -1 else 1
                else:
                    cur_dow, cur_strength = 0, 0.0   # تصحيح أو نطاق عرضي

                # ── النماذج السعرية ──
                cur_pat = {k: 0 for k in cur_pat}
                h3 = [p for _, p in highs[-3:]]
                l3 = [p for _, p in lows[-3:]]

                if len(h3) >= 2 and abs(h3[-1] - h3[-2]) < tol:
                    cur_pat["double_top"] = 1
                    if len(h3) >= 3 and abs(h3[-3] - h3[-1]) < tol:
                        cur_pat["triple_top"] = 1
                        cur_pat["double_top"] = 0
                if len(l3) >= 2 and abs(l3[-1] - l3[-2]) < tol:
                    cur_pat["double_bottom"] = 1
                    if len(l3) >= 3 and abs(l3[-3] - l3[-1]) < tol:
                        cur_pat["triple_bottom"] = 1
                        cur_pat["double_bottom"] = 0

                # رأس وكتفين: قمة وسطى أعلى من الاتنين، والكتفين متقاربين
                if len(h3) >= 3:
                    left, head, right = h3[-3], h3[-2], h3[-1]
                    if head > left and head > right and abs(left - right) < tol * 1.5:
                        cur_pat["head_shoulders"] = 1
                if len(l3) >= 3:
                    left, head, right = l3[-3], l3[-2], l3[-1]
                    if head < left and head < right and abs(left - right) < tol * 1.5:
                        cur_pat["inv_head_shoulders"] = 1

                # المثلثات والأوتاد (من ميل القمم مقابل ميل القيعان)
                if len(h3) >= 2 and len(l3) >= 2:
                    h_rising = h3[-1] > h3[-2] + tol * 0.5
                    h_falling = h3[-1] < h3[-2] - tol * 0.5
                    h_flat = not h_rising and not h_falling
                    l_rising = l3[-1] > l3[-2] + tol * 0.5
                    l_falling = l3[-1] < l3[-2] - tol * 0.5
                    l_flat = not l_rising and not l_falling

                    if h_flat and l_rising:
                        cur_pat["triangle_ascending"] = 1      # صاعد عادةً
                    elif l_flat and h_falling:
                        cur_pat["triangle_descending"] = 1     # هابط عادةً
                    elif h_falling and l_rising:
                        cur_pat["triangle_symmetric"] = 1      # استمرار في اتجاه الكسر
                    elif h_rising and l_rising and (h3[-1] - l3[-1]) < (h3[-2] - l3[-2]):
                        cur_pat["wedge_rising"] = 1            # انعكاسي هابط
                    elif h_falling and l_falling and (h3[-1] - l3[-1]) < (h3[-2] - l3[-2]):
                        cur_pat["wedge_falling"] = 1           # انعكاسي صاعد
                    elif h_flat and l_flat:
                        cur_pat["rectangle_range"] = 1
                if any(cur_pat.values()):
                    last_pat_idx = i

            # ── قوة الدعم/المقاومة: كام سوينج قريب من نفس المستوى ──
            if highs and not np.isnan(tol):
                lvl = highs[-1][1]
                res_level[i] = lvl
                res_touches[i] = sum(1 for _, p in highs[-8:] if abs(p - lvl) < tol)
            if lows and not np.isnan(tol):
                lvl = lows[-1][1]
                sup_level[i] = lvl
                sup_touches[i] = sum(1 for _, p in lows[-8:] if abs(p - lvl) < tol)

            dow[i], dow_strength[i] = cur_dow, cur_strength
            hh[i], hl[i], lh[i], ll[i] = cur_hh, cur_hl, cur_lh, cur_ll
            for k in pat:
                pat[k][i] = cur_pat[k]
            pat_age[i] = (i - last_pat_idx) if last_pat_idx is not None else 999.0

        c_s = df["close"]
        df["dow_trend"] = dow
        df["trend_state"] = dow
        df["dow_trend_strength"] = dow_strength / 5.0
        df["structure_hh"] = hh
        df["structure_hl"] = hl
        df["structure_lh"] = lh
        df["structure_ll"] = ll
        df["structure_bullish"] = ((hh == 1) & (hl == 1)).astype(int)
        df["structure_bearish"] = ((lh == 1) & (ll == 1)).astype(int)

        for k, v in pat.items():
            df[f"pattern_{k}"] = v
        df["pattern_age"] = pd.Series(pat_age, index=df.index).clip(0, 200)
        df["pattern_freshness"] = np.exp(-df["pattern_age"] / 15.0)
        df["pattern_bullish"] = ((df["pattern_double_bottom"] + df["pattern_triple_bottom"] +
                                  df["pattern_inv_head_shoulders"] + df["pattern_triangle_ascending"] +
                                  df["pattern_wedge_falling"]) > 0).astype(int)
        df["pattern_bearish"] = ((df["pattern_double_top"] + df["pattern_triple_top"] +
                                  df["pattern_head_shoulders"] + df["pattern_triangle_descending"] +
                                  df["pattern_wedge_rising"]) > 0).astype(int)

        # ── الدعم والمقاومة ──
        df["resistance_level"] = res_level
        df["support_level"] = sup_level
        df["resistance_touches"] = res_touches
        df["support_touches"] = sup_touches
        df["dist_to_resistance"] = ((df["resistance_level"] - c_s) / (c_s + 1e-9)).fillna(0)
        df["dist_to_support"] = ((c_s - df["support_level"]) / (c_s + 1e-9)).fillna(0)
        sr_range = (df["resistance_level"] - df["support_level"]).replace(0, np.nan)
        df["sr_position"] = ((c_s - df["support_level"]) / sr_range).clip(0, 1).fillna(0.5)
        # مستوى اتلمس 3 مرات أقوى بكتير من مستوى اتلمس مرة — قاعدة كلاسيكية
        df["resistance_strength"] = (res_touches / 4.0).clip(0, 1)
        df["support_strength"] = (sup_touches / 4.0).clip(0, 1)
        df["broke_resistance"] = (c_s > df["resistance_level"]).astype(int)
        df["broke_support"] = (c_s < df["support_level"]).astype(int)

        # ── الأرقام النفسية المستديرة (مقاومة/دعم بدون أي سبب فني) ──
        magnitude = np.power(10.0, np.floor(np.log10(c_s.abs().replace(0, np.nan))) - 1)
        magnitude = magnitude.fillna(1.0).replace(0, 1.0)
        nearest_round = (c_s / magnitude).round() * magnitude
        df["dist_to_round_number"] = ((nearest_round - c_s).abs() / (c_s + 1e-9))
        df["at_round_number"] = (df["dist_to_round_number"] < 0.001).astype(int)
        return df

    # ══════════════════════════════════════════════════════
    # Trend maturity — Dow theory's fourth tenet: trends persist until a
    # clear reversal signal, and how long one has run is itself
    # information. `dow_trend` (above) already tracks direction; this
    # tracks how many bars it's held and a decayed freshness/maturity
    # score, same shape as the existing pattern_freshness convention.
    # ══════════════════════════════════════════════════════
    def add_trend_maturity(self, df):
        df = df.copy()
        trend = df["dow_trend"].values
        n = len(df)
        # صفر عند كل تغيّر اتجاه، وإلا +1 — نفس الأصل، من غير حلقة بايثون.
        idx = np.arange(n)
        changed = np.empty(n, dtype=bool)
        changed[0] = False
        changed[1:] = trend[1:] != trend[:-1]
        run_start = np.maximum.accumulate(np.where(changed, idx, 0))
        age = (idx - run_start).astype(float)
        first_run = run_start == 0
        age[first_run] = idx[first_run] + 1.0
        df["dow_trend_age"] = age
        df["dow_trend_freshness"] = np.exp(-df["dow_trend_age"] / 15.0)
        df["dow_trend_maturity"] = 1.0 - df["dow_trend_freshness"]
        return df

    # ══════════════════════════════════════════════════════
    # 2) نقاط البيفوت الكلاسيكية (Floor Pivots)
    # ══════════════════════════════════════════════════════
    def add_pivot_points(self, df):
        """
        بيفوت اليوم بيتحسب من (High/Low/Close) اليوم **السابق** المكتمل —
        فهو معروف بالكامل من قبل ما اليوم يبدأ، مفيش lookahead.
        """
        df = df.copy()
        c = df["close"]
        day = df["datetime"].dt.date
        week = df["datetime"].dt.to_period("W").astype(str)

        for label, key in (("d", day), ("w", week)):
            agg = df.groupby(key).agg(hi=("high", "max"), lo=("low", "min"),
                                      cl=("close", "last"))
            prev = agg.shift(1)
            ph = key.map(prev["hi"]).astype(float)
            pl = key.map(prev["lo"]).astype(float)
            pc = key.map(prev["cl"]).astype(float)

            p = (ph + pl + pc) / 3
            rng = (ph - pl)
            levels = {
                "p": p,
                "r1": 2 * p - pl, "s1": 2 * p - ph,
                "r2": p + rng,    "s2": p - rng,
                "r3": ph + 2 * (p - pl), "s3": pl - 2 * (ph - p),
            }
            for name, lvl in levels.items():
                df[f"dist_to_{label}pivot_{name}"] = ((lvl - c) / (c + 1e-9)).fillna(0).clip(-1, 1)
            df[f"{label}pivot_above"] = (c > p).astype(int)
            # موقع السعر بين S1 و R1 — النطاق اللي بيتحرك فيه السعر أغلب اليوم
            band = (levels["r1"] - levels["s1"]).replace(0, np.nan)
            df[f"{label}pivot_position"] = ((c - levels["s1"]) / band).clip(-1, 2).fillna(0.5)
        df["pivot_position"] = df["dpivot_position"]
        return df

    # ══════════════════════════════════════════════════════
    # 3) فيبوناتشي
    # ══════════════════════════════════════════════════════
    def add_fibonacci(self, df):
        df = df.copy()
        c = df["close"]
        hi, lo = df["last_swing_high"], df["last_swing_low"]
        rng = (hi - lo).replace(0, np.nan)

        pos = ((c - lo) / rng).clip(-0.5, 1.5)
        df["fib_position"] = pos.fillna(0.5)
        df["swing_range_atr"] = (rng / (df["atr"] + 1e-9)).fillna(0).clip(0, 30)

        # ── مستويات التصحيح ──
        for lvl in (0.236, 0.382, 0.5, 0.618, 0.786):
            tag = str(lvl).replace("0.", "").replace(".", "_")
            level_price = lo + lvl * rng
            df[f"dist_to_fib_{tag}"] = ((level_price - c) / (c + 1e-9)).fillna(0).clip(-1, 1)
        # منطقة الذهب الكلاسيكية: 38.2% - 61.8% (أهم منطقة ارتداد)
        df["in_golden_pocket"] = ((df["fib_position"] >= 0.382) &
                                  (df["fib_position"] <= 0.618)).astype(int)
        df["in_shallow_retrace"] = ((df["fib_position"] >= 0.618) &
                                    (df["fib_position"] <= 0.85)).astype(int)
        df["in_deep_retrace"] = ((df["fib_position"] >= 0.15) &
                                 (df["fib_position"] <= 0.382)).astype(int)

        # ── الامتدادات (أهداف بعد كسر الساق) ──
        for lvl in (1.272, 1.618):
            tag = str(lvl).replace(".", "_")
            df[f"dist_to_fib_ext_{tag}_up"] = ((lo + lvl * rng - c) / (c + 1e-9)).fillna(0).clip(-2, 2)
            df[f"dist_to_fib_ext_{tag}_dn"] = ((c - (hi - lvl * rng)) / (c + 1e-9)).fillna(0).clip(-2, 2)
        return df

    # ══════════════════════════════════════════════════════
    # 4) خطوط الاتجاه والقنوات السعرية
    # ══════════════════════════════════════════════════════
    def add_trendlines_channels(self, df):
        """
        بدل رسم الخط يدوياً على قمتين، بنستخدم انحدار خطي على نافذة
        متحركة — نفس الفكرة بالظبط لكن قابلة للقياس والتكرار: الميل =
        اتجاه الخط، R² = قد إيه الحركة ملتزمة بالخط فعلاً، والانحراف عن
        الخط = بُعد السعر عن قناته.
        """
        df = df.copy()
        c, h, l = df["close"], df["high"], df["low"]

        for w in (20, 50, 100):
            if len(df) < w + 5:
                continue
            slope_c = _rolling_slope(c, w)
            mean_c = c.rolling(w, min_periods=w).mean()
            fitted_last = mean_c + slope_c * (w - 1) / 2.0
            df[f"trendline_slope_{w}"] = (slope_c / (c + 1e-9)) * 100
            df[f"trendline_r2_{w}"] = _rolling_r2(c, w, slope_c)
            df[f"dev_from_trendline_{w}"] = ((c - fitted_last) / (df["atr"] + 1e-9)).clip(-6, 6)

            # قناة: خط القمم وخط القيعان
            slope_h = _rolling_slope(h, w)
            slope_l = _rolling_slope(l, w)
            df[f"channel_converging_{w}"] = ((slope_h < 0) & (slope_l > 0)).astype(int)
            df[f"channel_diverging_{w}"] = ((slope_h > 0) & (slope_l < 0)).astype(int)
            df[f"channel_parallel_{w}"] = (
                (slope_h * slope_l > 0) &
                ((slope_h - slope_l).abs() / (slope_h.abs() + slope_l.abs() + 1e-9) < 0.3)
            ).astype(int)
            ch_hi = h.rolling(w, min_periods=5).max()
            ch_lo = l.rolling(w, min_periods=5).min()
            df[f"channel_position_{w}"] = ((c - ch_lo) / (ch_hi - ch_lo + 1e-9)).clip(0, 1)
            df[f"channel_width_atr_{w}"] = ((ch_hi - ch_lo) / (df["atr"] + 1e-9)).clip(0, 50)

        # الاتجاه العام حسب المتوسطات الكلاسيكية (50/200)
        sma50 = c.rolling(50, min_periods=10).mean()
        sma200 = c.rolling(200, min_periods=40).mean()
        df["sma_50"] = sma50
        df["sma_200"] = sma200
        df["ma_cross_state"] = np.where(sma50 > sma200, 1, -1)
        df["golden_cross"] = ((sma50 > sma200) & (sma50.shift(1) <= sma200.shift(1))).astype(int)
        df["death_cross"] = ((sma50 < sma200) & (sma50.shift(1) >= sma200.shift(1))).astype(int)
        df["dist_to_sma50"] = (c - sma50) / (c + 1e-9)
        df["dist_to_sma200"] = (c - sma200) / (c + 1e-9)
        df["sma50_slope"] = sma50.pct_change(5)
        df["sma200_slope"] = sma200.pct_change(10)
        return df

    # ══════════════════════════════════════════════════════
    # 5) نماذج الشموع اليابانية
    # ══════════════════════════════════════════════════════
    def add_candlestick_patterns(self, df):
        df = df.copy()
        o, h, l, c = df["open"], df["high"], df["low"], df["close"]
        body = df["body_size"]
        rng = df["candle_range"].replace(0, np.nan)
        upper, lower = df["upper_wick"], df["lower_wick"]
        bull = c > o
        bear = c < o
        avg_body = body.rolling(14, min_periods=5).mean()
        big_body = body > 1.3 * avg_body

        po, pc, ph, pl = o.shift(1), c.shift(1), h.shift(1), l.shift(1)
        pbody = (pc - po).abs()
        pbull, pbear = pc > po, pc < po

        # ── شموع مفردة ──
        df["cdl_doji"] = ((body / rng) < 0.1).astype(int).fillna(0)
        df["cdl_dragonfly_doji"] = (df["cdl_doji"].astype(bool) &
                                    (lower / rng > 0.6)).astype(int)
        df["cdl_gravestone_doji"] = (df["cdl_doji"].astype(bool) &
                                     (upper / rng > 0.6)).astype(int)
        df["cdl_marubozu_bull"] = (bull & ((body / rng) > 0.9)).astype(int)
        df["cdl_marubozu_bear"] = (bear & ((body / rng) > 0.9)).astype(int)
        # المطرقة: جسم صغير فوق + فتيل سفلي طويل (رفض للهبوط)
        df["cdl_hammer"] = ((lower > 2 * body) & (upper < body) &
                            ((body / rng) < 0.4)).astype(int)
        df["cdl_inverted_hammer"] = ((upper > 2 * body) & (lower < body) &
                                     ((body / rng) < 0.4)).astype(int)
        df["cdl_shooting_star"] = (df["cdl_inverted_hammer"].astype(bool) & pbull).astype(int)
        df["cdl_hanging_man"] = (df["cdl_hammer"].astype(bool) & pbull).astype(int)
        df["cdl_spinning_top"] = (((body / rng) < 0.3) & (upper > body) & (lower > body)).astype(int)

        # ── شمعتين ──
        df["cdl_bullish_engulfing"] = (bull & pbear & (c >= po) & (o <= pc) & big_body).astype(int)
        df["cdl_bearish_engulfing"] = (bear & pbull & (c <= po) & (o >= pc) & big_body).astype(int)
        df["cdl_bullish_harami"] = (bull & pbear & (c <= po) & (o >= pc) & (body < pbody * 0.6)).astype(int)
        df["cdl_bearish_harami"] = (bear & pbull & (c >= po) & (o <= pc) & (body < pbody * 0.6)).astype(int)
        df["cdl_piercing_line"] = (bull & pbear & (o < pl) & (c > (po + pc) / 2) & (c < po)).astype(int)
        df["cdl_dark_cloud"] = (bear & pbull & (o > ph) & (c < (po + pc) / 2) & (c > po)).astype(int)
        df["cdl_tweezer_top"] = ((h - ph).abs() < 0.1 * df["atr"]).astype(int) * pbull.astype(int) * bear.astype(int)
        df["cdl_tweezer_bottom"] = ((l - pl).abs() < 0.1 * df["atr"]).astype(int) * pbear.astype(int) * bull.astype(int)
        df["cdl_inside_bar"] = ((h <= ph) & (l >= pl)).astype(int)
        df["cdl_outside_bar"] = ((h > ph) & (l < pl)).astype(int)

        # ── ثلاث شموع ──
        ppo, ppc = o.shift(2), c.shift(2)
        ppbull, ppbear = ppc > ppo, ppc < ppo
        small_mid = (pbody < body * 0.5)
        df["cdl_morning_star"] = (ppbear & small_mid & bull & (c > (ppo + ppc) / 2)).astype(int)
        df["cdl_evening_star"] = (ppbull & small_mid & bear & (c < (ppo + ppc) / 2)).astype(int)
        df["cdl_three_white_soldiers"] = (bull & pbull & ppbull & (c > pc) & (pc > ppc) &
                                          big_body).astype(int)
        df["cdl_three_black_crows"] = (bear & pbear & ppbear & (c < pc) & (pc < ppc) &
                                       big_body).astype(int)

        bull_cdl = ["cdl_hammer", "cdl_bullish_engulfing", "cdl_bullish_harami",
                    "cdl_piercing_line", "cdl_morning_star", "cdl_three_white_soldiers",
                    "cdl_dragonfly_doji", "cdl_tweezer_bottom", "cdl_marubozu_bull"]
        bear_cdl = ["cdl_shooting_star", "cdl_bearish_engulfing", "cdl_bearish_harami",
                    "cdl_dark_cloud", "cdl_evening_star", "cdl_three_black_crows",
                    "cdl_gravestone_doji", "cdl_tweezer_top", "cdl_marubozu_bear",
                    "cdl_hanging_man"]
        df["candle_bull_score"] = df[bull_cdl].sum(axis=1).clip(0, 3) / 3.0
        df["candle_bear_score"] = df[bear_cdl].sum(axis=1).clip(0, 3) / 3.0

        # نموذج شمعة عند مستوى دعم/مقاومة أقوى بكتير من نموذج في الفراغ —
        # ده جوهر القراءة الكلاسيكية: السياق قبل الشكل.
        near_sup = (df["dist_to_support"].abs() < 0.004).astype(int)
        near_res = (df["dist_to_resistance"].abs() < 0.004).astype(int)
        df["bull_candle_at_support"] = df["candle_bull_score"] * near_sup
        df["bear_candle_at_resistance"] = df["candle_bear_score"] * near_res
        return df

    # ══════════════════════════════════════════════════════
    # 6) الفجوات السعرية
    # ══════════════════════════════════════════════════════
    def add_gaps(self, df):
        df = df.copy()
        c, h, l = df["close"], df["high"], df["low"]
        ph, pl, pc = h.shift(1), l.shift(1), c.shift(1)

        gap_up = (l > ph)
        gap_dn = (h < pl)
        df["gap_up"] = gap_up.astype(int)
        df["gap_down"] = gap_dn.astype(int)
        gap_size = np.where(gap_up, l - ph, np.where(gap_dn, pl - h, 0.0))
        df["gap_size_atr"] = (pd.Series(gap_size, index=df.index) /
                              (df["atr"] + 1e-9)).clip(0, 10)

        # تصنيف كلاسيكي: فجوة كسر (بحجم عالي عند مستوى) مقابل فجوة إنهاك
        # (بعد اتجاه طويل) — التمييز بيغيّر التفسير تماماً.
        trend_len = df["dow_trend_strength"] if "dow_trend_strength" in df.columns else 0
        df["breakaway_gap"] = ((df["gap_size_atr"] > 0.5) &
                               (df["relative_volume"] > 1.5)).astype(int)
        df["exhaustion_gap"] = ((df["gap_size_atr"] > 0.5) &
                                (pd.Series(trend_len, index=df.index) >= 0.6)).astype(int)

        # مستوى الفجوة المفتوحة الأخيرة + هل السعر ردمها؟
        gap_level = pd.Series(np.where(gap_up | gap_dn, pc, np.nan), index=df.index).ffill()
        df["dist_to_last_gap"] = ((gap_level - c) / (c + 1e-9)).fillna(0).clip(-1, 1)
        gap_dir = pd.Series(np.where(gap_up, 1, np.where(gap_dn, -1, np.nan)),
                            index=df.index).ffill().fillna(0)
        df["gap_filled"] = (((gap_dir > 0) & (l <= gap_level)) |
                            ((gap_dir < 0) & (h >= gap_level))).astype(int)
        df["open_gap_above"] = ((gap_dir < 0) & (gap_level > c)).astype(int)
        df["open_gap_below"] = ((gap_dir > 0) & (gap_level < c)).astype(int)
        return df

    # ══════════════════════════════════════════════════════
    # 7) تأكيد الحجم (قاعدة داو الثالثة)
    # ══════════════════════════════════════════════════════
    def add_volume_confirmation(self, df):
        df = df.copy()
        vol = df["volume"].astype(float)
        has_vol = bool(vol.sum() > 0)
        df.attrs["has_real_volume"] = has_vol

        if not has_vol:
            for col in ("volume_confirms_trend", "breakout_volume",
                        "climax_volume", "volume_divergence"):
                df[col] = 0.0
            return df

        # داو: في الاتجاه الصاعد الحجم بيزيد مع الصعود ويقل مع التصحيح
        price_up = (df["returns"] > 0).astype(int) * 2 - 1
        vol_up = (vol > vol.rolling(10, min_periods=3).mean()).astype(int) * 2 - 1
        df["volume_confirms_trend"] = (price_up * vol_up *
                                       df["dow_trend"].abs()).astype(float)
        df["breakout_volume"] = ((df["relative_volume"] > 1.8) &
                                 ((df["broke_resistance"] == 1) |
                                  (df["broke_support"] == 1))).astype(int)
        # حجم ذروة (climax) بعد اتجاه = علامة إنهاك كلاسيكية
        df["climax_volume"] = ((df["relative_volume"] > 2.5) &
                               (df["range_atr"] > 1.5)).astype(int)
        # دايفرجنس حجمي: السعر بيعمل قمة أعلى والحجم بيقل
        price_10 = df["close"].pct_change(10)
        vol_10 = vol.rolling(5, min_periods=2).mean().pct_change(10)
        df["volume_divergence"] = ((np.sign(price_10) != np.sign(vol_10)) &
                                   (price_10.abs() > 0.005)).astype(int)
        return df

    # ══════════════════════════════════════════════════════
    # 8) درجة التوافق الكلاسيكية
    # ══════════════════════════════════════════════════════
    def add_confluence_score(self, df, has_real_volume=False):
        """
        الترتيب الكلاسيكي للأهمية: الاتجاه (داو) أولاً، بعدين موقع السعر
        من الدعم/المقاومة، بعدين النموذج، وأخيراً الشمعة كـ "زناد" —
        شمعة انعكاسية لوحدها في وسط اللا-مكان مالهاش قيمة تُذكر.
        """
        df = df.copy()

        trend_bull = ((df["dow_trend"] > 0).astype(float) * (0.5 + 0.5 * df["dow_trend_strength"])
                      + (df["ma_cross_state"] > 0).astype(float) * 0.5).clip(0, 1)
        trend_bear = ((df["dow_trend"] < 0).astype(float) * (0.5 + 0.5 * df["dow_trend_strength"])
                      + (df["ma_cross_state"] < 0).astype(float) * 0.5).clip(0, 1)

        # الموقع: قرب الدعم مع دعم قوي = فرصة شراء كلاسيكية
        loc_bull = ((1 - df["sr_position"]) * (0.5 + 0.5 * df["support_strength"])).clip(0, 1)
        loc_bear = (df["sr_position"] * (0.5 + 0.5 * df["resistance_strength"])).clip(0, 1)

        pat_bull = df["pattern_bullish"] * df["pattern_freshness"]
        pat_bear = df["pattern_bearish"] * df["pattern_freshness"]

        fib_bull = df["in_golden_pocket"] * (df["dow_trend"] > 0).astype(float)
        fib_bear = df["in_golden_pocket"] * (df["dow_trend"] < 0).astype(float)

        if has_real_volume:
            vol_mult_bull = (0.75 + 0.25 * (df["volume_confirms_trend"] > 0).astype(float)).clip(0.75, 1.0)
            vol_mult_bear = (0.75 + 0.25 * (df["volume_confirms_trend"] > 0).astype(float)).clip(0.75, 1.0)
        else:
            vol_mult_bull = pd.Series(1.0, index=df.index)
            vol_mult_bear = pd.Series(1.0, index=df.index)

        df["classic_confluence_bull"] = ((
            0.30 * trend_bull
            + 0.22 * loc_bull
            + 0.18 * pat_bull
            + 0.14 * df["candle_bull_score"]
            + 0.08 * fib_bull
            + 0.08 * df["bull_candle_at_support"]
        ) * vol_mult_bull).clip(0, 1.5)

        df["classic_confluence_bear"] = ((
            0.30 * trend_bear
            + 0.22 * loc_bear
            + 0.18 * pat_bear
            + 0.14 * df["candle_bear_score"]
            + 0.08 * fib_bear
            + 0.08 * df["bear_candle_at_resistance"]
        ) * vol_mult_bear).clip(0, 1.5)

        df["classic_confluence_net"] = df["classic_confluence_bull"] - df["classic_confluence_bear"]
        # بوابة الجودة نسبية (أقوى 10% من إعدادات آخر 200 شمعة) مش رقم
        # مطلق — نفس المنطق مطبّق في المدارس التلاتة عشان تفضل مقارنة
        df["classic_high_quality_bull"] = _adaptive_quality_gate(df["classic_confluence_bull"])
        df["classic_high_quality_bear"] = _adaptive_quality_gate(df["classic_confluence_bear"])
        df["classic_setup_rank_bull"] = df["classic_confluence_bull"].rolling(
            200, min_periods=50).rank(pct=True).fillna(0.5)
        df["classic_setup_rank_bear"] = df["classic_confluence_bear"].rolling(
            200, min_periods=50).rank(pct=True).fillna(0.5)
        return df

    # ══════════════════════════════════════════════════════
    # MAIN PIPELINE
    # ══════════════════════════════════════════════════════
    def create_features(self, df, config, shift=True):
        has_real_volume = bool(df["volume"].astype(float).sum() > 0) if "volume" in df.columns else False

        df = self.add_sessions(df)
        df = self.compute_base_indicators(df)
        df = self.add_volume_features(df)
        df = self.add_swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self.add_price_structure_patterns(df)
        df = self.add_trend_maturity(df)
        df = self.add_pivot_points(df)
        df = self.add_fibonacci(df)
        df = self.add_trendlines_channels(df)
        df = self.add_candlestick_patterns(df)
        df = self.add_gaps(df)
        df = self.add_volume_confirmation(df)
        df = self.add_confluence_score(df, has_real_volume=has_real_volume)
        return self._finalize(df, shift=shift)

    def build(self, df, config):
        """alias موحّد يستخدمه ForexSignalEngine (نفس create_features)."""
        return self.create_features(df, config, shift=True)


class _CADBaseTech:
    """
    الأساس المشترك بين المدارس الثلاث (تكنيكل / ICT / كلاسيك):
      • السكيلر وطريقة تقسيم الأعمدة
      • مؤشرات الأساس (ATR/EMA/جسم الشمعة) اللي كل المدارس محتاجاها
      • السوينج بوينتس المؤكدة (بدون lookahead)
      • دوال بناء الهدف (triple-barrier و ATR filter) — واحدة لكل المدارس
        عشان المقارنة بين المدارس تبقى عادلة: نفس تعريف "الصفقة الرابحة"
        بالظبط، والفرق الوحيد هو الفيتشورز اللي الموديل بيشوفها.
    كل مدرسة بترث الكلاس ده وبتضيف create_features الخاصة بيها بس.
    """

    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted = False

    # ── جلسات التداول (بتوقيت UTC) ──────────────────────────────
    def add_sessions(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        df["is_asia"]    = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"]  = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]      = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"] = ((h >= 12) & (h < 16)).astype(int)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_friday"]  = (df["day_of_week"] == 4).astype(int)
        df["is_monday"]  = (df["day_of_week"] == 0).astype(int)
        return df

    # ── مؤشرات الأساس ───────────────────────────────────────────
    def compute_base_indicators(self, df):
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]

        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                       axis=1).max(axis=1)
        df["true_range"] = tr
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c
        # ترتيب التقلب الحالي مقارنة بآخر 100 شمعة — نظام السوق (هادي/عنيف)
        df["atr_percentile"] = df["atr_pct"].rolling(100, min_periods=20).rank(pct=True)

        df["ema_50"] = c.ewm(span=50, adjust=False).mean()
        df["ema_200"] = c.ewm(span=200, adjust=False).mean()
        df["trend_filter"] = (df["ema_50"] > df["ema_200"]).astype(int)

        df["body_size"] = (c - o).abs()
        df["body_pct"] = df["body_size"] / (h - l + 1e-9)
        df["candle_range"] = (h - l)
        df["range_atr"] = (df["candle_range"] / _safe_atr(df)).clip(0, 50)
        df["upper_wick"] = h - np.maximum(c, o)
        df["lower_wick"] = np.minimum(c, o) - l
        df["upper_wick_pct"] = df["upper_wick"] / (df["candle_range"] + 1e-9)
        df["lower_wick_pct"] = df["lower_wick"] / (df["candle_range"] + 1e-9)
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["is_bull_candle"] = (c > o).astype(int)
        df["returns"] = c.pct_change()
        df["returns_3"] = c.pct_change(3)
        df["returns_5"] = c.pct_change(5)
        return df

    # ── الفوليوم (بيرجع محايد تلقائياً لو المزود بيرجّع أصفار) ──
    def add_volume_features(self, df):
        df = df.copy()
        vol = df["volume"].astype(float)
        vol_ma20 = vol.rolling(20, min_periods=5).mean()
        vol_std50 = vol.rolling(50, min_periods=10).std()
        vol_mean50 = vol.rolling(50, min_periods=10).mean()

        df["relative_volume"] = (vol / (vol_ma20 + 1e-9)).clip(0, 10).fillna(1.0)
        df["volume_zscore"] = (
            (vol - vol_mean50) / (vol_std50.replace(0, np.nan))
        ).fillna(0).clip(-4, 4)
        df["high_relative_volume"] = (df["relative_volume"] >= 1.5).astype(int)
        df["volume_trend"] = (vol_ma20 / (vol.rolling(50, min_periods=10).mean() + 1e-9)).fillna(1.0).clip(0, 5)
        df.attrs["has_real_volume"] = bool(vol.sum() > 0)
        return df

    # ── السوينجات المؤكدة (العلم بيتزاح بمقدار lookback = لحظة التأكيد) ──
    def add_swing_points(self, df, lookback=5):
        df = df.copy()
        h, l = df["high"], df["low"]
        n = len(df)
        is_sw_high = np.zeros(n, dtype=int)
        is_sw_low = np.zeros(n, dtype=int)

        hv, lv = h.values, l.values
        # نفس الشرط الأصلي (قمة/قاع فريدة داخل النافذة) بس متجهيًا على كل
        # النوافذ مرة واحدة بدل حلقة بايثون لكل شمعة. النتيجة متطابقة.
        win = 2 * lookback + 1
        if n >= win:
            swv = np.lib.stride_tricks.sliding_window_view
            wh, wl = swv(hv, win), swv(lv, win)
            ch, cl = hv[lookback:n - lookback], lv[lookback:n - lookback]
            is_sw_high[lookback:n - lookback] = (
                (wh.max(1) == ch) & ((wh == ch[:, None]).sum(1) == 1)).astype(int)
            is_sw_low[lookback:n - lookback] = (
                (wl.min(1) == cl) & ((wl == cl[:, None]).sum(1) == 1)).astype(int)

        confirmed_high = pd.Series(is_sw_high, index=df.index).shift(lookback).fillna(0).astype(int)
        confirmed_low = pd.Series(is_sw_low, index=df.index).shift(lookback).fillna(0).astype(int)
        df["swing_high_flag"] = confirmed_high
        df["swing_low_flag"] = confirmed_low
        df["last_swing_high"] = df["high"].shift(lookback).where(confirmed_high == 1).ffill()
        df["last_swing_low"] = df["low"].shift(lookback).where(confirmed_low == 1).ffill()
        # السوينج اللي قبل الأخير — لازم لمقارنة HH/HL في نظرية داو والدايفرجنس
        df["prev_swing_high"] = df["last_swing_high"].where(
            df["last_swing_high"] != df["last_swing_high"].shift(1)).ffill().shift(1).ffill()
        df["prev_swing_low"] = df["last_swing_low"].where(
            df["last_swing_low"] != df["last_swing_low"].shift(1)).ffill().shift(1).ffill()
        df["dist_to_last_swing_high"] = (df["last_swing_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_last_swing_low"] = (df["close"] - df["last_swing_low"]) / (df["close"] + 1e-9)
        return df

    # ── إنهاء البايبلاين: الإزاحة بشمعة + التنضيف + تحديد الفيتشورز ──
    def _finalize(self, df, shift=True, extra_no_shift=None):
        """
        كل فيتشور مُشتق بيتزاح شمعة واحدة لقدام — يعني قرار الشمعة الحالية
        بيتاخد بمعلومات الشمعة اللي قفلت فعلاً قبلها بس. الأعمدة الزمنية
        (الساعة/اليوم/الجلسة) مش بتتزاح لأنها معروفة سلفاً من غير أي
        معلومة مستقبلية.
        """
        no_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap",
            "is_weekend", "is_friday", "is_monday",
        ] + list(extra_no_shift or [])

        tech_cols = [c for c in df.columns if c not in no_shift]
        if shift:
            for col in tech_cols:
                df[col] = df[col].shift(1)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        warmup = max(50, len(df) // 20)
        df = df.iloc[warmup:].copy()
        df = df.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                         "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    # ── الأهداف (مشتركة بين المدارس — نفس تعريف الربح/الخسارة) ──
    def create_target(self, df, horizon=1, min_atr_mult=None, threshold=None):
        """
        بدل ما نصنّف كل شمعة كـ up/down حتى لو الحركة تافهة (ضجيج)،
        بنفلتر بـ min_atr_mult: أي حركة أصغر من (min_atr_mult × ATR وقت
        الإشارة) بتتشال خالص من عينة التدريب.
        """
        df = df.copy()
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        move = df["future_close"] - df["close"]

        if threshold is not None:
            df["target"] = np.where(df["pct_change"] > threshold, 2,
                            np.where(df["pct_change"] < -threshold, 0, 1))
            df["sample_weight"] = 1.0
            df.dropna(subset=["future_close"], inplace=True)
            df["target"] = df["target"].astype(int)
            return df

        if min_atr_mult and "atr" in df.columns:
            move_thresh = min_atr_mult * df["atr"]
            raw_target = np.where(move > move_thresh, 1,
                          np.where(move < -move_thresh, 0, -1))  # -1 = ضجيج، هيتشال
            df["target"] = raw_target
            n_before = len(df)
            df = df[df["target"] != -1].copy()
            n_after = len(df)
            logging.info(f"فلترة الهدف بـ ATR×{min_atr_mult}: اتشال {n_before - n_after} "
                         f"صف ضجيج من أصل {n_before} ({(n_before-n_after)/max(n_before,1)*100:.1f}%)")
        else:
            df["target"] = (df["future_close"] > df["close"]).astype(int)

        df["sample_weight"] = 1.0
        df.dropna(subset=["future_close"], inplace=True)
        df["target"] = df["target"].astype(int)
        return df

    def create_target_triple_barrier(self, df, horizon, atr_sl_mult, atr_tp_mult):
        """
        Triple-barrier labeling (طريقة López de Prado): السؤال اللي فعلاً
        بيحصل وقت التداول — "لو فتحنا صفقة شراء دلوقتي بنفس TP/SL اللي
        الباك تيستر هيستخدمهم، هل TP هيتحقق قبل SL خلال الأفق ده؟"
          target=1: TP الأول | target=0: SL الأول | يتشال: مفيش حسم.
        """
        df = df.copy()
        c = df["close"].values
        h = df["high"].values
        l = df["low"].values
        atr = df["atr"].values
        n = len(df)
        target = np.full(n, -1, dtype=int)

        # نفس منطق الحلقة المزدوجة الأصلية بالظبط، بس متجهيًا: لكل شمعة i
        # بنبص على نافذة [i+1, i+horizon] مرة واحدة لكل الصفوف بدل حلقة
        # بايثون. الحشو بـ ∓inf بيضمن إن الشمعات بعد نهاية البيانات ما
        # بتحققش أي حاجز. التعادل (TP و SL في نفس الشمعة) بيروح لـ TP —
        # زي الأصل بالظبط لأن فحص الـ TP كان بيسبق فحص الـ SL في الحلقة.
        swv = np.lib.stride_tricks.sliding_window_view
        # الحواجز لازم تتحسب من **سعر التنفيذ الحقيقي** مش من الإغلاق الخام.
        # الباك-تيست بيدخل عند close*(1+spread)*(1+slip)، يعني الحاجزين
        # الاتنين بيتزحزحوا لفوق: الاستوب بيقرب من السعر والهدف بيبعد.
        # لما الليبل بيتحسب من close الخام بيطلع متفائل بشكل منهجي —
        # قياس على الداتا الحقيقية: 15min الليبل بيقول 33.2% نجاح والواقع
        # 10.4%، و1h 41.6% مقابل 29.2%. ده كان بيخلي 53% من الصفقات
        # اللي بتضرب استوب في الباك-تيست متسمّية "ربح" في التدريب.
        _entry_px = c * (1.0 + INSTRUMENT_SPREAD_BPS / 10000.0) * (1.0 + INSTRUMENT_SLIPPAGE)
        tp_lvl = _entry_px + atr_tp_mult * atr
        sl_lvl = _entry_px - atr_sl_mult * atr
        h_ext = np.concatenate([h[1:], np.full(horizon, -np.inf)])
        l_ext = np.concatenate([l[1:], np.full(horizon, np.inf)])
        hit_tp = swv(h_ext, horizon)[:n] >= tp_lvl[:, None]
        hit_sl = swv(l_ext, horizon)[:n] <= sl_lvl[:, None]
        any_tp, any_sl = hit_tp.any(1), hit_sl.any(1)
        first_tp, first_sl = hit_tp.argmax(1), hit_sl.argmax(1)
        # التعادل (الهدف والاستوب في نفس الشمعة) بيروح للاستوب — نفس
        # قاعدة الباك-تيست بالظبط، بدل ما كان بيروح للهدف.
        tp_first = any_tp & (~any_sl | (first_tp < first_sl))
        sl_first = any_sl & ~tp_first
        usable = np.isfinite(atr) & (atr > 0)
        usable[n - 1] = False          # الأصل كان بيقف عند n-1
        target[tp_first & usable] = 1
        target[sl_first & usable] = 0

        df["target"] = target
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        n_before = len(df)

        # Rows where neither barrier was touched. Dropping them threw away
        # 14-42% of every timeframe on the XPT side of this engine (same
        # vectorised logic above, same loss). The vertical barrier keeps
        # them by falling back to the sign of the return at the horizon —
        # the third barrier in López de Prado's method, left out originally.
        undecided = df["target"].values == -1
        n_undecided = int(undecided.sum())

        if RECOVER_UNDECIDED_ROWS and n_undecided:
            fwd = df["pct_change"].values
            resolvable = undecided & np.isfinite(fwd)
            # لازم العائد يغطّي تكلفة الذهاب والعودة، مش مجرد يكون موجب.
            # خروج بالحاجز الزمني بعائد +0.1% والتكلفة 0.30% ده **خسارة**
            # فعلية؛ لو سمّيناه "ربح" الموديل بيتدرب على سؤال غير اللي
            # الباك-تيست بيسأله. القياس على الداتا الحقيقية: 74% من صفوف
            # 15min اللي كانت متسمّية ربح كده عائدها تحت التكلفة أصلاً
            # (1h: 41%، 2h: 29%) — وده بيخلي الموديل يتعلّم إشارات
            # مش قابلة للربح فعلياً.
            _rt_cost = 2.0 * (INSTRUMENT_SPREAD_BPS / 10000.0 + INSTRUMENT_SLIPPAGE)
            df.loc[resolvable, "target"] = (fwd[resolvable] > _rt_cost).astype(int)

            atr_col = df["atr"].values
            denom = np.where(atr_col > 0, atr_col, np.nan) / df["close"].values
            travelled = np.abs(fwd) / (denom * max(atr_tp_mult, 1e-9))
            w = np.ones(len(df), dtype=float)
            w[resolvable] = np.clip(travelled[resolvable], 0.1, 1.0)
            df["sample_weight"] = np.where(np.isfinite(w), w, 0.1)

            still_missing = undecided & ~np.isfinite(fwd)
            df = df[~still_missing].copy()
            logging.info(
                f"Triple-barrier target: {n_undecided} صف مكانش فيه حسم "
                f"({n_undecided / max(n_before, 1) * 100:.1f}%) — اتصنّفوا بالحاجز "
                f"الرأسي بدل ما يتشالوا (متوسط الوزن "
                f"{df.loc[df['sample_weight'] < 1.0, 'sample_weight'].mean():.2f}). "
                f"اتشال {int(still_missing.sum())} صف بس (أفق ناقص في آخر السلسلة)."
            )
        else:
            df["sample_weight"] = 1.0
            df = df[df["target"] != -1].copy()
            logging.info(f"Triple-barrier target: اتشال {n_before - len(df)} صف غامض "
                         f"(مفيش TP ولا SL اتحقق خلال {horizon} شمعة) من أصل {n_before} "
                         f"({(n_before-len(df))/max(n_before,1)*100:.1f}%) — الباقي حسم واضح")
        df["target"] = df["target"].astype(int)
        return df

    # ── السكيلر ──
    def fit_scaler(self, X):
        # لازم نشيل inf قبل الـ fit: لو دخل، الوسيط والمدى الربيعي
        # المحسوبين هيبقوا غلط والتقييس كله يتلوث بعدها.
        if isinstance(X, pd.DataFrame):
            cols = list(X.columns)
            X = _frame_as_missing(X)
            self.feature_columns = cols
        else:
            X = _as_missing(X)
        self.scaler.fit(X)
        _fix_degenerate_scale(self.scaler)   # يمنع انفجار الأعمدة شبه الثابتة
        self.scaler_fitted = True

    def transform(self, X):
        if not self.scaler_fitted:
            raise RuntimeError("الـ scaler لازم يتدرب أولاً (fit_scaler)")
        if isinstance(X, pd.DataFrame):
            X = _frame_as_missing(X[self.feature_columns])
        else:
            X = _as_missing(X)
        # أي قيمة غير منطقية ناتجة عن التقييس نفسه بتتعامل كناقصة
        return _as_missing(self.scaler.transform(X))

    def fit_transform(self, X):
        self.fit_scaler(X)
        return self.transform(X)


class CADTechnicalFE(_CADBaseTech):
    """
    ══════════════════════════════════════════════════════════════
    المدرسة التكنيكية (Technical Indicators School)
    ══════════════════════════════════════════════════════════════
    منهجية قائمة بالكامل على المؤشرات الرياضية المشتقة من السعر والحجم،
    مش على "قراءة" هيكل السوق أو نية المؤسسات. الفلسفة هنا: كل معلومة
    مفيدة موجودة في السعر، والمؤشر بيستخرجها كرقم قابل للقياس والاختبار.

    المجموعات الأربعة:
      1) الاتجاه   — EMA/SMA، ADX/DMI، Ichimoku، Supertrend، PSAR، Aroon،
                      انحدار خطي (ميل + R²)
      2) الزخم     — RSI، Stochastic، StochRSI، MACD، CCI، Williams %R،
                      ROC، Momentum، TSI، Awesome، Ultimate Oscillator
      3) التقلب    — ATR، Bollinger، Keltner، Donchian، TTM Squeeze،
                      تقلب تاريخي، نظام التقلب (percentile)
      4) الحجم     — OBV، MFI، CMF، A/D، Force Index، EOM، VWAP
    زائد: كشف الدايفرجنس (RSI/MACD) + درجة توافق تكنيكي مُجمَّعة.
    """

    # ══════════════════════════════════════════════════════
    # 1) مؤشرات الاتجاه
    # ══════════════════════════════════════════════════════
    def add_trend_indicators(self, df):
        df = df.copy()
        c, h, l = df["close"], df["high"], df["low"]

        # ── المتوسطات المتحركة ──
        for p in (9, 21, 50, 100, 200):
            df[f"ema_{p}"] = c.ewm(span=p, adjust=False).mean()
        for p in (20, 50, 200):
            df[f"sma_{p}"] = c.rolling(p, min_periods=max(2, p // 4)).mean()

        for p in (9, 21, 50, 200):
            df[f"dist_ema_{p}"] = (c - df[f"ema_{p}"]) / (c + 1e-9)
        # ميل المتوسط نفسه (مؤشر على قوة الاتجاه مش بس اتجاهه)
        for p in (21, 50, 200):
            df[f"ema_{p}_slope"] = df[f"ema_{p}"].pct_change(5)

        # ترتيب الشريط (Ribbon): كل ما المتوسطات كانت مرتبة تنازلياً حسب
        # الفترة كل ما الاتجاه كان أنضف. درجة من -1 (هبوط تام) لـ +1 (صعود تام).
        ribbon = (
            (df["ema_9"] > df["ema_21"]).astype(int) +
            (df["ema_21"] > df["ema_50"]).astype(int) +
            (df["ema_50"] > df["ema_100"]).astype(int) +
            (df["ema_100"] > df["ema_200"]).astype(int)
        )
        df["ema_align_score"] = (ribbon / 4.0) * 2 - 1
        df["price_above_ema200"] = (c > df["ema_200"]).astype(int)
        df["golden_cross"] = ((df["sma_50"] > df["sma_200"]) &
                              (df["sma_50"].shift(1) <= df["sma_200"].shift(1))).astype(int)
        df["death_cross"] = ((df["sma_50"] < df["sma_200"]) &
                             (df["sma_50"].shift(1) >= df["sma_200"].shift(1))).astype(int)
        df["ma_regime"] = np.where(df["sma_50"] > df["sma_200"], 1, -1)
        # حالة الاتجاه الموحّدة (1/0/-1) — الفيتشور اللي بيتمرر للفريم الأعلى
        df["trend_state"] = np.where(
            (df["price_above_ema200"] == 1) & (df["ema_align_score"] > 0), 1,
            np.where((df["price_above_ema200"] == 0) & (df["ema_align_score"] < 0), -1, 0))

        # ── ADX / DMI (تنعيم Wilder) ──
        up_move = h.diff()
        down_move = -l.diff()
        plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
                            index=df.index)
        minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
                             index=df.index)
        atr_w = _wilder_rma(df["true_range"], 14)
        df["di_plus"] = (100 * _wilder_rma(plus_dm, 14) / (atr_w + 1e-9)).clip(0, 100)
        df["di_minus"] = (100 * _wilder_rma(minus_dm, 14) / (atr_w + 1e-9)).clip(0, 100)
        dx = 100 * (df["di_plus"] - df["di_minus"]).abs() / (df["di_plus"] + df["di_minus"] + 1e-9)
        df["adx"] = _wilder_rma(dx, 14)
        df["adx_strong"] = (df["adx"] > 25).astype(int)          # اتجاه حقيقي
        df["adx_rising"] = (df["adx"] > df["adx"].shift(3)).astype(int)
        df["di_diff"] = (df["di_plus"] - df["di_minus"]) / 100.0

        # ── Aroon (كام شمعة فاتت من آخر قمة/قاع في النافذة) ──
        win = 25
        df["aroon_up"] = h.rolling(win, min_periods=win).apply(
            lambda x: float(np.argmax(x)) / (win - 1) * 100, raw=True)
        df["aroon_down"] = l.rolling(win, min_periods=win).apply(
            lambda x: float(np.argmin(x)) / (win - 1) * 100, raw=True)
        df["aroon_osc"] = (df["aroon_up"] - df["aroon_down"]) / 100.0

        # ── Ichimoku (بدون Chikou — الشيكو بيقرا المستقبل فمينفعش كفيتشور) ──
        tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
        kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
        df["ichimoku_tenkan_dist"] = (c - tenkan) / (c + 1e-9)
        df["ichimoku_kijun_dist"] = (c - kijun) / (c + 1e-9)
        df["ichimoku_tk_cross"] = np.where(tenkan > kijun, 1, -1)
        # السحابة مُزاحة 26 شمعة لقدام — يعني السحابة الحالية اتحسبت من
        # بيانات قديمة بالفعل، مفيش lookahead في ده.
        senkou_a = ((tenkan + kijun) / 2).shift(26)
        senkou_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
        cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        cloud_bot = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        df["above_cloud"] = (c > cloud_top).astype(int)
        df["below_cloud"] = (c < cloud_bot).astype(int)
        df["cloud_thickness"] = (cloud_top - cloud_bot) / (c + 1e-9)
        df["dist_to_cloud_top"] = (cloud_top - c) / (c + 1e-9)
        df["dist_to_cloud_bot"] = (c - cloud_bot) / (c + 1e-9)
        df["cloud_bullish"] = (senkou_a > senkou_b).astype(int)
        # مقارنة السعر بسعره من 26 شمعة (بديل شرعي لفكرة الشيكو)
        df["price_vs_26_ago"] = (c - c.shift(26)) / (c + 1e-9)

        # ── Supertrend (ATR-based trailing) ──
        st_mult, st_period = 3.0, 10
        atr_st = _wilder_rma(df["true_range"], st_period)
        hl2 = (h + l) / 2
        upper_band = (hl2 + st_mult * atr_st).values
        lower_band = (hl2 - st_mult * atr_st).values
        cv = c.values
        n = len(df)
        st_dir = np.ones(n, dtype=float)
        st_line = np.full(n, np.nan)
        f_upper, f_lower = upper_band.copy(), lower_band.copy()
        for i in range(1, n):
            if np.isnan(upper_band[i]) or np.isnan(lower_band[i]):
                continue
            f_upper[i] = min(upper_band[i], f_upper[i - 1]) if cv[i - 1] <= f_upper[i - 1] else upper_band[i]
            f_lower[i] = max(lower_band[i], f_lower[i - 1]) if cv[i - 1] >= f_lower[i - 1] else lower_band[i]
            if cv[i] > f_upper[i - 1]:
                st_dir[i] = 1
            elif cv[i] < f_lower[i - 1]:
                st_dir[i] = -1
            else:
                st_dir[i] = st_dir[i - 1]
            st_line[i] = f_lower[i] if st_dir[i] == 1 else f_upper[i]
        df["supertrend_dir"] = st_dir
        df["supertrend_dist"] = (cv - st_line) / (cv + 1e-9)
        df["supertrend_flip"] = (pd.Series(st_dir, index=df.index) !=
                                 pd.Series(st_dir, index=df.index).shift(1)).astype(int)

        # ── Parabolic SAR ──
        hv, lv = h.values, l.values
        psar = np.full(n, np.nan)
        if n > 2:
            bull = True
            af, af_max, af_step = 0.02, 0.2, 0.02
            ep = hv[0]
            sar = lv[0]
            for i in range(1, n):
                sar = sar + af * (ep - sar)
                if bull:
                    sar = min(sar, lv[i - 1], lv[max(i - 2, 0)])
                    if lv[i] < sar:
                        bull, sar, ep, af = False, ep, lv[i], af_step
                    elif hv[i] > ep:
                        ep, af = hv[i], min(af + af_step, af_max)
                else:
                    sar = max(sar, hv[i - 1], hv[max(i - 2, 0)])
                    if hv[i] > sar:
                        bull, sar, ep, af = True, ep, hv[i], af_step
                    elif lv[i] < ep:
                        ep, af = lv[i], min(af + af_step, af_max)
                psar[i] = sar
        df["psar_dist"] = (cv - psar) / (cv + 1e-9)
        df["psar_bullish"] = (cv > psar).astype(int)

        # ── انحدار خطي: الميل + جودة الخطية ──
        for w in (20, 50):
            sl = _rolling_slope(c, w)
            df[f"linreg_slope_{w}"] = (sl / (c + 1e-9)) * 100
            df[f"linreg_r2_{w}"] = _rolling_r2(c, w, sl)
        return df

    # ══════════════════════════════════════════════════════
    # 2) مؤشرات الزخم
    # ══════════════════════════════════════════════════════
    def add_momentum_indicators(self, df):
        df = df.copy()
        c, h, l = df["close"], df["high"], df["low"]
        delta = c.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)

        # ── RSI بفترات مختلفة (قصير = حساس، طويل = صافي) ──
        for p in (7, 14, 21):
            rs = _wilder_rma(gain, p) / (_wilder_rma(loss, p) + 1e-9)
            df[f"rsi_{p}"] = 100 - (100 / (1 + rs))
        df["rsi_slope"] = df["rsi_14"].diff(3)
        df["rsi_overbought"] = (df["rsi_14"] > 70).astype(int)
        df["rsi_oversold"] = (df["rsi_14"] < 30).astype(int)
        # المنطقة "الصحية" للاتجاه: 40-60 دعم في الصاعد، مقاومة في الهابط
        df["rsi_bull_zone"] = ((df["rsi_14"] >= 40) & (df["rsi_14"] <= 80)).astype(int)
        df["rsi_bear_zone"] = ((df["rsi_14"] >= 20) & (df["rsi_14"] <= 60)).astype(int)

        # ── StochRSI ──
        rsi = df["rsi_14"]
        rsi_min = rsi.rolling(14, min_periods=5).min()
        rsi_max = rsi.rolling(14, min_periods=5).max()
        df["stoch_rsi"] = ((rsi - rsi_min) / (rsi_max - rsi_min + 1e-9)).clip(0, 1)

        # ── Stochastic (14,3,3) ──
        ll = l.rolling(14, min_periods=5).min()
        hh = h.rolling(14, min_periods=5).max()
        df["stoch_k"] = 100 * (c - ll) / (hh - ll + 1e-9)
        df["stoch_d"] = df["stoch_k"].rolling(3).mean()
        df["stoch_cross_up"] = ((df["stoch_k"] > df["stoch_d"]) &
                                (df["stoch_k"].shift(1) <= df["stoch_d"].shift(1))).astype(int)
        df["stoch_cross_down"] = ((df["stoch_k"] < df["stoch_d"]) &
                                  (df["stoch_k"].shift(1) >= df["stoch_d"].shift(1))).astype(int)
        df["stoch_oversold"] = (df["stoch_k"] < 20).astype(int)
        df["stoch_overbought"] = (df["stoch_k"] > 80).astype(int)

        # ── MACD (12,26,9) ──
        macd_line = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        macd_sig = macd_line.ewm(span=9, adjust=False).mean()
        df["macd"] = macd_line / (c + 1e-9)
        df["macd_signal"] = macd_sig / (c + 1e-9)
        df["macd_hist"] = (macd_line - macd_sig) / (c + 1e-9)
        df["macd_hist_slope"] = df["macd_hist"].diff(2)
        df["macd_cross_up"] = ((macd_line > macd_sig) &
                               (macd_line.shift(1) <= macd_sig.shift(1))).astype(int)
        df["macd_cross_down"] = ((macd_line < macd_sig) &
                                 (macd_line.shift(1) >= macd_sig.shift(1))).astype(int)
        df["macd_above_zero"] = (macd_line > 0).astype(int)

        # ── CCI / Williams %R / ROC / Momentum ──
        tp = (h + l + c) / 3
        sma_tp = tp.rolling(20, min_periods=5).mean()
        mad = (tp - sma_tp).abs().rolling(20, min_periods=5).mean()
        df["cci"] = ((tp - sma_tp) / (0.015 * mad + 1e-9)).clip(-400, 400)
        df["williams_r"] = -100 * (hh - c) / (hh - ll + 1e-9)
        for p in (5, 10, 20):
            df[f"roc_{p}"] = c.pct_change(p) * 100
        df["momentum_10"] = ((c - c.shift(10)) / _safe_atr(df)).clip(-50, 50)

        # ── TSI (True Strength Index) ──
        m = c.diff()
        ema1 = m.ewm(span=25, adjust=False).mean().ewm(span=13, adjust=False).mean()
        ema2 = m.abs().ewm(span=25, adjust=False).mean().ewm(span=13, adjust=False).mean()
        df["tsi"] = 100 * ema1 / (ema2 + 1e-9)

        # ── Awesome Oscillator ──
        median_price = (h + l) / 2
        ao = median_price.rolling(5).mean() - median_price.rolling(34).mean()
        df["awesome_osc"] = (ao / _safe_atr(df)).clip(-50, 50)
        df["ao_cross_zero_up"] = ((ao > 0) & (ao.shift(1) <= 0)).astype(int)
        df["ao_cross_zero_down"] = ((ao < 0) & (ao.shift(1) >= 0)).astype(int)

        # ── Ultimate Oscillator (7/14/28) ──
        prev_c = c.shift(1)
        bp = c - pd.concat([l, prev_c], axis=1).min(axis=1)
        tr_uo = pd.concat([h, prev_c], axis=1).max(axis=1) - pd.concat([l, prev_c], axis=1).min(axis=1)
        avg7 = bp.rolling(7).sum() / (tr_uo.rolling(7).sum() + 1e-9)
        avg14 = bp.rolling(14).sum() / (tr_uo.rolling(14).sum() + 1e-9)
        avg28 = bp.rolling(28).sum() / (tr_uo.rolling(28).sum() + 1e-9)
        df["ultimate_osc"] = 100 * (4 * avg7 + 2 * avg14 + avg28) / 7
        return df

    # ══════════════════════════════════════════════════════
    # 3) مؤشرات التقلب
    # ══════════════════════════════════════════════════════
    def add_volatility_indicators(self, df):
        df = df.copy()
        c, h, l = df["close"], df["high"], df["low"]

        # ── Bollinger Bands (20, 2) ──
        mid = c.rolling(20, min_periods=5).mean()
        std = c.rolling(20, min_periods=5).std()
        bb_up, bb_dn = mid + 2 * std, mid - 2 * std
        df["bb_width"] = (bb_up - bb_dn) / (mid + 1e-9)
        df["bb_percent_b"] = ((c - bb_dn) / (bb_up - bb_dn + 1e-9)).clip(-0.5, 1.5)
        df["dist_to_bb_upper"] = (bb_up - c) / (c + 1e-9)
        df["dist_to_bb_lower"] = (c - bb_dn) / (c + 1e-9)
        # الانضغاط: عرض الباند حالياً من أضيق 20% في آخر 100 شمعة =
        # تجميع قبل حركة قوية (مش إشارة اتجاه، إشارة "استعد").
        bb_rank = df["bb_width"].rolling(100, min_periods=20).rank(pct=True)
        df["bb_squeeze"] = (bb_rank < 0.2).astype(int)
        df["bb_expansion"] = (bb_rank > 0.8).astype(int)
        df["bb_breakout_up"] = ((c > bb_up) & (c.shift(1) <= bb_up.shift(1))).astype(int)
        df["bb_breakout_down"] = ((c < bb_dn) & (c.shift(1) >= bb_dn.shift(1))).astype(int)

        # ── Keltner Channels + TTM Squeeze ──
        kc_mid = c.ewm(span=20, adjust=False).mean()
        kc_atr = _wilder_rma(df["true_range"], 10)
        kc_up, kc_dn = kc_mid + 2 * kc_atr, kc_mid - 2 * kc_atr
        df["kc_position"] = ((c - kc_dn) / (kc_up - kc_dn + 1e-9)).clip(-0.5, 1.5)
        # TTM Squeeze الكلاسيكي: بولنجر جوه كيلتنر = ضغط شديد
        df["ttm_squeeze"] = ((bb_up < kc_up) & (bb_dn > kc_dn)).astype(int)
        df["ttm_squeeze_release"] = ((df["ttm_squeeze"] == 0) &
                                     (df["ttm_squeeze"].shift(1) == 1)).astype(int)

        # ── Donchian Channels ──
        for w in (20, 55):
            dc_hi = h.rolling(w, min_periods=5).max()
            dc_lo = l.rolling(w, min_periods=5).min()
            df[f"donchian_pos_{w}"] = ((c - dc_lo) / (dc_hi - dc_lo + 1e-9)).clip(0, 1)
            df[f"donchian_width_{w}"] = (dc_hi - dc_lo) / (c + 1e-9)
            df[f"donchian_break_up_{w}"] = (h >= dc_hi.shift(1)).astype(int)
            df[f"donchian_break_dn_{w}"] = (l <= dc_lo.shift(1)).astype(int)

        # ── تقلب تاريخي + نسبة تقلب قصير/طويل (تسارع التقلب) ──
        ret = df["returns"]
        df["hist_vol_20"] = ret.rolling(20, min_periods=5).std() * np.sqrt(252)
        df["hist_vol_60"] = ret.rolling(60, min_periods=15).std() * np.sqrt(252)
        df["vol_ratio"] = df["hist_vol_20"] / (df["hist_vol_60"] + 1e-9)
        df["atr_expanding"] = (df["atr"] > df["atr"].rolling(20, min_periods=5).mean()).astype(int)
        # Chaikin Volatility: تغير مدى الشمعة على 10 شمعات
        hl_ema = (h - l).ewm(span=10, adjust=False).mean()
        df["chaikin_volatility"] = hl_ema.pct_change(10).clip(-50, 50)
        return df

    # ══════════════════════════════════════════════════════
    # 4) مؤشرات الحجم (بترجع محايدة لو المزود بيرجّع أصفار)
    # ══════════════════════════════════════════════════════
    def add_volume_indicators(self, df):
        df = df.copy()
        c, h, l = df["close"], df["high"], df["low"]
        vol = df["volume"].astype(float)
        has_vol = bool(vol.sum() > 0)
        df.attrs["has_real_volume"] = has_vol

        if not has_vol:
            # مفيش فوليوم حقيقي — كل المؤشرات دي محايدة بدل ما تكون
            # أصفار مضللة الموديل ممكن يتعلق بيها كإشارة وهمية.
            for col in ("obv_slope", "mfi", "cmf", "ad_line_slope", "force_index",
                        "eom", "vwap_dist", "volume_price_confirm"):
                df[col] = 0.0
            df["mfi"] = 50.0
            return df

        # OBV
        obv = (np.sign(c.diff()).fillna(0) * vol).cumsum()
        df["obv_slope"] = obv.pct_change(10).replace([np.inf, -np.inf], 0).clip(-5, 5)

        # Money Flow Index
        tp = (h + l + c) / 3
        mf = tp * vol
        pos_mf = mf.where(tp > tp.shift(1), 0).rolling(14, min_periods=5).sum()
        neg_mf = mf.where(tp < tp.shift(1), 0).rolling(14, min_periods=5).sum()
        df["mfi"] = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-9)))

        # Chaikin Money Flow + A/D
        mfm = ((c - l) - (h - c)) / (h - l + 1e-9)
        mfv = mfm * vol
        df["cmf"] = mfv.rolling(20, min_periods=5).sum() / (vol.rolling(20, min_periods=5).sum() + 1e-9)
        ad_line = mfv.cumsum()
        df["ad_line_slope"] = ad_line.pct_change(10).replace([np.inf, -np.inf], 0).clip(-5, 5)

        # Force Index / Ease of Movement
        fi = c.diff() * vol
        df["force_index"] = (fi.ewm(span=13, adjust=False).mean() /
                             (vol.rolling(20, min_periods=5).mean() * c + 1e-9)
                             ).clip(-50, 50)
        dist_moved = ((h + l) / 2) - ((h.shift(1) + l.shift(1)) / 2)
        box_ratio = (vol / 1e6) / ((h - l) + 1e-9)
        df["eom"] = ((dist_moved / (box_ratio + 1e-9)).rolling(14, min_periods=5).mean()
                     / (c + 1e-9)).clip(-50, 50)

        # VWAP يومي (يعاد ضبطه كل يوم — زي ما بيستخدمه المتداول فعلاً)
        day = df["datetime"].dt.date
        cum_pv = (tp * vol).groupby(day).cumsum()
        cum_v = vol.groupby(day).cumsum()
        vwap = cum_pv / (cum_v + 1e-9)
        df["vwap_dist"] = (c - vwap) / (c + 1e-9)

        # هل الحجم بيأكد حركة السعر؟ (حركة قوية بحجم عالي = اقتناع حقيقي)
        df["volume_price_confirm"] = (
            np.sign(df["returns"].fillna(0)) * df["relative_volume"].clip(0, 3)
        )
        return df

    # ══════════════════════════════════════════════════════
    # 5) الدايفرجنس (السعر بيعمل قمة أعلى والمؤشر لأ = ضعف حقيقي)
    # ══════════════════════════════════════════════════════
    def add_divergences(self, df):
        """
        بنقارن آخر قمتين/قاعين *مؤكدين* (السوينجات المُزاحة أصلاً بمقدار
        lookback) مع قيمة المؤشر عند نفس النقط. مفيش lookahead لأن كل
        سوينج بيدخل الحساب بعد ما يتأكد فعلياً بس.
        """
        df = df.copy()
        n = len(df)
        hv, lv = df["high"].values, df["low"].values
        sw_h = df["swing_high_flag"].values
        sw_l = df["swing_low_flag"].values

        out = {}
        for name, ind_col in (("rsi", "rsi_14"), ("macd", "macd_hist")):
            ind = df[ind_col].values
            bear_div = np.zeros(n)
            bull_div = np.zeros(n)
            last_h_price = last_h_ind = None
            last_l_price = last_l_ind = None
            cur_bear = cur_bull = 0.0
            for i in range(n):
                if sw_h[i] == 1:
                    p, v = hv[i], ind[i]
                    if last_h_price is not None and not np.isnan(v) and not np.isnan(last_h_ind):
                        # قمة سعرية أعلى + قمة مؤشر أقل = دايفرجنس هابط
                        cur_bear = 1.0 if (p > last_h_price and v < last_h_ind) else 0.0
                    last_h_price, last_h_ind = p, v
                if sw_l[i] == 1:
                    p, v = lv[i], ind[i]
                    if last_l_price is not None and not np.isnan(v) and not np.isnan(last_l_ind):
                        # قاع سعري أقل + قاع مؤشر أعلى = دايفرجنس صاعد
                        cur_bull = 1.0 if (p < last_l_price and v > last_l_ind) else 0.0
                    last_l_price, last_l_ind = p, v
                bear_div[i] = cur_bear
                bull_div[i] = cur_bull
            out[f"{name}_bear_divergence"] = bear_div
            out[f"{name}_bull_divergence"] = bull_div

        for k, v in out.items():
            df[k] = v
        df["any_bull_divergence"] = ((df["rsi_bull_divergence"] + df["macd_bull_divergence"]) > 0).astype(int)
        df["any_bear_divergence"] = ((df["rsi_bear_divergence"] + df["macd_bear_divergence"]) > 0).astype(int)
        # دايفرجنس مؤكد بمؤشرين = أقوى بكتير من مؤشر واحد
        df["double_bull_divergence"] = ((df["rsi_bull_divergence"] + df["macd_bull_divergence"]) == 2).astype(int)
        df["double_bear_divergence"] = ((df["rsi_bear_divergence"] + df["macd_bear_divergence"]) == 2).astype(int)
        return df

    # ══════════════════════════════════════════════════════
    # 6) درجة التوافق التكنيكي المُجمَّعة
    # ══════════════════════════════════════════════════════
    def add_confluence_score(self, df, has_real_volume=False):
        """
        بدل ما الموديل يوازن بين 100+ مؤشر بنفسه من الصفر، بنديله مقياس
        واحد مركّب بيقول "قد إيه المؤشرات متفقة دلوقتي على اتجاه واحد".
        الأوزان مبنية على المنطق التكنيكي المعروف: الاتجاه أهم من الزخم،
        والزخم أهم من التقلب، والحجم تأكيد مش قرار.
        """
        df = df.copy()

        # ── مكوّن الاتجاه (الأثقل) ──
        trend_bull = (
            0.30 * ((df["ema_align_score"] + 1) / 2)
            + 0.20 * df["price_above_ema200"]
            + 0.20 * ((df["supertrend_dir"] > 0).astype(int))
            + 0.15 * df["above_cloud"]
            + 0.15 * ((df["di_diff"] > 0).astype(int) * df["adx_strong"])
        ).clip(0, 1)
        trend_bear = (
            0.30 * ((1 - df["ema_align_score"]) / 2)
            + 0.20 * (1 - df["price_above_ema200"])
            + 0.20 * ((df["supertrend_dir"] < 0).astype(int))
            + 0.15 * df["below_cloud"]
            + 0.15 * ((df["di_diff"] < 0).astype(int) * df["adx_strong"])
        ).clip(0, 1)

        # ── مكوّن الزخم ──
        mom_bull = (
            0.30 * df["rsi_bull_zone"] * (df["rsi_slope"] > 0).astype(int)
            + 0.25 * ((df["macd_hist"] > 0) & (df["macd_hist_slope"] > 0)).astype(int)
            + 0.20 * (df["stoch_cross_up"] | (df["stoch_k"] > df["stoch_d"])).astype(int)
            + 0.15 * (df["cci"] > 0).astype(int)
            + 0.10 * (df["awesome_osc"] > 0).astype(int)
        ).clip(0, 1)
        mom_bear = (
            0.30 * df["rsi_bear_zone"] * (df["rsi_slope"] < 0).astype(int)
            + 0.25 * ((df["macd_hist"] < 0) & (df["macd_hist_slope"] < 0)).astype(int)
            + 0.20 * (df["stoch_cross_down"] | (df["stoch_k"] < df["stoch_d"])).astype(int)
            + 0.15 * (df["cci"] < 0).astype(int)
            + 0.10 * (df["awesome_osc"] < 0).astype(int)
        ).clip(0, 1)

        # ── مكوّن التقلب: الانضغاط بيقوّي أي إشارة (حركة جاية)، والتشبع
        #     في طرف الباند بيضعّف الاستمرار ──
        vol_boost = (0.5 + 0.5 * (df["ttm_squeeze"] | df["bb_squeeze"]).astype(int))
        stretch_bull = (1 - (df["bb_percent_b"].clip(0, 1)))   # قريب من الحد الأدنى = مساحة للصعود
        stretch_bear = df["bb_percent_b"].clip(0, 1)

        # ── مكوّن الحجم (تأكيد ناعم مش بوابة) ──
        if has_real_volume:
            vol_conf_bull = (0.7 + 0.3 * (
                (df["cmf"] > 0).astype(int) * 0.5 + (df["mfi"] > 50).astype(int) * 0.5
            )).clip(0.7, 1.0)
            vol_conf_bear = (0.7 + 0.3 * (
                (df["cmf"] < 0).astype(int) * 0.5 + (df["mfi"] < 50).astype(int) * 0.5
            )).clip(0.7, 1.0)
        else:
            vol_conf_bull = pd.Series(1.0, index=df.index)
            vol_conf_bear = pd.Series(1.0, index=df.index)

        df["tech_trend_component_bull"] = trend_bull
        df["tech_trend_component_bear"] = trend_bear
        df["tech_momentum_component_bull"] = mom_bull
        df["tech_momentum_component_bear"] = mom_bear

        df["tech_confluence_bull"] = (
            (0.45 * trend_bull + 0.30 * mom_bull + 0.10 * stretch_bull
             + 0.15 * df["any_bull_divergence"])
            * vol_boost * vol_conf_bull
        ).clip(0, 1.5)
        df["tech_confluence_bear"] = (
            (0.45 * trend_bear + 0.30 * mom_bear + 0.10 * stretch_bear
             + 0.15 * df["any_bear_divergence"])
            * vol_boost * vol_conf_bear
        ).clip(0, 1.5)
        df["tech_confluence_net"] = df["tech_confluence_bull"] - df["tech_confluence_bear"]
        # بوابة الجودة نسبية (أقوى 10% من إعدادات آخر 200 شمعة) مش رقم
        # مطلق — نفس المنطق مطبّق في المدارس التلاتة عشان تفضل مقارنة
        df["tech_high_quality_bull"] = _adaptive_quality_gate(df["tech_confluence_bull"])
        df["tech_high_quality_bear"] = _adaptive_quality_gate(df["tech_confluence_bear"])
        df["tech_setup_rank_bull"] = df["tech_confluence_bull"].rolling(
            200, min_periods=50).rank(pct=True).fillna(0.5)
        df["tech_setup_rank_bear"] = df["tech_confluence_bear"].rolling(
            200, min_periods=50).rank(pct=True).fillna(0.5)

        # نظام السوق: اتجاه واضح (ADX عالي) ولا نطاق عرضي؟ — نفس الإشارة
        # بيبقى معناها مختلف تماماً في كل نظام.
        df["regime_trending"] = (df["adx"] > 25).astype(int)
        df["regime_ranging"] = (df["adx"] < 20).astype(int)
        return df

    # ══════════════════════════════════════════════════════
    # MAIN PIPELINE
    # ══════════════════════════════════════════════════════
    # ── Indicator Consensus/Breadth — standard technical-analysis concept:
    # instead of the model inferring "how many indicators agree" from the
    # individual columns itself, count it explicitly. Reuses the same
    # directional votes add_confluence_score already reads, so this is a
    # summary the model can use directly rather than a duplicate signal. ──
    def add_indicator_consensus(self, df):
        df = df.copy()
        bull_votes = [
            (df["ema_align_score"] > 0).astype(int),
            df["price_above_ema200"].astype(int),
            (df["supertrend_dir"] > 0).astype(int),
            df["above_cloud"].astype(int),
            ((df["di_diff"] > 0) & (df["adx_strong"] == 1)).astype(int),
            df["rsi_bull_zone"].astype(int),
            (df["macd_hist"] > 0).astype(int),
            (df["stoch_k"] > df["stoch_d"]).astype(int),
            (df["cci"] > 0).astype(int),
            (df["awesome_osc"] > 0).astype(int),
        ]
        bear_votes = [
            (df["ema_align_score"] < 0).astype(int),
            (1 - df["price_above_ema200"]).astype(int),
            (df["supertrend_dir"] < 0).astype(int),
            df["below_cloud"].astype(int),
            ((df["di_diff"] < 0) & (df["adx_strong"] == 1)).astype(int),
            df["rsi_bear_zone"].astype(int),
            (df["macd_hist"] < 0).astype(int),
            (df["stoch_k"] < df["stoch_d"]).astype(int),
            (df["cci"] < 0).astype(int),
            (df["awesome_osc"] < 0).astype(int),
        ]
        n_votes = len(bull_votes)
        bull_count = sum(bull_votes)
        bear_count = sum(bear_votes)
        df["indicator_consensus_bull_count"] = bull_count
        df["indicator_consensus_bear_count"] = bear_count
        df["indicator_consensus_bull_pct"] = bull_count / n_votes
        df["indicator_consensus_bear_pct"] = bear_count / n_votes
        df["indicator_consensus_net"] = (bull_count - bear_count) / n_votes
        return df

    def create_features(self, df, config, shift=True):
        has_real_volume = bool(df["volume"].astype(float).sum() > 0) if "volume" in df.columns else False

        df = self.add_sessions(df)
        df = self.compute_base_indicators(df)
        df = self.add_volume_features(df)
        df = self.add_swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self.add_trend_indicators(df)
        df = self.add_momentum_indicators(df)
        df = self.add_volatility_indicators(df)
        df = self.add_volume_indicators(df)
        df = self.add_divergences(df)
        df = self.add_indicator_consensus(df)
        df = self.add_confluence_score(df, has_real_volume=has_real_volume)
        return self._finalize(df, shift=shift)

    def build(self, df, config):
        """alias موحّد يستخدمه ForexSignalEngine (نفس create_features)."""
        return self.create_features(df, config, shift=True)


class CADSMCFE:
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted = False

    # ── 1) Time / Sessions / Kill Zones (بتوقيت UTC — الفريمات
    #        كلها جايه من مصدر واحد فالتوقيت النسبي متسق) ──────
    def add_sessions_and_killzones(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        df["is_asia"]   = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"] = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]     = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]= ((h >= 12) & (h < 16)).astype(int)

        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = ((h == 14)).astype(int)   # 10-11 NY ≈ 14 UTC
        df["kz_silver_bullet_pm"] = ((h == 19)).astype(int)   # 2-3 NY PM ≈ 19 UTC
        df["is_friday"] = (df["day_of_week"] == 4).astype(int)

        # Asian session range (لسبب Judas Swing عند لندن) — لكل يوم
        df["date_only"] = dt.dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan
        df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"] = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(
            lambda s: s.ffill().bfill()
        )
        df["asia_low"] = df.groupby("date_only")["asia_low"].transform(
            lambda s: s.ffill().bfill()
        )
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df

    # ── 2) Base indicators لازمة للـ confluence (ATR أساسي لكل حاجة) ──
    def compute_base_indicators(self, df):
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]

        tr = pd.concat([
            h - l, (h - c.shift()).abs(), (l - c.shift()).abs()
        ], axis=1).max(axis=1)
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c

        df["ema_50"] = c.ewm(span=50).mean()
        df["ema_200"] = c.ewm(span=200).mean()
        df["trend_filter"] = (df["ema_50"] > df["ema_200"]).astype(int)

        df["body_size"] = (c - o).abs()
        df["candle_range"] = (h - l)
        df["upper_wick"] = h - c.where(c >= o, o)
        df["lower_wick"] = c.where(c <= o, o) - l
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["returns"] = c.pct_change()
        return df

    # ── 2ب) Volume Features ──────────────────────────────────────
    # الفوركس/المعادن سبوت غالباً حجمها صفر أو tick volume مش حقيقي —
    # USD/CAD زيه زي XPD/USD في الاحتمال ده، فالتوقع إن الفيتشورز دي
    # هتطلع كلها صفر/محايدة تلقائياً من غير ما تكسر حاجة، لكن من غير
    # قيمة إضافية حقيقية. الكود اتسايب زي ما هو (بيتفعّل تلقائياً لو
    # مزود البيانات فعلاً رجّع فوليوم حقيقي — الفحص has_real_volume
    # تحت هو اللي بيقرر ده وقت التشغيل، مفيش افتراض ثابت هنا).
    def add_volume_features(self, df):
        df = df.copy()
        vol = df["volume"].astype(float)
        vol_ma20 = vol.rolling(20, min_periods=5).mean()
        vol_std50 = vol.rolling(50, min_periods=10).std()
        vol_mean50 = vol.rolling(50, min_periods=10).mean()

        df["relative_volume"] = (vol / (vol_ma20 + 1e-9)).clip(0, 10).fillna(1.0)
        df["volume_zscore"] = (
            (vol - vol_mean50) / (vol_std50.replace(0, np.nan))
        ).fillna(0).clip(-4, 4)
        # علم بسيط: هل فيه بيانات فوليوم حقيقية أصلاً؟ (مش كل الصفوف
        # صفر) — بنستخدمه لاحقاً كـ multiplier آمن في الـ confluence
        # score بدل ما نفترض دايماً إن فيه فوليوم حقيقي.
        df.attrs["has_real_volume"] = bool(vol.sum() > 0)
        df["high_relative_volume"] = (df["relative_volume"] >= 1.5).astype(int)
        return df

    # ── 3) Swing Points (fractals) — نقاط تأكدت فعلاً (لا lookahead) ──
    def add_swing_points(self, df, lookback=5):
        df = df.copy()
        h, l = df["high"], df["low"]
        n = len(df)
        is_sw_high = np.zeros(n, dtype=int)
        is_sw_low  = np.zeros(n, dtype=int)

        for i in range(lookback, n - lookback):
            window_h = h.iloc[i - lookback:i + lookback + 1]
            window_l = l.iloc[i - lookback:i + lookback + 1]
            if h.iloc[i] == window_h.max() and (window_h == h.iloc[i]).sum() == 1:
                is_sw_high[i] = 1
            if l.iloc[i] == window_l.min() and (window_l == l.iloc[i]).sum() == 1:
                is_sw_low[i] = 1

        # التأكيد بيحصل فعلياً بعد `lookback` شمعة إضافية (لازم نشوف يمين
        # النقطة عشان نتأكد إنها قمة/قاع) — نزيح العلم لقدام بمقدار lookback
        # عشان الفيتشور يبقى معروف "وقت" التأكيد الحقيقي، مش وقت حدوثه.
        confirmed_high = pd.Series(is_sw_high, index=df.index).shift(lookback).fillna(0).astype(int)
        confirmed_low  = pd.Series(is_sw_low,  index=df.index).shift(lookback).fillna(0).astype(int)

        df["swing_high_flag"] = confirmed_high
        df["swing_low_flag"] = confirmed_low
        # قيمة آخر سوينج مؤكد (ffill) — يمثل آخر قمة/قاع "معروفة" في وقتها
        df["last_swing_high"] = df["high"].where(confirmed_high == 1).ffill()
        df["last_swing_low"]  = df["low"].where(confirmed_low == 1).ffill()
        return df

    # ── 4) Market Structure: BOS / CHoCH على أساس السوينجات المؤكدة ──
    def add_market_structure_ict(self, df):
        df = df.copy()
        c = df["close"]
        prev_sw_high = df["last_swing_high"].shift(1)
        prev_sw_low  = df["last_swing_low"].shift(1)

        df["bos_up"]   = (c > prev_sw_high).astype(int)
        df["bos_down"] = (c < prev_sw_low).astype(int)

        # تتبع الاتجاه الحالي: 1 صاعد / -1 هابط / 0 غير محدد
        structure = np.zeros(len(df), dtype=int)
        cur = 0
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        for i in range(len(df)):
            if bos_up[i] == 1:
                cur = 1
            elif bos_down[i] == 1:
                cur = -1
            structure[i] = cur
        df["market_structure_trend"] = structure

        # CHoCH = كسر عكس اتجاه الترند الحالي (تغيير الشخصية)
        prev_trend = pd.Series(structure, index=df.index).shift(1).fillna(0)
        df["choch_bullish"] = ((df["bos_up"] == 1) & (prev_trend == -1)).astype(int)
        df["choch_bearish"] = ((df["bos_down"] == 1) & (prev_trend == 1)).astype(int)

        df["dist_to_last_swing_high"] = (df["last_swing_high"] - c) / (c + 1e-9)
        df["dist_to_last_swing_low"]  = (c - df["last_swing_low"]) / (c + 1e-9)
        return df

    # ── 5) Fair Value Gaps (3-candle imbalance) ──
    def add_fair_value_gaps(self, df):
        df = df.copy()
        h, l, c, o = df["high"].values, df["low"].values, df["close"].values, df["open"].values
        atr = df["atr"].values
        n = len(df)
        fvg_bull = np.zeros(n); fvg_bear = np.zeros(n)
        fvg_bull_top = np.full(n, np.nan); fvg_bull_bot = np.full(n, np.nan)
        fvg_bear_top = np.full(n, np.nan); fvg_bear_bot = np.full(n, np.nan)
        fvg_bull_quality_at_formation = np.full(n, np.nan)
        fvg_bear_quality_at_formation = np.full(n, np.nan)

        for i in range(2, n):
            a = atr[i] if not np.isnan(atr[i]) and atr[i] > 0 else np.nan
            if l[i] > h[i - 2]:                      # Bullish FVG
                fvg_bull[i] = 1
                fvg_bull_top[i] = l[i]
                fvg_bull_bot[i] = h[i - 2]
                if not np.isnan(a):
                    gap_size_atr = (l[i] - h[i - 2]) / a
                    # الشمعة اللي كوّنت الفجوة (i-1 عادة) كانت إزاحة حقيقية
                    # (جسم كبير) ولا حركة عادية؟ فجوة من إزاحة أقوى بكتير.
                    origin_body = abs(c[i - 1] - o[i - 1])
                    is_disp_origin = 1.0 if origin_body > 1.5 * a else 0.5
                    fvg_bull_quality_at_formation[i] = min(gap_size_atr, 2.0) / 2.0 * is_disp_origin
            if h[i] < l[i - 2]:                       # Bearish FVG
                fvg_bear[i] = 1
                fvg_bear_top[i] = l[i - 2]
                fvg_bear_bot[i] = h[i]
                if not np.isnan(a):
                    gap_size_atr = (l[i - 2] - h[i]) / a
                    origin_body = abs(c[i - 1] - o[i - 1])
                    is_disp_origin = 1.0 if origin_body > 1.5 * a else 0.5
                    fvg_bear_quality_at_formation[i] = min(gap_size_atr, 2.0) / 2.0 * is_disp_origin

        df["fvg_bullish"] = fvg_bull.astype(int)
        df["fvg_bearish"] = fvg_bear.astype(int)

        # آخر FVG معروف (ffill) + نسبة امتلائه بالسعر الحالي
        last_bull_top = pd.Series(fvg_bull_top, index=df.index).ffill()
        last_bull_bot = pd.Series(fvg_bull_bot, index=df.index).ffill()
        last_bear_top = pd.Series(fvg_bear_top, index=df.index).ffill()
        last_bear_bot = pd.Series(fvg_bear_bot, index=df.index).ffill()
        last_bull_quality = pd.Series(fvg_bull_quality_at_formation, index=df.index).ffill().fillna(0)
        last_bear_quality = pd.Series(fvg_bear_quality_at_formation, index=df.index).ffill().fillna(0)

        c_s = df["close"]
        bull_range = (last_bull_top - last_bull_bot).replace(0, np.nan)
        bear_range = (last_bear_top - last_bear_bot).replace(0, np.nan)
        df["dist_to_bull_fvg"] = (c_s - last_bull_bot) / (c_s + 1e-9)
        df["dist_to_bear_fvg"] = (last_bear_top - c_s) / (c_s + 1e-9)
        df["bull_fvg_fill_pct"] = ((last_bull_top - c_s) / bull_range).clip(0, 1).fillna(0)
        df["bear_fvg_fill_pct"] = ((c_s - last_bear_bot) / bear_range).clip(0, 1).fillna(0)

        # FVG Quality Score: يدمج حجم الفجوة نسبة لـ ATR (فجوة كبيرة =
        # اختلال أوضح)، حداثة الامتلاء (فجوة اتلمت 90% ضعيفة)، ومصدر
        # الفجوة (اتكونت من شمعة إزاحة قوية ولا حركة عادية).
        df["fvg_bull_quality"] = (last_bull_quality * (1 - df["bull_fvg_fill_pct"])).clip(0, 1)
        df["fvg_bear_quality"] = (last_bear_quality * (1 - df["bear_fvg_fill_pct"])).clip(0, 1)
        return df

    # ── 6) Order Blocks (آخر شمعة معاكسة قبل حركة إزاحة تكسر الهيكل) ──
    def add_order_blocks(self, df, disp_mult=1.5, max_lookback=6):

        df = df.copy()
        o, c, h, l = df["open"].values, df["close"].values, df["high"].values, df["low"].values
        atr = df["atr"].values
        bos_up = df["bos_up"].values
        bos_down = df["bos_down"].values
        n = len(df)

        bull_ob_top = np.full(n, np.nan); bull_ob_bot = np.full(n, np.nan)
        bear_ob_top = np.full(n, np.nan); bear_ob_bot = np.full(n, np.nan)
        bull_ob_strength = np.full(n, np.nan); bear_ob_strength = np.full(n, np.nan)
        bull_mitigated = np.zeros(n, dtype=int); bear_mitigated = np.zeros(n, dtype=int)
        bull_breaker = np.zeros(n, dtype=int); bear_breaker = np.zeros(n, dtype=int)
        bull_ob_age = np.full(n, np.nan); bear_ob_age = np.full(n, np.nan)
        bull_breaker_strength = np.full(n, np.nan); bear_breaker_strength = np.full(n, np.nan)

        cur_bull_top = cur_bull_bot = np.nan
        cur_bear_top = cur_bear_bot = np.nan
        cur_bull_mitigated = cur_bear_mitigated = False
        cur_bull_broken = cur_bear_broken = False
        cur_bull_formed_at = cur_bear_formed_at = None
        cur_bull_breaker_strength = cur_bear_breaker_strength = np.nan

        for i in range(1, n):
            body = abs(c[i] - o[i])
            is_displacement = (not np.isnan(atr[i])) and atr[i] > 0 and body > disp_mult * atr[i]

            # Bullish OB: امسح لورا لحد آخر شمعة هابطة حقيقية قبل الإزاحة
            if bos_up[i] == 1 and is_displacement and c[i] > o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] < o[j]:  # أول شمعة هابطة نلاقيها بالرجوع للخلف
                        cur_bull_top, cur_bull_bot = h[j], l[j]
                        cur_bull_mitigated, cur_bull_broken = False, False
                        cur_bull_formed_at = i
                        cur_bull_breaker_strength = np.nan
                        break
                    if c[j] > o[j] and back > 1:
                        # سلسلة شموع صاعدة متتالية — نوقف الدوران، مفيش OB واضح
                        break

            # Bearish OB: نفس المنطق بس معكوس
            if bos_down[i] == 1 and is_displacement and c[i] < o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] > o[j]:
                        cur_bear_top, cur_bear_bot = h[j], l[j]
                        cur_bear_mitigated, cur_bear_broken = False, False
                        cur_bear_formed_at = i
                        cur_bear_breaker_strength = np.nan
                        break
                    if c[j] < o[j] and back > 1:
                        break

            # تتبع الـ mitigation: هل السعر الحالي رجع لمنطقة الـ OB بعد تكوينه؟
            if not np.isnan(cur_bull_bot) and l[i] <= cur_bull_top and not cur_bull_mitigated:
                cur_bull_mitigated = True
            if not np.isnan(cur_bear_top) and h[i] >= cur_bear_bot and not cur_bear_mitigated:
                cur_bear_mitigated = True

            # Breaker: اتـ mitigated وبعدين السعر قفل بره المنطقة بالكامل (اتكسر فعلاً)
            # القوة = مسافة الإغلاق وراء حدود الـ OB نسبة لـ ATR — كسر
            # بمسافة كبيرة (زخم قوي) أقوى بكتير من كسر بالكاد عدّى الحد.
            if cur_bull_mitigated and not np.isnan(cur_bull_bot) and c[i] < cur_bull_bot:
                cur_bull_broken = True
                if not np.isnan(atr[i]) and atr[i] > 0:
                    cur_bull_breaker_strength = min((cur_bull_bot - c[i]) / atr[i], 3.0) / 3.0
            if cur_bear_mitigated and not np.isnan(cur_bear_top) and c[i] > cur_bear_top:
                cur_bear_broken = True
                if not np.isnan(atr[i]) and atr[i] > 0:
                    cur_bear_breaker_strength = min((c[i] - cur_bear_top) / atr[i], 3.0) / 3.0

            bull_ob_top[i], bull_ob_bot[i] = cur_bull_top, cur_bull_bot
            bear_ob_top[i], bear_ob_bot[i] = cur_bear_top, cur_bear_bot
            if not np.isnan(atr[i]) and atr[i] > 0:
                if not np.isnan(cur_bull_top):
                    bull_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
                if not np.isnan(cur_bear_top):
                    bear_ob_strength[i] = abs(c[i - 1] - o[i - 1]) / atr[i] if i > 0 else np.nan
            bull_mitigated[i] = int(cur_bull_mitigated)
            bear_mitigated[i] = int(cur_bear_mitigated)
            bull_breaker[i] = int(cur_bull_broken)
            bear_breaker[i] = int(cur_bear_broken)
            bull_ob_age[i] = (i - cur_bull_formed_at) if cur_bull_formed_at is not None else np.nan
            bear_ob_age[i] = (i - cur_bear_formed_at) if cur_bear_formed_at is not None else np.nan
            bull_breaker_strength[i] = cur_bull_breaker_strength
            bear_breaker_strength[i] = cur_bear_breaker_strength

        c_s = df["close"]
        df["bull_ob_top"] = bull_ob_top
        df["bull_ob_bot"] = bull_ob_bot
        df["bear_ob_top"] = bear_ob_top
        df["bear_ob_bot"] = bear_ob_bot
        df["bull_ob_strength"] = bull_ob_strength
        df["bear_ob_strength"] = bear_ob_strength
        df["bull_ob_mitigated"] = bull_mitigated
        df["bear_ob_mitigated"] = bear_mitigated
        df["bull_breaker_block"] = bull_breaker
        df["bear_breaker_block"] = bear_breaker
        df["dist_to_bull_ob"] = (c_s - df["bull_ob_bot"]) / (c_s + 1e-9)
        df["dist_to_bear_ob"] = (df["bear_ob_top"] - c_s) / (c_s + 1e-9)
        df["price_inside_bull_ob"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 0)
        ).astype(int)
        df["price_inside_bear_ob"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 0)
        ).astype(int)

        # Mitigation Block: OB اتلمس قبل كده (mitigated) — منطقة رجعة
        # شائعة قبل الاستمرار، مختلفة عن OB الطازج. بنعلّم لو السعر حالياً
        # راجع داخل منطقة OB اتلمست قبل كده (إعادة اختبار).
        df["in_mitigation_zone_bull"] = (
            (c_s <= df["bull_ob_top"]) & (c_s >= df["bull_ob_bot"]) & (bull_mitigated == 1)
        ).astype(int)
        df["in_mitigation_zone_bear"] = (
            (c_s <= df["bear_ob_top"]) & (c_s >= df["bear_ob_bot"]) & (bear_mitigated == 1)
        ).astype(int)

        # Breaker Block: مسافة السعر عن أقرب Breaker — لو قريب منها،
        # ده منطقة يُتوقع تتحول لدعم/مقاومة معاكسة للـ OB الأصلي.
        bull_breaker_level = pd.Series(
            np.where(bull_breaker == 1, bull_ob_bot, np.nan), index=df.index
        ).ffill()
        bear_breaker_level = pd.Series(
            np.where(bear_breaker == 1, bear_ob_top, np.nan), index=df.index
        ).ffill()
        df["dist_to_bull_breaker"] = ((c_s - bull_breaker_level) / (c_s + 1e-9)).fillna(0)
        df["dist_to_bear_breaker"] = ((bear_breaker_level - c_s) / (c_s + 1e-9)).fillna(0)

        # Order Block Age/Freshness: OB لسه عمره قليل (شمعات قليلة من
        # تكوينه) أقوى بكتير من OB عدى عليه وقت طويل من غير ما يتلمس أو
        # يتكسر — الفريشنس بتتناقص أسّياً مع الوقت (half-life ~20 شمعة).
        df["bull_ob_age"] = pd.Series(bull_ob_age, index=df.index).fillna(999)
        df["bear_ob_age"] = pd.Series(bear_ob_age, index=df.index).fillna(999)
        df["bull_ob_freshness"] = np.exp(-df["bull_ob_age"] / 20.0)
        df["bear_ob_freshness"] = np.exp(-df["bear_ob_age"] / 20.0)

        # Breaker Block Strength: مسافة الكسر الفعلي وراء حدود OB نسبة
        # لـ ATR — بيفرّق بين breaker قوي (زخم واضح خلف الكسر) وbreaker
        # ضعيف (بالكاد عدّى الحد ممكن يرجع تاني بسهولة).
        df["bull_breaker_strength"] = pd.Series(bull_breaker_strength, index=df.index).fillna(0)
        df["bear_breaker_strength"] = pd.Series(bear_breaker_strength, index=df.index).fillna(0)
        return df

    # ── 7) Liquidity: Equal Highs/Lows + Sweeps (صيد الوقف) ──
    # eq_tol = 0.0012 موروثة كما هي من نسخة XPD/USD (نسبة من السعر،
    # مش رقم دولار ثابت، فمش مرتبطة بمقياس السعر) — لسه ملهاش تحقق
    # مستقل من مستوى الـ noise اللحظي الخاص بـ USD/CAD تحديداً.
    # ── Daily/Weekly Reference Levels — known liquidity in SMC too, not an
    # ICT-exclusive concept: stops cluster above the prior day/week high
    # and below its low, so price is drawn there. Same shift-safe
    # (previous-period-only) construction as ICT's add_reference_levels. ──
    def add_daily_weekly_reference_levels(self, df):
        df = df.copy()
        c = df["close"]
        day = df["datetime"].dt.date
        week = df["datetime"].dt.to_period("W").astype(str)

        daily = df.groupby(day).agg(dh=("high", "max"), dl=("low", "min"), do=("open", "first"))
        prev_daily = daily.shift(1)
        df["pdh"] = day.map(prev_daily["dh"]).astype(float)
        df["pdl"] = day.map(prev_daily["dl"]).astype(float)
        df["daily_open"] = day.map(daily["do"]).astype(float)

        weekly = df.groupby(week).agg(wh=("high", "max"), wl=("low", "min"), wo=("open", "first"))
        prev_weekly = weekly.shift(1)
        df["pwh"] = week.map(prev_weekly["wh"]).astype(float)
        df["pwl"] = week.map(prev_weekly["wl"]).astype(float)
        df["weekly_open"] = week.map(weekly["wo"]).astype(float)

        for name in ("pdh", "pdl", "pwh", "pwl"):
            df[f"dist_to_{name}"] = (df[name] - c) / (c + 1e-9)

        df["pdh_raided"] = ((df["high"] > df["pdh"]) & (c < df["pdh"])).astype(int)
        df["pdl_raided"] = ((df["low"] < df["pdl"]) & (c > df["pdl"])).astype(int)
        df["pwh_raided"] = ((df["high"] > df["pwh"]) & (c < df["pwh"])).astype(int)
        df["pwl_raided"] = ((df["low"] < df["pwl"]) & (c > df["pwl"])).astype(int)
        df["pdh_broken"] = (c > df["pdh"]).astype(int)
        df["pdl_broken"] = (c < df["pdl"]).astype(int)
        return df

    def add_liquidity(self, df, eq_tol=0.0012, sweep_lookback=20):
        df = df.copy()
        h, l, c = df["high"], df["low"], df["close"]

        roll_high = h.rolling(sweep_lookback).max()
        roll_low = l.rolling(sweep_lookback).min()

        # Equal highs/lows: القمة الحالية قريبة جداً من أعلى قمة بالنافذة
        df["eq_highs"] = ((roll_high - h).abs() / (c + 1e-9) < eq_tol).astype(int)
        df["eq_lows"]  = ((roll_low - l).abs() / (c + 1e-9) < eq_tol).astype(int)

        prev_roll_high = roll_high.shift(1)
        prev_roll_low = roll_low.shift(1)
        # Sweep up: كسر أعلى القمم بالفتيل ثم إغلاق تحتها (صيد سيولة شراء)
        df["liquidity_sweep_up"] = (
            (h > prev_roll_high) & (c < prev_roll_high)
        ).astype(int)
        # Sweep down: كسر أدنى القيعان بالفتيل ثم إغلاق فوقها
        df["liquidity_sweep_down"] = (
            (l < prev_roll_low) & (c > prev_roll_low)
        ).astype(int)

        df["dist_to_buyside_liquidity"] = (roll_high - c) / (c + 1e-9)
        df["dist_to_sellside_liquidity"] = (c - roll_low) / (c + 1e-9)
        return df

    # ── 8) Premium / Discount + OTE (61.8%-79% فيبوناتشي) ──
    def add_premium_discount(self, df):
        df = df.copy()
        c = df["close"]
        swing_high = df["last_swing_high"]
        swing_low = df["last_swing_low"]
        rng = (swing_high - swing_low).replace(0, np.nan)

        pos = (c - swing_low) / rng
        df["pd_position"] = pos.clip(0, 1).fillna(0.5)
        df["is_premium"] = (df["pd_position"] > 0.5).astype(int)
        df["is_discount"] = (df["pd_position"] <= 0.5).astype(int)
        # OTE: منطقة الدخول المثلى — خصم عميق (شراء) أو خصم علوي (بيع)
        df["in_ote_bullish"] = ((df["pd_position"] >= 0.21) & (df["pd_position"] <= 0.38)).astype(int)
        df["in_ote_bearish"] = ((df["pd_position"] >= 0.62) & (df["pd_position"] <= 0.79)).astype(int)
        return df

    # ── 9) Displacement candles (حركة إزاحة مؤسساتية) ──
    def add_displacement(self, df, mult=1.5):
        df = df.copy()
        body = df["body_size"]
        df["displacement"] = (body > mult * df["atr"]).astype(int)
        df["displacement_bullish"] = (
            (df["displacement"] == 1) & (df["close"] > df["open"])
        ).astype(int)
        df["displacement_bearish"] = (
            (df["displacement"] == 1) & (df["close"] < df["open"])
        ).astype(int)

        # Displacement Confirmation: شمعة الإزاحة لوحدها ممكن تكون فخ —
        # التأكيد الحقيقي إن الشمعة اللي بعدها تكمل نفس الاتجاه (مش ترجع
        # فوراً). ده بيفرّق بين إزاحة مؤسساتية حقيقية وحركة عابرة.
        next_close = df["close"].shift(-1)
        next_open = df["open"].shift(-1)
        df["displacement_confirmed_bull"] = (
            (df["displacement_bullish"] == 1) & (next_close > next_open) &
            (next_close > df["close"])
        ).astype(int)
        df["displacement_confirmed_bear"] = (
            (df["displacement_bearish"] == 1) & (next_close < next_open) &
            (next_close < df["close"])
        ).astype(int)
        return df

    # ── 10) Inducement / Fakeout: كسر وهمي لمستوى ثانوي (سوينج صغير)
    #         بيجذب المتداولين قبل الحركة الحقيقية، ثم السعر بيرتد فوراً
    #         من غير استمرار — ده مختلف عن الـ BOS الحقيقي على السوينج
    #         الرئيسي. ──
    def add_inducement(self, df, minor_lookback=2, revert_window=3):
        df = df.copy()
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        is_minor_high = np.zeros(n, dtype=int)
        is_minor_low = np.zeros(n, dtype=int)
        for i in range(minor_lookback, n - minor_lookback):
            wh = h[i - minor_lookback:i + minor_lookback + 1]
            wl = l[i - minor_lookback:i + minor_lookback + 1]
            if h[i] == wh.max() and (wh == h[i]).sum() == 1:
                is_minor_high[i] = 1
            if l[i] == wl.min() and (wl == l[i]).sum() == 1:
                is_minor_low[i] = 1
        confirmed_minor_high = pd.Series(is_minor_high, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        confirmed_minor_low = pd.Series(is_minor_low, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        last_minor_high = df["high"].where(confirmed_minor_high == 1).ffill()
        last_minor_low = df["low"].where(confirmed_minor_low == 1).ffill()

        inducement_bull = np.zeros(n, dtype=int)  # كسر وهمي لقاع ثانوي ثم ارتداد صاعد
        inducement_bear = np.zeros(n, dtype=int)  # كسر وهمي لقمة ثانوية ثم ارتداد هابط
        lml = last_minor_low.values
        lmh = last_minor_high.values
        for i in range(revert_window, n):
            # هل حصل كسر لقاع ثانوي في الشمعات الأخيرة، وبعدها السعر
            # رجع فوق المستوى بسرعة (خلال revert_window) من غير استمرار هبوط؟
            if not np.isnan(lml[i - revert_window]) and l[i - revert_window:i].min() < lml[i - revert_window] and c[i] > lml[i - revert_window]:
                inducement_bull[i] = 1
            if not np.isnan(lmh[i - revert_window]) and h[i - revert_window:i].max() > lmh[i - revert_window] and c[i] < lmh[i - revert_window]:
                inducement_bear[i] = 1

        df["inducement_bull"] = inducement_bull
        df["inducement_bear"] = inducement_bear
        return df

    # ── 11) Liquidity Void / Raid: فراغ سعري (منطقة اتقطعت بسرعة من غير
    #          تداول كافي فيها — شبيهة بالـ FVG لكن أوسع) + Raid (اختراق
    #          عنيف لمنطقة سيولة، أقوى من مجرد sweep عادي). ──
    def add_liquidity_void_raid(self, df, void_atr_mult=2.0, raid_atr_mult=0.5):
        df = df.copy()
        atr_safe = df["atr"].replace(0, np.nan)
        # Void: شمعة واحدة بحركة ضخمة (أكبر من FVG العادي) بتسيب فراغ
        # سعري خلفها لسه ما اتلمسش.
        df["liquidity_void"] = (df["candle_range"] > void_atr_mult * df["atr"]).astype(int)
        void_top = df["high"].where(df["liquidity_void"] == 1).ffill()
        void_bot = df["low"].where(df["liquidity_void"] == 1).ffill()
        df["dist_to_liquidity_void"] = ((df["close"] - void_bot) / (df["close"] + 1e-9)).fillna(0)
        # Void Strength: مش بس "فيه فراغ ولا لأ" — حجم الفراغ نفسه نسبة
        # لـ ATR، فراغ 4×ATR أقوى بكتير من فراغ 2.1×ATR بالكاد.
        df["liquidity_void_strength"] = ((df["candle_range"] / atr_safe).fillna(0) / void_atr_mult).clip(0, 3)

        # Raid: sweep عنيف (الفتيل تعدى مستوى السيولة بمسافة معتبرة نسبة
        # لـ ATR، مش مجرد تعدي بسيط) — يميّز صيد سيولة قوي عن اختراق ضعيف.
        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        df["liquidity_raid_up"] = (
            (df.get("liquidity_sweep_up", 0) == 1) & (upper_wick_atr > raid_atr_mult)
        ).astype(int)
        df["liquidity_raid_down"] = (
            (df.get("liquidity_sweep_down", 0) == 1) & (lower_wick_atr > raid_atr_mult)
        ).astype(int)
        # Raid Strength: قوة الاختراق الفعلية (مش بس تحقق شرط أدنى) —
        # فتيل 2×ATR أقوى بكتير من فتيل 0.51×ATR بالكاد عدّى العتبة.
        df["liquidity_raid_up_strength"] = (df["liquidity_raid_up"] * upper_wick_atr).clip(0, 3)
        df["liquidity_raid_down_strength"] = (df["liquidity_raid_down"] * lower_wick_atr).clip(0, 3)

        # Liquidity Grab Confirmation: صيد السيولة (Raid/Sweep) لوحده
        # ممكن يكون ضجيج — التأكيد الحقيقي إن حركة انعكاس فعلية (CHoCH
        # أو إزاحة مؤكدة) بتتبعه خلال شمعات قليلة، مش مجرد فتيل عابر.
        confirm_window = 3
        raid_down_recent = df.get("liquidity_raid_down", pd.Series(0, index=df.index)).rolling(
            confirm_window, min_periods=1).max()
        raid_up_recent = df.get("liquidity_raid_up", pd.Series(0, index=df.index)).rolling(
            confirm_window, min_periods=1).max()
        reversal_signal_bull = (
            (df.get("choch_bullish", 0) == 1) | (df.get("displacement_confirmed_bull", 0) == 1)
        ).astype(int)
        reversal_signal_bear = (
            (df.get("choch_bearish", 0) == 1) | (df.get("displacement_confirmed_bear", 0) == 1)
        ).astype(int)
        df["liquidity_grab_confirmed_bull"] = (
            (raid_down_recent == 1) & (reversal_signal_bull == 1)
        ).astype(int)
        df["liquidity_grab_confirmed_bear"] = (
            (raid_up_recent == 1) & (reversal_signal_bear == 1)
        ).astype(int)
        return df

    # ── 12) Session Momentum: زخم السعر من بداية الجلسة الحالية (آسيا/
    #          لندن/نيويورك) — يفيد في تأكيد اتجاه الجلسة الحالية. ──
    def add_session_momentum(self, df):
        df = df.copy()
        df["_date_only"] = df["datetime"].dt.date
        df["_session_id"] = (
            df["_date_only"].astype(str) + "_" +
            np.where(df["is_asia"] == 1, "asia",
            np.where(df["is_london"] == 1, "london",
            np.where(df["is_ny"] == 1, "ny", "other")))
        )
        session_open = df.groupby("_session_id")["open"].transform("first")
        df["session_momentum"] = ((df["close"] - session_open) / (session_open + 1e-9))
        df["session_momentum_atr"] = (df["close"] - session_open) / (df["atr"].replace(0, np.nan) + 1e-9)
        df["session_momentum_atr"] = df["session_momentum_atr"].fillna(0)
        df.drop(columns=["_date_only", "_session_id"], inplace=True)
        return df

    # ── 10) Confluence Score: دمج كل إشارات SMC في مقياس واحد لكل اتجاه.
    #         بدل ما الموديل يحاول يوازن بين عشرات الأعلام المنفصلة بنفسه،
    #         بنديله مقياس مُجمَّع جاهز بيعبّر عن "قد إيه الإعداد قوي" —
    #         ده بيقلل الحمل على الموديل ويوضحله الإشارة المركّبة. ──
    def add_confluence_score(self, df, has_real_volume=False):
        df = df.copy()
        fresh_bull_ob = (df.get("price_inside_bull_ob", 0) == 1).astype(int)
        fresh_bear_ob = (df.get("price_inside_bear_ob", 0) == 1).astype(int)
        ob_strength_bull = df.get("bull_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5
        ob_strength_bear = df.get("bear_ob_strength", pd.Series(0, index=df.index)).fillna(0).clip(0, 5) / 5

        # FVG بتفقد قيمتها كإشارة كل ما اتلمت أكتر — فجوة اتلمت 80% مش
        # نفس قوة فجوة لسه طازجة 100%. بنستخدم fvg_bull/bear_quality
        # المُحسوبة مسبقاً (بتدمج حجم الفجوة نسبة لـ ATR + الحداثة +
        # مصدر التكوين) بدل مقياس تقريبي محدود.
        fvg_bull_component = df.get("fvg_bull_quality", pd.Series(0, index=df.index)).fillna(0)
        fvg_bear_component = df.get("fvg_bear_quality", pd.Series(0, index=df.index)).fillna(0)

        # اتفاق مع Premium/Discount: شراء في Discount وبيع في Premium بيقوّي
        # الإعداد؛ شراء في Premium (عكس المنطق) بيضعّفه بدل ما يتجاهل.
        pd_pos = df.get("pd_position", pd.Series(0.5, index=df.index))
        pd_align_bull = (1 - pd_pos).clip(0, 1)   # كل ما كنا في خصم أعمق كل ما أحسن للشراء
        pd_align_bear = pd_pos.clip(0, 1)         # كل ما كنا في علاوة أعلى كل ما أحسن للبيع

        # قوة الـ liquidity sweep نفسها (مش بس حصل ولا لأ) عن طريق حجم
        # الفتيل نسبة للـ ATR — sweep بفتيل كبير أقوى من sweep بفتيل بسيط.
        atr_safe = df.get("atr", pd.Series(np.nan, index=df.index)).replace(0, np.nan)
        upper_wick_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        lower_wick_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0).clip(0, 3) / 3
        sweep_down_strength = df.get("liquidity_sweep_down", 0) * (0.5 + 0.5 * lower_wick_atr)
        sweep_up_strength = df.get("liquidity_sweep_up", 0) * (0.5 + 0.5 * upper_wick_atr)

        # Liquidity Grab Probability: مقياس SMC مركزي — احتمالية إن السعر
        # حالياً في منطقة صيد سيولة (قرب EQH/EQL + فتيل قوي + قرب حد
        # أعلى/أدنى نطاق حديث). ده جوهر "نموذج رسم السيولة" في SMC —
        # السعر بيتحرك بحثاً عن سيولة قبل الحركة الحقيقية، فالاحتمال ده
        # بيوضح "هل احنا في منطقة صيد محتملة دلوقتي؟"
        eq_component = (df.get("eq_highs", 0).astype(float) + df.get("eq_lows", 0).astype(float)).clip(0, 1)
        dist_buyside = df.get("dist_to_buyside_liquidity", pd.Series(0, index=df.index)).abs()
        dist_sellside = df.get("dist_to_sellside_liquidity", pd.Series(0, index=df.index)).abs()
        proximity_score = (1 - (dist_buyside.clip(0, 0.01) / 0.01)).clip(0, 1) * 0.5 + \
                           (1 - (dist_sellside.clip(0, 0.01) / 0.01)).clip(0, 1) * 0.5
        df["liquidity_grab_probability"] = (
            0.4 * eq_component + 0.3 * proximity_score +
            0.15 * (upper_wick_atr + lower_wick_atr).clip(0, 1) +
            0.15 * (df.get("liquidity_raid_up", 0) + df.get("liquidity_raid_down", 0)).clip(0, 1)
        ).clip(0, 1)

        # OB الطازج بقى موزون بحداثته (Freshness) — نفس الـ OB لكن عمره
        # 40 شمعة من غير أي لمسة أضعف من نفس الـ OB عمره شمعتين بس.
        ob_freshness_bull = df.get("bull_ob_freshness", pd.Series(1.0, index=df.index)).fillna(1.0)
        ob_freshness_bear = df.get("bear_ob_freshness", pd.Series(1.0, index=df.index)).fillna(1.0)

        # مقياس سيولة مُجمَّع (Liquidity component) — بيدمج قوة الـ sweep،
        # قوة الـ raid، وقوة الـ void كلهم في مكوّن واحد بوزن أعلى، بدل
        # ما يتوزعوا مبعثرين بأوزان صغيرة منفصلة.
        void_strength = df.get("liquidity_void_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        raid_down_s = df.get("liquidity_raid_down_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        raid_up_s = df.get("liquidity_raid_up_strength", pd.Series(0, index=df.index)).fillna(0) / 3
        liquidity_component_bull = (0.5 * sweep_down_strength + 0.3 * raid_down_s + 0.2 * void_strength).clip(0, 1)
        liquidity_component_bear = (0.5 * sweep_up_strength + 0.3 * raid_up_s + 0.2 * void_strength).clip(0, 1)
        # Grab لوحده أضعف من Grab متأكد بحركة انعكاس فعلية بعده — بنضيف
        # bonus بدل ما نعتمد على الـ raid الخام بس.
        liquidity_component_bull = (
            liquidity_component_bull + 0.3 * df.get("liquidity_grab_confirmed_bull", 0)
        ).clip(0, 1)
        liquidity_component_bear = (
            liquidity_component_bear + 0.3 * df.get("liquidity_grab_confirmed_bear", 0)
        ).clip(0, 1)
        # PDL/PDH raids are known-liquidity events too (not just swing-based
        # sweeps) — a smaller bonus than the confirmed-grab one above, since
        # this is a complementary signal rather than the primary one.
        liquidity_component_bull = (
            liquidity_component_bull + 0.2 * df.get("pdl_raided", 0)
        ).clip(0, 1)
        liquidity_component_bear = (
            liquidity_component_bear + 0.2 * df.get("pdh_raided", 0)
        ).clip(0, 1)
        breaker_component_bull = df.get("bull_breaker_strength", pd.Series(0, index=df.index)).fillna(0)
        breaker_component_bear = df.get("bear_breaker_strength", pd.Series(0, index=df.index)).fillna(0)

        # ── تأكيد فوليوم للإزاحة ─────────────────────────────────────
        # لو فيه فوليوم حقيقي فعلاً في البيانات، إزاحة (displacement)
        # بفوليوم مرتفع (relative_volume≥1.5) دليل أقوى على تدفق مؤسساتي
        # حقيقي من نفس الإزاحة بفوليوم عادي — بنستخدم multiplier ناعم
        # (0.7-1.0) مش بوابة صفر/واحد، عشان ما نلغيش الإشارة تماماً لو
        # الفوليوم متوسط. لو مفيش فوليوم حقيقي في البيانات أصلاً (زي ما
        # هو متوقع غالباً على USD/CAD)، الـ multiplier بيتثبّت على 1.0
        # دايماً — يعني الفورمولا بترجع لسلوك محايد بالظبط.
        if has_real_volume and "high_relative_volume" in df.columns:
            vol_confirm = (0.7 + 0.3 * df["high_relative_volume"]).clip(0.7, 1.0)
        else:
            vol_confirm = pd.Series(1.0, index=df.index)

        df["smc_confluence_bull"] = (
            0.12 * fvg_bull_component
            + 0.20 * (fresh_bull_ob * ob_freshness_bull)
            + 0.09 * ob_strength_bull
            + 0.07 * df.get("in_ote_bullish", 0)
            + 0.05 * pd_align_bull
            + 0.09 * (df.get("displacement_confirmed_bull", df.get("displacement_bullish", 0))
                      * df.get("bos_up", 0) * vol_confirm)
            + 0.19 * liquidity_component_bull
            + 0.04 * df.get("choch_bullish", 0)
            + 0.05 * df.get("inducement_bull", 0)
            + 0.04 * df.get("in_mitigation_zone_bull", 0)
            + 0.06 * breaker_component_bull
        ).clip(0, 1.5)

        df["smc_confluence_bear"] = (
            0.12 * fvg_bear_component
            + 0.20 * (fresh_bear_ob * ob_freshness_bear)
            + 0.09 * ob_strength_bear
            + 0.07 * df.get("in_ote_bearish", 0)
            + 0.05 * pd_align_bear
            + 0.09 * (df.get("displacement_confirmed_bear", df.get("displacement_bearish", 0))
                      * df.get("bos_down", 0) * vol_confirm)
            + 0.19 * liquidity_component_bear
            + 0.04 * df.get("choch_bearish", 0)
            + 0.05 * df.get("inducement_bear", 0)
            + 0.04 * df.get("in_mitigation_zone_bear", 0)
            + 0.06 * breaker_component_bear
        ).clip(0, 1.5)

        df["smc_confluence_net"] = df["smc_confluence_bull"] - df["smc_confluence_bear"]
        # بوابة جودة: هل الإعداد قوي بما يكفي (≥3 عناصر متفقة تقريباً)؟
        # ده فيتشور مباشر يقدر الموديل يستخدمه كفلتر بدل ما يستنتجه بنفسه.
        df["smc_high_quality_bull"] = (df["smc_confluence_bull"] >= 0.6).astype(int)
        df["smc_high_quality_bear"] = (df["smc_confluence_bear"] >= 0.6).astype(int)
        return df

    # ── MAIN PIPELINE ──
    def create_features(self, df, config, shift=True):
        # هل فيه فوليوم حقيقي فعلاً في البيانات الخام؟ (مش كل الصفوف
        # صفر) — بنحسبها مرة واحدة هنا من البيانات الخام قبل أي معالجة،
        # ونمررها لـ add_confluence_score عشان تستخدم تأكيد الفوليوم بس
        # لو فعلاً موجود، وإلا تتجاهله بأمان بدل ما تفترض قيمة افتراضية
        # ممكن تكون مضللة.
        has_real_volume = bool(df["volume"].astype(float).sum() > 0) if "volume" in df.columns else False

        df = self.add_sessions_and_killzones(df)
        df = self.compute_base_indicators(df)
        df = self.add_volume_features(df)
        df = self.add_swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self.add_market_structure_ict(df)
        df = self.add_fair_value_gaps(df)
        df = self.add_order_blocks(df)
        df = self.add_liquidity(df)
        df = self.add_daily_weekly_reference_levels(df)
        df = self.add_premium_discount(df)
        df = self.add_displacement(df)
        df = self.add_inducement(df)
        df = self.add_liquidity_void_raid(df)
        df = self.add_session_momentum(df)
        df = self.add_confluence_score(df, has_real_volume=has_real_volume)

        exclude_from_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap", "is_friday",
            "is_weekend",
            "kz_london_open", "kz_ny_am", "kz_london_close",
            "kz_silver_bullet_am", "kz_silver_bullet_pm",
        ]
        tech_cols = [c for c in df.columns if c not in exclude_from_shift]
        if shift:
            for col in tech_cols:
                df[col] = df[col].shift(1)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        warmup = max(50, len(df) // 20)
        df = df.iloc[warmup:].copy()
        # لازم نشيل inf قبل fillna — fillna(0) بيملا الفراغات بس
        # ومابيلمسش الـ inf، فكان بيعدّي للموديل ويفجّره.
        df = df.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                          "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    def create_target(self, df, horizon=1, min_atr_mult=None, threshold=None):
        """
        بدل ما نصنّف كل شمعة كـ up/down حتى لو الحركة تافهة (ضجيج)،
        بنفلتر بـ min_atr_mult: أي حركة أصغر من (min_atr_mult × ATR وقت
        الإشارة) بتتشال خالص من عينة التدريب — مش بتتحسب up ولا down.
        ده بيقلل noise الهدف بشكل كبير ويخلي الموديل يتعلم بس من حركات
        واضحة فعلاً، مش تذبذب عشوائي حوالي الصفر.
        """
        df = df.copy()
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        move = df["future_close"] - df["close"]

        if threshold is not None:
            df["target"] = np.where(df["pct_change"] > threshold, 2,
                            np.where(df["pct_change"] < -threshold, 0, 1))
            df["sample_weight"] = 1.0
            df.dropna(subset=["future_close"], inplace=True)
            df["target"] = df["target"].astype(int)
            return df

        if min_atr_mult and "atr" in df.columns:
            move_thresh = min_atr_mult * df["atr"]
            raw_target = np.where(move > move_thresh, 1,
                          np.where(move < -move_thresh, 0, -1))  # -1 = ضجيج، هيتشال
            df["target"] = raw_target
            n_before = len(df)
            df = df[df["target"] != -1].copy()
            n_after = len(df)
            logging.info(f"فلترة الهدف بـ ATR×{min_atr_mult}: اتشال {n_before - n_after} "
                          f"صف ضجيج من أصل {n_before} ({(n_before-n_after)/max(n_before,1)*100:.1f}%)")
        else:
            df["target"] = (df["future_close"] > df["close"]).astype(int)

        df["sample_weight"] = 1.0
        df.dropna(subset=["future_close"], inplace=True)
        df["target"] = df["target"].astype(int)
        return df

    def create_target_triple_barrier(self, df, horizon, atr_sl_mult, atr_tp_mult):
        """
        Triple-barrier labeling (زي طريقة López de Prado المعروفة في الكمّي):
        بدل ما نسأل "هل السعر أعلى بعد N شمعة؟" (سؤال ضعيف وضجيج عالي)،
        بنسأل السؤال اللي فعلاً بيحصل وقت التداول: "لو فتحنا صفقة شراء
        دلوقتي بنفس TP/SL اللي الباك تيستر هيستخدمهم، هل TP هيتحقق قبل
        SL خلال أفق الأفق الزمني ده؟"
        - target=1: TP اتحقق الأول (صفقة رابحة)
        - target=0: SL اتحقق الأول (صفقة خسرانة)
        - بيتشال (مش 1 ولا 0): مفيش حسم واضح خلال الأفق — حالة غامضة
          مالهاش لازمة تتعلم منها.
        ده بيخلي هدف التدريب مطابق تماماً لآلية التداول الفعلية، مش
        مقياس منفصل عنها.
        """
        df = df.copy()
        c = df["close"].values
        h = df["high"].values
        l = df["low"].values
        atr = df["atr"].values
        n = len(df)
        target = np.full(n, -1, dtype=int)

        # نفس منطق الحلقة المزدوجة الأصلية بالظبط، بس متجهيًا: لكل شمعة i
        # بنبص على نافذة [i+1, i+horizon] مرة واحدة لكل الصفوف بدل حلقة
        # بايثون. الحشو بـ ∓inf بيضمن إن الشمعات بعد نهاية البيانات ما
        # بتحققش أي حاجز. التعادل (TP و SL في نفس الشمعة) بيروح لـ TP —
        # زي الأصل بالظبط لأن فحص الـ TP كان بيسبق فحص الـ SL في الحلقة.
        swv = np.lib.stride_tricks.sliding_window_view
        # الحواجز لازم تتحسب من **سعر التنفيذ الحقيقي** مش من الإغلاق الخام.
        # الباك-تيست بيدخل عند close*(1+spread)*(1+slip)، يعني الحاجزين
        # الاتنين بيتزحزحوا لفوق: الاستوب بيقرب من السعر والهدف بيبعد.
        # لما الليبل بيتحسب من close الخام بيطلع متفائل بشكل منهجي —
        # قياس على الداتا الحقيقية: 15min الليبل بيقول 33.2% نجاح والواقع
        # 10.4%، و1h 41.6% مقابل 29.2%. ده كان بيخلي 53% من الصفقات
        # اللي بتضرب استوب في الباك-تيست متسمّية "ربح" في التدريب.
        _entry_px = c * (1.0 + INSTRUMENT_SPREAD_BPS / 10000.0) * (1.0 + INSTRUMENT_SLIPPAGE)
        tp_lvl = _entry_px + atr_tp_mult * atr
        sl_lvl = _entry_px - atr_sl_mult * atr
        h_ext = np.concatenate([h[1:], np.full(horizon, -np.inf)])
        l_ext = np.concatenate([l[1:], np.full(horizon, np.inf)])
        hit_tp = swv(h_ext, horizon)[:n] >= tp_lvl[:, None]
        hit_sl = swv(l_ext, horizon)[:n] <= sl_lvl[:, None]
        any_tp, any_sl = hit_tp.any(1), hit_sl.any(1)
        first_tp, first_sl = hit_tp.argmax(1), hit_sl.argmax(1)
        # التعادل (الهدف والاستوب في نفس الشمعة) بيروح للاستوب — نفس
        # قاعدة الباك-تيست بالظبط، بدل ما كان بيروح للهدف.
        tp_first = any_tp & (~any_sl | (first_tp < first_sl))
        sl_first = any_sl & ~tp_first
        usable = np.isfinite(atr) & (atr > 0)
        usable[n - 1] = False          # الأصل كان بيقف عند n-1
        target[tp_first & usable] = 1
        target[sl_first & usable] = 0

        df["target"] = target
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        n_before = len(df)

        # Rows where neither barrier was touched. Dropping them threw away
        # 14-42% of every timeframe on the XPT side of this engine (same
        # vectorised logic above, same loss). The vertical barrier keeps
        # them by falling back to the sign of the return at the horizon —
        # the third barrier in López de Prado's method, left out originally.
        undecided = df["target"].values == -1
        n_undecided = int(undecided.sum())

        if RECOVER_UNDECIDED_ROWS and n_undecided:
            fwd = df["pct_change"].values
            resolvable = undecided & np.isfinite(fwd)
            # لازم العائد يغطّي تكلفة الذهاب والعودة، مش مجرد يكون موجب.
            # خروج بالحاجز الزمني بعائد +0.1% والتكلفة 0.30% ده **خسارة**
            # فعلية؛ لو سمّيناه "ربح" الموديل بيتدرب على سؤال غير اللي
            # الباك-تيست بيسأله. القياس على الداتا الحقيقية: 74% من صفوف
            # 15min اللي كانت متسمّية ربح كده عائدها تحت التكلفة أصلاً
            # (1h: 41%، 2h: 29%) — وده بيخلي الموديل يتعلّم إشارات
            # مش قابلة للربح فعلياً.
            _rt_cost = 2.0 * (INSTRUMENT_SPREAD_BPS / 10000.0 + INSTRUMENT_SLIPPAGE)
            df.loc[resolvable, "target"] = (fwd[resolvable] > _rt_cost).astype(int)

            atr_col = df["atr"].values
            denom = np.where(atr_col > 0, atr_col, np.nan) / df["close"].values
            travelled = np.abs(fwd) / (denom * max(atr_tp_mult, 1e-9))
            w = np.ones(len(df), dtype=float)
            w[resolvable] = np.clip(travelled[resolvable], 0.1, 1.0)
            df["sample_weight"] = np.where(np.isfinite(w), w, 0.1)

            still_missing = undecided & ~np.isfinite(fwd)
            df = df[~still_missing].copy()
            logging.info(
                f"Triple-barrier target: {n_undecided} صف مكانش فيه حسم "
                f"({n_undecided / max(n_before, 1) * 100:.1f}%) — اتصنّفوا بالحاجز "
                f"الرأسي بدل ما يتشالوا (متوسط الوزن "
                f"{df.loc[df['sample_weight'] < 1.0, 'sample_weight'].mean():.2f}). "
                f"اتشال {int(still_missing.sum())} صف بس (أفق ناقص في آخر السلسلة)."
            )
        else:
            df["sample_weight"] = 1.0
            df = df[df["target"] != -1].copy()
            logging.info(f"Triple-barrier target: اتشال {n_before - len(df)} صف غامض "
                          f"(مفيش TP ولا SL اتحقق خلال {horizon} شمعة) من أصل {n_before} "
                          f"({(n_before-len(df))/max(n_before,1)*100:.1f}%) — الباقي حسم واضح")
        df["target"] = df["target"].astype(int)
        return df

    def fit_scaler(self, X):
        # لازم نشيل inf قبل الـ fit: لو دخل، الوسيط والمدى الربيعي
        # المحسوبين هيبقوا غلط والتقييس كله يتلوث بعدها.
        if isinstance(X, pd.DataFrame):
            cols = list(X.columns)
            X = _frame_as_missing(X)
            self.feature_columns = cols
        else:
            X = _as_missing(X)
        self.scaler.fit(X)
        _fix_degenerate_scale(self.scaler)   # يمنع انفجار الأعمدة شبه الثابتة
        self.scaler_fitted = True

    def transform(self, X):
        if not self.scaler_fitted:
            raise RuntimeError("الـ scaler لازم يتدرب أولاً (fit_scaler)")
        if isinstance(X, pd.DataFrame):
            X = _frame_as_missing(X[self.feature_columns])
        else:
            X = _as_missing(X)
        # أي قيمة غير منطقية ناتجة عن التقييس نفسه بتتعامل كناقصة
        return _as_missing(self.scaler.transform(X))

    def fit_transform(self, X):
        self.fit_scaler(X)
        return self.transform(X)

    def build(self, df, config):
        """alias موحّد يستخدمه ForexSignalEngine (نفس create_features)."""
        return self.create_features(df, config, shift=True)


class _CADBaseICT:
    """
    الأساس المشترك بين المدارس الثلاث (تكنيكل / ICT / كلاسيك):
      • السكيلر وطريقة تقسيم الأعمدة
      • مؤشرات الأساس (ATR/EMA/جسم الشمعة) اللي كل المدارس محتاجاها
      • السوينج بوينتس المؤكدة (بدون lookahead)
      • دوال بناء الهدف (triple-barrier و ATR filter) — واحدة لكل المدارس
        عشان المقارنة بين المدارس تبقى عادلة: نفس تعريف "الصفقة الرابحة"
        بالظبط، والفرق الوحيد هو الفيتشورز اللي الموديل بيشوفها.
    كل مدرسة بترث الكلاس ده وبتضيف create_features الخاصة بيها بس.
    """

    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted = False

    # ── جلسات التداول (بتوقيت UTC) ──────────────────────────────
    def add_sessions(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        df["is_asia"]    = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"]  = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]      = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"] = ((h >= 12) & (h < 16)).astype(int)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_friday"]  = (df["day_of_week"] == 4).astype(int)
        df["is_monday"]  = (df["day_of_week"] == 0).astype(int)
        return df

    # ── مؤشرات الأساس ───────────────────────────────────────────
    def compute_base_indicators(self, df):
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]

        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                       axis=1).max(axis=1)
        df["true_range"] = tr
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c
        # ترتيب التقلب الحالي مقارنة بآخر 100 شمعة — نظام السوق (هادي/عنيف)
        df["atr_percentile"] = df["atr_pct"].rolling(100, min_periods=20).rank(pct=True)

        df["ema_50"] = c.ewm(span=50, adjust=False).mean()
        df["ema_200"] = c.ewm(span=200, adjust=False).mean()
        df["trend_filter"] = (df["ema_50"] > df["ema_200"]).astype(int)

        df["body_size"] = (c - o).abs()
        df["body_pct"] = df["body_size"] / (h - l + 1e-9)
        df["candle_range"] = (h - l)
        df["range_atr"] = (df["candle_range"] / _safe_atr(df)).clip(0, 50)
        df["upper_wick"] = h - np.maximum(c, o)
        df["lower_wick"] = np.minimum(c, o) - l
        df["upper_wick_pct"] = df["upper_wick"] / (df["candle_range"] + 1e-9)
        df["lower_wick_pct"] = df["lower_wick"] / (df["candle_range"] + 1e-9)
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["is_bull_candle"] = (c > o).astype(int)
        df["returns"] = c.pct_change()
        df["returns_3"] = c.pct_change(3)
        df["returns_5"] = c.pct_change(5)
        return df

    # ── الفوليوم (بيرجع محايد تلقائياً لو المزود بيرجّع أصفار) ──
    def add_volume_features(self, df):
        df = df.copy()
        vol = df["volume"].astype(float)
        vol_ma20 = vol.rolling(20, min_periods=5).mean()
        vol_std50 = vol.rolling(50, min_periods=10).std()
        vol_mean50 = vol.rolling(50, min_periods=10).mean()

        df["relative_volume"] = (vol / (vol_ma20 + 1e-9)).clip(0, 10).fillna(1.0)
        df["volume_zscore"] = (
            (vol - vol_mean50) / (vol_std50.replace(0, np.nan))
        ).fillna(0).clip(-4, 4)
        df["high_relative_volume"] = (df["relative_volume"] >= 1.5).astype(int)
        df["volume_trend"] = (vol_ma20 / (vol.rolling(50, min_periods=10).mean() + 1e-9)).fillna(1.0).clip(0, 5)
        df.attrs["has_real_volume"] = bool(vol.sum() > 0)
        return df

    # ── السوينجات المؤكدة (العلم بيتزاح بمقدار lookback = لحظة التأكيد) ──
    def add_swing_points(self, df, lookback=5):
        df = df.copy()
        h, l = df["high"], df["low"]
        n = len(df)
        is_sw_high = np.zeros(n, dtype=int)
        is_sw_low = np.zeros(n, dtype=int)

        hv, lv = h.values, l.values
        # نفس الشرط الأصلي (قمة/قاع فريدة داخل النافذة) بس متجهيًا على كل
        # النوافذ مرة واحدة بدل حلقة بايثون لكل شمعة. النتيجة متطابقة.
        win = 2 * lookback + 1
        if n >= win:
            swv = np.lib.stride_tricks.sliding_window_view
            wh, wl = swv(hv, win), swv(lv, win)
            ch, cl = hv[lookback:n - lookback], lv[lookback:n - lookback]
            is_sw_high[lookback:n - lookback] = (
                (wh.max(1) == ch) & ((wh == ch[:, None]).sum(1) == 1)).astype(int)
            is_sw_low[lookback:n - lookback] = (
                (wl.min(1) == cl) & ((wl == cl[:, None]).sum(1) == 1)).astype(int)

        confirmed_high = pd.Series(is_sw_high, index=df.index).shift(lookback).fillna(0).astype(int)
        confirmed_low = pd.Series(is_sw_low, index=df.index).shift(lookback).fillna(0).astype(int)
        df["swing_high_flag"] = confirmed_high
        df["swing_low_flag"] = confirmed_low
        df["last_swing_high"] = df["high"].shift(lookback).where(confirmed_high == 1).ffill()
        df["last_swing_low"] = df["low"].shift(lookback).where(confirmed_low == 1).ffill()
        # السوينج اللي قبل الأخير — لازم لمقارنة HH/HL في نظرية داو والدايفرجنس
        df["prev_swing_high"] = df["last_swing_high"].where(
            df["last_swing_high"] != df["last_swing_high"].shift(1)).ffill().shift(1).ffill()
        df["prev_swing_low"] = df["last_swing_low"].where(
            df["last_swing_low"] != df["last_swing_low"].shift(1)).ffill().shift(1).ffill()
        df["dist_to_last_swing_high"] = (df["last_swing_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_last_swing_low"] = (df["close"] - df["last_swing_low"]) / (df["close"] + 1e-9)
        return df

    # ── إنهاء البايبلاين: الإزاحة بشمعة + التنضيف + تحديد الفيتشورز ──
    def _finalize(self, df, shift=True, extra_no_shift=None):
        """
        كل فيتشور مُشتق بيتزاح شمعة واحدة لقدام — يعني قرار الشمعة الحالية
        بيتاخد بمعلومات الشمعة اللي قفلت فعلاً قبلها بس. الأعمدة الزمنية
        (الساعة/اليوم/الجلسة) مش بتتزاح لأنها معروفة سلفاً من غير أي
        معلومة مستقبلية.
        """
        no_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap",
            "is_weekend", "is_friday", "is_monday",
        ] + list(extra_no_shift or [])

        tech_cols = [c for c in df.columns if c not in no_shift]
        if shift:
            for col in tech_cols:
                df[col] = df[col].shift(1)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        warmup = max(50, len(df) // 20)
        df = df.iloc[warmup:].copy()
        df = df.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                         "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    # ── الأهداف (مشتركة بين المدارس — نفس تعريف الربح/الخسارة) ──
    def create_target(self, df, horizon=1, min_atr_mult=None, threshold=None):
        """
        بدل ما نصنّف كل شمعة كـ up/down حتى لو الحركة تافهة (ضجيج)،
        بنفلتر بـ min_atr_mult: أي حركة أصغر من (min_atr_mult × ATR وقت
        الإشارة) بتتشال خالص من عينة التدريب.
        """
        df = df.copy()
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        move = df["future_close"] - df["close"]

        if threshold is not None:
            df["target"] = np.where(df["pct_change"] > threshold, 2,
                            np.where(df["pct_change"] < -threshold, 0, 1))
            df["sample_weight"] = 1.0
            df.dropna(subset=["future_close"], inplace=True)
            df["target"] = df["target"].astype(int)
            return df

        if min_atr_mult and "atr" in df.columns:
            move_thresh = min_atr_mult * df["atr"]
            raw_target = np.where(move > move_thresh, 1,
                          np.where(move < -move_thresh, 0, -1))  # -1 = ضجيج، هيتشال
            df["target"] = raw_target
            n_before = len(df)
            df = df[df["target"] != -1].copy()
            n_after = len(df)
            logging.info(f"فلترة الهدف بـ ATR×{min_atr_mult}: اتشال {n_before - n_after} "
                         f"صف ضجيج من أصل {n_before} ({(n_before-n_after)/max(n_before,1)*100:.1f}%)")
        else:
            df["target"] = (df["future_close"] > df["close"]).astype(int)

        df["sample_weight"] = 1.0
        df.dropna(subset=["future_close"], inplace=True)
        df["target"] = df["target"].astype(int)
        return df

    def create_target_triple_barrier(self, df, horizon, atr_sl_mult, atr_tp_mult):
        """
        Triple-barrier labeling (طريقة López de Prado): السؤال اللي فعلاً
        بيحصل وقت التداول — "لو فتحنا صفقة شراء دلوقتي بنفس TP/SL اللي
        الباك تيستر هيستخدمهم، هل TP هيتحقق قبل SL خلال الأفق ده؟"
          target=1: TP الأول | target=0: SL الأول | يتشال: مفيش حسم.
        """
        df = df.copy()
        c = df["close"].values
        h = df["high"].values
        l = df["low"].values
        atr = df["atr"].values
        n = len(df)
        target = np.full(n, -1, dtype=int)

        # نفس منطق الحلقة المزدوجة الأصلية بالظبط، بس متجهيًا: لكل شمعة i
        # بنبص على نافذة [i+1, i+horizon] مرة واحدة لكل الصفوف بدل حلقة
        # بايثون. الحشو بـ ∓inf بيضمن إن الشمعات بعد نهاية البيانات ما
        # بتحققش أي حاجز. التعادل (TP و SL في نفس الشمعة) بيروح لـ TP —
        # زي الأصل بالظبط لأن فحص الـ TP كان بيسبق فحص الـ SL في الحلقة.
        swv = np.lib.stride_tricks.sliding_window_view
        # الحواجز لازم تتحسب من **سعر التنفيذ الحقيقي** مش من الإغلاق الخام.
        # الباك-تيست بيدخل عند close*(1+spread)*(1+slip)، يعني الحاجزين
        # الاتنين بيتزحزحوا لفوق: الاستوب بيقرب من السعر والهدف بيبعد.
        # لما الليبل بيتحسب من close الخام بيطلع متفائل بشكل منهجي —
        # قياس على الداتا الحقيقية: 15min الليبل بيقول 33.2% نجاح والواقع
        # 10.4%، و1h 41.6% مقابل 29.2%. ده كان بيخلي 53% من الصفقات
        # اللي بتضرب استوب في الباك-تيست متسمّية "ربح" في التدريب.
        _entry_px = c * (1.0 + INSTRUMENT_SPREAD_BPS / 10000.0) * (1.0 + INSTRUMENT_SLIPPAGE)
        tp_lvl = _entry_px + atr_tp_mult * atr
        sl_lvl = _entry_px - atr_sl_mult * atr
        h_ext = np.concatenate([h[1:], np.full(horizon, -np.inf)])
        l_ext = np.concatenate([l[1:], np.full(horizon, np.inf)])
        hit_tp = swv(h_ext, horizon)[:n] >= tp_lvl[:, None]
        hit_sl = swv(l_ext, horizon)[:n] <= sl_lvl[:, None]
        any_tp, any_sl = hit_tp.any(1), hit_sl.any(1)
        first_tp, first_sl = hit_tp.argmax(1), hit_sl.argmax(1)
        # التعادل (الهدف والاستوب في نفس الشمعة) بيروح للاستوب — نفس
        # قاعدة الباك-تيست بالظبط، بدل ما كان بيروح للهدف.
        tp_first = any_tp & (~any_sl | (first_tp < first_sl))
        sl_first = any_sl & ~tp_first
        usable = np.isfinite(atr) & (atr > 0)
        usable[n - 1] = False          # الأصل كان بيقف عند n-1
        target[tp_first & usable] = 1
        target[sl_first & usable] = 0

        df["target"] = target
        df["future_close"] = df["close"].shift(-horizon)
        df["pct_change"] = (df["future_close"] - df["close"]) / df["close"]
        n_before = len(df)

        # Rows where neither barrier was touched. Dropping them threw away
        # 14-42% of every timeframe on the XPT side of this engine (same
        # vectorised logic above, same loss). The vertical barrier keeps
        # them by falling back to the sign of the return at the horizon —
        # the third barrier in López de Prado's method, left out originally.
        undecided = df["target"].values == -1
        n_undecided = int(undecided.sum())

        if RECOVER_UNDECIDED_ROWS and n_undecided:
            fwd = df["pct_change"].values
            resolvable = undecided & np.isfinite(fwd)
            # لازم العائد يغطّي تكلفة الذهاب والعودة، مش مجرد يكون موجب.
            # خروج بالحاجز الزمني بعائد +0.1% والتكلفة 0.30% ده **خسارة**
            # فعلية؛ لو سمّيناه "ربح" الموديل بيتدرب على سؤال غير اللي
            # الباك-تيست بيسأله. القياس على الداتا الحقيقية: 74% من صفوف
            # 15min اللي كانت متسمّية ربح كده عائدها تحت التكلفة أصلاً
            # (1h: 41%، 2h: 29%) — وده بيخلي الموديل يتعلّم إشارات
            # مش قابلة للربح فعلياً.
            _rt_cost = 2.0 * (INSTRUMENT_SPREAD_BPS / 10000.0 + INSTRUMENT_SLIPPAGE)
            df.loc[resolvable, "target"] = (fwd[resolvable] > _rt_cost).astype(int)

            atr_col = df["atr"].values
            denom = np.where(atr_col > 0, atr_col, np.nan) / df["close"].values
            travelled = np.abs(fwd) / (denom * max(atr_tp_mult, 1e-9))
            w = np.ones(len(df), dtype=float)
            w[resolvable] = np.clip(travelled[resolvable], 0.1, 1.0)
            df["sample_weight"] = np.where(np.isfinite(w), w, 0.1)

            still_missing = undecided & ~np.isfinite(fwd)
            df = df[~still_missing].copy()
            logging.info(
                f"Triple-barrier target: {n_undecided} صف مكانش فيه حسم "
                f"({n_undecided / max(n_before, 1) * 100:.1f}%) — اتصنّفوا بالحاجز "
                f"الرأسي بدل ما يتشالوا (متوسط الوزن "
                f"{df.loc[df['sample_weight'] < 1.0, 'sample_weight'].mean():.2f}). "
                f"اتشال {int(still_missing.sum())} صف بس (أفق ناقص في آخر السلسلة)."
            )
        else:
            df["sample_weight"] = 1.0
            df = df[df["target"] != -1].copy()
            logging.info(f"Triple-barrier target: اتشال {n_before - len(df)} صف غامض "
                         f"(مفيش TP ولا SL اتحقق خلال {horizon} شمعة) من أصل {n_before} "
                         f"({(n_before-len(df))/max(n_before,1)*100:.1f}%) — الباقي حسم واضح")
        df["target"] = df["target"].astype(int)
        return df

    # ── السكيلر ──
    def fit_scaler(self, X):
        # لازم نشيل inf قبل الـ fit: لو دخل، الوسيط والمدى الربيعي
        # المحسوبين هيبقوا غلط والتقييس كله يتلوث بعدها.
        if isinstance(X, pd.DataFrame):
            cols = list(X.columns)
            X = _frame_as_missing(X)
            self.feature_columns = cols
        else:
            X = _as_missing(X)
        self.scaler.fit(X)
        _fix_degenerate_scale(self.scaler)   # يمنع انفجار الأعمدة شبه الثابتة
        self.scaler_fitted = True

    def transform(self, X):
        if not self.scaler_fitted:
            raise RuntimeError("الـ scaler لازم يتدرب أولاً (fit_scaler)")
        if isinstance(X, pd.DataFrame):
            X = _frame_as_missing(X[self.feature_columns])
        else:
            X = _as_missing(X)
        # أي قيمة غير منطقية ناتجة عن التقييس نفسه بتتعامل كناقصة
        return _as_missing(self.scaler.transform(X))

    def fit_transform(self, X):
        self.fit_scaler(X)
        return self.transform(X)


def configure_school(slug, display, htf_features, engineer_cls, models_dir=None):
    """
    Binds a school to the engine. Call once, after defining the school's
    FeatureEngineer subclass and before calling train_all_models().

    slug          filename + metrics key + confluence column prefix
    display       name shown in logs and reports
    htf_features  columns carried down from the higher timeframe as bias context
    engineer_cls  the school's BaseFeatureEngineer subclass
    models_dir    output directory (defaults to models/{slug}/{SYMBOL_SAFE})
    """
    global SCHOOL, SCHOOL_DISPLAY, FeatureEngineer, MODELS_DIR

    if not issubclass(engineer_cls, BaseFeatureEngineer):
        raise TypeError(
            f"engineer_cls must subclass BaseFeatureEngineer, got {engineer_cls!r}. "
            "The SMC notebook's engineer was a standalone class; port it before use."
        )

    SCHOOL = slug
    SCHOOL_DISPLAY = display
    FeatureEngineer = engineer_cls
    MODELS_DIR = models_dir or f"models/{slug}/{SYMBOL_SAFE}"
    MultiTimeframeBuilder.HTF_FEATURES = list(htf_features)

    os.makedirs(MODELS_DIR, exist_ok=True)

    # Swap in a school-specific log file, replacing any previous one.
    root = logging.getLogger()
    for h in list(root.handlers):
        if isinstance(h, logging.FileHandler):
            root.removeHandler(h)
            h.close()
    fh = logging.FileHandler(f"training_{slug}_usdcad.log")
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    root.addHandler(fh)

    logging.info(f"School configured: {slug} ({display}) -> {MODELS_DIR}")
    return SCHOOL


class CADICTFE(_CADBaseICT):
    """
    ══════════════════════════════════════════════════════════════
    مدرسة ICT — Inner Circle Trader
    ══════════════════════════════════════════════════════════════
    الفرق الجوهري عن SMC: ICT مبنية على **الوقت والسعر معاً** (Time &
    Price Theory) مش على مناطق السعر لوحدها. نفس منطقة الـ FVG بالظبط
    معناها مختلف تماماً لو اتكوّنت الساعة 14:00 UTC (كيل زون نيويورك)
    عن لو اتكوّنت الساعة 22:00. عشان كده الملف ده بيدي وزن كبير لـ:
      • الأوقات المرجعية: Midnight Open, Daily/Weekly Open, Killzones,
        Silver Bullet windows
      • المستويات المرجعية: PDH/PDL, PWH/PWL, حدود الجلسة السابقة
      • Power of 3 (تجميع → تلاعب → توزيع) و Judas Swing
      • NDOG/NWOG (فجوات فتح اليوم/الأسبوع) + Consequent Encroachment
      • عائلة الـ FVG الكاملة: FVG, IFVG (المقلوبة), BPR, CE, Volume Imbalance
      • Order Flow: Order Block, Propulsion Block, Rejection Block,
        Breaker, Mitigation Block, Vacuum Block, Unicorn Model
      • السيولة: BSL/SSL, Turtle Soup, Stop Run, Liquidity Purge
      • MSS بإزاحة حقيقية (مش مجرد كسر سعري) + OTE + إسقاطات الانحراف المعياري
      • IPDA Data Ranges (20/40/60 يوم)
    """

    # ══════════════════════════════════════════════════════
    # 1) الوقت: الكيل زونز والنوافذ المرجعية (بتوقيت UTC)
    # ══════════════════════════════════════════════════════
    def add_ict_time_windows(self, df):
        """
        كل البيانات جايه بتوقيت UTC من مزود واحد، فالتحويل التقريبي
        المستخدم: نيويورك ≈ UTC-5 (شتاءً) / UTC-4 (صيفاً). بنستخدم UTC-5
        كتقريب ثابت — الانزياح ساعة واحدة في الصيف مقبول لأن الكيل زونز
        نفسها نوافذ من 2-3 ساعات مش لحظات دقيقة.
        """
        df = df.copy()
        h = df["datetime"].dt.hour
        m = df["datetime"].dt.minute
        hm = h * 60 + m

        # ── الكيل زونز الأساسية ──
        df["kz_asian"] = ((h >= 1) & (h < 5)).astype(int)           # 20:00-00:00 NY
        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)    # 02:00-05:00 NY
        df["kz_ny_am"] = ((hm >= 13 * 60 + 30) & (hm < 16 * 60)).astype(int)  # 08:30-11:00 NY
        df["kz_london_close"] = ((h >= 15) & (h < 17)).astype(int)  # 10:00-12:00 NY
        df["kz_ny_pm"] = ((hm >= 18 * 60 + 30) & (hm < 20 * 60)).astype(int)  # 01:30-03:00 PM NY
        # Silver Bullet: نافذة ساعة واحدة بالظبط — أشهر setup توقيتي في ICT
        df["kz_silver_bullet_london"] = (h == 8).astype(int)        # 03:00-04:00 NY
        df["kz_silver_bullet_am"] = (h == 15).astype(int)           # 10:00-11:00 NY
        df["kz_silver_bullet_pm"] = (h == 19).astype(int)           # 02:00-03:00 PM NY
        df["in_any_killzone"] = ((df["kz_london_open"] + df["kz_ny_am"] +
                                  df["kz_london_close"] + df["kz_ny_pm"]) > 0).astype(int)

        # ── لحظات الفتح المرجعية ──
        df["is_midnight_open"] = (h == 0).astype(int)               # 00:00 UTC ≈ يوم تداول جديد
        df["is_0830_open"] = ((h == 13) & (m < 30)).astype(int)     # 08:30 NY (بيانات اقتصادية)
        df["is_0930_open"] = (h == 14).astype(int)                  # 09:30 NY (فتح البورصة)
        # الأسبوع: ICT بتعتبر الثلاثاء/الأربعاء أكثر الأيام احتمالاً لقمة/قاع الأسبوع
        dow = df["datetime"].dt.dayofweek
        df["is_tuesday"] = (dow == 1).astype(int)
        df["is_wednesday"] = (dow == 2).astype(int)
        df["is_midweek_reversal_day"] = ((dow == 1) | (dow == 2)).astype(int)
        # موقع الشمعة داخل اليوم/الأسبوع (0→1) — الوقت كفيتشور مستمر
        df["day_progress"] = hm / (24 * 60)
        df["week_progress"] = (dow + df["day_progress"]) / 7.0
        return df

    # ══════════════════════════════════════════════════════
    # 2) المستويات المرجعية: PDH/PDL, PWH/PWL, الفتحات
    # ══════════════════════════════════════════════════════
    def add_reference_levels(self, df):
        """
        كل مستوى هنا "سيولة معروفة" — الوقفات بتتحط فوق PDH وتحت PDL
        بشكل شبه آلي، فالسعر بينجذب ليها. المستويات كلها بتتحسب من
        الفترة **السابقة** المكتملة بس (shift) — مفيش أي lookahead.
        """
        df = df.copy()
        c = df["close"]
        day = df["datetime"].dt.date
        week = df["datetime"].dt.to_period("W").astype(str)

        daily = df.groupby(day).agg(dh=("high", "max"), dl=("low", "min"),
                                    do=("open", "first"), dc=("close", "last"))
        prev_daily = daily.shift(1)
        df["pdh"] = day.map(prev_daily["dh"]).astype(float)
        df["pdl"] = day.map(prev_daily["dl"]).astype(float)
        df["pdc"] = day.map(prev_daily["dc"]).astype(float)
        df["daily_open"] = day.map(daily["do"]).astype(float)

        weekly = df.groupby(week).agg(wh=("high", "max"), wl=("low", "min"),
                                      wo=("open", "first"), wc=("close", "last"))
        prev_weekly = weekly.shift(1)
        df["pwh"] = week.map(prev_weekly["wh"]).astype(float)
        df["pwl"] = week.map(prev_weekly["wl"]).astype(float)
        df["weekly_open"] = week.map(weekly["wo"]).astype(float)

        for name in ("pdh", "pdl", "pwh", "pwl", "daily_open", "weekly_open", "pdc"):
            df[f"dist_to_{name}"] = (df[name] - c) / (c + 1e-9)
        # فوق فتح اليوم/الأسبوع = انحياز صاعد داخل الفترة (قاعدة ICT مباشرة)
        df["above_daily_open"] = (c > df["daily_open"]).astype(int)
        df["above_weekly_open"] = (c > df["weekly_open"]).astype(int)

        # ── هل تم اصطياد سيولة PDH/PDL فعلاً؟ (اختراق بالفتيل ثم إغلاق راجع) ──
        df["pdh_raided"] = ((df["high"] > df["pdh"]) & (c < df["pdh"])).astype(int)
        df["pdl_raided"] = ((df["low"] < df["pdl"]) & (c > df["pdl"])).astype(int)
        df["pwh_raided"] = ((df["high"] > df["pwh"]) & (c < df["pwh"])).astype(int)
        df["pwl_raided"] = ((df["low"] < df["pwl"]) & (c > df["pwl"])).astype(int)
        # اختراق مؤكد بالإغلاق (مش صيد) — معناه استمرار مش انعكاس
        df["pdh_broken"] = (c > df["pdh"]).astype(int)
        df["pdl_broken"] = (c < df["pdl"]).astype(int)

        # ── NDOG / NWOG: فجوة فتح اليوم/الأسبوع + الـ CE (منتصفها) ──
        # ICT بتعتبر منتصف الفجوة (Consequent Encroachment) أهم من حدودها.
        prev_close_day = day.map(prev_daily["dc"]).astype(float)
        ndog_top = pd.concat([df["daily_open"], prev_close_day], axis=1).max(axis=1)
        ndog_bot = pd.concat([df["daily_open"], prev_close_day], axis=1).min(axis=1)
        df["ndog_size_atr"] = ((ndog_top - ndog_bot) / (df["atr"] + 1e-9)).fillna(0).clip(0, 10)
        df["ndog_ce"] = (ndog_top + ndog_bot) / 2
        df["dist_to_ndog_ce"] = ((df["ndog_ce"] - c) / (c + 1e-9)).fillna(0)
        df["inside_ndog"] = ((c <= ndog_top) & (c >= ndog_bot)).astype(int)

        prev_close_week = week.map(prev_weekly["wc"]).astype(float)
        nwog_top = pd.concat([df["weekly_open"], prev_close_week], axis=1).max(axis=1)
        nwog_bot = pd.concat([df["weekly_open"], prev_close_week], axis=1).min(axis=1)
        df["nwog_ce"] = (nwog_top + nwog_bot) / 2
        df["dist_to_nwog_ce"] = ((df["nwog_ce"] - c) / (c + 1e-9)).fillna(0)
        df["inside_nwog"] = ((c <= nwog_top) & (c >= nwog_bot)).astype(int)

        # ── IPDA Data Ranges: نطاقات 20/40/60 يوم اللي الخوارزمية
        #     (حسب ICT) بتشتغل بينها — موقع السعر داخلها انحياز مباشر ──
        # عدد الشمعات في اليوم بيتحسب من المسافة الزمنية بين الشمعات نفسها
        # (الوسيط) — مش من طول الداتافريم. ده مهم جداً: لو حسبناه من طول
        # الداتا، نفس الشمعة هتاخد قيم فيتشور مختلفة حسب حجم التاريخ
        # المحمّل وقتها، فالموديل يتدرب على تعريف ويشتغل لايف على تعريف تاني.
        bar_seconds = df["datetime"].diff().dt.total_seconds().median()
        if not bar_seconds or np.isnan(bar_seconds) or bar_seconds <= 0:
            bar_seconds = 3600.0
        bars_per_day = max(1, int(round(86400.0 / bar_seconds)))
        for d in (20, 40, 60):
            w = max(5, min(bars_per_day * d, 400))
            hi = df["high"].rolling(w, min_periods=5).max()
            lo = df["low"].rolling(w, min_periods=5).min()
            df[f"ipda_{d}d_position"] = ((c - lo) / (hi - lo + 1e-9)).clip(0, 1)
            df[f"ipda_{d}d_premium"] = (df[f"ipda_{d}d_position"] > 0.5).astype(int)
        return df

    # ══════════════════════════════════════════════════════
    # 3) Power of 3: تجميع → تلاعب (Judas) → توزيع
    # ══════════════════════════════════════════════════════
    def add_power_of_three(self, df):
        """
        نموذج ICT الأشهر: السوق بيجمّع في نطاق ضيق (آسيا)، بعدين بيعمل
        حركة كاذبة عكس الاتجاه الحقيقي لصيد الوقفات (Judas Swing عند فتح
        لندن/نيويورك)، وبعدها بس بيبدأ التوزيع في الاتجاه الحقيقي.
        """
        df = df.copy()
        c = df["close"]
        day = df["datetime"].dt.date

        # ── نطاق آسيا (التجميع) — بيتحسب من شموع آسيا المكتملة فقط ──
        asia_mask = df["kz_asian"] == 1
        tmp = df.assign(_d=day)
        asia_high = tmp[asia_mask].groupby("_d")["high"].max()
        asia_low = tmp[asia_mask].groupby("_d")["low"].min()
        df["asian_high"] = day.map(asia_high).astype(float)
        df["asian_low"] = day.map(asia_low).astype(float)
        df["asian_range_atr"] = ((df["asian_high"] - df["asian_low"]) /
                                 (df["atr"] + 1e-9)).fillna(0).clip(0, 20)
        df["asian_mid"] = (df["asian_high"] + df["asian_low"]) / 2
        df["dist_to_asian_high"] = ((df["asian_high"] - c) / (c + 1e-9)).fillna(0)
        df["dist_to_asian_low"] = ((c - df["asian_low"]) / (c + 1e-9)).fillna(0)
        df["above_asian_range"] = (c > df["asian_high"]).astype(int)
        df["below_asian_range"] = (c < df["asian_low"]).astype(int)
        # نطاق ضيق = تجميع نظيف = احتمال أعلى لحركة قوية بعديه
        df["tight_accumulation"] = (df["asian_range_atr"] < 3).astype(int)

        # ── Judas Swing: اختراق نطاق آسيا بالفتيل عند فتح لندن/نيويورك
        #     ثم الإغلاق راجع جوه النطاق = الحركة كانت فخ ──
        post_asia = ((df["kz_london_open"] == 1) | (df["kz_ny_am"] == 1)).astype(int)
        df["judas_bearish"] = (
            (post_asia == 1) & (df["high"] > df["asian_high"]) & (c < df["asian_high"])
        ).astype(int)   # صيد سيولة فوق → الاتجاه الحقيقي هابط
        df["judas_bullish"] = (
            (post_asia == 1) & (df["low"] < df["asian_low"]) & (c > df["asian_low"])
        ).astype(int)   # صيد سيولة تحت → الاتجاه الحقيقي صاعد
        # فضل أثر الـ Judas شغال باقي اليوم (مش شمعة واحدة بس)
        df["judas_bull_today"] = df.groupby(day)["judas_bullish"].cummax()
        df["judas_bear_today"] = df.groupby(day)["judas_bearish"].cummax()

        # ── مرحلة التوزيع: بعد الـ Judas، حركة إزاحة في الاتجاه المعاكس ──
        disp_bull = ((df["close"] > df["open"]) &
                     (df["body_size"] > 1.5 * df["atr"])).astype(int)
        disp_bear = ((df["close"] < df["open"]) &
                     (df["body_size"] > 1.5 * df["atr"])).astype(int)
        df["po3_bullish"] = (df["judas_bull_today"] * disp_bull).astype(int)
        df["po3_bearish"] = (df["judas_bear_today"] * disp_bear).astype(int)

        # ── إسقاطات الانحراف المعياري لساق التلاعب (Standard Deviation
        #     Projections) — ICT بتستهدف -2 / -2.5 / -4 من ساق الـ Judas ──
        leg = (df["asian_high"] - df["asian_low"]).abs()
        for sd in (2.0, 2.5, 4.0):
            proj_up = df["asian_high"] + sd * leg
            proj_dn = df["asian_low"] - sd * leg
            tag = str(sd).replace(".", "_")
            df[f"dist_to_sd{tag}_up"] = ((proj_up - c) / (c + 1e-9)).fillna(0).clip(-5, 5)
            df[f"dist_to_sd{tag}_dn"] = ((c - proj_dn) / (c + 1e-9)).fillna(0).clip(-5, 5)
        return df

    # ══════════════════════════════════════════════════════
    # 4) هيكل السوق ICT: MSS بإزاحة حقيقية + BOS
    # ══════════════════════════════════════════════════════
    def add_market_structure(self, df):
        """
        الفرق الجوهري في ICT عن الكسر العادي: الـ MSS (Market Structure
        Shift) مش مجرد إغلاق فوق قمة — لازم يكون بـ **إزاحة** (شمعة جسمها
        أكبر من 1.5×ATR) وبيسيب FVG وراه. كسر بدون إزاحة = كسر ضعيف
        (على الأرجح صيد سيولة مش تغيير اتجاه).
        """
        df = df.copy()
        c = df["close"]
        prev_sw_high = df["last_swing_high"].shift(1)
        prev_sw_low = df["last_swing_low"].shift(1)

        df["bos_up"] = (c > prev_sw_high).astype(int)
        df["bos_down"] = (c < prev_sw_low).astype(int)

        # ── الإزاحة (Displacement) ──
        df["displacement"] = (df["body_size"] > 1.5 * df["atr"]).astype(int)
        df["displacement_bullish"] = (df["displacement"] & (c > df["open"])).astype(int)
        df["displacement_bearish"] = (df["displacement"] & (c < df["open"])).astype(int)
        df["displacement_strength"] = (df["body_size"] / (df["atr"] + 1e-9)).clip(0, 5)

        # ── MSS الحقيقي = كسر + إزاحة في نفس الاتجاه ──
        df["mss_bullish"] = (df["bos_up"] & df["displacement_bullish"]).astype(int)
        df["mss_bearish"] = (df["bos_down"] & df["displacement_bearish"]).astype(int)
        df["weak_break_up"] = (df["bos_up"] & (df["displacement_bullish"] == 0)).astype(int)
        df["weak_break_down"] = (df["bos_down"] & (df["displacement_bearish"] == 0)).astype(int)

        # ── تتبع الاتجاه الحالي ──
        structure = np.zeros(len(df), dtype=int)
        cur = 0
        bu, bd = df["bos_up"].values, df["bos_down"].values
        for i in range(len(df)):
            if bu[i] == 1:
                cur = 1
            elif bd[i] == 1:
                cur = -1
            structure[i] = cur
        df["market_structure_trend"] = structure
        df["trend_state"] = structure

        prev_trend = pd.Series(structure, index=df.index).shift(1).fillna(0)
        df["choch_bullish"] = ((df["bos_up"] == 1) & (prev_trend == -1)).astype(int)
        df["choch_bearish"] = ((df["bos_down"] == 1) & (prev_trend == 1)).astype(int)
        # عمر الاتجاه الحالي: اتجاه لسه بادئ ≠ اتجاه مستهلك
        chg = (pd.Series(structure, index=df.index) !=
               pd.Series(structure, index=df.index).shift(1)).cumsum()
        df["structure_age"] = df.groupby(chg).cumcount()
        df["structure_age_norm"] = (df["structure_age"] / 50.0).clip(0, 1)
        return df

    # ══════════════════════════════════════════════════════
    # 5) عائلة الـ FVG: FVG / IFVG / BPR / CE / Volume Imbalance
    # ══════════════════════════════════════════════════════
    def add_fvg_family(self, df):
        """
        الفجوة السعرية (اختلال في التوازن) هي وحدة البناء الأساسية في ICT.
        بنتتبع لكل فجوة: حدودها، منتصفها (CE — نقطة الدخول المفضلة عند ICT
        بدل حافة الفجوة)، نسبة امتلائها، وهل انقلبت (IFVG) لما السعر
        اخترقها بالكامل فبقت تشتغل عكس اتجاهها الأصلي.
        """
        df = df.copy()
        h, l, c, o = (df["high"].values, df["low"].values,
                      df["close"].values, df["open"].values)
        atr = df["atr"].values
        n = len(df)

        bull_top = np.full(n, np.nan); bull_bot = np.full(n, np.nan)
        bear_top = np.full(n, np.nan); bear_bot = np.full(n, np.nan)
        bull_q = np.full(n, np.nan); bear_q = np.full(n, np.nan)
        bull_age = np.full(n, np.nan); bear_age = np.full(n, np.nan)
        ifvg_bull = np.zeros(n, dtype=int); ifvg_bear = np.zeros(n, dtype=int)
        fvg_bull_flag = np.zeros(n, dtype=int); fvg_bear_flag = np.zeros(n, dtype=int)
        bpr = np.zeros(n, dtype=int)
        bpr_top = np.full(n, np.nan); bpr_bot = np.full(n, np.nan)

        cbt = cbb = cet = ceb = np.nan      # حدود آخر فجوة صاعدة/هابطة
        cbq = ceq = np.nan
        cb_at = ce_at = None
        cb_inverted = ce_inverted = 0

        for i in range(2, n):
            a = atr[i] if (not np.isnan(atr[i]) and atr[i] > 0) else np.nan

            # فجوة صاعدة: قاع الشمعة الحالية فوق قمة شمعة i-2
            if l[i] > h[i - 2]:
                fvg_bull_flag[i] = 1
                new_top, new_bot = l[i], h[i - 2]
                # BPR: الفجوة الجديدة بتتداخل مع فجوة هابطة قائمة =
                # منطقة توازن مزدوجة، أقوى بكتير من فجوة مفردة
                if not np.isnan(cet) and not (new_bot > cet or new_top < ceb):
                    bpr[i] = 1
                    bpr_top[i] = min(new_top, cet)
                    bpr_bot[i] = max(new_bot, ceb)
                cbt, cbb, cb_at, cb_inverted = new_top, new_bot, i, 0
                if not np.isnan(a):
                    gap_atr = (new_top - new_bot) / a
                    origin_body = abs(c[i - 1] - o[i - 1])
                    disp_origin = 1.0 if origin_body > 1.5 * a else 0.5
                    cbq = min(gap_atr, 2.0) / 2.0 * disp_origin

            # فجوة هابطة
            if h[i] < l[i - 2]:
                fvg_bear_flag[i] = 1
                new_top, new_bot = l[i - 2], h[i]
                if not np.isnan(cbt) and not (new_bot > cbt or new_top < cbb):
                    bpr[i] = 1
                    bpr_top[i] = min(new_top, cbt)
                    bpr_bot[i] = max(new_bot, cbb)
                cet, ceb, ce_at, ce_inverted = new_top, new_bot, i, 0
                if not np.isnan(a):
                    gap_atr = (new_top - new_bot) / a
                    origin_body = abs(c[i - 1] - o[i - 1])
                    disp_origin = 1.0 if origin_body > 1.5 * a else 0.5
                    ceq = min(gap_atr, 2.0) / 2.0 * disp_origin

            # ── الانقلاب (IFVG): السعر قفل تحت فجوة صاعدة بالكامل →
            #     الفجوة الصاعدة بقت مقاومة بدل دعم (والعكس) ──
            if not np.isnan(cbb) and c[i] < cbb:
                cb_inverted = 1
            if not np.isnan(cet) and c[i] > cet:
                ce_inverted = 1

            bull_top[i], bull_bot[i], bull_q[i] = cbt, cbb, cbq
            bear_top[i], bear_bot[i], bear_q[i] = cet, ceb, ceq
            bull_age[i] = (i - cb_at) if cb_at is not None else np.nan
            bear_age[i] = (i - ce_at) if ce_at is not None else np.nan
            ifvg_bull[i] = ce_inverted   # فجوة هابطة انقلبت = إشارة صاعدة
            ifvg_bear[i] = cb_inverted   # فجوة صاعدة انقلبت = إشارة هابطة

        c_s = df["close"]
        df["fvg_bullish"] = fvg_bull_flag
        df["fvg_bearish"] = fvg_bear_flag
        df["bull_fvg_top"] = bull_top
        df["bull_fvg_bot"] = bull_bot
        df["bear_fvg_top"] = bear_top
        df["bear_fvg_bot"] = bear_bot

        # ── Consequent Encroachment: منتصف الفجوة بالظبط — نقطة الدخول
        #     المفضلة عند ICT (أدق من حافة الفجوة) ──
        df["bull_fvg_ce"] = (df["bull_fvg_top"] + df["bull_fvg_bot"]) / 2
        df["bear_fvg_ce"] = (df["bear_fvg_top"] + df["bear_fvg_bot"]) / 2
        df["dist_to_bull_fvg_ce"] = ((df["bull_fvg_ce"] - c_s) / (c_s + 1e-9)).fillna(0)
        df["dist_to_bear_fvg_ce"] = ((df["bear_fvg_ce"] - c_s) / (c_s + 1e-9)).fillna(0)
        df["at_bull_fvg_ce"] = ((c_s - df["bull_fvg_ce"]).abs() < 0.25 * df["atr"]).astype(int)
        df["at_bear_fvg_ce"] = ((c_s - df["bear_fvg_ce"]).abs() < 0.25 * df["atr"]).astype(int)

        bull_range = (df["bull_fvg_top"] - df["bull_fvg_bot"]).replace(0, np.nan)
        bear_range = (df["bear_fvg_top"] - df["bear_fvg_bot"]).replace(0, np.nan)
        df["bull_fvg_fill_pct"] = ((df["bull_fvg_top"] - c_s) / bull_range).clip(0, 1).fillna(0)
        df["bear_fvg_fill_pct"] = ((c_s - df["bear_fvg_bot"]) / bear_range).clip(0, 1).fillna(0)
        df["inside_bull_fvg"] = ((c_s <= df["bull_fvg_top"]) &
                                 (c_s >= df["bull_fvg_bot"])).astype(int)
        df["inside_bear_fvg"] = ((c_s <= df["bear_fvg_top"]) &
                                 (c_s >= df["bear_fvg_bot"])).astype(int)

        bull_age_s = pd.Series(bull_age, index=df.index).fillna(999)
        bear_age_s = pd.Series(bear_age, index=df.index).fillna(999)
        df["bull_fvg_freshness"] = np.exp(-bull_age_s / 20.0)
        df["bear_fvg_freshness"] = np.exp(-bear_age_s / 20.0)
        df["fvg_bull_quality"] = (pd.Series(bull_q, index=df.index).fillna(0) *
                                  (1 - df["bull_fvg_fill_pct"]) *
                                  df["bull_fvg_freshness"]).clip(0, 1)
        df["fvg_bear_quality"] = (pd.Series(bear_q, index=df.index).fillna(0) *
                                  (1 - df["bear_fvg_fill_pct"]) *
                                  df["bear_fvg_freshness"]).clip(0, 1)

        df["ifvg_bullish"] = ifvg_bull
        df["ifvg_bearish"] = ifvg_bear
        df["bpr_formed"] = bpr
        bpr_t = pd.Series(bpr_top, index=df.index).ffill()
        bpr_b = pd.Series(bpr_bot, index=df.index).ffill()
        df["inside_bpr"] = ((c_s <= bpr_t) & (c_s >= bpr_b)).astype(int)
        df["dist_to_bpr"] = (((bpr_t + bpr_b) / 2 - c_s) / (c_s + 1e-9)).fillna(0)

        # ── Volume Imbalance: فجوة بين جسمين متتاليين (بدون فجوة فتيل) —
        #     اختلال أصغر من FVG لكنه برضه بينجذبله السعر ──
        prev_c, prev_o = df["close"].shift(1), df["open"].shift(1)
        df["volume_imbalance_bull"] = ((df["open"] > prev_c) & (df["low"] <= prev_c)).astype(int)
        df["volume_imbalance_bear"] = ((df["open"] < prev_c) & (df["high"] >= prev_c)).astype(int)
        # Opening Gap: فجوة كاملة بين إغلاق وفتح (شائعة بعد الويكند)
        df["opening_gap_atr"] = ((df["open"] - prev_c) / (df["atr"] + 1e-9)).fillna(0).clip(-5, 5)
        return df

    # ══════════════════════════════════════════════════════
    # 6) Order Flow: OB / Propulsion / Rejection / Breaker / Vacuum
    # ══════════════════════════════════════════════════════
    def add_order_flow_blocks(self, df, max_lookback=6):
        df = df.copy()
        o, c, h, l = (df["open"].values, df["close"].values,
                      df["high"].values, df["low"].values)
        atr = df["atr"].values
        mss_up = df["mss_bullish"].values
        mss_dn = df["mss_bearish"].values
        n = len(df)

        bull_top = np.full(n, np.nan); bull_bot = np.full(n, np.nan)
        bear_top = np.full(n, np.nan); bear_bot = np.full(n, np.nan)
        bull_mit = np.zeros(n, dtype=int); bear_mit = np.zeros(n, dtype=int)
        # حالة اللمس *قبل* الشمعة الحالية — دي اللي بتحدد هل الـ OB كان
        # لسه طازج لما السعر دخله دلوقتي. لو استخدمنا الحالة بعد التحديث،
        # أي دخول للسعر جوه الـ OB بيعلّمه "ملموس" في نفس اللحظة، فعلم
        # "السعر جوه OB طازج" مكانش هيتحقق ولا مرة واحدة أبداً.
        bull_mit_prev = np.zeros(n, dtype=int); bear_mit_prev = np.zeros(n, dtype=int)
        bull_brk = np.zeros(n, dtype=int); bear_brk = np.zeros(n, dtype=int)
        bull_brk_str = np.full(n, 0.0); bear_brk_str = np.full(n, 0.0)
        bull_age = np.full(n, np.nan); bear_age = np.full(n, np.nan)

        cbt = cbb = cet = ceb = np.nan
        cb_mit = ce_mit = False
        cb_brk = ce_brk = False
        cb_at = ce_at = None
        cb_bs = ce_bs = 0.0

        for i in range(1, n):
            a = atr[i] if (not np.isnan(atr[i]) and atr[i] > 0) else np.nan

            # ── Order Block صاعد: آخر شمعة هابطة قبل الـ MSS الصاعد ──
            if mss_up[i] == 1:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] < o[j]:
                        cbt, cbb = h[j], l[j]
                        cb_mit, cb_brk, cb_at, cb_bs = False, False, i, 0.0
                        break
                    if c[j] > o[j] and back > 1:
                        break
            if mss_dn[i] == 1:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0:
                        break
                    if c[j] > o[j]:
                        cet, ceb = h[j], l[j]
                        ce_mit, ce_brk, ce_at, ce_bs = False, False, i, 0.0
                        break
                    if c[j] < o[j] and back > 1:
                        break

            # اللمس بيتحسب من الشمعة اللي **بعد** التكوين بس. شمعة الإزاحة
            # اللي كوّنت الـ OB بتكون طالعة من جواه أصلاً، فلو حسبناها لمسة
            # هيبقى كل OB "ملموس" لحظة ولادته وميعتبرش طازج ولا مرة.
            bull_mit_prev[i], bear_mit_prev[i] = int(cb_mit), int(ce_mit)
            if (cb_at is not None and i > cb_at and not np.isnan(cbb)
                    and l[i] <= cbt and not cb_mit):
                cb_mit = True
            if (ce_at is not None and i > ce_at and not np.isnan(cet)
                    and h[i] >= ceb and not ce_mit):
                ce_mit = True

            # ── Breaker: OB اتلمس وبعدين السعر قفل بره حدوده تماماً ──
            if cb_mit and not np.isnan(cbb) and c[i] < cbb:
                cb_brk = True
                if not np.isnan(a):
                    cb_bs = min((cbb - c[i]) / a, 3.0) / 3.0
            if ce_mit and not np.isnan(cet) and c[i] > cet:
                ce_brk = True
                if not np.isnan(a):
                    ce_bs = min((c[i] - cet) / a, 3.0) / 3.0

            bull_top[i], bull_bot[i] = cbt, cbb
            bear_top[i], bear_bot[i] = cet, ceb
            bull_mit[i], bear_mit[i] = int(cb_mit), int(ce_mit)
            bull_brk[i], bear_brk[i] = int(cb_brk), int(ce_brk)
            bull_brk_str[i], bear_brk_str[i] = cb_bs, ce_bs
            bull_age[i] = (i - cb_at) if cb_at is not None else np.nan
            bear_age[i] = (i - ce_at) if ce_at is not None else np.nan

        c_s = df["close"]
        df["bull_ob_top"], df["bull_ob_bot"] = bull_top, bull_bot
        df["bear_ob_top"], df["bear_ob_bot"] = bear_top, bear_bot
        df["dist_to_bull_ob"] = ((c_s - df["bull_ob_bot"]) / (c_s + 1e-9)).fillna(0)
        df["dist_to_bear_ob"] = ((df["bear_ob_top"] - c_s) / (c_s + 1e-9)).fillna(0)
        df["bull_ob_mitigated"], df["bear_ob_mitigated"] = bull_mit, bear_mit
        # لمسة أولى لـ OB طازج (أقوى إعداد) — بنقارن بحالة اللمس قبل الشمعة
        df["price_inside_bull_ob"] = ((c_s <= df["bull_ob_top"]) &
                                      (c_s >= df["bull_ob_bot"]) &
                                      (bull_mit_prev == 0)).astype(int)
        df["price_inside_bear_ob"] = ((c_s <= df["bear_ob_top"]) &
                                      (c_s >= df["bear_ob_bot"]) &
                                      (bear_mit_prev == 0)).astype(int)
        df["in_mitigation_zone_bull"] = ((c_s <= df["bull_ob_top"]) &
                                         (c_s >= df["bull_ob_bot"]) & (bull_mit == 1)).astype(int)
        df["in_mitigation_zone_bear"] = ((c_s <= df["bear_ob_top"]) &
                                         (c_s >= df["bear_ob_bot"]) & (bear_mit == 1)).astype(int)
        df["bull_breaker_block"], df["bear_breaker_block"] = bull_brk, bear_brk
        df["bull_breaker_strength"] = bull_brk_str
        df["bear_breaker_strength"] = bear_brk_str
        ob_bull_age = pd.Series(bull_age, index=df.index).fillna(999)
        ob_bear_age = pd.Series(bear_age, index=df.index).fillna(999)
        df["bull_ob_freshness"] = np.exp(-ob_bull_age / 20.0)
        df["bear_ob_freshness"] = np.exp(-ob_bear_age / 20.0)

        # ── Rejection Block: زي الـ OB بس حدوده الفتايل مش الأجسام —
        #     بيستخدم لما الرفض يكون واضح في الفتيل (سعر اتصاد بعنف) ──
        big_upper = df["upper_wick"] > 1.0 * df["atr"]
        big_lower = df["lower_wick"] > 1.0 * df["atr"]
        df["rejection_block_bear"] = (big_upper & (df["upper_wick_pct"] > 0.5)).astype(int)
        df["rejection_block_bull"] = (big_lower & (df["lower_wick_pct"] > 0.5)).astype(int)
        rb_bull_lvl = df["low"].where(df["rejection_block_bull"] == 1).ffill()
        rb_bear_lvl = df["high"].where(df["rejection_block_bear"] == 1).ffill()
        df["dist_to_rejection_bull"] = ((c_s - rb_bull_lvl) / (c_s + 1e-9)).fillna(0)
        df["dist_to_rejection_bear"] = ((rb_bear_lvl - c_s) / (c_s + 1e-9)).fillna(0)

        # ── Propulsion Block: شمعة بتفتح جوه OB سابق وبتدفع منه بقوة —
        #     تأكيد إن الـ OB لسه فعّال ومحمي ──
        df["propulsion_bull"] = ((df["open"] <= df["bull_ob_top"]) &
                                 (df["open"] >= df["bull_ob_bot"]) &
                                 (df["close"] > df["bull_ob_top"])).astype(int)
        df["propulsion_bear"] = ((df["open"] <= df["bear_ob_top"]) &
                                 (df["open"] >= df["bear_ob_bot"]) &
                                 (df["close"] < df["bear_ob_bot"])).astype(int)

        # ── Vacuum Block / Liquidity Void: مدى ضخم اتقطع بسرعة بدون تداول ──
        df["vacuum_block"] = (df["candle_range"] > 2.5 * df["atr"]).astype(int)
        df["vacuum_strength"] = (df["range_atr"] / 2.5).clip(0, 3)
        vac_top = df["high"].where(df["vacuum_block"] == 1).ffill()
        vac_bot = df["low"].where(df["vacuum_block"] == 1).ffill()
        df["dist_to_vacuum_mid"] = (((vac_top + vac_bot) / 2 - c_s) / (c_s + 1e-9)).fillna(0)

        # ── Unicorn Model: تداخل Breaker مع FVG في نفس المنطقة —
        #     أعلى احتمالية setup في منهجية ICT الحديثة ──
        df["unicorn_bull"] = ((df["bear_breaker_block"] == 1) &
                              (df["inside_bull_fvg"] == 1)).astype(int)
        df["unicorn_bear"] = ((df["bull_breaker_block"] == 1) &
                              (df["inside_bear_fvg"] == 1)).astype(int)
        return df

    # ══════════════════════════════════════════════════════
    # 7) السيولة: BSL/SSL، Turtle Soup، Stop Runs
    # ══════════════════════════════════════════════════════
    def add_liquidity_model(self, df, eq_tol=0.0012, lookback=20):
        df = df.copy()
        h, l, c = df["high"], df["low"], df["close"]

        roll_high = h.rolling(lookback, min_periods=5).max()
        roll_low = l.rolling(lookback, min_periods=5).min()
        prev_rh, prev_rl = roll_high.shift(1), roll_low.shift(1)

        # ── برك السيولة: قمم/قيعان متساوية = وقفات متكدسة ──
        df["equal_highs"] = ((roll_high - h).abs() / (c + 1e-9) < eq_tol).astype(int)
        df["equal_lows"] = ((roll_low - l).abs() / (c + 1e-9) < eq_tol).astype(int)
        df["bsl_distance"] = (roll_high - c) / (c + 1e-9)   # Buy-Side Liquidity فوق
        df["ssl_distance"] = (c - roll_low) / (c + 1e-9)    # Sell-Side Liquidity تحت
        # السعر بينجذب لأقرب بركة سيولة — أي واحدة أقرب دلوقتي؟
        df["nearest_liquidity_side"] = np.where(
            df["bsl_distance"] < df["ssl_distance"], 1, -1)

        # ── Stop Run / Purge: اختراق بالفتيل ثم إغلاق راجع ──
        df["stop_run_up"] = ((h > prev_rh) & (c < prev_rh)).astype(int)
        df["stop_run_down"] = ((l < prev_rl) & (c > prev_rl)).astype(int)
        atr_safe = df["atr"].replace(0, np.nan)
        df["purge_up_strength"] = (df["stop_run_up"] *
                                   (df["upper_wick"] / atr_safe).fillna(0)).clip(0, 3)
        df["purge_down_strength"] = (df["stop_run_down"] *
                                     (df["lower_wick"] / atr_safe).fillna(0)).clip(0, 3)

        # ── Turtle Soup: كسر كاذب لأعلى/أدنى 20 شمعة يرجع جوه النطاق
        #     خلال شمعتين — أقدم setup انعكاسي في ICT ──
        broke_high = (h > prev_rh).astype(int)
        broke_low = (l < prev_rl).astype(int)
        back_inside_high = (c < prev_rh).astype(int)
        back_inside_low = (c > prev_rl).astype(int)
        df["turtle_soup_sell"] = (
            (broke_high.rolling(2, min_periods=1).max() == 1) & (back_inside_high == 1)
        ).astype(int)
        df["turtle_soup_buy"] = (
            (broke_low.rolling(2, min_periods=1).max() == 1) & (back_inside_low == 1)
        ).astype(int)

        # ── تأكيد صيد السيولة: الصيد لوحده ضجيج، التأكيد إن MSS أو إزاحة
        #     بتتبعه خلال 3 شمعات ──
        run_dn_recent = df["stop_run_down"].rolling(3, min_periods=1).max()
        run_up_recent = df["stop_run_up"].rolling(3, min_periods=1).max()
        df["liquidity_grab_confirmed_bull"] = (
            (run_dn_recent == 1) &
            ((df["mss_bullish"] == 1) | (df["displacement_bullish"] == 1))
        ).astype(int)
        df["liquidity_grab_confirmed_bear"] = (
            (run_up_recent == 1) &
            ((df["mss_bearish"] == 1) | (df["displacement_bearish"] == 1))
        ).astype(int)
        return df

    # ══════════════════════════════════════════════════════
    # 8) Premium / Discount / OTE
    # ══════════════════════════════════════════════════════
    def add_premium_discount_ote(self, df):
        df = df.copy()
        c = df["close"]
        rng = (df["last_swing_high"] - df["last_swing_low"]).replace(0, np.nan)
        pos = (c - df["last_swing_low"]) / rng
        df["pd_position"] = pos.clip(0, 1).fillna(0.5)
        df["is_premium"] = (df["pd_position"] > 0.5).astype(int)
        df["is_discount"] = (df["pd_position"] <= 0.5).astype(int)
        df["dist_to_equilibrium"] = (df["pd_position"] - 0.5).abs()

        # OTE عند ICT = 62% - 79% من الساق (والـ 70.5% هي "النقطة الحلوة")
        df["in_ote_bullish"] = ((df["pd_position"] >= 0.21) &
                                (df["pd_position"] <= 0.38)).astype(int)
        df["in_ote_bearish"] = ((df["pd_position"] >= 0.62) &
                                (df["pd_position"] <= 0.79)).astype(int)
        df["at_ote_sweet_spot_bull"] = ((df["pd_position"] - 0.295).abs() < 0.03).astype(int)
        df["at_ote_sweet_spot_bear"] = ((df["pd_position"] - 0.705).abs() < 0.03).astype(int)
        return df

    # ══════════════════════════════════════════════════════
    # 9) درجة التوافق ICT
    # ══════════════════════════════════════════════════════
    def add_confluence_score(self, df, has_real_volume=False):
        """
        الوزن الأكبر هنا للتوقيت (كيل زون) وللسيولة المؤكدة — لأن دول
        عمود منهجية ICT. نفس الـ setup بالظبط بيتحسب أضعف بكتير لو حصل
        بره أي كيل زون (السوق وقتها مش بيتحرك بأوامر مؤسساتية أصلاً).
        """
        df = df.copy()
        z = pd.Series(0.0, index=df.index)

        fvg_bull = df.get("fvg_bull_quality", z)
        fvg_bear = df.get("fvg_bear_quality", z)
        ob_bull = df["price_inside_bull_ob"] * df["bull_ob_freshness"]
        ob_bear = df["price_inside_bear_ob"] * df["bear_ob_freshness"]

        liq_bull = (0.5 * df["purge_down_strength"] / 3 +
                    0.3 * df["turtle_soup_buy"] +
                    0.2 * df["equal_lows"]).clip(0, 1)
        liq_bear = (0.5 * df["purge_up_strength"] / 3 +
                    0.3 * df["turtle_soup_sell"] +
                    0.2 * df["equal_highs"]).clip(0, 1)
        liq_bull = (liq_bull + 0.3 * df["liquidity_grab_confirmed_bull"]).clip(0, 1)
        liq_bear = (liq_bear + 0.3 * df["liquidity_grab_confirmed_bear"]).clip(0, 1)

        # مضاعف التوقيت: جوه كيل زون = وزن كامل، بره = 60% بس
        kz_mult = (0.6 + 0.4 * df["in_any_killzone"])
        sb_bonus = 0.1 * (df["kz_silver_bullet_am"] | df["kz_silver_bullet_pm"] |
                          df["kz_silver_bullet_london"]).astype(int)

        df["ict_confluence_bull"] = ((
            0.16 * fvg_bull
            + 0.16 * ob_bull
            + 0.18 * liq_bull
            + 0.10 * df["mss_bullish"]
            + 0.08 * df["in_ote_bullish"]
            + 0.07 * df["po3_bullish"]
            + 0.06 * df["ifvg_bullish"]
            + 0.05 * df["unicorn_bull"]
            + 0.05 * df["inside_bpr"]
            + 0.05 * df["propulsion_bull"]
            + 0.04 * df["above_daily_open"]
        ) * kz_mult + sb_bonus).clip(0, 1.5)

        df["ict_confluence_bear"] = ((
            0.16 * fvg_bear
            + 0.16 * ob_bear
            + 0.18 * liq_bear
            + 0.10 * df["mss_bearish"]
            + 0.08 * df["in_ote_bearish"]
            + 0.07 * df["po3_bearish"]
            + 0.06 * df["ifvg_bearish"]
            + 0.05 * df["unicorn_bear"]
            + 0.05 * df["inside_bpr"]
            + 0.05 * df["propulsion_bear"]
            + 0.04 * (1 - df["above_daily_open"])
        ) * kz_mult + sb_bonus).clip(0, 1.5)

        df["ict_confluence_net"] = df["ict_confluence_bull"] - df["ict_confluence_bear"]
        # بوابة الجودة نسبية (أقوى 10% من إعدادات آخر 200 شمعة) مش رقم
        # مطلق — نفس المنطق مطبّق في المدارس التلاتة عشان تفضل مقارنة
        df["ict_high_quality_bull"] = _adaptive_quality_gate(df["ict_confluence_bull"])
        df["ict_high_quality_bear"] = _adaptive_quality_gate(df["ict_confluence_bear"])
        df["ict_setup_rank_bull"] = df["ict_confluence_bull"].rolling(
            200, min_periods=50).rank(pct=True).fillna(0.5)
        df["ict_setup_rank_bear"] = df["ict_confluence_bear"].rolling(
            200, min_periods=50).rank(pct=True).fillna(0.5)
        return df

    # ══════════════════════════════════════════════════════
    # MAIN PIPELINE
    # ══════════════════════════════════════════════════════
    def create_features(self, df, config, shift=True):
        has_real_volume = bool(df["volume"].astype(float).sum() > 0) if "volume" in df.columns else False

        df = self.add_sessions(df)
        df = self.compute_base_indicators(df)
        df = self.add_volume_features(df)
        df = self.add_ict_time_windows(df)
        df = self.add_swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self.add_reference_levels(df)
        df = self.add_power_of_three(df)
        df = self.add_market_structure(df)
        df = self.add_fvg_family(df)
        df = self.add_order_flow_blocks(df)
        df = self.add_liquidity_model(df)
        df = self.add_premium_discount_ote(df)
        df = self.add_confluence_score(df, has_real_volume=has_real_volume)

        # الأعمدة الزمنية البحتة معروفة سلفاً — متتزاحش
        time_cols = [
            "kz_asian", "kz_london_open", "kz_ny_am", "kz_london_close", "kz_ny_pm",
            "kz_silver_bullet_london", "kz_silver_bullet_am", "kz_silver_bullet_pm",
            "in_any_killzone", "is_midnight_open", "is_0830_open", "is_0930_open",
            "is_tuesday", "is_wednesday", "is_midweek_reversal_day",
            "day_progress", "week_progress",
        ]
        return self._finalize(df, shift=shift, extra_no_shift=time_cols)

    def build(self, df, config):
        """alias موحّد يستخدمه ForexSignalEngine (نفس create_features)."""
        return self.create_features(df, config, shift=True)


_USDCAD_FE_OK = True  # الكلاسات مدموجة جوّه الملف



# ═══════════════════════════════════════════════════════════════
# USD/CHF (Swissy) FEATURE ENGINEERS  — Europe/SNB-dominant
# ───────────────────────────────────────────────────────────────
# كل كلاس بيرث الكلاس الأساسي الموجود ويـoverride الجلسات بجلسات CHF
# (Europe/زيورخ + SNB بدل London/Sydney). مطابقة لنوتبوكات التدريب:
#   USDCHF_Classic (v4) / USDCHF_technical (V8) / SMC_USDCHF / ICT_USDCHF
# ═══════════════════════════════════════════════════════════════

class ClassicFECHF(ClassicFEAUD):
    """Classic FE — USD/CHF (Swissy). Europe/SNB sessions (نفس تدريب v4)."""
    PIP = 0.0001

    def add_base_features(self, df):
        df = super().add_base_features(df)
        h = df['hour']
        df['is_asian']    = ((h >= 0) & (h < 7)).astype(float)
        df['is_european'] = ((h >= 7) & (h < 16)).astype(float)
        df['is_london']   = ((h >= 7) & (h <= 16)).astype(float)
        df['is_ny']       = ((h >= 13) & (h <= 21)).astype(float)
        df['is_overlap']  = (((h >= 13) & (h < 16))).astype(float)
        df['is_swiss_open'] = (h == 7).astype(float)
        df['is_swiss_data'] = ((h >= 6) & (h < 8)).astype(float)
        df['is_snb_window'] = ((h >= 7) & (h < 9)).astype(float)
        df['is_us_data']    = ((h >= 12) & (h < 14)).astype(float)
        df['is_snb_day']    = (df['dow'] == 3).astype(float)
        # neutralize AUD/GBP legacy placeholders (لو موجودة)
        for _c in ['is_rba_day', 'is_boe_day']:
            if _c in df.columns:
                df[_c] = 0.0
        return df


class FeatureEngineerCHF(_TechnicalFEBase):
    """Technical FE — USD/CHF (Swissy). Europe/SNB (نفس تدريب V8)."""
    PIP = 0.0001

    def add_time_features(self, df):
        df = df.copy()
        df['hour']        = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['month']       = df['datetime'].dt.month
        df['hour_sin']    = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos']    = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin']     = np.sin(2 * np.pi * df['day_of_week'] / 5)
        df['dow_cos']     = np.cos(2 * np.pi * df['day_of_week'] / 5)
        h = df['hour']
        df['is_european'] = ((h >= 7)  & (h < 16)).astype(int)
        df['is_london']   = ((h >= 7)  & (h < 16)).astype(int)
        df['is_ny']       = ((h >= 13) & (h < 21)).astype(int)
        df['is_overlap']  = ((h >= 13) & (h < 16)).astype(int)
        df['is_asia']     = ((h >= 0)  & (h < 7)).astype(int)
        df['is_sydney']   = ((h >= 22) | (h < 7)).astype(int)
        df['is_tokyo']    = ((h >= 0)  & (h < 9)).astype(int)
        df['is_swiss_open']    = (h == 7).astype(int)
        df['is_swiss_data_window'] = ((h >= 6) & (h < 8)).astype(int)
        df['is_snb_window']    = ((h >= 7) & (h < 9)).astype(int)
        df['is_eu_data_window'] = ((h >= 9) & (h < 10)).astype(int)
        df['is_us_data_window'] = ((h >= 12) & (h < 14)).astype(int)
        df['is_swissy_risky']  = (
            (h == 7) | ((h >= 6) & (h < 9)) | ((h >= 12) & (h < 14))
        ).astype(int)
        df['is_friday']   = (df['day_of_week'] == 4).astype(int)
        df['is_monday']   = (df['day_of_week'] == 0).astype(int)
        df['is_tuesday']  = (df['day_of_week'] == 1).astype(int)
        df['is_thursday'] = (df['day_of_week'] == 3).astype(int)
        df['session_momentum'] = (
            df['is_european']  * 2.5
            + df['is_ny']      * 2.5
            + df['is_overlap'] * 3.5
            + df['is_asia']    * 0.5
        )
        df['is_snb_risk']   = df['is_thursday'].astype(int)
        df['is_boe_risk']   = 0
        df['is_rba_risk']   = 0
        df['is_china_data'] = 0
        df['is_pre_news']   = (
            (h == 12) | (h == 13) | (h == 6) | (h == 7)
        ).astype(int)
        return df


class SMCFeatureEngineerCHF(SMCFeatureEngineerEUR):
    """SMC FE — USD/CHF (Swissy). Europe/SNB sessions."""

    def add_sessions_and_killzones(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        df["is_asia"]      = ((h >= 0) & (h < 7)).astype(int)
        df["is_sydney"]    = ((h >= 21) | (h < 6)).astype(int)
        df["is_european"]  = ((h >= 7) & (h < 16)).astype(int)
        df["is_london"]    = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]        = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]   = ((h >= 12) & (h < 16)).astype(int)
        df["is_chf_prime"] = ((h >= 7) & (h < 16)).astype(int)
        df["is_snb_window"] = ((h >= 7) & (h < 9)).astype(int)
        df["is_swiss_data"] = ((h >= 6) & (h < 8)).astype(int)
        df["is_aud_prime"] = df["is_chf_prime"]

        # ICT Kill Zones
        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = ((h == 14)).astype(int)
        df["kz_silver_bullet_pm"] = ((h == 19)).astype(int)
        df["is_friday"] = (df["day_of_week"] == 4).astype(int)

        # Asian session range (Judas Swing)
        df["date_only"] = dt.dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan
        df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"] = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(
            lambda s: s.ffill().bfill())
        df["asia_low"] = df.groupby("date_only")["asia_low"].transform(
            lambda s: s.ffill().bfill())
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df


class ICTFeatureEngineerCHF(ICTFeatureEngineerEUR):
    """ICT FE — USD/CHF (Swissy). Europe/SNB sessions."""

    def add_sessions_and_killzones(self, df):
        df = df.copy()
        dt = df["datetime"]
        h = dt.dt.hour
        df["hour"] = h
        df["day_of_week"] = dt.dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)

        df["is_asia"]     = ((h >= 0) & (h < 7)).astype(int)
        df["is_tokyo"]    = ((h >= 0) & (h < 6)).astype(int)
        df["is_european"] = ((h >= 7) & (h < 16)).astype(int)
        df["is_london"]   = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]       = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]  = ((h >= 12) & (h < 16)).astype(int)
        df["is_snb_window"] = ((h >= 7) & (h < 9)).astype(int)
        df["is_swiss_data_window"] = ((h >= 6) & (h < 8)).astype(int)
        df["is_us_data_window"] = ((h >= 12) & (h < 14)).astype(int)
        df["is_swiss_open"] = ((h == 7) & (dt.dt.minute < 30)).astype(int)
        df["is_london_ny_prime"] = ((h >= 12) & (h < 16)).astype(int)
        # placeholders للتوافق مع كود JPY
        df["is_boj_window"] = 0
        df["is_tokyo_fix"]  = 0

        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = ((h == 14)).astype(int)
        df["kz_silver_bullet_pm"] = ((h == 19)).astype(int)
        df["is_friday"] = (df["day_of_week"] == 4).astype(int)

        df["date_only"] = dt.dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan
        df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"] = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(
            lambda s: s.ffill().bfill())
        df["asia_low"] = df.groupby("date_only")["asia_low"].transform(
            lambda s: s.ffill().bfill())
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df


# ═══════════════════════════════════════════════════════════════
# ⑥  FEATURE ENGINEER FACTORY
# ═══════════════════════════════════════════════════════════════
_FE_REGISTRY = {
    ("AUDUSD","classic"):   ClassicFEAUD,
    ("AUDUSD","technical"): FeatureEngineerAUD,
    ("AUDUSD","smc"):       SMCFeatureEngineerAUD,
    ("AUDUSD","ict"):       ICTFeatureEngineerAUD,
    ("EURUSD","classic"):   ClassicFEEUR,
    ("EURUSD","technical"): FeatureEngineerEUR,
    ("EURUSD","smc"):       SMCFeatureEngineerEUR,
    ("EURUSD","ict"):       ICTFeatureEngineerEUR,
    ("GBPUSD","classic"):   ClassicFEGBP,
    ("GBPUSD","technical"): FeatureEngineerGBP,
    ("GBPUSD","smc"):       SMCFeatureEngineerGBP,
    ("GBPUSD","ict"):       ICTFeatureEngineerGBP,
    ("USDJPY","classic"):   ClassicFEJPY,
    ("USDJPY","technical"): FeatureEngineerJPY,
    ("USDJPY","smc"):       SMCFeatureEngineerJPY,
    ("USDJPY","ict"):       ICTFeatureEngineerJPY,
    ("AUDUSD","harmonic"):  ClassicFEAUD,
    ("EURUSD","harmonic"):  ClassicFEEUR,
    ("USDJPY","harmonic"):  ClassicFEJPY,
    ("GBPUSD","harmonic"):  ClassicFEGBP,
   ("USDCAD","classic"):   CADClassicFE,
    ("USDCAD","technical"): CADTechnicalFE,
    ("USDCAD","smc"):       CADSMCFE,
    ("USDCAD","ict"):       CADICTFE,
    ("USDCAD","harmonic"):  CADClassicFE,
    ("USDCHF","classic"):   ClassicFECHF,
    ("USDCHF","technical"): FeatureEngineerCHF,
    ("USDCHF","smc"):       SMCFeatureEngineerCHF,
    ("USDCHF","ict"):       ICTFeatureEngineerCHF,
    ("USDCHF","harmonic"):  ClassicFECHF,
}

def get_feature_engineer(pair: str, school: str):
    key = (pair.upper(), school.lower())
    cls = _FE_REGISTRY.get(key)
    if not cls:
        raise ValueError(f"No FE for pair={pair}, school={school}. Valid: {list(_FE_REGISTRY.keys())}")
    return cls()


# ═══════════════════════════════════════════════════════════════
# ⑦  MODEL FILENAME HELPERS
# ═══════════════════════════════════════════════════════════════
def _classic_pkl(pair_safe: str, tf: str, version: str) -> str:
    """AUDUSD_1d_patterns_v2.pkl"""
    return f"{pair_safe}_{tf}_patterns_{version}.pkl"

def _technical_pkl(pair_safe: str, tf: str) -> List[str]:
    """Try multiple naming conventions"""
    return [
        f"{pair_safe}_{tf}_technical.pkl",
        f"{pair_safe}_{tf}.pkl",
        f"{tf}_technical.pkl",
    ]

def _smcict_pkl(pair_safe: str, tf: str, school: str):
    """
    يرجّع اسم واحد (str) أو قايمة أسماء بديلة (list) لملف SMC/ICT.
    الأصل: AUDUSD_5min_smc_audusd.pkl (بدون version).
    لكن موديلات GBP اتحفظت بـ suffix version (_v3/_v2) فبنجرّب:
      GBPUSD_1h_smc_gbpusd.pkl        ← الأساسي
      GBPUSD_1h_smc_gbpusd_v3.pkl     ← نسخة التدريب v3
      GBPUSD_1h_smc_gbpusd_v2.pkl     ← احتياطي v2
    الـ loader بيجرّبهم بالترتيب وياخد أول موجود.
    """
    suffix = pair_safe.lower()
    base   = f"{pair_safe}_{tf}_{school.lower()}_{suffix}"
    return [f"{base}.pkl", f"{base}_v3.pkl", f"{base}_v2.pkl"]


# ═══════════════════════════════════════════════════════════════
# ⑧  MODELS MANAGER
# ═══════════════════════════════════════════════════════════════
class ForexModelsManager:
    def __init__(self):
        self._cache: Dict[str, dict] = {}
        self._load_all()

    def _load_all(self):
        logger.info("🔄 جاري تحميل موديلات الفوركس ...")
        for pair, pcfg in PAIR_CONFIG.items():
            # Classic
            classic_dir = _resolve_dir(pcfg["classic_local"], pcfg["classic_server"])
            logger.info(f"  {pair} | classic_dir = {classic_dir}")
            if classic_dir:
                for tf in VALID_TIMEFRAMES:
                    # ★ USDCAD: أسماء ملفات {tf}.pkl (مثلاً 1h.pkl)
                    if pair == "USDCAD":
                        fname = f"{tf}.pkl"
                    else:
                        fname = _classic_pkl(pair, tf, pcfg["classic_version"])
                    self._load_one(pair, "classic", tf, os.path.join(classic_dir, fname))
                # ★ Harmonic school: alias لموديل الكلاسيك (نفس الـ .pkl)
                # المدرسة بتستخدم موديل الكلاسيك المدرَّب وبتفلتره بالهارمونيك
                # وقت التوصية — من غير أي ملفات موديل جديدة.
                for tf in VALID_TIMEFRAMES:
                    _ck = f"{pair}_classic_{tf}"
                    if _ck in self._cache:
                        self._cache[f"{pair}_harmonic_{tf}"] = self._cache[_ck]

            # Technical
            tech_dir = _resolve_dir(pcfg["tech_local"], pcfg["tech_server"])
            logger.info(f"  {pair} | tech_dir    = {tech_dir}")
            if tech_dir:
                for tf in VALID_TIMEFRAMES:
                    loaded = False
                    if pair == "USDCAD":
                        _tech_names = [f"{tf}.pkl"]
                    elif pair == "USDCHF":
                        _tech_names = [f"USDCHF_{tf}.pkl", f"{tf}.pkl"]  # النوتبوك بيحفظ USDCHF_{tf}.pkl
                    else:
                        _tech_names = _technical_pkl(pair, tf)
                    for fname in _tech_names:
                        path = os.path.join(tech_dir, fname)
                        if os.path.exists(path):
                            self._load_one(pair, "technical", tf, path)
                            loaded = True
                            break
                    if not loaded:
                        logger.warning(f"  ⚠️  {pair}/technical/{tf}: لم يُعثر على ملف")

            # ★ SMC
            smc_dir = _resolve_dir(pcfg["smc_local"], pcfg["smc_server"])
            logger.info(f"  {pair} | smc_dir     = {smc_dir}")
            if smc_dir:
                for tf in VALID_TIMEFRAMES:
                    if pair == "USDCAD":
                        _names = [f"{tf}.pkl"]
                    elif pair == "USDCHF":
                        _names = [f"USDCHF_{tf}_smc_usdchf_final.pkl",
                                  f"USDCHF_{tf}_smc_usdchf.pkl"]
                    else:
                        _names = _smcict_pkl(pair, tf, "smc")
                        _names = [_names] if isinstance(_names, str) else _names
                    for _fn in _names:
                        _p = os.path.join(smc_dir, _fn)
                        if os.path.exists(_p):
                            self._load_one(pair, "smc", tf, _p)
                            break

            # ★ ICT
            ict_dir = _resolve_dir(pcfg["ict_local"], pcfg["ict_server"])
            logger.info(f"  {pair} | ict_dir     = {ict_dir}")
            if ict_dir:
                for tf in VALID_TIMEFRAMES:
                    if pair == "USDCAD":
                        _names = [f"{tf}.pkl"]
                    elif pair == "USDCHF":
                        _names = [f"USDCHF_{tf}_ict_usdchf_v3.pkl",
                                  f"USDCHF_{tf}_ict_usdchf.pkl"]
                    else:
                        _names = _smcict_pkl(pair, tf, "ict")
                        _names = [_names] if isinstance(_names, str) else _names
                    for _fn in _names:
                        _p = os.path.join(ict_dir, _fn)
                        if os.path.exists(_p):
                            self._load_one(pair, "ict", tf, _p)
                            break

        logger.info(f"✅ تم تحميل {len(self._cache)} موديل")

    def _load_one(self, pair: str, school: str, timeframe: str, path: str):
        key = f"{pair}_{school}_{timeframe}"
        if not os.path.exists(path):
            logger.warning(f"  ⚠️  {key}: {path} غير موجود")
            return
        try:
            data = joblib.load(path)
            for req in ["model", "scaler", "feature_columns"]:
                if req not in data:
                    logger.error(f"  ❌ {key}: مفتاح '{req}' مفقود"); return
            cfg           = data.get("config", TIMEFRAME_CONFIG.get(timeframe, {}))
            selected_cols = data.get("selected_cols", None)  # ← AUD classic يحفظها
            mdl = data["model"]

            # ── تشخيص EnsembleModel ────────────────────────────
            mdl_type = type(mdl).__name__
            if mdl_type == "EnsembleModel":
                attrs = [a for a in vars(mdl) if not a.startswith("_")]
                logger.info(f"  🔍 {key} EnsembleModel attrs: {attrs}")
                for attr in attrs:
                    val = getattr(mdl, attr, None)
                    logger.info(f"      {attr}: {type(val).__name__} = {str(val)[:80]}")

            self._cache[key] = {
                "model":           mdl,
                "scaler":          data["scaler"],
                "feature_columns": data["feature_columns"],
                "selected_cols":   selected_cols,            # ← للـ transform الصحيح
                "config":          cfg,
            }
            sel_info = f", {len(selected_cols)} selected" if selected_cols else ""
            logger.info(f"  ✅ {key} [{mdl_type}] ({len(data['feature_columns'])} features{sel_info})")
        except Exception as e:
            logger.error(f"  ❌ {key}: {e}")

    def get(self, pair: str, school: str, timeframe: str) -> dict:
        key = f"{pair}_{school}_{timeframe}"
        if key not in self._cache:
            raise FileNotFoundError(f"الموديل '{key}' غير محمّل — تأكد من مسار الملف")
        return self._cache[key]

    def is_loaded(self, pair: str, school: str, timeframe: str) -> bool:
        return f"{pair}_{school}_{timeframe}" in self._cache

    def info(self) -> dict:
        return {
            pair: {
                "classic":   [tf for tf in VALID_TIMEFRAMES if self.is_loaded(pair,"classic",tf)],
                "technical": [tf for tf in VALID_TIMEFRAMES if self.is_loaded(pair,"technical",tf)],
                "smc":       [tf for tf in VALID_TIMEFRAMES if self.is_loaded(pair,"smc",tf)],
                "ict":       [tf for tf in VALID_TIMEFRAMES if self.is_loaded(pair,"ict",tf)],
                "harmonic":  [tf for tf in VALID_TIMEFRAMES if self.is_loaded(pair,"harmonic",tf)],
            }
            for pair in VALID_PAIRS
        }


# ═══════════════════════════════════════════════════════════════
# ⑨  DATA FETCHER
# ═══════════════════════════════════════════════════════════════
class ForexDataFetcher:
    BASE_URL = "https://api.twelvedata.com/time_series"

    def fetch(self, timeframe: str, symbol: str,
              _retries: int = 3, _timeout: int = 30,
              outputsize: Optional[int] = None) -> pd.DataFrame:
        interval   = TF_TO_TWELVE.get(timeframe)
        # ★ outputsize: لو اتبعت صراحة (زي SMC/ICT اللي محتاجين نافذة
        # أكبر) بيتاخد بالأولوية، وإلا بيرجع لسلوك classic/technical القديم
        outputsize = outputsize if outputsize is not None else CANDLES_NEEDED.get(timeframe, 300)
        if not interval:
            raise ValueError(f"فريم غير معروف: {timeframe}")
        logger.info(f"📡 جلب {outputsize} شمعة | {symbol} | {timeframe}")
        params = {
            "symbol": symbol, "interval": interval,
            "outputsize": outputsize, "apikey": TWELVE_DATA_API_KEY,
            "format": "JSON", "order": "ASC",
        }
        last_err = None
        for attempt in range(1, _retries + 1):
            try:
                r = requests.get(
                    self.BASE_URL, params=params, timeout=_timeout,
                    verify=True  # SSL verify
                )
                r.raise_for_status()
                data = r.json()
                if "values" not in data:
                    raise RuntimeError(f"TwelveData: {data.get('message','unknown error')}")
                df = pd.DataFrame(data["values"])
                if "volume" not in df.columns: df["volume"] = 0.0
                for col in ["open","high","low","close","volume"]:
                    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                df["datetime"] = pd.to_datetime(df["datetime"])
                df.sort_values("datetime", inplace=True)
                df.reset_index(drop=True, inplace=True)
                logger.info(f"  ✅ {len(df)} شمعة | آخر: {df['datetime'].iloc[-1]}")
                return df
            except (requests.exceptions.Timeout,
                    requests.exceptions.ConnectionError,
                    requests.exceptions.SSLError) as e:
                last_err = e
                wait = attempt * 3  # 3s, 6s, 9s
                logger.warning(f"  ⚠️  Attempt {attempt}/{_retries} failed: {e} — retry in {wait}s")
                import time; time.sleep(wait)
                # On SSL error try without verify
                if 'SSL' in str(e) or 'ssl' in str(e):
                    try:
                        r = requests.get(self.BASE_URL, params=params,
                                         timeout=_timeout, verify=False)
                        r.raise_for_status()
                        data = r.json()
                        if "values" not in data:
                            raise RuntimeError(f"TwelveData: {data.get('message','unknown')}")
                        df = pd.DataFrame(data["values"])
                        if "volume" not in df.columns: df["volume"] = 0.0
                        for col in ["open","high","low","close","volume"]:
                            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
                        df["datetime"] = pd.to_datetime(df["datetime"])
                        df.sort_values("datetime", inplace=True)
                        df.reset_index(drop=True, inplace=True)
                        logger.info(f"  ✅ {len(df)} شمعة (no-SSL-verify) | {df['datetime'].iloc[-1]}")
                        return df
                    except Exception:
                        pass
            except Exception as e:
                raise RuntimeError(f"خطأ في جلب البيانات: {e}")
        raise RuntimeError(f"TwelveData: فشل بعد {_retries} محاولات — {last_err}")


# ═══════════════════════════════════════════════════════════════
# ⑩  SIGNAL ENGINE
# ═══════════════════════════════════════════════════════════════
class ForexSignalEngine:

    def __init__(self, mm: ForexModelsManager, fetcher: ForexDataFetcher):
        self.mm      = mm
        self.fetcher = fetcher

    # ─── HTF context حي لموديلات SMC/ICT فقط ─────────────────────
    # نفس فكرة MultiTimeframeBuilder.merge_htf_bias وقت التدريب، لكن هنا
    # مبنية على "آخر شمعة HTF مكتملة" مباشرة (مش merge_asof على تاريخ
    # كامل) لأن احنا محتاجين بس القراءة اللحظية الحالية، مش تاريخ كامل.
    # بنستخدم إعدادات (config) الموديل الأعلى فريم المحمّل فعلياً من
    # نفس المدرسة/الزوج — ده بيضمن swing_lookback الصحيح بالظبط زي وقت
    # التدريب من غير أي جدول مكرر يدوي ممكن يخرج عن التزامن.
    def _compute_htf_features_live(self, pair: str, school: str,
                                    current_tf: str, config: dict) -> dict:
        larger_tf = config.get("larger_tf")
        if not larger_tf:
            return {}
        if not self.mm.is_loaded(pair, school, larger_tf):
            logger.warning(f"  ⚠️  HTF موديل {pair}/{school}/{larger_tf} غير محمّل — "
                            f"فيتشورز htf_{current_tf}_* هتفضل صفر")
            return {}
        htf_bundle = self.mm.get(pair, school, larger_tf)
        htf_config = htf_bundle["config"]
        try:
            outputsize = CANDLES_NEEDED_SMICT.get(larger_tf, 500)
            htf_raw = self.fetcher.fetch(larger_tf, PAIR_CONFIG[pair]["symbol"],
                                          outputsize=outputsize)
        except Exception as e:
            logger.warning(f"  ⚠️  فشل جلب بيانات HTF ({larger_tf}): {e}")
            return {}
        if htf_raw.empty or len(htf_raw) < 30:
            return {}
        try:
            fe_htf = get_feature_engineer(pair, school)
            df_htf_feat = fe_htf.build(htf_raw, htf_config)
        except Exception as e:
            logger.warning(f"  ⚠️  فشل بناء فيتشورز HTF ({larger_tf}): {e}")
            return {}
        if df_htf_feat.empty:
            return {}
        last_htf = df_htf_feat.iloc[-1]
        out = {}
        for feat in HTF_FEATURES:
            if feat in last_htf.index:
                try:
                    out[f"htf_{current_tf}_{feat}"] = float(last_htf[feat])
                except Exception:
                    pass
        return out

    async def generate(self, pair: str, school: str, timeframe: str, lang: str) -> dict:
        t    = get_t(lang)
        pcfg = PAIR_CONFIG[pair]
        dp   = pcfg["decimal_places"]
        pip  = pcfg["pip_size"]
        is_smc_ict = school in ("smc", "ict")

        # ── 1. Model bundle ───────────────────────────────────
        bundle          = self.mm.get(pair, school, timeframe)
        model           = bundle["model"]
        scaler          = bundle["scaler"]
        feature_columns = bundle["feature_columns"]
        selected_cols   = bundle.get("selected_cols", None)
        # ★ School-aware config:
        #   - classic/smc/ict: عتباتهم متكايفرة (calibrated) بنفس المنهجية
        #     وقت التدريب — PKL بيتاخد كامل زي ما هو.
        #   - technical: عتباته PKL طلعت عالية زيادة عن مدى احتمالات
        #     الموديل الفعلي → بنستخدم fallback الـ API (0.50/0.50) بدلها.
        api_default = TIMEFRAME_CONFIG.get(timeframe, {})
        pkl_config  = bundle.get("config", {})
        if school in ("classic", "smc", "ict"):
            config = {**api_default, **pkl_config}
        else:
            pkl_no_thresh = {k: v for k, v in pkl_config.items()
                             if k not in ("buy_threshold", "sell_threshold",
                                          "confidence_threshold")}
            config = {**api_default, **pkl_no_thresh}

        # ★ Pair-specific zigzag override — classic بس (SMC/ICT بيستخدموا
        # swing_lookback من الـ PKL config مباشرة، مش zigzag على الإطلاق)
        if school == "classic":
            pair_zp = {"AUDUSD": 0.010, "EURUSD": 0.005, "USDJPY": 0.007}
            if "zigzag_pct" not in bundle.get("config", {}):
                config["zigzag_pct"] = pair_zp.get(pair, config.get("zigzag_pct", 0.01))

        buy_th  = float(config.get("buy_threshold",  0.52))
        sell_th = float(config.get("sell_threshold", 0.48))
        sl_mult = float(config.get("atr_sl_mult", pcfg["atr_sl_mult"]))
        tp_mult = float(config.get("atr_tp_mult", pcfg["atr_tp_mult"]))
        adx_min = float(config.get("adx_min", 0.0))
        req_htf = bool(config.get("require_htf_align", False))
        htf_ovr = float(config.get("htf_override_threshold", 0.80))

        # ── 2. Fetch data ─────────────────────────────────────
        # ★ SMC/ICT محتاجين نافذة أكبر (Order Blocks/FVGs/Liquidity
        # Pools/EMA200 محتاجين سياق تاريخي أطول من مؤشرات classic البسيطة)
        outputsize = CANDLES_NEEDED_SMICT.get(timeframe) if is_smc_ict else None
        raw_df = self.fetcher.fetch(timeframe, pcfg["symbol"], outputsize=outputsize)
        if raw_df.empty or len(raw_df) < 30:
            raise RuntimeError(f"بيانات غير كافية: {pcfg['symbol']}")

        price   = float(raw_df["close"].iloc[-1])

        # ── 3. ATR from raw candles (no shift) ───────────────
        rc = raw_df["close"]; rh = raw_df["high"]; rl = raw_df["low"]
        tr_s = pd.concat([rh-rl,(rh-rc.shift()).abs(),(rl-rc.shift()).abs()],axis=1).max(axis=1)
        atr_val = float(tr_s.rolling(14).mean().iloc[-1])
        if np.isnan(atr_val) or atr_val <= 0:
            atr_val = float(rc.pct_change().std() * rc.iloc[-1] * 1.5)

        # ── 4. Feature Engineering ────────────────────────────
        fe      = get_feature_engineer(pair, school)
        feat_df = fe.build(raw_df, config)

        # ── 5. Read live indicators (no-shift version) ────────
        # SMC/ICT مالهمش فلاتر ADX/pattern_score متل classic/technical
        # (مش موجودة في الـ config بتاعهم أصلاً) — بنستخدم بدل كده
        # النتيجة الحقيقية من الـ HTF context بتاعهم (خطوة 5.5).
        adx_live = 25.0; htf_live = 0.0; pq_live = 0.0
        if not is_smc_ict:
            try:
                # Use FULL raw_df for patterns (needs enough swings)
                # Override zigzag_pct lower to detect more patterns
                live_config = dict(config)
                # ★ Auto-scale zigzag_pct by pair — training used 0.01 for AUD
                # but EUR/JPY need lower thresholds for same swing detection
                pair_zp = {
                    "AUDUSD": 0.010,   # ~70 pips at 0.71 → reasonable
                    "EURUSD": 0.005,   # ~55 pips at 1.10 → reasonable
                    "USDJPY": 0.007,   # ~110 pips at 155 → reasonable
                }
                live_config["zigzag_pct"] = pair_zp.get(pair, config.get("zigzag_pct", 0.01))
                fe2  = get_feature_engineer(pair, school)
                mdf  = fe2._compute_features_no_shift(raw_df.copy(), live_config)
                last = mdf.iloc[-1]
                adx_live = float(last.get("adx",           25.0))
                pq_live  = float(last.get("pattern_score",  0.0))
                # HTF trend: most recent non-zero value
                if "htf_trend" in mdf.columns:
                    vals     = mdf["htf_trend"].replace(0, np.nan).dropna()
                    htf_live = float(vals.iloc[-1]) if len(vals) > 0 else 0.0
                logger.info(f"  🔬 live: adx={adx_live:.1f} | pq={pq_live:.3f} | htf={htf_live:.0f}")
            except Exception as _e:
                logger.warning(f"  no_shift failed ({_e}) — using shifted values")
                adx_live = float(feat_df["adx"].iloc[-1])           if "adx"           in feat_df.columns else 25.0
                htf_live = float(feat_df["htf_trend"].iloc[-1])     if "htf_trend"     in feat_df.columns else 0.0
                pq_live  = float(feat_df["pattern_score"].iloc[-1]) if "pattern_score" in feat_df.columns else 0.0

        # ── 5.5 SMC/ICT: HTF bias حي (Order Blocks/BOS/CHoCH... من
        # الفريم الأعلى) — نفس منطق التدريب لكن بآخر شمعة HTF فعلية ────
        htf_smcict_vals = {}
        if is_smc_ict:
            htf_smcict_vals = self._compute_htf_features_live(pair, school, timeframe, config)
            if htf_smcict_vals:
                # للّوج/الرسالة: نستخدم اتجاه هيكل السوق من الـ HTF كمؤشر عام
                htf_live = htf_smcict_vals.get(f"htf_{timeframe}_market_structure_trend", 0.0)
                logger.info(f"  🔬 SMC/ICT HTF({config.get('larger_tf')}): "
                            f"{len(htf_smcict_vals)} فيتشور مدموج")

        # ── 6. Transform ──────────────────────────────────────
        missing = [c for c in feature_columns if c not in feat_df.columns]
        if missing:
            logger.warning(f"  ⚠️  {len(missing)} missing cols (zeroed): {missing[:5]}...")
        for mc in missing:
            feat_df[mc] = 0.0

        last_row = feat_df[feature_columns].iloc[[-1]].fillna(0)

        # ★ SMC/ICT: نحقن قيم الـ HTF الحقيقية بدل الصفر الافتراضي اللي
        # اتحط فوق للأعمدة الناقصة (htf_{tf}_* أصلاً معمولة zero فوق
        # لأنها مش موجودة في feat_df الأساسي، ودلوقتي بنستبدلها بالقيم
        # الحقيقية المحسوبة في الخطوة 5.5)
        if is_smc_ict and htf_smcict_vals:
            for col, val in htf_smcict_vals.items():
                if col in last_row.columns:
                    last_row[col] = val

        # ★ Step 1: clip extreme cumulative values (OBV/CVD/VPT → std=millions)
        last_row_clipped = last_row.copy()
        for col in list(last_row_clipped.columns):
            try:
                val = float(last_row_clipped[col].values[0])
                if abs(val) > 1e6 and col in feat_df.columns:
                    series = feat_df[col].replace([np.inf, -np.inf], np.nan).dropna()
                    rank = float((series < val).mean()) if len(series) > 10 else 0.0
                    last_row_clipped[col] = rank
                elif abs(val) > 1e6:
                    last_row_clipped[col] = 0.0
            except Exception:
                last_row_clipped[col] = 0.0

        # ★ Step 2: feature quality report (always after clipping)
        zero_pct  = float((last_row_clipped.values == 0).mean())
        nan_count = int(last_row_clipped.isna().sum().sum())
        feat_std  = float(np.std(last_row_clipped.values))
        if zero_pct > 0.60:
            logger.warning(
                f"  ⚠️  FEATURE QUALITY: {zero_pct*100:.0f}% zeros | "
                f"nan={nan_count} | std={feat_std:.4f} — FE mismatch"
            )
        elif zero_pct > 0.30:
            logger.info(f"  📐 features: {zero_pct*100:.0f}% zeros | std={feat_std:.4f}")

        last_scaled = scaler.transform(last_row_clipped)
        if selected_cols:
            try:
                idx_s       = [feature_columns.index(c) for c in selected_cols if c in feature_columns]
                last_scaled = last_scaled[:, idx_s]
            except Exception as _e:
                logger.warning(f"  selected_cols failed: {_e}")

        # ── 7. Predict ────────────────────────────────────────
        prob_up = float(model.predict_proba(last_scaled)[0][1])

        # ── 8. Raw signal ─────────────────────────────────────
        raw_sig = "buy" if prob_up > buy_th else ("sell" if prob_up < sell_th else "hold")
        harmonic_meta = {"pattern": 0.0, "direction": 0.0, "strength": 0.0,
                         "in_prz": 0.0, "type": 0.0}  # harmonic school بيملاها

        # ── 9. Filters (ADX + HTF only — NO pq filter) ───────
        # ❌ REMOVED: pq filter (causes all signals → HOLD)
        # The model already learned from pattern features internally
        # (SMC/ICT: adx_min/require_htf_align مش موجودين في الـ config
        # بتاعهم أصلاً، فالفلاتر دي بتتجاوز تلقائياً بأمان)

        # Filter: ADX minimum (only if explicitly set)
        if raw_sig != "hold" and adx_min > 0 and adx_live < adx_min:
            logger.info(f"  ⛔ adx={adx_live:.1f} < min={adx_min} → HOLD")
            raw_sig = "hold"

        # Filter: HTF alignment (only if require_htf_align=True in PKL)
        if raw_sig != "hold" and req_htf and htf_live != 0:
            if (raw_sig == "buy"  and htf_live < 0) or                (raw_sig == "sell" and htf_live > 0):
                if prob_up < htf_ovr:
                    logger.info(f"  ⛔ HTF={htf_live:.0f} misalign → HOLD")
                    raw_sig = "hold"

        # ── 9.5 Harmonic school (الخيار A — تعزيز مش بوابة) ────
        # المدرسة بتشتغل زي الكلاسيك بالظبط (بيع/شراء/انتظار طبيعي)،
        # والأنماط التوافقية بتعدّل *الثقة* والرسالة — مش بتفرض HOLD.
        # كده المدرسة بتدي إشارات طبيعية زي باقي المدارس، بس بتميّز
        # الإشارات اللي معاها تأكيد هارمونيك (نمط مكتمل أو قرب من PRZ).
        if school == "harmonic":
            def _hget(col):
                try:
                    return float(feat_df[col].iloc[-1]) if col in feat_df.columns else 0.0
                except Exception:
                    return 0.0
            # نبحث عن أي نمط توافقي في آخر نافذة (مش آخر شمعة بس) —
            # الأنماط نادرة فبناخد أقرب نمط ظهر خلال آخر N شمعة.
            look = int(config.get("harmonic_lookback", 15))
            h_pat = h_dir = h_str = h_typ = 0.0
            for _col_pat, _col_dir, _col_str, _col_typ in [
                ("harmonic_pattern","harmonic_direction","harmonic_strength","harmonic_type")
            ]:
                if _col_pat in feat_df.columns:
                    _tail = feat_df[_col_pat].tail(look)
                    _nz = _tail[_tail > 0]
                    if len(_nz) > 0:
                        _idx = _nz.index[-1]   # أحدث نمط في النافذة
                        h_pat = float(feat_df[_col_pat].loc[_idx])
                        h_dir = float(feat_df[_col_dir].loc[_idx]) if _col_dir in feat_df.columns else 0.0
                        h_str = float(feat_df[_col_str].loc[_idx]) if _col_str in feat_df.columns else 0.0
                        h_typ = float(feat_df[_col_typ].loc[_idx]) if _col_typ in feat_df.columns else 0.0
            h_prz = _hget("in_prz")
            # قرب السعر من منطقة PRZ (فيتشور مستمر): كل ما قلّ = أقرب
            h_dist_prz = _hget("dist_to_prz")
            near_prz = (h_prz > 0) or (0 < h_dist_prz < 1.5)   # داخل ~1.5 ATR
            harmonic_meta = {"pattern": h_pat, "direction": h_dir,
                             "strength": h_str, "in_prz": h_prz, "type": h_typ}

            min_h_str = float(config.get("harmonic_min_strength", 0.25))
            has_pattern = (h_pat > 0) and (h_str >= min_h_str)

            # ملاحظة: مفيش HOLD قسري. الإشارة بتفضل زي الكلاسيك.
            # بس لو فيه نمط معاكس *قوي جداً*، بنحوّل لـ HOLD (تحذير حقيقي).
            if has_pattern and h_str >= 0.55:
                if raw_sig == "buy" and h_dir < 0:
                    logger.info(f"  ⚠️ harmonic: نمط هابط قوي (str={h_str:.2f}) يعارض BUY → HOLD")
                    raw_sig = "hold"
                elif raw_sig == "sell" and h_dir > 0:
                    logger.info(f"  ⚠️ harmonic: نمط صاعد قوي (str={h_str:.2f}) يعارض SELL → HOLD")
                    raw_sig = "hold"
            # لو الكلاسيك محايد بس فيه نمط قوي جداً + السعر قرب PRZ →
            # المدرسة تاخد اتجاه النمط (ده جوهر Harmonic).
            if raw_sig == "hold" and has_pattern and h_str >= 0.50 and near_prz and h_dir != 0:
                raw_sig = "buy" if h_dir > 0 else "sell"
                logger.info(f"  🎯 harmonic: نمط قوي في PRZ (str={h_str:.2f}, dir={h_dir:.0f}) "
                            f"→ {raw_sig.upper()}")

        # ── 10. SL / TP ───────────────────────────────────────
        # Vol-regime adjustment (same as backtester)
        vol_r = float(feat_df["vol_regime"].iloc[-1]) if "vol_regime" in feat_df.columns else 1.0
        sl_a  = sl_mult * (0.85 if vol_r == 0 else 1.20 if vol_r == 2 else 1.0)
        tp_a  = tp_mult * (1.10 if vol_r == 0 else 1.35 if vol_r == 2 else 1.0)

        entry = price
        if raw_sig == "buy":
            sl = round(price - sl_a * atr_val, dp)
            tp = round(price + tp_a * atr_val, dp)
        elif raw_sig == "sell":
            sl = round(price + sl_a * atr_val, dp)
            tp = round(price - tp_a * atr_val, dp)
        else:
            # HOLD: show nearest levels
            sl = round(price - sl_mult * atr_val, dp)
            tp = round(price + tp_mult * atr_val, dp)

        # ── 11. Confidence — calibrated & scaled ─────────────
        # Formula: distance from threshold / remaining range, squared for spread
        # BUY:  prob=buy_th  → 0%,  prob=1.0  → 100%
        # SELL: prob=sell_th → 0%,  prob=0.0  → 100%
        # HOLD: symmetric distance from 0.5
        if raw_sig == "buy":
            span     = max(1.0 - buy_th, 0.01)
            ratio    = (prob_up - buy_th) / span          # 0.0 → 1.0
            conf_pct = round(min(100.0, ratio ** 0.6 * 100), 1)  # softer curve
        elif raw_sig == "sell":
            span     = max(sell_th, 0.01)
            ratio    = (sell_th - prob_up) / sell_th      # 0.0 → 1.0
            conf_pct = round(min(100.0, ratio ** 0.6 * 100), 1)
        else:
            conf_pct = round(min(40.0, abs(prob_up - 0.5) * 120), 1)

        conf_pct = max(0.0, conf_pct)

        # ★ Pattern quality boost (classic only): strong pattern → +10%
        if school == "classic" and pq_live > 0.2:
            conf_pct = min(100.0, conf_pct + pq_live * 15)

        # ★ Harmonic boost: نمط توافقي متوافق → ثقة أعلى.
        # لو مفيش نمط، الثقة بتفضل زي الكلاسيك (مفيش عقوبة) عشان
        # المدرسة تدي إشارات طبيعية.
        if school == "harmonic" and raw_sig != "hold":
            h_str = harmonic_meta.get("strength", 0.0)
            h_dir = harmonic_meta.get("direction", 0.0)
            h_prz = harmonic_meta.get("in_prz", 0.0)
            # النمط متوافق مع الإشارة؟
            aligned = ((raw_sig == "buy" and h_dir > 0) or
                       (raw_sig == "sell" and h_dir < 0))
            if h_str > 0 and aligned:
                conf_pct = min(100.0, conf_pct + h_str * 20 + (10.0 if h_prz > 0 else 0.0))

        if   raw_sig == "hold":  conf_lbl = t["conf_neutral"]
        elif conf_pct >= 70:     conf_lbl = t["conf_strong"]
        elif conf_pct >= 40:     conf_lbl = t["conf_medium"]
        else:                    conf_lbl = t["conf_weak"]

        # ── 12. Message ───────────────────────────────────────
        msg = self._build_message(feat_df, school, lang)

        # ── 13. Log ───────────────────────────────────────────
        rr = round(tp_a / sl_a, 1) if raw_sig != "hold" else round(tp_mult / sl_mult, 1)
        logger.info(
            f"  📊 {pair}/{timeframe}/{school} | "
            f"prob={prob_up:.3f} | sig={raw_sig.upper()} | conf={conf_pct}% | "
            f"atr={atr_val:.{dp+1}f}({round(atr_val/pip,1)}p) | "
            f"pq={pq_live:.3f} | adx={adx_live:.1f} | htf={htf_live:.0f} | "
            f"buy_th={buy_th} sell_th={sell_th}"
        )

        return {
            "signal":             t[raw_sig],
            "signal_code":        raw_sig.upper(),
            "confidence":         round(prob_up, 3),
            "confidence_percent": conf_pct,
            "confidence_label":   conf_lbl,
            "entry":              round(entry, dp),
            "tp":                 tp,
            "sl":                 sl,
            "rr_ratio":           f"1:{rr}",
            "current_price":      round(price, dp),
            "atr":                round(atr_val, dp + 1),
            "atr_pips":           round(atr_val / pip, 1),
            "pattern_quality":    round(pq_live, 3),
            "harmonic":           {
                "pattern":   round(harmonic_meta.get("pattern", 0.0), 2),
                "direction": int(harmonic_meta.get("direction", 0.0)),
                "strength":  round(harmonic_meta.get("strength", 0.0), 3),
                "in_prz":    int(harmonic_meta.get("in_prz", 0.0)),
                "type":      int(harmonic_meta.get("type", 0.0)),
            } if school == "harmonic" else None,
            "adx":                round(adx_live, 1),
            "htf_trend":          int(htf_live) if not is_smc_ict else round(htf_live, 2),
            "prob_raw":           round(prob_up, 3),
            "message":            msg,
            "timeframe":          timeframe,
            "school":             t.get(school, school),
            "pair":               pair,
            "symbol":             pcfg["symbol"],
            "market_group":       "FOREX",
            "lang":               lang,
            "timestamp":          str(raw_df["datetime"].iloc[-1]),
        }
    def _build_message(self, df: pd.DataFrame, school: str, lang: str) -> str:
        t = get_t(lang); msgs = []
        if school == "classic":
            pmap = {
                "double_pattern":     t["pattern_double"],
                "hs_pattern":         t["pattern_hs"],
                "triangle_pattern":   t["pattern_triangle"],
                "flag_pattern":       t["pattern_flag"],
                "wedge_pattern":      t["pattern_wedge"],
                "cup_handle_pattern": t["pattern_cup"],
                "harmonic_pattern":   t["pattern_harmonic"],
                "elliott_impulse":    t["pattern_elliott"],
                "rectangle_pattern":  t["pattern_rectangle"],
            }
            for col, label in pmap.items():
                if col in df.columns and float(df[col].iloc[-1]) > 0:
                    msgs.append(label)
        elif school == "harmonic":
            # نوع النمط التوافقي (harmonic_type = sc code من التدريب):
            #   4=gartley, 3=butterfly/bat, 2=crab/shark/cypher
            htype = float(df["harmonic_type"].iloc[-1]) if "harmonic_type" in df.columns else 0
            hpat  = float(df["harmonic_pattern"].iloc[-1]) if "harmonic_pattern" in df.columns else 0
            hdir  = float(df["harmonic_direction"].iloc[-1]) if "harmonic_direction" in df.columns else 0
            hprz  = float(df["in_prz"].iloc[-1]) if "in_prz" in df.columns else 0
            if hpat > 0:
                type_map = {4.0: "harmonic_gartley", 3.0: "harmonic_butterfly",
                            2.0: "harmonic_crab"}
                msgs.append(t.get(type_map.get(htype, "harmonic_gartley"), t["harmonic_gartley"]))
                if hdir > 0:   msgs.append(t["structure_bullish"])
                elif hdir < 0: msgs.append(t["structure_bearish"])
                if hprz > 0:   msgs.append(t["harmonic_in_prz"])
            else:
                msgs.append(t["harmonic_no_pattern"])
        elif school in ("smc", "ict"):
            # ★ نفس أعمدة market_structure_trend/bos_up/bos_down/choch_*
            # موجودة فعلياً في فيتشورز SMC وICT (اتأكد منها وقت البناء)
            ms = float(df["market_structure_trend"].iloc[-1]) if "market_structure_trend" in df.columns else 0
            if ms > 0:   msgs.append(t["structure_bullish"])
            elif ms < 0: msgs.append(t["structure_bearish"])
            if "bos_up"          in df.columns and float(df["bos_up"].iloc[-1])          > 0: msgs.append(t["bos_up"])
            if "bos_down"        in df.columns and float(df["bos_down"].iloc[-1])        > 0: msgs.append(t["bos_down"])
            if "choch_bullish"   in df.columns and float(df["choch_bullish"].iloc[-1])   > 0: msgs.append(t["choch_bullish"])
            if "choch_bearish"   in df.columns and float(df["choch_bearish"].iloc[-1])   > 0: msgs.append(t["choch_bearish"])
            if "is_premium"      in df.columns and float(df["is_premium"].iloc[-1])      > 0: msgs.append(t["premium_zone"])
            if "is_discount"     in df.columns and float(df["is_discount"].iloc[-1])     > 0: msgs.append(t["discount_zone"])
        else:
            ms = float(df["market_structure"].iloc[-1]) if "market_structure" in df.columns else 0
            if ms > 0:   msgs.append(t["structure_bullish"])
            elif ms < 0: msgs.append(t["structure_bearish"])
            if "bos_up"   in df.columns and float(df["bos_up"].iloc[-1])   > 0: msgs.append(t["bos_up"])
            if "bos_down" in df.columns and float(df["bos_down"].iloc[-1]) > 0: msgs.append(t["bos_down"])
            tf = float(df["trend_filter"].iloc[-1]) if "trend_filter" in df.columns else 0
            msgs.append(t["uptrend"] if tf > 0 else t["downtrend"])
        return " | ".join(msgs) if msgs else t["no_pattern"]

    def consensus(self, results: dict, lang: str) -> dict:
        """
        Weighted multi-timeframe consensus.
        Higher TFs get more weight.
        """
        t = get_t(lang)
        TF_WEIGHT = {
            "5min":0.5, "15min":0.7, "45min":0.8,
            "1h":1.0,   "2h":1.2,    "4h":1.5,
            "1d":2.0,   "1W":2.5,
        }
        valid = {k: v for k, v in results.items() if "signal_code" in v and v.get("signal_code") != "ERROR"}
        if not valid:
            return {"direction":"HOLD","signal":t["hold"],"confidence":"0%",
                    "buy_count":0,"sell_count":0,"hold_count":0,"total_frames":0,"agreement_pct":"0%"}

        buy_w = sell_w = hold_w = 0.0
        conf_sum = conf_cnt = 0

        for tf, r in valid.items():
            w    = TF_WEIGHT.get(tf, 1.0)
            code = r.get("signal_code", "HOLD")
            cp   = float(r.get("confidence_percent", 0)) / 100.0
            if   code == "BUY":  buy_w  += w * (1 + cp)
            elif code == "SELL": sell_w += w * (1 + cp)
            else:                hold_w += w
            if isinstance(r.get("confidence"), (int, float)):
                conf_sum += float(r["confidence"]); conf_cnt += 1

        total_w = max(buy_w + sell_w + hold_w, 1e-9)
        buy_pct  = buy_w  / total_w
        sell_pct = sell_w / total_w

        if   buy_pct  > 0.50: direction, sig = "BUY",  t["buy"]
        elif sell_pct > 0.50: direction, sig = "SELL", t["sell"]
        else:                 direction, sig = "HOLD", t["hold"]

        avg_prob = conf_sum / conf_cnt if conf_cnt else 0.5
        avg_conf = round(max(buy_pct, sell_pct) * 100, 1)

        codes    = [r.get("signal_code","HOLD") for r in valid.values()]
        total    = len(codes)
        return {
            "direction":      direction,
            "signal":         sig,
            "confidence":     f"{avg_conf}%",
            "buy_count":      codes.count("BUY"),
            "sell_count":     codes.count("SELL"),
            "hold_count":     codes.count("HOLD"),
            "total_frames":   total,
            "buy_weight_pct": f"{round(buy_pct*100,1)}%",
            "sell_weight_pct":f"{round(sell_pct*100,1)}%",
            "agreement_pct":  f"{round(max(buy_pct,sell_pct,hold_w/total_w)*100,1)}%",
        }


# ═══════════════════════════════════════════════════════════════
# ⑪  FASTAPI APP
# ═══════════════════════════════════════════════════════════════
startup_error = None
_mm: Optional[ForexModelsManager] = None
_fetcher: Optional[ForexDataFetcher] = None
_engine:  Optional[ForexSignalEngine] = None

app = FastAPI(
    title       = "Forex Trading Signal API",
    description = "AUDUSD · EURUSD · USDJPY | Classic + Technical + SMC + ICT | AR · EN · FR · DE · TR",
    version     = "3.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

@app.on_event("startup")
def startup_init():
    global _mm, _fetcher, _engine, startup_error
    try:
        _mm      = ForexModelsManager()
        _fetcher = ForexDataFetcher()
        _engine  = ForexSignalEngine(_mm, _fetcher)
        logger.info("✅ Forex API v3 — startup OK")
    except Exception as e:
        startup_error = str(e)
        logger.error(f"❌ Startup failed: {startup_error}")


# ─── Schemas ─────────────────────────────────────────────────
class SignalRequest(BaseModel):
    lang:         str = "ar"      # ar | en | fr | de | tr
    timeframe:    str = "1h"      # 5min | 15min | 45min | 1h | 2h | 4h | 1d | 1W
    school:       str = "classic" # classic | technical | smc | ict
    market_group: str = "FOREX"
    pair:         str = "EURUSD"  # AUDUSD | EURUSD | USDJPY

class MultiSignalRequest(BaseModel):
    lang:         str       = "ar"
    timeframes:   List[str] = ["1h","4h","1d"]
    school:       str       = "classic"
    market_group: str       = "FOREX"
    pair:         str       = "EURUSD"

def _validate(pair: str, school: str, timeframe: str, lang: str):
    if pair      not in VALID_PAIRS:      raise HTTPException(400, f"pair must be one of: {VALID_PAIRS}")
    if school    not in VALID_SCHOOLS:    raise HTTPException(400, f"school must be: {VALID_SCHOOLS}")
    if timeframe not in VALID_TIMEFRAMES: raise HTTPException(400, f"timeframe must be: {VALID_TIMEFRAMES}")
    if lang      not in VALID_LANGS:      raise HTTPException(400, f"lang must be: {VALID_LANGS}")


# ─── Endpoints ───────────────────────────────────────────────
@app.get("/", tags=["Status"])
def root():
    return {"status":"running 🟢","api":"Forex Signal API v3","pairs":VALID_PAIRS,
            "schools":VALID_SCHOOLS,"timeframes":VALID_TIMEFRAMES,"languages":VALID_LANGS}

@app.get("/health", tags=["Status"])
def health():
    return {
        "status":        "healthy" if startup_error is None else "degraded",
        "startup_error": startup_error,
        "models":        _mm.info() if _mm else None,
    }

@app.get("/models", tags=["Status"])
def list_models():
    return _mm.info() if _mm else {"error":"Models not loaded"}

@app.get("/pairs", tags=["Status"])
def list_pairs():
    return {
        "pairs": VALID_PAIRS,
        "details": {
            k: {"symbol":v["symbol"],"decimal_places":v["decimal_places"],"pip_size":v["pip_size"]}
            for k, v in PAIR_CONFIG.items()
        }
    }

@app.post("/signal", tags=["Signals"],
          summary="توصية فريم واحد | Single Timeframe Signal")
async def get_signal(req: SignalRequest):
    """
    البارامترات من الموبايل:
      lang        → ar / en / fr / de / tr
      timeframe   → 5min / 15min / 45min / 1h / 2h / 4h / 1d / 1W
      school      → classic / technical / smc / ict
      market_group→ FOREX
      pair        → AUDUSD / EURUSD / USDJPY
    """
    try:
        if _engine is None:
            raise HTTPException(500, f"Engine not initialized: {startup_error}")
        pair = req.pair.upper()
        tf   = TF_ALIAS.get(req.timeframe.lower(), req.timeframe)
        _validate(pair, req.school, tf, req.lang)
        return await _engine.generate(pair=pair, school=req.school, timeframe=tf, lang=req.lang)
    except HTTPException as he: raise he
    except FileNotFoundError as fe: raise HTTPException(404, str(fe))
    except Exception as e:
        logger.error(f"Error /signal: {e}", exc_info=True)
        raise HTTPException(500, str(e))


# ══════════════════════════════════════════════════════════════
# SCHOOL FUSION endpoint — classic confirms, technical filters
# (لسه مقتصر على classic+technical كما هو. SMC/ICT متاحين بشكل
# مستقل عبر /signal و /signal/multi زي باقي المدارس)
# ══════════════════════════════════════════════════════════════
class FusionRequest(BaseModel):
    lang:         str = "ar"
    timeframe:    str = "1h"
    market_group: str = "FOREX"
    pair:         str = "EURUSD"

@app.post("/signal/fusion", tags=["Signals"],
          summary="توصية مدمجة كلاسيك + تقني | Fusion Signal")
async def get_fusion_signal(req: FusionRequest):
    """
    يجمع المدرسة الكلاسيكية والتقنية في توصية واحدة:
    - Classic  يحدد الاتجاه
    - Technical يؤكد أو يرفض
    منطق الدمج:
      CLASSIC=BUY  + TECH≠SELL → BUY   (قوي إذا TECH=BUY)
      CLASSIC=SELL + TECH≠BUY  → SELL  (قوي إذا TECH=SELL)
      تعارض كامل               → HOLD
    """
    try:
        if _engine is None:
            raise HTTPException(500, f"Engine not initialized: {startup_error}")
        pair = req.pair.upper()
        tf   = TF_ALIAS.get(req.timeframe.lower(), req.timeframe)
        t    = get_t(req.lang)
        _validate(pair, "classic",   tf, req.lang)

        # Run both schools
        classic_res  = await _engine.generate(pair=pair, school="classic",   timeframe=tf, lang=req.lang)
        has_tech = _mm.is_loaded(pair, "technical", tf)
        tech_res = await _engine.generate(pair=pair, school="technical", timeframe=tf, lang=req.lang) if has_tech else None

        c_sig = classic_res.get("signal_code", "HOLD")
        t_sig = tech_res.get("signal_code", "HOLD") if tech_res else "HOLD"
        c_p   = float(classic_res.get("confidence", 0))
        t_p   = float(tech_res.get("confidence", 0.5)) if tech_res else 0.5

        # ── Fusion logic ──────────────────────────────────────
        if c_sig == "BUY":
            if t_sig == "BUY":
                fused = "BUY";  strength = "strong";  boost = 1.20
            elif t_sig == "HOLD":
                fused = "BUY";  strength = "medium";  boost = 1.00
            else:  # t_sig == SELL — conflict
                fused = "HOLD"; strength = "conflict"; boost = 0.50
        elif c_sig == "SELL":
            if t_sig == "SELL":
                fused = "SELL"; strength = "strong";   boost = 1.20
            elif t_sig == "HOLD":
                fused = "SELL"; strength = "medium";   boost = 1.00
            else:  # t_sig == BUY — conflict
                fused = "HOLD"; strength = "conflict"; boost = 0.50
        else:  # classic = HOLD
            if t_sig != "HOLD":
                fused = t_sig;  strength = "weak";    boost = 0.70
            else:
                fused = "HOLD"; strength = "neutral"; boost = 0.60

        fused_conf = round(min(100.0, classic_res.get("confidence_percent", 0) * boost), 1)

        # strength labels per language
        strength_labels = {
            "strong":   {"ar":"إشارة قوية مؤكدة 🔥",  "en":"Strong Confirmed 🔥",
                          "fr":"Signal fort confirmé 🔥","de":"Starkes Signal 🔥","tr":"Güçlü Onaylı 🔥"},
            "medium":   {"ar":"إشارة متوسطة 📊",        "en":"Medium Signal 📊",
                          "fr":"Signal moyen 📊",        "de":"Mittleres Signal 📊","tr":"Orta Sinyal 📊"},
            "weak":     {"ar":"إشارة ضعيفة (تقني فقط) ⚠️","en":"Weak (tech only) ⚠️",
                          "fr":"Faible (tech seul) ⚠️",  "de":"Schwach (nur Tech) ⚠️","tr":"Zayıf (sadece tech) ⚠️"},
            "conflict": {"ar":"تعارض بين المدرستين ❌",   "en":"Schools Conflict ❌",
                          "fr":"Conflit entre écoles ❌",  "de":"Schulen-Konflikt ❌","tr":"Okul Çakışması ❌"},
            "neutral":  {"ar":"لا إشارة واضحة",          "en":"No Clear Signal",
                          "fr":"Aucun signal clair",       "de":"Kein Signal","tr":"Net Sinyal Yok"},
        }
        lang = req.lang if req.lang in VALID_LANGS else "ar"
        strength_label = strength_labels[strength].get(lang, strength_labels[strength]["en"])

        return {
            "signal":             t[fused.lower()],
            "signal_code":        fused,
            "confidence_percent": fused_conf,
            "strength":           strength,
            "strength_label":     strength_label,
            "classic": {
                "signal_code":        c_sig,
                "confidence_percent": classic_res.get("confidence_percent"),
                "prob":               c_p,
                "entry":              classic_res.get("entry"),
                "tp":                 classic_res.get("tp"),
                "sl":                 classic_res.get("sl"),
                "rr_ratio":           classic_res.get("rr_ratio"),
                "message":            classic_res.get("message"),
                "pattern_quality":    classic_res.get("pattern_quality"),
                "adx":                classic_res.get("adx"),
            },
            "technical": {
                "signal_code":        t_sig,
                "confidence_percent": tech_res.get("confidence_percent") if tech_res else None,
                "prob":               t_p if tech_res else None,
                "message":            tech_res.get("message") if tech_res else "N/A",
            } if tech_res else None,
            "pair":         pair,
            "symbol":       PAIR_CONFIG[pair]["symbol"],
            "timeframe":    tf,
            "market_group": req.market_group,
            "lang":         lang,
            "timestamp":    classic_res.get("timestamp"),
        }
    except HTTPException as he: raise he
    except Exception as e:
        logger.error(f"Error /signal/fusion: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.post("/signal/multi", tags=["Signals"],
          summary="توصية متعددة الفريمات | Multi-Timeframe Signal")
async def get_multi_signal(req: MultiSignalRequest):
    try:
        if _engine is None:
            raise HTTPException(500, f"Engine not initialized: {startup_error}")
        pair = req.pair.upper(); t = get_t(req.lang); results = {}
        for tf_raw in req.timeframes:
            tf = TF_ALIAS.get(tf_raw.lower(), tf_raw)
            if tf not in VALID_TIMEFRAMES:
                results[tf_raw] = {"signal_code":"ERROR","signal":t["error"],"error":f"Invalid timeframe: {tf_raw}"}
                continue
            try:
                _validate(pair, req.school, tf, req.lang)
                results[tf] = await _engine.generate(pair=pair,school=req.school,timeframe=tf,lang=req.lang)
            except Exception as e:
                results[tf] = {"signal_code":"ERROR","signal":t["error"],"error":str(e)}
        return {
            "consensus":    _engine.consensus(results, req.lang),
            "by_timeframe": results,
            "school":       t.get(req.school, req.school),
            "pair":         pair,
            "symbol":       PAIR_CONFIG[pair]["symbol"] if pair in PAIR_CONFIG else pair,
            "market_group": req.market_group,
            "lang":         req.lang,
        }
    except HTTPException as he: raise he
    except Exception as e:
        logger.error(f"Error /signal/multi: {e}", exc_info=True)
        raise HTTPException(500, str(e))


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    uvicorn.run("forex:app", host="0.0.0.0", port=8002, reload=False)

#http://127.0.0.1:8002/docs#/Signals/get_signal_signal_post

#http://127.0.0.1:8002/docs#/Signals/get_signal_signal_post