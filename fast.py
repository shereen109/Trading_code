"""
╔══════════════════════════════════════════════════════════════════╗
║          Gold Trading Signal API  —                              ║
║  Merged: main + models_manager + data_fetcher +                  ║
║          signal_engine + translations                            ║
║  Languages: Arabic | English | French | German | Turkish         ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ══════════════════════════════════════════════════════════════
# IMPORTS
# ══════════════════════════════════════════════════════════════
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Optional
import uvicorn

import joblib
import os
import logging
import warnings
import requests

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")
np.random.seed(42)

# ── dotenv ───────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv 

# ══════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("api.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════
# ①  TRANSLATIONS  (Arabic · English · French · German · Turkish)
# ══════════════════════════════════════════════════════════════
TRANSLATIONS: Dict[str, dict] = {

    # ────────────────── العربية ──────────────────
    "ar": {
        "buy":               "شراء 📈",
        "sell":              "بيع 📉",
        "hold":              "انتظار ⏳",
        "sl":                "وقف الخسارة",
        "tp":                "الهدف",
        "entry":             "نقطة الدخول",
        "error":             "خطأ",
        "classic":           "المدرسة الكلاسيكية",
        "technical":         "المدرسة التقنية",
        "ict":               "مدرسة ICT",
        "smc":               "مدرسة SMC",
        "harmonic":          "مدرسة النماذج الهارمونية",
        "conf_strong":       "إشارة قوية جداً 🔥",
        "conf_medium":       "إشارة متوسطة 📊",
        "conf_weak":         "إشارة ضعيفة ⚠️",
        "conf_neutral":      "لا إشارة واضحة ❌",
        "no_pattern":        "لم يتم رصد نمط واضح",
        "pattern_double":    "نمط القمة / القاع المزدوج",
        "pattern_hs":        "نمط الرأس والكتفين",
        "pattern_triangle":  "نمط المثلث",
        "pattern_flag":      "نمط العلم",
        "pattern_wedge":     "نمط الوتد",
        "pattern_cup":       "نمط الكوب والمقبض",
        "pattern_harmonic":  "نمط هارمونيك",
        "pattern_elliott":   "موجة إليوت",
        "structure_bullish": "هيكل سوق صاعد (HH/HL)",
        "structure_bearish": "هيكل سوق هابط (LH/LL)",
        "bos_up":            "كسر هيكل للأعلى (BOS ▲)",
        "bos_down":          "كسر هيكل للأسفل (BOS ▼)",
        "uptrend":           "اتجاه صاعد (EMA 50 > 200)",
        "downtrend":         "اتجاه هابط (EMA 50 < 200)",
        "tf_label":          "الفريم الزمني",
        "school_label":      "المدرسة التحليلية",
        "current_price":     "السعر الحالي",
        "rr":                "نسبة المخاطرة/المكافأة",
        "analysis":          "التحليل",
        "recommendation":    "التوصية",
        "ob_bull":           "منطقة أوامر شرائية (Order Block) 🟩",
        "ob_bear":           "منطقة أوامر بيعية (Order Block) 🟥",
        "fvg_bull":          "فجوة سعرية صاعدة (FVG)",
        "fvg_bear":          "فجوة سعرية هابطة (FVG)",
        "ote_bull":          "منطقة الدخول المثلى صاعدة (OTE)",
        "ote_bear":          "منطقة الدخول المثلى هابطة (OTE)",
        "liquidity_sweep_up":   "صيد سيولة علوي (Liquidity Sweep)",
        "liquidity_sweep_down": "صيد سيولة سفلي (Liquidity Sweep)",
        "choch_bull":        "تغيير هيكل صاعد (CHoCH)",
        "choch_bear":        "تغيير هيكل هابط (CHoCH)",
        "strong_confluence_bull": "تقاطع إشارات صاعد قوي 🔥",
        "strong_confluence_bear": "تقاطع إشارات هابط قوي 🔥",
        "harmonic_boost_bull":    "تعزيز الإشارة بنمط هارمونيك صاعد 🎯",
        "harmonic_boost_bear":    "تعزيز الإشارة بنمط هارمونيك هابط 🎯",
        "harmonic_none":          "لا يوجد نمط هارمونيك حديث — الإشارة كما هي من الكلاسيك",
        "harmonic_in_prz":        "السعر داخل منطقة الانعكاس (PRZ)",
        "harmonic_near_prz":      "السعر قريب من منطقة الانعكاس (PRZ)",
        "harmonic_opposite":      "نمط هارمونيك معاكس لاتجاه الكلاسيك — الإشارة غير مؤكدة",
        "pattern_gartley":        "نمط جارتلي (Gartley)",
        "pattern_butterfly":      "نمط الفراشة (Butterfly)",
        "pattern_bat":            "نمط الخفاش (Bat)",
        "pattern_crab":           "نمط السرطان (Crab)",
    },

    # ────────────────── English ──────────────────
    "en": {
        "buy":               "Buy 📈",
        "sell":              "Sell 📉",
        "hold":              "Wait ⏳",
        "sl":                "Stop Loss",
        "tp":                "Take Profit",
        "entry":             "Entry Point",
        "error":             "Error",
        "classic":           "Classic School",
        "technical":         "Technical School",
        "ict":               "ICT School",
        "smc":               "SMC School",
        "harmonic":          "Harmonic Patterns School",
        "conf_strong":       "Very Strong Signal 🔥",
        "conf_medium":       "Medium Signal 📊",
        "conf_weak":         "Weak Signal ⚠️",
        "conf_neutral":      "No Clear Signal ❌",
        "no_pattern":        "No clear pattern detected",
        "pattern_double":    "Double Top / Bottom Pattern",
        "pattern_hs":        "Head & Shoulders Pattern",
        "pattern_triangle":  "Triangle Pattern",
        "pattern_flag":      "Flag Pattern",
        "pattern_wedge":     "Wedge Pattern",
        "pattern_cup":       "Cup & Handle Pattern",
        "pattern_harmonic":  "Harmonic Pattern",
        "pattern_elliott":   "Elliott Wave",
        "structure_bullish": "Bullish Market Structure (HH/HL)",
        "structure_bearish": "Bearish Market Structure (LH/LL)",
        "bos_up":            "Break of Structure Up (BOS ▲)",
        "bos_down":          "Break of Structure Down (BOS ▼)",
        "uptrend":           "Uptrend (EMA 50 > 200)",
        "downtrend":         "Downtrend (EMA 50 < 200)",
        "tf_label":          "Timeframe",
        "school_label":      "Analysis School",
        "current_price":     "Current Price",
        "rr":                "Risk/Reward Ratio",
        "analysis":          "Analysis",
        "recommendation":    "Recommendation",
        "ob_bull":           "Bullish Order Block 🟩",
        "ob_bear":           "Bearish Order Block 🟥",
        "fvg_bull":          "Bullish Fair Value Gap (FVG)",
        "fvg_bear":          "Bearish Fair Value Gap (FVG)",
        "ote_bull":          "Bullish OTE Zone",
        "ote_bear":          "Bearish OTE Zone",
        "liquidity_sweep_up":   "Upside Liquidity Sweep",
        "liquidity_sweep_down": "Downside Liquidity Sweep",
        "choch_bull":        "Bullish Change of Character (CHoCH)",
        "choch_bear":        "Bearish Change of Character (CHoCH)",
        "strong_confluence_bull": "Strong Bullish Confluence 🔥",
        "strong_confluence_bear": "Strong Bearish Confluence 🔥",
        "harmonic_boost_bull":    "Signal Boosted by Bullish Harmonic Pattern 🎯",
        "harmonic_boost_bear":    "Signal Boosted by Bearish Harmonic Pattern 🎯",
        "harmonic_none":          "No recent harmonic pattern — Classic signal kept as-is",
        "harmonic_in_prz":        "Price inside Potential Reversal Zone (PRZ)",
        "harmonic_near_prz":      "Price near Potential Reversal Zone (PRZ)",
        "harmonic_opposite":      "Harmonic pattern opposes Classic direction — Signal uncertain",
        "pattern_gartley":        "Gartley Pattern",
        "pattern_butterfly":      "Butterfly Pattern",
        "pattern_bat":            "Bat Pattern",
        "pattern_crab":           "Crab Pattern",
    },

    # ────────────────── Français ──────────────────
    "fr": {
        "buy":               "Acheter 📈",
        "sell":              "Vendre 📉",
        "hold":              "Attendre ⏳",
        "sl":                "Stop Loss",
        "tp":                "Objectif de profit",
        "entry":             "Point d'entrée",
        "error":             "Erreur",
        "classic":           "École Classique",
        "technical":         "École Technique",
        "ict":               "École ICT",
        "smc":               "École SMC",
        "harmonic":          "École des Patterns Harmoniques",
        "conf_strong":       "Signal très fort 🔥",
        "conf_medium":       "Signal moyen 📊",
        "conf_weak":         "Signal faible ⚠️",
        "conf_neutral":      "Aucun signal clair ❌",
        "no_pattern":        "Aucun pattern clairement détecté",
        "pattern_double":    "Double Sommet / Double Creux",
        "pattern_hs":        "Tête et Épaules",
        "pattern_triangle":  "Triangle",
        "pattern_flag":      "Drapeau",
        "pattern_wedge":     "Biseau",
        "pattern_cup":       "Coupe et Anse",
        "pattern_harmonic":  "Pattern Harmonique",
        "pattern_elliott":   "Vague d'Elliott",
        "structure_bullish": "Structure haussière (HH/HL)",
        "structure_bearish": "Structure baissière (LH/LL)",
        "bos_up":            "Rupture de structure à la hausse (BOS ▲)",
        "bos_down":          "Rupture de structure à la baisse (BOS ▼)",
        "uptrend":           "Tendance haussière (EMA 50 > 200)",
        "downtrend":         "Tendance baissière (EMA 50 < 200)",
        "tf_label":          "Unité de temps",
        "school_label":      "École d'analyse",
        "current_price":     "Prix actuel",
        "rr":                "Ratio Risque/Récompense",
        "analysis":          "Analyse",
        "recommendation":    "Recommandation",
        "ob_bull":           "Order Block Haussier 🟩",
        "ob_bear":           "Order Block Baissier 🟥",
        "fvg_bull":          "Fair Value Gap Haussier (FVG)",
        "fvg_bear":          "Fair Value Gap Baissier (FVG)",
        "ote_bull":          "Zone OTE Haussière",
        "ote_bear":          "Zone OTE Baissière",
        "liquidity_sweep_up":   "Balayage de Liquidité Haussier",
        "liquidity_sweep_down": "Balayage de Liquidité Baissier",
        "choch_bull":        "Changement de Caractère Haussier (CHoCH)",
        "choch_bear":        "Changement de Caractère Baissier (CHoCH)",
        "strong_confluence_bull": "Forte Confluence Haussière 🔥",
        "strong_confluence_bear": "Forte Confluence Baissière 🔥",
        "harmonic_boost_bull":    "Signal renforcé par un pattern harmonique haussier 🎯",
        "harmonic_boost_bear":    "Signal renforcé par un pattern harmonique baissier 🎯",
        "harmonic_none":          "Aucun pattern harmonique récent — Signal Classique conservé",
        "harmonic_in_prz":        "Prix dans la Zone de Retournement Potentiel (PRZ)",
        "harmonic_near_prz":      "Prix proche de la Zone de Retournement Potentiel (PRZ)",
        "harmonic_opposite":      "Pattern harmonique opposé à la direction Classique — Signal incertain",
        "pattern_gartley":        "Pattern Gartley",
        "pattern_butterfly":      "Pattern Papillon (Butterfly)",
        "pattern_bat":            "Pattern Chauve-souris (Bat)",
        "pattern_crab":           "Pattern Crabe (Crab)",
    },

    # ────────────────── Deutsch ──────────────────
    "de": {
        "buy":               "Kaufen 📈",
        "sell":              "Verkaufen 📉",
        "hold":              "Warten ⏳",
        "sl":                "Stop-Loss",
        "tp":                "Gewinnziel",
        "entry":             "Einstiegspunkt",
        "error":             "Fehler",
        "classic":           "Klassische Schule",
        "technical":         "Technische Schule",
        "ict":               "ICT-Schule",
        "smc":               "SMC-Schule",
        "harmonic":          "Harmonische Muster-Schule",
        "conf_strong":       "Sehr starkes Signal 🔥",
        "conf_medium":       "Mittleres Signal 📊",
        "conf_weak":         "Schwaches Signal ⚠️",
        "conf_neutral":      "Kein klares Signal ❌",
        "no_pattern":        "Kein klares Muster erkannt",
        "pattern_double":    "Doppeltes Top / Doppelter Boden",
        "pattern_hs":        "Kopf-Schulter-Formation",
        "pattern_triangle":  "Dreieck-Formation",
        "pattern_flag":      "Flaggen-Formation",
        "pattern_wedge":     "Keil-Formation",
        "pattern_cup":       "Tasse-mit-Henkel-Formation",
        "pattern_harmonic":  "Harmonisches Muster",
        "pattern_elliott":   "Elliott-Welle",
        "structure_bullish": "Bullische Marktstruktur (HH/HL)",
        "structure_bearish": "Bärische Marktstruktur (LH/LL)",
        "bos_up":            "Strukturbruch nach oben (BOS ▲)",
        "bos_down":          "Strukturbruch nach unten (BOS ▼)",
        "uptrend":           "Aufwärtstrend (EMA 50 > 200)",
        "downtrend":         "Abwärtstrend (EMA 50 < 200)",
        "tf_label":          "Zeitrahmen",
        "school_label":      "Analyseschule",
        "current_price":     "Aktueller Preis",
        "rr":                "Risiko/Gewinn-Verhältnis",
        "analysis":          "Analyse",
        "recommendation":    "Empfehlung",
        "ob_bull":           "Bullischer Order Block 🟩",
        "ob_bear":           "Bärischer Order Block 🟥",
        "fvg_bull":          "Bullische Fair Value Gap (FVG)",
        "fvg_bear":          "Bärische Fair Value Gap (FVG)",
        "ote_bull":          "Bullische OTE-Zone",
        "ote_bear":          "Bärische OTE-Zone",
        "liquidity_sweep_up":   "Aufwärts-Liquiditäts-Sweep",
        "liquidity_sweep_down": "Abwärts-Liquiditäts-Sweep",
        "choch_bull":        "Bullischer Charakterwechsel (CHoCH)",
        "choch_bear":        "Bärischer Charakterwechsel (CHoCH)",
        "strong_confluence_bull": "Starke bullische Konfluenz 🔥",
        "strong_confluence_bear": "Starke bärische Konfluenz 🔥",
        "harmonic_boost_bull":    "Signal durch bullisches harmonisches Muster verstärkt 🎯",
        "harmonic_boost_bear":    "Signal durch bärisches harmonisches Muster verstärkt 🎯",
        "harmonic_none":          "Kein aktuelles harmonisches Muster — Klassisches Signal beibehalten",
        "harmonic_in_prz":        "Preis in der potenziellen Umkehrzone (PRZ)",
        "harmonic_near_prz":      "Preis nahe der potenziellen Umkehrzone (PRZ)",
        "harmonic_opposite":      "Harmonisches Muster widerspricht der klassischen Richtung — Signal unsicher",
        "pattern_gartley":        "Gartley-Muster",
        "pattern_butterfly":      "Butterfly-Muster",
        "pattern_bat":            "Bat-Muster",
        "pattern_crab":           "Crab-Muster",
    },

    # ────────────────── Türkçe ──────────────────
    "tr": {
        "buy":               "Al 📈",
        "sell":              "Sat 📉",
        "hold":              "Bekle ⏳",
        "sl":                "Zarar Durdur",
        "tp":                "Kâr Al",
        "entry":             "Giriş Noktası",
        "error":             "Hata",
        "classic":           "Klasik Okul",
        "technical":         "Teknik Okul",
        "ict":               "ICT Okulu",
        "smc":               "SMC Okulu",
        "harmonic":          "Harmonik Formasyonlar Okulu",
        "conf_strong":       "Çok Güçlü Sinyal 🔥",
        "conf_medium":       "Orta Sinyal 📊",
        "conf_weak":         "Zayıf Sinyal ⚠️",
        "conf_neutral":      "Net Sinyal Yok ❌",
        "no_pattern":        "Belirgin bir formasyon tespit edilmedi",
        "pattern_double":    "Çift Tepe / Çift Dip Formasyonu",
        "pattern_hs":        "Baş ve Omuzlar Formasyonu",
        "pattern_triangle":  "Üçgen Formasyonu",
        "pattern_flag":      "Bayrak Formasyonu",
        "pattern_wedge":     "Kama Formasyonu",
        "pattern_cup":       "Fincan ve Kulp Formasyonu",
        "pattern_harmonic":  "Harmonik Formasyon",
        "pattern_elliott":   "Elliott Dalgası",
        "structure_bullish": "Yükseliş Piyasa Yapısı (HH/HL)",
        "structure_bearish": "Düşüş Piyasa Yapısı (LH/LL)",
        "bos_up":            "Yapı Kırılımı Yukarı (BOS ▲)",
        "bos_down":          "Yapı Kırılımı Aşağı (BOS ▼)",
        "uptrend":           "Yükseliş Trendi (EMA 50 > 200)",
        "downtrend":         "Düşüş Trendi (EMA 50 < 200)",
        "tf_label":          "Zaman Dilimi",
        "school_label":      "Analiz Okulu",
        "current_price":     "Güncel Fiyat",
        "rr":                "Risk/Ödül Oranı",
        "analysis":          "Analiz",
        "recommendation":    "Öneri",
        "ob_bull":           "Yükseliş Order Block 🟩",
        "ob_bear":           "Düşüş Order Block 🟥",
        "fvg_bull":          "Yükseliş Fair Value Gap (FVG)",
        "fvg_bear":          "Düşüş Fair Value Gap (FVG)",
        "ote_bull":          "Yükseliş OTE Bölgesi",
        "ote_bear":          "Düşüş OTE Bölgesi",
        "liquidity_sweep_up":   "Yukarı Likidite Süpürmesi",
        "liquidity_sweep_down": "Aşağı Likidite Süpürmesi",
        "choch_bull":        "Yükseliş Karakter Değişimi (CHoCH)",
        "choch_bear":        "Düşüş Karakter Değişimi (CHoCH)",
        "strong_confluence_bull": "Güçlü Yükseliş Confluence 🔥",
        "strong_confluence_bear": "Güçlü Düşüş Confluence 🔥",
        "harmonic_boost_bull":    "Sinyal Yükseliş Harmonik Formasyon ile Güçlendirildi 🎯",
        "harmonic_boost_bear":    "Sinyal Düşüş Harmonik Formasyon ile Güçlendirildi 🎯",
        "harmonic_none":          "Yakın zamanda harmonik formasyon yok — Klasik sinyal olduğu gibi tutuldu",
        "harmonic_in_prz":        "Fiyat Potansiyel Dönüş Bölgesi (PRZ) içinde",
        "harmonic_near_prz":      "Fiyat Potansiyel Dönüş Bölgesi (PRZ)'ne yakın",
        "harmonic_opposite":      "Harmonik formasyon Klasik yöne ters — Sinyal belirsiz",
        "pattern_gartley":        "Gartley Formasyonu",
        "pattern_butterfly":      "Kelebek (Butterfly) Formasyonu",
        "pattern_bat":            "Yarasa (Bat) Formasyonu",
        "pattern_crab":           "Yengeç (Crab) Formasyonu",
    },
}

VALID_LANGS = list(TRANSLATIONS.keys())   # ["ar","en","fr","de","tr"]


def get_t(lang: str) -> dict:
    """يرجع قاموس الترجمة — يرجع العربية كـ fallback."""
    return TRANSLATIONS.get(lang, TRANSLATIONS["ar"])


def school_label(school: str, lang: str) -> str:
    """اسم المدرسة المترجم — classic/technical/ict/smc."""
    t = get_t(lang)
    return t.get(school, school)


# ══════════════════════════════════════════════════════════════
# ②  MODELS MANAGER
# ══════════════════════════════════════════════════════════════

def _resolve_dirs() -> tuple:
    """
    يحدد مسار الموديلات تلقائياً:
    ● محلياً على Windows : C:\\Users\\Hp\\Documents\\Trading\\models\\...
    ● على السيرفر        : بجانب gold_api.py في مجلد models/...
    """
    #local_classic   = r"C:\Users\Hp\Documents\Trading\models\patterns"
    #local_technical = r"C:\Users\Hp\Documents\Trading\models\technicals"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSIC_DIR   = os.path.join(BASE_DIR, "models", "patterns")
TECHNICAL_DIR = os.path.join(BASE_DIR, "models", "technicals")

TIMEFRAMES = ["5min", "15min", "45min", "1h", "2h", "4h", "1d", "1W"]

CLASSIC_FILE_MAP = {
    "5min":  "XAUUSD_5min_patterns.pkl",
    "15min": "XAUUSD_15min_patterns.pkl",
    "45min": "XAUUSD_45min_patterns.pkl",
    "1h":    "XAUUSD_1h_patterns.pkl",
    "2h":    "XAUUSD_2h_patterns.pkl",
    "4h":    "XAUUSD_4h_patterns.pkl",
    "1d":    "XAUUSD_1d_patterns.pkl",
    "1W":    "XAUUSD_1W_patterns.pkl",
}

TECHNICAL_FILE_MAP = {
    "5min":  "XAUUSD_5min.pkl",
    "15min": "XAUUSD_15min.pkl",
    "45min": "XAUUSD_45min.pkl",
    "1h":    "XAUUSD_1h.pkl",
    "2h":    "XAUUSD_2h.pkl",
    "4h":    "XAUUSD_4h.pkl",
    "1d":    "XAUUSD_1d.pkl",
    "1W":    "XAUUSD_1W.pkl",
}

# ── ICT / SMC: نفس مسارات وأسماء الملفات اللي بيحفظها
# gold_ict_model.py / gold_smc_model.py بالظبط (MODELS_DIR="models/ict"
# أو "models/smc"، والاسم {SYMBOL_SAFE}_{tf}_ict.pkl / _smc.pkl). ─────
def _resolve_model_dir(relative_name: str, absolute_fallback: str) -> str:
    """
    بنفس منطق classic/technical: نفضّل المسار النسبي جنب fast.py، ولو
    مش موجود بنرجع للمسار المحلي الثابت اللي انت حدده.
    """
    relative = os.path.join(BASE_DIR, "models", relative_name)
    if os.path.isdir(relative):
        return relative
    if os.path.isdir(absolute_fallback):
        logger.info(f"[{relative_name}] استخدام المسار المحلي: {absolute_fallback}")
        return absolute_fallback
    logger.warning(f"[{relative_name}] لا المسار النسبي ({relative}) ولا المحلي "
                    f"({absolute_fallback}) موجودين!")
    return relative


ICT_DIR = _resolve_model_dir("ict", r"C:\Users\Hp\Documents\Trading\models\ict")
SMC_DIR = _resolve_model_dir("smc", r"C:\Users\Hp\Documents\Trading\models\smc")

#ICT_FILE_MAP = {tf: f"XAUUSD_{tf}_ict.pkl" for tf in TIMEFRAMES}
#SMC_FILE_MAP = {tf: f"XAUUSD_{tf}_smc.pkl" for tf in TIMEFRAMES}
# ── ICT Models ─────────────────────────────────────
ICT_FILE_MAP = {
    "5min":  "XAUUSD_5min_ict.pkl",
    "15min": "XAUUSD_15min_ict.pkl",
    "45min": "XAUUSD_45min_ict.pkl",
    "1h":    "XAUUSD_1h_ict.pkl",
    "2h":    "XAUUSD_2h_ict.pkl",
    "4h":    "XAUUSD_4h_ict.pkl",
    "1d":    "XAUUSD_1d_ict.pkl",
    "1W":    "XAUUSD_1W_ict.pkl",
}

# ── SMC Models ─────────────────────────────────────
SMC_FILE_MAP = {
    "5min":  "XAUUSD_5min_smc.pkl",
    "15min": "XAUUSD_15min_smc.pkl",
    "45min": "XAUUSD_45min_smc.pkl",
    "1h":    "XAUUSD_1h_smc.pkl",
    "2h":    "XAUUSD_2h_smc.pkl",
    "4h":    "XAUUSD_4h_smc.pkl",
    "1d":    "XAUUSD_1d_smc.pkl",
    "1W":    "XAUUSD_1W_smc.pkl",
}

class ModelsManager:
    """
    يحمّل كل الموديلات (classic + technical + ict + smc) مرة واحدة عند
    بدء الـ API ويحتفظ بها في الذاكرة لتسريع الاستجابة.
    """

    def __init__(self):
        self._cache: Dict[str, dict] = {}
        self._load_all()

    def _load_all(self):
        logger.info("🔄 جاري تحميل الموديلات ...")
        for tf in TIMEFRAMES:
            self._load_one("classic",   tf)
            self._load_one("technical", tf)
            # ملفات .pkl لـ ict/smc بتتحمل زي classic/technical بالظبط —
            # ملف الموديل نفسه (model/scaler/feature_columns/config) مش
            # محتاج gold_ict_model.py/gold_smc_model.py خالص، ده بس
            # xgboost + sklearn قياسي. الملفين .py مطلوبين بس وقت التوصية
            # الفعلية (بناء الفيتشورز)، مش وقت التحميل هنا.
            self._load_one("ict", tf)
            self._load_one("smc", tf)
        logger.info(f"✅ تم تحميل {len(self._cache)} موديل")

    def _resolve_path(self, school: str, timeframe: str) -> Optional[str]:
        if school == "classic":
            return os.path.join(CLASSIC_DIR, CLASSIC_FILE_MAP[timeframe])
        if school == "technical":
            return os.path.join(TECHNICAL_DIR, TECHNICAL_FILE_MAP[timeframe])
        if school == "ict":
            return os.path.join(ICT_DIR, ICT_FILE_MAP[timeframe])
        if school == "smc":
            return os.path.join(SMC_DIR, SMC_FILE_MAP[timeframe])
        return None

    def _load_one(self, school: str, timeframe: str):
        key = f"{school}_{timeframe}"
        try:
            path = self._resolve_path(school, timeframe)
            if not path or not os.path.exists(path):
                logger.warning(f"⚠️  لم يُعثر على: {path}")
                return

            data = joblib.load(path)
            for req_key in ["model", "scaler", "feature_columns", "config"]:
                if req_key not in data:
                    logger.error(f"❌ مفتاح '{req_key}' مفقود في {path}")
                    return

            self._cache[key] = {
                "model":           data["model"],
                "scaler":          data["scaler"],
                "feature_columns": data["feature_columns"],
                "config":          data["config"],
            }
            logger.info(f"  ✅ {key}  ({len(data['feature_columns'])} features)")

        except Exception as e:
            logger.error(f"❌ فشل تحميل {key}: {e}")

    def get(self, school: str, timeframe: str) -> dict:
        key = f"{school}_{timeframe}"
        if key not in self._cache:
            raise FileNotFoundError(f"الموديل '{key}' غير محمّل.")
        return self._cache[key]

    def is_loaded(self, school: str, timeframe: str) -> bool:
        return f"{school}_{timeframe}" in self._cache

    def info(self) -> dict:
        out = {}
        for school in ["classic", "technical", "ict", "smc"]:
            loaded = [tf for tf in TIMEFRAMES if self.is_loaded(school, tf)]
            out[school] = {"loaded": loaded, "count": len(loaded)}
        # مدرسة Harmonic بتستخدم موديل الكلاسيك تحت الغطاء — مفيش
        # ملف .pkl مستقل، فمتاحيتها = متاحية الكلاسيك بالظبط.
        classic_loaded = [tf for tf in TIMEFRAMES if self.is_loaded("classic", tf)]
        out["harmonic"] = {
            "loaded": classic_loaded,
            "count":  len(classic_loaded),
            "note":   "uses classic model + harmonic patterns filter overlay",
        }
        out["total"] = len(self._cache)
        return out


# ══════════════════════════════════════════════════════════════
# ③  DATA FETCHER  (TwelveData Real-Time)
# ══════════════════════════════════════════════════════════════

# API key: أولاً من .env ، وإلا يستخدم القيمة الثابتة كـ fallback
TWELVE_DATA_API_KEY = (os.getenv("TWELVE_DATA_API") or "31b3550b76484fad8b725995dd895e11").strip().strip('"').strip("'")

# ── ICT/SMC بقوا ذاتيي الاحتواء بالكامل جوه fast.py (زي classic/
# technical بالظبط) — مفيش استيراد لملفات خارجية gold_ict_model.py/
# gold_smc_model.py خالص. الكلاسات ICTFeatureEngineer/SMCFeatureEngineer
# معرّفة تحت مباشرة، فالتوصية بتشتغل حتى لو مفيش أي ملف .py تاني على
# السيرفر غير fast.py نفسه.

startup_error = None
_mm = None
_fetcher = None
_engine = None

app = FastAPI(
    title="Gold Trading Signal API",
    description="توصيات الذهب — Classic & Technical | AR · EN · FR · DE · TR",
    version="2.1.0",
)

@app.on_event("startup")
def startup_init():
    global _mm, _fetcher, _engine, startup_error
    try:
        # Check API key first
        if not TWELVE_DATA_API_KEY:
             raise RuntimeError("API key missing (TWELVE_DATA_API)")

        _mm = ModelsManager()
        _fetcher = GoldDataFetcher()
        _engine = SignalEngine(_mm, _fetcher)
        logger.info("Startup completed successfully")
    except Exception as e:
        startup_error = str(e)
        logger.error(f"Startup failed: {startup_error}")

@app.get("/", tags=["Status"])
def root():
    return {"message": "Gold Trading Signal API is running", "version": "2.1.0"}

@app.get("/health", tags=["Status"])
def health():
    return {
        "status": "healthy" if startup_error is None else "degraded",
        "startup_error": startup_error,
        "models": _mm.info() if _mm else None
    }

# CANDLES_NEEDED: عدد الشموع المطلوبة لكل فريم لضمان دقة المؤشرات
CANDLES_NEEDED = {
    "5min": 500, "15min": 400, "45min": 350,
    "1h": 350,   "2h": 300,   "4h": 250,
    "1d": 200,   "1W": 120,
}

TF_TO_TWELVE = {
    "5min": "5min",  "15min": "15min", "45min": "45min",
    "1h":   "1h",    "2h":    "2h",    "4h":    "4h",
    "1d":   "1day",  "1W":    "1week",
}


class GoldDataFetcher:

    BASE_URL = "https://api.twelvedata.com/time_series"

    def fetch(self, timeframe: str, symbol: str = "XAU/USD") -> pd.DataFrame:
        """
        يجلب بيانات السوق من TwelveData.
        symbol: ديناميكي — بييجي من الـ request (مثلاً XAU/USD أو XAG/USD)
        """
        interval   = TF_TO_TWELVE.get(timeframe)
        outputsize = CANDLES_NEEDED.get(timeframe, 300)
        if not interval:
            raise ValueError(f"فريم غير معروف: {timeframe}")

        logger.info(f"📡 جلب {outputsize} شمعة | {symbol} | {timeframe}")
        params = {
            "symbol":     symbol,
            "interval":   interval,
            "outputsize": outputsize,
            "apikey":     TWELVE_DATA_API_KEY,
            "format":     "JSON",
            "order":      "ASC",
        }
        try:
            resp = requests.get(self.BASE_URL, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            if "values" not in data:
                raise RuntimeError(f"TwelveData: {data.get('message', 'unknown error')}")

            df = pd.DataFrame(data["values"])
            if "volume" not in df.columns:
                df["volume"] = 0.0
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            df["datetime"] = pd.to_datetime(df["datetime"])
            df.sort_values("datetime", inplace=True)
            df.reset_index(drop=True, inplace=True)
            logger.info(f"✅ {len(df)} شمعة | آخر: {df['datetime'].iloc[-1]}")
            return df

        except requests.exceptions.Timeout:
            raise RuntimeError("TwelveData: Timeout — تأكد من الاتصال")
        except requests.exceptions.ConnectionError:
            raise RuntimeError("TwelveData: لا يوجد اتصال بالإنترنت")
        except Exception as e:
            raise RuntimeError(f"خطأ في جلب البيانات: {e}")


# ══════════════════════════════════════════════════════════════
# ④  FEATURE ENGINEERS
# ══════════════════════════════════════════════════════════════

# ─────────────────────────────────────────────────────────────
#  Classic Feature Engineer  (Patterns School)
# ─────────────────────────────────────────────────────────────
class ClassicFeatureEngineer:

    def build(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        df = df.copy().reset_index(drop=True)
        df = self._base(df)
        df = self._htf(df, config.get("htf_resample"))
        df = self._regime(df)
        df = self._order_flow(df)
        df = self._classic_patterns(df, config)
        df = self._harmonic(df)
        df = self._elliott(df)
        df = self._meta(df, config.get("pattern_max_age", 20))
        # shift=1 : نفس التدريب — لمنع data leakage
        excl = {"datetime", "open", "high", "low", "close", "volume"}
        for col in [c for c in df.columns if c not in excl]:
            df[col] = df[col].shift(1)
        return df.ffill().fillna(0)

    def _base(self, df):
        c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
        df["ema_20"]  = c.ewm(span=20).mean()
        df["ema_50"]  = c.ewm(span=50).mean()
        df["ema_200"] = c.ewm(span=200).mean()
        df["trend"]   = np.sign(df["ema_20"] - df["ema_50"])
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        df["atr"]     = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / (c + 1e-9)
        delta = c.diff()
        ag = delta.clip(lower=0).rolling(14).mean()
        al = (-delta.clip(upper=0)).rolling(14).mean().clip(lower=1e-9)
        df["rsi"]      = 100 - (100 / (1 + ag / al))
        ema12          = c.ewm(span=12).mean(); ema26 = c.ewm(span=26).mean()
        df["macd"]     = ema12 - ema26
        df["macd_sig"] = df["macd"].ewm(span=9).mean()
        df["macd_hist"]= df["macd"] - df["macd_sig"]
        vol_ma         = v.rolling(20).mean().shift(1).fillna(v.rolling(20).mean())
        df["vol_ratio"]= v / (vol_ma + 1e-9)
        df["vol_surge"]= (df["vol_ratio"] > 2.0).astype(float)
        tp_col         = (h + l + c) / 3
        df["vwap"]     = (tp_col * v).rolling(288, min_periods=1).sum() / (v.rolling(288, min_periods=1).sum() + 1e-9)
        df["dist_vwap"]= (c - df["vwap"]) / (df["atr"] + 1e-9)
        obv            = (np.sign(c.diff()) * v).fillna(0).cumsum()
        df["obv_slope"]= obv.diff(5) / (obv.shift(5).abs() + 1e-9)
        df["returns"]      = c.pct_change()
        df["volatility"]   = df["returns"].rolling(20).std()
        df["body_pct"]     = abs(c - o) / (h - l + 1e-9)
        df["upper_wick"]   = (h - c.clip(upper=o)) / (h - l + 1e-9)
        df["lower_wick"]   = (c.clip(lower=o) - l) / (h - l + 1e-9)
        df["hour"]         = df["datetime"].dt.hour
        df["dow"]          = df["datetime"].dt.dayofweek
        df["hour_sin"]     = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"]     = np.cos(2 * np.pi * df["hour"] / 24)
        res_s = h.shift(1).rolling(50, min_periods=1).max()
        sup_s = l.shift(1).rolling(50, min_periods=1).min()
        df["dist_to_resistance"] = (res_s - c) / (df["atr"] + 1e-9)
        df["dist_to_support"]    = (c - sup_s) / (df["atr"] + 1e-9)
        df["near_breakout"]      = ((df["dist_to_resistance"] < 1.0) | (df["dist_to_support"] < 1.0)).astype(float)
        df["sr_position"]        = (c - sup_s) / (res_s - sup_s + 1e-9)
        return df

    def _htf(self, df, htf_resample):
        cols = ["htf_trend", "htf_ema_slope", "htf_rsi", "htf_above_ema200"]
        for col in cols: df[col] = 0.0
        if not htf_resample: return df
        try:
            df_s = df.sort_values("datetime").reset_index(drop=True)
            htf  = (df_s.set_index("datetime")
                    .resample(htf_resample)
                    .agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"})
                    .dropna().reset_index())
            if len(htf) < 10: return df
            c2 = htf["close"]
            htf["e50"]  = c2.ewm(span=50).mean()
            htf["e200"] = c2.ewm(span=200).mean()
            htf["htf_trend"]        = np.sign(htf["e50"] - htf["e200"])
            htf["htf_ema_slope"]    = htf["e50"].diff(3) / (htf["e50"].shift(3) + 1e-9)
            htf["htf_above_ema200"] = (c2 > htf["e200"]).astype(float)
            d = c2.diff(); g = d.clip(lower=0).rolling(14).mean()
            ls = (-d.clip(upper=0)).rolling(14).mean().clip(lower=1e-9)
            htf["htf_rsi"] = 100 - (100 / (1 + g / ls))
            slim   = htf[["datetime"] + cols].sort_values("datetime")
            merged = pd.merge_asof(df_s, slim, on="datetime", direction="backward")
            for col in cols:
                if col in merged.columns:
                    df[col] = merged[col].fillna(0).values
        except Exception as e:
            logger.warning(f"HTF error: {e}")
        return df

    def _regime(self, df):
        df["adx"] = (df["atr"] / (df["close"] + 1e-9) * 500).clip(0, 100)
        rank = df["atr"].rolling(100, min_periods=10).rank(pct=True)
        df["volatility_regime"] = np.select([rank < 0.33, rank > 0.66], [0, 2], default=1)
        df["trend_strength"]    = df["adx"] / 50.0
        df["market_regime"]     = (df["adx"] > 25).astype(float)
        return df

    def _order_flow(self, df):
        mfv = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / (df["high"] - df["low"] + 1e-9) * df["volume"]
        df["cmf"] = mfv.rolling(21).sum() / (df["volume"].rolling(21).sum() + 1e-9)
        return df

    def _classic_patterns(self, df, config):
        pattern_cols = [
            "hs_pattern","hs_direction","hs_strength","hs_valid",
            "double_pattern","double_direction","double_strength","double_valid",
            "triple_pattern","triple_direction","triple_strength","triple_valid",
            "triangle_pattern","triangle_direction","triangle_strength",
            "flag_pattern","flag_direction","flag_strength",
            "wedge_pattern","wedge_direction","wedge_strength",
            "channel_pattern","channel_direction","channel_strength",
            "cup_handle_pattern","cup_handle_strength","cup_handle_valid",
            "rectangle_pattern","rectangle_direction","rectangle_strength",
            "pattern_age","pattern_volume_confirm",
        ]
        for col in pattern_cols:
            if col not in df.columns: df[col] = 0.0

        hi, lo, cl = df["high"].values, df["low"].values, df["close"].values
        atr_v  = df["atr"].values
        n      = len(df)
        window = config.get("pattern_window", 20)

        for i in range(window * 2, n):
            a     = max(atr_v[i], 1e-9)
            seg_h = hi[i - window:i + 1]
            seg_l = lo[i - window:i + 1]

            # Double Top
            h_max  = np.max(seg_h); idx1 = int(np.argmax(seg_h))
            seg_h2 = seg_h.copy(); seg_h2[idx1] = 0
            idx2   = int(np.argmax(seg_h2)); h_max2 = seg_h2[idx2]
            if abs(h_max - h_max2) / a < 1.5 and abs(idx1 - idx2) > 3:
                df.at[i, "double_pattern"]   = 1.0
                df.at[i, "double_direction"] = -1.0
                df.at[i, "double_strength"]  = min(1.0, 1.0 - abs(h_max - h_max2) / (a * 1.5 + 1e-9))
                valley = np.min(seg_l[min(idx1, idx2): max(idx1, idx2) + 1])
                df.at[i, "double_valid"] = float(cl[i] < valley)

            # Double Bottom
            l_min  = np.min(seg_l); idx3 = int(np.argmin(seg_l))
            seg_l2 = seg_l.copy(); seg_l2[idx3] = 1e9
            idx4   = int(np.argmin(seg_l2)); l_min2 = seg_l2[idx4]
            if abs(l_min - l_min2) / a < 1.5 and abs(idx3 - idx4) > 3:
                df.at[i, "double_pattern"]   = 1.0
                df.at[i, "double_direction"] = 1.0
                df.at[i, "double_strength"]  = min(1.0, 1.0 - abs(l_min - l_min2) / (a * 1.5 + 1e-9))
                peak = np.max(hi[min(idx3, idx4): max(idx3, idx4) + 1])
                df.at[i, "double_valid"] = float(cl[i] > peak)

            # Flag
            pm = abs(cl[i] - cl[i - window]) / a
            rr = (np.max(hi[i - 5:i + 1]) - np.min(lo[i - 5:i + 1])) / a
            if pm > 5 and rr < 2:
                df.at[i, "flag_pattern"]   = 1.0
                df.at[i, "flag_direction"] = 1.0 if cl[i] > cl[i - window] else -1.0
                df.at[i, "flag_strength"]  = min(1.0, pm / 10)

        # Pattern Age
        has_any = ((df["double_pattern"] + df["flag_pattern"]) > 0)
        count = 999; bars = []
        for v_val in has_any:
            count = 0 if v_val else min(count + 1, 999)
            bars.append(count)
        df["pattern_age"] = bars
        return df

    def _harmonic(self, df):
        for col in ["harmonic_pattern","harmonic_type","harmonic_direction",
                    "harmonic_strength","harmonic_prz","harmonic_prz_high",
                    "harmonic_prz_low","harmonic_valid"]:
            if col not in df.columns: df[col] = 0.0
        return df

    def _elliott(self, df):
        for col in ["elliott_impulse","elliott_wave_num","elliott_corrective",
                    "elliott_wave3","elliott_bullish","elliott_strength",
                    "elliott_extended_w3","elliott_diagonal","elliott_valid",
                    "elliott_w1_len","elliott_w3_len","elliott_w5_len"]:
            if col not in df.columns: df[col] = 0.0
        return df

    def _meta(self, df, max_age=20):
        pcols = ["hs_pattern","double_pattern","triple_pattern","triangle_pattern",
                 "flag_pattern","wedge_pattern","channel_pattern","cup_handle_pattern",
                 "rectangle_pattern","harmonic_pattern","elliott_impulse","elliott_corrective"]
        df["pattern_count"]   = df[[c for c in pcols if c in df.columns]].clip(0, 1).sum(axis=1)
        df["pattern_cluster"] = (df.get("harmonic_pattern", 0) + df.get("hs_pattern", 0) +
                                  df.get("double_pattern",  0))
        df["strong_cluster"]  = (df["pattern_cluster"] >= 2).astype(float)

        df["pattern_quality"] = (
            df.get("harmonic_strength", pd.Series(0.0, index=df.index)) * 3.0 +
            df.get("hs_strength",       pd.Series(0.0, index=df.index)) * 2.5 +
            df.get("double_strength",   pd.Series(0.0, index=df.index)) * 1.5 +
            df.get("flag_strength",     pd.Series(0.0, index=df.index)) * 1.0
        )
        qmax = df["pattern_quality"].max()
        df["pattern_quality"] = df["pattern_quality"] / (qmax + 1e-9)

        vcols = [c for c in ["hs_valid","double_valid","triple_valid",
                              "cup_handle_valid","harmonic_valid","elliott_valid"]
                 if c in df.columns]
        df["pattern_valid"] = (df[vcols].sum(axis=1) > 0).astype(float) if vcols else 0.0

        dcols = [c for c in ["hs_direction","double_direction","triple_direction",
                              "triangle_direction","harmonic_direction","elliott_bullish"]
                 if c in df.columns]
        df["direction_consensus"] = df[dcols].mean(axis=1) if dcols else 0.0

        df["bars_since_pattern"] = df.get("pattern_age", pd.Series(999, index=df.index))
        df["pattern_freshness"]  = 1.0 / (df["bars_since_pattern"] + 1)
        df["pattern_expired"]    = (df["bars_since_pattern"] > max_age).astype(float)

        htf_col = df.get("htf_trend", pd.Series(0, index=df.index))
        df["pattern_htf_aligned"] = (
            ((df["direction_consensus"] > 0) & (htf_col > 0)) |
            ((df["direction_consensus"] < 0) & (htf_col < 0))
        ).astype(float)

        vc = df.get("pattern_volume_confirm", pd.Series(0, index=df.index))
        df["pattern_with_volume"] = ((df["pattern_count"] >= 1) & (vc == 1)).astype(float)
        df["pattern_score"] = (
            df["pattern_quality"] * df["pattern_freshness"] *
            (1.0 + df["pattern_htf_aligned"] * 0.6) *
            (1.0 + df["pattern_with_volume"] * 0.3) *
            (1.0 + df["pattern_valid"] * 0.5)
        )
        prz_h = df.get("harmonic_prz_high", pd.Series(0, index=df.index)).shift(1).fillna(0)
        prz_l = df.get("harmonic_prz_low",  pd.Series(0, index=df.index)).shift(1).fillna(0)
        df["in_prz"]      = ((df["close"] >= prz_l) & (df["close"] <= prz_h) & (prz_h > 0)).astype(float)
        df["dist_to_prz"] = (df["close"] - (prz_h + prz_l) / 2).abs() / (df["atr"] + 1e-9)
        return df


# ─────────────────────────────────────────────────────────────
#  Harmonic Pattern Detector  (Harmonic Patterns School)
# ─────────────────────────────────────────────────────────────
#
#  المهمة: كاشف حقيقي لأنماط الهارمونيك (Gartley/Butterfly/Bat/Crab)
#  مبني على نسب فيبوناتشي بين 5 نقاط سوينج XABCD.
#
#  ● مش feature engineer كامل — بيرجع نتيجة واحدة بس (آخر نمط ظاهر)
#    مش عمود لكل شمعة، لأن مدرسة Harmonic بتستخدم موديل الكلاسيك
#    (بكل الـ 220 فيتشور) وبتفلتره بس بناءً على النتيجة دي.
#  ● بيبحث في نافذة (window=100 شمعة) ويقبل النمط لو نقطة D اتكوّنت
#    خلال آخر max_bars_since شمعة (افتراضي 15) — السعر لسه في
#    منطقة الانعكاس تقريباً.
#  ● dist_to_prz فيتشور مستمر (مش 0/1) بيقيس قد إيه السعر قريب من
#    منطقة الانعكاس نسبةً لـ ATR — بيدخل في حساب قوة التعزيز.
#  ● مفيش تدريب على النتيجة دي — بس فلترة منطقية فوق موديل الكلاسيك.
# ─────────────────────────────────────────────────────────────
class HarmonicPatternDetector:

    # نسب فيبوناتشي المعيارية لكل نمط.
    # القيم الوحيدة = نسبة محكمة (نتساهل بـ tolerance)، والـ tuple = نطاق مقبول.
    PATTERN_RATIOS = {
        "gartley": {
            "AB_XA": 0.618,
            "BC_AB": (0.382, 0.886),
            "CD_BC": (1.272, 1.618),
            "AD_XA": 0.786,
        },
        "butterfly": {
            "AB_XA": 0.786,
            "BC_AB": (0.382, 0.886),
            "CD_BC": (1.618, 2.618),
            "AD_XA": 1.272,
        },
        "bat": {
            "AB_XA": (0.382, 0.500),
            "BC_AB": (0.382, 0.886),
            "CD_BC": (1.618, 2.618),
            "AD_XA": 0.886,
        },
        "crab": {
            "AB_XA": (0.382, 0.618),
            "BC_AB": (0.382, 0.886),
            "CD_BC": (2.240, 3.618),
            "AD_XA": 1.618,
        },
    }

    def __init__(self, tolerance: float = 0.12, swing_lookback: int = 3):
        # tolerance: السماحية في مطابقة نسب فيبو (±12% افتراضياً)
        # swing_lookback: عدد الشموع يمين/شمال لتأكيد السوينج (fractal)
        self.tolerance = tolerance
        self.swing_lookback = swing_lookback

    # ── 1) استخراج السوينجات (fractals) على نافذة محددة ────────────
    def _find_swings(self, df: pd.DataFrame):
        h = df["high"].values
        l = df["low"].values
        n = len(df)
        lb = self.swing_lookback
        swings = []  # list of (index_in_df, price, 'H' | 'L')
        for i in range(lb, n - lb):
            wh = h[i - lb: i + lb + 1]
            wl = l[i - lb: i + lb + 1]
            # قمة مؤكدة: أعلى قيمة فريدة في النافذة
            if h[i] == wh.max() and (wh == h[i]).sum() == 1:
                swings.append((i, float(h[i]), 'H'))
            # قاع مؤكد: أدنى قيمة فريدة في النافذة
            elif l[i] == wl.min() and (wl == l[i]).sum() == 1:
                swings.append((i, float(l[i]), 'L'))
        return swings

    # ── 2) فحص هل نسبة فعلية تقع ضمن هدف (رقم واحد أو نطاق) ────────
    def _match_ratio(self, actual: float, target) -> bool:
        if actual is None or actual <= 0 or not np.isfinite(actual):
            return False
        if isinstance(target, tuple):
            lo, hi = target
            return lo * (1 - self.tolerance) <= actual <= hi * (1 + self.tolerance)
        # هدف مفرد ± tolerance
        return abs(actual - target) / target <= self.tolerance

    # ── 3) الكاشف الأساسي — بيرجع آخر نمط تكوّن حديثاً ─────────────
    def detect_last_pattern(
        self,
        df: pd.DataFrame,
        window: int = 100,
        max_bars_since: int = 15,
    ) -> dict:
        """
        بيدور على آخر نمط هارمونيك في آخر `window` شمعة، بشرط إن نقطة
        الاكتمال (D) تكون خلال آخر `max_bars_since` شمعة — عشان
        الإشارة تكون لسه فعّالة (السعر لسه في منطقة PRZ تقريباً).
        بيرجع dict حتى لو مفيش نمط (بـ found=False) عشان الكود اللي فوقه
        يعامل الحالتين موحد بدون try/except.
        """
        # نقص شمعات → نتيجة فاضية آمنة
        if df is None or len(df) < 40:
            return self._null_result()

        eff_window = min(window, len(df))
        recent = df.iloc[-eff_window:].reset_index(drop=True)
        offset = len(df) - eff_window  # لتحويل الفهارس النسبية لفهارس df الأصلية

        swings = self._find_swings(recent)
        if len(swings) < 5:
            return self._null_result()

        n_last = len(df) - 1
        current_price = float(df["close"].iloc[-1])
        # تقدير ATR بسيط (لو مش موجود عمود ATR في df الخام)
        rng = (df["high"].iloc[-14:] - df["low"].iloc[-14:]).mean()
        atr_est = float(rng) if rng and np.isfinite(rng) and rng > 0 else current_price * 0.005

        best = None

        # نبدأ من أحدث 5 سوينجات ونرجع للخلف — أول نمط نلاقيه هو الأحدث
        for start in range(len(swings) - 5, -1, -1):
            X, A, B, C, D = swings[start: start + 5]
            types = (X[2], A[2], B[2], C[2], D[2])

            # لازم يبقى فيه تبادل قمم/قيعان صحيح
            if types == ('L', 'H', 'L', 'H', 'L'):
                direction = 1        # bullish — D قاع، متوقع صعود
            elif types == ('H', 'L', 'H', 'L', 'H'):
                direction = -1       # bearish — D قمة، متوقع هبوط
            else:
                continue

            # التحقق من تكوّن D حديثاً (خلال آخر max_bars_since شمعة)
            d_idx_orig = offset + D[0]
            bars_since = n_last - d_idx_orig
            if bars_since < 0 or bars_since > max_bars_since:
                continue

            # حساب أطوال الأضلاع (بالقيم المطلقة).
            # مهم: AD في مصطلح الهارمونيك = تراجع D عن A كنسبة من XA
            # يعني |A - D|، مش |X - D|. ده الفرق اللي بيحدد لو النمط
            # Gartley (0.786) ولا Butterfly (1.272) ولا Bat (0.886) ولا Crab (1.618).
            xa = abs(A[1] - X[1])
            ab = abs(B[1] - A[1])
            bc = abs(C[1] - B[1])
            cd = abs(D[1] - C[1])
            ad = abs(D[1] - A[1])

            if xa < 1e-9 or ab < 1e-9 or bc < 1e-9:
                continue

            ab_xa = ab / xa
            bc_ab = bc / ab
            cd_bc = cd / bc
            ad_xa = ad / xa

            # نجرب كل نمط ونشوف مين يطابق النسب الأربعة
            for name, ratios in self.PATTERN_RATIOS.items():
                if (self._match_ratio(ab_xa, ratios["AB_XA"]) and
                        self._match_ratio(bc_ab, ratios["BC_AB"]) and
                        self._match_ratio(cd_bc, ratios["CD_BC"]) and
                        self._match_ratio(ad_xa, ratios["AD_XA"])):

                    # PRZ = نطاق حول نقطة D (±1.5×ATR) — منطقة الانعكاس المتوقعة
                    prz_mid  = D[1]
                    prz_high = prz_mid + atr_est * 1.5
                    prz_low  = prz_mid - atr_est * 1.5

                    in_prz      = 1 if prz_low <= current_price <= prz_high else 0
                    dist_to_prz = abs(current_price - prz_mid) / max(atr_est, 1e-9)

                    # قوة الإشارة = خليط من:
                    #   ● حداثة النمط (كل ما D أقرب للحاضر كل ما أقوى)
                    #   ● قرب السعر الحالي من PRZ (كل ما أقرب كل ما أقوى)
                    freshness     = 1.0 - (bars_since / max(max_bars_since, 1))
                    prz_proximity = 1.0 / (1.0 + dist_to_prz)   # 1 لو داخلها، أقل لو بعيد
                    strength      = float(0.55 * freshness + 0.45 * prz_proximity)
                    strength      = max(0.0, min(1.0, strength))

                    result = {
                        "found":       True,
                        "type":        name,
                        "direction":   direction,
                        "strength":    strength,
                        "prz_high":    float(prz_high),
                        "prz_low":     float(prz_low),
                        "prz_mid":     float(prz_mid),
                        "bars_since":  int(bars_since),
                        "in_prz":      int(in_prz),
                        "dist_to_prz": float(dist_to_prz),
                    }
                    if best is None or result["strength"] > best["strength"]:
                        best = result
                    break  # نمط واحد لكل مجموعة سوينجات كفاية

            # لو لقينا نمط للمجموعة الأحدث، نوقف — بندور على الأحدث بس
            if best is not None:
                break

        return best if best is not None else self._null_result()

    @staticmethod
    def _null_result() -> dict:
        return {
            "found":       False,
            "type":        None,
            "direction":   0,
            "strength":    0.0,
            "prz_high":    0.0,
            "prz_low":     0.0,
            "prz_mid":     0.0,
            "bars_since":  999,
            "in_prz":      0,
            "dist_to_prz": 999.0,
        }


# ─────────────────────────────────────────────────────────────
#  Technical Feature Engineer  (Indicators School)
# ─────────────────────────────────────────────────────────────
class TechnicalFeatureEngineer:

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy().reset_index(drop=True)
        df = self._time(df)
        df = self._indicators(df)
        df = self._trend(df)
        df = self._structure(df)
        df = self._sr(df)
        df = self._volume(df)
        excl = {"datetime","open","high","low","close","volume",
                "hour","minute","day_of_week","hour_sin","hour_cos",
                "minute_sin","minute_cos","is_asia","is_london","is_ny","is_overlap","is_friday"}
        for col in [c for c in df.columns if c not in excl]:
            df[col] = df[col].shift(1)
        return df.ffill().fillna(0)

    def _time(self, df):
        df["hour"]        = df["datetime"].dt.hour
        df["day_of_week"] = df["datetime"].dt.dayofweek
        df["minute"]      = df["datetime"].dt.minute
        df["hour_sin"]    = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"]    = np.cos(2 * np.pi * df["hour"] / 24)
        df["minute_sin"]  = np.sin(2 * np.pi * df["minute"] / 60)
        df["minute_cos"]  = np.cos(2 * np.pi * df["minute"] / 60)
        h = df["hour"]
        df["is_asia"]    = ((h >= 0)  & (h < 9)).astype(int)
        df["is_london"]  = ((h >= 8)  & (h < 17)).astype(int)
        df["is_ny"]      = ((h >= 13) & (h < 22)).astype(int)
        df["is_overlap"] = ((h >= 13) & (h < 17)).astype(int)
        df["is_friday"]  = (df["day_of_week"] == 4).astype(int)
        return df

    def _indicators(self, df):
        c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
        df["ema_12"]  = c.ewm(span=12).mean()
        df["ema_26"]  = c.ewm(span=26).mean()
        df["ema_50"]  = c.ewm(span=50).mean()
        df["ema_200"] = c.ewm(span=200).mean()
        df["sma_50"]  = c.rolling(50).mean()
        df["sma_200"] = c.rolling(200).mean()
        df["macd"]        = df["ema_12"] - df["ema_26"]
        df["macd_signal"] = df["macd"].ewm(span=9).mean()
        df["macd_hist"]   = df["macd"] - df["macd_signal"]
        delta    = c.diff()
        avg_gain = delta.clip(lower=0).rolling(14).mean()
        avg_loss = (-delta.clip(upper=0)).rolling(14).mean()
        df["rsi"]     = 100 - (100 / (1 + avg_gain / (avg_loss + 1e-9)))
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        df["atr"]     = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c
        df["volume_sma"]   = v.rolling(20).mean()
        df["volume_ratio"] = v / (df["volume_sma"] + 1e-9)
        df["returns"]        = c.pct_change()
        df["volatility"]     = df["returns"].rolling(20).std()
        df["high_low_pct"]   = (h - l) / c
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["dist_to_ema50"]  = (c - df["ema_50"])  / c
        df["dist_to_ema200"] = (c - df["ema_200"]) / c
        df["body_size"]      = abs(c - o)
        df["wick_size"]      = (h - l) - df["body_size"]
        df["body_ratio"]     = df["body_size"] / (df["wick_size"] + 1e-9)
        df["close_open_pct"] = (c - o) / (o + 1e-9)
        return df

    def _trend(self, df):
        df["trend_filter"]    = (df["ema_50"] > df["ema_200"]).astype(int)
        df["ema_slope_50"]    = df["ema_50"].diff(3)  / (df["close"] + 1e-9)
        df["ema_slope_200"]   = df["ema_200"].diff(3) / (df["close"] + 1e-9)
        df["price_vs_ema50"]  = (df["close"] > df["ema_50"]).astype(int)
        df["price_vs_ema200"] = (df["close"] > df["ema_200"]).astype(int)
        df["trend_strength"]  = (df["ema_50"] - df["ema_200"]) / (df["close"] + 1e-9)
        return df

    def _structure(self, df, window=10):
        hi, lo = df["high"], df["low"]
        rh  = hi.rolling(window).max(); rl = lo.rolling(window).min()
        prh = rh.shift(window);         prl = rl.shift(window)
        df["hh"] = (rh > prh).astype(int); df["hl"] = (rl > prl).astype(int)
        df["lh"] = (rh < prh).astype(int); df["ll"] = (rl < prl).astype(int)
        df["market_structure"] = np.where(
            (df["hh"] == 1) & (df["hl"] == 1),  1,
            np.where((df["lh"] == 1) & (df["ll"] == 1), -1, 0)
        )
        df["bos_up"]   = (df["close"] > rh.shift(1)).astype(int)
        df["bos_down"] = (df["close"] < rl.shift(1)).astype(int)
        return df

    def _sr(self, df, window=20):
        c = df["close"]
        df["resistance"]         = df["high"].rolling(window).max()
        df["support"]            = df["low"].rolling(window).min()
        df["dist_to_resistance"] = (df["resistance"] - c) / (c + 1e-9)
        df["dist_to_support"]    = (c - df["support"])    / (c + 1e-9)
        df["near_resistance"]    = (df["dist_to_resistance"] < 0.001).astype(int)
        df["near_support"]       = (df["dist_to_support"]    < 0.001).astype(int)
        sr_range      = df["resistance"] - df["support"]
        df["sr_dist"] = (c - df["support"]) / (sr_range + 1e-9)
        return df

    def _volume(self, df):
        c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
        tp = (h + l + c) / 3
        df["vwap"]          = (tp * v).rolling(288, min_periods=1).sum() / (v.rolling(288, min_periods=1).sum() + 1e-9)
        df["dist_to_vwap"]  = (c - df["vwap"]) / (df["vwap"] + 1e-9)
        df["price_vs_vwap"] = (c > df["vwap"]).astype(int)
        bull_vol = v.where(c > c.shift(1), 0)
        bear_vol = v.where(c < c.shift(1), 0)
        vol_sma  = v.rolling(20).mean()
        df["vol_zone_bull"] = bull_vol.rolling(20).mean() / (vol_sma + 1e-9)
        df["vol_zone_bear"] = bear_vol.rolling(20).mean() / (vol_sma + 1e-9)
        obv_dir       = np.sign(c.diff())
        df["obv"]     = (v * obv_dir).cumsum()
        df["obv_sma"] = df["obv"].rolling(20).mean()
        df["obv_slope"]    = df["obv"].diff(5) / (df["obv"].abs() + 1e-9)
        df["volume_surge"] = (v > vol_sma * 2).astype(int)
        return df


# ══════════════════════════════════════════════════════════════
# ④ب  ICT / SMC FEATURE ENGINEERS (ذاتية الاحتواء بالكامل)
# ══════════════════════════════════════════════════════════════
# نفس الكلاسات بالظبط من gold_ict_model.py / gold_smc_model.py —
# منقولة هنا كاملة عشان التوصية تشتغل حتى لو مفيش أي ملف خارجي
# غير fast.py نفسه على السيرفر، بالظبط زي ClassicFeatureEngineer
# وTechnicalFeatureEngineer فوق.

class ICTFeatureEngineer:
    """
    Feature engineer مدرسة ICT — منقولة بالكامل من gold_ict_model.py
    (الجزء الخاص ببناء الفيتشورز بس، بدون منطق التدريب/الهدف/المعايرة
    اللي مالوش لازمة وقت التوصية اللحظية). ذاتية الاحتواء بالكامل —
    مفيش أي استيراد خارجي لملف تاني.
    """
    def __init__(self):
        self.feature_columns = None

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
        h, l, c = df["high"].values, df["low"].values, df["close"].values
        n = len(df)
        fvg_bull = np.zeros(n); fvg_bear = np.zeros(n)
        fvg_bull_top = np.full(n, np.nan); fvg_bull_bot = np.full(n, np.nan)
        fvg_bear_top = np.full(n, np.nan); fvg_bear_bot = np.full(n, np.nan)

        for i in range(2, n):
            if l[i] > h[i - 2]:                      # Bullish FVG
                fvg_bull[i] = 1
                fvg_bull_top[i] = l[i]
                fvg_bull_bot[i] = h[i - 2]
            if h[i] < l[i - 2]:                       # Bearish FVG
                fvg_bear[i] = 1
                fvg_bear_top[i] = l[i - 2]
                fvg_bear_bot[i] = h[i]

        df["fvg_bullish"] = fvg_bull.astype(int)
        df["fvg_bearish"] = fvg_bear.astype(int)

        # آخر FVG معروف (ffill) + نسبة امتلائه بالسعر الحالي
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

        cur_bull_top = cur_bull_bot = np.nan
        cur_bear_top = cur_bear_bot = np.nan
        cur_bull_mitigated = cur_bear_mitigated = False
        cur_bull_broken = cur_bear_broken = False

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
                        break
                    if c[j] < o[j] and back > 1:
                        break

            # تتبع الـ mitigation: هل السعر الحالي رجع لمنطقة الـ OB بعد تكوينه؟
            if not np.isnan(cur_bull_bot) and l[i] <= cur_bull_top and not cur_bull_mitigated:
                cur_bull_mitigated = True
            if not np.isnan(cur_bear_top) and h[i] >= cur_bear_bot and not cur_bear_mitigated:
                cur_bear_mitigated = True

            # Breaker: اتـ mitigated وبعدين السعر قفل بره المنطقة بالكامل (اتكسر فعلاً)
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
        return df

    # ── 7) Liquidity: Equal Highs/Lows + Sweeps (صيد الوقف) ──
    def add_liquidity(self, df, eq_tol=0.0008, sweep_lookback=20):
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

    # ── 10) Confluence Score: دمج كل إشارات ICT في مقياس واحد لكل اتجاه.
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
        # نفس قوة فجوة لسه طازجة 100%. بنضرب في (1 - نسبة الامتلاء).
        fvg_bull_freshness = (1 - df.get("bull_fvg_fill_pct", pd.Series(0, index=df.index)).fillna(0)).clip(0, 1)
        fvg_bear_freshness = (1 - df.get("bear_fvg_fill_pct", pd.Series(0, index=df.index)).fillna(0)).clip(0, 1)
        fvg_bull_component = df.get("fvg_bullish", 0) * 1.0 + (1 - df.get("fvg_bullish", 0)) * (
            0.4 * fvg_bull_freshness * (df.get("dist_to_bull_fvg", pd.Series(0, index=df.index)).abs() < 0.003).astype(int)
        )
        fvg_bear_component = df.get("fvg_bearish", 0) * 1.0 + (1 - df.get("fvg_bearish", 0)) * (
            0.4 * fvg_bear_freshness * (df.get("dist_to_bear_fvg", pd.Series(0, index=df.index)).abs() < 0.003).astype(int)
        )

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
        # بوابة جودة: هل الإعداد قوي بما يكفي (≥3 عناصر متفقة تقريباً)؟
        # ده فيتشور مباشر يقدر الموديل يستخدمه كفلتر بدل ما يستنتجه بنفسه.
        df["ict_high_quality_bull"] = (df["ict_confluence_bull"] >= 0.6).astype(int)
        df["ict_high_quality_bear"] = (df["ict_confluence_bear"] >= 0.6).astype(int)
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

class SMCFeatureEngineer:
    """
    Feature engineer مدرسة SMC — منقولة بالكامل من gold_smc_model.py،
    نفس المبدأ: بناء فيتشورز بس، ذاتية الاحتواء بالكامل.
    """
    def __init__(self):
        self.feature_columns = None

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
    def add_liquidity(self, df, eq_tol=0.0008, sweep_lookback=20):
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


# ══════════════════════════════════════════════════════════════
# ⑤  SIGNAL ENGINE
# ══════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════
# ICT / SMC — دمج فيتشورز HTF وقت التشغيل (Live)
# ══════════════════════════════════════════════════════════════
# نفس فكرة MultiTimeframeBuilder.merge_htf_bias في ملفات التدريب، لكن
# بدل ما نستخدم آلية الجلب الثقيلة بتاعتهم (اللي بتسحب سنين من التاريخ
# لكل مرة)، بنستخدم GoldDataFetcher السريع بتاع الـ API نفسه — أسرع
# بكتير ومناسب لطلب توصية لحظي.
HTF_MERGE_FEATURES = [
    "market_structure_trend", "trend_filter", "pd_position",
    "is_premium", "is_discount", "atr_pct", "bos_up", "bos_down",
    "choch_bullish", "choch_bearish",
]


def _apply_htf_merge_and_boost(feat_df, mm, school, tf_key, config, fetcher, symbol):
    """
    يضيف أعمدة htf_{tf_key}_* لآخر صف في feat_df، وبعدين يعيد حساب
    boost الـ Confluence بمحاذاة HTF بنفس الصيغة المستخدمة وقت التدريب.
    بنجيب إعدادات الفريم الأعلى (swing_lookback، إلخ) من نفس موديل
    الفريم الأعلى المحمّل فعلاً في ModelsManager — مفيش حاجة لأي
    TIMEFRAME_CONFIG خارجي، لأن كل موديل بيحمل إعداداته جوه ملفه.
    لو أي حاجة فشلت (بيانات HTF غير كافية، الفريم الأعلى مش محمّل،
    خطأ شبكة...)، بيرجع feat_df زي ما هي من غير HTF — الموديل هياخد
    صفر لأعمدة HTF المفقودة بدل ما الطلب كله يفشل.
    """
    larger_tf = config.get("larger_tf")
    if not larger_tf or not mm.is_loaded(school, larger_tf):
        return feat_df
    try:
        htf_config = mm.get(school, larger_tf)["config"]
        htf_raw = fetcher.fetch(larger_tf, symbol)
        if htf_raw.empty or len(htf_raw) < 50:
            logger.warning(f"[{school}/{tf_key}] بيانات HTF ({larger_tf}) غير كافية للدمج")
            return feat_df

        FE = ICTFeatureEngineer if school == "ict" else SMCFeatureEngineer
        htf_feat = FE().create_features(htf_raw, htf_config, shift=True)
        if htf_feat.empty:
            return feat_df
        last_htf = htf_feat.iloc[-1]

        for col in HTF_MERGE_FEATURES:
            feat_df[f"htf_{tf_key}_{col}"] = float(last_htf[col]) if col in htf_feat.columns else 0.0

        conf_prefix = "ict_confluence" if school == "ict" else "smc_confluence"
        htf_trend_col = f"htf_{tf_key}_market_structure_trend"
        if htf_trend_col in feat_df.columns and f"{conf_prefix}_bull" in feat_df.columns:
            htf_trend = feat_df[htf_trend_col]
            htf_bull_align = (htf_trend == 1).astype(int)
            htf_bear_align = (htf_trend == -1).astype(int)
            feat_df[f"{conf_prefix}_bull_htf"] = (
                feat_df[f"{conf_prefix}_bull"] *
                (1.0 + 0.5 * htf_bull_align - 0.3 * htf_bear_align).clip(0.2, 1.5)
            )
            feat_df[f"{conf_prefix}_bear_htf"] = (
                feat_df[f"{conf_prefix}_bear"] *
                (1.0 + 0.5 * htf_bear_align - 0.3 * htf_bull_align).clip(0.2, 1.5)
            )
            feat_df[f"{conf_prefix}_net_htf"] = (
                feat_df[f"{conf_prefix}_bull_htf"] - feat_df[f"{conf_prefix}_bear_htf"]
            )
            if school == "smc":
                strong_bull_setup = feat_df[f"{conf_prefix}_bull"] >= 0.5
                strong_bear_setup = feat_df[f"{conf_prefix}_bear"] >= 0.5
                feat_df["htf_confluence_filter_bull_pass"] = (
                    strong_bull_setup & (htf_bull_align == 1)
                ).astype(int)
                feat_df["htf_confluence_filter_bear_pass"] = (
                    strong_bear_setup & (htf_bear_align == 1)
                ).astype(int)
    except Exception as e:
        logger.warning(f"[{school}/{tf_key}] فشل دمج HTF ({larger_tf}): {e}")
    return feat_df


class SignalEngine:

    def __init__(self, mm: ModelsManager, fetcher: GoldDataFetcher):
        self.mm      = mm
        self.fetcher = fetcher
        self.cfe     = ClassicFeatureEngineer()
        self.tfe     = TechnicalFeatureEngineer()
        # كاشف الأنماط الهارمونية — بيتّبنى مرة واحدة (stateless)
        # ومدرسة "harmonic" بتستخدمه فوق نتايج موديل الكلاسيك.
        self.hpd     = HarmonicPatternDetector(tolerance=0.12, swing_lookback=3)

    async def generate(
        self,
        school:    str,
        timeframe: str,
        lang:      str,
        symbol:    str = "XAU/USD",
    ) -> dict:
        t = get_t(lang)

        # ── Harmonic School routing ─────────────────────────────
        # مدرسة "harmonic" مفيهاش موديل خاص. المنطق:
        #   ① بتحمّل نفس ملفات موديل الكلاسيك (بكل الـ 220 فيتشور)
        #   ② بتحسب فيتشورز الكلاسيك زي المعتاد وتاخد الاحتمال prob_up
        #   ③ بعدين تشغّل HarmonicPatternDetector على البيانات الخام
        #   ④ لو النمط متزامن مع اتجاه الكلاسيك → boost الإشارة (تعزيز)
        #   ⑤ لو مفيش نمط → الإشارة زي ما هي من الكلاسيك (مفيش عقوبة)
        # ده بيحقق فكرة "فلتر Harmonic فوق إشارة الكلاسيك (الأنضف)".
        model_school = "classic" if school == "harmonic" else school

        # 1. موديل — لو المدرسة harmonic بنستخدم موديل الكلاسيك المحمّل
        bundle          = self.mm.get(model_school, timeframe)
        model           = bundle["model"]
        scaler          = bundle["scaler"]
        feature_columns = bundle["feature_columns"]
        config          = bundle["config"]

        # 2. بيانات — symbol ديناميكي
        raw_df = self.fetcher.fetch(timeframe, symbol)
        if raw_df.empty or len(raw_df) < 50:
            raise RuntimeError("بيانات غير كافية من TwelveData")

        # 3. feature engineering
        if school == "classic":
            feat_df = self.cfe.build(raw_df, config)
        elif school == "harmonic":
            # فيتشورز الكلاسيك كاملة — الموديل بيشتغل على نفس الـ 220
            # فيتشور بالظبط زي مدرسة classic؛ الفرق الوحيد إن هنا هنركب
            # فلتر هارمونيك فوق النتيجة بعد الـ predict.
            feat_df = self.cfe.build(raw_df, config)
        elif school == "technical":
            feat_df = self.tfe.build(raw_df)
        elif school in ("ict", "smc"):
            FE = ICTFeatureEngineer if school == "ict" else SMCFeatureEngineer
            feat_df = FE().create_features(raw_df, config, shift=True)
            feat_df = _apply_htf_merge_and_boost(
                feat_df, self.mm, school, timeframe, config, self.fetcher, symbol
            )
        else:
            raise HTTPException(400, f"school غير معروف: {school}")

        # 4. align columns — أضف أعمدة ناقصة بصفر
        for mc in [c for c in feature_columns if c not in feat_df.columns]:
            feat_df[mc] = 0.0
        missing = [c for c in feature_columns if c not in feat_df.columns]
        if missing:
            logger.warning(f"أعمدة مفقودة: {missing[:5]}")

        # 5. predict
        last_row    = feat_df[feature_columns].iloc[[-1]].fillna(0)
        last_scaled = scaler.transform(last_row)
        prob_up     = float(model.predict_proba(last_scaled)[0][1])

        # ── 5.b) فلتر Harmonic — يشتغل بس لمدرسة "harmonic" ─────
        # بيعزّز الاحتمال (prob_up) لو النمط الهارمونيك الأحدث في نافذة
        # الـ 15 شمعة الأخيرة متزامن مع اتجاه الكلاسيك. مفيش عقوبة
        # على غياب النمط — الاحتمال يفضل زي ما هو.
        harmonic_info = None
        original_prob_up = prob_up
        if school == "harmonic":
            harmonic_info = self.hpd.detect_last_pattern(
                raw_df, window=100, max_bars_since=15
            )
            if harmonic_info["found"]:
                p_dir    = harmonic_info["direction"]   # +1 صاعد / -1 هابط
                p_strn   = harmonic_info["strength"]    # 0..1
                in_prz   = harmonic_info["in_prz"]      # 0 أو 1
                # مضاعف قرب PRZ: لو داخل المنطقة العلاوة أكبر
                prz_mult = 1.0 + 0.5 * in_prz

                # الحد الأقصى للتعزيز — 0.15 نقطة احتمال (كافي يقلب
                # 0.60 lean إلى 0.75 strong، من غير ما يخلي أي نمط
                # يقفل الاحتمال قرب 1.0 من غير أساس ماركت).
                MAX_BOOST = 0.15

                if prob_up >= 0.5 and p_dir > 0:
                    # كلاسيك BUY + هارمونيك صاعد → تعزيز صاعد
                    boost   = MAX_BOOST * p_strn * prz_mult
                    prob_up = min(0.95, prob_up + boost)
                elif prob_up < 0.5 and p_dir < 0:
                    # كلاسيك SELL + هارمونيك هابط → تعزيز هابط
                    boost   = MAX_BOOST * p_strn * prz_mult
                    prob_up = max(0.05, prob_up - boost)
                # لو النمط معاكس لاتجاه الكلاسيك — بلاش نقلب الإشارة،
                # بس نضعّفها كتير بسيط (رجوع مسافة صغيرة تجاه 0.5)
                # عشان الـ confidence_label تعكس عدم اليقين.
                elif prob_up >= 0.5 and p_dir < 0:
                    weaken  = 0.05 * p_strn
                    prob_up = max(0.50, prob_up - weaken)
                elif prob_up < 0.5 and p_dir > 0:
                    weaken  = 0.05 * p_strn
                    prob_up = min(0.50, prob_up + weaken)

        # 6. decision
        buy_th  = config.get("buy_threshold",  0.65)
        sell_th = config.get("sell_threshold", 0.35)

        # ── حماية من عتبات متطرفة غير عملية ──────────────────────
        # بعض الموديلات القديمة اتعايرت وقت التدريب على شريحة معايرة
        # صغيرة، وفي حالات نادرة طلعت عتبة متطرفة جداً (زي buy=0.90)
        # لأن بس أعلى نسبة مئوية من التوزيع عدّت بوابة الربحية. عتبة
        # زي دي عملياً بترجع HOLD طول الوقت في التداول الحي — السوق
        # نادراً ما يديك ثقة 90%+. هنا لو العتبة متطرفة أوي، نرجع
        # لعتبة الفولد (fold_buy_threshold/fold_sell_threshold) اللي
        # اتأكدت فعلاً وقت الـ CV إنها بتولّد صفقات، بحد أدنى معقول
        # برضو عشان منرجعش لعتبة ضعيفة جداً.
        MAX_REASONABLE_BUY, MIN_REASONABLE_SELL = 0.75, 0.25
        if buy_th > MAX_REASONABLE_BUY:
            fb = config.get("fold_buy_threshold")
            if fb and fb < buy_th:
                new_buy_th = max(min(fb, MAX_REASONABLE_BUY), 0.55)
                logger.info(f"[{school}/{timeframe}] buy_threshold متطرف ({buy_th:.3f}) — "
                            f"استخدام {new_buy_th:.3f} بدل منه (مبني على fold_buy_threshold)")
                buy_th = new_buy_th
        if sell_th < MIN_REASONABLE_SELL:
            fs = config.get("fold_sell_threshold")
            if fs and fs > sell_th:
                new_sell_th = min(max(fs, MIN_REASONABLE_SELL), 0.45)
                logger.info(f"[{school}/{timeframe}] sell_threshold متطرف ({sell_th:.3f}) — "
                            f"استخدام {new_sell_th:.3f} بدل منه (مبني على fold_sell_threshold)")
                sell_th = new_sell_th

        # ── منطقة "ميل" (Lean Zone) بين العتبة القوية ونقطة اللاإشارة ──
        # المشكلة اللي ظهرت: حتى بعد تصحيح العتبات المتطرفة، بيفضل فيه
        # نطاق واسع بين sell_th وbuy_th (مثلاً 0.40-0.60) بيترجم كله
        # HOLD، رغم إن احتمال زي 0.58 بيميل واضح لاتجاه معين مقارنة بـ
        # 0.50 المحايدة تماماً. بدل ما نضيع الميل ده، بنضيف منطقة وسيطة:
        # لو الاحتمال عدّى نص المسافة من 0.5 لحد العتبة القوية، تبقى
        # إشارة "ميل" (BUY/SELL بثقة أقل، موضّح في confidence_label)
        # بدل HOLD تلقائي — من غير ما نلغي العتبة القوية نفسها للحالات
        # عالية الثقة.
        lean_buy_th  = 0.5 + (buy_th - 0.5) * 0.5
        lean_sell_th = 0.5 - (0.5 - sell_th) * 0.5

        if prob_up >= buy_th:
            raw_sig, sig_strength = "buy", "strong"
        elif prob_up <= sell_th:
            raw_sig, sig_strength = "sell", "strong"
        elif prob_up >= lean_buy_th:
            raw_sig, sig_strength = "buy", "lean"
        elif prob_up <= lean_sell_th:
            raw_sig, sig_strength = "sell", "lean"
        else:
            raw_sig, sig_strength = "hold", "neutral"

        # 7. entry / sl / tp
        price   = float(raw_df["close"].iloc[-1])
        atr_val = float(feat_df["atr"].iloc[-1]) if "atr" in feat_df.columns else price * 0.001
        sl_mult = config.get("atr_sl_mult", 1.5)
        tp_mult = config.get("atr_tp_mult", 3.0)

        if raw_sig == "buy":
            entry, sl, tp = price, price - sl_mult * atr_val, price + tp_mult * atr_val
        elif raw_sig == "sell":
            entry, sl, tp = price, price + sl_mult * atr_val, price - tp_mult * atr_val
        else:
            entry = sl = tp = price

        # 8. pattern message — نمرّر harmonic_info لمدرسة "harmonic"
        msg = self._pattern_msg(feat_df, school, lang, harmonic_info)

        # 9. confidence label
        if sig_strength == "neutral":
            conf_lbl = t["conf_neutral"]
        elif sig_strength == "lean":
            conf_lbl = t["conf_weak"]
        elif prob_up > 0.80 or prob_up < 0.20:
            conf_lbl = t["conf_strong"]
        else:
            conf_lbl = t["conf_medium"]

        rr = round(tp_mult / sl_mult, 1)

        response = {
            # ── للموبايل ─────────────────────────────
            "signal":           t[raw_sig],       # نص باللغة المطلوبة
            "signal_code":      raw_sig.upper(),   # ثابت: BUY / SELL / HOLD
            "confidence":       round(prob_up, 3),
            "confidence_percent": round(prob_up * 100, 1),
            "confidence_label": conf_lbl,
            "signal_strength":  sig_strength,  # "strong" | "lean" | "neutral"
            # ── أسعار ────────────────────────────────
            "entry":            round(entry, 2),
            "tp":              round(tp, 2),
            "sl":            round(sl, 2),
            "rr_ratio":         f"1:{rr}",
            "current_price":    round(price,   2),
            "atr":              round(atr_val, 2),
            # ── تفاصيل ───────────────────────────────
            "message":          msg,
            "timeframe":        timeframe,
            "school":           school_label(school, lang),
            "lang":             lang,
            "timestamp":        str(raw_df["datetime"].iloc[-1]),
        }

        # ── تفاصيل إضافية لمدرسة Harmonic ─────────────────────
        # قسم "harmonic" في الرد بيوضح: هل النمط اتكشف؟ نوعه،
        # اتجاهه، قوته، مسافة السعر عن PRZ، والاحتمال الأصلي قبل
        # التعزيز — كل ده مفيد للتشخيص والعرض في الواجهة.
        if school == "harmonic":
            hi = harmonic_info or self.hpd._null_result()
            response["harmonic"] = {
                "detected":      bool(hi["found"]),
                "pattern_type":  hi["type"],                    # gartley/butterfly/bat/crab أو None
                "direction":     ("bullish" if hi["direction"] > 0
                                  else ("bearish" if hi["direction"] < 0 else "none")),
                "strength":      round(float(hi["strength"]), 3),
                "in_prz":        bool(hi["in_prz"]),
                "bars_since":    int(hi["bars_since"]),
                "dist_to_prz":   round(float(hi["dist_to_prz"]), 3),
                "prz_high":      round(float(hi["prz_high"]), 2),
                "prz_low":       round(float(hi["prz_low"]), 2),
                # الاحتمال الخام من موديل الكلاسيك قبل التعزيز
                "classic_prob":  round(float(original_prob_up), 3),
                # الاحتمال بعد فلترة/تعزيز الهارمونيك
                "boosted_prob":  round(float(prob_up), 3),
                # مقدار التعزيز الفعلي (0 لو النمط مش موجود أو غير متزامن)
                "boost_applied": round(float(prob_up - original_prob_up), 3),
            }

        return response

    def _pattern_msg(self, df: pd.DataFrame, school: str, lang: str,
                     harmonic_info: Optional[dict] = None) -> str:
        t    = get_t(lang)
        msgs = []

        # ── مدرسة Harmonic: بنستخدم نتايج الكاشف مباشرةً + نضيف الترند العام
        if school == "harmonic":
            hi = harmonic_info
            if hi and hi.get("found"):
                type_key = f"pattern_{hi['type']}"
                if type_key in t:
                    msgs.append(t[type_key])
                # اتجاه النمط
                if hi["direction"] > 0:
                    msgs.append(t["harmonic_boost_bull"])
                elif hi["direction"] < 0:
                    msgs.append(t["harmonic_boost_bear"])
                # موقع السعر من منطقة الانعكاس
                if hi["in_prz"]:
                    msgs.append(t["harmonic_in_prz"])
                elif hi["dist_to_prz"] < 1.5:
                    msgs.append(t["harmonic_near_prz"])
            else:
                msgs.append(t["harmonic_none"])
            # الترند العام كخلفية (زي الكلاسيك)
            if "ema_50" in df.columns and "ema_200" in df.columns:
                e50  = float(df["ema_50"].iloc[-1])
                e200 = float(df["ema_200"].iloc[-1])
                msgs.append(t["uptrend"] if e50 > e200 else t["downtrend"])
            return " | ".join(msgs) if msgs else t["no_pattern"]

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
            }
            for col, label in pmap.items():
                if col in df.columns and float(df[col].iloc[-1]) > 0:
                    msgs.append(label)
        elif school == "technical":
            ms = float(df["market_structure"].iloc[-1]) if "market_structure" in df.columns else 0
            if ms > 0:   msgs.append(t["structure_bullish"])
            elif ms < 0: msgs.append(t["structure_bearish"])
            if df.get("bos_up",   pd.Series([0])).iloc[-1] > 0: msgs.append(t["bos_up"])
            if df.get("bos_down", pd.Series([0])).iloc[-1] > 0: msgs.append(t["bos_down"])
            tf_val = float(df["trend_filter"].iloc[-1]) if "trend_filter" in df.columns else 0
            msgs.append(t["uptrend"] if tf_val > 0 else t["downtrend"])
        elif school in ("ict", "smc"):
            last = df.iloc[-1]
            conf_prefix = "ict_confluence" if school == "ict" else "smc_confluence"

            if float(last.get("bos_up", 0)) > 0:   msgs.append(t["bos_up"])
            if float(last.get("bos_down", 0)) > 0: msgs.append(t["bos_down"])
            if float(last.get("choch_bullish", 0)) > 0: msgs.append(t["choch_bull"])
            if float(last.get("choch_bearish", 0)) > 0: msgs.append(t["choch_bear"])

            if float(last.get("price_inside_bull_ob", 0)) > 0: msgs.append(t["ob_bull"])
            if float(last.get("price_inside_bear_ob", 0)) > 0: msgs.append(t["ob_bear"])

            if float(last.get("fvg_bullish", 0)) > 0: msgs.append(t["fvg_bull"])
            if float(last.get("fvg_bearish", 0)) > 0: msgs.append(t["fvg_bear"])

            if float(last.get("in_ote_bullish", 0)) > 0: msgs.append(t["ote_bull"])
            if float(last.get("in_ote_bearish", 0)) > 0: msgs.append(t["ote_bear"])

            if float(last.get("liquidity_sweep_up", 0)) > 0:   msgs.append(t["liquidity_sweep_up"])
            if float(last.get("liquidity_sweep_down", 0)) > 0: msgs.append(t["liquidity_sweep_down"])

            conf_bull = float(last.get(f"{conf_prefix}_bull", 0))
            conf_bear = float(last.get(f"{conf_prefix}_bear", 0))
            if conf_bull >= 0.6: msgs.append(t["strong_confluence_bull"])
            if conf_bear >= 0.6: msgs.append(t["strong_confluence_bear"])

            tf_val = float(last.get("trend_filter", 0))
            msgs.append(t["uptrend"] if tf_val > 0 else t["downtrend"])
        return " | ".join(msgs) if msgs else t["no_pattern"]

    def consensus(self, results: dict, lang: str) -> dict:
        t = get_t(lang)
        codes = [r.get("signal_code", "HOLD") for r in results.values()]
        buy_c = codes.count("BUY")
        sell_c = codes.count("SELL")
        hold_c = codes.count("HOLD")
        total = len(codes)

        if buy_c > total * 0.6:
            direction, sig = "BUY", t["buy"]
        elif sell_c > total * 0.6:
            direction, sig = "SELL", t["sell"]
        else:
            direction, sig = "HOLD", t["hold"]

        # التعديل المهم هنا:
        probs = []
        for r in results.values():
            conf = r.get("confidence")
            if isinstance(conf, (int, float)):
                probs.append(float(conf))
            elif isinstance(conf, str):
                try:
                    probs.append(float(conf.replace("%", "")) / 100)
                except:
                    probs.append(0.0)
            else:
                probs.append(0.0)

        avg_c = round(sum(probs) / len(probs) * 100, 1) if probs else 0

        return {
            "direction": direction,
            "signal": sig,
            "confidence": f"{avg_c}%",
            "buy_count": buy_c,
            "sell_count": sell_c,
            "hold_count": hold_c,
            "total_frames": total,
            "agreement_pct": f"{round(max(buy_c, sell_c, hold_c) / max(total, 1) * 100, 1)}%",
        }

# ══════════════════════════════════════════════════════════════
# ⑥  FASTAPI APPLICATION
# ══════════════════════════════════════════════════════════════

# ── تحميل الموديلات مرة واحدة عند بدء السيرفر ───────────────
_mm      = ModelsManager()
_fetcher = GoldDataFetcher()
_engine  = SignalEngine(_mm, _fetcher)

app = FastAPI(
    title="Gold Trading Signal API",
    description="توصيات الذهب — Classic & Technical | AR · EN · FR · DE · TR",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# ══════════════════════════════════════════════════════════════
# REQUEST / RESPONSE SCHEMAS
# ══════════════════════════════════════════════════════════════
VALID_SCHOOLS    = ["classic", "technical", "ict", "smc", "harmonic"]
VALID_TIMEFRAMES = ["5min", "15min", "45min", "1h", "2h", "4h", "1d", "1W"]


class SignalRequest(BaseModel):
    school:          str           = "classic"  # "classic" | "technical" | "ict" | "smc" | "harmonic"
    timeframe:       str           = "req.timeframe"       # أي فريم من القائمة
    lang:            str           = "en"       # "ar"|"en"|"fr"|"de"|"tr"
    market_group:    Optional[str] = "METALS"   
    currency_symbol: Optional[str] = "XAU/USD" 


class MultiSignalRequest(BaseModel):
    school:          str           = "classic"  # "classic" | "technical" | "ict" | "smc" | "harmonic"
    timeframes:      list          = ["1h", "4h", "1d"]
    lang:            str           = "en"
    market_group:    Optional[str] = "METALS"
    currency_symbol: Optional[str] = "XAU/USD"


# ── Validation helper ─────────────────────────────────────────
def _validate(school: str, timeframe: str, lang: str):
    if school    not in VALID_SCHOOLS:    raise HTTPException(400, f"school يجب أن يكون: {VALID_SCHOOLS}")
    if timeframe not in VALID_TIMEFRAMES: raise HTTPException(400, f"timeframe يجب أن يكون: {VALID_TIMEFRAMES}")
    if lang      not in VALID_LANGS:      raise HTTPException(400, f"lang يجب أن يكون: {VALID_LANGS}")


# ══════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════

@app.get("/", tags=["Status"])
def root():
    return {"status": "running 🟢", "api": "Gold Trading Signal API v2.1"}


@app.get("/health", tags=["Status"])
def health():
    return {"status": "healthy", "models": _mm.info()}


@app.get("/models", tags=["Status"])
def list_models():
    """قائمة الموديلات المحملة حالياً"""
    return _mm.info()


@app.get("/languages", tags=["Status"])
def languages():
    """اللغات المدعومة"""
    return {
        "supported": VALID_LANGS,
        "labels": {
            "ar": "العربية",
            "en": "English",
            "fr": "Français",
            "de": "Deutsch",
            "tr": "Türkçe",
        }
    }


# ─────────────────────────────────────────────────────────────
@app.post("/signal")
async def get_signal(req: SignalRequest):
    try:
        if _engine is None:
            raise HTTPException(status_code=500, detail=f"Engine not initialized: {startup_error}")
        # Mapping للـ timeframe لو الموبايل بيبعت "5m" بدل "5min"
        TF_MAP = {
            "5m": "5min", "15m": "15min", "45m": "45min",
            "1h": "1h", "2h": "2h", "4h": "4h", "1d": "1d"
        }
        tf = TF_MAP.get(req.timeframe, req.timeframe)

        # Validation بسيطة
        if tf not in TIMEFRAMES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid timeframe. Allowed: {TIMEFRAMES}"
            )
        if req.school not in VALID_SCHOOLS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid school. Allowed: {VALID_SCHOOLS}"
            )

        # هنا الحل — استخدم _engine مش engine
        result = await _engine.generate(
            school=req.school,
            timeframe=tf,                    # مهم: نستخدم tf بعد الـ mapping
            lang=req.lang,
            symbol=req.currency_symbol or "XAU/USD"
        )
        return result

    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error in /signal: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))



# ─────────────────────────────────────────────────────────────
@app.post("/signal/multi", tags=["Signals"],
          summary="توصية متعددة الفريمات | Multi-Timeframe Signal")
async def get_multi_signal(req: MultiSignalRequest):
    """
    يحلّل عدة فريمات ويعطي consensus موحّد بلغة المستخدم
    """
    first_tf = req.timeframes[0] if req.timeframes else "1h"
    _validate(req.school, first_tf, req.lang)
    t = get_t(req.lang)

    results = {}
    for tf in req.timeframes:
        if tf not in VALID_TIMEFRAMES:
            results[tf] = {
                "signal_code": "ERROR",
                "signal":      t["error"],
                "confidence":  "0%",
            }
            continue
        try:
            results[tf] = await _engine.generate(
                school    = req.school,
                timeframe = tf,
                lang      = req.lang,
                symbol    = req.currency_symbol or "XAU/USD",  
            )
        except Exception as e:
            results[tf] = {
                "signal_code": "ERROR",
                "signal":      t["error"],
                "confidence":  "0%",
                "error":       str(e),
            }

    return {
        "consensus":       _engine.consensus(results, req.lang),
        "by_timeframe":    results,
        "school":          school_label(req.school, req.lang),
        "lang":            req.lang,
        "market_group":    req.market_group,
        "currency_symbol": req.currency_symbol,
    }


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    uvicorn.run("fast:app", host="0.0.0.0", port=8000, reload=False)