"""
╔══════════════════════════════════════════════════════════════════╗
║          Silver (XAG/USD) Trading Signal API                     ║
║  Classic Patterns + Technical/Digital Indicators                 ║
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
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")
np.random.seed(42)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ══════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("silver_api.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════
# ①  TRANSLATIONS
# ══════════════════════════════════════════════════════════════
TRANSLATIONS: Dict[str, dict] = {
    "ar": {
        "buy": "شراء 📈", "sell": "بيع 📉", "hold": "انتظار ⏳",
        "sl": "وقف الخسارة", "tp": "الهدف", "entry": "نقطة الدخول",
        "error": "خطأ", "classic": "المدرسة الكلاسيكية",
        "technical": "المدرسة التقنية والرقمية",
        "ict": "مدرسة ICT (Inner Circle Trader)",
        "smc": "مدرسة Smart Money Concepts (SMC)",
        "harmonic": "مدرسة النماذج الهارمونية (Harmonic)",
        "conf_strong": "إشارة قوية جداً 🔥", "conf_medium": "إشارة متوسطة 📊",
        "conf_weak": "إشارة ضعيفة ⚠️", "conf_neutral": "لا إشارة واضحة ❌",
        "no_pattern": "لم يتم رصد نمط واضح",
        "pattern_double": "نمط القمة / القاع المزدوج",
        "pattern_hs": "نمط الرأس والكتفين",
        "pattern_triangle": "نمط المثلث",
        "pattern_flag": "نمط العلم",
        "pattern_wedge": "نمط الوتد",
        "pattern_cup": "نمط الكوب والمقبض",
        "pattern_harmonic": "نمط هارمونيك",
        "pattern_elliott": "موجة إليوت",
        "pattern_rectangle": "نمط المستطيل",
        "structure_bullish": "هيكل سوق صاعد (HH/HL)",
        "structure_bearish": "هيكل سوق هابط (LH/LL)",
        "bos_up": "كسر هيكل للأعلى (BOS ▲)",
        "bos_down": "كسر هيكل للأسفل (BOS ▼)",
        "uptrend": "اتجاه صاعد (EMA 50 > 200)",
        "downtrend": "اتجاه هابط (EMA 50 < 200)",
        "tf_label": "الفريم الزمني", "school_label": "المدرسة التحليلية",
        "current_price": "السعر الحالي", "rr": "نسبة المخاطرة/المكافأة",
        "analysis": "التحليل", "recommendation": "التوصية",
        "harmonic_boost_bull":  "تعزيز الإشارة بنمط هارمونيك صاعد 🎯",
        "harmonic_boost_bear":  "تعزيز الإشارة بنمط هارمونيك هابط 🎯",
        "harmonic_none":        "لا يوجد نمط هارمونيك حديث — الإشارة كما هي من الكلاسيك",
        "harmonic_in_prz":      "السعر داخل منطقة الانعكاس (PRZ)",
        "harmonic_near_prz":    "السعر قريب من منطقة الانعكاس (PRZ)",
        "harmonic_opposite":    "نمط هارمونيك معاكس لاتجاه الكلاسيك — الإشارة غير مؤكدة",
        "pattern_gartley":      "نمط جارتلي (Gartley)",
        "pattern_butterfly":    "نمط الفراشة (Butterfly)",
        "pattern_bat":          "نمط الخفاش (Bat)",
        "pattern_crab":         "نمط السرطان (Crab)",
        "volume_profile":  "مدرسة بروفايل الحجم (Volume Profile)",
        "vp_above_value":  "السعر فوق منطقة القيمة (قبول صاعد)",
        "vp_below_value":  "السعر تحت منطقة القيمة (قبول هابط)",
        "vp_inside_value": "السعر داخل منطقة القيمة (توازن)",
        "vp_value_rising": "القيمة العادلة تهاجر صعوداً",
        "vp_value_falling":"القيمة العادلة تهاجر هبوطاً",
        "vp_balanced":     "سوق متوازن (نطاق)",
        "vp_trending":     "سوق متجه",
    },
    "en": {
        "buy": "Buy 📈", "sell": "Sell 📉", "hold": "Wait ⏳",
        "sl": "Stop Loss", "tp": "Take Profit", "entry": "Entry Point",
        "error": "Error", "classic": "Classic School",
        "technical": "Technical & Digital School",
        "ict": "ICT (Inner Circle Trader) School",
        "smc": "Smart Money Concepts (SMC) School",
        "harmonic": "Harmonic Patterns School",
        "conf_strong": "Very Strong Signal 🔥", "conf_medium": "Medium Signal 📊",
        "conf_weak": "Weak Signal ⚠️", "conf_neutral": "No Clear Signal ❌",
        "no_pattern": "No clear pattern detected",
        "pattern_double": "Double Top / Bottom Pattern",
        "pattern_hs": "Head & Shoulders Pattern",
        "pattern_triangle": "Triangle Pattern",
        "pattern_flag": "Flag Pattern",
        "pattern_wedge": "Wedge Pattern",
        "pattern_cup": "Cup & Handle Pattern",
        "pattern_harmonic": "Harmonic Pattern",
        "pattern_elliott": "Elliott Wave",
        "pattern_rectangle": "Rectangle Pattern",
        "structure_bullish": "Bullish Market Structure (HH/HL)",
        "structure_bearish": "Bearish Market Structure (LH/LL)",
        "bos_up": "Break of Structure Up (BOS ▲)",
        "bos_down": "Break of Structure Down (BOS ▼)",
        "uptrend": "Uptrend (EMA 50 > 200)",
        "downtrend": "Downtrend (EMA 50 < 200)",
        "tf_label": "Timeframe", "school_label": "Analysis School",
        "current_price": "Current Price", "rr": "Risk/Reward Ratio",
        "analysis": "Analysis", "recommendation": "Recommendation",
        "harmonic_boost_bull":  "Signal Boosted by Bullish Harmonic Pattern 🎯",
        "harmonic_boost_bear":  "Signal Boosted by Bearish Harmonic Pattern 🎯",
        "harmonic_none":        "No recent harmonic pattern — Classic signal kept as-is",
        "harmonic_in_prz":      "Price inside Potential Reversal Zone (PRZ)",
        "harmonic_near_prz":    "Price near Potential Reversal Zone (PRZ)",
        "harmonic_opposite":    "Harmonic pattern opposes Classic direction — Signal uncertain",
        "pattern_gartley":      "Gartley Pattern",
        "pattern_butterfly":    "Butterfly Pattern",
        "pattern_bat":          "Bat Pattern",
        "pattern_crab":         "Crab Pattern",
        "volume_profile":  "Volume Profile School",
        "vp_above_value":  "Price above Value Area (bullish acceptance)",
        "vp_below_value":  "Price below Value Area (bearish acceptance)",
        "vp_inside_value": "Price inside Value Area (balance)",
        "vp_value_rising": "Fair value migrating up",
        "vp_value_falling":"Fair value migrating down",
        "vp_balanced":     "Balanced market (range)",
        "vp_trending":     "Trending market",
    },
    "fr": {
        "buy": "Acheter 📈", "sell": "Vendre 📉", "hold": "Attendre ⏳",
        "sl": "Stop Loss", "tp": "Objectif de profit", "entry": "Point d'entrée",
        "error": "Erreur", "classic": "École Classique",
        "technical": "École Technique & Numérique",
        "ict": "École ICT (Inner Circle Trader)",
        "smc": "École Smart Money Concepts (SMC)",
        "harmonic": "École des Patterns Harmoniques",
        "conf_strong": "Signal très fort 🔥", "conf_medium": "Signal moyen 📊",
        "conf_weak": "Signal faible ⚠️", "conf_neutral": "Aucun signal clair ❌",
        "no_pattern": "Aucun pattern clairement détecté",
        "pattern_double": "Double Sommet / Double Creux",
        "pattern_hs": "Tête et Épaules",
        "pattern_triangle": "Triangle",
        "pattern_flag": "Drapeau",
        "pattern_wedge": "Biseau",
        "pattern_cup": "Coupe et Anse",
        "pattern_harmonic": "Pattern Harmonique",
        "pattern_elliott": "Vague d'Elliott",
        "pattern_rectangle": "Rectangle",
        "structure_bullish": "Structure haussière (HH/HL)",
        "structure_bearish": "Structure baissière (LH/LL)",
        "bos_up": "Rupture de structure à la hausse (BOS ▲)",
        "bos_down": "Rupture de structure à la baisse (BOS ▼)",
        "uptrend": "Tendance haussière (EMA 50 > 200)",
        "downtrend": "Tendance baissière (EMA 50 < 200)",
        "tf_label": "Unité de temps", "school_label": "École d'analyse",
        "current_price": "Prix actuel", "rr": "Ratio Risque/Récompense",
        "analysis": "Analyse", "recommendation": "Recommandation",
        "harmonic_boost_bull":  "Signal renforcé par un pattern harmonique haussier 🎯",
        "harmonic_boost_bear":  "Signal renforcé par un pattern harmonique baissier 🎯",
        "harmonic_none":        "Aucun pattern harmonique récent — Signal Classique conservé",
        "harmonic_in_prz":      "Prix dans la Zone de Retournement Potentiel (PRZ)",
        "harmonic_near_prz":    "Prix proche de la Zone de Retournement Potentiel (PRZ)",
        "harmonic_opposite":    "Pattern harmonique opposé à la direction Classique — Signal incertain",
        "pattern_gartley":      "Pattern Gartley",
        "pattern_butterfly":    "Pattern Papillon (Butterfly)",
        "pattern_bat":          "Pattern Chauve-souris (Bat)",
        "pattern_crab":         "Pattern Crabe (Crab)",
        "volume_profile":  "École Volume Profile",
        "vp_above_value":  "Prix au-dessus de la zone de valeur (acceptation haussière)",
        "vp_below_value":  "Prix en-dessous de la zone de valeur (acceptation baissière)",
        "vp_inside_value": "Prix dans la zone de valeur (équilibre)",
        "vp_value_rising": "Valeur juste en migration haussière",
        "vp_value_falling":"Valeur juste en migration baissière",
        "vp_balanced":     "Marché équilibré (range)",
        "vp_trending":     "Marché en tendance",
    },
    "de": {
        "buy": "Kaufen 📈", "sell": "Verkaufen 📉", "hold": "Warten ⏳",
        "sl": "Stop-Loss", "tp": "Gewinnziel", "entry": "Einstiegspunkt",
        "error": "Fehler", "classic": "Klassische Schule",
        "technical": "Technische & Digitale Schule",
        "ict": "ICT-Schule (Inner Circle Trader)",
        "smc": "Smart-Money-Concepts-Schule (SMC)",
        "harmonic": "Harmonische Muster-Schule",
        "conf_strong": "Sehr starkes Signal 🔥", "conf_medium": "Mittleres Signal 📊",
        "conf_weak": "Schwaches Signal ⚠️", "conf_neutral": "Kein klares Signal ❌",
        "no_pattern": "Kein klares Muster erkannt",
        "pattern_double": "Doppeltes Top / Doppelter Boden",
        "pattern_hs": "Kopf-Schulter-Formation",
        "pattern_triangle": "Dreieck-Formation",
        "pattern_flag": "Flaggen-Formation",
        "pattern_wedge": "Keil-Formation",
        "pattern_cup": "Tasse-mit-Henkel-Formation",
        "pattern_harmonic": "Harmonisches Muster",
        "pattern_elliott": "Elliott-Welle",
        "pattern_rectangle": "Rechteck-Formation",
        "structure_bullish": "Bullische Marktstruktur (HH/HL)",
        "structure_bearish": "Bärische Marktstruktur (LH/LL)",
        "bos_up": "Strukturbruch nach oben (BOS ▲)",
        "bos_down": "Strukturbruch nach unten (BOS ▼)",
        "uptrend": "Aufwärtstrend (EMA 50 > 200)",
        "downtrend": "Abwärtstrend (EMA 50 < 200)",
        "tf_label": "Zeitrahmen", "school_label": "Analyseschule",
        "current_price": "Aktueller Preis", "rr": "Risiko/Gewinn-Verhältnis",
        "analysis": "Analyse", "recommendation": "Empfehlung",
        "harmonic_boost_bull":  "Signal durch bullisches harmonisches Muster verstärkt 🎯",
        "harmonic_boost_bear":  "Signal durch bärisches harmonisches Muster verstärkt 🎯",
        "harmonic_none":        "Kein aktuelles harmonisches Muster — Klassisches Signal beibehalten",
        "harmonic_in_prz":      "Preis in der potenziellen Umkehrzone (PRZ)",
        "harmonic_near_prz":    "Preis nahe der potenziellen Umkehrzone (PRZ)",
        "harmonic_opposite":    "Harmonisches Muster widerspricht der klassischen Richtung — Signal unsicher",
        "pattern_gartley":      "Gartley-Muster",
        "pattern_butterfly":    "Butterfly-Muster",
        "pattern_bat":          "Bat-Muster",
        "pattern_crab":         "Crab-Muster",
        "volume_profile":  "Volume-Profile-Schule",
        "vp_above_value":  "Preis über der Value Area (bullische Akzeptanz)",
        "vp_below_value":  "Preis unter der Value Area (bärische Akzeptanz)",
        "vp_inside_value": "Preis in der Value Area (Gleichgewicht)",
        "vp_value_rising": "Fairer Wert wandert nach oben",
        "vp_value_falling":"Fairer Wert wandert nach unten",
        "vp_balanced":     "Ausgeglichener Markt (Range)",
        "vp_trending":     "Trendmarkt",
    },
    "tr": {
        "buy": "Al 📈", "sell": "Sat 📉", "hold": "Bekle ⏳",
        "sl": "Zarar Durdur", "tp": "Kâr Al", "entry": "Giriş Noktası",
        "error": "Hata", "classic": "Klasik Okul",
        "technical": "Teknik & Dijital Okul",
        "ict": "ICT (Inner Circle Trader) Okulu",
        "smc": "Smart Money Concepts (SMC) Okulu",
        "harmonic": "Harmonik Formasyonlar Okulu",
        "conf_strong": "Çok Güçlü Sinyal 🔥", "conf_medium": "Orta Sinyal 📊",
        "conf_weak": "Zayıf Sinyal ⚠️", "conf_neutral": "Net Sinyal Yok ❌",
        "no_pattern": "Belirgin bir formasyon tespit edilmedi",
        "pattern_double": "Çift Tepe / Çift Dip Formasyonu",
        "pattern_hs": "Baş ve Omuzlar Formasyonu",
        "pattern_triangle": "Üçgen Formasyonu",
        "pattern_flag": "Bayrak Formasyonu",
        "pattern_wedge": "Kama Formasyonu",
        "pattern_cup": "Fincan ve Kulp Formasyonu",
        "pattern_harmonic": "Harmonik Formasyon",
        "pattern_elliott": "Elliott Dalgası",
        "pattern_rectangle": "Dikdörtgen Formasyonu",
        "structure_bullish": "Yükseliş Piyasa Yapısı (HH/HL)",
        "structure_bearish": "Düşüş Piyasa Yapısı (LH/LL)",
        "bos_up": "Yapı Kırılımı Yukarı (BOS ▲)",
        "bos_down": "Yapı Kırılımı Aşağı (BOS ▼)",
        "uptrend": "Yükseliş Trendi (EMA 50 > 200)",
        "downtrend": "Düşüş Trendi (EMA 50 < 200)",
        "tf_label": "Zaman Dilimi", "school_label": "Analiz Okulu",
        "current_price": "Güncel Fiyat", "rr": "Risk/Ödül Oranı",
        "analysis": "Analiz", "recommendation": "Öneri",
        "harmonic_boost_bull":  "Sinyal Yükseliş Harmonik Formasyon ile Güçlendirildi 🎯",
        "harmonic_boost_bear":  "Sinyal Düşüş Harmonik Formasyon ile Güçlendirildi 🎯",
        "harmonic_none":        "Yakın zamanda harmonik formasyon yok — Klasik sinyal olduğu gibi tutuldu",
        "harmonic_in_prz":      "Fiyat Potansiyel Dönüş Bölgesi (PRZ) içinde",
        "harmonic_near_prz":    "Fiyat Potansiyel Dönüş Bölgesi (PRZ)'ne yakın",
        "harmonic_opposite":    "Harmonik formasyon Klasik yöne ters — Sinyal belirsiz",
        "pattern_gartley":      "Gartley Formasyonu",
        "pattern_butterfly":    "Kelebek (Butterfly) Formasyonu",
        "pattern_bat":          "Yarasa (Bat) Formasyonu",
        "pattern_crab":         "Yengeç (Crab) Formasyonu",
        "volume_profile":  "Volume Profile Okulu",
        "vp_above_value":  "Fiyat Değer Alanının üstünde (yükseliş kabulü)",
        "vp_below_value":  "Fiyat Değer Alanının altında (düşüş kabulü)",
        "vp_inside_value": "Fiyat Değer Alanı içinde (denge)",
        "vp_value_rising": "Adil değer yukarı göç ediyor",
        "vp_value_falling":"Adil değer aşağı göç ediyor",
        "vp_balanced":     "Dengeli piyasa (range)",
        "vp_trending":     "Trend piyasası",
    },
}

VALID_LANGS = list(TRANSLATIONS.keys())

def get_t(lang: str) -> dict:
    return TRANSLATIONS.get(lang, TRANSLATIONS["ar"])


# ══════════════════════════════════════════════════════════════
# ②  CONSTANTS & PATHS
# ══════════════════════════════════════════════════════════════
SYMBOL      = "XAG/USD"
SYMBOL_SAFE = "XAGUSD"

# ── مسارات الموديلز (محلي + سيرفر تلقائي) ────────────────────
# ── مسارات الموديلز (دعم silver_models + models) ────────────────────
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# خيارات متعددة للمسارات (محلي + سيرفر)
possible_classic = [
    r"C:\Users\Hp\Documents\Trading\silver\silver_models\silver_classic",   
    os.path.join(_BASE_DIR, "silver_models", "silver_classic"),             
    os.path.join(_BASE_DIR, "models", "silver_classic"),                    
]

possible_technical = [
    r"C:\Users\Hp\Documents\Trading\silver\silver_models\silver_technical",
    os.path.join(_BASE_DIR, "silver_models", "silver_technical"),
    os.path.join(_BASE_DIR, "models", "silver_technical"),
]

# اختيار أول مسار موجود
possible_ict = [
    r"C:\Users\Hp\Documents\Trading\silver\silver_models\ict_silver",
    os.path.join(_BASE_DIR, "silver_models", "ict_silver"),
    os.path.join(_BASE_DIR, "models", "ict_silver"),
]

possible_smc = [
    r"C:\Users\Hp\Documents\Trading\silver\silver_models\smc_silver",
    os.path.join(_BASE_DIR, "silver_models", "smc_silver"),
    os.path.join(_BASE_DIR, "models", "smc_silver"),
]

# ── مسارات موديلات Volume Profile (محلي + سيرفر) ──
# ملفاتك مسمّاة بالفريم فقط: 5min.pkl / 1h.pkl / 1W.pkl ... فبنحدّد المجلد بس.
possible_vp = [
    r"C:\Users\Hp\Documents\Trading\silver\silver_models\volume_profile_silver",
    os.path.join(_BASE_DIR, "silver_models", "volume_profile_silver"),
    os.path.join(_BASE_DIR, "models", "volume_profile_silver"),
    os.path.join(_BASE_DIR, "models", "VolumeProfile", "XAGUSD"),
    os.path.join(_BASE_DIR, "models", "VolumeProfile", "XAG_USD"),
    os.path.join(_BASE_DIR, "models", "VolumeProfile"),
]

CLASSIC_DIR   = next((p for p in possible_classic   if os.path.exists(p)), None)
TECHNICAL_DIR = next((p for p in possible_technical if os.path.exists(p)), None)
ICT_DIR       = next((p for p in possible_ict       if os.path.exists(p)), None)
SMC_DIR       = next((p for p in possible_smc       if os.path.exists(p)), None)
VP_DIR        = next((p for p in possible_vp        if os.path.exists(p)), None)

if CLASSIC_DIR is None or TECHNICAL_DIR is None:
    raise FileNotFoundError("لم يتم العثور على مجلدات الموديلات (silver_classic / silver_technical)")

# ict_silver / smc_silver لا يوقفان تشغيل السيرفر لو مش موجودين — بيفضلوا
# "غير محمّلين" فقط (الـ classic/technical بيشتغلوا عادي) عشان أي مشكلة في
# مسار الموديلات الجديدة متبوظش السيرفيس كله.
if ICT_DIR is None:
    logging.warning("⚠️  لم يتم العثور على مجلد موديلات ict_silver — هذه المدرسة ستكون غير متاحة.")
if SMC_DIR is None:
    logging.warning("⚠️  لم يتم العثور على مجلد موديلات smc_silver — هذه المدرسة ستكون غير متاحة.")
if VP_DIR is None:
    logging.warning("⚠️  لم يتم العثور على مجلد موديلات Volume Profile — هذه المدرسة ستكون غير متاحة.")

TIMEFRAMES = ["5min", "15min", "45min", "1h", "2h", "4h", "1d", "1W"]
REFERENCE_METAL_SYMBOL = "XAU/USD"   # مرجع الدهب لموديلي ict_silver / smc_silver فقط

CLASSIC_FILE_MAP = {
    "5min":  f"{SYMBOL_SAFE}_5min_patterns.pkl",
    "15min": f"{SYMBOL_SAFE}_15min_patterns.pkl",
    "45min": f"{SYMBOL_SAFE}_45min_patterns.pkl",
    "1h":    f"{SYMBOL_SAFE}_1h_patterns.pkl",
    "2h":    f"{SYMBOL_SAFE}_2h_patterns.pkl",
    "4h":    f"{SYMBOL_SAFE}_4h_patterns.pkl",
    "1d":    f"{SYMBOL_SAFE}_1d_patterns.pkl",
    "1W":    f"{SYMBOL_SAFE}_1W_patterns.pkl",
}

TECHNICAL_FILE_MAP = {
    "5min":  f"{SYMBOL_SAFE}_5min.pkl",
    "15min": f"{SYMBOL_SAFE}_15min.pkl",
    "45min": f"{SYMBOL_SAFE}_45min.pkl",
    "1h":    f"{SYMBOL_SAFE}_1h.pkl",
    "2h":    f"{SYMBOL_SAFE}_2h.pkl",
    "4h":    f"{SYMBOL_SAFE}_4h.pkl",
    "1d":    f"{SYMBOL_SAFE}_1d.pkl",
    "1W":    f"{SYMBOL_SAFE}_1W.pkl",
}

# نفس اسم الملف اللي بيتحفظ بيه موديل الإنتاج في نوت بوكات التدريب:
# joblib.dump(..., f"{SYMBOL_SAFE}_{tf_key}_ict.pkl")  /  "..._smc.pkl"
ICT_FILE_MAP = {tf: f"{SYMBOL_SAFE}_{tf}_ict.pkl" for tf in TIMEFRAMES}
SMC_FILE_MAP = {tf: f"{SYMBOL_SAFE}_{tf}_smc.pkl" for tf in TIMEFRAMES}
# موديلات Volume Profile محفوظة بأسماء الفريم فقط: 5min.pkl / 1h.pkl / 1W.pkl ...
VP_FILE_MAP  = {tf: f"{tf}.pkl" for tf in TIMEFRAMES}

SCHOOL_DIRS = {
    "classic":    CLASSIC_DIR,
    "technical":  TECHNICAL_DIR,
    "ict": ICT_DIR,
    "smc": SMC_DIR,
    "volume_profile": VP_DIR,
}
SCHOOL_FILE_MAPS = {
    "classic":    CLASSIC_FILE_MAP,
    "technical":  TECHNICAL_FILE_MAP,
    "ict": ICT_FILE_MAP,
    "smc": SMC_FILE_MAP,
    "volume_profile": VP_FILE_MAP,
}

# ── ثوابت الفضة ──────────────────────────────────────────────
SPREAD_BPS   = 4
ATR_SL_MULT  = 1.8
ATR_TP_MULT  = 2.8

TIMEFRAME_CONFIG = {
    "5min":  {"buy_threshold": 0.62, "sell_threshold": 0.38, "atr_sl_mult": 1.8, "atr_tp_mult": 2.8, "htf_resample": "1h",   "pattern_window": 30, "pattern_max_age": 20, "zigzag_pct": 0.005, "confirmation_bars": 2},
    "15min": {"buy_threshold": 0.63, "sell_threshold": 0.37, "atr_sl_mult": 1.8, "atr_tp_mult": 2.8, "htf_resample": "4h",   "pattern_window": 20, "pattern_max_age": 18, "zigzag_pct": 0.005, "confirmation_bars": 2},
    "45min": {"buy_threshold": 0.63, "sell_threshold": 0.37, "atr_sl_mult": 1.8, "atr_tp_mult": 2.8, "htf_resample": "4h",   "pattern_window": 15, "pattern_max_age": 15, "zigzag_pct": 0.007, "confirmation_bars": 2},
    "1h":    {"buy_threshold": 0.63, "sell_threshold": 0.37, "atr_sl_mult": 1.8, "atr_tp_mult": 2.8, "htf_resample": "4h",   "pattern_window": 15, "pattern_max_age": 15, "zigzag_pct": 0.007, "confirmation_bars": 3},
    "2h":    {"buy_threshold": 0.65, "sell_threshold": 0.35, "atr_sl_mult": 1.8, "atr_tp_mult": 2.8, "htf_resample": "1d",   "pattern_window": 12, "pattern_max_age": 12, "zigzag_pct": 0.008, "confirmation_bars": 3},
    "4h":    {"buy_threshold": 0.67, "sell_threshold": 0.33, "atr_sl_mult": 1.8, "atr_tp_mult": 2.8, "htf_resample": "1d",   "pattern_window": 12, "pattern_max_age": 12, "zigzag_pct": 0.008, "confirmation_bars": 3},
    "1d":    {"buy_threshold": 0.58, "sell_threshold": 0.42, "atr_sl_mult": 1.8, "atr_tp_mult": 2.8, "htf_resample": "W-FRI","pattern_window": 10, "pattern_max_age": 10, "zigzag_pct": 0.010, "confirmation_bars": 3},
    "1W":    {"buy_threshold": 0.58, "sell_threshold": 0.42, "atr_sl_mult": 1.8, "atr_tp_mult": 2.8, "htf_resample": None,   "pattern_window": 8,  "pattern_max_age": 8,  "zigzag_pct": 0.012, "confirmation_bars": 2},
}

CANDLES_NEEDED = {
    "5min": 500, "15min": 400, "45min": 350,
    "1h": 350,   "2h": 300,   "4h": 250,
    "1d": 200,   "1W": 120,
}

# Volume Profile يحتاج شموع أكتر: نافذة البروفايل الطويلة = vp_window×3 + إحماء،
# فبنجيب كمية أكبر عشان آخر صف يتحسب صح على كل فريم.
VP_CANDLES_NEEDED = {
    "5min": 1500, "15min": 1200, "45min": 900,
    "1h": 900,    "2h": 700,     "4h": 600,
    "1d": 500,    "1W": 300,
}

TF_TO_TWELVE = {
    "5min": "5min",  "15min": "15min", "45min": "45min",
    "1h":   "1h",    "2h":    "2h",    "4h":    "4h",
    "1d":   "1day",  "1W":    "1week",
}

TWELVE_DATA_API_KEY = (os.getenv("TWELVE_DATA_API") or "31b3550b76484fad8b725995dd895e11").strip().strip('"').strip("'")
#logger.info(f"🔑 API Key loaded: {TWELVE_DATA_API_KEY[:8]}...{TWELVE_DATA_API_KEY[-4:]}")

# ══════════════════════════════════════════════════════════════
# ③  MODELS MANAGER
# ══════════════════════════════════════════════════════════════
class ModelsManager:
    def __init__(self):
        self._cache: Dict[str, dict] = {}
        self._load_all()

    def _load_all(self):
        logger.info("🔄 جاري تحميل موديلات الفضة ...")
        for school, d in SCHOOL_DIRS.items():
            logger.info(f"  {school} dir: {d}")
        for tf in TIMEFRAMES:
            for school in SCHOOL_DIRS:
                self._load_one(school, tf)
        logger.info(f"✅ تم تحميل {len(self._cache)} موديل")

    def _load_one(self, school: str, timeframe: str):
        key = f"{school}_{timeframe}"
        try:
            school_dir = SCHOOL_DIRS.get(school)
            file_map   = SCHOOL_FILE_MAPS.get(school, {})
            if school_dir is None or timeframe not in file_map:
                return  # مجلد المدرسة غير موجود (مثلاً ict_silver/smc_silver محليًا فقط)
            path = os.path.join(school_dir, file_map[timeframe])
            if not os.path.exists(path):
                logger.warning(f"⚠️  لم يُعثر على: {path}")
                return
            # joblib أولاً، وإلا pickle عادي (موديلات Volume Profile متخزّنة بـ pickle.dump)
            try:
                data = joblib.load(path)
            except Exception:
                import pickle as _pickle
                with open(path, "rb") as f:
                    data = _pickle.load(f)
            # موديل واحد (classic/technical/ict/smc) أو قائمة موديلات (volume_profile)
            has_single = "model" in data
            has_multi  = "models" in data and data["models"]
            if not (has_single or has_multi):
                logger.error(f"❌ لا يوجد 'model' ولا 'models' في {path}")
                return
            for req_key in ["scaler", "feature_columns"]:
                if req_key not in data:
                    logger.error(f"❌ مفتاح '{req_key}' مفقود في {path}")
                    return
            cfg = data.get("config", TIMEFRAME_CONFIG.get(timeframe, {}))
            self._cache[key] = {
                "model":           data.get("model"),
                "models":          data.get("models"),
                "scaler":          data["scaler"],
                "feature_columns": data["feature_columns"],
                "config":          cfg,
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
        for school in SCHOOL_DIRS:
            loaded = [tf for tf in TIMEFRAMES if self.is_loaded(school, tf)]
            out[school] = {"loaded": loaded, "count": len(loaded)}
        # مدرسة Harmonic بتستخدم موديل الكلاسيك تحت الغطاء — مفيش
        # ملف .pkl مستقل، فمتاحيتها = متاحية الكلاسيك بالظبط.
        classic_loaded = [tf for tf in TIMEFRAMES if self.is_loaded("classic", tf)]
        out["harmonic"] = {
            "loaded": classic_loaded,
            "count":  len(classic_loaded),
            "note":   "uses classic silver model + harmonic patterns filter overlay",
        }
        out["total"] = len(self._cache)
        return out


# ══════════════════════════════════════════════════════════════
# ④  DATA FETCHER
# ══════════════════════════════════════════════════════════════
class SilverDataFetcher:
    BASE_URL = "https://api.twelvedata.com/time_series"

    # كاش بسيط (in-memory) لبيانات المرجع (دهب + فريمات أعلى) اللي بيحتاجها
    # ict_silver / smc_silver فقط — مش للفريم المطلوب أصلاً في الـ /signal
    # نفسه، عشان منضربش TwelveData بطلبات إضافية على كل request.
    _REF_CACHE: Dict[str, tuple] = {}   # key -> (fetched_at, df)
    _REF_TTL_SECONDS = 120

    def fetch(self, timeframe: str, symbol: str = "XAG/USD",
              outputsize: Optional[int] = None) -> pd.DataFrame:
        interval   = TF_TO_TWELVE.get(timeframe)
        outputsize = outputsize or CANDLES_NEEDED.get(timeframe, 300)
        if not interval:
            raise ValueError(f"فريم غير معروف: {timeframe}")
        return self._fetch_raw(symbol, interval, outputsize)

    def fetch_cached(self, timeframe: str, symbol: str, outputsize: Optional[int] = None) -> pd.DataFrame:
        """مثل fetch() لكن بكاش قصير المدى — تُستخدم لجلب مرجع الدهب
        (XAU/USD) و/أو بيانات الفريم الأعلى (HTF) لموديلي ict_silver/smc_silver."""
        interval = TF_TO_TWELVE.get(timeframe)
        if not interval:
            raise ValueError(f"فريم غير معروف: {timeframe}")
        outputsize = outputsize or CANDLES_NEEDED.get(timeframe, 300)
        key = f"{symbol}|{interval}|{outputsize}"
        cached = self._REF_CACHE.get(key)
        if cached and (datetime.utcnow() - cached[0]).total_seconds() < self._REF_TTL_SECONDS:
            return cached[1]
        df = self._fetch_raw(symbol, interval, outputsize)
        self._REF_CACHE[key] = (datetime.utcnow(), df)
        return df

    def _fetch_raw(self, symbol: str, interval: str, outputsize: int) -> pd.DataFrame:
        logger.info(f"📡 جلب {outputsize} شمعة | {symbol} | {interval}")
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
            raise RuntimeError("TwelveData: Timeout")
        except requests.exceptions.ConnectionError:
            raise RuntimeError("TwelveData: لا يوجد اتصال")
        except Exception as e:
            raise RuntimeError(f"خطأ في جلب البيانات: {e}")


# ══════════════════════════════════════════════════════════════
# ⑤  ZIGZAG HELPER
# ══════════════════════════════════════════════════════════════
def zigzag_swings_non_repaint(high, low, pct_thresh=0.01, confirmation_bars=3):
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
            if (lows[i] < highs[last_high] * (1.0 - pct_thresh)
                    and i - last_high >= confirmation_bars):
                if last_high > confirmed_h:
                    peak_idx.append(last_high); confirmed_h = last_high
                direction = -1; last_low = i
        else:
            if lows[i] < lows[last_low]: last_low = i
            if (highs[i] > lows[last_low] * (1.0 + pct_thresh)
                    and i - last_low >= confirmation_bars):
                if last_low > confirmed_l:
                    trough_idx.append(last_low); confirmed_l = last_low
                direction = 1; last_high = i
    return np.array(peak_idx, dtype=int), np.array(trough_idx, dtype=int)


# ══════════════════════════════════════════════════════════════
# ⑥  CLASSIC FEATURE ENGINEER (من train_patterns_silver.py)
# ══════════════════════════════════════════════════════════════
class ClassicFeatureEngineer:
    """
    نفس الـ features المستخدمة في train_patterns_silver.py
    """

    def build(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        df = df.copy().reset_index(drop=True)
        df = self._base_features(df)
        df = self._htf_trend(df, config.get("htf_resample"))
        df = self._regime_features(df)
        df = self._order_flow(df)

        zp = config.get("zigzag_pct", 0.005)
        cb = config.get("confirmation_bars", 2)
        w  = config.get("pattern_window", 20)
        ma = config.get("pattern_max_age", 20)

        df = self._detect_classic_patterns(df, window=w, zigzag_pct=zp, max_age=ma, confirmation_bars=cb)
        df = self._detect_harmonic_patterns(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self._detect_elliott_wave(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self._add_pattern_meta(df, max_age=ma)

        # Lag features (نفس التدريب)
        lag_cols = ["rsi", "macd_hist", "mfi", "bb_pctb", "volatility",
                    "pattern_score", "direction_consensus"]
        for col in lag_cols:
            if col in df.columns:
                df[f"{col}_lag1"] = df[col].shift(1)

        # Shift كل الـ features لمنع lookahead (نفس التدريب)
        excl = {"datetime", "open", "high", "low", "close", "volume", "hour", "dow"}
        for col in [c for c in df.columns if c not in excl]:
            df[col] = df[col].shift(1)

        return df.ffill().fillna(0)

    # ─── Base Features ────────────────────────────────────────
    def _base_features(self, df):
        c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
        n = len(df)

        p14  = min(14, max(3, n // 6))
        p20  = min(20, max(4, n // 5))
        p50  = min(50, max(5, n // 4))
        p200 = min(200, max(10, n // 2))

        df["ema_20"]  = c.ewm(span=p20,  adjust=False).mean()
        df["ema_50"]  = c.ewm(span=p50,  adjust=False).mean()
        df["ema_200"] = c.ewm(span=p200, adjust=False).mean()
        df["trend"]   = np.sign(df["ema_20"] - df["ema_50"])

        tr = pd.concat([
            h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()
        ], axis=1).max(axis=1)
        df["atr"]     = tr.rolling(p14).mean()
        df["atr_pct"] = df["atr"] / (c + 1e-9)

        delta = c.diff()
        ag = delta.clip(lower=0).rolling(p14).mean()
        al = (-delta.clip(upper=0)).rolling(p14).mean().clip(lower=1e-9)
        df["rsi"] = 100 - (100 / (1 + ag / al))

        ema12 = c.ewm(span=min(12, max(3, n // 8)), adjust=False).mean()
        ema26 = c.ewm(span=min(26, max(5, n // 5)), adjust=False).mean()
        df["macd"]      = ema12 - ema26
        df["macd_sig"]  = df["macd"].ewm(span=min(9, max(3, n // 10)), adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_sig"]

        sma20 = c.rolling(p20).mean()
        std20 = c.rolling(p20).std()
        df["bb_upper"] = sma20 + 2 * std20
        df["bb_lower"] = sma20 - 2 * std20
        df["bb_pctb"]  = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (sma20 + 1e-9)

        # MFI
        typ_p  = (h + l + c) / 3
        raw_mf = typ_p * v
        mf_dir = np.where(typ_p > typ_p.shift(1), 1, -1)
        pos_mf = (raw_mf * (mf_dir > 0)).rolling(p14).sum()
        neg_mf = (raw_mf * (mf_dir < 0)).rolling(p14).sum()
        df["mfi"] = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-9)))

        # VWAP — 144 نافذة للفضة (12 ساعة)
        vwap_window = min(144, max(5, n // 4))
        vol_ma_s    = v.rolling(p20).mean().shift(1).fillna(v.rolling(p20).mean())
        df["vol_ratio"] = v / (vol_ma_s + 1e-9)
        df["vol_surge"] = (df["vol_ratio"] > 2.0).astype(float)

        tp = (h + l + c) / 3
        df["vwap"]      = (
            (tp * v).rolling(vwap_window, min_periods=1).sum()
            / (v.rolling(vwap_window, min_periods=1).sum() + 1e-9)
        )
        df["dist_vwap"] = (c - df["vwap"]) / (df["atr"] + 1e-9)

        obv         = (np.sign(c.diff()) * v).fillna(0).cumsum()
        s5          = min(5, max(1, n // 15))
        df["obv_slope"] = obv.diff(s5) / (obv.shift(s5).abs() + 1e-9)

        df["returns"]    = c.pct_change()
        df["volatility"] = df["returns"].rolling(p20).std()
        df["body_pct"]   = (c - o).abs() / (h - l + 1e-9)
        df["upper_wick"] = (h - c.clip(upper=o)) / (h - l + 1e-9)
        df["lower_wick"] = (c.clip(lower=o) - l) / (h - l + 1e-9)

        df["body_size_ma"] = df["body_pct"].rolling(10).mean()
        df["wick_ratio"]   = (df["upper_wick"] + df["lower_wick"]) / (df["body_pct"] + 1e-9)

        df["hour"]     = df["datetime"].dt.hour
        df["dow"]      = df["datetime"].dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

        df["is_london"]  = ((df["hour"] >= 8)  & (df["hour"] <= 16)).astype(float)
        df["is_ny"]      = ((df["hour"] >= 13) & (df["hour"] <= 21)).astype(float)
        df["is_overlap"] = ((df["is_london"] == 1) & (df["is_ny"] == 1)).astype(float)

        sr_window = min(50, max(5, n // 4))
        res_s     = h.shift(1).rolling(sr_window, min_periods=1).max()
        sup_s     = l.shift(1).rolling(sr_window, min_periods=1).min()
        df["dist_to_resistance"] = (res_s - c) / (df["atr"] + 1e-9)
        df["dist_to_support"]    = (c - sup_s) / (df["atr"] + 1e-9)
        df["near_breakout"]      = (
            (df["dist_to_resistance"] < 1.0) | (df["dist_to_support"] < 1.0)
        ).astype(float)
        df["sr_position"] = (c - sup_s) / (res_s - sup_s + 1e-9)

        # Volatility Regime للفضة
        vol_rank = df["atr"].rolling(min(100, max(10, n // 3)), min_periods=5).rank(pct=True)
        df["vol_regime_silver"] = np.select(
            [vol_rank < 0.33, vol_rank > 0.66], [0, 2], default=1
        )

        return df

    # ─── HTF Trend ────────────────────────────────────────────
    def _htf_trend(self, df, htf_resample):
        htf_cols = ["htf_trend", "htf_ema_slope", "htf_rsi",
                    "htf_above_ema200", "htf_volatility", "htf_dist_ema20"]
        for col in htf_cols:
            df[col] = 0.0
        if not htf_resample:
            return df
        try:
            df_s = df.sort_values("datetime").reset_index(drop=True)
            df_s["datetime"] = pd.to_datetime(df_s["datetime"])
            htf = (
                df_s.set_index("datetime")
                .resample(htf_resample)
                .agg({"open": "first", "high": "max",
                      "low": "min", "close": "last", "volume": "sum"})
                .dropna()
            )
            if len(htf) < 5:
                return df
            htf = htf.reset_index()
            if "datetime" not in htf.columns:
                htf = htf.rename(columns={htf.columns[0]: "datetime"})
            htf["datetime"] = pd.to_datetime(htf["datetime"])
            c_h = htf["close"]
            nh  = len(htf)
            sp20  = min(20,  max(4, nh // 5))
            sp50  = min(50,  max(5, nh // 4))
            sp200 = min(200, max(10, nh // 2))
            htf["e20"]  = c_h.ewm(span=sp20,  adjust=False).mean()
            htf["e50"]  = c_h.ewm(span=sp50,  adjust=False).mean()
            htf["e200"] = c_h.ewm(span=sp200, adjust=False).mean()
            htf["htf_trend"]        = np.sign(htf["e50"] - htf["e200"])
            htf["htf_ema_slope"]    = htf["e50"].diff(min(3, max(1, nh // 15))) / (htf["e50"].shift(3) + 1e-9)
            htf["htf_above_ema200"] = (c_h > htf["e200"]).astype(float)
            htf["htf_dist_ema20"]   = (c_h - htf["e20"]) / (c_h.rolling(sp20).std() + 1e-9)
            htf["htf_volatility"]   = c_h.pct_change().rolling(sp20).std()
            p14h = min(14, max(3, nh // 6))
            d    = c_h.diff()
            g    = d.clip(lower=0).rolling(p14h).mean()
            ls   = (-d.clip(upper=0)).rolling(p14h).mean().clip(lower=1e-9)
            htf["htf_rsi"] = 100 - (100 / (1 + g / ls))
            slim   = htf[["datetime"] + htf_cols].copy().sort_values("datetime").reset_index(drop=True)
            merged = pd.merge_asof(df_s, slim, on="datetime", direction="backward")
            for col in htf_cols:
                if col in merged.columns:
                    df_s[col] = merged[col].fillna(0).values
            for col in htf_cols:
                df[col] = df_s[col].fillna(0).values
        except Exception as e:
            logger.warning(f"HTF error: {e}")
        return df

    # ─── Regime ───────────────────────────────────────────────
    def _regime_features(self, df):
        df["adx"] = (df["atr"] / (df["close"] + 1e-9) * 500).clip(0, 100)
        n        = len(df)
        vol_win  = min(100, max(10, n // 3))
        atr_rank = df["atr"].rolling(vol_win, min_periods=5).rank(pct=True)
        df["volatility_regime"] = np.select(
            [atr_rank < 0.33, atr_rank > 0.66], [0, 2], default=1
        )
        df["trend_strength"] = df["adx"] / 50.0
        df["market_regime"]  = (df["adx"] > 20).astype(float)
        return df

    # ─── Order Flow ───────────────────────────────────────────
    def _order_flow(self, df):
        n       = len(df)
        cmf_win = min(21, max(5, n // 8))
        mfv = (
            ((df["close"] - df["low"]) - (df["high"] - df["close"]))
            / (df["high"] - df["low"] + 1e-9)
            * df["volume"]
        )
        df["cmf"] = (
            mfv.rolling(cmf_win).sum()
            / (df["volume"].rolling(cmf_win).sum() + 1e-9)
        )
        return df

    # ─── Classic Patterns ─────────────────────────────────────
    def _detect_classic_patterns(self, df, window=20, zigzag_pct=0.005,
                                  max_age=20, confirmation_bars=2):
        df = df.copy()
        n  = len(df)
        hi = df["high"].values
        lo = df["low"].values
        cl = df["close"].values
        vl = df["volume"].values

        cols = [
            "hs_pattern", "hs_direction", "hs_strength", "hs_valid",
            "double_pattern", "double_direction", "double_strength", "double_valid",
            "triple_pattern", "triple_direction", "triple_strength", "triple_valid",
            "triangle_pattern", "triangle_direction", "triangle_strength",
            "flag_pattern", "flag_direction", "flag_strength",
            "wedge_pattern", "wedge_direction", "wedge_strength",
            "channel_pattern", "channel_direction", "channel_strength",
            "cup_handle_pattern", "cup_handle_strength", "cup_handle_valid",
            "rectangle_pattern", "rectangle_direction", "rectangle_strength",
            "pattern_age", "pattern_volume_confirm", "pattern_intensity",
        ]
        for col in cols:
            df[col] = 0.0

        vol_s  = pd.Series(vl)
        vol_ma = vol_s.rolling(20, min_periods=3).mean().shift(1).fillna(
            vol_s.rolling(20, min_periods=3).mean()
        ).values
        atr_v  = df["atr"].values

        hi_idx, lo_idx = zigzag_swings_non_repaint(
            df["high"], df["low"],
            pct_thresh=zigzag_pct,
            confirmation_bars=confirmation_bars
        )
        swings = sorted(
            [{"idx": i, "price": hi[i], "type": "H"} for i in hi_idx]
            + [{"idx": i, "price": lo[i], "type": "L"} for i in lo_idx],
            key=lambda x: x["idx"]
        )

        for si in range(2, len(swings)):
            pts    = swings[: si + 1]
            i      = pts[-1]["idx"]
            if i >= n or i + 1 >= n:
                continue
            a      = max(atr_v[i], 1e-9)
            types  = [p["type"]  for p in pts]
            prices = [p["price"] for p in pts]
            vc     = float(vl[i] / (vol_ma[i] + 1e-9) > 1.2)

            # H&S
            if len(pts) >= 5:
                t5 = types[-5:]; p5 = prices[-5:]
                if t5 == ["H", "L", "H", "L", "H"]:
                    sh_l, neck_l, head, neck_r, sh_r = p5
                    neck = (neck_l + neck_r) / 2
                    if head > sh_l * 1.005 and head > sh_r * 1.005:
                        s = min(1.0, (head - max(sh_l, sh_r)) / (a * 3)) * (1.3 if vc else 0.8)
                        df.at[i, "hs_pattern"]   = 1.0
                        df.at[i, "hs_direction"] = -1.0
                        df.at[i, "hs_strength"]  = min(1.0, s)
                        df.at[i, "hs_valid"]     = float(cl[i] < neck)
                elif t5 == ["L", "H", "L", "H", "L"]:
                    sh_l, neck_l, head, neck_r, sh_r = p5
                    neck = (neck_l + neck_r) / 2
                    if head < sh_l * 0.995 and head < sh_r * 0.995:
                        s = min(1.0, (min(sh_l, sh_r) - head) / (a * 3)) * (1.3 if vc else 0.8)
                        df.at[i, "hs_pattern"]   = 1.0
                        df.at[i, "hs_direction"] = 1.0
                        df.at[i, "hs_strength"]  = min(1.0, s)
                        df.at[i, "hs_valid"]     = float(cl[i] > neck)

            # Double Top/Bottom
            if len(pts) >= 3:
                t3 = types[-3:]; p3 = prices[-3:]
                if t3 == ["H", "L", "H"]:
                    h1, valley, h2 = p3
                    if abs(h1 - h2) / a < 1.5:
                        s = (1.0 - abs(h1 - h2) / (a * 1.5 + 1e-9)) * (1.2 if vc else 0.8)
                        df.at[i, "double_pattern"]   = 1.0
                        df.at[i, "double_direction"] = -1.0
                        df.at[i, "double_strength"]  = min(1.0, s)
                        df.at[i, "double_valid"]     = float(cl[i] < valley)
                elif t3 == ["L", "H", "L"]:
                    l1, peak, l2 = p3
                    if abs(l1 - l2) / a < 1.5:
                        s = (1.0 - abs(l1 - l2) / (a * 1.5 + 1e-9)) * (1.2 if vc else 0.8)
                        df.at[i, "double_pattern"]   = 1.0
                        df.at[i, "double_direction"] = 1.0
                        df.at[i, "double_strength"]  = min(1.0, s)
                        df.at[i, "double_valid"]     = float(cl[i] > peak)

            # Triple
            if len(pts) >= 5:
                t5 = types[-5:]; p5 = prices[-5:]
                if t5 == ["H", "L", "H", "L", "H"]:
                    h1, v1, h2, v2, h3 = p5
                    if abs(h1 - h2) / a < 1.5 and abs(h2 - h3) / a < 1.5:
                        neck = min(v1, v2)
                        s = max(0.0, 1.0 - (abs(h1 - h2) + abs(h2 - h3)) / (a * 3)) * (1.2 if vc else 0.8)
                        df.at[i, "triple_pattern"]   = 1.0
                        df.at[i, "triple_direction"] = -1.0
                        df.at[i, "triple_strength"]  = min(1.0, s)
                        df.at[i, "triple_valid"]     = float(cl[i] < neck)
                elif t5 == ["L", "H", "L", "H", "L"]:
                    l1, p1, l2, p2, l3 = p5
                    if abs(l1 - l2) / a < 1.5 and abs(l2 - l3) / a < 1.5:
                        neck = max(p1, p2)
                        s = max(0.0, 1.0 - (abs(l1 - l2) + abs(l2 - l3)) / (a * 3)) * (1.2 if vc else 0.8)
                        df.at[i, "triple_pattern"]   = 1.0
                        df.at[i, "triple_direction"] = 1.0
                        df.at[i, "triple_strength"]  = min(1.0, s)
                        df.at[i, "triple_valid"]     = float(cl[i] > neck)

            # Triangle / Wedge / Channel
            lh2 = [p for p in pts if p["type"] == "H"][-2:]
            ll2 = [p for p in pts if p["type"] == "L"][-2:]
            if len(lh2) == 2 and len(ll2) == 2:
                h_dx = max(1, lh2[-1]["idx"] - lh2[-2]["idx"])
                l_dx = max(1, ll2[-1]["idx"] - ll2[-2]["idx"])
                h_sl = (lh2[-1]["price"] - lh2[-2]["price"]) / h_dx
                l_sl = (ll2[-1]["price"] - ll2[-2]["price"]) / l_dx
                if h_sl < -1e-6 and l_sl > 1e-6:
                    df.at[i, "triangle_pattern"]   = 1.0
                    df.at[i, "triangle_direction"] = 0.0
                    df.at[i, "triangle_strength"]  = 0.6 * (1.1 if vc else 0.9)
                elif abs(h_sl) < 1e-6 and l_sl > 1e-6:
                    df.at[i, "triangle_pattern"]   = 1.0
                    df.at[i, "triangle_direction"] = 1.0
                    df.at[i, "triangle_strength"]  = 0.75 * (1.2 if vc else 0.8)
                elif h_sl < -1e-6 and abs(l_sl) < 1e-6:
                    df.at[i, "triangle_pattern"]   = 1.0
                    df.at[i, "triangle_direction"] = -1.0
                    df.at[i, "triangle_strength"]  = 0.75 * (1.2 if vc else 0.8)
                elif h_sl > 1e-6 and l_sl > 1e-6 and l_sl > h_sl:
                    df.at[i, "wedge_pattern"]   = 1.0
                    df.at[i, "wedge_direction"] = -1.0
                    df.at[i, "wedge_strength"]  = min(1.0, abs(l_sl - h_sl) / a * 100 * (1.2 if vc else 0.8))
                elif h_sl < -1e-6 and l_sl < -1e-6 and l_sl > h_sl:
                    df.at[i, "wedge_pattern"]   = 1.0
                    df.at[i, "wedge_direction"] = 1.0
                    df.at[i, "wedge_strength"]  = min(1.0, abs(h_sl - l_sl) / a * 100 * (1.2 if vc else 0.8))
                sd = abs(h_sl - l_sl) / a
                if sd < 0.3 and df.at[i, "triangle_pattern"] == 0 and df.at[i, "wedge_pattern"] == 0:
                    df.at[i, "channel_pattern"]   = 1.0
                    df.at[i, "channel_direction"] = 1.0 if h_sl > 0 else (-1.0 if h_sl < 0 else 0.0)
                    df.at[i, "channel_strength"]  = max(0.0, 1.0 - sd) * (1.1 if vc else 0.9)

            # Flag
            if i >= window:
                pm = abs(cl[i] - cl[i - window]) / a
                rr_v = (max(hi[max(0, i - 5): i + 1]) - min(lo[max(0, i - 5): i + 1])) / a
                if pm > 5 and rr_v < 2:
                    df.at[i, "flag_pattern"]   = 1.0
                    df.at[i, "flag_direction"] = 1.0 if cl[i] > cl[i - window] else -1.0
                    df.at[i, "flag_strength"]  = min(1.0, pm / 10) * (1.2 if vc else 0.8)

            # Cup & Handle
            if len(pts) >= 3:
                t3 = types[-3:]; p3 = prices[-3:]
                if t3 == ["H", "L", "H"]:
                    lh_p, cup_l, rh_p = p3
                    depth = (min(lh_p, rh_p) - cup_l) / a
                    rdiff = abs(lh_p - rh_p) / a
                    if depth > 3 and rdiff < 2 and cl[i] > cup_l * 1.01:
                        rim = max(lh_p, rh_p)
                        df.at[i, "cup_handle_pattern"]  = 1.0
                        df.at[i, "cup_handle_strength"] = min(1.0, depth / 10) * (1.3 if vc else 0.8)
                        df.at[i, "cup_handle_valid"]    = float(cl[i] > rim)

            # Rectangle
            l3h = [p["price"] for p in pts if p["type"] == "H"][-3:]
            l3l = [p["price"] for p in pts if p["type"] == "L"][-3:]
            if len(l3h) == 3 and len(l3l) == 3:
                hs2 = np.std(l3h); ls2 = np.std(l3l)
                ha  = np.mean(l3h); la  = np.mean(l3l)
                if hs2 / a < 1.0 and ls2 / a < 1.0 and la < cl[i] < ha:
                    df.at[i, "rectangle_pattern"]   = 1.0
                    df.at[i, "rectangle_direction"] = 0.0
                    df.at[i, "rectangle_strength"]  = max(0.0, 1.0 - (hs2 + ls2) / (a * 2 + 1e-9))

            df.at[i, "pattern_volume_confirm"] = vc

        # Pattern Intensity
        df["pattern_intensity"] = (
            df["hs_pattern"] * 1.5 + df["double_pattern"] + df["triple_pattern"] * 1.2
            + df["triangle_pattern"] * 0.8 + df["wedge_pattern"] * 0.8
            + df["flag_pattern"] * 1.5 + df["channel_pattern"] * 0.5
            + df["cup_handle_pattern"] * 1.2 + df["rectangle_pattern"] * 0.4
        )

        # Pattern Age
        has_any = (
            df["hs_pattern"] + df["double_pattern"] + df["triple_pattern"]
            + df["triangle_pattern"] + df["wedge_pattern"] + df["flag_pattern"]
            + df["channel_pattern"] + df["cup_handle_pattern"] + df["rectangle_pattern"]
        ) > 0
        count = 999; bars = []
        for v_val in has_any:
            count = 0 if v_val else min(count + 1, 999)
            bars.append(count)
        df["pattern_age"] = bars
        return df

    # ─── Harmonic Patterns ────────────────────────────────────
    def _detect_harmonic_patterns(self, df, zigzag_pct=0.005, confirmation_bars=2):
        df = df.copy()
        n  = len(df)
        FIB_TOL = 0.06
        for col in ["harmonic_pattern", "harmonic_type", "harmonic_direction",
                    "harmonic_strength", "harmonic_prz", "harmonic_prz_high",
                    "harmonic_prz_low", "harmonic_valid"]:
            df[col] = 0.0

        PATS = {
            "gartley":   {"AB_XA": (0.618, 0.618), "BC_AB": (0.382, 0.886), "CD_BC": (1.272, 1.618), "AD_XA": (0.786, 0.786), "sc": 4, "prz_fib": 0.786},
            "butterfly": {"AB_XA": (0.786, 0.786), "BC_AB": (0.382, 0.886), "CD_BC": (1.618, 2.618), "AD_XA": (1.272, 1.618), "sc": 3, "prz_fib": 1.272},
            "bat":       {"AB_XA": (0.382, 0.500), "BC_AB": (0.382, 0.886), "CD_BC": (1.618, 2.618), "AD_XA": (0.886, 0.886), "sc": 3, "prz_fib": 0.886},
            "crab":      {"AB_XA": (0.382, 0.618), "BC_AB": (0.382, 0.886), "CD_BC": (2.240, 3.618), "AD_XA": (1.618, 1.618), "sc": 2, "prz_fib": 1.618},
            "shark":     {"AB_XA": (0.446, 0.618), "BC_AB": (1.130, 1.618), "CD_BC": (0.886, 1.130), "AD_XA": (0.886, 1.130), "sc": 2, "prz_fib": 0.886},
            "cypher":    {"AB_XA": (0.382, 0.618), "BC_AB": (1.130, 1.414), "CD_BC": (0.786, 0.786), "AD_XA": (0.786, 0.786), "sc": 2, "prz_fib": 0.786},
        }

        hi_idx, lo_idx = zigzag_swings_non_repaint(
            df["high"], df["low"],
            pct_thresh=zigzag_pct, confirmation_bars=confirmation_bars
        )
        swings = sorted(
            [{"idx": i, "price": df["high"].iloc[i], "type": "H"} for i in hi_idx]
            + [{"idx": i, "price": df["low"].iloc[i],  "type": "L"} for i in lo_idx],
            key=lambda x: x["idx"]
        )
        closes = df["close"].values

        for i in range(4, len(swings)):
            pts    = swings[i - 4: i + 1]
            types  = [p["type"]  for p in pts]
            prices = [p["price"] for p in pts]
            idxs   = [p["idx"]   for p in pts]
            Di     = idxs[4]
            if Di >= n:
                continue
            is_bear = (types == ["H", "L", "H", "L", "H"])
            is_bull = (types == ["L", "H", "L", "H", "L"])
            if not (is_bear or is_bull):
                continue
            X, A, B, C, D = prices
            XA = abs(A - X); AB = abs(B - A)
            BC = abs(C - B); CD = abs(D - C); AD = abs(D - A)
            if any(v_val < 1e-9 for v_val in [XA, AB, BC, CD]):
                continue
            ab_xa = abs(AB) / (XA + 1e-9)
            bc_ab = abs(BC) / (AB + 1e-9)
            cd_bc = abs(CD) / (BC + 1e-9)
            ad_xa = abs(AD) / (XA + 1e-9)
            t = FIB_TOL
            for pn, r in PATS.items():
                la, ha = r["AB_XA"]; lb, hb = r["BC_AB"]
                lc, hc = r["CD_BC"]; ld, hd = r["AD_XA"]
                if (la - t <= ab_xa <= ha + t and lb - t <= bc_ab <= hb + t
                        and lc - t <= cd_bc <= hc + t and ld - t <= ad_xa <= hd + t):
                    acc = 1.0 - (
                        abs(ab_xa - (la + ha) / 2) / (ha - la + 0.01)
                        + abs(bc_ab - (lb + hb) / 2) / (hb - lb + 0.01)
                        + abs(cd_bc - (lc + hc) / 2) / (hc - lc + 0.01)
                    ) / 3
                    prz_c = (
                        X + (A - X) * r["prz_fib"] if is_bull
                        else X - (X - A) * r["prz_fib"]
                    )
                    atr_d = max(df["atr"].iloc[Di], 1e-9)
                    df.at[Di, "harmonic_pattern"]   = 1.0
                    df.at[Di, "harmonic_type"]      = float(r["sc"])
                    df.at[Di, "harmonic_direction"] = -1.0 if is_bear else 1.0
                    df.at[Di, "harmonic_strength"]  = max(0.0, min(1.0, acc))
                    df.at[Di, "harmonic_prz"]       = 1.0
                    df.at[Di, "harmonic_prz_high"]  = prz_c + atr_d * 0.5
                    df.at[Di, "harmonic_prz_low"]   = prz_c - atr_d * 0.5
                    df.at[Di, "harmonic_valid"]     = float(
                        (prz_c - atr_d * 0.5) <= closes[Di] <= (prz_c + atr_d * 0.5)
                    )
                    break
        return df

    # ─── Elliott Wave ─────────────────────────────────────────
    def _detect_elliott_wave(self, df, zigzag_pct=0.005, confirmation_bars=2):
        df = df.copy()
        n  = len(df)
        ew_cols = [
            "elliott_impulse", "elliott_wave_num", "elliott_corrective",
            "elliott_wave3", "elliott_bullish", "elliott_strength",
            "elliott_extended_w3", "elliott_diagonal", "elliott_valid",
            "elliott_w1_len", "elliott_w3_len", "elliott_w5_len",
        ]
        for col in ew_cols:
            df[col] = 0.0

        hi_idx, lo_idx = zigzag_swings_non_repaint(
            df["high"], df["low"],
            pct_thresh=zigzag_pct, confirmation_bars=confirmation_bars
        )
        swings = sorted(
            [{"idx": i, "price": df["high"].iloc[i], "type": "H"} for i in hi_idx]
            + [{"idx": i, "price": df["low"].iloc[i],  "type": "L"} for i in lo_idx],
            key=lambda x: x["idx"]
        )
        atr = df["atr"].values

        for i in range(4, len(swings)):
            pts    = swings[i - 4: i + 1]
            types  = [p["type"]  for p in pts]
            prices = [p["price"] for p in pts]
            idxs   = [p["idx"]   for p in pts]

            if types == ["L", "H", "L", "H", "L"]:
                w0, w1, w2, w3, w4 = prices
                l1 = w1 - w0; l2 = w1 - w2; l3 = w3 - w2; l4 = w3 - w4
                l5 = abs(prices[4] - w4)
                valid = True
                if l1 <= 0 or l3 <= 0: valid = False
                if w2 <= w0: valid = False
                if w4 <= w1: valid = False
                if l3 < l1 * 0.9: valid = False
                w2_r = l2 / (l1 + 1e-9)
                if not (0.236 <= w2_r <= 0.886): valid = False
                if valid:
                    w4_r = l4 / (l3 + 1e-9)
                    ext  = l3 > l1 * 1.618
                    alt  = not (w2_r > 0.5 and w4_r > 0.5)
                    w5ok = abs(l5 - l1) / (l1 + 1e-9) < 0.30
                    qb   = 1.0 + (0.20 if ext else 0) + (0.15 if alt else 0) + (0.10 if w5ok else 0)
                    ci   = idxs[-1]
                    if ci < n:
                        ai = max(atr[ci], 1e-9)
                        df.at[ci, "elliott_impulse"]  = 1.0
                        df.at[ci, "elliott_wave_num"] = 5.0
                        df.at[ci, "elliott_bullish"]  = 1.0
                        df.at[ci, "elliott_valid"]    = 1.0
                        df.at[ci, "elliott_strength"] = min(1.0, l3 / (ai * 5) * qb)
                        df.at[ci, "elliott_w1_len"]   = l1 / ai
                        df.at[ci, "elliott_w3_len"]   = l3 / ai
                        df.at[ci, "elliott_w5_len"]   = l5 / ai
                    w3i = idxs[3]
                    if w3i < n:
                        aw = max(atr[w3i], 1e-9)
                        df.at[w3i, "elliott_wave3"]       = 1.0
                        df.at[w3i, "elliott_impulse"]     = 1.0
                        df.at[w3i, "elliott_wave_num"]    = 3.0
                        df.at[w3i, "elliott_bullish"]     = 1.0
                        df.at[w3i, "elliott_valid"]       = 1.0
                        df.at[w3i, "elliott_strength"]    = min(1.0, l3 / (aw * 3) * qb)
                        df.at[w3i, "elliott_extended_w3"] = float(ext)

            elif types == ["H", "L", "H", "L", "H"]:
                w0, w1, w2, w3, w4 = prices
                l1 = w0 - w1; l2 = w2 - w1; l3 = w2 - w3; l4 = w4 - w3
                l5 = abs(prices[4] - w4)
                valid = True
                if l1 <= 0 or l3 <= 0: valid = False
                if w2 >= w0: valid = False
                if w4 >= w1: valid = False
                if l3 < l1 * 0.9: valid = False
                w2_r = l2 / (l1 + 1e-9)
                if not (0.236 <= w2_r <= 0.886): valid = False
                if valid:
                    w4_r = l4 / (l3 + 1e-9)
                    ext  = l3 > l1 * 1.618
                    alt  = not (w2_r > 0.5 and w4_r > 0.5)
                    w5ok = abs(l5 - l1) / (l1 + 1e-9) < 0.30
                    qb   = 1.0 + (0.20 if ext else 0) + (0.15 if alt else 0) + (0.10 if w5ok else 0)
                    ci   = idxs[-1]
                    if ci < n:
                        ai = max(atr[ci], 1e-9)
                        df.at[ci, "elliott_impulse"]  = 1.0
                        df.at[ci, "elliott_wave_num"] = 5.0
                        df.at[ci, "elliott_bullish"]  = 0.0
                        df.at[ci, "elliott_valid"]    = 1.0
                        df.at[ci, "elliott_strength"] = min(1.0, l3 / (ai * 5) * qb)
                    w3i = idxs[3]
                    if w3i < n:
                        aw = max(atr[w3i], 1e-9)
                        df.at[w3i, "elliott_wave3"]       = 1.0
                        df.at[w3i, "elliott_impulse"]     = 1.0
                        df.at[w3i, "elliott_wave_num"]    = 3.0
                        df.at[w3i, "elliott_bullish"]     = 0.0
                        df.at[w3i, "elliott_valid"]       = 1.0
                        df.at[w3i, "elliott_strength"]    = min(1.0, l3 / (aw * 3) * qb)
                        df.at[w3i, "elliott_extended_w3"] = float(ext)

            # Corrective A-B-C
            if len(pts) >= 3:
                p3t = types[-3:]; p3p = prices[-3:]; ci = idxs[-1]
                if ci >= n: continue
                if p3t == ["H", "L", "H"]:
                    A, B, C = p3p; lA = A - B; lB = C - B
                    if lA > 0 and lB > 0 and 0.382 <= lB / (lA + 1e-9) <= 1.618:
                        df.at[ci, "elliott_corrective"] = 1.0
                        df.at[ci, "elliott_bullish"]    = 1.0
                        df.at[ci, "elliott_valid"]      = 1.0
                elif p3t == ["L", "H", "L"]:
                    A, B, C = p3p; lA = B - A; lB = B - C
                    if lA > 0 and lB > 0 and 0.382 <= lB / (lA + 1e-9) <= 1.618:
                        df.at[ci, "elliott_corrective"] = 1.0
                        df.at[ci, "elliott_bullish"]    = 0.0
                        df.at[ci, "elliott_valid"]      = 1.0
        return df

    # ─── Pattern Meta ─────────────────────────────────────────
    def _add_pattern_meta(self, df, max_age=20):
        df = df.copy()

        def _s(col, w=1.0, vcol=None):
            base = df[col].fillna(0) if col in df.columns else pd.Series(0.0, index=df.index)
            if vcol:
                vv = df[vcol].fillna(0) if vcol in df.columns else pd.Series(1.0, index=df.index)
                return base * w * vv
            return base * w

        pcols = [
            "hs_pattern", "double_pattern", "triple_pattern", "triangle_pattern",
            "flag_pattern", "wedge_pattern", "channel_pattern",
            "cup_handle_pattern", "rectangle_pattern",
            "harmonic_pattern", "elliott_impulse", "elliott_corrective",
        ]
        df["pattern_count"] = df[[c for c in pcols if c in df.columns]].clip(0, 1).sum(axis=1)

        ew3  = df["elliott_wave3"].clip(0, 1)       if "elliott_wave3"       in df.columns else pd.Series(0.0, index=df.index)
        ewx3 = df["elliott_extended_w3"].clip(0, 1) if "elliott_extended_w3" in df.columns else pd.Series(0.0, index=df.index)

        df["pattern_cluster"] = (
            _s("harmonic_pattern") + _s("hs_pattern") + _s("double_pattern")
            + _s("triple_pattern") + ew3 + ewx3
        )
        dcols = [c for c in ["hs_direction", "double_direction", "triple_direction",
                              "harmonic_direction"] if c in df.columns]
        d_mean = df[dcols].mean(axis=1).abs() if dcols else pd.Series(0.0, index=df.index)
        df["cluster_boost"]  = (df["pattern_cluster"] * (1.0 + d_mean)).fillna(df["pattern_cluster"])
        df["strong_cluster"] = (df["cluster_boost"] >= 2.0).astype(float)

        df["pattern_quality"] = (
            _s("harmonic_strength",     3.0, "harmonic_valid")
            + _s("hs_strength",         2.5, "hs_valid")
            + _s("elliott_strength",    2.2, "elliott_valid")
            + _s("triple_strength",     2.0, "triple_valid")
            + _s("cup_handle_strength", 1.8, "cup_handle_valid")
            + _s("double_strength",     1.5, "double_valid")
            + _s("triangle_strength",   1.3)
            + _s("flag_strength",       1.0)
            + _s("wedge_strength",      1.0)
            + _s("channel_strength",    0.8)
            + _s("rectangle_strength",  0.6)
        )
        qmax = df["pattern_quality"].max()
        df["pattern_quality"] = df["pattern_quality"] / (qmax + 1e-9)

        vcols = [c for c in ["hs_valid", "double_valid", "triple_valid",
                              "cup_handle_valid", "harmonic_valid", "elliott_valid"]
                 if c in df.columns]
        df["pattern_valid"] = (
            (df[vcols].sum(axis=1) > 0).astype(float) if vcols
            else pd.Series(0.0, index=df.index)
        )

        dcols2 = [c for c in ["hs_direction", "double_direction", "triple_direction",
                               "triangle_direction", "harmonic_direction", "elliott_bullish"]
                  if c in df.columns]
        df["direction_consensus"] = df[dcols2].mean(axis=1) if dcols2 else 0.0

        df["bars_since_pattern"] = df["pattern_age"]
        df["pattern_freshness"]  = 1.0 / (df["bars_since_pattern"] + 1)
        df["pattern_expired"]    = (df["pattern_age"] > max_age).astype(float)

        htf_col = df["htf_trend"] if "htf_trend" in df.columns else pd.Series(0, index=df.index)
        df["pattern_htf_aligned"] = (
            ((df["direction_consensus"] > 0) & (htf_col > 0))
            | ((df["direction_consensus"] < 0) & (htf_col < 0))
        ).astype(float)

        vc = df["pattern_volume_confirm"] if "pattern_volume_confirm" in df.columns else pd.Series(0, index=df.index)
        df["pattern_with_volume"] = (
            (df["pattern_count"] >= 1) & (vc == 1)
        ).astype(float)

        df["pattern_score"] = (
            df["pattern_quality"] * df["pattern_freshness"]
            * (1.0 + df["pattern_htf_aligned"] * 0.6)
            * (1.0 + df["pattern_with_volume"] * 0.3)
            * (1.0 + df["pattern_valid"] * 0.5)
        )

        if "harmonic_prz_high" in df.columns:
            prz_h = df["harmonic_prz_high"].shift(1).fillna(0.0)
            prz_l = df["harmonic_prz_low"].shift(1).fillna(0.0)
            df["in_prz"]      = ((df["close"] >= prz_l) & (df["close"] <= prz_h) & (prz_h > 0)).astype(float)
            df["dist_to_prz"] = (df["close"] - (prz_h + prz_l) / 2).abs() / (df["atr"] + 1e-9)
        else:
            df["in_prz"]      = 0.0
            df["dist_to_prz"] = 0.0

        return df


# ══════════════════════════════════════════════════════════════
# ⑦  TECHNICAL FEATURE ENGINEER (من train_silver.py)
# ══════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────
#  Harmonic Pattern Detector  (Harmonic Patterns School — Silver)
# ─────────────────────────────────────────────────────────────
#
#  المهمة: كاشف حقيقي لأنماط الهارمونيك (Gartley/Butterfly/Bat/Crab)
#  مبني على نسب فيبوناتشي بين 5 نقاط سوينج XABCD.
#
#  ● مش feature engineer كامل — بيرجع نتيجة واحدة بس (آخر نمط ظاهر)
#    مش عمود لكل شمعة، لأن مدرسة Harmonic بتستخدم موديل الكلاسيك
#    (بكل الفيتشورز الأصلية) وبتفلتره بس بناءً على النتيجة دي.
#  ● ضبط الباراميترز للفضة أعلى من الدهب لأن الفضة أكثر تقلباً:
#      tolerance=0.15  (دهب 0.12)  — نسب فيبو بتنحرف أكثر بسبب النويز
#      swing_lookback=4 (دهب 3)    — يفلتر الـ false fractals
#      prz_atr_mult=2.0 (دهب 1.5)  — منطقة PRZ أوسع بسبب ATR% أكبر
#      atr_fallback_pct=0.01 (دهب 0.005) — ADR الفضة ~1-2% مش 0.5-1%
#  ● بيبحث في نافذة (window=120 شمعة) ويقبل النمط لو نقطة D اتكوّنت
#    خلال آخر max_bars_since=20 شمعة (أكبر من الدهب لأن حركات
#    الفضة بتاخد وقت أطول قبل ما تخرج من الـ PRZ).
#  ● dist_to_prz فيتشور مستمر بيقيس قد إيه السعر قريب من منطقة
#    الانعكاس نسبةً لـ ATR — بيدخل في حساب قوة التعزيز.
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

    def __init__(
        self,
        tolerance: float = 0.15,
        swing_lookback: int = 4,
        prz_atr_mult: float = 2.0,
        atr_fallback_pct: float = 0.01,
    ):
        # القيم الافتراضية هنا معايرة للفضة — أعلى من نظيرتها في
        # ملف الدهب عشان الفضة أكثر تقلباً وضجيجاً.
        self.tolerance = tolerance
        self.swing_lookback = swing_lookback
        self.prz_atr_mult = prz_atr_mult
        self.atr_fallback_pct = atr_fallback_pct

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
        window: int = 120,
        max_bars_since: int = 20,
    ) -> dict:
        """
        بيدور على آخر نمط هارمونيك في آخر `window` شمعة، بشرط إن نقطة
        الاكتمال (D) تكون خلال آخر `max_bars_since` شمعة.
        بيرجع dict حتى لو مفيش نمط (بـ found=False).
        """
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
        # تقدير ATR بسيط لو مش موجود عمود ATR في df الخام (14-bar range mean)
        rng = (df["high"].iloc[-14:] - df["low"].iloc[-14:]).mean()
        atr_est = (float(rng) if rng and np.isfinite(rng) and rng > 0
                   else current_price * self.atr_fallback_pct)

        best = None

        for start in range(len(swings) - 5, -1, -1):
            X, A, B, C, D = swings[start: start + 5]
            types = (X[2], A[2], B[2], C[2], D[2])

            if types == ('L', 'H', 'L', 'H', 'L'):
                direction = 1        # bullish — D قاع، متوقع صعود
            elif types == ('H', 'L', 'H', 'L', 'H'):
                direction = -1       # bearish — D قمة، متوقع هبوط
            else:
                continue

            d_idx_orig = offset + D[0]
            bars_since = n_last - d_idx_orig
            if bars_since < 0 or bars_since > max_bars_since:
                continue

            # حساب أطوال الأضلاع. AD في مصطلح الهارمونيك = تراجع D عن A
            # كنسبة من XA، يعني |A-D| مش |X-D|. ده اللي بيحدد نوع النمط.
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

            for name, ratios in self.PATTERN_RATIOS.items():
                if (self._match_ratio(ab_xa, ratios["AB_XA"]) and
                        self._match_ratio(bc_ab, ratios["BC_AB"]) and
                        self._match_ratio(cd_bc, ratios["CD_BC"]) and
                        self._match_ratio(ad_xa, ratios["AD_XA"])):

                    # PRZ = نطاق حول D بعرض ± prz_atr_mult × ATR
                    prz_mid  = D[1]
                    prz_high = prz_mid + atr_est * self.prz_atr_mult
                    prz_low  = prz_mid - atr_est * self.prz_atr_mult

                    in_prz      = 1 if prz_low <= current_price <= prz_high else 0
                    dist_to_prz = abs(current_price - prz_mid) / max(atr_est, 1e-9)

                    # قوة الإشارة = حداثة النمط + قرب السعر من PRZ
                    freshness     = 1.0 - (bars_since / max(max_bars_since, 1))
                    prz_proximity = 1.0 / (1.0 + dist_to_prz)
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

            if best is not None:
                break  # لقينا الأحدث، وقف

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


class TechnicalFeatureEngineer:
    """
    نفس الـ features المستخدمة في train_silver.py
    (المدرسة التقنية + الرقمية + الحجم المتقدم + Price Action)
    """

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy().reset_index(drop=True)
        df = self._time_features(df)
        df = self._compute_indicators(df)
        df = self._advanced_volume(df)
        df = self._price_action(df)
        df = self._trend_filter(df)
        df = self._market_structure(df)
        df = self._support_resistance(df)
        df = self._volume_profile(df)
        df = self._digital_indicators(df)
        df = self._htf_alignment(df)

        # Shift لمنع lookahead (نفس التدريب)
        excl = {"datetime", "open", "high", "low", "close", "volume"}
        shift_cols = [col for col in df.columns if col not in excl]
        df[shift_cols] = df[shift_cols].shift(1)

        return df.ffill().fillna(0).replace([np.inf, -np.inf], 0)

    # ─── 1. Time Features ─────────────────────────────────────
    def _time_features(self, df):
        df["hour"]        = df["datetime"].dt.hour
        df["day_of_week"] = df["datetime"].dt.dayofweek
        df["month"]       = df["datetime"].dt.month
        df["hour_sin"]    = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"]    = np.cos(2 * np.pi * df["hour"] / 24)
        df["dow_sin"]     = np.sin(2 * np.pi * df["day_of_week"] / 5)
        df["dow_cos"]     = np.cos(2 * np.pi * df["day_of_week"] / 5)
        h = df["hour"]
        df["is_asia"]    = ((h >= 0)  & (h < 9)).astype(int)
        df["is_london"]  = ((h >= 8)  & (h < 17)).astype(int)
        df["is_ny"]      = ((h >= 13) & (h < 22)).astype(int)
        df["is_overlap"] = ((h >= 13) & (h < 17)).astype(int)
        df["is_friday"]  = (df["day_of_week"] == 4).astype(int)
        df["session_momentum"] = (
            df["is_london"]    * 2.0
            + df["is_ny"]      * 1.5
            + df["is_overlap"] * 3.0
            + df["is_asia"]    * 0.8
        )
        return df

    # ─── 2. Technical Indicators ──────────────────────────────
    def _compute_indicators(self, df):
        c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
        n = len(df)

        p14  = min(14, max(3, n // 6))
        p20  = min(20, max(4, n // 5))
        p50  = min(50, max(5, n // 4))
        p200 = min(200, max(10, n // 2))

        for span in [9, 21, p50, min(100, max(8, n // 3)), p200]:
            df[f"ema_{span}"] = c.ewm(span=span, adjust=False).mean()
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
        df["macd"]        = macd
        df["macd_signal"] = sig
        df["macd_hist"]   = macd - sig

        tr = pd.concat([
            h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()
        ], axis=1).max(axis=1)
        df["atr"]     = tr.rolling(p14).mean()
        df["atr_pct"] = df["atr"] / (c + 1e-9)

        bb_mid = c.rolling(p20).mean()
        bb_std = c.rolling(p20).std()
        df["bb_upper"] = bb_mid + 2 * bb_std
        df["bb_lower"] = bb_mid - 2 * bb_std
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (bb_mid + 1e-9)
        df["bb_pct"]   = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)

        tp = (h + l + c) / 3
        df["cci"] = (tp - tp.rolling(p20).mean()) / (0.015 * tp.rolling(p20).std() + 1e-9)

        hh14 = h.rolling(p14).max()
        ll14 = l.rolling(p14).min()
        df["williams_r"] = -100 * (hh14 - c) / (hh14 - ll14 + 1e-9)

        pos_mf = (tp * v).where(tp > tp.shift(1), 0).rolling(p14).sum()
        neg_mf = (tp * v).where(tp < tp.shift(1), 0).rolling(p14).sum()
        df["mfi"] = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-9)))

        plus_dm  = (h - h.shift(1)).clip(lower=0)
        minus_dm = (l.shift(1) - l).clip(lower=0)
        plus_dm  = plus_dm.where(plus_dm  > minus_dm, 0)
        minus_dm = minus_dm.where(minus_dm > plus_dm,  0)
        atr14    = tr.rolling(p14).mean()
        pdi      = 100 * plus_dm.rolling(p14).mean()  / (atr14 + 1e-9)
        mdi      = 100 * minus_dm.rolling(p14).mean() / (atr14 + 1e-9)
        dx       = (pdi - mdi).abs() / (pdi + mdi + 1e-9) * 100
        df["adx"]       = dx.rolling(p14).mean()
        df["adx_plus"]  = pdi
        df["adx_minus"] = mdi

        s5  = min(5,  max(1, n // 15))
        s10 = min(10, max(2, n // 10))
        s20 = min(20, max(3, n // 7))
        df["momentum_5"]  = c - c.shift(s5)
        df["momentum_10"] = c - c.shift(s10)
        df["roc_5"]       = c.pct_change(s5)
        df["roc_10"]      = c.pct_change(s10)
        df["roc_20"]      = c.pct_change(s20)

        body   = (c - o).abs()
        range_ = (h - l).clip(lower=1e-9)
        df["body_ratio"] = body / range_
        df["upper_wick"] = (h - c.clip(lower=o))   / range_
        df["lower_wick"] = (c.clip(upper=o) - l)   / range_
        df["candle_dir"] = np.sign(c - o)

        df["vol_regime"] = c.pct_change().rolling(p20).std()
        df["vol_ratio"]  = df["atr"] / (df["atr"].rolling(p50).mean() + 1e-9)

        return df

    # ─── 3. Advanced Volume ───────────────────────────────────
    def _advanced_volume(self, df):
        c, v, h, l = df["close"], df["volume"], df["high"], df["low"]

        df["volume_delta"]   = v * np.sign(c.diff())
        df["cvd"]            = df["volume_delta"].cumsum()
        df["cvd_slope"]      = df["cvd"].diff(5) / (df["cvd"].abs() + 1e-9)
        df["cvd_divergence"] = np.where(df["cvd_slope"] * c.pct_change() < 0, 1, 0)

        df["vpt"]       = (v * c.pct_change()).cumsum()
        df["vpt_slope"] = df["vpt"].diff(5) / (df["vpt"].abs() + 1e-9)

        vol_ma20 = v.rolling(20).mean()
        vol_ma50 = v.rolling(50).mean()
        df["vol_ratio_20"] = v / (vol_ma20 + 1e-9)
        df["vol_ratio_50"] = v / (vol_ma50 + 1e-9)
        df["volume_surge"] = (v > vol_ma20 * 2).astype(int)

        bull_vol = v.where(c > c.shift(1), 0)
        bear_vol = v.where(c < c.shift(1), 0)
        df["vol_zone_bull"] = bull_vol.rolling(20).mean() / (vol_ma20 + 1e-9)
        df["vol_zone_bear"] = bear_vol.rolling(20).mean() / (vol_ma20 + 1e-9)
        df["vol_imbalance"] = (
            (bull_vol.rolling(10).sum() - bear_vol.rolling(10).sum())
            / (v.rolling(10).sum() + 1e-9)
        )

        price_up = (c.diff() > 0).astype(int)
        vol_up   = (v.diff() > 0).astype(int)
        df["volume_divergence"] = np.where(price_up != vol_up, 1, 0)

        df["eom"]     = (
            ((h + l) / 2 - (h.shift(1) + l.shift(1)) / 2)
            / (v / (h - l + 1e-9) + 1e-9)
        )
        df["eom_sma"] = df["eom"].rolling(14).mean()

        return df

    # ─── 4. Price Action ──────────────────────────────────────
    def _price_action(self, df):
        o, h, l, c = df["open"], df["high"], df["low"], df["close"]
        body        = (c - o).abs()
        range_      = (h - l + 1e-9)
        upper_wick  = h - c.clip(lower=o)
        lower_wick  = c.clip(upper=o) - l

        df["pinbar_bull"] = ((lower_wick / range_ > 0.6) & (body / range_ < 0.3)).astype(int)
        df["pinbar_bear"] = ((upper_wick / range_ > 0.6) & (body / range_ < 0.3)).astype(int)
        df["pinbar"]      = (df["pinbar_bull"] | df["pinbar_bear"]).astype(int)

        df["engulfing_bull"] = (
            (c.shift(1) < o.shift(1)) & (c > o)
            & (o <= c.shift(1)) & (c >= o.shift(1))
        ).astype(int)
        df["engulfing_bear"] = (
            (c.shift(1) > o.shift(1)) & (c < o)
            & (o >= c.shift(1)) & (c <= o.shift(1))
        ).astype(int)
        df["engulfing"] = (df["engulfing_bull"] | df["engulfing_bear"]).astype(int)

        df["inside_bar"]  = ((h < h.shift(1)) & (l > l.shift(1))).astype(int)
        df["outside_bar"] = ((h > h.shift(1)) & (l < l.shift(1))).astype(int)
        df["doji"]        = (body / range_ < 0.1).astype(int)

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

    # ─── 5. Trend Filter ──────────────────────────────────────
    def _trend_filter(self, df):
        c = df["close"]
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
            (df["ema_9"]   > df["ema_21"]).astype(int)
            + (df["ema_21"]  > df["ema_50"]).astype(int)
            + (df["ema_50"]  > df["ema_100"]).astype(int)
            + (df["ema_100"] > df["ema_200"]).astype(int)
        ) / 4.0
        return df

    # ─── 6. Market Structure ──────────────────────────────────
    def _market_structure(self, df, window=10):
        high, low, c = df["high"], df["low"], df["close"]
        rh  = high.rolling(window).max()
        rl  = low.rolling(window).min()
        prh = rh.shift(window)
        prl = rl.shift(window)

        df["hh"] = (rh > prh).astype(int)
        df["hl"] = (rl > prl).astype(int)
        df["lh"] = (rh < prh).astype(int)
        df["ll"] = (rl < prl).astype(int)
        df["market_structure"] = np.where(
            (df["hh"] == 1) & (df["hl"] == 1),  1,
            np.where((df["lh"] == 1) & (df["ll"] == 1), -1, 0)
        )
        df["bos_up"]    = (c > rh.shift(1)).astype(int)
        df["bos_down"]  = (c < rl.shift(1)).astype(int)
        df["swing_high"] = (
            (high > high.shift(1)) & (high > high.shift(-1))
            & (high > high.shift(2)) & (high > high.shift(-2))
        ).astype(int)
        df["swing_low"] = (
            (low < low.shift(1)) & (low < low.shift(-1))
            & (low < low.shift(2)) & (low < low.shift(-2))
        ).astype(int)
        return df

    # ─── 7. Support & Resistance ──────────────────────────────
    def _support_resistance(self, df, window=20):
        c  = df["close"]
        w  = min(window, max(5, len(df) // 6))
        w50= min(50,     max(5, len(df) // 4))

        df["resistance"]         = df["high"].rolling(w).max()
        df["support"]            = df["low"].rolling(w).min()
        df["dist_to_resistance"] = (df["resistance"] - c) / (c + 1e-9)
        df["dist_to_support"]    = (c - df["support"])    / (c + 1e-9)
        df["near_resistance"]    = (df["dist_to_resistance"] < 0.002).astype(int)
        df["near_support"]       = (df["dist_to_support"]    < 0.002).astype(int)
        sr_range      = df["resistance"] - df["support"]
        df["sr_dist"] = (c - df["support"]) / (sr_range + 1e-9)
        df["resistance_50"] = df["high"].rolling(w50).max()
        df["support_50"]    = df["low"].rolling(w50).min()
        df["sr_dist_50"]    = (c - df["support_50"]) / (
            df["resistance_50"] - df["support_50"] + 1e-9
        )
        return df

    # ─── 8. Volume Profile + VWAP ─────────────────────────────
    def _volume_profile(self, df):
        c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
        tp = (h + l + c) / 3

        vwap_window = min(144, max(5, len(df) // 4))
        obv_window  = min(20,  max(3, len(df) // 10))

        vol_sum      = v.rolling(vwap_window).sum() + 1e-9
        df["vwap"]   = (tp * v).rolling(vwap_window).sum() / vol_sum

        df["dist_to_vwap"]  = (c - df["vwap"]) / (df["vwap"] + 1e-9)
        df["price_vs_vwap"] = (c > df["vwap"]).astype(int)

        vwap_std          = (tp - df["vwap"]).rolling(vwap_window).std()
        df["vwap_upper1"] = df["vwap"] + 1.0 * vwap_std
        df["vwap_lower1"] = df["vwap"] - 1.0 * vwap_std
        df["vwap_upper2"] = df["vwap"] + 2.0 * vwap_std
        df["vwap_lower2"] = df["vwap"] - 2.0 * vwap_std
        df["vwap_band_pct"] = (c - df["vwap_lower2"]) / (
            df["vwap_upper2"] - df["vwap_lower2"] + 1e-9
        )

        obv_dir          = np.sign(c.diff())
        df["obv"]        = (v * obv_dir).cumsum()
        df["obv_sma"]    = df["obv"].rolling(obv_window).mean()
        df["obv_slope"]  = df["obv"].diff(min(5, len(df) // 8)) / (df["obv"].abs() + 1e-9)
        df["obv_vs_sma"] = (df["obv"] > df["obv_sma"]).astype(int)

        return df

    # ─── 9. Digital Indicators (المدرسة الرقمية) ──────────────
    def _digital_indicators(self, df):
        c, h, l = df["close"], df["high"], df["low"]
        n = len(df)

        t9  = min(9,  max(3, n // 8))
        t26 = min(26, max(5, n // 5))
        t52 = min(52, max(8, n // 3))
        tenkan   = (h.rolling(t9).max()  + l.rolling(t9).min())  / 2
        kijun    = (h.rolling(t26).max() + l.rolling(t26).min()) / 2
        shift26  = min(26, max(3, n // 6))
        senkou_a = ((tenkan + kijun) / 2).shift(shift26)
        senkou_b = ((h.rolling(t52).max() + l.rolling(t52).min()) / 2).shift(shift26)
        df["ichi_tenkan"]         = tenkan
        df["ichi_kijun"]          = kijun
        df["ichi_senkou_a"]       = senkou_a
        df["ichi_senkou_b"]       = senkou_b
        df["ichi_cloud_bull"]     = (senkou_a > senkou_b).astype(int)
        df["ichi_above_cloud"]    = ((c > senkou_a) & (c > senkou_b)).astype(int)
        df["ichi_tk_cross"]       = (
            (tenkan > kijun) & (tenkan.shift(1) <= kijun.shift(1))
        ).astype(int)
        df["ichi_price_vs_kijun"] = (c > kijun).astype(int)

        cmo_p = min(14, max(3, n // 6))
        d_    = c.diff()
        up_   = d_.clip(lower=0).rolling(cmo_p).sum()
        dn_   = (-d_.clip(upper=0)).rolling(cmo_p).sum()
        df["cmo"] = 100 * (up_ - dn_) / (up_ + dn_ + 1e-9)

        er_period = min(10, max(3, n // 8))
        fast_sc   = 2 / (2  + 1)
        slow_sc   = 2 / (30 + 1)
        direction  = c.diff(er_period).abs()
        volatility = c.diff().abs().rolling(er_period).sum()
        er         = direction / (volatility + 1e-9)
        sc         = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        kama_arr   = c.to_numpy(dtype=float).copy()
        for i in range(er_period, len(kama_arr)):
            kama_arr[i] = kama_arr[i-1] + sc.iloc[i] * (kama_arr[i] - kama_arr[i-1])
        df["kama"]          = kama_arr
        df["price_vs_kama"] = (c > df["kama"]).astype(int)
        kslope_p = min(3, max(1, n // 12))
        df["kama_slope"] = (
            pd.Series(kama_arr, index=c.index).diff(kslope_p) / (c + 1e-9)
        )

        zl_p     = min(21, max(5, n // 5))
        lag_     = (zl_p - 1) // 2
        zl_input = c + (c - c.shift(lag_))
        df["zlema"]          = zl_input.ewm(span=zl_p, adjust=False).mean()
        df["price_vs_zlema"] = (c > df["zlema"]).astype(int)
        zslope_p = min(3, max(1, n // 12))
        df["zlema_slope"]    = df["zlema"].diff(zslope_p) / (c + 1e-9)

        fd_n = min(20, max(4, n // 5))
        df["fractal_dim"] = (
            h.rolling(fd_n).max() - l.rolling(fd_n).min()
        ) / (df["atr"] * np.sqrt(fd_n) + 1e-9)

        return df

    # ─── 10. HTF Alignment Score ──────────────────────────────
    def _htf_alignment(self, df):
        idx = df.index

        def _g(col):
            return df[col] if col in df.columns else pd.Series(0.0, index=idx)

        trend     = _g("trend_filter")
        ms        = _g("market_structure").clip(-1, 1) * 0.5
        cvd       = _g("cvd_slope").clip(-1, 1)
        vol_div   = _g("volume_divergence")
        adx_v     = (_g("adx") / 100).clip(0, 1)
        ema_align = _g("ema_alignment")

        df["confirmation_score"] = (
            0.30 * trend
            + 0.20 * ms
            + 0.15 * cvd
            + 0.10 * (1 - vol_div)
            + 0.15 * adx_v
            + 0.10 * ema_align
        )
        df["signal_strength"] = (
            df["confirmation_score"]           * 0.4
            + _g("trend_strength").clip(-1, 1) * 0.3
            + _g("vol_imbalance").clip(-1, 1)  * 0.3
        )
        return df


# ══════════════════════════════════════════════════════════════
# ⑦.٥  ICT & SMC FEATURE ENGINEERS  (silver ict_silver / smc_silver)
# ══════════════════════════════════════════════════════════════
# منسوخة حرفيًا من نفس الأكواد اللي دُرِّب بيها الموديلين
# (Silver_ICT.ipynb / SMC_Silver_1_.ipynb) — نفس أسماء الأعمدة بالظبط،
# عشان الفيتشورز وقت التوصية الحية تطابق الفيتشورز وقت التدريب 100%.

class ICTFeatureEngineer:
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

        df["is_asia"]   = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"] = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]     = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]= ((h >= 12) & (h < 16)).astype(int)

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

    def add_liquidity(self, df, eq_tol=0.0008, sweep_lookback=20):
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
        df = self.add_gold_silver_ratio(df)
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


class SMCFeatureEngineer:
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
# LIVE HTF MERGE  (mirrors MultiTimeframeBuilder.merge_htf_bias)
# ══════════════════════════════════════════════════════════════
HTF_FEATURES_ICT = [
    "market_structure_trend", "trend_filter", "pd_position",
    "is_premium", "is_discount", "atr_pct", "bos_up", "bos_down",
    "choch_bullish", "choch_bearish", "gold_silver_ratio_z",
]

HTF_FEATURES_SMC = [
    "market_structure_trend", "trend_filter", "pd_position",
    "is_premium", "is_discount", "atr_pct", "bos_up", "bos_down",
    "choch_bullish", "choch_bearish",
]


def merge_htf_bias(df_ltf: pd.DataFrame, df_htf_feat: pd.DataFrame,
                    label: str, htf_features: list) -> pd.DataFrame:
    """Merge already-built HTF feature columns onto the LTF frame,
    exactly as MultiTimeframeBuilder.merge_htf_bias does in training
    (merge_asof backward — no lookahead)."""
    if df_htf_feat is None or df_htf_feat.empty:
        return df_ltf
    available = [c for c in htf_features if c in df_htf_feat.columns]
    df_htf_sel = df_htf_feat[["datetime"] + available].copy()
    df_htf_sel.columns = ["datetime"] + [f"htf_{label}_{c}" for c in available]
    df_htf_sel = df_htf_sel.sort_values("datetime")
    df_merged = pd.merge_asof(
        df_ltf.sort_values("datetime"), df_htf_sel,
        on="datetime", direction="backward",
    )
    return df_merged.ffill().fillna(0)


def apply_htf_confluence(df: pd.DataFrame, tf_key: str, prefix: str) -> pd.DataFrame:
    """Reproduces the HTF-alignment confluence boost added right after
    merge_htf_bias in both training scripts (`{prefix}_confluence_bull/bear`
    -> `..._htf` + `htf_confluence_filter_*_pass`). `prefix` is
    "ict_confluence" or "smc_confluence"."""
    htf_trend_col = f"htf_{tf_key}_market_structure_trend"
    bull_col = f"{prefix}_bull"
    bear_col = f"{prefix}_bear"
    if htf_trend_col not in df.columns or bull_col not in df.columns:
        return df

    htf_trend = df[htf_trend_col]
    htf_bull_align = (htf_trend == 1).astype(int)
    htf_bear_align = (htf_trend == -1).astype(int)

    df[f"{bull_col}_htf"] = df[bull_col] * (
        1.0 + 0.5 * htf_bull_align - 0.3 * htf_bear_align
    ).clip(0.2, 1.5)
    df[f"{bear_col}_htf"] = df[bear_col] * (
        1.0 + 0.5 * htf_bear_align - 0.3 * htf_bull_align
    ).clip(0.2, 1.5)
    df[f"{prefix}_net_htf"] = df[f"{bull_col}_htf"] - df[f"{bear_col}_htf"]

    strong_bull_setup = df[bull_col] >= 0.5
    strong_bear_setup = df[bear_col] >= 0.5
    df["htf_confluence_filter_bull_pass"] = (
        strong_bull_setup & (htf_bull_align == 1)
    ).astype(int)
    df["htf_confluence_filter_bear_pass"] = (
        strong_bear_setup & (htf_bear_align == 1)
    ).astype(int)
    return df


# ══════════════════════════════════════════════════════════════
# GOLD REFERENCE  (ICT: merged into raw df *before* create_features;
# SMC: merged *after* create_features via gold/silver ratio columns)
# ══════════════════════════════════════════════════════════════
def attach_gold_reference_live(df: pd.DataFrame, df_gold: pd.DataFrame) -> pd.DataFrame:
    """ICT school: attaches `xau_close` onto the raw silver candles
    (same interval) before `ICTFeatureEngineer.create_features` runs —
    mirrors `attach_gold_reference()` in the training notebook."""
    if df.empty or df_gold is None or df_gold.empty:
        return df
    df_ref_small = (
        df_gold[["datetime", "close"]]
        .rename(columns={"close": "xau_close"})
        .sort_values("datetime")
    )
    return pd.merge_asof(
        df.sort_values("datetime"), df_ref_small,
        on="datetime", direction="backward",
    )


def merge_gold_silver_ratio_live(df_target: pd.DataFrame, df_gold_daily: pd.DataFrame) -> pd.DataFrame:
    """SMC school: mirrors `GoldSilverRatioProvider.merge_ratio()` —
    daily gold close (shifted one day, no leakage) merged onto the
    already feature-built silver frame."""
    if df_gold_daily is None or df_gold_daily.empty:
        return df_target
    df_gold = (
        df_gold_daily[["datetime", "close"]]
        .rename(columns={"close": "gold_close"})
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    df_gold["gold_close"] = df_gold["gold_close"].shift(1)
    df_gold.dropna(subset=["gold_close"], inplace=True)
    if df_gold.empty:
        return df_target

    df_merged = pd.merge_asof(
        df_target.sort_values("datetime"), df_gold,
        on="datetime", direction="backward",
    )
    df_merged["gold_close"] = df_merged["gold_close"].ffill()
    gsr = df_merged["gold_close"] / df_merged["close"].replace(0, np.nan)
    df_merged["gold_silver_ratio"] = gsr.ffill().fillna(0)
    roll_mean = df_merged["gold_silver_ratio"].rolling(90, min_periods=20).mean()
    roll_std = df_merged["gold_silver_ratio"].rolling(90, min_periods=20).std()
    df_merged["gsr_zscore"] = (
        (df_merged["gold_silver_ratio"] - roll_mean) / roll_std.replace(0, np.nan)
    ).fillna(0).clip(-4, 4)
    df_merged["gsr_change_20"] = df_merged["gold_silver_ratio"].pct_change(20).fillna(0)
    df_merged.drop(columns=["gold_close"], inplace=True)
    return df_merged.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════
# ⑦.٦  VOLUME PROFILE FEATURE ENGINE  (embedded — Market Profile)
# ══════════════════════════════════════════════════════════════
# منسوخ حرفيًا من محرّك تدريب Volume Profile (Cell 2) — بيبني نفس
# الفيتشورز بالظبط وقت التوصية. الموديل نفسه = XGBoost + RobustScaler،
# فمش محتاج الكلاسات دي علشان يتحمّل — محتاجها بس لبناء الفيتشورز.
# (numpy/pandas/RobustScaler متسطبين فوق بالفعل في نفس الملف.)
# ══════════════════════════════════════════════════════════════

NON_FEATURE_COLS = ["datetime", "open", "high", "low", "close", "volume",
                    "future_close", "pct_change", "target", "sample_weight"]

VP_BINS = 24
VP_VALUE_AREA_PCT = 0.70


def _adaptive_quality_gate(score, window=200, pct=0.90, min_periods=50):
    """بوابة إعداد عالي الجودة نسبية (أقوى 10% من آخر 200 شمعة) — rolling على الماضي فقط."""
    thresh = score.rolling(window, min_periods=min_periods).quantile(pct)
    return ((score >= thresh) & (score > 0)).astype(int)


def _as_missing(arr):
    """أي قيمة غير منطقية (inf أو أكبر من سقف float32) بتتحول لـ NaN = ناقصة."""
    arr = np.asarray(arr, dtype=np.float64)
    bad = ~np.isfinite(arr) | (np.abs(arr) > np.finfo(np.float32).max)
    if bad.any():
        arr = arr.copy()
        arr[bad] = np.nan
    return arr


def _frame_as_missing(df):
    """الأعمدة الرقمية كمصفوفة float64، والقيم غير المنطقية NaN."""
    return _as_missing(df.to_numpy(dtype=float, copy=False))


def _fix_degenerate_scale(scaler):
    """يمنع القسمة على مدى ربيعي منهار (أعمدة شبه ثابتة)."""
    scale = np.asarray(scaler.scale_, dtype=np.float64)
    center = np.abs(np.asarray(scaler.center_, dtype=np.float64))
    floor = np.maximum(center, 1.0) * 1e-9
    degenerate = ~np.isfinite(scale) | (scale <= floor)
    if degenerate.any():
        scale = scale.copy()
        scale[degenerate] = 1.0
        scaler.scale_ = scale
    return scaler


def _safe_atr(df):
    """ATR بأرضية صغيرة نسبة للسعر — يمنع القسمة على صفر في فترات الركود."""
    atr = df["atr"].astype(float)
    floor = df["close"].abs().astype(float) * 1e-6
    floor = floor.where(floor > 0, 1e-9)
    return atr.where(atr > floor, floor)


# ══════════════════════════════════════════════════════════════
# BaseFeatureEngineer — الأساس المشترك (النسخة اللي في نوت بوك VP)
# ══════════════════════════════════════════════════════════════
class BaseFeatureEngineer:
    def __init__(self):
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted = False

    # ── جلسات التداول (بتوقيت UTC) ──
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

    # ── مؤشرات الأساس ──
    def compute_base_indicators(self, df):
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]

        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()],
                       axis=1).max(axis=1)
        df["true_range"] = tr
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c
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

    # ── الفوليوم (بيرجع محايد لو المزود بيرجّع أصفار) ──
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

    # ── السوينجات المؤكدة (متجهية) ──
    def add_swing_points(self, df, lookback=5):
        df = df.copy()
        h, l = df["high"], df["low"]
        n = len(df)
        is_sw_high = np.zeros(n, dtype=int)
        is_sw_low = np.zeros(n, dtype=int)

        hv, lv = h.values, l.values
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
        df["prev_swing_high"] = df["last_swing_high"].where(
            df["last_swing_high"] != df["last_swing_high"].shift(1)).ffill().shift(1).ffill()
        df["prev_swing_low"] = df["last_swing_low"].where(
            df["last_swing_low"] != df["last_swing_low"].shift(1)).ffill().shift(1).ffill()
        df["dist_to_last_swing_high"] = (df["last_swing_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_last_swing_low"] = (df["close"] - df["last_swing_low"]) / (df["close"] + 1e-9)
        return df

    # ── إنهاء البايبلاين: الإزاحة بشمعة + التنضيف + تحديد الفيتشورز ──
    def _finalize(self, df, shift=True, extra_no_shift=None):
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

        exclude_final = NON_FEATURE_COLS
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    # ── السكيلر (نفس منطق التدريب — inf كناقص) ──
    def fit_scaler(self, X):
        if isinstance(X, pd.DataFrame):
            cols = list(X.columns)
            X = _frame_as_missing(X)
            self.feature_columns = cols
        else:
            X = _as_missing(X)
        self.scaler.fit(X)
        _fix_degenerate_scale(self.scaler)
        self.scaler_fitted = True

    def transform(self, X):
        if not self.scaler_fitted:
            raise RuntimeError("الـ scaler لازم يتدرب أولاً (fit_scaler)")
        if isinstance(X, pd.DataFrame):
            X = _frame_as_missing(X[self.feature_columns])
        else:
            X = _as_missing(X)
        return _as_missing(self.scaler.transform(X))

    def fit_transform(self, X):
        self.fit_scaler(X)
        return self.transform(X)


# ══════════════════════════════════════════════════════════════
# دوال البروفايل (منسوخة حرفيًا من محرّك التدريب)
# ══════════════════════════════════════════════════════════════
def _volume_source(df):
    """(حجم حقيقي لو موجود وإلا بديل المدى, هل هو حجم حقيقي؟)"""
    vol = df["volume"].astype(float).clip(lower=0) if "volume" in df.columns else None
    if vol is not None and vol.sum() > 0:
        return vol.values, True
    proxy = (df["high"] - df["low"]).astype(float).clip(lower=0)
    return proxy.values, False


def _hist_stats(hist, lo, step, close, va_pct=VP_VALUE_AREA_PCT):
    m, bins = hist.shape
    total = hist.sum(1)
    ok = total > 0
    safe_total = np.where(ok, total, 1.0)
    rows = np.arange(m)

    poc_bin = hist.argmax(1)
    centers = lo[:, None] + (np.arange(bins)[None, :] + 0.5) * step[:, None]
    poc = lo + (poc_bin + 0.5) * step

    lo_i, hi_i = poc_bin.copy(), poc_bin.copy()
    acc = hist[rows, poc_bin].astype(float)
    target = va_pct * total
    for _ in range(bins):
        need = (acc < target) & ((lo_i > 0) | (hi_i < bins - 1))
        if not need.any():
            break
        down = np.where(lo_i > 0, hist[rows, np.maximum(lo_i - 1, 0)], -1.0)
        up = np.where(hi_i < bins - 1, hist[rows, np.minimum(hi_i + 1, bins - 1)], -1.0)
        go_up = up >= down
        add = np.where(go_up, up, down)
        hi_i = np.where(need & go_up, hi_i + 1, hi_i)
        lo_i = np.where(need & ~go_up, lo_i - 1, lo_i)
        acc = acc + np.where(need, add, 0.0)
    val = lo + lo_i * step
    vah = lo + (hi_i + 1) * step

    p = hist / safe_total[:, None]
    entropy = -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)).sum(1) / np.log(bins)
    mean_px = (p * centers).sum(1)
    upper_frac = hist[:, bins // 2:].sum(1) / safe_total
    span = step * bins

    c_bin = np.clip(np.floor((close - lo) / np.where(step > 0, step, 1.0)).astype(int), 0, bins - 1)
    density = hist[rows, c_bin] / np.where(hist.max(1) > 0, hist.max(1), 1.0)

    out = dict(poc=poc, vah=vah, val=val, entropy=entropy, upper_frac=upper_frac,
               skew=(mean_px - poc) / np.where(span > 0, span, np.nan), density=density,
               poc_pos=(poc - lo) / np.where(span > 0, span, np.nan))
    for k, v in out.items():
        v = np.asarray(v, dtype=float).copy()
        v[~ok] = np.nan
        out[k] = v
    return out


def rolling_volume_profile(tp, vol, high, low, close, window, bins=VP_BINS, chunk=20000):
    n = len(tp)
    keys = ("poc", "vah", "val", "entropy", "upper_frac", "skew", "density", "poc_pos")
    res = {k: np.full(n, np.nan) for k in keys}
    if n < window:
        return res

    swv = np.lib.stride_tricks.sliding_window_view
    w_lo = pd.Series(low).rolling(window).min().values[window - 1:]
    w_hi = pd.Series(high).rolling(window).max().values[window - 1:]
    tp_w, vol_w = swv(tp, window), swv(vol, window)
    m = len(tp_w)

    for s in range(0, m, chunk):
        e = min(m, s + chunk)
        lo, hi = w_lo[s:e], w_hi[s:e]
        span = hi - lo
        step = np.where(span > 0, span / bins, np.nan)
        idx = np.floor((tp_w[s:e] - lo[:, None]) / np.where(span > 0, span, 1.0)[:, None] * bins)
        idx = np.clip(idx, 0, bins - 1).astype(np.int64)
        flat = (idx + (np.arange(e - s) * bins)[:, None]).ravel()
        hist = np.bincount(flat, weights=vol_w[s:e].ravel(), minlength=(e - s) * bins
                           ).reshape(e - s, bins)
        st = _hist_stats(hist, lo, step, close[window - 1 + s: window - 1 + e])
        for k in keys:
            res[k][window - 1 + s: window - 1 + e] = st[k]
    return res


def prior_day_profile(df, vol, bins=VP_BINS):
    dt = df["datetime"]
    if len(dt) < 3 or dt.diff().median() >= pd.Timedelta(hours=20):
        return None
    day = dt.dt.normalize().values
    tp = ((df["high"] + df["low"] + df["close"]) / 3).values
    hi, lo, cl = df["high"].values, df["low"].values, df["close"].values
    days, starts = np.unique(day, return_index=True)
    ends = np.append(starts[1:], len(df))

    levels = {}
    for d, s, e in zip(days, starts, ends):
        d_lo, d_hi = lo[s:e].min(), hi[s:e].max()
        if e - s < 3 or d_hi <= d_lo:
            continue
        step = (d_hi - d_lo) / bins
        idx = np.clip(np.floor((tp[s:e] - d_lo) / step).astype(int), 0, bins - 1)
        hist = np.bincount(idx, weights=vol[s:e], minlength=bins)[None, :].astype(float)
        st = _hist_stats(hist, np.array([d_lo]), np.array([step]), cl[e - 1:e])
        levels[d] = (st["poc"][0], st["vah"][0], st["val"][0])

    if not levels:
        return None
    lv = pd.DataFrame(levels, index=["poc", "vah", "val"]).T.sort_index()
    lv = lv.shift(1)
    mapped = lv.reindex(day)
    return {k: mapped[k].values for k in ("poc", "vah", "val")}


# ══════════════════════════════════════════════════════════════
# VolumeProfileFeatureEngineer (منسوخ حرفيًا من محرّك التدريب)
# ══════════════════════════════════════════════════════════════
class VolumeProfileFeatureEngineer(BaseFeatureEngineer):

    def add_profile_features(self, df, vol, short_w, long_w, mid_w=None):
        df = df.copy()
        c, atr = df["close"], _safe_atr(df)
        tp = ((df["high"] + df["low"] + c) / 3).values
        hi, lo, cl = df["high"].values, df["low"].values, c.values

        wins = (("s", short_w),) + ((("m", mid_w),) if mid_w else ()) + (("l", long_w),)
        for tag, w in wins:
            prof = rolling_volume_profile(tp, vol, hi, lo, cl, w)
            poc, vah, val = (pd.Series(prof[k], index=df.index) for k in ("poc", "vah", "val"))
            p = f"vp_{tag}_"

            df[p + "dist_poc_atr"] = ((c - poc) / atr).clip(-15, 15)
            df[p + "dist_vah_atr"] = ((c - vah) / atr).clip(-15, 15)
            df[p + "dist_val_atr"] = ((c - val) / atr).clip(-15, 15)
            df[p + "above_vah"] = (c > vah).astype(int)
            df[p + "below_val"] = (c < val).astype(int)
            df[p + "inside_va"] = ((c <= vah) & (c >= val)).astype(int)
            va_w = (vah - val).replace(0, np.nan)
            df[p + "va_position"] = ((c - val) / va_w).clip(-2, 3)
            df[p + "va_width_pct"] = (va_w / c)
            df[p + "va_width_atr"] = (va_w / atr).clip(0, 60)
            df[p + "va_width_rank"] = df[p + "va_width_pct"].rolling(200, min_periods=50).rank(pct=True)
            df[p + "poc_pos_in_range"] = prof["poc_pos"]
            df[p + "skew"] = prof["skew"]
            df[p + "entropy"] = prof["entropy"]
            df[p + "upper_volume_frac"] = prof["upper_frac"]
            df[p + "density_at_price"] = prof["density"]
            df[p + "in_lvn"] = (df[p + "density_at_price"] < 0.30).astype(int)
            df[p + "in_hvn"] = (df[p + "density_at_price"] > 0.80).astype(int)
            df[p + "poc_migration_10"] = ((poc - poc.shift(10)) / atr).clip(-15, 15)
            df[p + "poc_migration_ema"] = df[p + "poc_migration_10"].ewm(span=5, adjust=False).mean()
            df[p + "va_overlap_shift"] = ((val - val.shift(short_w // 2 or 1)) / atr).clip(-15, 15)
            df[p + "accept_above_5"] = df[p + "above_vah"].rolling(5, min_periods=1).sum() / 5
            df[p + "accept_below_5"] = df[p + "below_val"].rolling(5, min_periods=1).sum() / 5
            df[f"_{tag}_poc"], df[f"_{tag}_vah"], df[f"_{tag}_val"] = poc, vah, val

        pdp = prior_day_profile(df, vol)
        if pdp is not None:
            pd_poc, pd_vah, pd_val = (pd.Series(pdp[k], index=df.index) for k in ("poc", "vah", "val"))
            df["vp_pd_dist_poc_atr"] = ((c - pd_poc) / atr).clip(-15, 15)
            df["vp_pd_dist_vah_atr"] = ((c - pd_vah) / atr).clip(-15, 15)
            df["vp_pd_dist_val_atr"] = ((c - pd_val) / atr).clip(-15, 15)
            df["vp_pd_state"] = np.where(c > pd_vah, 1, np.where(c < pd_val, -1, 0))
            df["vp_pd_poc_above"] = (c > pd_poc).astype(int)
            df["vp_pd_va_width_pct"] = (pd_vah - pd_val) / c
        return df

    def add_flow_features(self, df, vol, short_w):
        df = df.copy()
        c, h, l = df["close"], df["high"], df["low"]
        atr = _safe_atr(df)
        v = pd.Series(vol, index=df.index)

        delta = v * (2 * df["close_position"] - 1)
        for n in (5, 20, 50):
            df[f"vp_delta_ratio_{n}"] = (
                delta.rolling(n, min_periods=max(2, n // 4)).sum()
                / (v.rolling(n, min_periods=max(2, n // 4)).sum() + 1e-9)
            ).clip(-1, 1)
        cum_delta = delta.cumsum()
        df["vp_delta_slope_20"] = ((cum_delta - cum_delta.shift(20))
                                   / (v.rolling(20, min_periods=5).sum() + 1e-9)).clip(-1, 1)
        px_chg = (c - c.shift(20)) / atr
        df["vp_delta_price_div_bear"] = ((px_chg > 1) & (df["vp_delta_ratio_20"] < 0)).astype(int)
        df["vp_delta_price_div_bull"] = ((px_chg < -1) & (df["vp_delta_ratio_20"] > 0)).astype(int)

        tp = (h + l + c) / 3
        pv = (tp * v).rolling(short_w, min_periods=short_w // 2).sum()
        vv = v.rolling(short_w, min_periods=short_w // 2).sum()
        vwap = pv / (vv + 1e-9)
        dev = (tp - vwap)
        sd = np.sqrt((dev ** 2 * v).rolling(short_w, min_periods=short_w // 2).sum() / (vv + 1e-9))
        df["vp_vwap_dist_atr"] = ((c - vwap) / atr).clip(-15, 15)
        df["vp_vwap_z"] = ((c - vwap) / (sd + 1e-9)).clip(-5, 5)
        df["vp_vwap_slope"] = ((vwap - vwap.shift(5)) / atr).clip(-10, 10)

        rel = v / (v.rolling(20, min_periods=5).mean() + 1e-9)
        df["vp_effort_result"] = (rel / (df["range_atr"] + 0.1)).clip(0, 20)
        df["vp_absorption"] = ((rel > 1.5) & (df["range_atr"] < 0.8)).astype(int)
        df["vp_volume_climax"] = ((rel > 2.5) & (df["range_atr"] > 1.5)).astype(int)
        return df

    def add_value_trend(self, df):
        df = df.copy()
        c = df["close"]
        mig = df["vp_s_poc_migration_ema"]
        df["vp_value_trend"] = np.where(
            (c > df["_s_poc"]) & (mig > 0.05), 1,
            np.where((c < df["_s_poc"]) & (mig < -0.05), -1, 0))
        df["trend_state"] = df["vp_value_trend"]
        df["regime_balanced"] = ((df["vp_s_va_width_rank"] < 0.35)
                                 & (df["vp_s_poc_migration_10"].abs() < 0.5)).astype(int)
        df["regime_trending"] = (df["vp_s_poc_migration_10"].abs() > 1.0).astype(int)
        return df

    def add_confluence_score(self, df, has_real_volume=False):
        df = df.copy()
        d5, d20 = df["vp_delta_ratio_5"], df["vp_delta_ratio_20"]
        mig = df["vp_s_poc_migration_ema"]

        accept_bull = (df["vp_s_above_vah"] * (mig > 0).astype(int) * (d20 > 0).astype(int))
        accept_bear = (df["vp_s_below_val"] * (mig < 0).astype(int) * (d20 < 0).astype(int))

        reject_bull = ((df["vp_s_dist_val_atr"].between(-1.5, 0.3)).astype(int)
                       * (df["lower_wick_pct"] > 0.30).astype(int) * (d5 > 0).astype(int))
        reject_bear = ((df["vp_s_dist_vah_atr"].between(-0.3, 1.5)).astype(int)
                       * (df["upper_wick_pct"] > 0.30).astype(int) * (d5 < 0).astype(int))

        poc_bull = ((df["vp_s_dist_poc_atr"] > 0) & (df["vp_s_dist_poc_atr"] < 1.5)
                    & (mig > 0)).astype(int)
        poc_bear = ((df["vp_s_dist_poc_atr"] < 0) & (df["vp_s_dist_poc_atr"] > -1.5)
                    & (mig < 0)).astype(int)

        long_bull = ((df["_l_poc"] < df["close"]) & (df["vp_l_poc_migration_ema"] > 0)).astype(int)
        long_bear = ((df["_l_poc"] > df["close"]) & (df["vp_l_poc_migration_ema"] < 0)).astype(int)

        if "vp_pd_poc_above" in df.columns:
            pd_bull = df["vp_pd_poc_above"].astype(int)
            pd_bear = 1 - pd_bull
        else:
            pd_bull = (df["vp_vwap_dist_atr"] > 0).astype(int)
            pd_bear = (df["vp_vwap_dist_atr"] < 0).astype(int)

        flow_bull = ((d20 > 0).astype(int) + (df["vp_delta_slope_20"] > 0).astype(int)) / 2
        flow_bear = ((d20 < 0).astype(int) + (df["vp_delta_slope_20"] < 0).astype(int)) / 2

        vol_boost = (0.85 + 0.15 * (df["relative_volume"] >= 1.2).astype(int)) if has_real_volume else 1.0

        df["vp_confluence_bull"] = ((
            0.28 * accept_bull + 0.22 * reject_bull + 0.12 * poc_bull
            + 0.13 * long_bull + 0.10 * pd_bull + 0.10 * flow_bull
            + 0.05 * df["vp_delta_price_div_bull"]
        ) * vol_boost).clip(0, 1.5)
        df["vp_confluence_bear"] = ((
            0.28 * accept_bear + 0.22 * reject_bear + 0.12 * poc_bear
            + 0.13 * long_bear + 0.10 * pd_bear + 0.10 * flow_bear
            + 0.05 * df["vp_delta_price_div_bear"]
        ) * vol_boost).clip(0, 1.5)
        df["vp_confluence_net"] = df["vp_confluence_bull"] - df["vp_confluence_bear"]
        df["vp_high_quality_bull"] = _adaptive_quality_gate(df["vp_confluence_bull"])
        df["vp_high_quality_bear"] = _adaptive_quality_gate(df["vp_confluence_bear"])
        df["vp_setup_rank_bull"] = df["vp_confluence_bull"].rolling(
            200, min_periods=50).rank(pct=True).fillna(0.5)
        df["vp_setup_rank_bear"] = df["vp_confluence_bear"].rolling(
            200, min_periods=50).rank(pct=True).fillna(0.5)
        df["vp_accept_bull"], df["vp_accept_bear"] = accept_bull, accept_bear
        df["vp_reject_bull"], df["vp_reject_bear"] = reject_bull, reject_bear
        return df

    def add_value_structure_features(self, df):
        df = df.copy()
        c, h, l, atr = df["close"], df["high"], df["low"], _safe_atr(df)
        s_poc, s_vah, s_val = df["_s_poc"], df["_s_vah"], df["_s_val"]
        l_poc, l_vah, l_val = df["_l_poc"], df["_l_vah"], df["_l_val"]

        df["vp_sl_poc_gap_atr"] = ((s_poc - l_poc) / atr).clip(-15, 15)
        overlap = (np.minimum(s_vah, l_vah) - np.maximum(s_val, l_val)).clip(lower=0)
        df["vp_sl_va_overlap"] = (overlap / (s_vah - s_val).replace(0, np.nan)).clip(0, 1)
        df["vp_sl_va_width_ratio"] = ((s_vah - s_val) / (l_vah - l_val).replace(0, np.nan)).clip(0, 5)
        df["vp_s_poc_in_l_va"] = ((s_poc <= l_vah) & (s_poc >= l_val)).astype(int)

        above, below, inside = df["vp_s_above_vah"], df["vp_s_below_val"], df["vp_s_inside_va"]
        df["vp_s_breakout_up"] = ((above == 1) & (above.shift(1) == 0)).astype(int)
        df["vp_s_breakout_dn"] = ((below == 1) & (below.shift(1) == 0)).astype(int)
        df["vp_s_failed_auction_up"] = ((inside == 1) & (above.shift(1) == 1)).astype(int)
        df["vp_s_failed_auction_dn"] = ((inside == 1) & (below.shift(1) == 1)).astype(int)
        outside = 1 - inside
        df["vp_s_bars_outside_va"] = outside.groupby((outside == 0).cumsum()).cumsum().clip(0, 50)

        df["vp_s_poc_touch_20"] = ((l <= s_poc) & (h >= s_poc)).astype(int).rolling(20, min_periods=5).mean()
        df["vp_s_dist_poc_chg_5"] = (df["vp_s_dist_poc_atr"] - df["vp_s_dist_poc_atr"].shift(5)).clip(-15, 15)

        vwap = c - df["vp_vwap_dist_atr"] * atr
        df["vp_vwap_poc_gap_atr"] = ((vwap - s_poc) / atr).clip(-15, 15)
        df["vp_delta_accel"] = (df["vp_delta_ratio_5"] - df["vp_delta_ratio_20"]).clip(-2, 2)

        l_above, l_below, l_inside = df["vp_l_above_vah"], df["vp_l_below_val"], df["vp_l_inside_va"]
        df["vp_l_breakout_up"] = ((l_above == 1) & (l_above.shift(1) == 0)).astype(int)
        df["vp_l_breakout_dn"] = ((l_below == 1) & (l_below.shift(1) == 0)).astype(int)
        df["vp_l_failed_auction_up"] = ((l_inside == 1) & (l_above.shift(1) == 1)).astype(int)
        df["vp_l_failed_auction_dn"] = ((l_inside == 1) & (l_below.shift(1) == 1)).astype(int)
        df["vp_l_poc_touch_50"] = ((l <= l_poc) & (h >= l_poc)).astype(int).rolling(50, min_periods=10).mean()
        df["vp_s_va_width_chg_10"] = (((s_vah - s_val) - (s_vah - s_val).shift(10)) / atr).clip(-15, 15)
        df["vp_s_dist_poc_rank_100"] = df["vp_s_dist_poc_atr"].rolling(100, min_periods=20).rank(pct=True)
        return df

    def create_features(self, df, config, shift=True):
        vol, real_volume = _volume_source(df)
        short_w = int(config.get("vp_window", 60))
        long_w = short_w * 3
        mid_w = short_w * 2

        df = self.add_sessions(df)
        df = self.compute_base_indicators(df)
        df = self.add_volume_features(df)
        df = self.add_swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self.add_profile_features(df, vol, short_w, long_w, mid_w)
        df = self.add_flow_features(df, vol, short_w)
        df = self.add_value_trend(df)
        df = self.add_confluence_score(df, has_real_volume=real_volume)
        df = self.add_value_structure_features(df)
        df.attrs["has_real_volume"] = real_volume
        df = df.drop(columns=["_s_poc", "_s_vah", "_s_val", "_m_poc", "_m_vah", "_m_val",
                              "_l_poc", "_l_vah", "_l_val"])
        if not real_volume:
            df = df.drop(columns=["relative_volume", "volume_zscore",
                                  "high_relative_volume", "volume_trend"], errors="ignore")
        df = df.iloc[long_w:].reset_index(drop=True)
        return self._finalize(df, shift=shift)


# ══════════════════════════════════════════════════════════════
# دوال ما بعد الفيتشور (منسوخة حرفيًا — بتتطبّق بعد create_features)
# ══════════════════════════════════════════════════════════════
def _add_confluence_regime_interaction(df, confluence_bull_col, confluence_bear_col):
    if confluence_bull_col not in df.columns or confluence_bear_col not in df.columns:
        return df
    df = df.copy()
    regime_strength = (df.get("adx_proxy_14", 50) / 50.0).clip(0.5, 1.5)
    df[f"{confluence_bull_col}_regime"] = df[confluence_bull_col] * regime_strength
    df[f"{confluence_bear_col}_regime"] = df[confluence_bear_col] * regime_strength
    return df


def _add_regime_features(df):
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
    df = df.copy()
    for n in (20, 50, 100):
        df[f"roc_{n}"] = df["close"].pct_change(n)
    return df


FeatureEngineer = VolumeProfileFeatureEngineer


# ══════════════════════════════════════════════════════════════
# INFERENCE HELPERS — تُستدعى من silver_api.py وقت التوصية
# ══════════════════════════════════════════════════════════════
def vp_build_features(raw_df, config, feature_columns=None):
    """
    بيبني نفس فيتشورز التدريب بالظبط لأي فريم:
      create_features -> _add_regime_features -> _add_long_horizon_momentum_features
      -> _add_confluence_regime_interaction

    لو feature_columns بتاعة الموديل مفيهاش أعمدة الحجم الخام (relative_volume ...)،
    يبقى الموديل اتدرب على حجم=0 (بديل المدى) — فبنصفّر الـ volume هنا كمان عشان
    التوصية الحية تطابق التدريب 100% حتى لو المزود رجّع حجم غير صفري لحظيًا.
    """
    raw_df = raw_df.copy()
    if feature_columns is not None and "relative_volume" not in feature_columns:
        raw_df["volume"] = 0.0

    fe = VolumeProfileFeatureEngineer()
    df = fe.create_features(raw_df, config, shift=True)
    df = _add_regime_features(df)
    df = _add_long_horizon_momentum_features(df)
    df = _add_confluence_regime_interaction(df, "vp_confluence_bull", "vp_confluence_bear")
    return df


def vp_transform_last(scaler, feature_columns, feat_df):
    """
    يقيّس آخر صف بنفس منطق BaseFeatureEngineer.transform (inf كناقص) —
    مع محاذاة الأعمدة على feature_columns بتاعة الموديل (أي عمود ناقص = 0).
    """
    aligned = feat_df.reindex(columns=feature_columns, fill_value=0.0).iloc[[-1]]
    X = _frame_as_missing(aligned)
    return _as_missing(scaler.transform(X))


def vp_predict_proba(models, scaler, feature_columns, feat_df):
    """
    متوسط احتمال الصعود عبر قائمة موديلات VP (نفس طريقة التدريب:
    np.mean على predict_proba). بيقبل موديل واحد أو قائمة.
    """
    X_scaled = vp_transform_last(scaler, feature_columns, feat_df)
    if not isinstance(models, (list, tuple)):
        models = [models]
    probs = [float(m.predict_proba(X_scaled)[0][1]) for m in models]
    return float(np.mean(probs))


# ══════════════════════════════════════════════════════════════
# ⑧  SIGNAL ENGINE
# ══════════════════════════════════════════════════════════════
class SignalEngine:

    def __init__(self, mm: ModelsManager, fetcher: SilverDataFetcher):
        # كاشف الأنماط الهارمونية (silver-tuned):
        # tolerance/swing_lookback/prz_atr_mult كلها معايرة للفضة
        # عشان تعامل تقلبها العالي وضجيج شموعها.
        self.hpd     = HarmonicPatternDetector(
            tolerance=0.15,
            swing_lookback=4,
            prz_atr_mult=2.0,
            atr_fallback_pct=0.01,
        )
        self.mm      = mm
        self.fetcher = fetcher
        self.cfe     = ClassicFeatureEngineer()
        self.tfe     = TechnicalFeatureEngineer()

    def _htf_config(self, school: str, htf_key: str, fallback: dict) -> dict:
        """يفضّل الـ config المحفوظ فعليًا مع موديل نفس المدرسة على الفريم
        الأعلى (لو محمّل) — نفس الـ config اللي اتدرب بيه الـ HTF فعلاً.
        لو مش متاح (الموديل ده مش محمّل)، بيرجع لنفس config الفريم الحالي
        كأقرب تقريب متاح بدل ما يفشل الطلب كله."""
        try:
            return self.mm.get(school, htf_key)["config"]
        except FileNotFoundError:
            return fallback

    def _build_ict_features(self, timeframe: str, config: dict, raw_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        outputsize = CANDLES_NEEDED.get(timeframe, 300)
        df_gold = self.fetcher.fetch_cached(timeframe, REFERENCE_METAL_SYMBOL, outputsize=outputsize)
        df_with_gold = attach_gold_reference_live(raw_df, df_gold)
        feat_df = ICTFeatureEngineer().create_features(df_with_gold, config, shift=True)

        htf_key = config.get("larger_tf")
        if htf_key:
            htf_config = self._htf_config("ict", htf_key, config)
            htf_size   = CANDLES_NEEDED.get(htf_key, 300)
            df_htf_raw  = self.fetcher.fetch_cached(htf_key, symbol, outputsize=htf_size)
            df_htf_gold = self.fetcher.fetch_cached(htf_key, REFERENCE_METAL_SYMBOL, outputsize=htf_size)
            df_htf_with_gold = attach_gold_reference_live(df_htf_raw, df_htf_gold)
            if not df_htf_with_gold.empty:
                htf_feat = ICTFeatureEngineer().create_features(df_htf_with_gold, htf_config, shift=True)
                feat_df = merge_htf_bias(feat_df, htf_feat, timeframe, HTF_FEATURES_ICT)
                feat_df = apply_htf_confluence(feat_df, timeframe, "ict_confluence")
        return feat_df

    def _build_smc_features(self, timeframe: str, config: dict, raw_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        feat_df = SMCFeatureEngineer().create_features(raw_df, config, shift=True)

        htf_key = config.get("larger_tf")
        if htf_key:
            htf_config = self._htf_config("smc", htf_key, config)
            htf_size   = CANDLES_NEEDED.get(htf_key, 300)
            df_htf_raw = self.fetcher.fetch_cached(htf_key, symbol, outputsize=htf_size)
            if not df_htf_raw.empty:
                htf_feat = SMCFeatureEngineer().create_features(df_htf_raw, htf_config, shift=True)
                feat_df = merge_htf_bias(feat_df, htf_feat, timeframe, HTF_FEATURES_SMC)
                feat_df = apply_htf_confluence(feat_df, timeframe, "smc_confluence")

        df_gold_daily = self.fetcher.fetch_cached("1d", REFERENCE_METAL_SYMBOL, outputsize=300)
        feat_df = merge_gold_silver_ratio_live(feat_df, df_gold_daily)
        return feat_df

    async def generate(
        self,
        school:     str,
        timeframe:  str,
        lang:       str,
        symbol:     str = "XAG/USD",
        strict_htf: bool = False,
    ) -> dict:
        t = get_t(lang)

        # ── Harmonic School routing ─────────────────────────────
        # مدرسة "harmonic" مفيهاش موديل خاص. المنطق:
        #   ① بتحمّل نفس ملفات موديل الكلاسيك (بكل الفيتشورز)
        #   ② بتحسب فيتشورز الكلاسيك وتاخد الاحتمال prob_up
        #   ③ بعدين تشغّل HarmonicPatternDetector على البيانات الخام
        #   ④ لو النمط متزامن مع اتجاه الكلاسيك → boost الإشارة
        #   ⑤ لو مفيش نمط → الإشارة زي ما هي من الكلاسيك (مفيش عقوبة)
        model_school = "classic" if school == "harmonic" else school

        # 1. موديل — لو المدرسة harmonic بنستخدم موديل الكلاسيك المحمّل
        bundle          = self.mm.get(model_school, timeframe)
        model           = bundle.get("model")
        models_list     = bundle.get("models")          # قائمة موديلات (volume_profile)
        scaler          = bundle["scaler"]
        feature_columns = bundle["feature_columns"]
        config          = bundle.get("config", TIMEFRAME_CONFIG.get(timeframe, {}))

        # 2. بيانات
        if school == "volume_profile":
            raw_df = self.fetcher.fetch(
                timeframe, symbol,
                outputsize=VP_CANDLES_NEEDED.get(timeframe, 800),
            )
        else:
            raw_df = self.fetcher.fetch(timeframe, symbol)
        if raw_df.empty or len(raw_df) < 50:
            raise RuntimeError("بيانات غير كافية من TwelveData")

        # 3. Feature Engineering
        if school == "classic":
            feat_df = self.cfe.build(raw_df, config)
        elif school == "harmonic":
            # نفس فيتشورز الكلاسيك — الموديل بيشتغل عليها بالظبط،
            # والفلتر الهارموني بيتركّب فوق النتيجة بعد الـ predict.
            feat_df = self.cfe.build(raw_df, config)
        elif school == "technical":
            feat_df = self.tfe.build(raw_df)
        elif school == "ict":
            feat_df = self._build_ict_features(timeframe, config, raw_df, symbol)
        elif school == "smc":
            feat_df = self._build_smc_features(timeframe, config, raw_df, symbol)
        elif school == "volume_profile":
            # نفس فيتشورز التدريب بالظبط لأي فريم:
            #   create_features -> _add_regime_features
            #   -> _add_long_horizon_momentum_features -> _add_confluence_regime_interaction
            feat_df = vp_build_features(raw_df, config, feature_columns)
            if feat_df.empty:
                raise RuntimeError(
                    "بيانات غير كافية لبناء فيتشورز Volume Profile على هذا الفريم"
                )
        else:
            raise HTTPException(400, f"school must be: {VALID_SCHOOLS}")

        # 4. Align columns
        for mc in [c for c in feature_columns if c not in feat_df.columns]:
            feat_df[mc] = 0.0

        # 5. Predict
        if school == "volume_profile":
            # متوسط احتمال الصعود عبر قائمة موديلات VP (نفس طريقة التدريب)
            prob_up = vp_predict_proba(models_list, scaler, feature_columns, feat_df)
        else:
            last_row    = feat_df[feature_columns].iloc[[-1]].fillna(0)
            last_scaled = scaler.transform(last_row)
            prob_up     = float(model.predict_proba(last_scaled)[0][1])

        # ── 5.b) Silver Harmonic filter — يشتغل بس لمدرسة "harmonic" ──
        # نافذة أطول (120) و max_bars_since أكبر (20) مقارنة بالدهب،
        # لأن نموذجات الفضة بتاخد وقت أطول لتكتمل و PRZ بتفضل
        # صالحة فترة أطول. MAX_BOOST أقل شوية (0.12 بدل 0.15) لأن
        # ضجيج الفضة بيخلي فرص الـ false pattern أعلى.
        harmonic_info = None
        original_prob_up = prob_up
        if school == "harmonic":
            harmonic_info = self.hpd.detect_last_pattern(
                raw_df, window=120, max_bars_since=20
            )
            if harmonic_info["found"]:
                p_dir    = harmonic_info["direction"]   # +1 صاعد / -1 هابط
                p_strn   = harmonic_info["strength"]    # 0..1
                in_prz   = harmonic_info["in_prz"]      # 0 أو 1
                prz_mult = 1.0 + 0.5 * in_prz

                # Silver-tuned max boost — أقل من الدهب (0.12 مقابل 0.15)
                # بسبب زيادة احتمال false patterns في السوق التقلبي
                MAX_BOOST = 0.12

                if prob_up >= 0.5 and p_dir > 0:
                    # كلاسيك BUY + هارمونيك صاعد → تعزيز صاعد
                    boost   = MAX_BOOST * p_strn * prz_mult
                    prob_up = min(0.95, prob_up + boost)
                elif prob_up < 0.5 and p_dir < 0:
                    # كلاسيك SELL + هارمونيك هابط → تعزيز هابط
                    boost   = MAX_BOOST * p_strn * prz_mult
                    prob_up = max(0.05, prob_up - boost)
                # نمط معاكس → إضعاف بسيط جداً (0.04 بدل 0.05 في الدهب)
                elif prob_up >= 0.5 and p_dir < 0:
                    weaken  = 0.04 * p_strn
                    prob_up = max(0.50, prob_up - weaken)
                elif prob_up < 0.5 and p_dir > 0:
                    weaken  = 0.04 * p_strn
                    prob_up = min(0.50, prob_up + weaken)

        # 6. Decision
        buy_th  = config.get("buy_threshold",  0.62)
        sell_th = config.get("sell_threshold", 0.38)
        raw_sig = "buy" if prob_up >= buy_th else ("sell" if prob_up <= sell_th else "hold")

        # 6.٥ فلتر محاذاة الفريم الأعلى (ict_silver / smc_silver فقط، اختياري)
        # نفس قاعدة top-down bias في ICT: مفيش صفقة عكس اتجاه الفريم الأعلى.
        # بيقلل عدد الإشارات، مش بيضمن ربح — بس بيمنع الإشارات اللي بتعاكس
        # الاتجاه الأكبر صراحةً حسب فيتشورز الموديل نفسه.
        confluence_score = None
        htf_aligned       = None
        prefix = "ict_confluence" if school == "ict" else ("smc_confluence" if school == "smc" else None)
        if prefix and f"{prefix}_net_htf" in feat_df.columns:
            confluence_score = round(float(feat_df[f"{prefix}_net_htf"].iloc[-1]), 3)
        if strict_htf and school in ("ict", "smc"):
            bull_pass_col = "htf_confluence_filter_bull_pass"
            bear_pass_col = "htf_confluence_filter_bear_pass"
            if raw_sig == "buy" and bull_pass_col in feat_df.columns:
                htf_aligned = bool(feat_df[bull_pass_col].iloc[-1])
                if not htf_aligned:
                    raw_sig = "hold"
            elif raw_sig == "sell" and bear_pass_col in feat_df.columns:
                htf_aligned = bool(feat_df[bear_pass_col].iloc[-1])
                if not htf_aligned:
                    raw_sig = "hold"

        # 7. Entry / SL / TP
        price   = float(raw_df["close"].iloc[-1])
        atr_val = float(feat_df["atr"].iloc[-1]) if "atr" in feat_df.columns else price * 0.002
        sl_mult = config.get("atr_sl_mult", ATR_SL_MULT)
        tp_mult = config.get("atr_tp_mult", ATR_TP_MULT)

        if raw_sig == "buy":
            entry = price
            sl    = round(price - sl_mult * atr_val, 4)
            tp    = round(price + tp_mult * atr_val, 4)
        elif raw_sig == "sell":
            entry = price
            sl    = round(price + sl_mult * atr_val, 4)
            tp    = round(price - tp_mult * atr_val, 4)
        else:
            entry = sl = tp = price

        # 8. Pattern / structure message — نمرّر harmonic_info لمدرسة "harmonic"
        msg = self._build_message(feat_df, school, lang, harmonic_info)

        # 9. Confidence label
        # عتبة القرار (buy_th/sell_th) بتتعاير لكل فريم وقت التدريب على حدة —
        # ممكن تبقى 0.55 لفريم و0.70 لفريم تاني. عتبة ثابتة عامة زي 0.65/0.80
        # كانت بتخلي أي إشارة عند فريم بعتبة معايرة منخفضة تطلع "ضعيفة" دايمًا
        # حتى لو هي فعلاً عند نفس الحافة اللي الموديل اعتبرها قرار حاسم وقت
        # التدريب. الحساب هنا بقى *نسبي لعتبة الفريم نفسه* (0 = عند العتبة
        # بالظبط، 1 = أقصى ثقة ممكنة). ده مش تلاعب في الأرقام — الاحتمال
        # الخام (confidence/confidence_percent) لسه بيترجع زي ما هو من غير
        # أي تعديل؛ ده بس تصنيف أعدل لقوة الإشارة نسبةً لمعيار الموديل نفسه.
        if raw_sig == "hold":
            conf_lbl = t["conf_neutral"]
            signal_strength = 0.0
        else:
            if raw_sig == "buy":
                signal_strength = (prob_up - buy_th) / max(1e-6, 1.0 - buy_th)
            else:  # sell
                signal_strength = (sell_th - prob_up) / max(1e-6, sell_th)
            signal_strength = round(max(0.0, min(1.0, signal_strength)), 3)
            if   signal_strength >= 0.5: conf_lbl = t["conf_strong"]
            elif signal_strength >= 0.2: conf_lbl = t["conf_medium"]
            else:                        conf_lbl = t["conf_weak"]

        rr = round(tp_mult / sl_mult, 1)

        response = {
            "signal":             t[raw_sig],
            "signal_code":        raw_sig.upper(),
            "confidence":         round(prob_up, 3),
            "confidence_percent": round(prob_up * 100, 1),
            "confidence_label":   conf_lbl,
            "signal_strength_percent": round(signal_strength * 100, 1),
            "entry":              round(entry, 4),
            "tp":                 tp,
            "sl":                 sl,
            "rr_ratio":           f"1:{rr}",
            "current_price":      round(price, 4),
            "atr":                round(atr_val, 4),
            "message":            msg,
            "confluence_score":   confluence_score,
            "htf_aligned":        htf_aligned,
            "timeframe":          timeframe,
            "school":             t.get(school, t["technical"]),
            "lang":               lang,
            "symbol":             symbol,
            "timestamp":          str(raw_df["datetime"].iloc[-1]),
        }

        # ── تفاصيل إضافية لمدرسة Harmonic (silver) ─────────────
        # قسم "harmonic" في الرد بيوضح: هل النمط اتكشف؟ نوعه،
        # اتجاهه، قوته، مسافة السعر عن PRZ، والاحتمال الأصلي قبل
        # التعزيز. الأسعار مقربة لـ 4 خانات عشرية (زي باقي الفضة).
        if school == "harmonic":
            hi = harmonic_info or self.hpd._null_result()
            response["harmonic"] = {
                "detected":      bool(hi["found"]),
                "pattern_type":  hi["type"],
                "direction":     ("bullish" if hi["direction"] > 0
                                  else ("bearish" if hi["direction"] < 0 else "none")),
                "strength":      round(float(hi["strength"]), 3),
                "in_prz":        bool(hi["in_prz"]),
                "bars_since":    int(hi["bars_since"]),
                "dist_to_prz":   round(float(hi["dist_to_prz"]), 3),
                "prz_high":      round(float(hi["prz_high"]), 4),
                "prz_low":       round(float(hi["prz_low"]), 4),
                "classic_prob":  round(float(original_prob_up), 3),
                "boosted_prob":  round(float(prob_up), 3),
                "boost_applied": round(float(prob_up - original_prob_up), 3),
            }

        return response

    def _build_message(self, df: pd.DataFrame, school: str, lang: str,
                       harmonic_info: Optional[dict] = None) -> str:
        t    = get_t(lang)
        msgs = []

        # ── مدرسة Volume Profile ──
        if school == "volume_profile":
            def _last(col):
                return float(df[col].iloc[-1]) if col in df.columns else 0.0
            if   _last("vp_s_above_vah") > 0: msgs.append(t["vp_above_value"])
            elif _last("vp_s_below_val") > 0: msgs.append(t["vp_below_value"])
            elif _last("vp_s_inside_va") > 0: msgs.append(t["vp_inside_value"])
            vt = _last("vp_value_trend")
            if   vt > 0: msgs.append(t["vp_value_rising"])
            elif vt < 0: msgs.append(t["vp_value_falling"])
            if   _last("regime_trending") > 0: msgs.append(t["vp_trending"])
            elif _last("regime_balanced") > 0: msgs.append(t["vp_balanced"])
            if "trend_filter" in df.columns:
                msgs.append(t["uptrend"] if _last("trend_filter") > 0 else t["downtrend"])
            return " | ".join(msgs) if msgs else t["no_pattern"]

        # ── مدرسة Harmonic: نتايج الكاشف + ترند عام كخلفية ──
        if school == "harmonic":
            hi = harmonic_info
            if hi and hi.get("found"):
                type_key = f"pattern_{hi['type']}"
                if type_key in t:
                    msgs.append(t[type_key])
                if hi["direction"] > 0:
                    msgs.append(t["harmonic_boost_bull"])
                elif hi["direction"] < 0:
                    msgs.append(t["harmonic_boost_bear"])
                if hi["in_prz"]:
                    msgs.append(t["harmonic_in_prz"])
                elif hi["dist_to_prz"] < 1.5:
                    msgs.append(t["harmonic_near_prz"])
            else:
                msgs.append(t["harmonic_none"])
            # ترند عام (لو أعمدة EMA موجودة في فيتشورز الكلاسيك)
            if "ema_50" in df.columns and "ema_200" in df.columns:
                e50  = float(df["ema_50"].iloc[-1])
                e200 = float(df["ema_200"].iloc[-1])
                msgs.append(t["uptrend"] if e50 > e200 else t["downtrend"])
            return " | ".join(msgs) if msgs else t["no_pattern"]

        if school in ("ict", "smc"):
            ms = float(df["market_structure_trend"].iloc[-1]) if "market_structure_trend" in df.columns else 0
            if ms > 0:   msgs.append(t["structure_bullish"])
            elif ms < 0: msgs.append(t["structure_bearish"])
            if "bos_up"   in df.columns and float(df["bos_up"].iloc[-1])   > 0: msgs.append(t["bos_up"])
            if "bos_down" in df.columns and float(df["bos_down"].iloc[-1]) > 0: msgs.append(t["bos_down"])
            if "choch_bullish" in df.columns and float(df["choch_bullish"].iloc[-1]) > 0:
                msgs.append(t["structure_bullish"])
            if "choch_bearish" in df.columns and float(df["choch_bearish"].iloc[-1]) > 0:
                msgs.append(t["structure_bearish"])
            tf_val = float(df["trend_filter"].iloc[-1]) if "trend_filter" in df.columns else 0
            msgs.append(t["uptrend"] if tf_val > 0 else t["downtrend"])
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
                "rectangle_pattern":  t["pattern_rectangle"],
            }
            for col, label in pmap.items():
                if col in df.columns and float(df[col].iloc[-1]) > 0:
                    msgs.append(label)
        else:
            ms = float(df["market_structure"].iloc[-1]) if "market_structure" in df.columns else 0
            if ms > 0:   msgs.append(t["structure_bullish"])
            elif ms < 0: msgs.append(t["structure_bearish"])
            if "bos_up"   in df.columns and float(df["bos_up"].iloc[-1])   > 0: msgs.append(t["bos_up"])
            if "bos_down" in df.columns and float(df["bos_down"].iloc[-1]) > 0: msgs.append(t["bos_down"])
            tf_val = float(df["trend_filter"].iloc[-1]) if "trend_filter" in df.columns else 0
            msgs.append(t["uptrend"] if tf_val > 0 else t["downtrend"])
        return " | ".join(msgs) if msgs else t["no_pattern"]

    def consensus(self, results: dict, lang: str) -> dict:
        t      = get_t(lang)
        codes  = [r.get("signal_code", "HOLD") for r in results.values() if "signal_code" in r]
        if not codes:
            return {"direction": "HOLD", "signal": t["hold"], "confidence": "0%"}

        buy_c  = codes.count("BUY")
        sell_c = codes.count("SELL")
        hold_c = codes.count("HOLD")
        total  = len(codes)

        if   buy_c  > total * 0.6: direction, sig = "BUY",  t["buy"]
        elif sell_c > total * 0.6: direction, sig = "SELL", t["sell"]
        else:                       direction, sig = "HOLD", t["hold"]

        probs = [float(r.get("confidence", 0)) for r in results.values() if isinstance(r.get("confidence"), (int, float))]
        avg_c = round(sum(probs) / len(probs) * 100, 1) if probs else 0

        return {
            "direction":     direction,
            "signal":        sig,
            "confidence":    f"{avg_c}%",
            "buy_count":     buy_c,
            "sell_count":    sell_c,
            "hold_count":    hold_c,
            "total_frames":  total,
            "agreement_pct": f"{round(max(buy_c, sell_c, hold_c) / max(total, 1) * 100, 1)}%",
        }


# ══════════════════════════════════════════════════════════════
# ⑨  FASTAPI APP
# ══════════════════════════════════════════════════════════════
startup_error = None
_mm      = None
_fetcher = None
_engine  = None

app = FastAPI(
    title="Silver (XAG/USD) Trading Signal API",
    description="توصيات الفضة — Classic Patterns + Technical & Digital | AR · EN · FR · DE · TR",
    version="1.0.0",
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
        _mm      = ModelsManager()
        _fetcher = SilverDataFetcher()
        _engine  = SignalEngine(_mm, _fetcher)
        logger.info("✅ Silver API startup completed")
    except Exception as e:
        startup_error = str(e)
        logger.error(f"❌ Startup failed: {startup_error}")


# ══════════════════════════════════════════════════════════════
# SCHEMAS
# ══════════════════════════════════════════════════════════════
VALID_SCHOOLS    = ["classic", "technical", "ict", "smc", "harmonic", "volume_profile"]
VALID_TIMEFRAMES = ["5min", "15min", "45min", "1h", "2h", "4h", "1d", "1W"]

TF_ALIAS = {
    "5m": "5min", "15m": "15min", "45m": "45min",
    "1h": "1h",   "2h": "2h",    "4h": "4h",
    "1d": "1d",   "1w": "1W",    "1week": "1W",
}


class SignalRequest(BaseModel):
    school:          str           = "classic"
    timeframe:       str           = "1h"
    lang:            str           = "en"
    market_group:    Optional[str] = "METALS"
    currency_symbol: Optional[str] = "XAG/USD"
    strict_htf:      bool          = False
    # strict_htf (ict_silver / smc_silver فقط): يحوّل الإشارة إلى HOLD لو
    # مش متوافقة مع اتجاه الفريم الأعلى (نفس قاعدة top-down bias في ICT).
    # بيقلل عدد الإشارات، والهدف رفع جودة اللي بيطلع فعلاً — مش ضمان ربح.


class MultiSignalRequest(BaseModel):
    school:          str           = "classic"
    timeframes:      list          = ["1h", "4h", "1d"]
    lang:            str           = "en"
    market_group:    Optional[str] = "METALS"
    currency_symbol: Optional[str] = "XAG/USD"
    strict_htf:      bool          = False


def _validate(school: str, timeframe: str, lang: str):
    if school    not in VALID_SCHOOLS:    raise HTTPException(400, f"school must be: {VALID_SCHOOLS}")
    if timeframe not in VALID_TIMEFRAMES: raise HTTPException(400, f"timeframe must be: {VALID_TIMEFRAMES}")
    if lang      not in VALID_LANGS:      raise HTTPException(400, f"lang must be: {VALID_LANGS}")


# ══════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════

@app.get("/", tags=["Status"])
def root():
    return {
        "status": "running 🟢",
        "api":    "Silver (XAG/USD) Trading Signal API v1.0",
        "symbol": "XAG/USD",
    }


@app.get("/health", tags=["Status"])
def health():
    return {
        "status":        "healthy" if startup_error is None else "degraded",
        "startup_error": startup_error,
        "models":        _mm.info() if _mm else None,
        "classic_dir":   CLASSIC_DIR,
        "technical_dir": TECHNICAL_DIR,
        "ict_dir":       ICT_DIR,
        "smc_dir":       SMC_DIR,
        "vp_dir":        VP_DIR,
    }


@app.get("/models", tags=["Status"])
def list_models():
    return _mm.info() if _mm else {"error": "Models not loaded"}


@app.get("/languages", tags=["Status"])
def languages():
    return {
        "supported": VALID_LANGS,
        "labels": {
            "ar": "العربية", "en": "English",
            "fr": "Français", "de": "Deutsch", "tr": "Türkçe",
        }
    }


@app.post("/signal", tags=["Signals"], summary="توصية فريم واحد | Single Timeframe Signal")
async def get_signal(req: SignalRequest):
    try:
        if _engine is None:
            raise HTTPException(500, f"Engine not initialized: {startup_error}")

        tf = TF_ALIAS.get(req.timeframe, req.timeframe)
        _validate(req.school, tf, req.lang)

        result = await _engine.generate(
            school     = req.school,
            timeframe  = tf,
            lang       = req.lang,
            symbol     = req.currency_symbol or "XAG/USD",
            strict_htf = req.strict_htf,
        )
        return result

    except HTTPException as he:
        raise he
    except FileNotFoundError as fe:
        raise HTTPException(404, str(fe))
    except Exception as e:
        logger.error(f"Error in /signal: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.post("/signal/multi", tags=["Signals"], summary="توصية متعددة الفريمات | Multi-Timeframe Signal")
async def get_multi_signal(req: MultiSignalRequest):
    try:
        if _engine is None:
            raise HTTPException(500, f"Engine not initialized: {startup_error}")

        t = get_t(req.lang)
        results = {}

        for tf_raw in req.timeframes:
            tf = TF_ALIAS.get(tf_raw, tf_raw)
            if tf not in VALID_TIMEFRAMES:
                results[tf_raw] = {"signal_code": "ERROR", "signal": t["error"], "error": f"Invalid timeframe: {tf_raw}"}
                continue
            try:
                _validate(req.school, tf, req.lang)
                results[tf] = await _engine.generate(
                    school     = req.school,
                    timeframe  = tf,
                    lang       = req.lang,
                    symbol     = req.currency_symbol or "XAG/USD",
                    strict_htf = req.strict_htf,
                )
            except Exception as e:
                results[tf] = {"signal_code": "ERROR", "signal": t["error"], "error": str(e)}

        return {
            "consensus":       _engine.consensus(results, req.lang),
            "by_timeframe":    results,
            "school":          t.get(req.school, t["technical"]),
            "lang":            req.lang,
            "market_group":    req.market_group,
            "currency_symbol": req.currency_symbol,
        }

    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error in /signal/multi: {e}", exc_info=True)
        raise HTTPException(500, str(e))


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    uvicorn.run("silver_api:app", host="0.0.0.0", port=8001, reload=False)