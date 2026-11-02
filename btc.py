"""
╔══════════════════════════════════════════════════════════════════════════════╗
║      CRYPTO — Trading Signal API v3.0  (3 Symbols × 5 Schools)             ║
║  Symbols: BTC/USD · ETH/USD · SOL/USD                                      ║
║  Schools: Classic + Technical + ICT + SMC + Harmonic                       ║
║  Languages: Arabic | English | French | German | Turkish                   ║
╚══════════════════════════════════════════════════════════════════════════════╝

Extended from btc.py — preserves all BTC behavior, adds ETH + SOL.
Model cache key: {symbol}_{school}_{timeframe}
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
import sys
import logging
import warnings
import requests

import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from datetime import datetime, timedelta

from ensemble_predictor import EnsemblePredictor

warnings.filterwarnings("ignore")
np.random.seed(42)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

# TA-Lib is optional. When installed, ETH/SOL Classic engineers use it for
# ADX. When missing, the same methods fall back to their pandas-based
# ADX proxy (`if HAS_TALIB: ... else: ...`), so nothing breaks either way.
try:
    import talib as _talib
    HAS_TALIB = True
except ImportError:
    _talib = None
    HAS_TALIB = False

# ══════════════════════════════════════════════════════════════
# PICKLE / JOBLIB COMPATIBILITY PATCH
# Required for old classic *.pkl files serialized with
# EnsemblePredictor under __main__ or uvicorn.__main__
# ══════════════════════════════════════════════════════════════
main_mod = sys.modules.get("__main__")
if main_mod is not None and not hasattr(main_mod, "EnsemblePredictor"):
    setattr(main_mod, "EnsemblePredictor", EnsemblePredictor)

try:
    import uvicorn.__main__ as uvicorn_main
    if not hasattr(uvicorn_main, "EnsemblePredictor"):
        setattr(uvicorn_main, "EnsemblePredictor", EnsemblePredictor)
except Exception:
    pass

# ══════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("btc_api.log", encoding="utf-8"),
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
        "smc": "مدرسة SMC (Smart Money Concepts)",
        "harmonic": "مدرسة النماذج الهارمونية (Harmonic)",
        "ob_bullish": "أوردر بلوك شرائي 🟢",
        "ob_bearish": "أوردر بلوك بيعي 🔴",
        "fvg_bullish": "فجوة سعرية صاعدة (FVG) 📊",
        "fvg_bearish": "فجوة سعرية هابطة (FVG) 📊",
        "choch_bullish": "تغيير اتجاه صاعد (CHoCH) 🔄",
        "choch_bearish": "تغيير اتجاه هابط (CHoCH) 🔄",
        "liquidity_sweep_up": "اصطياد سيولة للأعلى 🎯",
        "liquidity_sweep_down": "اصطياد سيولة للأسفل 🎯",
        "premium_zone": "منطقة بريميوم (أعلى من التوازن)",
        "discount_zone": "منطقة ديسكاونت (أقل من التوازن)",
        "displacement_bull": "إزاحة صاعدة قوية 💪",
        "displacement_bear": "إزاحة هابطة قوية 💪",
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
        "bull_market": "سوق صاعد (السعر فوق EMA 200)",
        "bear_market": "سوق هابط (السعر تحت EMA 200)",
        "tf_label": "الفريم الزمني", "school_label": "المدرسة التحليلية",
        "current_price": "السعر الحالي", "rr": "نسبة المخاطرة/المكافأة",
        "analysis": "التحليل", "recommendation": "التوصية",
        "circuit_breaker": "تحذير: تجاوز 5 خسائر متتالية",
        "oos_warning": "تحذير: أداء OOS ضعيف",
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
    },
    "en": {
        "buy": "Buy 📈", "sell": "Sell 📉", "hold": "Wait ⏳",
        "sl": "Stop Loss", "tp": "Take Profit", "entry": "Entry Point",
        "error": "Error", "classic": "Classic School",
        "technical": "Technical & Digital School",
        "ict": "ICT School (Inner Circle Trader)",
        "smc": "SMC School (Smart Money Concepts)",
        "harmonic": "Harmonic Patterns School",
        "ob_bullish": "Bullish Order Block 🟢",
        "ob_bearish": "Bearish Order Block 🔴",
        "fvg_bullish": "Bullish Fair Value Gap (FVG) 📊",
        "fvg_bearish": "Bearish Fair Value Gap (FVG) 📊",
        "choch_bullish": "Bullish Change of Character (CHoCH) 🔄",
        "choch_bearish": "Bearish Change of Character (CHoCH) 🔄",
        "liquidity_sweep_up": "Liquidity Sweep Up 🎯",
        "liquidity_sweep_down": "Liquidity Sweep Down 🎯",
        "premium_zone": "Premium Zone (above equilibrium)",
        "discount_zone": "Discount Zone (below equilibrium)",
        "displacement_bull": "Bullish Displacement 💪",
        "displacement_bear": "Bearish Displacement 💪",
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
        "bull_market": "Bull Market (price above EMA 200)",
        "bear_market": "Bear Market (price below EMA 200)",
        "tf_label": "Timeframe", "school_label": "Analysis School",
        "current_price": "Current Price", "rr": "Risk/Reward Ratio",
        "analysis": "Analysis", "recommendation": "Recommendation",
        "circuit_breaker": "Warning: 5 consecutive losses exceeded",
        "oos_warning": "Warning: Weak OOS performance",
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
    },
    "fr": {
        "buy": "Acheter 📈", "sell": "Vendre 📉", "hold": "Attendre ⏳",
        "sl": "Stop Loss", "tp": "Objectif de profit", "entry": "Point d'entrée",
        "error": "Erreur", "classic": "École Classique",
        "technical": "École Technique & Numérique",
        "ict": "École ICT (Inner Circle Trader)",
        "smc": "École SMC (Smart Money Concepts)",
        "harmonic": "École des Patterns Harmoniques",
        "ob_bullish": "Order Block haussier 🟢",
        "ob_bearish": "Order Block baissier 🔴",
        "fvg_bullish": "Fair Value Gap haussier (FVG) 📊",
        "fvg_bearish": "Fair Value Gap baissier (FVG) 📊",
        "choch_bullish": "CHoCH haussier 🔄",
        "choch_bearish": "CHoCH baissier 🔄",
        "liquidity_sweep_up": "Balayage de liquidité haussier 🎯",
        "liquidity_sweep_down": "Balayage de liquidité baissier 🎯",
        "premium_zone": "Zone premium (au-dessus de l'équilibre)",
        "discount_zone": "Zone discount (en-dessous de l'équilibre)",
        "displacement_bull": "Déplacement haussier 💪",
        "displacement_bear": "Déplacement baissier 💪",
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
        "bull_market": "Marché haussier (prix au-dessus EMA 200)",
        "bear_market": "Marché baissier (prix en-dessous EMA 200)",
        "tf_label": "Unité de temps", "school_label": "École d'analyse",
        "current_price": "Prix actuel", "rr": "Ratio Risque/Récompense",
        "analysis": "Analyse", "recommendation": "Recommandation",
        "circuit_breaker": "Avertissement: 5 pertes consécutives dépassées",
        "oos_warning": "Avertissement: Performance OOS faible",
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
    },
    "de": {
        "buy": "Kaufen 📈", "sell": "Verkaufen 📉", "hold": "Warten ⏳",
        "sl": "Stop-Loss", "tp": "Gewinnziel", "entry": "Einstiegspunkt",
        "error": "Fehler", "classic": "Klassische Schule",
        "technical": "Technische & Digitale Schule",
        "ict": "ICT Schule (Inner Circle Trader)",
        "smc": "SMC Schule (Smart Money Concepts)",
        "harmonic": "Harmonische Muster-Schule",
        "ob_bullish": "Bullischer Order Block 🟢",
        "ob_bearish": "Bärischer Order Block 🔴",
        "fvg_bullish": "Bullische Fair Value Gap (FVG) 📊",
        "fvg_bearish": "Bärische Fair Value Gap (FVG) 📊",
        "choch_bullish": "Bullischer CHoCH 🔄",
        "choch_bearish": "Bärischer CHoCH 🔄",
        "liquidity_sweep_up": "Liquiditätsjagd nach oben 🎯",
        "liquidity_sweep_down": "Liquiditätsjagd nach unten 🎯",
        "premium_zone": "Premium-Zone (über Gleichgewicht)",
        "discount_zone": "Discount-Zone (unter Gleichgewicht)",
        "displacement_bull": "Bullische Verschiebung 💪",
        "displacement_bear": "Bärische Verschiebung 💪",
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
        "bull_market": "Bullenmarkt (Preis über EMA 200)",
        "bear_market": "Bärenmarkt (Preis unter EMA 200)",
        "tf_label": "Zeitrahmen", "school_label": "Analyseschule",
        "current_price": "Aktueller Preis", "rr": "Risiko/Gewinn-Verhältnis",
        "analysis": "Analyse", "recommendation": "Empfehlung",
        "circuit_breaker": "Warnung: 5 aufeinanderfolgende Verluste überschritten",
        "oos_warning": "Warnung: Schwache OOS-Leistung",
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
    },
    "tr": {
        "buy": "Al 📈", "sell": "Sat 📉", "hold": "Bekle ⏳",
        "sl": "Zarar Durdur", "tp": "Kâr Al", "entry": "Giriş Noktası",
        "error": "Hata", "classic": "Klasik Okul",
        "technical": "Teknik & Dijital Okul",
        "ict": "ICT Okulu (Inner Circle Trader)",
        "smc": "SMC Okulu (Smart Money Concepts)",
        "harmonic": "Harmonik Formasyonlar Okulu",
        "ob_bullish": "Yükseliş Order Block 🟢",
        "ob_bearish": "Düşüş Order Block 🔴",
        "fvg_bullish": "Yükseliş Fair Value Gap (FVG) 📊",
        "fvg_bearish": "Düşüş Fair Value Gap (FVG) 📊",
        "choch_bullish": "Yükseliş CHoCH 🔄",
        "choch_bearish": "Düşüş CHoCH 🔄",
        "liquidity_sweep_up": "Yukarı Likidite Avı 🎯",
        "liquidity_sweep_down": "Aşağı Likidite Avı 🎯",
        "premium_zone": "Premium Bölge (dengenin üstünde)",
        "discount_zone": "İndirim Bölgesi (dengenin altında)",
        "displacement_bull": "Yükseliş Yer Değiştirme 💪",
        "displacement_bear": "Düşüş Yer Değiştirme 💪",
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
        "bull_market": "Boğa Piyasası (fiyat EMA 200 üzerinde)",
        "bear_market": "Ayı Piyasası (fiyat EMA 200 altında)",
        "tf_label": "Zaman Dilimi", "school_label": "Analiz Okulu",
        "current_price": "Güncel Fiyat", "rr": "Risk/Ödül Oranı",
        "analysis": "Analiz", "recommendation": "Öneri",
        "circuit_breaker": "Uyarı: 5 ardışık kayıp aşıldı",
        "oos_warning": "Uyarı: Zayıf OOS performansı",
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
    },
}

VALID_LANGS = list(TRANSLATIONS.keys())

def get_t(lang: str) -> dict:
    return TRANSLATIONS.get(lang, TRANSLATIONS["ar"])


# ══════════════════════════════════════════════════════════════
# ②  CONSTANTS & PATHS
# ══════════════════════════════════════════════════════════════
# ── Supported symbols ────────────────────────────────────────
# Each maps display symbol → SYMBOL_SAFE used in pkl filenames.
SYMBOLS = {
    "BTC/USD": "BTCUSD",
    "ETH/USD": "ETHUSD",
    "SOL/USD": "SOLUSD",
}
DEFAULT_SYMBOL = "BTC/USD"

# Accept a few user-friendly aliases from the mobile client.
SYMBOL_ALIAS = {
    "BTC": "BTC/USD", "BTCUSD": "BTC/USD", "BTC/USD": "BTC/USD", "BTCUSDT": "BTC/USD",
    "ETH": "ETH/USD", "ETHUSD": "ETH/USD", "ETH/USD": "ETH/USD", "ETHUSDT": "ETH/USD",
    "SOL": "SOL/USD", "SOLUSD": "SOL/USD", "SOL/USD": "SOL/USD", "SOLUSDT": "SOL/USD",
}

def normalize_symbol(sym: str) -> str:
    if not sym:
        return DEFAULT_SYMBOL
    key = str(sym).strip().upper().replace(" ", "")
    return SYMBOL_ALIAS.get(key, SYMBOL_ALIAS.get(str(sym).strip(), DEFAULT_SYMBOL))

# ── مسارات الموديلات ─────────────────────────────────────────
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# BTC keeps its original FLAT layout: models/<btc_patterns|BTCtechnical|ict_btc|smc_btc>
# ETH/SOL use a NESTED layout: models/<school>/<symbol_folder>
#   (matches the paths the user provided)
_LOCAL_ROOT  = r"C:\Users\Hp\Documents\Trading\BTCUSD\models"
_SERVER_ROOT = os.path.join(_BASE_DIR, "models")


def _pick_dir(local_path: str, server_path: str) -> str:
    """Prefer the local Windows path when it exists (dev), else server (prod)."""
    return local_path if os.path.exists(local_path) else server_path


# For each symbol + school, resolve the directory (local first, else server).
# Folder names come directly from the user's environment.
_SYMBOL_SCHOOL_FOLDERS = {
    "BTC/USD": {
        # BTC — nested layout preferred (matches ETH/SOL structure),
        # falls back to the flat legacy layout if the nested path is absent.
        # Fallback logic lives in _resolve_school_dir below.
        "classic":   ("btc_patterns",   "classic"),
        "technical": ("BTCtechnical",   "technical"),
        "ict":       ("ict_btc",        "ict"),
        "smc":       ("smc_btc",        "smc"),
    },
    "ETH/USD": {
        # ETH = nested layout: models/<subdir>/<folder>
        "classic":   ("eth_classic",    "classic"),
        "technical": ("ETHtechnical",   "technical"),
        "ict":       ("ict_eth",        "ict"),
        "smc":       ("smc_eth",        "smc"),
    },
    "SOL/USD": {
        "classic":   ("sol_patterns",   "classic"),
        "technical": ("SOL_technical",  "technical"),
        "ict":       ("ict_sol",        "ict"),
        "smc":       ("smc_sol",        "smc"),
    },
}


def _resolve_school_dir(symbol: str, school: str) -> str:
    """Resolve the directory for (symbol, school).

    Tries in this order and returns the first that exists on disk:
      1. Local Windows nested   (dev)
      2. Server nested          (prod)
      3. Local Windows flat     (legacy dev)
      4. Server flat            (legacy prod)

    Returns the preferred server nested path if none exist yet (so the
    loader logs a clean "Not found" instead of a stale directory).
    """
    folder, subdir = _SYMBOL_SCHOOL_FOLDERS[symbol][school]

    candidates = []
    if subdir:
        candidates.append(os.path.join(_LOCAL_ROOT,  subdir, folder))  # nested local
        candidates.append(os.path.join(_SERVER_ROOT, subdir, folder))  # nested server
    # Always try flat too — supports legacy BTC layout even after we changed the default
    candidates.append(os.path.join(_LOCAL_ROOT,  folder))              # flat local
    candidates.append(os.path.join(_SERVER_ROOT, folder))              # flat server

    for path in candidates:
        if os.path.exists(path):
            return path
    # Nothing exists — return the preferred (first) candidate so error messages
    # point at where the folder is *expected* to be, not at a random fallback.
    return candidates[0]


# Resolve every (symbol, school) dir once at import time.
SYMBOL_DIRS = {
    sym: {school: _resolve_school_dir(sym, school) for school in _SYMBOL_SCHOOL_FOLDERS[sym]}
    for sym in SYMBOLS
}

TIMEFRAMES = ["5min", "15min", "45min", "1h", "2h", "4h", "1d", "1W"]


def _classic_file(safe: str, symbol: str) -> dict:
    # ⚠️ Classic naming differs: BTC uses v7, ETH/SOL use v71
    ver = "v7" if symbol == "BTC/USD" else "v71"
    return {tf: f"{safe}_{tf}_patterns_{ver}.pkl" for tf in TIMEFRAMES}


def _technical_file(safe: str) -> dict:
    return {tf: f"{safe}_{tf}.pkl" for tf in TIMEFRAMES}


def _ict_file(safe: str) -> dict:
    return {tf: f"{safe}_{tf}_ict.pkl" for tf in TIMEFRAMES}


def _smc_file(safe: str) -> dict:
    return {tf: f"{safe}_{tf}_smc.pkl" for tf in TIMEFRAMES}


# Per-symbol file maps: SYMBOL_FILE_MAPS[symbol][school] → {tf: filename}
SYMBOL_FILE_MAPS = {}
for _sym, _safe in SYMBOLS.items():
    SYMBOL_FILE_MAPS[_sym] = {
        "classic":   _classic_file(_safe, _sym),
        "technical": _technical_file(_safe),
        "ict":       _ict_file(_safe),
        "smc":       _smc_file(_safe),
    }

# Back-compat aliases so existing references still resolve (BTC defaults).
CLASSIC_DIR   = SYMBOL_DIRS["BTC/USD"]["classic"]
TECHNICAL_DIR = SYMBOL_DIRS["BTC/USD"]["technical"]
ICT_BTC_DIR   = SYMBOL_DIRS["BTC/USD"]["ict"]
SMC_BTC_DIR   = SYMBOL_DIRS["BTC/USD"]["smc"]

CLASSIC_FILE_MAP   = SYMBOL_FILE_MAPS["BTC/USD"]["classic"]
TECHNICAL_FILE_MAP = SYMBOL_FILE_MAPS["BTC/USD"]["technical"]
ICT_BTC_FILE_MAP   = SYMBOL_FILE_MAPS["BTC/USD"]["ict"]
SMC_BTC_FILE_MAP   = SYMBOL_FILE_MAPS["BTC/USD"]["smc"]

# Kept for any legacy reference
SYMBOL      = DEFAULT_SYMBOL
SYMBOL_SAFE = SYMBOLS[DEFAULT_SYMBOL]

# ── BTC-specific constants from train_patterns_btc.py v7 ─────
SPREAD_BPS   = 7
TAKER_FEE    = 0.0007
ATR_SL_MULT  = 1.8
ATR_TP_MULT  = 2.8

BTC_TP1_RATIO = 0.00001
BTC_TP2_RATIO = 0.000011
BTC_TP3_RATIO = 0.000012
BTC_TP4_RATIO = 0.000013
BTC_SL_RATIO  = 0.0000090

FIB_TOL = 0.07

# ── Timeframe config (merged from both training files) ────────
TIMEFRAME_CONFIG = {
    "5min": {
        "interval": "5min", "years": 4,
        "buy_threshold": 0.52, "sell_threshold": 0.48,
        "resample_rule": "5min", "minutes_per_candle": 5,
        "min_candles": 600, "horizon": 12,
        "pattern_window": 30, "min_return": 0.0015,
        "htf_resample": "1h", "zigzag_pct": 0.007,
        "pattern_max_age": 20, "confirmation_bars": 2,
        "min_pattern_quality": 0.08,
        "confidence_threshold": 0.52,
        "atr_sl_mult": ATR_SL_MULT, "atr_tp_mult": ATR_TP_MULT,
        "atr_target_mult": 1.2, "min_pattern_score": 0.15,
        "time_filter_hours": None,
        # Technical v3 params
        "tech_buy_threshold": 0.58, "tech_sell_threshold": 0.42,
        "atr_mult_sl": 2.6, "atr_mult_tp1": 1.4,
        "atr_mult_tp2": 2.4, "atr_mult_tp3": 3.4, "atr_mult_tp4": 4.8,
    },
    "15min": {
        "interval": "15min", "years": 5,
        "buy_threshold": 0.52, "sell_threshold": 0.48,
        "resample_rule": "15min", "minutes_per_candle": 15,
        "min_candles": 450, "horizon": 8,
        "pattern_window": 20, "min_return": 0.0025,
        "htf_resample": "4h", "zigzag_pct": 0.009,
        "pattern_max_age": 18, "confirmation_bars": 2,
        "min_pattern_quality": 0.08,
        "confidence_threshold": 0.52,
        "atr_sl_mult": ATR_SL_MULT, "atr_tp_mult": ATR_TP_MULT,
        "atr_target_mult": 1.3, "min_pattern_score": 0.20,
        "time_filter_hours": None,
        "tech_buy_threshold": 0.56, "tech_sell_threshold": 0.44,
        "atr_mult_sl": 2.7, "atr_mult_tp1": 1.7,
        "atr_mult_tp2": 2.8, "atr_mult_tp3": 4.0, "atr_mult_tp4": 5.8,
    },
    "45min": {
        "interval": "45min", "years": 5,
        "buy_threshold": 0.52, "sell_threshold": 0.48,
        "resample_rule": "45min", "minutes_per_candle": 45,
        "min_candles": 250, "horizon": 6,
        "pattern_window": 15, "min_return": 0.0035,
        "htf_resample": "4h", "zigzag_pct": 0.010,
        "pattern_max_age": 15, "confirmation_bars": 2,
        "min_pattern_quality": 0.08,
        "confidence_threshold": 0.51,
        "atr_sl_mult": ATR_SL_MULT, "atr_tp_mult": ATR_TP_MULT,
        "atr_target_mult": 1.4, "min_pattern_score": 0.20,
        "time_filter_hours": [7, 21],
        "tech_buy_threshold": 0.57, "tech_sell_threshold": 0.43,
        "atr_mult_sl": 3.0, "atr_mult_tp1": 2.0,
        "atr_mult_tp2": 3.2, "atr_mult_tp3": 4.5, "atr_mult_tp4": 6.5,
    },
    "1h": {
        "interval": "1h", "years": 6,
        "buy_threshold": 0.52, "sell_threshold": 0.48,
        "resample_rule": "1h", "minutes_per_candle": 60,
        "min_candles": 350, "horizon": 5,
        "pattern_window": 15, "min_return": 0.0045,
        "htf_resample": "4h", "zigzag_pct": 0.011,
        "pattern_max_age": 15, "confirmation_bars": 3,
        "min_pattern_quality": 0.10,
        "confidence_threshold": 0.52,
        "atr_sl_mult": ATR_SL_MULT, "atr_tp_mult": ATR_TP_MULT,
        "atr_target_mult": 1.5, "min_pattern_score": 0.25,
        "time_filter_hours": [7, 21],
        "tech_buy_threshold": 0.57, "tech_sell_threshold": 0.43,
        "atr_mult_sl": 3.2, "atr_mult_tp1": 2.0,
        "atr_mult_tp2": 3.5, "atr_mult_tp3": 5.0, "atr_mult_tp4": 7.0,
    },
    "2h": {
        "interval": "2h", "years": 6,
        "buy_threshold": 0.55, "sell_threshold": 0.45,
        "resample_rule": "2h", "minutes_per_candle": 120,
        "min_candles": 180, "horizon": 4,
        "pattern_window": 12, "min_return": 0.005,
        "htf_resample": "1d", "zigzag_pct": 0.013,
        "pattern_max_age": 12, "confirmation_bars": 3,
        "min_pattern_quality": 0.12,
        "confidence_threshold": 0.55,
        "atr_sl_mult": ATR_SL_MULT, "atr_tp_mult": ATR_TP_MULT,
        "atr_target_mult": 1.5, "min_pattern_score": 0.30,
        "time_filter_hours": [6, 20],
        "tech_buy_threshold": 0.56, "tech_sell_threshold": 0.44,
        "atr_mult_sl": 3.5, "atr_mult_tp1": 2.2,
        "atr_mult_tp2": 3.8, "atr_mult_tp3": 5.5, "atr_mult_tp4": 8.0,
    },
    "4h": {
        "interval": "4h", "years": 7,
        "buy_threshold": 0.52, "sell_threshold": 0.48,
        "resample_rule": "4h", "minutes_per_candle": 240,
        "min_candles": 120, "horizon": 3,
        "pattern_window": 12, "min_return": 0.007,
        "htf_resample": "1d", "zigzag_pct": 0.016,
        "pattern_max_age": 12, "confirmation_bars": 3,
        "min_pattern_quality": 0.10,
        "confidence_threshold": 0.52,
        "atr_sl_mult": ATR_SL_MULT, "atr_tp_mult": ATR_TP_MULT,
        "atr_target_mult": 1.6, "min_pattern_score": 0.25,
        "time_filter_hours": None,
        "tech_buy_threshold": 0.56, "tech_sell_threshold": 0.44,
        "atr_mult_sl": 3.5, "atr_mult_tp1": 2.5,
        "atr_mult_tp2": 4.0, "atr_mult_tp3": 6.0, "atr_mult_tp4": 9.0,
    },
    "1d": {
        "interval": "1d", "years": 12,
        "buy_threshold": 0.50, "sell_threshold": 0.50,
        "resample_rule": "1D", "minutes_per_candle": 1440,
        "min_candles": 80, "horizon": 3,
        "pattern_window": 10, "min_return": 0.009,
        "htf_resample": "W-MON", "zigzag_pct": 0.012,
        "pattern_max_age": 12, "confirmation_bars": 3,
        "min_pattern_quality": 0.05,
        "confidence_threshold": 0.50,
        "atr_sl_mult": ATR_SL_MULT, "atr_tp_mult": ATR_TP_MULT,
        "atr_target_mult": 1.0, "min_pattern_score": 0.10,
        "time_filter_hours": None, "use_htf_filter": False,
        "tech_buy_threshold": 0.50, "tech_sell_threshold": 0.45,
        "atr_mult_sl": 3.5, "atr_mult_tp1": 2.8,
        "atr_mult_tp2": 4.5, "atr_mult_tp3": 6.5, "atr_mult_tp4": 10.0,
    },
    "1W": {
        "interval": "1week", "years": 14,
        "buy_threshold": 0.50, "sell_threshold": 0.50,
        "resample_rule": "W-MON", "minutes_per_candle": 10080,
        "min_candles": 40, "horizon": 3,
        "pattern_window": 8, "min_return": 0.015,
        "htf_resample": None, "zigzag_pct": 0.012,
        "pattern_max_age": 10, "confirmation_bars": 2,
        "min_pattern_quality": 0.03,
        "confidence_threshold": 0.50,
        "atr_sl_mult": ATR_SL_MULT, "atr_tp_mult": ATR_TP_MULT,
        "atr_target_mult": 1.2, "min_pattern_score": 0.05,
        "time_filter_hours": None,
        "tech_buy_threshold": 0.48, "tech_sell_threshold": 0.47,
        "atr_mult_sl": 3.8, "atr_mult_tp1": 2.8,
        "atr_mult_tp2": 4.8, "atr_mult_tp3": 7.0, "atr_mult_tp4": 10.5,
    },
}

# ── ICT Timeframe Config ─────────────────────────────────────
ICT_TIMEFRAME_CONFIG = {
    "5min":  {"buy_threshold": 0.60, "sell_threshold": 0.34, "confidence_threshold": 0.70, "atr_sl_mult": 1.6, "atr_tp_mult": 2.6},
    "15min": {"buy_threshold": 0.60, "sell_threshold": 0.36, "confidence_threshold": 0.70, "atr_sl_mult": 1.7, "atr_tp_mult": 2.8},
    "45min": {"buy_threshold": 0.59, "sell_threshold": 0.38, "confidence_threshold": 0.69, "atr_sl_mult": 1.8, "atr_tp_mult": 3.0},
    "1h":    {"buy_threshold": 0.58, "sell_threshold": 0.37, "confidence_threshold": 0.69, "atr_sl_mult": 1.6, "atr_tp_mult": 2.6},
    "2h":    {"buy_threshold": 0.56, "sell_threshold": 0.41, "confidence_threshold": 0.68, "atr_sl_mult": 1.6, "atr_tp_mult": 2.2},
    "4h":    {"buy_threshold": 0.55, "sell_threshold": 0.43, "confidence_threshold": 0.69, "atr_sl_mult": 1.7, "atr_tp_mult": 2.3},
    "1d":    {"buy_threshold": 0.53, "sell_threshold": 0.44, "confidence_threshold": 0.62, "atr_sl_mult": 1.7, "atr_tp_mult": 2.3},
    "1W":    {"buy_threshold": 0.52, "sell_threshold": 0.46, "confidence_threshold": 0.58, "atr_sl_mult": 1.8, "atr_tp_mult": 2.4},
}

# ── SMC Timeframe Config ─────────────────────────────────────
SMC_TIMEFRAME_CONFIG = {
    "5min":  {"buy_threshold": 0.60, "sell_threshold": 0.33, "confidence_threshold": 0.65, "atr_sl_mult": 1.6, "atr_tp_mult": 2.5},
    "15min": {"buy_threshold": 0.58, "sell_threshold": 0.32, "confidence_threshold": 0.65, "atr_sl_mult": 1.7, "atr_tp_mult": 2.7},
    "45min": {"buy_threshold": 0.56, "sell_threshold": 0.34, "confidence_threshold": 0.65, "atr_sl_mult": 1.8, "atr_tp_mult": 2.8},
    "1h":    {"buy_threshold": 0.53, "sell_threshold": 0.37, "confidence_threshold": 0.68, "atr_sl_mult": 1.6, "atr_tp_mult": 2.2},
    "2h":    {"buy_threshold": 0.52, "sell_threshold": 0.30, "confidence_threshold": 0.68, "atr_sl_mult": 1.6, "atr_tp_mult": 2.2},
    "4h":    {"buy_threshold": 0.54, "sell_threshold": 0.28, "confidence_threshold": 0.70, "atr_sl_mult": 1.7, "atr_tp_mult": 2.3},
    "1d":    {"buy_threshold": 0.52, "sell_threshold": 0.40, "confidence_threshold": 0.62, "atr_sl_mult": 1.7, "atr_tp_mult": 2.3},
    "1W":    {"buy_threshold": 0.53, "sell_threshold": 0.44, "confidence_threshold": 0.58, "atr_sl_mult": 1.8, "atr_tp_mult": 2.4},
}

CANDLES_NEEDED = {
    "5min": 700, "15min": 550, "45min": 400,
    "1h":   400, "2h":   300, "4h":   250,
    "1d":   200, "1W":   150,
}

TF_TO_TWELVE = {
    "5min": "5min", "15min": "15min", "45min": "45min",
    "1h":   "1h",   "2h":    "2h",   "4h":    "4h",
    "1d":   "1day", "1W":    "1week",
}

TWELVE_DATA_API_KEY = (
    os.getenv("TWELVE_DATA_API") or "31b3550b76484fad8b725995dd895e11"
).strip().strip('"').strip("'")





# ══════════════════════════════════════════════════════════════
# ④  MODELS MANAGER
# ══════════════════════════════════════════════════════════════
class ModelsManager:
    """
    Loads Classic / Technical / ICT / SMC models for EVERY supported symbol.
    Cache key: f"{symbol_safe}_{school}_{timeframe}"  e.g. "SOLUSD_ict_1h".

    Classic pkl keys: ensemble, scaler, feature_columns, config, dynamic_weights
    Technical/ICT/SMC pkl keys: model, scaler, feature_columns, config
    """

    def __init__(self):
        self._cache: Dict[str, dict] = {}
        self._load_all()

    @staticmethod
    def _key(symbol: str, school: str, timeframe: str) -> str:
        return f"{SYMBOLS.get(symbol, symbol)}_{school}_{timeframe}"

    def _load_all(self):
        logger.info("🔄 Loading models — 3 symbols × 4 schools ...")
        for sym in SYMBOLS:
            dirs = SYMBOL_DIRS[sym]
            logger.info(f"  [{sym}] classic:{dirs['classic']}")
            logger.info(f"  [{sym}] technical:{dirs['technical']}")
            logger.info(f"  [{sym}] ict:{dirs['ict']}")
            logger.info(f"  [{sym}] smc:{dirs['smc']}")
            for tf in TIMEFRAMES:
                for school in ("classic", "technical", "ict", "smc"):
                    self._load_one(sym, school, tf)

        # ── Harmonic: alias classic entries under the "harmonic" school key ──
        # مدرسة الهارمونيك مفيهاش ملفات .pkl مستقلة — بتستخدم نفس موديل
        # الكلاسيك لكل رمز، ومجرد بتحطّ فوقه فلتر أنماط هارمونيك.
        # عشان mm.get("harmonic", tf, symbol) يشتغل من غير تعديل في get(),
        # بننسخ مرجع لكل bundle كلاسيك محمّل تحت الكاش key بتاع الهارمونيك.
        # (نسخة مرجع — لو الكلاسيك اتحدّث في وقت التشغيل الهارمونيك بيتبع.)
        for sym in SYMBOLS:
            for tf in TIMEFRAMES:
                classic_key = self._key(sym, "classic", tf)
                if classic_key in self._cache:
                    harmonic_key = self._key(sym, "harmonic", tf)
                    self._cache[harmonic_key] = self._cache[classic_key]

        logger.info(f"✅ Loaded {len(self._cache)} models total (incl. harmonic aliases)")
        # Per-symbol summary — count real schools; harmonic ≡ classic
        for sym in SYMBOLS:
            n = sum(1 for tf in TIMEFRAMES for s in ("classic", "technical", "ict", "smc")
                    if self.is_loaded(sym, s, tf))
            h = sum(1 for tf in TIMEFRAMES if self.is_loaded(sym, "harmonic", tf))
            logger.info(f"   {sym}: {n}/32 real + {h} harmonic overlays")

    def _load_one(self, symbol: str, school: str, timeframe: str):
        key = self._key(symbol, school, timeframe)

        try:
            dir_path = SYMBOL_DIRS[symbol][school]
            file_map = SYMBOL_FILE_MAPS[symbol][school]
            path = os.path.join(dir_path, file_map[timeframe])

            if not os.path.exists(path):
                logger.warning(f"⚠️  Not found: {path}")
                return

            data = joblib.load(path)

            if not isinstance(data, dict):
                logger.error(f"❌ Invalid model file format in {path}. Expected dict.")
                return

            if school == "classic":
                ensemble = data["ensemble"]

                if isinstance(ensemble, dict):
                    ensemble = EnsemblePredictor(
                        models=ensemble.get("models", {}),
                        weights=ensemble.get("weights")
                    )

                cfg = data.get("config", TIMEFRAME_CONFIG.get(timeframe, {}))
                self._cache[key] = {
                    "model": ensemble,
                    "scaler": data["scaler"],
                    "feature_columns": data["feature_columns"],
                    "config": cfg,
                    "dynamic_weights": data.get("dynamic_weights", {}),
                    "direction_balance": data.get("direction_balance", {}),
                    "oos_result": data.get("oos_result", {}),
                }
            elif school in ("ict", "smc"):
                default_cfg_map = ICT_TIMEFRAME_CONFIG if school == "ict" else SMC_TIMEFRAME_CONFIG
                cfg = data.get("config", default_cfg_map.get(timeframe, {}))
                self._cache[key] = {
                    "model": data["model"],
                    "scaler": data["scaler"],
                    "feature_columns": data["feature_columns"],
                    "config": cfg,
                }
            else:
                # technical
                cfg = data.get("config", TIMEFRAME_CONFIG.get(timeframe, {}))
                self._cache[key] = {
                    "model": data["model"],
                    "scaler": data["scaler"],
                    "feature_columns": data["feature_columns"],
                    "config": cfg,
                }

            logger.info(f"  ✅ {key}  ({len(data['feature_columns'])} features)")

        except ModuleNotFoundError as e:
            logger.error(f"❌ Failed to load {key}: missing dependency: {e.name}")
        except Exception as e:
            logger.exception(f"❌ Failed to load {key}: {e}")

    def get(self, school: str, timeframe: str, symbol: str = DEFAULT_SYMBOL) -> dict:
        key = self._key(symbol, school, timeframe)
        if key not in self._cache:
            raise FileNotFoundError(f"Model '{key}' not loaded.")
        return self._cache[key]

    def is_loaded(self, symbol_or_school, school_or_tf=None, timeframe=None) -> bool:
        """
        Backward-compatible:
          • is_loaded(school, timeframe)          → assumes BTC (legacy calls)
          • is_loaded(symbol, school, timeframe)  → explicit symbol
        """
        if timeframe is None:
            # legacy 2-arg form: (school, timeframe) → BTC
            school, tf = symbol_or_school, school_or_tf
            key = self._key(DEFAULT_SYMBOL, school, tf)
        else:
            key = self._key(symbol_or_school, school_or_tf, timeframe)
        return key in self._cache

    def info(self, symbol: str = None) -> dict:
        """Per-symbol model inventory. If symbol=None, returns all symbols."""
        def _one(sym):
            out = {}
            for school in ("classic", "technical", "ict", "smc"):
                loaded = [tf for tf in TIMEFRAMES if self.is_loaded(sym, school, tf)]
                out[school] = {"loaded": loaded, "count": len(loaded)}
            # مدرسة Harmonic بتستخدم موديل الكلاسيك للرمز نفسه — بلا ملفات
            # منفصلة. متاحيتها = متاحية الكلاسيك بالظبط.
            classic_loaded = [tf for tf in TIMEFRAMES if self.is_loaded(sym, "classic", tf)]
            out["harmonic"] = {
                "loaded": classic_loaded,
                "count":  len(classic_loaded),
                "note":   f"uses {sym} classic model + harmonic patterns filter overlay",
            }
            # total: real schools only (harmonic bundles are aliases, not new loads)
            out["total"] = sum(v["count"] for k, v in out.items()
                               if k != "harmonic" and isinstance(v, dict))
            return out

        if symbol:
            return _one(symbol)

        result = {sym: _one(sym) for sym in SYMBOLS}
        result["total"] = len(self._cache)
        return result

# ══════════════════════════════════════════════════════════════
# ⑤  DATA FETCHER
# ══════════════════════════════════════════════════════════════
class CryptoDataFetcher:
    BASE_URL = "https://api.twelvedata.com/time_series"

    def fetch(self, timeframe: str, symbol: str = DEFAULT_SYMBOL) -> pd.DataFrame:
        interval   = TF_TO_TWELVE.get(timeframe)
        outputsize = CANDLES_NEEDED.get(timeframe, 400)
        if not interval:
            raise ValueError(f"Unknown timeframe: {timeframe}")

        logger.info(f"📡 Fetching {outputsize} candles | {symbol} | {timeframe}")
        params = {
            "symbol":     symbol,
            "interval":   interval,
            "outputsize": outputsize,
            "apikey":     TWELVE_DATA_API_KEY,
            "format":     "JSON",
            "order":      "ASC",
        }
        try:
            resp = requests.get(self.BASE_URL, params=params, timeout=20)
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

            logger.info(f"✅ {len(df)} candles | last: {df['datetime'].iloc[-1]}")
            return df

        except requests.exceptions.Timeout:
            raise RuntimeError("TwelveData: Timeout")
        except requests.exceptions.ConnectionError:
            raise RuntimeError("TwelveData: Connection error")
        except Exception as e:
            raise RuntimeError(f"Data fetch error: {e}")


# Back-compat alias
BTCDataFetcher = CryptoDataFetcher


# ══════════════════════════════════════════════════════════════
# ⑥  ZIGZAG HELPER (non-repainting, same as training code)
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
# ⑦  CLASSIC FEATURE ENGINEER
#     Mirrors PatternFeatureEngineer from train_patterns_btc.py v7
# ══════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────
#  Harmonic Pattern Detector  (Harmonic Patterns School — Crypto)
# ─────────────────────────────────────────────────────────────
#
#  المهمة: كاشف حقيقي لأنماط الهارمونيك (Gartley/Butterfly/Bat/Crab)
#  مبني على نسب فيبوناتشي بين 5 نقاط سوينج XABCD.
#
#  ● مش feature engineer كامل — بيرجع نتيجة واحدة بس (آخر نمط ظاهر)
#    مش عمود لكل شمعة. مدرسة Harmonic بتستخدم موديل الكلاسيك للرمز
#    (BTC/ETH/SOL) وبتفلتر ناتجه بناءً على النتيجة دي.
#
#  ● ضبط الباراميترز للكريبتو أعلى من المعادن لأن السوق أشد تقلباً
#    وشغّال 24/7 (مفيش gaps تفصل الأنماط):
#      tolerance=0.18       (فضة 0.15، دهب 0.12)  — pump/dump يعوّج فيبو
#      swing_lookback=5     (فضة 4، دهب 3)         — يفلتر wicks & flash moves
#      prz_atr_mult=2.5     (فضة 2.0، دهب 1.5)     — PRZ أوسع بسبب ATR% أكبر
#      atr_fallback_pct=0.02 (فضة 0.01، دهب 0.005) — daily range 3-5% عادي
#
#  ● نافذة أكبر (window=150) و max_bars_since=25 لأن الكريبتو بيرسم
#    أنماط بشمعات أكتر (بيتحرك 24/7) وPRZ بتفضل صحيحة فترة أطول قبل
#    ما "تنفد" لأن المستويات النفسية بتفضل مهمة لأسابيع.
#
#  ● كاشف واحد بيخدم الرموز التلاتة — PRZ width بيتحسب من ATR
#    الفعلي لكل رمز، فـBTC (تقلب أقل) وSOL (تقلب أعلى) بياخدو
#    PRZ حجمها مناسب أوتوماتيكياً من غير config لكل رمز.
#
#  ● مفيش تدريب على النتيجة دي — بس فلترة منطقية فوق موديل الكلاسيك.
# ─────────────────────────────────────────────────────────────
class HarmonicPatternDetector:

    # نسب فيبوناتشي المعيارية لكل نمط.
    # القيم المفردة = نسبة محكمة (نتساهل بـ tolerance)، والـ tuple = نطاق مقبول.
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
        tolerance: float = 0.18,
        swing_lookback: int = 5,
        prz_atr_mult: float = 2.5,
        atr_fallback_pct: float = 0.02,
    ):
        # القيم الافتراضية هنا معايرة للكريبتو — أعلى من الفضة والدهب
        # عشان التقلب الشديد وضجيج شموع السوق 24/7.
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
        window: int = 150,
        max_bars_since: int = 25,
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
        # تقدير ATR بسيط من آخر 14 شمعة range (لو مش موجود عمود ATR في df الخام)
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
            # كنسبة من XA، يعني |A-D| مش |X-D|. ده اللي بيحدد نوع النمط
            # (Gartley 0.786 vs Bat 0.886 vs Crab 1.618).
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


class ClassicFeatureEngineer:

    def build(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        df = df.copy().reset_index(drop=True)
        df = self._base_features(df)
        df = self._htf_trend(df, config.get("htf_resample"))
        df = self._regime_features(df)
        df = self._order_flow(df)

        zp = config.get("zigzag_pct",       0.01)
        cb = config.get("confirmation_bars", 3)
        w  = config.get("pattern_window",    20)
        ma = config.get("pattern_max_age",   20)

        df = self._detect_classic_patterns(df, window=w, zigzag_pct=zp,
                                            max_age=ma, confirmation_bars=cb)
        df = self._detect_harmonic_patterns(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self._detect_elliott_wave(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self._add_pattern_meta(df, max_age=ma)

        # Lag features — same as training
        lag_cols = ["rsi", "macd_hist", "mfi", "bb_pctb", "volatility",
                    "pattern_score", "direction_consensus", "stoch_rsi_k",
                    "cvd_norm", "obv_slope_norm", "rsi_divergence",
                    "adx", "trend_strength", "vol_ratio"]
        for col in lag_cols:
            if col in df.columns:
                df[f"{col}_lag1"] = df[col].shift(1)
                df[f"{col}_lag2"] = df[col].shift(2)

        # Shift to prevent lookahead (same as training shift=True)
        excl = {"datetime", "open", "high", "low", "close", "volume", "hour", "dow"}
        for col in [c for c in df.columns if c not in excl]:
            df[col] = df[col].shift(1)

        return df.ffill().fillna(0).replace([np.inf, -np.inf], 0)

    # ── Base Features ────────────────────────────────────────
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
        df["ema_21"]  = c.ewm(span=min(21, max(4, n // 5)), adjust=False).mean()
        df["ema_55"]  = c.ewm(span=min(55, max(6, n // 4)), adjust=False).mean()
        df["ema_21_55_cross"] = np.sign(df["ema_21"] - df["ema_55"])

        # BTC-specific: bull/bear market indicator (v7)
        df["bull_market"] = ((c > df["ema_200"]) & (df["ema_50"] > df["ema_200"])).astype(float)
        df["bear_market"] = ((c < df["ema_200"]) & (df["ema_50"] < df["ema_200"])).astype(float)

        tr = pd.concat([
            h - l,
            (h - c.shift(1)).abs(),
            (l - c.shift(1)).abs()
        ], axis=1).max(axis=1)
        df["atr"]     = tr.rolling(p14).mean()
        df["atr_pct"] = df["atr"] / (c + 1e-9)

        delta = c.diff()
        ag = delta.clip(lower=0).rolling(p14).mean()
        al = (-delta.clip(upper=0)).rolling(p14).mean().clip(lower=1e-9)
        df["rsi"] = 100 - (100 / (1 + ag / al))

        df["rsi_slope"]   = df["rsi"].diff(min(5, max(1, n // 20)))
        df["price_slope"] = c.pct_change(min(5, max(1, n // 20)))
        df["rsi_divergence"] = np.where(
            (df["rsi_slope"] > 0) & (df["price_slope"] < 0), 1.0,
            np.where((df["rsi_slope"] < 0) & (df["price_slope"] > 0), -1.0, 0.0)
        )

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

        # Keltner Channel + squeeze
        kc_mid  = c.ewm(span=p20, adjust=False).mean()
        kc_mult = 1.5
        df["kc_upper"]   = kc_mid + kc_mult * df["atr"]
        df["kc_lower"]   = kc_mid - kc_mult * df["atr"]
        df["kc_squeeze"] = (df["bb_upper"] < df["kc_upper"]).astype(float)

        # MFI
        typ_p  = (h + l + c) / 3
        raw_mf = typ_p * v
        mf_dir = np.where(typ_p > typ_p.shift(1), 1, -1)
        pos_mf = (raw_mf * (mf_dir > 0)).rolling(p14).sum()
        neg_mf = (raw_mf * (mf_dir < 0)).rolling(p14).sum()
        df["mfi"] = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-9)))

        # Stoch RSI
        rsi_min = df["rsi"].rolling(p14).min()
        rsi_max = df["rsi"].rolling(p14).max()
        df["stoch_rsi"]   = (df["rsi"] - rsi_min) / (rsi_max - rsi_min + 1e-9)
        df["stoch_rsi_k"] = df["stoch_rsi"].rolling(min(3, max(1, n // 20))).mean()
        df["stoch_rsi_d"] = df["stoch_rsi_k"].rolling(min(3, max(1, n // 20))).mean()

        # Volume
        vwap_window = min(48, max(5, n // 6))
        vol_ma_s    = v.rolling(p20).mean().shift(1).fillna(v.rolling(p20).mean())
        df["vol_ratio"] = v / (vol_ma_s + 1e-9)
        df["vol_surge"] = (df["vol_ratio"] > 2.5).astype(float)
        df["vol_ema"]   = v.ewm(span=p20, adjust=False).mean()
        df["vol_trend"] = np.sign(df["vol_ema"].diff(min(5, max(1, n // 20))))

        # VWAP — BTC uses 48-bar window
        tp_vwap    = (h + l + c) / 3
        df["vwap"] = (
            (tp_vwap * v).rolling(vwap_window, min_periods=1).sum()
            / (v.rolling(vwap_window, min_periods=1).sum() + 1e-9)
        )
        df["dist_vwap"] = (c - df["vwap"]) / (df["atr"] + 1e-9)

        # OBV
        obv = (np.sign(c.diff()) * v).fillna(0).cumsum()
        s5  = min(5, max(1, n // 15))
        df["obv_slope"]      = obv.diff(s5) / (obv.shift(s5).abs() + 1e-9)
        df["obv_slope_norm"] = df["obv_slope"] / (df["obv_slope"].rolling(p20).std() + 1e-9)

        # Returns & candle features
        df["returns"]    = c.pct_change()
        df["volatility"] = df["returns"].rolling(p20).std()
        df["body_pct"]   = (c - o).abs() / (h - l + 1e-9)
        df["upper_wick"] = (h - c.clip(upper=o)) / (h - l + 1e-9)
        df["lower_wick"] = (c.clip(lower=o) - l) / (h - l + 1e-9)
        df["body_size_ma"] = df["body_pct"].rolling(10).mean()
        df["wick_ratio"]   = (df["upper_wick"] + df["lower_wick"]) / (df["body_pct"] + 1e-9)

        # Time
        df["hour"]     = df["datetime"].dt.hour
        df["dow"]      = df["datetime"].dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

        df["is_us"]     = ((df["hour"] >= 13) & (df["hour"] <= 21)).astype(float)
        df["is_asia"]   = ((df["hour"] >= 0)  & (df["hour"] <= 8)).astype(float)
        df["is_europe"] = ((df["hour"] >= 7)  & (df["hour"] <= 15)).astype(float)
        df["is_overlap_us_eu"] = ((df["hour"] >= 13) & (df["hour"] <= 15)).astype(float)
        df["is_monday"]  = (df["dow"] == 0).astype(float)
        df["is_friday"]  = (df["dow"] == 4).astype(float)
        df["is_weekend"] = (df["dow"] >= 5).astype(float)

        # S/R
        sr_window = min(50, max(5, n // 4))
        res_s = h.shift(1).rolling(sr_window, min_periods=1).max()
        sup_s = l.shift(1).rolling(sr_window, min_periods=1).min()
        df["dist_to_resistance"] = (res_s - c) / (df["atr"] + 1e-9)
        df["dist_to_support"]    = (c - sup_s) / (df["atr"] + 1e-9)
        df["near_breakout"]      = (
            (df["dist_to_resistance"] < 1.5) | (df["dist_to_support"] < 1.5)
        ).astype(float)
        df["sr_position"] = (c - sup_s) / (res_s - sup_s + 1e-9)

        # BTC vol regime
        vol_rank = df["atr_pct"].rolling(min(100, max(10, n // 3)), min_periods=5).rank(pct=True)
        df["vol_regime_btc"] = np.select(
            [vol_rank < 0.33, vol_rank > 0.66], [0, 2], default=1
        )

        # BTC-specific momentum
        df["funding_proxy"] = df["vol_ratio"] * df["atr_pct"] * np.sign(df["returns"])
        df["momentum_7"]    = c.pct_change(min(7,  max(1, n // 15)))
        df["momentum_14"]   = c.pct_change(min(14, max(2, n // 12)))
        df["momentum_30"]   = c.pct_change(min(30, max(3, n // 10)))

        # Market structure bars
        df["higher_high"] = ((h > h.shift(1)) & (l > l.shift(1))).astype(float)
        df["lower_low"]   = ((h < h.shift(1)) & (l < l.shift(1))).astype(float)
        df["inside_bar"]  = ((h <= h.shift(1)) & (l >= l.shift(1))).astype(float)
        df["outside_bar"] = ((h > h.shift(1)) & (l < l.shift(1))).astype(float)
        df["hh_count"]    = df["higher_high"].rolling(5).sum()
        df["ll_count"]    = df["lower_low"].rolling(5).sum()

        # v7 market structure score
        df["market_structure_score"] = (
            (df["hh_count"] - df["ll_count"]) / 5.0
        ).clip(-1, 1)

        return df

    # ── HTF Trend ─────────────────────────────────────────────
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
            d_   = c_h.diff()
            g_   = d_.clip(lower=0).rolling(p14h).mean()
            ls_  = (-d_.clip(upper=0)).rolling(p14h).mean().clip(lower=1e-9)
            htf["htf_rsi"] = 100 - (100 / (1 + g_ / ls_))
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

    # ── Regime Features ───────────────────────────────────────
    def _regime_features(self, df):
        # BTC uses ATR-proxy ADX (same as training when talib not available)
        df["adx"] = (df["atr"] / (df["close"] + 1e-9) * 500).clip(0, 100)
        n = len(df)
        vol_win  = min(100, max(10, n // 3))
        atr_rank = df["atr"].rolling(vol_win, min_periods=5).rank(pct=True)
        df["volatility_regime"] = np.select(
            [atr_rank < 0.33, atr_rank > 0.66], [0, 2], default=1
        )
        df["trend_strength"]  = df["adx"] / 50.0
        df["market_regime"]   = (df["adx"] > 20).astype(float)

        # BTC halving cycle proxy (4-year)
        df["year_in_cycle"] = (df["datetime"].dt.year - 2012) % 4
        df["cycle_phase"]   = df["year_in_cycle"] / 4.0

        df["strong_trend"]   = (df["adx"] > 30).astype(float)
        df["ranging_market"] = (df["adx"] < 15).astype(float)
        return df

    # ── Order Flow ────────────────────────────────────────────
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
        buy_vol  = df["volume"] * ((df["close"] - df["low"])  / (df["high"] - df["low"] + 1e-9))
        sell_vol = df["volume"] * ((df["high"] - df["close"]) / (df["high"] - df["low"] + 1e-9))
        df["cvd_proxy"] = (buy_vol - sell_vol).rolling(cmf_win).sum()
        df["cvd_slope"] = df["cvd_proxy"].diff(min(5, max(1, n // 15)))
        df["cvd_norm"]  = df["cvd_proxy"] / (df["volume"].rolling(cmf_win).sum() + 1e-9)
        return df

    # ── Classic Patterns ──────────────────────────────────────
    def _detect_classic_patterns(self, df, window=20, zigzag_pct=0.01,
                                  max_age=20, confirmation_bars=3):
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
            "pattern_age", "pattern_volume_confirm",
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
            pct_thresh=zigzag_pct, confirmation_bars=confirmation_bars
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
            # BTC uses vol_ratio > 2.0 for confirmation (higher threshold)
            vc     = float(vl[i] / (vol_ma[i] + 1e-9) > 2.0)

            # H&S (BTC uses 1.008 threshold, more strict than silver)
            if len(pts) >= 5:
                t5 = types[-5:]; p5 = prices[-5:]
                if t5 == ["H", "L", "H", "L", "H"]:
                    sh_l, neck_l, head, neck_r, sh_r = p5
                    neck = (neck_l + neck_r) / 2
                    if head > sh_l * 1.008 and head > sh_r * 1.008:
                        s = min(1.0, (head - max(sh_l, sh_r)) / (a * 3)) * (1.4 if vc else 0.7)
                        df.at[i, "hs_pattern"]   = 1.0
                        df.at[i, "hs_direction"] = -1.0
                        df.at[i, "hs_strength"]  = min(1.0, s)
                        df.at[i, "hs_valid"]     = float(cl[i] < neck)
                elif t5 == ["L", "H", "L", "H", "L"]:
                    sh_l, neck_l, head, neck_r, sh_r = p5
                    neck = (neck_l + neck_r) / 2
                    if head < sh_l * 0.992 and head < sh_r * 0.992:
                        s = min(1.0, (min(sh_l, sh_r) - head) / (a * 3)) * (1.4 if vc else 0.7)
                        df.at[i, "hs_pattern"]   = 1.0
                        df.at[i, "hs_direction"] = 1.0
                        df.at[i, "hs_strength"]  = min(1.0, s)
                        df.at[i, "hs_valid"]     = float(cl[i] > neck)

            # Double
            if len(pts) >= 3:
                t3 = types[-3:]; p3 = prices[-3:]
                if t3 == ["H", "L", "H"]:
                    h1, valley, h2 = p3
                    if abs(h1 - h2) / a < 2.0:
                        s = (1.0 - abs(h1 - h2) / (a * 2.0 + 1e-9)) * (1.3 if vc else 0.7)
                        df.at[i, "double_pattern"]   = 1.0
                        df.at[i, "double_direction"] = -1.0
                        df.at[i, "double_strength"]  = min(1.0, s)
                        df.at[i, "double_valid"]     = float(cl[i] < valley)
                elif t3 == ["L", "H", "L"]:
                    l1, peak, l2 = p3
                    if abs(l1 - l2) / a < 2.0:
                        s = (1.0 - abs(l1 - l2) / (a * 2.0 + 1e-9)) * (1.3 if vc else 0.7)
                        df.at[i, "double_pattern"]   = 1.0
                        df.at[i, "double_direction"] = 1.0
                        df.at[i, "double_strength"]  = min(1.0, s)
                        df.at[i, "double_valid"]     = float(cl[i] > peak)

            # Triple
            if len(pts) >= 5:
                t5 = types[-5:]; p5 = prices[-5:]
                if t5 == ["H", "L", "H", "L", "H"]:
                    h1, v1, h2, v2, h3 = p5
                    if abs(h1 - h2) / a < 2.0 and abs(h2 - h3) / a < 2.0:
                        neck = min(v1, v2)
                        s = max(0.0, 1.0 - (abs(h1-h2)+abs(h2-h3)) / (a*4)) * (1.3 if vc else 0.7)
                        df.at[i, "triple_pattern"]   = 1.0
                        df.at[i, "triple_direction"] = -1.0
                        df.at[i, "triple_strength"]  = min(1.0, s)
                        df.at[i, "triple_valid"]     = float(cl[i] < neck)
                elif t5 == ["L", "H", "L", "H", "L"]:
                    l1, p1, l2, p2, l3 = p5
                    if abs(l1 - l2) / a < 2.0 and abs(l2 - l3) / a < 2.0:
                        neck = max(p1, p2)
                        s = max(0.0, 1.0 - (abs(l1-l2)+abs(l2-l3)) / (a*4)) * (1.3 if vc else 0.7)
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
                    df.at[i, "triangle_strength"]  = 0.7 * (1.2 if vc else 0.8)
                elif abs(h_sl) < 1e-6 and l_sl > 1e-6:
                    df.at[i, "triangle_pattern"]   = 1.0
                    df.at[i, "triangle_direction"] = 1.0
                    df.at[i, "triangle_strength"]  = 0.80 * (1.3 if vc else 0.7)
                elif h_sl < -1e-6 and abs(l_sl) < 1e-6:
                    df.at[i, "triangle_pattern"]   = 1.0
                    df.at[i, "triangle_direction"] = -1.0
                    df.at[i, "triangle_strength"]  = 0.80 * (1.3 if vc else 0.7)
                elif h_sl > 1e-6 and l_sl > 1e-6 and l_sl > h_sl:
                    df.at[i, "wedge_pattern"]   = 1.0
                    df.at[i, "wedge_direction"] = -1.0
                    df.at[i, "wedge_strength"]  = min(1.0, abs(l_sl-h_sl)/a*100*(1.3 if vc else 0.7))
                elif h_sl < -1e-6 and l_sl < -1e-6 and l_sl > h_sl:
                    df.at[i, "wedge_pattern"]   = 1.0
                    df.at[i, "wedge_direction"] = 1.0
                    df.at[i, "wedge_strength"]  = min(1.0, abs(h_sl-l_sl)/a*100*(1.3 if vc else 0.7))
                sd = abs(h_sl - l_sl) / a
                if (sd < 0.3 and df.at[i, "triangle_pattern"] == 0
                        and df.at[i, "wedge_pattern"] == 0):
                    df.at[i, "channel_pattern"]   = 1.0
                    df.at[i, "channel_direction"] = (1.0 if h_sl > 0 else (-1.0 if h_sl < 0 else 0.0))
                    df.at[i, "channel_strength"]  = max(0.0, 1.0 - sd) * (1.1 if vc else 0.9)

            # Flag (BTC: pm > 6, rr < 2.5)
            if i >= window:
                pm  = abs(cl[i] - cl[i - window]) / a
                rr_v = (max(hi[max(0, i-5):i+1]) - min(lo[max(0, i-5):i+1])) / a
                if pm > 6 and rr_v < 2.5:
                    df.at[i, "flag_pattern"]   = 1.0
                    df.at[i, "flag_direction"] = 1.0 if cl[i] > cl[i - window] else -1.0
                    df.at[i, "flag_strength"]  = min(1.0, pm / 12) * (1.3 if vc else 0.7)

            # Cup & Handle (BTC: depth > 4, rdiff < 2.5)
            if len(pts) >= 3:
                t3 = types[-3:]; p3 = prices[-3:]
                if t3 == ["H", "L", "H"]:
                    lh_p, cup_l, rh_p = p3
                    depth = (min(lh_p, rh_p) - cup_l) / a
                    rdiff = abs(lh_p - rh_p) / a
                    if depth > 4 and rdiff < 2.5 and cl[i] > cup_l * 1.01:
                        rim = max(lh_p, rh_p)
                        df.at[i, "cup_handle_pattern"]  = 1.0
                        df.at[i, "cup_handle_strength"] = min(1.0, depth / 12) * (1.4 if vc else 0.7)
                        df.at[i, "cup_handle_valid"]    = float(cl[i] > rim)

            # Rectangle (BTC: std < 1.5 ATR)
            l3h = [p["price"] for p in pts if p["type"] == "H"][-3:]
            l3l = [p["price"] for p in pts if p["type"] == "L"][-3:]
            if len(l3h) == 3 and len(l3l) == 3:
                hs2 = np.std(l3h); ls2 = np.std(l3l)
                ha  = np.mean(l3h); la  = np.mean(l3l)
                if hs2 / a < 1.5 and ls2 / a < 1.5 and la < cl[i] < ha:
                    df.at[i, "rectangle_pattern"]   = 1.0
                    df.at[i, "rectangle_direction"] = 0.0
                    df.at[i, "rectangle_strength"]  = max(0.0, 1.0 - (hs2+ls2)/(a*3+1e-9))

            df.at[i, "pattern_volume_confirm"] = vc

        # Pattern intensity
        df["pattern_intensity"] = (
            df["hs_pattern"] * 1.5 + df["double_pattern"] + df["triple_pattern"] * 1.2
            + df["triangle_pattern"] * 0.8 + df["wedge_pattern"] * 0.9
            + df["flag_pattern"] * 1.8 + df["channel_pattern"] * 0.5
            + df["cup_handle_pattern"] * 1.3 + df["rectangle_pattern"] * 0.4
        )

        # Pattern age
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

    # ── Harmonic Patterns ─────────────────────────────────────
    def _detect_harmonic_patterns(self, df, zigzag_pct=0.01, confirmation_bars=3):
        df = df.copy()
        n  = len(df)
        for col in ["harmonic_pattern", "harmonic_type", "harmonic_direction",
                    "harmonic_strength", "harmonic_prz", "harmonic_prz_high",
                    "harmonic_prz_low", "harmonic_valid"]:
            df[col] = 0.0

        # BTC uses FIB_TOL = 0.07 (more lenient for high volatility)
        TOL = FIB_TOL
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
            X_p, A, B, C, D = prices
            XA = abs(A - X_p); AB = abs(B - A)
            BC = abs(C - B);   CD = abs(D - C); AD = abs(D - A)
            if any(v_val < 1e-9 for v_val in [XA, AB, BC, CD]):
                continue
            ab_xa = abs(AB) / (XA + 1e-9)
            bc_ab = abs(BC) / (AB + 1e-9)
            cd_bc = abs(CD) / (BC + 1e-9)
            ad_xa = abs(AD) / (XA + 1e-9)
            for pn, r in PATS.items():
                la, ha = r["AB_XA"]; lb, hb = r["BC_AB"]
                lc, hc = r["CD_BC"]; ld, hd = r["AD_XA"]
                if (la - TOL <= ab_xa <= ha + TOL
                        and lb - TOL <= bc_ab <= hb + TOL
                        and lc - TOL <= cd_bc <= hc + TOL
                        and ld - TOL <= ad_xa <= hd + TOL):
                    acc = 1.0 - (
                        abs(ab_xa - (la+ha)/2) / (ha-la+0.01)
                        + abs(bc_ab - (lb+hb)/2) / (hb-lb+0.01)
                        + abs(cd_bc - (lc+hc)/2) / (hc-lc+0.01)
                    ) / 3
                    prz_c = (
                        X_p + (A - X_p) * r["prz_fib"] if is_bull
                        else X_p - (X_p - A) * r["prz_fib"]
                    )
                    atr_d = max(df["atr"].iloc[Di], 1e-9)
                    df.at[Di, "harmonic_pattern"]   = 1.0
                    df.at[Di, "harmonic_type"]      = float(r["sc"])
                    df.at[Di, "harmonic_direction"] = -1.0 if is_bear else 1.0
                    df.at[Di, "harmonic_strength"]  = max(0.0, min(1.0, acc))
                    df.at[Di, "harmonic_prz"]       = 1.0
                    df.at[Di, "harmonic_prz_high"]  = prz_c + atr_d * 0.6
                    df.at[Di, "harmonic_prz_low"]   = prz_c - atr_d * 0.6
                    df.at[Di, "harmonic_valid"]     = float(
                        (prz_c - atr_d * 0.6) <= closes[Di] <= (prz_c + atr_d * 0.6)
                    )
                    break
        return df

    # ── Elliott Wave ──────────────────────────────────────────
    def _detect_elliott_wave(self, df, zigzag_pct=0.01, confirmation_bars=3):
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

            # Bullish impulse (BTC uses 0.85 threshold for wave 3)
            if types == ["L", "H", "L", "H", "L"]:
                w0, w1, w2, w3, w4 = prices
                l1 = w1 - w0; l2 = w1 - w2; l3 = w3 - w2; l4 = w3 - w4
                l5 = abs(prices[4] - w4)
                valid = True
                if l1 <= 0 or l3 <= 0: valid = False
                if w2 <= w0: valid = False
                if w4 <= w1: valid = False
                if l3 < l1 * 0.85: valid = False
                w2_r = l2 / (l1 + 1e-9)
                if not (0.236 <= w2_r <= 0.900): valid = False
                if valid:
                    w4_r = l4 / (l3 + 1e-9)
                    ext  = l3 > l1 * 1.618
                    alt  = not (w2_r > 0.5 and w4_r > 0.5)
                    w5ok = abs(l5 - l1) / (l1 + 1e-9) < 0.35
                    qb   = 1.0 + (0.25 if ext else 0) + (0.15 if alt else 0) + (0.10 if w5ok else 0)
                    ci   = idxs[-1]
                    if ci < n:
                        ai = max(atr[ci], 1e-9)
                        df.at[ci, "elliott_impulse"]  = 1.0
                        df.at[ci, "elliott_wave_num"] = 5.0
                        df.at[ci, "elliott_bullish"]  = 1.0
                        df.at[ci, "elliott_valid"]    = 1.0
                        df.at[ci, "elliott_strength"] = min(1.0, l3/(ai*5)*qb)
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
                        df.at[w3i, "elliott_strength"]    = min(1.0, l3/(aw*3)*qb)
                        df.at[w3i, "elliott_extended_w3"] = float(ext)

            # Bearish impulse
            elif types == ["H", "L", "H", "L", "H"]:
                w0, w1, w2, w3, w4 = prices
                l1 = w0 - w1; l2 = w2 - w1; l3 = w2 - w3; l4 = w4 - w3
                l5 = abs(prices[4] - w4)
                valid = True
                if l1 <= 0 or l3 <= 0: valid = False
                if w2 >= w0: valid = False
                if w4 >= w1: valid = False
                if l3 < l1 * 0.85: valid = False
                w2_r = l2 / (l1 + 1e-9)
                if not (0.236 <= w2_r <= 0.900): valid = False
                if valid:
                    w4_r = l4 / (l3 + 1e-9)
                    ext  = l3 > l1 * 1.618
                    alt  = not (w2_r > 0.5 and w4_r > 0.5)
                    w5ok = abs(l5 - l1) / (l1 + 1e-9) < 0.35
                    qb   = 1.0 + (0.25 if ext else 0) + (0.15 if alt else 0) + (0.10 if w5ok else 0)
                    ci   = idxs[-1]
                    if ci < n:
                        ai = max(atr[ci], 1e-9)
                        df.at[ci, "elliott_impulse"]  = 1.0
                        df.at[ci, "elliott_wave_num"] = 5.0
                        df.at[ci, "elliott_bullish"]  = 0.0
                        df.at[ci, "elliott_valid"]    = 1.0
                        df.at[ci, "elliott_strength"] = min(1.0, l3/(ai*5)*qb)
                    w3i = idxs[3]
                    if w3i < n:
                        aw = max(atr[w3i], 1e-9)
                        df.at[w3i, "elliott_wave3"]       = 1.0
                        df.at[w3i, "elliott_impulse"]     = 1.0
                        df.at[w3i, "elliott_wave_num"]    = 3.0
                        df.at[w3i, "elliott_bullish"]     = 0.0
                        df.at[w3i, "elliott_valid"]       = 1.0
                        df.at[w3i, "elliott_strength"]    = min(1.0, l3/(aw*3)*qb)
                        df.at[w3i, "elliott_extended_w3"] = float(ext)

            # Diagonal
            if types in [["L","H","L","H","L"], ["H","L","H","L","H"]]:
                legs = [abs(prices[j+1] - prices[j]) for j in range(4)]
                if all(legs[j] < legs[j-1] for j in range(1, 4)):
                    ci = idxs[-1]
                    if ci < n:
                        df.at[ci, "elliott_diagonal"] = 1.0
                        df.at[ci, "elliott_bullish"]  = float(types == ["L","H","L","H","L"])
                        df.at[ci, "elliott_valid"]    = 1.0

        # Corrective A-B-C
        for i in range(2, len(swings)):
            pts   = swings[i-2:i+1]
            types = [p["type"]  for p in pts]
            prices= [p["price"] for p in pts]
            ci    = pts[-1]["idx"]
            if ci >= n: continue
            if types == ["H", "L", "H"]:
                A, B, C = prices; lA = A - B; lB = C - B
                if lA > 0 and lB > 0 and 0.382 <= lB/(lA+1e-9) <= 1.618:
                    df.at[ci, "elliott_corrective"] = 1.0
                    df.at[ci, "elliott_bullish"]    = 1.0
                    df.at[ci, "elliott_valid"]      = 1.0
            elif types == ["L", "H", "L"]:
                A, B, C = prices; lA = B - A; lB = B - C
                if lA > 0 and lB > 0 and 0.382 <= lB/(lA+1e-9) <= 1.618:
                    df.at[ci, "elliott_corrective"] = 1.0
                    df.at[ci, "elliott_bullish"]    = 0.0
                    df.at[ci, "elliott_valid"]      = 1.0
        return df

    # ── Pattern Meta ──────────────────────────────────────────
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
        dcols_dir = [c for c in ["hs_direction", "double_direction", "triple_direction",
                                   "harmonic_direction"] if c in df.columns]
        d_mean = df[dcols_dir].mean(axis=1).abs() if dcols_dir else pd.Series(0.0, index=df.index)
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
            + _s("flag_strength",       1.2)
            + _s("wedge_strength",      1.0)
            + _s("channel_strength",    0.8)
            + _s("rectangle_strength",  0.6)
        )
        qmax = df["pattern_quality"].max()
        df["pattern_quality"] = df["pattern_quality"] / (qmax + 1e-9)

        vcols = [c for c in ["hs_valid","double_valid","triple_valid",
                              "cup_handle_valid","harmonic_valid","elliott_valid"]
                 if c in df.columns]
        df["pattern_valid"] = (
            (df[vcols].sum(axis=1) > 0).astype(float) if vcols
            else pd.Series(0.0, index=df.index)
        )

        dcols2 = [c for c in ["hs_direction","double_direction","triple_direction",
                               "triangle_direction","harmonic_direction","elliott_bullish"]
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
            * (1.0 + df["pattern_with_volume"] * 0.4)
            * (1.0 + df["pattern_valid"] * 0.5)
        )

        # v7: multi-confirmation score
        df["multi_confirm_score"] = (
            df["pattern_valid"].astype(float)
            + df["pattern_htf_aligned"].astype(float)
            + ((df["adx"] > 20).astype(float) if "adx" in df.columns else 0)
            + (df["vol_surge"].astype(float) if "vol_surge" in df.columns else 0)
        )

        if "harmonic_prz_high" in df.columns:
            prz_h = df["harmonic_prz_high"].shift(1).fillna(0.0)
            prz_l = df["harmonic_prz_low"].shift(1).fillna(0.0)
            df["in_prz"]      = ((df["close"] >= prz_l) & (df["close"] <= prz_h) & (prz_h > 0)).astype(float)
            df["dist_to_prz"] = (df["close"] - (prz_h+prz_l)/2).abs() / (df["atr"] + 1e-9)
        else:
            df["in_prz"]      = 0.0
            df["dist_to_prz"] = 0.0

        return df


# ══════════════════════════════════════════════════════════════
# ⑧  TECHNICAL FEATURE ENGINEER
#     Mirrors FeatureEngineer from train_model_btc.py v3
# ══════════════════════════════════════════════════════════════
class TechnicalFeatureEngineer:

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

        # Shift to prevent lookahead (same as training)
        excl = {"datetime", "open", "high", "low", "close", "volume"}
        cols = [c for c in df.columns if c not in excl]
        df[cols] = df[cols].shift(1)

        return df.ffill().fillna(0).replace([np.inf, -np.inf], 0)

    def _time_features(self, df):
        df["hour"]        = df["datetime"].dt.hour
        df["day_of_week"] = df["datetime"].dt.dayofweek
        df["month"]       = df["datetime"].dt.month
        df["hour_sin"]    = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"]    = np.cos(2 * np.pi * df["hour"] / 24)
        df["dow_sin"]     = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"]     = np.cos(2 * np.pi * df["day_of_week"] / 7)
        h = df["hour"]
        df["is_asia"]          = ((h >= 0)  & (h < 9)).astype(int)
        df["is_europe"]        = ((h >= 7)  & (h < 16)).astype(int)
        df["is_us"]            = ((h >= 13) & (h < 22)).astype(int)
        df["is_overlap"]       = ((h >= 13) & (h < 16)).astype(int)
        df["is_weekend"]       = (df["day_of_week"] >= 5).astype(int)
        df["is_monday"]        = (df["day_of_week"] == 0).astype(int)
        df["is_high_vol_hour"] = ((h >= 13) & (h < 22)).astype(int)
        df["session_momentum"] = (
            df["is_us"]        * 2.5
            + df["is_europe"]  * 1.8
            + df["is_overlap"] * 3.0
            + df["is_asia"]    * 1.0
            - df["is_weekend"] * 0.5
        )
        return df

    def _compute_indicators(self, df):
        c, h, l, o, v = df["close"], df["high"], df["low"], df["open"], df["volume"]
        n = len(df)

        p14  = min(14, max(3, n // 6))
        p20  = min(20, max(4, n // 5))
        p50  = min(50, max(5, n // 4))
        p200 = min(200, max(10, n // 2))

        df["ema_9"]   = c.ewm(span=9,   adjust=False).mean()
        df["ema_21"]  = c.ewm(span=21,  adjust=False).mean()
        df["ema_50"]  = c.ewm(span=p50, adjust=False).mean()
        df["ema_100"] = c.ewm(span=min(100, max(8, n//3)), adjust=False).mean()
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

        ema12 = c.ewm(span=min(12, max(3, n//8)), adjust=False).mean()
        ema26 = c.ewm(span=min(26, max(5, n//5)), adjust=False).mean()
        macd  = ema12 - ema26
        sig   = macd.ewm(span=min(9, max(3, n//10)), adjust=False).mean()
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
        df["cci"]        = (tp - tp.rolling(p20).mean()) / (0.015 * tp.rolling(p20).std() + 1e-9)
        hh14             = h.rolling(p14).max()
        ll14             = l.rolling(p14).min()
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

        s5  = min(5,  max(1, n//15))
        s10 = min(10, max(2, n//10))
        df["roc_5"]  = c.pct_change(s5)
        df["roc_10"] = c.pct_change(s10)

        body   = (c - o).abs()
        range_ = (h - l).clip(lower=1e-9)
        df["body_ratio"] = body / range_
        df["upper_wick"] = (h - c.clip(lower=o)) / range_
        df["lower_wick"] = (c.clip(upper=o) - l)  / range_
        df["candle_dir"] = np.sign(c - o)
        df["vol_regime"] = c.pct_change().rolling(p20).std()
        df["vol_ratio"]  = df["atr"] / (df["atr"].rolling(p50).mean() + 1e-9)
        return df

    def _advanced_volume(self, df):
        c, v, h, l = df["close"], df["volume"], df["high"], df["low"]
        df["volume_delta"]   = v * np.sign(c.diff())
        df["cvd"]            = df["volume_delta"].cumsum()
        df["cvd_slope"]      = df["cvd"].diff(5) / (df["cvd"].abs() + 1e-9)
        df["cvd_divergence"] = np.where(df["cvd_slope"] * c.pct_change() < 0, 1, 0)
        df["vpt"]            = (v * c.pct_change()).cumsum()
        df["vpt_slope"]      = df["vpt"].diff(5) / (df["vpt"].abs() + 1e-9)

        vol_ma20 = v.rolling(20).mean()
        df["vol_ratio_20"] = v / (vol_ma20 + 1e-9)
        df["volume_surge"] = (v > vol_ma20 * 2.5).astype(int)

        bull_vol = v.where(c > c.shift(1), 0)
        bear_vol = v.where(c < c.shift(1), 0)
        df["vol_imbalance"] = (
            (bull_vol.rolling(10).sum() - bear_vol.rolling(10).sum())
            / (v.rolling(10).sum() + 1e-9)
        )
        price_up = (c.diff() > 0).astype(int)
        vol_up   = (v.diff() > 0).astype(int)
        df["volume_divergence"] = np.where(price_up != vol_up, 1, 0)
        df["eom"]     = ((h+l)/2 - (h.shift(1)+l.shift(1))/2) / (v/(h-l+1e-9) + 1e-9)
        df["eom_sma"] = df["eom"].rolling(14).mean()
        return df

    def _price_action(self, df):
        o, h, l, c = df["open"], df["high"], df["low"], df["close"]
        body       = (c - o).abs()
        range_     = (h - l + 1e-9)
        upper_wick = h - c.clip(lower=o)
        lower_wick = c.clip(upper=o) - l

        df["pinbar_bull"]    = ((lower_wick/range_ > 0.6) & (body/range_ < 0.3)).astype(int)
        df["pinbar_bear"]    = ((upper_wick/range_ > 0.6) & (body/range_ < 0.3)).astype(int)
        df["engulfing_bull"] = (
            (c.shift(1) < o.shift(1)) & (c > o)
            & (o <= c.shift(1)) & (c >= o.shift(1))
        ).astype(int)
        df["engulfing_bear"] = (
            (c.shift(1) > o.shift(1)) & (c < o)
            & (o >= c.shift(1)) & (c <= o.shift(1))
        ).astype(int)
        df["inside_bar"]  = ((h < h.shift(1)) & (l > l.shift(1))).astype(int)
        df["outside_bar"] = ((h > h.shift(1)) & (l < l.shift(1))).astype(int)
        df["doji"]        = (body/range_ < 0.1).astype(int)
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
            (df["hh"]==1)&(df["hl"]==1),  1,
            np.where((df["lh"]==1)&(df["ll"]==1), -1, 0)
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

    def _support_resistance(self, df, window=20):
        c   = df["close"]
        w   = min(window, max(5, len(df)//6))
        w50 = min(50,     max(5, len(df)//4))
        df["resistance"]         = df["high"].rolling(w).max()
        df["support"]            = df["low"].rolling(w).min()
        df["dist_to_resistance"] = (df["resistance"] - c) / (c + 1e-9)
        df["dist_to_support"]    = (c - df["support"])    / (c + 1e-9)
        df["near_resistance"]    = (df["dist_to_resistance"] < 0.005).astype(int)
        df["near_support"]       = (df["dist_to_support"]    < 0.005).astype(int)
        sr_range      = df["resistance"] - df["support"]
        df["sr_dist"] = (c - df["support"]) / (sr_range + 1e-9)
        df["resistance_50"] = df["high"].rolling(w50).max()
        df["support_50"]    = df["low"].rolling(w50).min()
        df["sr_dist_50"]    = (c - df["support_50"]) / (
            df["resistance_50"] - df["support_50"] + 1e-9
        )
        return df

    def _volume_profile(self, df):
        c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
        tp = (h + l + c) / 3
        # BTC uses 48-bar VWAP window
        vw = min(48, max(5, len(df)//6))
        ow = min(20, max(3, len(df)//10))

        vol_sum      = v.rolling(vw).sum() + 1e-9
        df["vwap"]   = (tp * v).rolling(vw).sum() / vol_sum
        df["dist_to_vwap"]  = (c - df["vwap"]) / (df["vwap"] + 1e-9)
        df["price_vs_vwap"] = (c > df["vwap"]).astype(int)

        vwap_std          = (tp - df["vwap"]).rolling(vw).std()
        df["vwap_upper2"] = df["vwap"] + 2.0 * vwap_std
        df["vwap_lower2"] = df["vwap"] - 2.0 * vwap_std
        df["vwap_band_pct"] = (c - df["vwap_lower2"]) / (
            df["vwap_upper2"] - df["vwap_lower2"] + 1e-9
        )

        obv_dir          = np.sign(c.diff())
        df["obv"]        = (v * obv_dir).cumsum()
        df["obv_sma"]    = df["obv"].rolling(ow).mean()
        df["obv_slope"]  = df["obv"].diff(min(5,len(df)//8)) / (df["obv"].abs()+1e-9)
        df["obv_vs_sma"] = (df["obv"] > df["obv_sma"]).astype(int)
        return df

    def _digital_indicators(self, df):
        c, h, l = df["close"], df["high"], df["low"]
        n = len(df)

        t9  = min(9,  max(3, n//8))
        t26 = min(26, max(5, n//5))
        t52 = min(52, max(8, n//3))
        sh26 = min(26, max(3, n//6))
        tenkan   = (h.rolling(t9).max()  + l.rolling(t9).min())  / 2
        kijun    = (h.rolling(t26).max() + l.rolling(t26).min()) / 2
        senkou_a = ((tenkan + kijun) / 2).shift(sh26)
        senkou_b = ((h.rolling(t52).max() + l.rolling(t52).min()) / 2).shift(sh26)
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

        cmo_p = min(14, max(3, n//6))
        d_    = c.diff()
        up_   = d_.clip(lower=0).rolling(cmo_p).sum()
        dn_   = (-d_.clip(upper=0)).rolling(cmo_p).sum()
        df["cmo"] = 100 * (up_ - dn_) / (up_ + dn_ + 1e-9)

        er_p  = min(10, max(3, n//8))
        fast_sc = 2/3; slow_sc = 2/31
        direction  = c.diff(er_p).abs()
        volatility = c.diff().abs().rolling(er_p).sum()
        er         = direction / (volatility + 1e-9)
        sc         = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        kama_arr   = c.to_numpy(dtype=float).copy()
        for i in range(er_p, len(kama_arr)):
            kama_arr[i] = kama_arr[i-1] + sc.iloc[i] * (kama_arr[i] - kama_arr[i-1])
        df["kama"]          = kama_arr
        df["price_vs_kama"] = (c > df["kama"]).astype(int)
        kslope_p            = min(3, max(1, n//12))
        df["kama_slope"]    = pd.Series(kama_arr, index=c.index).diff(kslope_p) / (c+1e-9)

        zl_p     = min(21, max(5, n//5))
        lag_     = (zl_p - 1) // 2
        zl_input = c + (c - c.shift(lag_))
        df["zlema"]          = zl_input.ewm(span=zl_p, adjust=False).mean()
        df["price_vs_zlema"] = (c > df["zlema"]).astype(int)
        zslope_p             = min(3, max(1, n//12))
        df["zlema_slope"]    = df["zlema"].diff(zslope_p) / (c+1e-9)

        fd_n = min(20, max(4, n//5))
        df["fractal_dim"] = (
            h.rolling(fd_n).max() - l.rolling(fd_n).min()
        ) / (df["atr"] * np.sqrt(fd_n) + 1e-9)
        return df

    def _htf_alignment(self, df):
        idx = df.index
        _g  = lambda col: df[col] if col in df.columns else pd.Series(0.0, index=idx)

        df["confirmation_score"] = (
            0.22 * _g("trend_filter")
            + 0.18 * _g("market_structure").clip(-1,1) * 0.5
            + 0.20 * _g("cvd_slope").clip(-1,1)
            + 0.08 * (1 - _g("volume_divergence"))
            + 0.14 * (_g("adx")/100).clip(0,1)
            + 0.08 * _g("ema_alignment")
            + 0.05 * _g("bos_up")
            + 0.05 * _g("ichi_above_cloud")
        )
        df["signal_strength"] = (
            df["confirmation_score"]            * 0.40
            + _g("trend_strength").clip(-1,1)   * 0.30
            + _g("vol_imbalance").clip(-1,1)    * 0.30
        )
        df["digital_score"] = (
            _g("ichi_above_cloud")                    * 0.30
            + _g("price_vs_kama")                     * 0.25
            + _g("price_vs_zlema")                    * 0.20
            + (_g("cmo")/100).clip(-1,1)              * 0.15
            + (1 - _g("fractal_dim").clip(0,2)/2)     * 0.10
        )
        return df


# ══════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════
# ⑦b  PER-SYMBOL TECHNICAL FEATURE ENGINEERS
# ══════════════════════════════════════════════════════════════
# These are EXACT copies of the training FeatureEngineer classes from
# ETH_technical.ipynb (cell 4) and SOL_technical_v5.ipynb (cell 7).
# They compute the same features the models were trained on, so the
# inference feature vector matches the training feature vector column-
# for-column. The BTC `TechnicalFeatureEngineer` above is left untouched.
#
# Each class exposes a `.build(df, config=None)` alias that mirrors the
# SignalEngine's existing call convention.
# ══════════════════════════════════════════════════════════════

class ETHTechnicalFeatureEngineerLive:
    def __init__(self):
        self.scaler          = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted   = False
        self.selector        = None

    # ── 1. Time ────────────────────────────────────────────────
    def add_time_features(self, df):
        df = df.copy()
        df['hour']        = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['month']       = df['datetime'].dt.month
        df['hour_sin']    = np.sin(2*np.pi*df['hour']/24)
        df['hour_cos']    = np.cos(2*np.pi*df['hour']/24)
        df['dow_sin']     = np.sin(2*np.pi*df['day_of_week']/7)
        df['dow_cos']     = np.cos(2*np.pi*df['day_of_week']/7)
        h = df['hour']
        df['is_asia']    = ((h>=0)&(h<9)).astype(int)
        df['is_europe']  = ((h>=7)&(h<16)).astype(int)
        df['is_us']      = ((h>=13)&(h<22)).astype(int)
        df['is_overlap'] = ((h>=13)&(h<16)).astype(int)
        df['is_weekend'] = (df['day_of_week']>=5).astype(int)
        df['is_monday']  = (df['day_of_week']==0).astype(int)
        df['is_high_vol_hour'] = ((h>=13)&(h<22)).astype(int)
        # ★ ETH-specific: US session weighted stronger
        df['us_session_strength'] = (
            df['is_us'] * 3.0 + df['is_overlap'] * 3.5
            + df['is_europe'] * 1.5 + df['is_asia'] * 0.8
        )
        df['session_momentum'] = (
            df['is_us']*2.5 + df['is_europe']*1.8
            + df['is_overlap']*3.0 + df['is_asia']*1.0
            - df['is_weekend']*0.5
        )
        return df

    # ── 2. Technical Indicators ─────────────────────────────
    def compute_indicators(self, df):
        df = df.copy()
        c,h,l,o,v = df['close'],df['high'],df['low'],df['open'],df['volume']
        n = len(df)
        p14 = min(14, max(3, n//6)); p20 = min(20, max(4, n//5))
        p50 = min(50, max(5, n//4)); p200 = min(200, max(10, n//2))

        df['ema_9']   = c.ewm(span=9,adjust=False).mean()
        df['ema_21']  = c.ewm(span=21,adjust=False).mean()
        df['ema_50']  = c.ewm(span=p50,adjust=False).mean()
        df['ema_100'] = c.ewm(span=min(100,max(8,n//3)),adjust=False).mean()
        df['ema_200'] = c.ewm(span=p200,adjust=False).mean()
        df['sma_20']  = c.rolling(p20).mean()
        df['sma_50']  = c.rolling(p50).mean()

        delta = c.diff()
        gain  = delta.clip(lower=0).rolling(p14).mean()
        loss  = (-delta.clip(upper=0)).rolling(p14).mean()
        df['rsi']       = 100 - (100/(1 + gain/(loss+1e-9)))
        rsi_min = df['rsi'].rolling(p14).min()
        rsi_max = df['rsi'].rolling(p14).max()
        df['stoch_rsi'] = (df['rsi']-rsi_min)/(rsi_max-rsi_min+1e-9)

        ema12 = c.ewm(span=min(12,max(3,n//8)),adjust=False).mean()
        ema26 = c.ewm(span=min(26,max(5,n//5)),adjust=False).mean()
        macd = ema12 - ema26
        sig  = macd.ewm(span=min(9,max(3,n//10)),adjust=False).mean()
        df['macd']        = macd
        df['macd_signal'] = sig
        df['macd_hist']   = macd - sig

        tr = pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],axis=1).max(axis=1)
        df['atr']     = tr.rolling(p14).mean()
        df['atr_pct'] = df['atr']/(c+1e-9)

        bb_mid = c.rolling(p20).mean(); bb_std = c.rolling(p20).std()
        df['bb_upper'] = bb_mid + 2*bb_std
        df['bb_lower'] = bb_mid - 2*bb_std
        df['bb_width'] = (df['bb_upper']-df['bb_lower'])/(bb_mid+1e-9)
        df['bb_pct']   = (c-df['bb_lower'])/(df['bb_upper']-df['bb_lower']+1e-9)

        tp = (h+l+c)/3
        df['cci'] = (tp - tp.rolling(p20).mean())/(0.015*tp.rolling(p20).std()+1e-9)
        hh14 = h.rolling(p14).max(); ll14 = l.rolling(p14).min()
        df['williams_r'] = -100*(hh14-c)/(hh14-ll14+1e-9)

        pos_mf = (tp*v).where(tp>tp.shift(1),0).rolling(p14).sum()
        neg_mf = (tp*v).where(tp<tp.shift(1),0).rolling(p14).sum()
        df['mfi'] = 100 - (100/(1 + pos_mf/(neg_mf+1e-9)))

        plus_dm  = (h-h.shift(1)).clip(lower=0)
        minus_dm = (l.shift(1)-l).clip(lower=0)
        plus_dm  = plus_dm.where(plus_dm>minus_dm,0)
        minus_dm = minus_dm.where(minus_dm>plus_dm,0)
        atr14 = tr.rolling(p14).mean()
        pdi = 100*plus_dm.rolling(p14).mean()/(atr14+1e-9)
        mdi = 100*minus_dm.rolling(p14).mean()/(atr14+1e-9)
        dx  = (pdi-mdi).abs()/(pdi+mdi+1e-9)*100
        df['adx']=dx.rolling(p14).mean(); df['adx_plus']=pdi; df['adx_minus']=mdi

        s5 = min(5,max(1,n//15)); s10 = min(10,max(2,n//10))
        df['roc_5']  = c.pct_change(s5)
        df['roc_10'] = c.pct_change(s10)

        body = (c-o).abs(); range_ = (h-l).clip(lower=1e-9)
        df['body_ratio'] = body/range_
        df['upper_wick'] = (h-c.clip(lower=o))/range_
        df['lower_wick'] = (c.clip(upper=o)-l)/range_
        df['candle_dir'] = np.sign(c-o)
        df['vol_regime'] = c.pct_change().rolling(p20).std()
        df['vol_ratio']  = df['atr']/(df['atr'].rolling(p50).mean()+1e-9)
        return df

    # ── 3. Volume ────────────────────────────────────────────
    def add_advanced_volume(self, df):
        df = df.copy()
        c,v,h,l = df['close'],df['volume'],df['high'],df['low']
        df['volume_delta']   = v * np.sign(c.diff())
        df['cvd']            = df['volume_delta'].cumsum()
        df['cvd_slope']      = df['cvd'].diff(5)/(df['cvd'].abs()+1e-9)
        df['cvd_divergence'] = np.where(df['cvd_slope']*c.pct_change()<0,1,0)
        df['vpt']            = (v*c.pct_change()).cumsum()
        df['vpt_slope']      = df['vpt'].diff(5)/(df['vpt'].abs()+1e-9)
        vol_ma20 = v.rolling(20).mean()
        df['vol_ratio_20'] = v/(vol_ma20+1e-9)
        df['volume_surge'] = (v>vol_ma20*2.5).astype(int)
        bull_vol = v.where(c>c.shift(1),0); bear_vol = v.where(c<c.shift(1),0)
        df['vol_imbalance'] = (bull_vol.rolling(10).sum()-bear_vol.rolling(10).sum())/(v.rolling(10).sum()+1e-9)
        price_up = (c.diff()>0).astype(int); vol_up = (v.diff()>0).astype(int)
        df['volume_divergence'] = np.where(price_up!=vol_up,1,0)
        df['eom']     = (((h+l)/2 - (h.shift(1)+l.shift(1))/2)/(v/(h-l+1e-9)+1e-9))
        df['eom_sma'] = df['eom'].rolling(14).mean()
        # ★ ETH-specific: funding proxy
        df['funding_proxy'] = (c.pct_change().rolling(10).mean()
                              * (1/(df['vol_ratio_20']+0.5)))
        return df

    # ── 4. Price Action ─────────────────────────────────────
    def add_price_action(self, df):
        df = df.copy()
        o,h,l,c = df['open'],df['high'],df['low'],df['close']
        body = (c-o).abs(); range_ = (h-l+1e-9)
        upper_wick = h-c.clip(lower=o); lower_wick = c.clip(upper=o)-l
        df['pinbar_bull']    = ((lower_wick/range_>0.6)&(body/range_<0.3)).astype(int)
        df['pinbar_bear']    = ((upper_wick/range_>0.6)&(body/range_<0.3)).astype(int)
        df['engulfing_bull'] = ((c.shift(1)<o.shift(1))&(c>o)&(o<=c.shift(1))&(c>=o.shift(1))).astype(int)
        df['engulfing_bear'] = ((c.shift(1)>o.shift(1))&(c<o)&(o>=c.shift(1))&(c<=o.shift(1))).astype(int)
        df['inside_bar']  = ((h<h.shift(1))&(l>l.shift(1))).astype(int)
        df['outside_bar'] = ((h>h.shift(1))&(l<l.shift(1))).astype(int)
        df['doji']        = (body/range_<0.1).astype(int)
        df['three_white_soldiers'] = ((c>o)&(c.shift(1)>o.shift(1))&(c.shift(2)>o.shift(2))
                                      &(c>c.shift(1))&(c.shift(1)>c.shift(2))).astype(int)
        df['three_black_crows'] = ((c<o)&(c.shift(1)<o.shift(1))&(c.shift(2)<o.shift(2))
                                   &(c<c.shift(1))&(c.shift(1)<c.shift(2))).astype(int)
        df['gap_up']   = (o>h.shift(1)).astype(int)
        df['gap_down'] = (o<l.shift(1)).astype(int)
        df['price_accel'] = c.diff().diff()
        # ★ ETH-specific: close position in recent range
        rr = h.rolling(20).max() - l.rolling(20).min()
        df['close_to_range_ratio'] = (c - l.rolling(20).min())/(rr+1e-9)
        return df

    # ── 5. Trend Filter ─────────────────────────────────────
    def add_trend_filter(self, df):
        df = df.copy(); c = df['close']
        df['trend_filter']     = (df['ema_50']>df['ema_200']).astype(int)
        df['trend_filter_9']   = (df['ema_9']>df['ema_21']).astype(int)
        df['ema_slope_50']     = df['ema_50'].diff(3)/(c+1e-9)
        df['ema_slope_200']    = df['ema_200'].diff(3)/(c+1e-9)
        df['price_vs_ema50']   = (c>df['ema_50']).astype(int)
        df['price_vs_ema200']  = (c>df['ema_200']).astype(int)
        df['price_vs_ema9']    = (c>df['ema_9']).astype(int)
        df['trend_strength']   = (df['ema_50']-df['ema_200'])/(c+1e-9)
        df['trend_strength_9'] = (df['ema_9']-df['ema_21'])/(c+1e-9)
        df['ema_alignment'] = (
            (df['ema_9']>df['ema_21']).astype(int)
            + (df['ema_21']>df['ema_50']).astype(int)
            + (df['ema_50']>df['ema_100']).astype(int)
            + (df['ema_100']>df['ema_200']).astype(int)
        )/4.0
        return df

    # ── 6. Market Structure ────────────────────────────────
    def add_market_structure(self, df, window=10):
        df = df.copy()
        high,low,c = df['high'],df['low'],df['close']
        rh = high.rolling(window).max(); rl = low.rolling(window).min()
        prh = rh.shift(window); prl = rl.shift(window)
        df['hh'] = (rh>prh).astype(int); df['hl'] = (rl>prl).astype(int)
        df['lh'] = (rh<prh).astype(int); df['ll'] = (rl<prl).astype(int)
        df['market_structure'] = np.where((df['hh']==1)&(df['hl']==1),1,
                                          np.where((df['lh']==1)&(df['ll']==1),-1,0))
        df['bos_up']   = (c>rh.shift(1)).astype(int)
        df['bos_down'] = (c<rl.shift(1)).astype(int)
        df['swing_high'] = ((high>high.shift(1))&(high>high.shift(-1))
                           &(high>high.shift(2))&(high>high.shift(-2))).astype(int)
        df['swing_low']  = ((low<low.shift(1))&(low<low.shift(-1))
                           &(low<low.shift(2))&(low<low.shift(-2))).astype(int)
        return df

    # ── 7. Support & Resistance ────────────────────────────
    def add_support_resistance(self, df, window=20):
        df = df.copy(); c = df['close']
        w   = min(window, max(5, len(df)//6))
        w50 = min(50, max(5, len(df)//4))
        df['resistance'] = df['high'].rolling(w).max()
        df['support']    = df['low'].rolling(w).min()
        df['dist_to_resistance'] = (df['resistance']-c)/(c+1e-9)
        df['dist_to_support']    = (c-df['support'])/(c+1e-9)
        df['near_resistance']    = (df['dist_to_resistance']<0.005).astype(int)
        df['near_support']       = (df['dist_to_support']<0.005).astype(int)
        sr_range = df['resistance']-df['support']
        df['sr_dist'] = (c-df['support'])/(sr_range+1e-9)
        df['resistance_50'] = df['high'].rolling(w50).max()
        df['support_50']    = df['low'].rolling(w50).min()
        df['sr_dist_50']    = (c-df['support_50'])/(df['resistance_50']-df['support_50']+1e-9)
        return df

    # ── 8. VWAP + OBV ──────────────────────────────────────
    def add_volume_profile(self, df):
        df = df.copy()
        c,h,l,v = df['close'],df['high'],df['low'],df['volume']
        tp = (h+l+c)/3
        vw = min(144, max(5, len(df)//4))
        ow = min(20, max(3, len(df)//10))
        vol_sum = v.rolling(vw).sum()+1e-9
        df['vwap'] = (tp*v).rolling(vw).sum()/vol_sum
        df['dist_to_vwap']  = (c-df['vwap'])/(df['vwap']+1e-9)
        df['price_vs_vwap'] = (c>df['vwap']).astype(int)
        vwap_std = (tp-df['vwap']).rolling(vw).std()
        df['vwap_upper2'] = df['vwap']+2.0*vwap_std
        df['vwap_lower2'] = df['vwap']-2.0*vwap_std
        df['vwap_band_pct'] = (c-df['vwap_lower2'])/(df['vwap_upper2']-df['vwap_lower2']+1e-9)
        obv_dir = np.sign(c.diff())
        df['obv']        = (v*obv_dir).cumsum()
        df['obv_sma']    = df['obv'].rolling(ow).mean()
        df['obv_slope']  = df['obv'].diff(min(5,len(df)//8))/(df['obv'].abs()+1e-9)
        df['obv_vs_sma'] = (df['obv']>df['obv_sma']).astype(int)
        return df

    # ── 9. Digital Indicators (Ichimoku, KAMA, ZLEMA, CMO) ─
    def add_digital_indicators(self, df):
        df = df.copy(); c,h,l = df['close'],df['high'],df['low']; n=len(df)
        t9=min(9,max(3,n//8)); t26=min(26,max(5,n//5)); t52=min(52,max(8,n//3))
        sh26 = min(26,max(3,n//6))
        tenkan   = (h.rolling(t9).max()+l.rolling(t9).min())/2
        kijun    = (h.rolling(t26).max()+l.rolling(t26).min())/2
        senkou_a = ((tenkan+kijun)/2).shift(sh26)
        senkou_b = ((h.rolling(t52).max()+l.rolling(t52).min())/2).shift(sh26)
        df['ichi_tenkan']         = tenkan
        df['ichi_kijun']          = kijun
        df['ichi_senkou_a']       = senkou_a
        df['ichi_senkou_b']       = senkou_b
        df['ichi_cloud_bull']     = (senkou_a>senkou_b).astype(int)
        df['ichi_above_cloud']    = ((c>senkou_a)&(c>senkou_b)).astype(int)
        df['ichi_tk_cross']       = ((tenkan>kijun)&(tenkan.shift(1)<=kijun.shift(1))).astype(int)
        df['ichi_price_vs_kijun'] = (c>kijun).astype(int)

        cmo_p = min(14,max(3,n//6))
        d_ = c.diff()
        up_ = d_.clip(lower=0).rolling(cmo_p).sum()
        dn_ = (-d_.clip(upper=0)).rolling(cmo_p).sum()
        df['cmo'] = 100*(up_-dn_)/(up_+dn_+1e-9)

        er_p = min(10,max(3,n//8))
        fast_sc = 2/3; slow_sc = 2/31
        direction  = c.diff(er_p).abs()
        volatility = c.diff().abs().rolling(er_p).sum()
        er = direction/(volatility+1e-9)
        sc = (er*(fast_sc-slow_sc)+slow_sc)**2
        kama_arr = c.to_numpy(dtype=float).copy()
        for i in range(er_p, len(kama_arr)):
            kama_arr[i] = kama_arr[i-1] + sc.iloc[i]*(kama_arr[i]-kama_arr[i-1])
        df['kama']          = kama_arr
        df['price_vs_kama'] = (c>df['kama']).astype(int)
        kslope_p = min(3,max(1,n//12))
        df['kama_slope'] = pd.Series(kama_arr,index=c.index).diff(kslope_p)/(c+1e-9)

        zl_p = min(21,max(5,n//5)); lag_ = (zl_p-1)//2
        zl_input = c + (c-c.shift(lag_))
        df['zlema'] = zl_input.ewm(span=zl_p,adjust=False).mean()
        df['price_vs_zlema'] = (c>df['zlema']).astype(int)
        zslope_p = min(3,max(1,n//12))
        df['zlema_slope'] = df['zlema'].diff(zslope_p)/(c+1e-9)

        fd_n = min(20,max(4,n//5))
        df['fractal_dim'] = (h.rolling(fd_n).max()-l.rolling(fd_n).min())/(df['atr']*np.sqrt(fd_n)+1e-9)
        return df

    # ── 10. ★ ETH-SPECIFIC FEATURES ────────────────────────
    def add_eth_specific(self, df):
        # Features مصممة خصيصاً لسلوك ETH:
        # - volatility regime shift detection
        # - breakout intensity (ETH famous for extended breakouts)
        # - range compression -> expansion
        # - vol_of_vol (ETH has strong vol clustering)
        # - momentum persistence
        df = df.copy()
        c, h, l = df['close'], df['high'], df['low']
        ret = c.pct_change()

        # 1) Volatility Regime — نظام تقلب (low/mid/high)
        vol_20 = ret.rolling(20).std()
        vol_60 = ret.rolling(60).std()
        df['vol_regime_htf'] = vol_20 / (vol_60 + 1e-9)
        df['vol_regime_shift'] = df['vol_regime_htf'].diff(5).fillna(0)

        # 2) Volatility of Volatility (ETH vol clusters)
        df['vol_of_vol'] = vol_20.rolling(20).std()
        df['vol_of_vol_ratio'] = df['vol_of_vol'] / (df['vol_of_vol'].rolling(50).mean()+1e-9)

        # 3) Breakout Intensity
        rolling_high_20 = h.rolling(20).max().shift(1)
        rolling_low_20  = l.rolling(20).min().shift(1)
        rng_20 = rolling_high_20 - rolling_low_20
        df['breakout_intensity_up'] = np.where(
            c > rolling_high_20,
            (c - rolling_high_20) / (rng_20 + 1e-9), 0)
        df['breakout_intensity_dn'] = np.where(
            c < rolling_low_20,
            (rolling_low_20 - c) / (rng_20 + 1e-9), 0)
        df['breakout_signal'] = (
            df['breakout_intensity_up'] - df['breakout_intensity_dn']
        )

        # 4) Range Compression -> Expansion
        rng = h - l
        rng_ma_10 = rng.rolling(10).mean()
        rng_ma_50 = rng.rolling(50).mean()
        df['range_compression'] = rng_ma_10 / (rng_ma_50 + 1e-9)
        df['range_expansion_signal'] = (
            (df['range_compression'].shift(3) < 0.7).astype(int)
            & (df['range_compression'] > 1.0).astype(int)
        ).astype(int)

        # 5) Momentum Persistence (استمرارية الزخم)
        up_count = (ret > 0).rolling(10).sum()
        dn_count = (ret < 0).rolling(10).sum()
        df['momentum_persistence'] = (up_count - dn_count) / 10.0

        # 6) HH/LL intensity
        df['hh_intensity'] = (h - h.shift(1)).clip(lower=0).rolling(5).sum() / (df['atr']+1e-9)
        df['ll_intensity'] = (l.shift(1) - l).clip(lower=0).rolling(5).sum() / (df['atr']+1e-9)

        # 7) Consecutive candles direction (streak)
        sign_c = np.sign(c - c.shift(1))
        streak = (sign_c != sign_c.shift(1)).cumsum()
        df['direction_streak'] = sign_c * sign_c.groupby(streak).cumcount().add(1)

        # 8) Close position within candle
        rng_c = (h - l).clip(lower=1e-9)
        df['close_pos_in_candle'] = (c - l) / rng_c

        # 9) Rolling Sharpe (10-period) — momentum quality
        df['rolling_sharpe_10'] = (
            ret.rolling(10).mean() / (ret.rolling(10).std() + 1e-9)
        )

        # 10) ATR-normalized returns (better cross-regime signal)
        df['atr_norm_return_5']  = c.pct_change(5)  / (df['atr_pct']+1e-9)
        df['atr_norm_return_10'] = c.pct_change(10) / (df['atr_pct']+1e-9)

        return df

    # ── 11. HTF Alignment + Digital Score ──────────────────
    def add_htf_alignment(self, df):
        df  = df.copy(); idx = df.index
        _g  = lambda col: df[col] if col in df.columns else pd.Series(0.0,index=idx)
        df['confirmation_score'] = (
            0.22*_g('trend_filter')
            + 0.18*_g('market_structure').clip(-1,1)*0.5
            + 0.18*_g('cvd_slope').clip(-1,1)
            + 0.08*(1-_g('volume_divergence'))
            + 0.12*(_g('adx')/100).clip(0,1)
            + 0.08*_g('ema_alignment')
            + 0.05*_g('bos_up')
            + 0.05*_g('ichi_above_cloud')
            + 0.04*_g('momentum_persistence').clip(-1,1)  # ★ ETH
        )
        df['signal_strength'] = (
            df['confirmation_score']*0.35
            + _g('trend_strength').clip(-1,1)*0.25
            + _g('vol_imbalance').clip(-1,1)*0.20
            + _g('breakout_signal').clip(-1,1)*0.20      # ★ ETH
        )
        df['digital_score'] = (
            _g('ichi_above_cloud')*0.28
            + _g('price_vs_kama')*0.22
            + _g('price_vs_zlema')*0.18
            + (_g('cmo')/100).clip(-1,1)*0.12
            + (1-_g('fractal_dim').clip(0,2)/2)*0.10
            + _g('rolling_sharpe_10').clip(-2,2)/2*0.10  # ★ ETH
        )
        return df

    # ── MAIN ───────────────────────────────────────────────
    def create_features(self, df, shift=True):
        df = self.add_time_features(df)
        df = self.compute_indicators(df)
        df = self.add_advanced_volume(df)
        df = self.add_price_action(df)
        df = self.add_trend_filter(df)
        df = self.add_market_structure(df)
        df = self.add_support_resistance(df)
        df = self.add_volume_profile(df)
        df = self.add_digital_indicators(df)
        df = self.add_eth_specific(df)          # ★ ETH-specific
        df = self.add_htf_alignment(df)

        if shift:
            excl = {'datetime','open','high','low','close','volume'}
            cols = [c for c in df.columns if c not in excl]
            df[cols] = df[cols].shift(1)

        df = df.ffill().fillna(0)
        df.replace([np.inf,-np.inf],0,inplace=True)
        warmup = max(10, min(60, len(df)//10))
        df = df.iloc[warmup:].copy()

        thresh = int(len(df)*0.3)
        df = df.dropna(axis=1, thresh=thresh).ffill().fillna(0)
        df.replace([np.inf,-np.inf],0,inplace=True)

        excl_f = {'datetime','open','high','low','close','volume',
                  'future_close','pct_change','target',
                  'hit_tp1','hit_tp2','hit_tp3','hit_tp4','hit_sl'}
        self.feature_columns = [c for c in df.columns if c not in excl_f]
        return df

    def build(self, df, config=None):
        # Live inference alias: identical to create_features(df, shift=True)
        # 'config' is accepted for signature-compatibility with other schools
        # but ignored — Technical FE does not consume per-tf config.
        return self.create_features(df, shift=True)


class SOLTechnicalFeatureEngineerLive:
    def __init__(self):
        self.scaler          = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted   = False
        self.selector        = None

    # ── 1. Time (SOL: US session dominance أوضح من ETH) ────
    def add_time_features(self, df):
        df = df.copy()
        df['hour']        = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['month']       = df['datetime'].dt.month
        df['hour_sin']    = np.sin(2*np.pi*df['hour']/24)
        df['hour_cos']    = np.cos(2*np.pi*df['hour']/24)
        df['dow_sin']     = np.sin(2*np.pi*df['day_of_week']/7)
        df['dow_cos']     = np.cos(2*np.pi*df['day_of_week']/7)
        h = df['hour']
        df['is_asia']    = ((h>=0)&(h<9)).astype(int)
        df['is_europe']  = ((h>=7)&(h<16)).astype(int)
        df['is_us']      = ((h>=13)&(h<22)).astype(int)
        df['is_overlap'] = ((h>=13)&(h<16)).astype(int)
        df['is_weekend'] = (df['day_of_week']>=5).astype(int)
        df['is_monday']  = (df['day_of_week']==0).astype(int)
        df['is_high_vol_hour'] = ((h>=13)&(h<22)).astype(int)
        # ★ SOL-specific: US session أقوى من ETH (retail-driven)
        df['us_session_strength'] = (
            df['is_us'] * 3.5 + df['is_overlap'] * 4.0
            + df['is_europe'] * 1.3 + df['is_asia'] * 0.7
        )
        df['session_momentum'] = (
            df['is_us']*3.0 + df['is_europe']*1.6
            + df['is_overlap']*3.5 + df['is_asia']*0.9
            - df['is_weekend']*0.6
        )
        # SOL bagholders نشطين على الويكند (memecoins)
        df['weekend_activity'] = df['is_weekend'] * 1.2
        return df

    # ── 2. Technical Indicators ─────────────────────────────
    def compute_indicators(self, df):
        df = df.copy()
        c,h,l,o,v = df['close'],df['high'],df['low'],df['open'],df['volume']
        n = len(df)
        p14 = min(14, max(3, n//6)); p20 = min(20, max(4, n//5))
        p50 = min(50, max(5, n//4)); p200 = min(200, max(10, n//2))

        df['ema_9']   = c.ewm(span=9,adjust=False).mean()
        df['ema_21']  = c.ewm(span=21,adjust=False).mean()
        df['ema_50']  = c.ewm(span=p50,adjust=False).mean()
        df['ema_100'] = c.ewm(span=min(100,max(8,n//3)),adjust=False).mean()
        df['ema_200'] = c.ewm(span=p200,adjust=False).mean()
        df['sma_20']  = c.rolling(p20).mean()
        df['sma_50']  = c.rolling(p50).mean()

        delta = c.diff()
        gain  = delta.clip(lower=0).rolling(p14).mean()
        loss  = (-delta.clip(upper=0)).rolling(p14).mean()
        df['rsi']       = 100 - (100/(1 + gain/(loss+1e-9)))
        rsi_min = df['rsi'].rolling(p14).min()
        rsi_max = df['rsi'].rolling(p14).max()
        df['stoch_rsi'] = (df['rsi']-rsi_min)/(rsi_max-rsi_min+1e-9)

        ema12 = c.ewm(span=min(12,max(3,n//8)),adjust=False).mean()
        ema26 = c.ewm(span=min(26,max(5,n//5)),adjust=False).mean()
        macd = ema12 - ema26
        sig  = macd.ewm(span=min(9,max(3,n//10)),adjust=False).mean()
        df['macd']        = macd
        df['macd_signal'] = sig
        df['macd_hist']   = macd - sig

        tr = pd.concat([h-l,(h-c.shift(1)).abs(),(l-c.shift(1)).abs()],axis=1).max(axis=1)
        df['atr']     = tr.rolling(p14).mean()
        df['atr_pct'] = df['atr']/(c+1e-9)

        bb_mid = c.rolling(p20).mean(); bb_std = c.rolling(p20).std()
        df['bb_upper'] = bb_mid + 2*bb_std
        df['bb_lower'] = bb_mid - 2*bb_std
        df['bb_width'] = (df['bb_upper']-df['bb_lower'])/(bb_mid+1e-9)
        df['bb_pct']   = (c-df['bb_lower'])/(df['bb_upper']-df['bb_lower']+1e-9)

        tp = (h+l+c)/3
        df['cci'] = (tp - tp.rolling(p20).mean())/(0.015*tp.rolling(p20).std()+1e-9)
        hh14 = h.rolling(p14).max(); ll14 = l.rolling(p14).min()
        df['williams_r'] = -100*(hh14-c)/(hh14-ll14+1e-9)

        pos_mf = (tp*v).where(tp>tp.shift(1),0).rolling(p14).sum()
        neg_mf = (tp*v).where(tp<tp.shift(1),0).rolling(p14).sum()
        df['mfi'] = 100 - (100/(1 + pos_mf/(neg_mf+1e-9)))

        plus_dm  = (h-h.shift(1)).clip(lower=0)
        minus_dm = (l.shift(1)-l).clip(lower=0)
        plus_dm  = plus_dm.where(plus_dm>minus_dm,0)
        minus_dm = minus_dm.where(minus_dm>plus_dm,0)
        atr14 = tr.rolling(p14).mean()
        pdi = 100*plus_dm.rolling(p14).mean()/(atr14+1e-9)
        mdi = 100*minus_dm.rolling(p14).mean()/(atr14+1e-9)
        dx  = (pdi-mdi).abs()/(pdi+mdi+1e-9)*100
        df['adx']=dx.rolling(p14).mean(); df['adx_plus']=pdi; df['adx_minus']=mdi

        s5 = min(5,max(1,n//15)); s10 = min(10,max(2,n//10))
        df['roc_5']  = c.pct_change(s5)
        df['roc_10'] = c.pct_change(s10)

        body = (c-o).abs(); range_ = (h-l).clip(lower=1e-9)
        df['body_ratio'] = body/range_
        df['upper_wick'] = (h-c.clip(lower=o))/range_
        df['lower_wick'] = (c.clip(upper=o)-l)/range_
        df['candle_dir'] = np.sign(c-o)
        df['vol_regime'] = c.pct_change().rolling(p20).std()
        df['vol_ratio']  = df['atr']/(df['atr'].rolling(p50).mean()+1e-9)
        return df

    # ── 3. Volume ────────────────────────────────────────────
    def add_advanced_volume(self, df):
        df = df.copy()
        c,v,h,l = df['close'],df['volume'],df['high'],df['low']
        df['volume_delta']   = v * np.sign(c.diff())
        df['cvd']            = df['volume_delta'].cumsum()
        df['cvd_slope']      = df['cvd'].diff(5)/(df['cvd'].abs()+1e-9)
        df['cvd_divergence'] = np.where(df['cvd_slope']*c.pct_change()<0,1,0)
        df['vpt']            = (v*c.pct_change()).cumsum()
        df['vpt_slope']      = df['vpt'].diff(5)/(df['vpt'].abs()+1e-9)
        vol_ma20 = v.rolling(20).mean()
        df['vol_ratio_20'] = v/(vol_ma20+1e-9)
        # ★ SOL: عتبة أعلى للـ surge (SOL volume أكثر تقلباً)
        df['volume_surge'] = (v>vol_ma20*3.0).astype(int)  # 3x بدلاً من 2.5x
        bull_vol = v.where(c>c.shift(1),0); bear_vol = v.where(c<c.shift(1),0)
        df['vol_imbalance'] = (bull_vol.rolling(10).sum()-bear_vol.rolling(10).sum())/(v.rolling(10).sum()+1e-9)
        price_up = (c.diff()>0).astype(int); vol_up = (v.diff()>0).astype(int)
        df['volume_divergence'] = np.where(price_up!=vol_up,1,0)
        df['eom']     = (((h+l)/2 - (h.shift(1)+l.shift(1))/2)/(v/(h-l+1e-9)+1e-9))
        df['eom_sma'] = df['eom'].rolling(14).mean()
        # ★ SOL: funding proxy
        df['funding_proxy'] = (c.pct_change().rolling(10).mean()
                              * (1/(df['vol_ratio_20']+0.5)))
        return df

    # ── 4. Price Action ─────────────────────────────────────
    def add_price_action(self, df):
        df = df.copy()
        o,h,l,c = df['open'],df['high'],df['low'],df['close']
        body = (c-o).abs(); range_ = (h-l+1e-9)
        upper_wick = h-c.clip(lower=o); lower_wick = c.clip(upper=o)-l
        df['pinbar_bull']    = ((lower_wick/range_>0.6)&(body/range_<0.3)).astype(int)
        df['pinbar_bear']    = ((upper_wick/range_>0.6)&(body/range_<0.3)).astype(int)
        df['engulfing_bull'] = ((c.shift(1)<o.shift(1))&(c>o)&(o<=c.shift(1))&(c>=o.shift(1))).astype(int)
        df['engulfing_bear'] = ((c.shift(1)>o.shift(1))&(c<o)&(o>=c.shift(1))&(c<=o.shift(1))).astype(int)
        df['inside_bar']  = ((h<h.shift(1))&(l>l.shift(1))).astype(int)
        df['outside_bar'] = ((h>h.shift(1))&(l<l.shift(1))).astype(int)
        df['doji']        = (body/range_<0.1).astype(int)
        df['three_white_soldiers'] = ((c>o)&(c.shift(1)>o.shift(1))&(c.shift(2)>o.shift(2))
                                      &(c>c.shift(1))&(c.shift(1)>c.shift(2))).astype(int)
        df['three_black_crows'] = ((c<o)&(c.shift(1)<o.shift(1))&(c.shift(2)<o.shift(2))
                                   &(c<c.shift(1))&(c.shift(1)<c.shift(2))).astype(int)
        df['gap_up']   = (o>h.shift(1)).astype(int)
        df['gap_down'] = (o<l.shift(1)).astype(int)
        df['price_accel'] = c.diff().diff()
        rr = h.rolling(20).max() - l.rolling(20).min()
        df['close_to_range_ratio'] = (c - l.rolling(20).min())/(rr+1e-9)
        return df

    # ── 5. Trend Filter ─────────────────────────────────────
    def add_trend_filter(self, df):
        df = df.copy(); c = df['close']
        df['trend_filter']     = (df['ema_50']>df['ema_200']).astype(int)
        df['trend_filter_9']   = (df['ema_9']>df['ema_21']).astype(int)
        df['ema_slope_50']     = df['ema_50'].diff(3)/(c+1e-9)
        df['ema_slope_200']    = df['ema_200'].diff(3)/(c+1e-9)
        df['price_vs_ema50']   = (c>df['ema_50']).astype(int)
        df['price_vs_ema200']  = (c>df['ema_200']).astype(int)
        df['price_vs_ema9']    = (c>df['ema_9']).astype(int)
        df['trend_strength']   = (df['ema_50']-df['ema_200'])/(c+1e-9)
        df['trend_strength_9'] = (df['ema_9']-df['ema_21'])/(c+1e-9)
        df['ema_alignment'] = (
            (df['ema_9']>df['ema_21']).astype(int)
            + (df['ema_21']>df['ema_50']).astype(int)
            + (df['ema_50']>df['ema_100']).astype(int)
            + (df['ema_100']>df['ema_200']).astype(int)
        )/4.0
        return df

    # ── 6. Market Structure ────────────────────────────────
    def add_market_structure(self, df, window=10):
        df = df.copy()
        high,low,c = df['high'],df['low'],df['close']
        rh = high.rolling(window).max(); rl = low.rolling(window).min()
        prh = rh.shift(window); prl = rl.shift(window)
        df['hh'] = (rh>prh).astype(int); df['hl'] = (rl>prl).astype(int)
        df['lh'] = (rh<prh).astype(int); df['ll'] = (rl<prl).astype(int)
        df['market_structure'] = np.where((df['hh']==1)&(df['hl']==1),1,
                                          np.where((df['lh']==1)&(df['ll']==1),-1,0))
        df['bos_up']   = (c>rh.shift(1)).astype(int)
        df['bos_down'] = (c<rl.shift(1)).astype(int)
        df['swing_high'] = ((high>high.shift(1))&(high>high.shift(-1))
                           &(high>high.shift(2))&(high>high.shift(-2))).astype(int)
        df['swing_low']  = ((low<low.shift(1))&(low<low.shift(-1))
                           &(low<low.shift(2))&(low<low.shift(-2))).astype(int)
        return df

    # ── 7. Support & Resistance ────────────────────────────
    def add_support_resistance(self, df, window=20):
        df = df.copy(); c = df['close']
        w   = min(window, max(5, len(df)//6))
        w50 = min(50, max(5, len(df)//4))
        df['resistance'] = df['high'].rolling(w).max()
        df['support']    = df['low'].rolling(w).min()
        df['dist_to_resistance'] = (df['resistance']-c)/(c+1e-9)
        df['dist_to_support']    = (c-df['support'])/(c+1e-9)
        df['near_resistance']    = (df['dist_to_resistance']<0.005).astype(int)
        df['near_support']       = (df['dist_to_support']<0.005).astype(int)
        sr_range = df['resistance']-df['support']
        df['sr_dist'] = (c-df['support'])/(sr_range+1e-9)
        df['resistance_50'] = df['high'].rolling(w50).max()
        df['support_50']    = df['low'].rolling(w50).min()
        df['sr_dist_50']    = (c-df['support_50'])/(df['resistance_50']-df['support_50']+1e-9)
        return df

    # ── 8. VWAP + OBV ──────────────────────────────────────
    def add_volume_profile(self, df):
        df = df.copy()
        c,h,l,v = df['close'],df['high'],df['low'],df['volume']
        tp = (h+l+c)/3
        vw = min(144, max(5, len(df)//4))
        ow = min(20, max(3, len(df)//10))
        vol_sum = v.rolling(vw).sum()+1e-9
        df['vwap'] = (tp*v).rolling(vw).sum()/vol_sum
        df['dist_to_vwap']  = (c-df['vwap'])/(df['vwap']+1e-9)
        df['price_vs_vwap'] = (c>df['vwap']).astype(int)
        vwap_std = (tp-df['vwap']).rolling(vw).std()
        df['vwap_upper2'] = df['vwap']+2.0*vwap_std
        df['vwap_lower2'] = df['vwap']-2.0*vwap_std
        df['vwap_band_pct'] = (c-df['vwap_lower2'])/(df['vwap_upper2']-df['vwap_lower2']+1e-9)
        obv_dir = np.sign(c.diff())
        df['obv']        = (v*obv_dir).cumsum()
        df['obv_sma']    = df['obv'].rolling(ow).mean()
        df['obv_slope']  = df['obv'].diff(min(5,len(df)//8))/(df['obv'].abs()+1e-9)
        df['obv_vs_sma'] = (df['obv']>df['obv_sma']).astype(int)
        return df

    # ── 9. Digital Indicators ──────────────────────────────
    def add_digital_indicators(self, df):
        df = df.copy(); c,h,l = df['close'],df['high'],df['low']; n=len(df)
        t9=min(9,max(3,n//8)); t26=min(26,max(5,n//5)); t52=min(52,max(8,n//3))
        sh26 = min(26,max(3,n//6))
        tenkan   = (h.rolling(t9).max()+l.rolling(t9).min())/2
        kijun    = (h.rolling(t26).max()+l.rolling(t26).min())/2
        senkou_a = ((tenkan+kijun)/2).shift(sh26)
        senkou_b = ((h.rolling(t52).max()+l.rolling(t52).min())/2).shift(sh26)
        df['ichi_tenkan']         = tenkan
        df['ichi_kijun']          = kijun
        df['ichi_senkou_a']       = senkou_a
        df['ichi_senkou_b']       = senkou_b
        df['ichi_cloud_bull']     = (senkou_a>senkou_b).astype(int)
        df['ichi_above_cloud']    = ((c>senkou_a)&(c>senkou_b)).astype(int)
        df['ichi_tk_cross']       = ((tenkan>kijun)&(tenkan.shift(1)<=kijun.shift(1))).astype(int)
        df['ichi_price_vs_kijun'] = (c>kijun).astype(int)

        cmo_p = min(14,max(3,n//6))
        d_ = c.diff()
        up_ = d_.clip(lower=0).rolling(cmo_p).sum()
        dn_ = (-d_.clip(upper=0)).rolling(cmo_p).sum()
        df['cmo'] = 100*(up_-dn_)/(up_+dn_+1e-9)

        er_p = min(10,max(3,n//8))
        fast_sc = 2/3; slow_sc = 2/31
        direction  = c.diff(er_p).abs()
        volatility = c.diff().abs().rolling(er_p).sum()
        er = direction/(volatility+1e-9)
        sc = (er*(fast_sc-slow_sc)+slow_sc)**2
        kama_arr = c.to_numpy(dtype=float).copy()
        for i in range(er_p, len(kama_arr)):
            kama_arr[i] = kama_arr[i-1] + sc.iloc[i]*(kama_arr[i]-kama_arr[i-1])
        df['kama']          = kama_arr
        df['price_vs_kama'] = (c>df['kama']).astype(int)
        kslope_p = min(3,max(1,n//12))
        df['kama_slope'] = pd.Series(kama_arr,index=c.index).diff(kslope_p)/(c+1e-9)

        zl_p = min(21,max(5,n//5)); lag_ = (zl_p-1)//2
        zl_input = c + (c-c.shift(lag_))
        df['zlema'] = zl_input.ewm(span=zl_p,adjust=False).mean()
        df['price_vs_zlema'] = (c>df['zlema']).astype(int)
        zslope_p = min(3,max(1,n//12))
        df['zlema_slope'] = df['zlema'].diff(zslope_p)/(c+1e-9)

        fd_n = min(20,max(4,n//5))
        df['fractal_dim'] = (h.rolling(fd_n).max()-l.rolling(fd_n).min())/(df['atr']*np.sqrt(fd_n)+1e-9)
        return df

    # ── 10. ★★★ SOL-SPECIFIC FEATURES ★★★ ─────────────────
    def add_sol_specific(self, df):
        """
        Features مصممة خصيصاً لسلوك SOL/USD:
        - explosive moves detection (SOL شهير بحركات > 3σ)
        - V-shape recovery patterns (SOL بيرتد سريع بعد الشلالات)
        - vol shock (قفزات مفاجئة في الحجم = whale activity)
        - extended trend runs (SOL بيمشي في الترند لمدة أطول من ETH)
        - downside momentum (SOL crashes أشد)
        - range expansion signals (SOL بينفجر بعد الركود)
        - bull/bear pressure (قوة الشراء/البيع)
        - session-specific SOL behavior
        """
        df = df.copy()
        c, h, l, o, v = df['close'], df['high'], df['low'], df['open'], df['volume']
        ret = c.pct_change()

        # 1) Volatility Regime (نفس ETH لكن معايَر)
        vol_20 = ret.rolling(20).std()
        vol_60 = ret.rolling(60).std()
        df['vol_regime_htf'] = vol_20 / (vol_60 + 1e-9)
        df['vol_regime_shift'] = df['vol_regime_htf'].diff(5).fillna(0)

        # 2) Volatility of Volatility
        df['vol_of_vol'] = vol_20.rolling(20).std()
        df['vol_of_vol_ratio'] = df['vol_of_vol'] / (df['vol_of_vol'].rolling(50).mean()+1e-9)

        # 3) ★ SOL Explosive Move Detector — حركة > 3σ في شمعة واحدة
        ret_std_20 = ret.rolling(20).std()
        ret_zscore = ret / (ret_std_20 + 1e-9)
        df['explosive_move_up'] = (ret_zscore > 3.0).astype(int)
        df['explosive_move_dn'] = (ret_zscore < -3.0).astype(int)
        df['explosive_intensity'] = ret_zscore.clip(-5, 5) / 5.0
        # explosive في آخر 5 شموع (memory)
        df['recent_explosion_up'] = df['explosive_move_up'].rolling(5).sum()
        df['recent_explosion_dn'] = df['explosive_move_dn'].rolling(5).sum()

        # 4) ★ Breakout Intensity (SOL يحب البريك أوت)
        rolling_high_20 = h.rolling(20).max().shift(1)
        rolling_low_20  = l.rolling(20).min().shift(1)
        rng_20 = rolling_high_20 - rolling_low_20
        df['breakout_intensity_up'] = np.where(
            c > rolling_high_20,
            (c - rolling_high_20) / (rng_20 + 1e-9), 0)
        df['breakout_intensity_dn'] = np.where(
            c < rolling_low_20,
            (rolling_low_20 - c) / (rng_20 + 1e-9), 0)
        df['breakout_signal'] = (
            df['breakout_intensity_up'] - df['breakout_intensity_dn']
        )

        # 5) ★ V-Shape Recovery Detector — علامة تجارية لـ SOL
        # يقيس: انخفاض قوي ثم ارتداد قوي في نافذة قصيرة
        low_5 = l.rolling(5).min()
        drop_pct = (c.shift(5) - low_5) / (c.shift(5) + 1e-9)
        recovery_pct = (c - low_5) / (low_5 + 1e-9)
        df['v_recovery_signal'] = np.where(
            (drop_pct > 0.03) & (recovery_pct > 0.02) & (c > c.shift(3)),
            recovery_pct, 0)
        df['v_recovery_strength'] = df['v_recovery_signal'].rolling(3).max()

        # 6) ★ Vol Shock — قفزات مفاجئة (whale activity)
        vol_ma_10 = v.rolling(10).mean()
        vol_std_10 = v.rolling(10).std()
        vol_z = (v - vol_ma_10) / (vol_std_10 + 1e-9)
        df['vol_shock'] = (vol_z > 2.5).astype(int)
        df['vol_shock_intensity'] = vol_z.clip(-3, 5) / 5.0
        df['recent_vol_shock'] = df['vol_shock'].rolling(10).sum()

        # 7) ★ Extended Trend Runs — SOL بيمشي في الترند طويل
        ema20 = c.ewm(span=20, adjust=False).mean()
        above_ema = (c > ema20).astype(int)
        # طول الرن الحالي فوق/تحت EMA20
        streak_change = (above_ema != above_ema.shift(1)).cumsum()
        df['trend_run_length'] = above_ema.groupby(streak_change).cumcount()
        df['trend_run_normalized'] = (df['trend_run_length'] / 20.0).clip(0, 3)

        # 8) ★ Downside Momentum — SOL crashes أشد من ETH
        neg_ret = ret.where(ret < 0, 0)
        pos_ret = ret.where(ret > 0, 0)
        df['downside_momentum'] = neg_ret.rolling(10).sum()
        df['upside_momentum']   = pos_ret.rolling(10).sum()
        df['momentum_asymmetry'] = df['upside_momentum'] + df['downside_momentum']

        # 9) ★ Range Compression → Expansion (SOL bread & butter)
        rng = h - l
        rng_ma_10 = rng.rolling(10).mean()
        rng_ma_50 = rng.rolling(50).mean()
        df['range_compression'] = rng_ma_10 / (rng_ma_50 + 1e-9)
        df['range_expansion_signal'] = (
            (df['range_compression'].shift(3) < 0.6).astype(int)
            & (df['range_compression'] > 1.1).astype(int)
        ).astype(int)
        # ratio لكشف الاستعداد للانفجار
        df['compression_ready'] = (df['range_compression'] < 0.7).astype(int)

        # 10) ★ Bull/Bear Pressure — قوة الشراء/البيع مقاسة بالجسم × الحجم
        body_signed = (c - o) / (c + 1e-9)
        df['bull_pressure'] = (body_signed.clip(lower=0) * v).rolling(10).sum() / (v.rolling(10).sum() + 1e-9)
        df['bear_pressure'] = (body_signed.clip(upper=0).abs() * v).rolling(10).sum() / (v.rolling(10).sum() + 1e-9)
        df['pressure_ratio'] = df['bull_pressure'] - df['bear_pressure']

        # 11) Momentum Persistence
        up_count = (ret > 0).rolling(10).sum()
        dn_count = (ret < 0).rolling(10).sum()
        df['momentum_persistence'] = (up_count - dn_count) / 10.0

        # 12) HH/LL intensity
        df['hh_intensity'] = (h - h.shift(1)).clip(lower=0).rolling(5).sum() / (df['atr']+1e-9)
        df['ll_intensity'] = (l.shift(1) - l).clip(lower=0).rolling(5).sum() / (df['atr']+1e-9)

        # 13) Consecutive candles direction streak
        sign_c = np.sign(c - c.shift(1))
        streak = (sign_c != sign_c.shift(1)).cumsum()
        df['direction_streak'] = sign_c * sign_c.groupby(streak).cumcount().add(1)

        # 14) Close position in candle
        rng_c = (h - l).clip(lower=1e-9)
        df['close_pos_in_candle'] = (c - l) / rng_c

        # 15) Rolling Sharpe (momentum quality)
        df['rolling_sharpe_10'] = (
            ret.rolling(10).mean() / (ret.rolling(10).std() + 1e-9)
        )

        # 16) ATR-normalized returns
        df['atr_norm_return_5']  = c.pct_change(5)  / (df['atr_pct']+1e-9)
        df['atr_norm_return_10'] = c.pct_change(10) / (df['atr_pct']+1e-9)

        # 17) ★ SOL: Distance from all-time high (rolling)
        # SOL بيبقى حساس أوي لمستوى الـ ATH التاريخي
        ath_rolling = c.rolling(500, min_periods=50).max()
        df['dist_from_ath'] = (c - ath_rolling) / (ath_rolling + 1e-9)

        # 18) ★ SOL: acceleration (2nd derivative of returns)
        df['return_accel'] = ret.diff().rolling(5).mean()

        return df

    # ── 11. HTF Alignment + Digital Score (SOL-tuned weights) ─
    def add_htf_alignment(self, df):
        df  = df.copy(); idx = df.index
        _g  = lambda col: df[col] if col in df.columns else pd.Series(0.0,index=idx)
        # SOL: وزن أعلى لـ momentum_persistence و explosive
        df['confirmation_score'] = (
            0.20*_g('trend_filter')
            + 0.16*_g('market_structure').clip(-1,1)*0.5
            + 0.15*_g('cvd_slope').clip(-1,1)
            + 0.06*(1-_g('volume_divergence'))
            + 0.12*(_g('adx')/100).clip(0,1)
            + 0.08*_g('ema_alignment')
            + 0.05*_g('bos_up')
            + 0.05*_g('ichi_above_cloud')
            + 0.07*_g('momentum_persistence').clip(-1,1)  # ★ SOL: زيادة
            + 0.06*_g('pressure_ratio').clip(-1,1)         # ★ SOL: جديد
        )
        df['signal_strength'] = (
            df['confirmation_score']*0.30
            + _g('trend_strength').clip(-1,1)*0.20
            + _g('vol_imbalance').clip(-1,1)*0.15
            + _g('breakout_signal').clip(-1,1)*0.20      # ★ SOL
            + _g('v_recovery_strength').clip(0,0.2)*0.5 * 0.15  # ★ SOL جديد
        )
        df['digital_score'] = (
            _g('ichi_above_cloud')*0.25
            + _g('price_vs_kama')*0.20
            + _g('price_vs_zlema')*0.15
            + (_g('cmo')/100).clip(-1,1)*0.10
            + (1-_g('fractal_dim').clip(0,2)/2)*0.08
            + _g('rolling_sharpe_10').clip(-2,2)/2*0.10
            + _g('trend_run_normalized').clip(0,3)/3*0.12  # ★ SOL جديد
        )
        return df

    # ── MAIN ───────────────────────────────────────────────
    def create_features(self, df, shift=True):
        df = self.add_time_features(df)
        df = self.compute_indicators(df)
        df = self.add_advanced_volume(df)
        df = self.add_price_action(df)
        df = self.add_trend_filter(df)
        df = self.add_market_structure(df)
        df = self.add_support_resistance(df)
        df = self.add_volume_profile(df)
        df = self.add_digital_indicators(df)
        df = self.add_sol_specific(df)          # ★ SOL-specific (replaces ETH)
        df = self.add_htf_alignment(df)

        if shift:
            excl = {'datetime','open','high','low','close','volume'}
            cols = [c for c in df.columns if c not in excl]
            df[cols] = df[cols].shift(1)

        df = df.ffill().fillna(0)
        df.replace([np.inf,-np.inf],0,inplace=True)
        warmup = max(10, min(60, len(df)//10))
        df = df.iloc[warmup:].copy()

        thresh = int(len(df)*0.3)
        df = df.dropna(axis=1, thresh=thresh).ffill().fillna(0)
        df.replace([np.inf,-np.inf],0,inplace=True)

        excl_f = {'datetime','open','high','low','close','volume',
                  'future_close','pct_change','target',
                  'hit_tp1','hit_tp2','hit_tp3','hit_tp4','hit_sl'}
        self.feature_columns = [c for c in df.columns if c not in excl_f]
        return df

    def build(self, df, config=None):
        # Live inference alias: identical to create_features(df, shift=True)
        # 'config' is accepted for signature-compatibility with other schools
        # but ignored — Technical FE does not consume per-tf config.
        return self.create_features(df, shift=True)


# ⑧½  ICT FEATURE ENGINEER (live inference only)
#     Mirrors ICTFeatureEngineer.create_features from btc_ict_model
# ══════════════════════════════════════════════════════════════
class ICTFeatureEngineerLive:
    """
    Lightweight ICT feature engineer for live API inference.
    Produces the same features as training: sessions, kill zones,
    base indicators, swing points, market structure (BOS/CHoCH),
    FVG, order blocks, liquidity, premium/discount, displacement,
    inducement, confluence score — then shifts to prevent lookahead.
    """

    def build(self, df: pd.DataFrame, config: dict) -> pd.DataFrame:
        df = df.copy().reset_index(drop=True)
        df = self._sessions_and_killzones(df)
        df = self._base_indicators(df)
        df = self._volume_features(df)
        df = self._swing_points(df, lookback=config.get("swing_lookback", 5))
        df = self._market_structure(df)
        df = self._fair_value_gaps(df)
        df = self._order_blocks(df)
        df = self._liquidity(df)
        df = self._premium_discount(df)
        df = self._displacement(df)
        df = self._inducement(df)
        df = self._liquidity_void_raid(df)
        df = self._session_momentum(df)
        df = self._confluence_score(df)

        # Shift to prevent lookahead (same as training)
        excl = {"datetime", "open", "high", "low", "close", "volume",
                "hour", "day_of_week", "hour_sin", "hour_cos",
                "is_asia", "is_london", "is_ny", "is_overlap", "is_friday", "is_weekend",
                "kz_london_open", "kz_ny_am", "kz_london_close",
                "kz_silver_bullet_am", "kz_silver_bullet_pm"}
        for col in [c for c in df.columns if c not in excl]:
            df[col] = df[col].shift(1)

        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
        return df.ffill().fillna(0)

    def _sessions_and_killzones(self, df):
        h = df["datetime"].dt.hour
        df["hour"] = h
        df["day_of_week"] = df["datetime"].dt.dayofweek
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)
        df["is_asia"]   = ((h >= 0) & (h < 7)).astype(int)
        df["is_london"] = ((h >= 7) & (h < 16)).astype(int)
        df["is_ny"]     = ((h >= 12) & (h < 21)).astype(int)
        df["is_overlap"]= ((h >= 12) & (h < 16)).astype(int)
        df["kz_london_open"] = ((h >= 7) & (h < 10)).astype(int)
        df["kz_ny_am"]       = ((h >= 12) & (h < 15)).astype(int)
        df["kz_london_close"]= ((h >= 14) & (h < 16)).astype(int)
        df["kz_silver_bullet_am"] = (h == 14).astype(int)
        df["kz_silver_bullet_pm"] = (h == 19).astype(int)
        df["is_friday"]  = (df["day_of_week"] == 4).astype(int)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

        # Asia range
        df["date_only"] = df["datetime"].dt.date
        asia_mask = df["is_asia"] == 1
        asia_high = df.loc[asia_mask].groupby("date_only")["high"].transform("max")
        asia_low  = df.loc[asia_mask].groupby("date_only")["low"].transform("min")
        df["asia_high"] = np.nan; df["asia_low"] = np.nan
        df.loc[asia_mask, "asia_high"] = asia_high
        df.loc[asia_mask, "asia_low"]  = asia_low
        df["asia_high"] = df.groupby("date_only")["asia_high"].transform(lambda s: s.ffill().bfill())
        df["asia_low"]  = df.groupby("date_only")["asia_low"].transform(lambda s: s.ffill().bfill())
        df["dist_to_asia_high"] = (df["asia_high"] - df["close"]) / (df["close"] + 1e-9)
        df["dist_to_asia_low"]  = (df["close"] - df["asia_low"]) / (df["close"] + 1e-9)
        df.drop(columns=["date_only"], inplace=True)
        return df

    def _base_indicators(self, df):
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]
        tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
        df["atr"] = tr.rolling(14).mean()
        df["atr_pct"] = df["atr"] / c
        df["ema_50"]  = c.ewm(span=50).mean()
        df["ema_200"] = c.ewm(span=200).mean()
        df["trend_filter"] = (df["ema_50"] > df["ema_200"]).astype(int)
        df["body_size"]      = (c - o).abs()
        df["candle_range"]   = (h - l)
        df["upper_wick"]     = h - c.where(c >= o, o)
        df["lower_wick"]     = c.where(c <= o, o) - l
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["returns"]        = c.pct_change()
        return df

    def _volume_features(self, df):
        if "volume" not in df.columns or df["volume"].fillna(0).sum() == 0:
            return df
        vol = df["volume"]; c = df["close"]; o = df["open"]
        vol_ma20 = vol.rolling(20, min_periods=5).mean()
        vol_std20 = vol.rolling(20, min_periods=5).std()
        df["volume_z"] = ((vol - vol_ma20) / (vol_std20 + 1e-9)).clip(-4, 4)
        df["volume_ma_ratio"] = (vol / (vol_ma20 + 1e-9)).clip(0, 10)
        is_up = (c > o).astype(float); is_down = (c < o).astype(float)
        up_vol = (vol * is_up).rolling(20, min_periods=5).sum()
        down_vol = (vol * is_down).rolling(20, min_periods=5).sum()
        df["up_down_volume_ratio"] = (up_vol / (down_vol + 1e-9)).clip(0, 10)
        obv_dir = np.sign(c.diff()).fillna(0)
        obv = (obv_dir * vol).cumsum()
        obv_ma = obv.rolling(20, min_periods=5).mean()
        obv_std = obv.rolling(20, min_periods=5).std()
        df["obv_z"] = ((obv - obv_ma) / (obv_std + 1e-9)).clip(-4, 4)
        range_ma = df["candle_range"].rolling(20, min_periods=5).mean()
        range_std = df["candle_range"].rolling(20, min_periods=5).std()
        range_z = ((df["candle_range"] - range_ma) / (range_std + 1e-9)).clip(-4, 4)
        df["effort_vs_result"] = (df["volume_z"] - range_z).clip(-6, 6)
        return df

    def _swing_points(self, df, lookback=5):
        h, l = df["high"], df["low"]; n = len(df)
        is_sw_high = np.zeros(n, dtype=int); is_sw_low = np.zeros(n, dtype=int)
        for i in range(lookback, n - lookback):
            wh = h.iloc[i - lookback:i + lookback + 1]
            wl = l.iloc[i - lookback:i + lookback + 1]
            if h.iloc[i] == wh.max() and (wh == h.iloc[i]).sum() == 1: is_sw_high[i] = 1
            if l.iloc[i] == wl.min() and (wl == l.iloc[i]).sum() == 1: is_sw_low[i] = 1
        df["swing_high_flag"] = pd.Series(is_sw_high, index=df.index).shift(lookback).fillna(0).astype(int)
        df["swing_low_flag"]  = pd.Series(is_sw_low,  index=df.index).shift(lookback).fillna(0).astype(int)
        df["last_swing_high"] = df["high"].where(df["swing_high_flag"] == 1).ffill()
        df["last_swing_low"]  = df["low"].where(df["swing_low_flag"]  == 1).ffill()
        return df

    def _market_structure(self, df):
        c = df["close"]
        prev_sw_high = df["last_swing_high"].shift(1)
        prev_sw_low  = df["last_swing_low"].shift(1)
        df["bos_up"]   = (c > prev_sw_high).astype(int)
        df["bos_down"] = (c < prev_sw_low).astype(int)
        structure = np.zeros(len(df), dtype=int); cur = 0
        for i in range(len(df)):
            if df["bos_up"].iloc[i] == 1: cur = 1
            elif df["bos_down"].iloc[i] == 1: cur = -1
            structure[i] = cur
        df["market_structure_trend"] = structure
        prev_trend = pd.Series(structure, index=df.index).shift(1).fillna(0)
        df["choch_bullish"] = ((df["bos_up"] == 1) & (prev_trend == -1)).astype(int)
        df["choch_bearish"] = ((df["bos_down"] == 1) & (prev_trend == 1)).astype(int)
        df["dist_to_last_swing_high"] = (df["last_swing_high"] - c) / (c + 1e-9)
        df["dist_to_last_swing_low"]  = (c - df["last_swing_low"]) / (c + 1e-9)
        return df

    def _fair_value_gaps(self, df):
        h, l = df["high"].values, df["low"].values; n = len(df)
        fvg_bull = np.zeros(n); fvg_bear = np.zeros(n)
        fvg_bull_top = np.full(n, np.nan); fvg_bull_bot = np.full(n, np.nan)
        fvg_bear_top = np.full(n, np.nan); fvg_bear_bot = np.full(n, np.nan)
        for i in range(2, n):
            if l[i] > h[i - 2]: fvg_bull[i] = 1; fvg_bull_top[i] = l[i]; fvg_bull_bot[i] = h[i - 2]
            if h[i] < l[i - 2]: fvg_bear[i] = 1; fvg_bear_top[i] = l[i - 2]; fvg_bear_bot[i] = h[i]
        df["fvg_bullish"] = fvg_bull.astype(int); df["fvg_bearish"] = fvg_bear.astype(int)
        lbt = pd.Series(fvg_bull_top, index=df.index).ffill(); lbb = pd.Series(fvg_bull_bot, index=df.index).ffill()
        lrt = pd.Series(fvg_bear_top, index=df.index).ffill(); lrb = pd.Series(fvg_bear_bot, index=df.index).ffill()
        c_s = df["close"]
        bull_range = (lbt - lbb).replace(0, np.nan); bear_range = (lrt - lrb).replace(0, np.nan)
        df["dist_to_bull_fvg"] = (c_s - lbb) / (c_s + 1e-9)
        df["dist_to_bear_fvg"] = (lrt - c_s) / (c_s + 1e-9)
        df["bull_fvg_fill_pct"] = ((lbt - c_s) / bull_range).clip(0, 1).fillna(0)
        df["bear_fvg_fill_pct"] = ((c_s - lrb) / bear_range).clip(0, 1).fillna(0)
        return df

    def _order_blocks(self, df, disp_mult=1.5, max_lookback=6):
        o, c, h, l = df["open"].values, df["close"].values, df["high"].values, df["low"].values
        atr = df["atr"].values; n = len(df)
        bos_up = df["bos_up"].values; bos_down = df["bos_down"].values
        bull_ob_top = np.full(n, np.nan); bull_ob_bot = np.full(n, np.nan)
        bear_ob_top = np.full(n, np.nan); bear_ob_bot = np.full(n, np.nan)
        bull_ob_strength = np.full(n, np.nan); bear_ob_strength = np.full(n, np.nan)
        bull_mitigated = np.zeros(n, dtype=int); bear_mitigated = np.zeros(n, dtype=int)
        bull_breaker = np.zeros(n, dtype=int); bear_breaker = np.zeros(n, dtype=int)
        cur_bull_top = cur_bull_bot = np.nan; cur_bear_top = cur_bear_bot = np.nan
        cur_bull_mitigated = cur_bear_mitigated = cur_bull_broken = cur_bear_broken = False
        for i in range(1, n):
            body = abs(c[i] - o[i])
            is_disp = (not np.isnan(atr[i])) and atr[i] > 0 and body > disp_mult * atr[i]
            if bos_up[i] == 1 and is_disp and c[i] > o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0: break
                    if c[j] < o[j]: cur_bull_top, cur_bull_bot = h[j], l[j]; cur_bull_mitigated = cur_bull_broken = False; break
                    if c[j] > o[j] and back > 1: break
            if bos_down[i] == 1 and is_disp and c[i] < o[i]:
                for back in range(1, max_lookback + 1):
                    j = i - back
                    if j < 0: break
                    if c[j] > o[j]: cur_bear_top, cur_bear_bot = h[j], l[j]; cur_bear_mitigated = cur_bear_broken = False; break
                    if c[j] < o[j] and back > 1: break
            if not np.isnan(cur_bull_bot) and l[i] <= cur_bull_top and not cur_bull_mitigated: cur_bull_mitigated = True
            if not np.isnan(cur_bear_top) and h[i] >= cur_bear_bot and not cur_bear_mitigated: cur_bear_mitigated = True
            if cur_bull_mitigated and not np.isnan(cur_bull_bot) and c[i] < cur_bull_bot: cur_bull_broken = True
            if cur_bear_mitigated and not np.isnan(cur_bear_top) and c[i] > cur_bear_top: cur_bear_broken = True
            bull_ob_top[i], bull_ob_bot[i] = cur_bull_top, cur_bull_bot
            bear_ob_top[i], bear_ob_bot[i] = cur_bear_top, cur_bear_bot
            if not np.isnan(atr[i]) and atr[i] > 0:
                if not np.isnan(cur_bull_top): bull_ob_strength[i] = abs(c[i-1]-o[i-1])/atr[i] if i>0 else np.nan
                if not np.isnan(cur_bear_top): bear_ob_strength[i] = abs(c[i-1]-o[i-1])/atr[i] if i>0 else np.nan
            bull_mitigated[i] = int(cur_bull_mitigated); bear_mitigated[i] = int(cur_bear_mitigated)
            bull_breaker[i] = int(cur_bull_broken); bear_breaker[i] = int(cur_bear_broken)
        c_s = df["close"]
        df["bull_ob_top"] = bull_ob_top; df["bull_ob_bot"] = bull_ob_bot
        df["bear_ob_top"] = bear_ob_top; df["bear_ob_bot"] = bear_ob_bot
        df["bull_ob_strength"] = bull_ob_strength; df["bear_ob_strength"] = bear_ob_strength
        df["bull_ob_mitigated"] = bull_mitigated; df["bear_ob_mitigated"] = bear_mitigated
        df["bull_breaker_block"] = bull_breaker; df["bear_breaker_block"] = bear_breaker
        df["dist_to_bull_ob"] = (c_s - pd.Series(bull_ob_bot, index=df.index)) / (c_s + 1e-9)
        df["dist_to_bear_ob"] = (pd.Series(bear_ob_top, index=df.index) - c_s) / (c_s + 1e-9)
        df["price_inside_bull_ob"] = ((c_s <= pd.Series(bull_ob_top, index=df.index)) & (c_s >= pd.Series(bull_ob_bot, index=df.index)) & (bull_mitigated == 0)).astype(int)
        df["price_inside_bear_ob"] = ((c_s <= pd.Series(bear_ob_top, index=df.index)) & (c_s >= pd.Series(bear_ob_bot, index=df.index)) & (bear_mitigated == 0)).astype(int)
        df["in_mitigation_zone_bull"] = ((c_s <= pd.Series(bull_ob_top, index=df.index)) & (c_s >= pd.Series(bull_ob_bot, index=df.index)) & (bull_mitigated == 1)).astype(int)
        df["in_mitigation_zone_bear"] = ((c_s <= pd.Series(bear_ob_top, index=df.index)) & (c_s >= pd.Series(bear_ob_bot, index=df.index)) & (bear_mitigated == 1)).astype(int)
        bl = pd.Series(np.where(bull_breaker == 1, bull_ob_bot, np.nan), index=df.index).ffill()
        br = pd.Series(np.where(bear_breaker == 1, bear_ob_top, np.nan), index=df.index).ffill()
        df["dist_to_bull_breaker"] = ((c_s - bl) / (c_s + 1e-9)).fillna(0)
        df["dist_to_bear_breaker"] = ((br - c_s) / (c_s + 1e-9)).fillna(0)
        return df

    def _liquidity(self, df, eq_tol=0.0008, sweep_lookback=20):
        h, l, c = df["high"], df["low"], df["close"]
        rh = h.rolling(sweep_lookback).max(); rl = l.rolling(sweep_lookback).min()
        df["eq_highs"] = ((rh - h).abs() / (c + 1e-9) < eq_tol).astype(int)
        df["eq_lows"]  = ((rl - l).abs() / (c + 1e-9) < eq_tol).astype(int)
        prh = rh.shift(1); prl = rl.shift(1)
        df["liquidity_sweep_up"]   = ((h > prh) & (c < prh)).astype(int)
        df["liquidity_sweep_down"] = ((l < prl) & (c > prl)).astype(int)
        df["dist_to_buyside_liquidity"]  = (rh - c) / (c + 1e-9)
        df["dist_to_sellside_liquidity"] = (c - rl) / (c + 1e-9)
        return df

    def _premium_discount(self, df):
        c = df["close"]; sh = df["last_swing_high"]; sl = df["last_swing_low"]
        rng = (sh - sl).replace(0, np.nan)
        pos = (c - sl) / rng
        df["pd_position"]    = pos.clip(0, 1).fillna(0.5)
        df["is_premium"]     = (df["pd_position"] > 0.5).astype(int)
        df["is_discount"]    = (df["pd_position"] <= 0.5).astype(int)
        df["in_ote_bullish"] = ((df["pd_position"] >= 0.21) & (df["pd_position"] <= 0.38)).astype(int)
        df["in_ote_bearish"] = ((df["pd_position"] >= 0.62) & (df["pd_position"] <= 0.79)).astype(int)
        return df

    def _displacement(self, df, mult=1.5):
        body = df["body_size"]; c, o = df["close"], df["open"]
        df["displacement"]         = (body > mult * df["atr"]).astype(int)
        df["displacement_bullish"] = ((df["displacement"] == 1) & (c > o)).astype(int)
        df["displacement_bearish"] = ((df["displacement"] == 1) & (c < o)).astype(int)
        nc = c.shift(-1); no = o.shift(-1)
        df["displacement_confirmed_bull"] = ((df["displacement_bullish"] == 1) & (nc > no) & (nc > c)).astype(int)
        df["displacement_confirmed_bear"] = ((df["displacement_bearish"] == 1) & (nc < no) & (nc < c)).astype(int)
        return df

    def _inducement(self, df, minor_lookback=2, revert_window=3):
        h, l, c = df["high"].values, df["low"].values, df["close"].values; n = len(df)
        is_mh = np.zeros(n, dtype=int); is_ml = np.zeros(n, dtype=int)
        for i in range(minor_lookback, n - minor_lookback):
            wh = h[i-minor_lookback:i+minor_lookback+1]; wl = l[i-minor_lookback:i+minor_lookback+1]
            if h[i] == wh.max() and (wh == h[i]).sum() == 1: is_mh[i] = 1
            if l[i] == wl.min() and (wl == l[i]).sum() == 1: is_ml[i] = 1
        cmh = pd.Series(is_mh, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        cml = pd.Series(is_ml, index=df.index).shift(minor_lookback).fillna(0).astype(int)
        lmh = df["high"].where(cmh == 1).ffill().values; lml = df["low"].where(cml == 1).ffill().values
        ib = np.zeros(n, dtype=int); ie = np.zeros(n, dtype=int)
        for i in range(revert_window, n):
            if not np.isnan(lml[i-revert_window]) and l[i-revert_window:i].min() < lml[i-revert_window] and c[i] > lml[i-revert_window]: ib[i] = 1
            if not np.isnan(lmh[i-revert_window]) and h[i-revert_window:i].max() > lmh[i-revert_window] and c[i] < lmh[i-revert_window]: ie[i] = 1
        df["inducement_bull"] = ib; df["inducement_bear"] = ie
        return df

    def _liquidity_void_raid(self, df, void_atr_mult=2.0, raid_atr_mult=0.5):
        atr_safe = df["atr"].replace(0, np.nan)
        df["liquidity_void"] = (df["candle_range"] > void_atr_mult * df["atr"]).astype(int)
        void_top = df["high"].where(df["liquidity_void"] == 1).ffill()
        void_bot = df["low"].where(df["liquidity_void"] == 1).ffill()
        df["dist_to_liquidity_void"] = ((df["close"] - void_bot) / (df["close"] + 1e-9)).fillna(0)
        uw_atr = (df.get("upper_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        lw_atr = (df.get("lower_wick", pd.Series(0, index=df.index)) / atr_safe).fillna(0)
        df["liquidity_raid_up"]   = ((df.get("liquidity_sweep_up", 0) == 1) & (uw_atr > raid_atr_mult)).astype(int)
        df["liquidity_raid_down"] = ((df.get("liquidity_sweep_down", 0) == 1) & (lw_atr > raid_atr_mult)).astype(int)
        return df

    def _session_momentum(self, df):
        df["_date_only"] = df["datetime"].dt.date
        df["_session_id"] = (
            df["_date_only"].astype(str) + "_" +
            np.where(df["is_asia"] == 1, "asia",
            np.where(df["is_london"] == 1, "london",
            np.where(df["is_ny"] == 1, "ny", "other")))
        )
        so = df.groupby("_session_id")["open"].transform("first")
        df["session_momentum"]     = (df["close"] - so) / (so + 1e-9)
        df["session_momentum_atr"] = ((df["close"] - so) / (df["atr"].replace(0, np.nan) + 1e-9)).fillna(0)
        df.drop(columns=["_date_only", "_session_id"], inplace=True)
        return df

    def _confluence_score(self, df):
        _g = lambda col, default=0: df[col] if col in df.columns else default
        df["ict_confluence_bull"] = (
            0.16 * _g("fvg_bullish")
            + 0.20 * _g("price_inside_bull_ob")
            + 0.10 * pd.Series(_g("bull_ob_strength", pd.Series(0, index=df.index))).fillna(0).clip(0,5)/5
            + 0.12 * _g("in_ote_bullish")
            + 0.08 * (1 - _g("pd_position", pd.Series(0.5, index=df.index))).clip(0,1)
            + 0.13 * (_g("displacement_confirmed_bull", _g("displacement_bullish")) * _g("bos_up"))
            + 0.10 * _g("liquidity_sweep_down")
            + 0.06 * _g("choch_bullish")
            + 0.08 * _g("inducement_bull")
            + 0.05 * _g("liquidity_raid_down")
            + 0.04 * _g("in_mitigation_zone_bull")
        ).clip(0, 1.5)
        df["ict_confluence_bear"] = (
            0.16 * _g("fvg_bearish")
            + 0.20 * _g("price_inside_bear_ob")
            + 0.10 * pd.Series(_g("bear_ob_strength", pd.Series(0, index=df.index))).fillna(0).clip(0,5)/5
            + 0.12 * _g("in_ote_bearish")
            + 0.08 * pd.Series(_g("pd_position", pd.Series(0.5, index=df.index))).clip(0,1)
            + 0.13 * (_g("displacement_confirmed_bear", _g("displacement_bearish")) * _g("bos_down"))
            + 0.10 * _g("liquidity_sweep_up")
            + 0.06 * _g("choch_bearish")
            + 0.08 * _g("inducement_bear")
            + 0.05 * _g("liquidity_raid_up")
            + 0.04 * _g("in_mitigation_zone_bear")
        ).clip(0, 1.5)
        df["ict_confluence_net"] = df["ict_confluence_bull"] - df["ict_confluence_bear"]
        df["ict_high_quality_bull"] = (df["ict_confluence_bull"] >= 0.6).astype(int)
        df["ict_high_quality_bear"] = (df["ict_confluence_bear"] >= 0.6).astype(int)
        return df


# ══════════════════════════════════════════════════════════════
# ⑧¾  SMC FEATURE ENGINEER (live inference only)
#     Same architecture as ICT but with SMC-specific confluence
# ══════════════════════════════════════════════════════════════
class SMCFeatureEngineerLive(ICTFeatureEngineerLive):
    """
    SMC shares the same base features as ICT (BOS, CHoCH, OB, FVG,
    liquidity, premium/discount, displacement, inducement) but uses
    a distinct confluence scoring formula (SMC Liquidity Draw Model).
    The pkl files were trained with SMCFeatureEngineer which has the
    same structure — this class mirrors it for live inference.
    """

    def _confluence_score(self, df):
        """SMC confluence — same concept, different weights / naming."""
        _g = lambda col, default=0: df[col] if col in df.columns else default

        has_vol = "volume_z" in df.columns
        vol_confirm_bull = (
            (_g("volume_z", pd.Series(0, index=df.index)) > 1.0).astype(int)
            if has_vol else 0
        )
        vol_confirm_bear = vol_confirm_bull  # same volume spike logic

        df["smc_confluence_bull"] = (
            0.15 * _g("fvg_bullish")
            + 0.18 * _g("price_inside_bull_ob")
            + 0.10 * pd.Series(_g("bull_ob_strength", pd.Series(0, index=df.index))).fillna(0).clip(0,5)/5
            + 0.10 * _g("in_ote_bullish")
            + 0.08 * (1 - _g("pd_position", pd.Series(0.5, index=df.index))).clip(0,1)
            + 0.12 * (_g("displacement_confirmed_bull", _g("displacement_bullish")) * _g("bos_up"))
            + 0.10 * _g("liquidity_sweep_down")
            + 0.06 * _g("choch_bullish")
            + 0.06 * _g("inducement_bull")
            + 0.04 * _g("liquidity_raid_down")
            + 0.04 * _g("in_mitigation_zone_bull")
            + 0.05 * vol_confirm_bull
        ).clip(0, 1.5)
        df["smc_confluence_bear"] = (
            0.15 * _g("fvg_bearish")
            + 0.18 * _g("price_inside_bear_ob")
            + 0.10 * pd.Series(_g("bear_ob_strength", pd.Series(0, index=df.index))).fillna(0).clip(0,5)/5
            + 0.10 * _g("in_ote_bearish")
            + 0.08 * pd.Series(_g("pd_position", pd.Series(0.5, index=df.index))).clip(0,1)
            + 0.12 * (_g("displacement_confirmed_bear", _g("displacement_bearish")) * _g("bos_down"))
            + 0.10 * _g("liquidity_sweep_up")
            + 0.06 * _g("choch_bearish")
            + 0.06 * _g("inducement_bear")
            + 0.04 * _g("liquidity_raid_up")
            + 0.04 * _g("in_mitigation_zone_bear")
            + 0.05 * vol_confirm_bear
        ).clip(0, 1.5)
        df["smc_confluence_net"] = df["smc_confluence_bull"] - df["smc_confluence_bear"]
        df["smc_high_quality_bull"] = (df["smc_confluence_bull"] >= 0.6).astype(int)
        df["smc_high_quality_bear"] = (df["smc_confluence_bear"] >= 0.6).astype(int)

        # Also add ict_confluence columns as aliases (pkl may reference either)
        df["ict_confluence_bull"] = df["smc_confluence_bull"]
        df["ict_confluence_bear"] = df["smc_confluence_bear"]
        df["ict_confluence_net"]  = df["smc_confluence_net"]
        df["ict_high_quality_bull"] = df["smc_high_quality_bull"]
        df["ict_high_quality_bear"] = df["smc_high_quality_bear"]
        return df




# ══════════════════════════════════════════════════════════════
# ⑦c  HELPERS FOR MULTI-SYMBOL FEATURE ENGINEERS
# ══════════════════════════════════════════════════════════════

def leg_ratio(a, b):
    """Used by Classic pattern engineers (harmonic / elliott)."""
    return abs(b) / abs(a) if abs(a) > 1e-9 else 0.0


class ReferenceDataFetcher:
    """
    Fetches BTC (and ETH) reference series with a small in-memory TTL cache
    so ICT/SMC ratio features don't hammer TwelveData on every /signal call.

    Used by ETH ICT/SMC (needs BTC), SOL ICT/SMC (needs BTC).
    """
    _TTL_SECONDS = 60          # 60s cache — recent enough for trading, cheap enough for API budget
    _CACHE = {}                # {(symbol, interval, outputsize): (timestamp, DataFrame)}

    def __init__(self, fetcher):
        self.fetcher = fetcher

    def get_daily(self, ref_symbol="BTC/USD", outputsize=400):
        """Returns a DataFrame with columns ['datetime', 'btc_close'] (or 'eth_close')."""
        import time
        key = (ref_symbol, "1d", outputsize)
        now = time.time()
        cached = self._CACHE.get(key)
        if cached and (now - cached[0] < self._TTL_SECONDS):
            return cached[1]
        try:
            df = self.fetcher.fetch("1d", symbol=ref_symbol)
            close_col = "btc_close" if ref_symbol.startswith("BTC") else "eth_close"
            out = df[["datetime", "close"]].rename(columns={"close": close_col})
            self._CACHE[key] = (now, out)
            return out
        except Exception as e:
            logger.warning(f"ReferenceDataFetcher: failed to fetch {ref_symbol}: {e}")
            return None


class HTFDataFetcher:
    """
    Fetches Higher-TimeFrame candles (for Classic HTF trend features) with
    the same 60s TTL cache. Currently only Classic uses this; ICT/SMC compute
    HTF context internally from LTF via multi-timeframe merges.
    """
    _TTL_SECONDS = 60
    _CACHE = {}

    def __init__(self, fetcher):
        self.fetcher = fetcher

    def get(self, symbol, interval, outputsize=400):
        import time
        key = (symbol, interval, outputsize)
        now = time.time()
        cached = self._CACHE.get(key)
        if cached and (now - cached[0] < self._TTL_SECONDS):
            return cached[1]
        try:
            df = self.fetcher.fetch(interval, symbol=symbol)
            self._CACHE[key] = (now, df)
            return df
        except Exception as e:
            logger.warning(f"HTFDataFetcher: failed to fetch {symbol} {interval}: {e}")
            return None


# Map HTF resample rule → TwelveData interval string (for HTFDataFetcher pre-fetch)
HTF_RULE_TO_INTERVAL = {
    "5min": "5min", "15min": "15min", "45min": "45min",
    "30min": "30min", "1H": "1h", "2H": "2h", "4H": "4h",
    "1D": "1day", "1W": "1week", "W-MON": "1week",
}


# ══════════════════════════════════════════════════════════════# ⑦d  PER-SYMBOL CLASSIC / ICT / SMC FEATURE ENGINEERS# ══════════════════════════════════════════════════════════════# These are EXACT copies of the training FE classes from the# ETH_Classic / SOL_Classic / ETH_ICT / SOL_ICT / ETH_smc / SOL_smc# notebooks, with a `.build(df, config)` alias appended so the# SignalEngine can call them uniformly.# ══════════════════════════════════════════════════════════════

class ETHClassicFeatureEngineerLive:
    def __init__(self):
        self.scaler          = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted   = False

    def add_base_features(self, df):
        df = df.copy()
        c, h, l, o, v = df['close'], df['high'], df['low'], df['open'], df['volume']
        n = len(df)
        p14  = min(14, max(3, n // 6))
        p20  = min(20, max(4, n // 5))
        p50  = min(50, max(5, n // 4))
        p200 = min(200, max(10, n // 2))

        df['ema_20']  = c.ewm(span=p20,  adjust=False).mean()
        df['ema_50']  = c.ewm(span=p50,  adjust=False).mean()
        df['ema_200'] = c.ewm(span=p200, adjust=False).mean()
        df['trend']   = np.sign(df['ema_20'] - df['ema_50'])
        df['ema_21']  = c.ewm(span=min(21, max(4, n // 5)), adjust=False).mean()
        df['ema_55']  = c.ewm(span=min(55, max(6, n // 4)), adjust=False).mean()
        df['ema_21_55_cross'] = np.sign(df['ema_21'] - df['ema_55'])

        # ★ v7.0: Bull/Bear market indicator
        df['bull_market'] = ((c > df['ema_200']) & (df['ema_50'] > df['ema_200'])).astype(float)
        df['bear_market'] = ((c < df['ema_200']) & (df['ema_50'] < df['ema_200'])).astype(float)

        tr = pd.concat([
            h - l,
            (h - c.shift(1)).abs(),
            (l - c.shift(1)).abs()
        ], axis=1).max(axis=1)
        df['atr']     = tr.rolling(p14).mean()
        df['atr_pct'] = df['atr'] / (c + 1e-9)

        delta = c.diff()
        ag = delta.clip(lower=0).rolling(p14).mean()
        al = (-delta.clip(upper=0)).rolling(p14).mean().clip(lower=1e-9)
        df['rsi'] = 100 - (100 / (1 + ag / al))

        df['rsi_slope']   = df['rsi'].diff(min(5, max(1, n // 20)))
        df['price_slope'] = c.pct_change(min(5, max(1, n // 20)))
        df['rsi_divergence'] = np.where(
            (df['rsi_slope'] > 0) & (df['price_slope'] < 0), 1.0,
            np.where((df['rsi_slope'] < 0) & (df['price_slope'] > 0), -1.0, 0.0)
        )

        ema12 = c.ewm(span=min(12, max(3, n // 8)), adjust=False).mean()
        ema26 = c.ewm(span=min(26, max(5, n // 5)), adjust=False).mean()
        df['macd']      = ema12 - ema26
        df['macd_sig']  = df['macd'].ewm(span=min(9, max(3, n // 10)), adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_sig']

        sma20 = c.rolling(p20).mean()
        std20 = c.rolling(p20).std()
        df['bb_upper'] = sma20 + 2 * std20
        df['bb_lower'] = sma20 - 2 * std20
        df['bb_pctb']  = (c - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-9)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / (sma20 + 1e-9)

        kc_mid  = c.ewm(span=p20, adjust=False).mean()
        kc_mult = 1.5
        df['kc_upper']   = kc_mid + kc_mult * df['atr']
        df['kc_lower']   = kc_mid - kc_mult * df['atr']
        df['kc_squeeze'] = (df['bb_upper'] < df['kc_upper']).astype(float)

        typ_p  = (h + l + c) / 3
        raw_mf = typ_p * v
        mf_dir = np.where(typ_p > typ_p.shift(1), 1, -1)
        pos_mf = (raw_mf * (mf_dir > 0)).rolling(p14).sum()
        neg_mf = (raw_mf * (mf_dir < 0)).rolling(p14).sum()
        mfr    = pos_mf / (neg_mf + 1e-9)
        df['mfi'] = 100 - (100 / (1 + mfr))

        rsi_min = df['rsi'].rolling(p14).min()
        rsi_max = df['rsi'].rolling(p14).max()
        df['stoch_rsi']   = (df['rsi'] - rsi_min) / (rsi_max - rsi_min + 1e-9)
        df['stoch_rsi_k'] = df['stoch_rsi'].rolling(min(3, max(1, n // 20))).mean()
        df['stoch_rsi_d'] = df['stoch_rsi_k'].rolling(min(3, max(1, n // 20))).mean()

        vwap_window = min(48, max(5, n // 6))
        vol_ma_s    = v.rolling(p20).mean().shift(1).fillna(v.rolling(p20).mean())
        df['vol_ratio'] = v / (vol_ma_s + 1e-9)
        df['vol_surge'] = (df['vol_ratio'] > 2.5).astype(float)
        df['vol_ema']   = v.ewm(span=p20, adjust=False).mean()
        df['vol_trend'] = np.sign(df['vol_ema'].diff(min(5, max(1, n // 20))))

        tp_vwap    = (h + l + c) / 3
        df['vwap'] = ((tp_vwap * v).rolling(vwap_window, min_periods=1).sum()
                     / (v.rolling(vwap_window, min_periods=1).sum() + 1e-9))
        df['dist_vwap'] = (c - df['vwap']) / (df['atr'] + 1e-9)

        obv = (np.sign(c.diff()) * v).fillna(0).cumsum()
        s5  = min(5, max(1, n // 15))
        df['obv_slope']      = obv.diff(s5) / (obv.shift(s5).abs() + 1e-9)
        df['obv_slope_norm'] = df['obv_slope'] / (df['obv_slope'].rolling(p20).std() + 1e-9)

        df['returns']    = c.pct_change()
        df['volatility'] = df['returns'].rolling(p20).std()
        df['body_pct']   = (c - o).abs() / (h - l + 1e-9)
        df['upper_wick'] = (h - c.clip(upper=o)) / (h - l + 1e-9)
        df['lower_wick'] = (c.clip(lower=o) - l) / (h - l + 1e-9)
        df['body_size_ma'] = df['body_pct'].rolling(10).mean()
        df['wick_ratio']   = (df['upper_wick'] + df['lower_wick']) / (df['body_pct'] + 1e-9)

        df['hour']     = df['datetime'].dt.hour
        df['dow']      = df['datetime'].dt.dayofweek
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

        df['is_us']     = ((df['hour'] >= 13) & (df['hour'] <= 21)).astype(float)
        df['is_asia']   = ((df['hour'] >= 0)  & (df['hour'] <= 8)).astype(float)
        df['is_europe'] = ((df['hour'] >= 7)  & (df['hour'] <= 15)).astype(float)
        df['is_overlap_us_eu'] = ((df['hour'] >= 13) & (df['hour'] <= 15)).astype(float)
        df['is_monday']  = (df['dow'] == 0).astype(float)
        df['is_friday']  = (df['dow'] == 4).astype(float)
        df['is_weekend'] = (df['dow'] >= 5).astype(float)

        sr_window = min(50, max(5, n // 4))
        res_s = h.shift(1).rolling(sr_window, min_periods=1).max()
        sup_s = l.shift(1).rolling(sr_window, min_periods=1).min()
        df['dist_to_resistance'] = (res_s - c) / (df['atr'] + 1e-9)
        df['dist_to_support']    = (c - sup_s) / (df['atr'] + 1e-9)
        df['near_breakout']      = (
            (df['dist_to_resistance'] < 1.5) | (df['dist_to_support'] < 1.5)
        ).astype(float)
        df['sr_position'] = (c - sup_s) / (res_s - sup_s + 1e-9)

        vol_rank = df['atr_pct'].rolling(min(100, max(10, n // 3)), min_periods=5).rank(pct=True)
        df['vol_regime_eth'] = np.select(
            [vol_rank < 0.33, vol_rank > 0.66], [0, 2], default=1
        )

        df['funding_proxy'] = df['vol_ratio'] * df['atr_pct'] * np.sign(df['returns'])
        df['momentum_7']    = c.pct_change(min(7,  max(1, n // 15)))
        df['momentum_14']   = c.pct_change(min(14, max(2, n // 12)))
        df['momentum_30']   = c.pct_change(min(30, max(3, n // 10)))

        df['higher_high'] = ((h > h.shift(1)) & (l > l.shift(1))).astype(float)
        df['lower_low']   = ((h < h.shift(1)) & (l < l.shift(1))).astype(float)
        df['inside_bar']  = ((h <= h.shift(1)) & (l >= l.shift(1))).astype(float)
        df['outside_bar'] = ((h > h.shift(1)) & (l < l.shift(1))).astype(float)
        df['hh_count']    = df['higher_high'].rolling(5).sum()
        df['ll_count']    = df['lower_low'].rolling(5).sum()

        # ★ v7.0: market structure score
        df['market_structure_score'] = (
            (df['hh_count'] - df['ll_count']) / 5.0
        ).clip(-1, 1)


        # ═══════════════════════════════════════════════════════════════════
        # ★ ETH-SPECIFIC FEATURES — ميزات مصممة خصيصاً لسلوك ETH
        # ═══════════════════════════════════════════════════════════════════

        # 1) US session strength — ETH يتحرك بقوة في الجلسة الأمريكية (DeFi/CEXs)
        us_session = ((df['hour'] >= 13) & (df['hour'] <= 21)).astype(float)
        df['us_session_strength'] = (
            us_session * df['vol_ratio'] * df['atr_pct'].fillna(0)
        )

        # 2) Weekend low-liquidity flag — ETH يقل نشاطه أقل من BTC في الويكند
        df['weekend_low_liq'] = (df['dow'] >= 5).astype(float) * df['vol_ratio']

        # 3) Close position in last-20 range — ETH يميل للاختراقات القوية
        rr20_h = h.rolling(20, min_periods=3).max()
        rr20_l = l.rolling(20, min_periods=3).min()
        df['close_to_range_20'] = (c - rr20_l) / (rr20_h - rr20_l + 1e-9)

        # 4) Volatility of volatility — ETH volatility بتتكتل بشكل واضح
        vol_20 = df['atr_pct'].rolling(20, min_periods=5).std()
        df['vol_of_vol'] = vol_20
        df['vol_of_vol_ratio'] = vol_20 / (vol_20.rolling(50, min_periods=10).mean() + 1e-9)

        # 5) Volatility regime shift — إشارة تغير النظام
        df['vol_regime_shift'] = np.sign(vol_20.diff(5).fillna(0))

        # 6) Breakout intensity — كم قوي الاختراق فوق/تحت آخر 20 شمعة
        df['breakout_up_intensity'] = ((c - h.shift(1).rolling(20, min_periods=3).max())
                                        / (df['atr'] + 1e-9)).clip(-5, 5)
        df['breakout_dn_intensity'] = ((l.shift(1).rolling(20, min_periods=3).min() - c)
                                        / (df['atr'] + 1e-9)).clip(-5, 5)
        df['breakout_signal'] = (
            (df['breakout_up_intensity'] > 0.3).astype(float)
            - (df['breakout_dn_intensity'] > 0.3).astype(float)
        )

        # 7) Range compression → expansion (ETH يعمل consolidation طويل ثم انفجار)
        bb_width_ma = df['bb_width'].rolling(30, min_periods=5).mean()
        df['range_compression'] = (df['bb_width'] < bb_width_ma * 0.7).astype(float)
        df['range_expansion_signal'] = (
            df['range_compression'].shift(1).fillna(0)
            * (df['bb_width'] > bb_width_ma).astype(float)
        )

        # 8) Momentum persistence — كم شمعة متتالية في نفس الاتجاه
        ret_sign = np.sign(df['returns'].fillna(0))
        df['momentum_persistence_10'] = ret_sign.rolling(10, min_periods=3).sum() / 10.0

        # 9) Direction streak — عداد الشموع المتتالية في نفس الاتجاه
        streak = (ret_sign != ret_sign.shift(1)).cumsum()
        df['direction_streak'] = (ret_sign.groupby(streak).cumcount() + 1) * ret_sign

        # 10) Close position within candle — قوة الإغلاق
        df['close_pos_in_candle'] = (c - l) / (h - l + 1e-9)

        # 11) Rolling Sharpe (10) — جودة الحركة الأخيرة
        r10_mean = df['returns'].rolling(10, min_periods=3).mean()
        r10_std  = df['returns'].rolling(10, min_periods=3).std()
        df['rolling_sharpe_10'] = (r10_mean / (r10_std + 1e-9)) * np.sqrt(10)

        # 12) ATR-normalized returns (returns/atr — يقارن الحركة بالتقلب)
        df['atr_norm_return_5']  = df['returns'].rolling(5,  min_periods=2).sum() / (df['atr_pct'] + 1e-9)
        df['atr_norm_return_10'] = df['returns'].rolling(10, min_periods=3).sum() / (df['atr_pct'] + 1e-9)

        # 13) Swing intensity — قوة السوينج (HH/LL) على 10 شموع
        df['hh_intensity_10']  = df['higher_high'].rolling(10, min_periods=3).sum() / 10.0
        df['ll_intensity_10']  = df['lower_low'].rolling(10, min_periods=3).sum() / 10.0
        df['swing_pressure']   = df['hh_intensity_10'] - df['ll_intensity_10']

        # 14) ETH funding-proxy مُحسَّن — يميز بين ضغط الشراء والبيع
        df['funding_proxy_v2'] = (
            (df['volume'] * np.sign(df['returns']))
            .rolling(20, min_periods=5).sum()
            / (df['volume'].rolling(20, min_periods=5).sum() + 1e-9)
        )

        # 15) Multi-timeframe alignment score (ETH يميل للتوافق)
        df['mtf_align_score'] = (
            np.sign(df['returns'].rolling(5, min_periods=2).mean().fillna(0))
            * np.sign(df['returns'].rolling(20, min_periods=5).mean().fillna(0))
        )
        # ═══════════════════════════════════════════════════════════════════

        return df

    def add_htf_trend(self, df, htf_resample=None):
        df = df.copy()
        htf_cols = ['htf_trend', 'htf_ema_slope', 'htf_rsi', 'htf_above_ema200',
                    'htf_volatility', 'htf_dist_ema20']
        for col in htf_cols:
            df[col] = 0.0
        if htf_resample is None:
            return df
        try:
            df_s = df.sort_values('datetime').reset_index(drop=True)
            df_s['datetime'] = pd.to_datetime(df_s['datetime'])
            htf = (df_s.set_index('datetime')
                   .resample(htf_resample)
                   .agg({'open': 'first', 'high': 'max',
                         'low': 'min', 'close': 'last', 'volume': 'sum'})
                   .dropna())
            if len(htf) < 5:
                return df
            htf = htf.reset_index()
            if 'datetime' not in htf.columns:
                htf = htf.rename(columns={htf.columns[0]: 'datetime'})
            htf['datetime'] = pd.to_datetime(htf['datetime'])
            c_h = htf['close']
            nh  = len(htf)
            sp20  = min(20,  max(4, nh // 5))
            sp50  = min(50,  max(5, nh // 4))
            sp200 = min(200, max(10, nh // 2))
            htf['e20']  = c_h.ewm(span=sp20,  adjust=False).mean()
            htf['e50']  = c_h.ewm(span=sp50,  adjust=False).mean()
            htf['e200'] = c_h.ewm(span=sp200, adjust=False).mean()
            htf['htf_trend']        = np.sign(htf['e50'] - htf['e200'])
            htf['htf_ema_slope']    = htf['e50'].diff(min(3, max(1, nh // 15))) / (htf['e50'].shift(3) + 1e-9)
            htf['htf_above_ema200'] = (c_h > htf['e200']).astype(float)
            htf['htf_dist_ema20']   = (c_h - htf['e20']) / (c_h.rolling(sp20).std() + 1e-9)
            htf['htf_volatility']   = c_h.pct_change().rolling(sp20).std()
            p14h = min(14, max(3, nh // 6))
            d    = c_h.diff()
            g    = d.clip(lower=0).rolling(p14h).mean()
            ls   = (-d.clip(upper=0)).rolling(p14h).mean().clip(lower=1e-9)
            htf['htf_rsi'] = 100 - (100 / (1 + g / ls))
            slim = htf[['datetime'] + htf_cols].copy().sort_values('datetime').reset_index(drop=True)
            merged = pd.merge_asof(df_s, slim, on='datetime', direction='backward')
            for col in htf_cols:
                if col in merged.columns:
                    df_s[col] = merged[col].fillna(0).values
            for col in htf_cols:
                df[col] = df_s[col].fillna(0).values
        except Exception as e:
            logging.warning(f"HTF error: {e}")
        return df

    def add_regime_features(self, df):
        df = df.copy()
        n  = len(df)
        if HAS_TALIB:
            try:
                df['adx'] = _talib.ADX(
                    df['high'].values, df['low'].values,
                    df['close'].values, timeperiod=14
                )
            except Exception:
                df['adx'] = (df['atr'] / (df['close'] + 1e-9) * 500).clip(0, 100)
        else:
            df['adx'] = (df['atr'] / (df['close'] + 1e-9) * 500).clip(0, 100)

        vol_win  = min(100, max(10, n // 3))
        atr_rank = df['atr'].rolling(vol_win, min_periods=5).rank(pct=True)
        df['volatility_regime'] = np.select(
            [atr_rank < 0.33, atr_rank > 0.66], [0, 2], default=1
        )
        df['trend_strength']  = df['adx'] / 50.0
        df['market_regime']   = (df['adx'] > 20).astype(float)
        df['year_in_cycle']   = (df['datetime'].dt.year - 2012) % 4
        df['cycle_phase']     = df['year_in_cycle'] / 4.0

        df['strong_trend']    = (df['adx'] > 30).astype(float)
        df['ranging_market']  = (df['adx'] < 15).astype(float)
        return df

    def add_order_flow(self, df):
        df = df.copy()
        n       = len(df)
        cmf_win = min(21, max(5, n // 8))
        mfv = (
            ((df['close'] - df['low']) - (df['high'] - df['close']))
            / (df['high'] - df['low'] + 1e-9)
            * df['volume']
        )
        df['cmf'] = (mfv.rolling(cmf_win).sum()
                    / (df['volume'].rolling(cmf_win).sum() + 1e-9))

        buy_vol  = df['volume'] * ((df['close'] - df['low'])  / (df['high'] - df['low'] + 1e-9))
        sell_vol = df['volume'] * ((df['high'] - df['close']) / (df['high'] - df['low'] + 1e-9))
        df['cvd_proxy'] = (buy_vol - sell_vol).rolling(cmf_win).sum()
        df['cvd_slope'] = df['cvd_proxy'].diff(min(5, max(1, n // 15)))
        df['cvd_norm']  = df['cvd_proxy'] / (df['volume'].rolling(cmf_win).sum() + 1e-9)
        return df

    # ══════════════════════════════════════════════════════════
    # CLASSIC PATTERNS
    # ══════════════════════════════════════════════════════════
    def detect_classic_patterns(self, df, window=20, zigzag_pct=0.01,
                                 max_age=20, confirmation_bars=3):
        df = df.copy()
        n  = len(df)
        hi = df['high'].values
        lo = df['low'].values
        cl = df['close'].values
        vl = df['volume'].values

        cols = [
            'hs_pattern', 'hs_direction', 'hs_strength', 'hs_valid',
            'double_pattern', 'double_direction', 'double_strength', 'double_valid',
            'triple_pattern', 'triple_direction', 'triple_strength', 'triple_valid',
            'triangle_pattern', 'triangle_direction', 'triangle_strength',
            'flag_pattern', 'flag_direction', 'flag_strength',
            'wedge_pattern', 'wedge_direction', 'wedge_strength',
            'channel_pattern', 'channel_direction', 'channel_strength',
            'cup_handle_pattern', 'cup_handle_strength', 'cup_handle_valid',
            'rectangle_pattern', 'rectangle_direction', 'rectangle_strength',
            'pattern_age', 'pattern_volume_confirm'
        ]
        for col in cols:
            df[col] = 0.0

        vol_s  = pd.Series(vl)
        vol_ma = (vol_s.rolling(20, min_periods=3).mean()
                  .shift(1)
                  .fillna(vol_s.rolling(20, min_periods=3).mean())
                  .values)
        atr_v  = df['atr'].values

        hi_idx, lo_idx = zigzag_swings_non_repaint(
            df['high'], df['low'],
            pct_thresh=zigzag_pct, confirmation_bars=confirmation_bars
        )
        swings = sorted(
            [{'idx': i, 'price': hi[i], 'type': 'H'} for i in hi_idx]
            + [{'idx': i, 'price': lo[i], 'type': 'L'} for i in lo_idx],
            key=lambda x: x['idx']
        )

        for si in range(2, len(swings)):
            pts    = swings[:si + 1]
            i      = pts[-1]['idx']
            if i >= n or i + 1 >= n:
                continue
            a      = max(atr_v[i], 1e-9)
            types  = [p['type'] for p in pts]
            prices = [p['price'] for p in pts]
            vc     = float(vl[i] / (vol_ma[i] + 1e-9) > 2.0)

            if len(pts) >= 5:
                t5 = types[-5:]; p5 = prices[-5:]
                if t5 == ['H', 'L', 'H', 'L', 'H']:
                    sh_l, neck_l, head, neck_r, sh_r = p5
                    neck = (neck_l + neck_r) / 2
                    if head > sh_l * 1.008 and head > sh_r * 1.008:
                        s = min(1.0, (head - max(sh_l, sh_r)) / (a * 3)) * (1.4 if vc else 0.7)
                        df.at[i, 'hs_pattern']   = 1.0
                        df.at[i, 'hs_direction'] = -1.0
                        df.at[i, 'hs_strength']  = min(1.0, s)
                        df.at[i, 'hs_valid']     = float(cl[i] < neck)
                elif t5 == ['L', 'H', 'L', 'H', 'L']:
                    sh_l, neck_l, head, neck_r, sh_r = p5
                    neck = (neck_l + neck_r) / 2
                    if head < sh_l * 0.992 and head < sh_r * 0.992:
                        s = min(1.0, (min(sh_l, sh_r) - head) / (a * 3)) * (1.4 if vc else 0.7)
                        df.at[i, 'hs_pattern']   = 1.0
                        df.at[i, 'hs_direction'] = 1.0
                        df.at[i, 'hs_strength']  = min(1.0, s)
                        df.at[i, 'hs_valid']     = float(cl[i] > neck)

            if len(pts) >= 3:
                t3 = types[-3:]; p3 = prices[-3:]
                if t3 == ['H', 'L', 'H']:
                    h1, valley, h2 = p3
                    if abs(h1 - h2) / a < 2.0:
                        s = (1.0 - abs(h1 - h2) / (a * 2.0 + 1e-9)) * (1.3 if vc else 0.7)
                        df.at[i, 'double_pattern']   = 1.0
                        df.at[i, 'double_direction'] = -1.0
                        df.at[i, 'double_strength']  = min(1.0, s)
                        df.at[i, 'double_valid']     = float(cl[i] < valley)
                elif t3 == ['L', 'H', 'L']:
                    l1, peak, l2 = p3
                    if abs(l1 - l2) / a < 2.0:
                        s = (1.0 - abs(l1 - l2) / (a * 2.0 + 1e-9)) * (1.3 if vc else 0.7)
                        df.at[i, 'double_pattern']   = 1.0
                        df.at[i, 'double_direction'] = 1.0
                        df.at[i, 'double_strength']  = min(1.0, s)
                        df.at[i, 'double_valid']     = float(cl[i] > peak)

            if len(pts) >= 5:
                t5 = types[-5:]; p5 = prices[-5:]
                if t5 == ['H', 'L', 'H', 'L', 'H']:
                    h1, v1, h2, v2, h3 = p5
                    if abs(h1 - h2) / a < 2.0 and abs(h2 - h3) / a < 2.0:
                        neck = min(v1, v2)
                        s = max(0.0, 1.0 - (abs(h1 - h2) + abs(h2 - h3)) / (a * 4)) * (1.3 if vc else 0.7)
                        df.at[i, 'triple_pattern']   = 1.0
                        df.at[i, 'triple_direction'] = -1.0
                        df.at[i, 'triple_strength']  = min(1.0, s)
                        df.at[i, 'triple_valid']     = float(cl[i] < neck)
                elif t5 == ['L', 'H', 'L', 'H', 'L']:
                    l1, p1, l2, p2, l3 = p5
                    if abs(l1 - l2) / a < 2.0 and abs(l2 - l3) / a < 2.0:
                        neck = max(p1, p2)
                        s = max(0.0, 1.0 - (abs(l1 - l2) + abs(l2 - l3)) / (a * 4)) * (1.3 if vc else 0.7)
                        df.at[i, 'triple_pattern']   = 1.0
                        df.at[i, 'triple_direction'] = 1.0
                        df.at[i, 'triple_strength']  = min(1.0, s)
                        df.at[i, 'triple_valid']     = float(cl[i] > neck)

            lh2 = [p for p in pts if p['type'] == 'H'][-2:]
            ll2 = [p for p in pts if p['type'] == 'L'][-2:]
            if len(lh2) == 2 and len(ll2) == 2:
                h_dx = max(1, lh2[-1]['idx'] - lh2[-2]['idx'])
                l_dx = max(1, ll2[-1]['idx'] - ll2[-2]['idx'])
                h_sl = (lh2[-1]['price'] - lh2[-2]['price']) / h_dx
                l_sl = (ll2[-1]['price'] - ll2[-2]['price']) / l_dx
                if h_sl < -1e-6 and l_sl > 1e-6:
                    df.at[i, 'triangle_pattern']   = 1.0
                    df.at[i, 'triangle_direction'] = 0.0
                    df.at[i, 'triangle_strength']  = 0.7 * (1.2 if vc else 0.8)
                elif abs(h_sl) < 1e-6 and l_sl > 1e-6:
                    df.at[i, 'triangle_pattern']   = 1.0
                    df.at[i, 'triangle_direction'] = 1.0
                    df.at[i, 'triangle_strength']  = 0.80 * (1.3 if vc else 0.7)
                elif h_sl < -1e-6 and abs(l_sl) < 1e-6:
                    df.at[i, 'triangle_pattern']   = 1.0
                    df.at[i, 'triangle_direction'] = -1.0
                    df.at[i, 'triangle_strength']  = 0.80 * (1.3 if vc else 0.7)
                elif h_sl > 1e-6 and l_sl > 1e-6 and l_sl > h_sl:
                    df.at[i, 'wedge_pattern']   = 1.0
                    df.at[i, 'wedge_direction'] = -1.0
                    df.at[i, 'wedge_strength']  = min(1.0, abs(l_sl - h_sl) / a * 100 * (1.3 if vc else 0.7))
                elif h_sl < -1e-6 and l_sl < -1e-6 and l_sl > h_sl:
                    df.at[i, 'wedge_pattern']   = 1.0
                    df.at[i, 'wedge_direction'] = 1.0
                    df.at[i, 'wedge_strength']  = min(1.0, abs(h_sl - l_sl) / a * 100 * (1.3 if vc else 0.7))
                sd = abs(h_sl - l_sl) / a
                if (sd < 0.3
                        and df.at[i, 'triangle_pattern'] == 0
                        and df.at[i, 'wedge_pattern'] == 0):
                    df.at[i, 'channel_pattern']   = 1.0
                    df.at[i, 'channel_direction'] = (1.0 if h_sl > 0 else (-1.0 if h_sl < 0 else 0.0))
                    df.at[i, 'channel_strength']  = max(0.0, 1.0 - sd) * (1.1 if vc else 0.9)

            if i >= window:
                pm = abs(cl[i] - cl[i - window]) / a
                rr = (max(hi[max(0, i - 5):i + 1]) - min(lo[max(0, i - 5):i + 1])) / a
                if pm > 6 and rr < 2.5:
                    df.at[i, 'flag_pattern']   = 1.0
                    df.at[i, 'flag_direction'] = 1.0 if cl[i] > cl[i - window] else -1.0
                    df.at[i, 'flag_strength']  = min(1.0, pm / 12) * (1.3 if vc else 0.7)

            if len(pts) >= 3:
                t3 = types[-3:]; p3 = prices[-3:]
                if t3 == ['H', 'L', 'H']:
                    lh_c, cup_l, rh_c = p3
                    depth = (min(lh_c, rh_c) - cup_l) / a
                    rdiff = abs(lh_c - rh_c) / a
                    if depth > 4 and rdiff < 2.5 and cl[i] > cup_l * 1.01:
                        rim = max(lh_c, rh_c)
                        df.at[i, 'cup_handle_pattern']  = 1.0
                        df.at[i, 'cup_handle_strength'] = min(1.0, depth / 12) * (1.4 if vc else 0.7)
                        df.at[i, 'cup_handle_valid']    = float(cl[i] > rim)

            l3h = [p['price'] for p in pts if p['type'] == 'H'][-3:]
            l3l = [p['price'] for p in pts if p['type'] == 'L'][-3:]
            if len(l3h) == 3 and len(l3l) == 3:
                hs2 = np.std(l3h); ls2 = np.std(l3l)
                ha  = np.mean(l3h); la  = np.mean(l3l)
                if hs2 / a < 1.5 and ls2 / a < 1.5 and la < cl[i] < ha:
                    df.at[i, 'rectangle_pattern']   = 1.0
                    df.at[i, 'rectangle_direction'] = 0.0
                    df.at[i, 'rectangle_strength']  = max(0.0, 1.0 - (hs2 + ls2) / (a * 3 + 1e-9))

            df.at[i, 'pattern_volume_confirm'] = vc

        has_any = (
            df['hs_pattern'] + df['double_pattern'] + df['triple_pattern']
            + df['triangle_pattern'] + df['wedge_pattern'] + df['flag_pattern']
            + df['channel_pattern'] + df['cup_handle_pattern'] + df['rectangle_pattern']
        ) > 0
        df['pattern_intensity'] = (
            df['hs_pattern'] * 1.5 + df['double_pattern'] + df['triple_pattern'] * 1.2
            + df['triangle_pattern'] * 0.8 + df['wedge_pattern'] * 0.9 + df['flag_pattern'] * 1.8
            + df['channel_pattern'] * 0.5 + df['cup_handle_pattern'] * 1.3 + df['rectangle_pattern'] * 0.4
        )
        count = 999; bars = []
        for v_ in has_any:
            count = 0 if v_ else min(count + 1, 999)
            bars.append(count)
        df['pattern_age'] = bars
        return df

    # ══════════════════════════════════════════════════════════
    # HARMONIC PATTERNS
    # ══════════════════════════════════════════════════════════
    def detect_harmonic_patterns(self, df, zigzag_pct=0.01, confirmation_bars=3):
        df = df.copy()
        n  = len(df)
        for col in ['harmonic_pattern', 'harmonic_type', 'harmonic_direction',
                    'harmonic_strength', 'harmonic_prz', 'harmonic_prz_high',
                    'harmonic_prz_low', 'harmonic_valid']:
            df[col] = 0.0

        PATS = {
            'gartley':   {'AB_XA': (0.618, 0.618), 'BC_AB': (0.382, 0.886), 'CD_BC': (1.272, 1.618), 'AD_XA': (0.786, 0.786), 'sc': 4, 'prz_fib': 0.786},
            'butterfly': {'AB_XA': (0.786, 0.786), 'BC_AB': (0.382, 0.886), 'CD_BC': (1.618, 2.618), 'AD_XA': (1.272, 1.618), 'sc': 3, 'prz_fib': 1.272},
            'bat':       {'AB_XA': (0.382, 0.500), 'BC_AB': (0.382, 0.886), 'CD_BC': (1.618, 2.618), 'AD_XA': (0.886, 0.886), 'sc': 3, 'prz_fib': 0.886},
            'crab':      {'AB_XA': (0.382, 0.618), 'BC_AB': (0.382, 0.886), 'CD_BC': (2.240, 3.618), 'AD_XA': (1.618, 1.618), 'sc': 2, 'prz_fib': 1.618},
            'shark':     {'AB_XA': (0.446, 0.618), 'BC_AB': (1.130, 1.618), 'CD_BC': (0.886, 1.130), 'AD_XA': (0.886, 1.130), 'sc': 2, 'prz_fib': 0.886},
            'cypher':    {'AB_XA': (0.382, 0.618), 'BC_AB': (1.130, 1.414), 'CD_BC': (0.786, 0.786), 'AD_XA': (0.786, 0.786), 'sc': 2, 'prz_fib': 0.786},
        }

        hi_idx, lo_idx = zigzag_swings_non_repaint(
            df['high'], df['low'],
            pct_thresh=zigzag_pct, confirmation_bars=confirmation_bars
        )
        swings = sorted(
            [{'idx': i, 'price': df['high'].iloc[i], 'type': 'H'} for i in hi_idx]
            + [{'idx': i, 'price': df['low'].iloc[i],  'type': 'L'} for i in lo_idx],
            key=lambda x: x['idx']
        )
        closes = df['close'].values

        for i in range(4, len(swings)):
            pts    = swings[i - 4:i + 1]
            types  = [p['type']  for p in pts]
            prices = [p['price'] for p in pts]
            idxs   = [p['idx']   for p in pts]
            Di     = idxs[4]
            if Di >= n:
                continue
            is_bear = (types == ['H', 'L', 'H', 'L', 'H'])
            is_bull = (types == ['L', 'H', 'L', 'H', 'L'])
            if not (is_bear or is_bull):
                continue
            X_p, A, B, C, D = prices
            XA = abs(A - X_p); AB = abs(B - A)
            BC = abs(C - B);   CD = abs(D - C); AD = abs(D - A)
            if any(v < 1e-9 for v in [XA, AB, BC, CD]):
                continue
            ab_xa = leg_ratio(XA, AB); bc_ab = leg_ratio(AB, BC)
            cd_bc = leg_ratio(BC, CD); ad_xa = leg_ratio(XA, AD)
            t = FIB_TOL
            for pn, r in PATS.items():
                la, ha = r['AB_XA']; lb, hb = r['BC_AB']
                lc, hc = r['CD_BC']; ld, hd = r['AD_XA']
                if (la - t <= ab_xa <= ha + t and lb - t <= bc_ab <= hb + t
                        and lc - t <= cd_bc <= hc + t and ld - t <= ad_xa <= hd + t):
                    acc = 1.0 - (
                        abs(ab_xa - (la + ha) / 2) / (ha - la + 0.01)
                        + abs(bc_ab - (lb + hb) / 2) / (hb - lb + 0.01)
                        + abs(cd_bc - (lc + hc) / 2) / (hc - lc + 0.01)
                    ) / 3
                    prz_c = (
                        X_p + (A - X_p) * r['prz_fib'] if is_bull
                        else X_p - (X_p - A) * r['prz_fib']
                    )
                    atr_d = max(df['atr'].iloc[Di], 1e-9)
                    df.at[Di, 'harmonic_pattern']   = 1.0
                    df.at[Di, 'harmonic_type']      = float(r['sc'])
                    df.at[Di, 'harmonic_direction'] = -1.0 if is_bear else 1.0
                    df.at[Di, 'harmonic_strength']  = max(0.0, min(1.0, acc))
                    df.at[Di, 'harmonic_prz']       = 1.0
                    df.at[Di, 'harmonic_prz_high']  = prz_c + atr_d * 0.6
                    df.at[Di, 'harmonic_prz_low']   = prz_c - atr_d * 0.6
                    df.at[Di, 'harmonic_valid']     = float(
                        (prz_c - atr_d * 0.6) <= closes[Di] <= (prz_c + atr_d * 0.6)
                    )
                    break
        return df

    # ══════════════════════════════════════════════════════════
    # ELLIOTT WAVE
    # ══════════════════════════════════════════════════════════
    def detect_elliott_wave(self, df, zigzag_pct=0.01, confirmation_bars=3):
        df = df.copy()
        n  = len(df)
        ew_cols = [
            'elliott_impulse', 'elliott_wave_num', 'elliott_corrective',
            'elliott_wave3', 'elliott_bullish', 'elliott_strength',
            'elliott_extended_w3', 'elliott_diagonal', 'elliott_valid',
            'elliott_w1_len', 'elliott_w3_len', 'elliott_w5_len'
        ]
        for col in ew_cols:
            df[col] = 0.0

        hi_idx, lo_idx = zigzag_swings_non_repaint(
            df['high'], df['low'],
            pct_thresh=zigzag_pct, confirmation_bars=confirmation_bars
        )
        swings = sorted(
            [{'idx': i, 'price': df['high'].iloc[i], 'type': 'H'} for i in hi_idx]
            + [{'idx': i, 'price': df['low'].iloc[i],  'type': 'L'} for i in lo_idx],
            key=lambda x: x['idx']
        )
        atr = df['atr'].values

        for i in range(4, len(swings)):
            pts    = swings[i - 4:i + 1]
            types  = [p['type']  for p in pts]
            prices = [p['price'] for p in pts]
            idxs   = [p['idx']   for p in pts]

            if types == ['L', 'H', 'L', 'H', 'L']:
                w0, w1, w2, w3, w4 = prices
                l1 = w1 - w0; l2 = w1 - w2; l3 = w3 - w2; l4 = w3 - w4
                l5 = abs(prices[4] - w4)
                valid = True
                if l1 <= 0 or l3 <= 0: valid = False
                if w2 <= w0:            valid = False
                if w4 <= w1:            valid = False
                if l3 < l1 * 0.85:     valid = False
                w2_r = l2 / (l1 + 1e-9)
                if not (0.236 <= w2_r <= 0.900): valid = False
                if valid:
                    w4_r = l4 / (l3 + 1e-9)
                    ext  = l3 > l1 * 1.618
                    alt  = not (w2_r > 0.5 and w4_r > 0.5)
                    w5ok = abs(l5 - l1) / (l1 + 1e-9) < 0.35
                    qb   = 1.0 + (0.25 if ext else 0) + (0.15 if alt else 0) + (0.10 if w5ok else 0)
                    ci   = idxs[-1]
                    if ci < n:
                        ai = max(atr[ci], 1e-9)
                        df.at[ci, 'elliott_impulse']  = 1.0
                        df.at[ci, 'elliott_wave_num'] = 5.0
                        df.at[ci, 'elliott_bullish']  = 1.0
                        df.at[ci, 'elliott_valid']    = 1.0
                        df.at[ci, 'elliott_strength'] = min(1.0, l3 / (ai * 5) * qb)
                        df.at[ci, 'elliott_w1_len']   = l1 / ai
                        df.at[ci, 'elliott_w3_len']   = l3 / ai
                        df.at[ci, 'elliott_w5_len']   = l5 / ai
                    w3i = idxs[3]
                    if w3i < n:
                        aw = max(atr[w3i], 1e-9)
                        df.at[w3i, 'elliott_wave3']       = 1.0
                        df.at[w3i, 'elliott_impulse']     = 1.0
                        df.at[w3i, 'elliott_wave_num']    = 3.0
                        df.at[w3i, 'elliott_bullish']     = 1.0
                        df.at[w3i, 'elliott_valid']       = 1.0
                        df.at[w3i, 'elliott_strength']    = min(1.0, l3 / (aw * 3) * qb)
                        df.at[w3i, 'elliott_extended_w3'] = float(ext)

            elif types == ['H', 'L', 'H', 'L', 'H']:
                w0, w1, w2, w3, w4 = prices
                l1 = w0 - w1; l2 = w2 - w1; l3 = w2 - w3; l4 = w4 - w3
                l5 = abs(prices[4] - w4)
                valid = True
                if l1 <= 0 or l3 <= 0: valid = False
                if w2 >= w0:            valid = False
                if w4 >= w1:            valid = False
                if l3 < l1 * 0.85:     valid = False
                w2_r = l2 / (l1 + 1e-9)
                if not (0.236 <= w2_r <= 0.900): valid = False
                if valid:
                    w4_r = l4 / (l3 + 1e-9)
                    ext  = l3 > l1 * 1.618
                    alt  = not (w2_r > 0.5 and w4_r > 0.5)
                    w5ok = abs(l5 - l1) / (l1 + 1e-9) < 0.35
                    qb   = 1.0 + (0.25 if ext else 0) + (0.15 if alt else 0) + (0.10 if w5ok else 0)
                    ci   = idxs[-1]
                    if ci < n:
                        ai = max(atr[ci], 1e-9)
                        df.at[ci, 'elliott_impulse']  = 1.0
                        df.at[ci, 'elliott_wave_num'] = 5.0
                        df.at[ci, 'elliott_bullish']  = 0.0
                        df.at[ci, 'elliott_valid']    = 1.0
                        df.at[ci, 'elliott_strength'] = min(1.0, l3 / (ai * 5) * qb)
                        df.at[ci, 'elliott_w1_len']   = l1 / ai
                        df.at[ci, 'elliott_w3_len']   = l3 / ai
                        df.at[ci, 'elliott_w5_len']   = l5 / ai
                    w3i = idxs[3]
                    if w3i < n:
                        aw = max(atr[w3i], 1e-9)
                        df.at[w3i, 'elliott_wave3']       = 1.0
                        df.at[w3i, 'elliott_impulse']     = 1.0
                        df.at[w3i, 'elliott_wave_num']    = 3.0
                        df.at[w3i, 'elliott_bullish']     = 0.0
                        df.at[w3i, 'elliott_valid']       = 1.0
                        df.at[w3i, 'elliott_strength']    = min(1.0, l3 / (aw * 3) * qb)
                        df.at[w3i, 'elliott_extended_w3'] = float(ext)

            if types in [['L', 'H', 'L', 'H', 'L'], ['H', 'L', 'H', 'L', 'H']]:
                legs = [abs(prices[j + 1] - prices[j]) for j in range(4)]
                if all(legs[j] < legs[j - 1] for j in range(1, 4)):
                    ci = idxs[-1]
                    if ci < n:
                        df.at[ci, 'elliott_diagonal'] = 1.0
                        df.at[ci, 'elliott_bullish']  = float(types == ['L', 'H', 'L', 'H', 'L'])
                        df.at[ci, 'elliott_valid']    = 1.0

        for i in range(2, len(swings)):
            pts    = swings[i - 2:i + 1]
            types  = [p['type']  for p in pts]
            prices = [p['price'] for p in pts]
            ci     = pts[-1]['idx']
            if ci >= n:
                continue
            if types == ['H', 'L', 'H']:
                A, B, C = prices; lA = A - B; lB = C - B
                if lA > 0 and lB > 0 and 0.382 <= lB / (lA + 1e-9) <= 1.618:
                    df.at[ci, 'elliott_corrective'] = 1.0
                    df.at[ci, 'elliott_bullish']    = 1.0
                    df.at[ci, 'elliott_valid']      = 1.0
            elif types == ['L', 'H', 'L']:
                A, B, C = prices; lA = B - A; lB = B - C
                if lA > 0 and lB > 0 and 0.382 <= lB / (lA + 1e-9) <= 1.618:
                    df.at[ci, 'elliott_corrective'] = 1.0
                    df.at[ci, 'elliott_bullish']    = 0.0
                    df.at[ci, 'elliott_valid']      = 1.0
        return df

    # ══════════════════════════════════════════════════════════
    # PATTERN META
    # ══════════════════════════════════════════════════════════
    def add_pattern_meta(self, df, max_age=20):
        df = df.copy()

        def _s(col, w=1.0, vcol=None):
            base = df[col].fillna(0) if col in df.columns else pd.Series(0.0, index=df.index)
            if vcol:
                vv = df[vcol].fillna(0) if vcol in df.columns else pd.Series(1.0, index=df.index)
                return base * w * vv
            return base * w

        pcols = [
            'hs_pattern', 'double_pattern', 'triple_pattern', 'triangle_pattern',
            'flag_pattern', 'wedge_pattern', 'channel_pattern',
            'cup_handle_pattern', 'rectangle_pattern',
            'harmonic_pattern', 'elliott_impulse', 'elliott_corrective'
        ]
        df['pattern_count'] = df[pcols].clip(0, 1).sum(axis=1)

        ew3  = df['elliott_wave3'].clip(0, 1)       if 'elliott_wave3'       in df.columns else pd.Series(0.0, index=df.index)
        ewx3 = df['elliott_extended_w3'].clip(0, 1) if 'elliott_extended_w3' in df.columns else pd.Series(0.0, index=df.index)

        df['pattern_cluster'] = (
            _s('harmonic_pattern') + _s('hs_pattern') + _s('double_pattern')
            + _s('triple_pattern') + ew3 + ewx3
        )
        d_mean = df[[c for c in ['hs_direction', 'double_direction', 'triple_direction',
                                  'harmonic_direction'] if c in df.columns]].mean(axis=1).abs()
        df['cluster_boost'] = (df['pattern_cluster'] * (1.0 + d_mean)).fillna(df['pattern_cluster'])
        df['strong_cluster'] = (df['cluster_boost'] >= 2.0).astype(float)

        df['pattern_quality'] = (
            _s('harmonic_strength',  3.0, 'harmonic_valid')
            + _s('hs_strength',      2.5, 'hs_valid')
            + _s('elliott_strength', 2.2, 'elliott_valid')
            + _s('triple_strength',  2.0, 'triple_valid')
            + _s('cup_handle_strength', 1.8, 'cup_handle_valid')
            + _s('double_strength',  1.5, 'double_valid')
            + _s('triangle_strength',1.3)
            + _s('flag_strength',    1.2)
            + _s('wedge_strength',   1.0)
            + _s('channel_strength', 0.8)
            + _s('rectangle_strength', 0.6)
        )
        qmax = df['pattern_quality'].max()
        df['pattern_quality'] = df['pattern_quality'] / (qmax + 1e-9)

        vcols = [c for c in ['hs_valid', 'double_valid', 'triple_valid',
                              'cup_handle_valid', 'harmonic_valid', 'elliott_valid']
                 if c in df.columns]
        df['pattern_valid'] = (
            (df[vcols].sum(axis=1) > 0).astype(float) if vcols
            else pd.Series(0.0, index=df.index)
        )

        dcols = [c for c in ['hs_direction', 'double_direction', 'triple_direction',
                              'triangle_direction', 'harmonic_direction', 'elliott_bullish']
                 if c in df.columns]
        df['direction_consensus'] = df[dcols].mean(axis=1) if dcols else 0.0

        df['bars_since_pattern'] = df['pattern_age']
        df['pattern_freshness']  = 1.0 / (df['bars_since_pattern'] + 1)
        df['pattern_expired']    = (df['pattern_age'] > max_age).astype(float)

        df['pattern_htf_aligned'] = (
            ((df['direction_consensus'] > 0) & (df['htf_trend'] > 0))
            | ((df['direction_consensus'] < 0) & (df['htf_trend'] < 0))
        ).astype(float)

        if 'pattern_volume_confirm' in df.columns:
            df['pattern_with_volume'] = (
                (df['pattern_count'] >= 1) & (df['pattern_volume_confirm'] == 1)
            ).astype(float)
        else:
            df['pattern_with_volume'] = 0.0

        df['pattern_score'] = (
            df['pattern_quality'] * df['pattern_freshness']
            * (1.0 + df['pattern_htf_aligned'] * 0.6)
            * (1.0 + df['pattern_with_volume'] * 0.4)
            * (1.0 + df['pattern_valid'] * 0.5)
        )

        # ★ v7.0: multi-confirmation score
        df['multi_confirm_score'] = (
            (df['pattern_valid'].astype(float)) +
            (df['pattern_htf_aligned'].astype(float)) +
            ((df['adx'] > 20).astype(float) if 'adx' in df.columns else 0) +
            (df['vol_surge'].astype(float) if 'vol_surge' in df.columns else 0)
        )

        if 'harmonic_prz_high' in df.columns:
            prz_h = df['harmonic_prz_high'].shift(1).fillna(0.0)
            prz_l = df['harmonic_prz_low'].shift(1).fillna(0.0)
            df['in_prz']      = ((df['close'] >= prz_l) & (df['close'] <= prz_h) & (prz_h > 0)).astype(float)
            df['dist_to_prz'] = (df['close'] - (prz_h + prz_l) / 2).abs() / (df['atr'] + 1e-9)
        else:
            df['in_prz']      = 0.0
            df['dist_to_prz'] = 0.0

        return df

    def create_features(self, df, config, shift=True):
        w  = config.get('pattern_window',    20)
        hr = config.get('htf_resample',      None)
        zp = config.get('zigzag_pct',        0.01)
        ma = config.get('pattern_max_age',   20)
        cb = config.get('confirmation_bars',  3)

        df = df.reset_index(drop=True).copy()
        df = self.add_base_features(df)
        df = self.add_htf_trend(df, htf_resample=hr)
        df = self.add_regime_features(df)
        df = self.add_order_flow(df)
        df = self.detect_classic_patterns(df, window=w, zigzag_pct=zp,
                                           max_age=ma, confirmation_bars=cb)
        df = self.detect_harmonic_patterns(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.detect_elliott_wave(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.add_pattern_meta(df, max_age=ma)

        lag_cols = ['rsi', 'macd_hist', 'mfi', 'bb_pctb', 'volatility',
                    'pattern_score', 'direction_consensus', 'stoch_rsi_k',
                    'cvd_norm', 'obv_slope_norm', 'rsi_divergence',
                    'adx', 'trend_strength', 'vol_ratio']
        for col in lag_cols:
            if col in df.columns:
                df[f'{col}_lag1'] = df[col].shift(1)
                df[f'{col}_lag2'] = df[col].shift(2)

        excl = {'datetime', 'open', 'high', 'low', 'close', 'volume', 'hour', 'dow'}
        if shift:
            for col in [c for c in df.columns if c not in excl]:
                df[col] = df[col].shift(1)

        df = df.ffill().fillna(0)
        df.replace([np.inf, -np.inf], 0, inplace=True)
        warmup = max(10, min(60, len(df) // 10))
        df = df.iloc[warmup:].copy()

        thresh = int(len(df) * 0.3)
        df = df.dropna(axis=1, thresh=thresh)
        df = df.ffill().fillna(0)
        df.replace([np.inf, -np.inf], 0, inplace=True)

        excl_f = {'datetime', 'open', 'high', 'low', 'close', 'volume',
                  'future_close', 'future_high', 'future_low',
                  'pct_change', 'up_potential', 'down_potential', 'target'}
        self.feature_columns = [c for c in df.columns if c not in excl_f]
        logging.info(f"Features: {len(self.feature_columns)}")
        return df

    # ★ v7.0: create_target محسَّن — متوازن بين Buy وSell
        return df

    def build(self, df, config=None):
        # Live inference: the training signature is
        # `create_features(self, df, config, shift=True)`.
        # `config` is REQUIRED positional. HTF is read inside via
        # `config.get('htf_resample')` — so if the caller didn't supply one,
        # we pass an empty dict and add_htf_trend defensively zeros the HTF
        # columns.
        cfg = config or {}
        try:
            return self.create_features(df, cfg, shift=True)
        except TypeError:
            # Legacy variants without `shift` kwarg
            return self.create_features(df, cfg)


class SOLClassicFeatureEngineerLive:
    def __init__(self):
        self.scaler          = RobustScaler()
        self.feature_columns = None
        self.scaler_fitted   = False

    def add_base_features(self, df):
        df = df.copy()
        c, h, l, o, v = df['close'], df['high'], df['low'], df['open'], df['volume']
        n = len(df)
        p14  = min(14, max(3, n // 6))
        p20  = min(20, max(4, n // 5))
        p50  = min(50, max(5, n // 4))
        p200 = min(200, max(10, n // 2))

        df['ema_20']  = c.ewm(span=p20,  adjust=False).mean()
        df['ema_50']  = c.ewm(span=p50,  adjust=False).mean()
        df['ema_200'] = c.ewm(span=p200, adjust=False).mean()
        df['trend']   = np.sign(df['ema_20'] - df['ema_50'])
        df['ema_21']  = c.ewm(span=min(21, max(4, n // 5)), adjust=False).mean()
        df['ema_55']  = c.ewm(span=min(55, max(6, n // 4)), adjust=False).mean()
        df['ema_21_55_cross'] = np.sign(df['ema_21'] - df['ema_55'])

        # ★ v7.0: Bull/Bear market indicator
        df['bull_market'] = ((c > df['ema_200']) & (df['ema_50'] > df['ema_200'])).astype(float)
        df['bear_market'] = ((c < df['ema_200']) & (df['ema_50'] < df['ema_200'])).astype(float)

        tr = pd.concat([
            h - l,
            (h - c.shift(1)).abs(),
            (l - c.shift(1)).abs()
        ], axis=1).max(axis=1)
        df['atr']     = tr.rolling(p14).mean()
        df['atr_pct'] = df['atr'] / (c + 1e-9)

        delta = c.diff()
        ag = delta.clip(lower=0).rolling(p14).mean()
        al = (-delta.clip(upper=0)).rolling(p14).mean().clip(lower=1e-9)
        df['rsi'] = 100 - (100 / (1 + ag / al))

        df['rsi_slope']   = df['rsi'].diff(min(5, max(1, n // 20)))
        df['price_slope'] = c.pct_change(min(5, max(1, n // 20)))
        df['rsi_divergence'] = np.where(
            (df['rsi_slope'] > 0) & (df['price_slope'] < 0), 1.0,
            np.where((df['rsi_slope'] < 0) & (df['price_slope'] > 0), -1.0, 0.0)
        )

        ema12 = c.ewm(span=min(12, max(3, n // 8)), adjust=False).mean()
        ema26 = c.ewm(span=min(26, max(5, n // 5)), adjust=False).mean()
        df['macd']      = ema12 - ema26
        df['macd_sig']  = df['macd'].ewm(span=min(9, max(3, n // 10)), adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_sig']

        sma20 = c.rolling(p20).mean()
        std20 = c.rolling(p20).std()
        df['bb_upper'] = sma20 + 2 * std20
        df['bb_lower'] = sma20 - 2 * std20
        df['bb_pctb']  = (c - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-9)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / (sma20 + 1e-9)

        kc_mid  = c.ewm(span=p20, adjust=False).mean()
        kc_mult = 1.5
        df['kc_upper']   = kc_mid + kc_mult * df['atr']
        df['kc_lower']   = kc_mid - kc_mult * df['atr']
        df['kc_squeeze'] = (df['bb_upper'] < df['kc_upper']).astype(float)

        typ_p  = (h + l + c) / 3
        raw_mf = typ_p * v
        mf_dir = np.where(typ_p > typ_p.shift(1), 1, -1)
        pos_mf = (raw_mf * (mf_dir > 0)).rolling(p14).sum()
        neg_mf = (raw_mf * (mf_dir < 0)).rolling(p14).sum()
        mfr    = pos_mf / (neg_mf + 1e-9)
        df['mfi'] = 100 - (100 / (1 + mfr))

        rsi_min = df['rsi'].rolling(p14).min()
        rsi_max = df['rsi'].rolling(p14).max()
        df['stoch_rsi']   = (df['rsi'] - rsi_min) / (rsi_max - rsi_min + 1e-9)
        df['stoch_rsi_k'] = df['stoch_rsi'].rolling(min(3, max(1, n // 20))).mean()
        df['stoch_rsi_d'] = df['stoch_rsi_k'].rolling(min(3, max(1, n // 20))).mean()

        vwap_window = min(48, max(5, n // 6))
        vol_ma_s    = v.rolling(p20).mean().shift(1).fillna(v.rolling(p20).mean())
        df['vol_ratio'] = v / (vol_ma_s + 1e-9)
        df['vol_surge'] = (df['vol_ratio'] > 2.5).astype(float)
        df['vol_ema']   = v.ewm(span=p20, adjust=False).mean()
        df['vol_trend'] = np.sign(df['vol_ema'].diff(min(5, max(1, n // 20))))

        tp_vwap    = (h + l + c) / 3
        df['vwap'] = ((tp_vwap * v).rolling(vwap_window, min_periods=1).sum()
                     / (v.rolling(vwap_window, min_periods=1).sum() + 1e-9))
        df['dist_vwap'] = (c - df['vwap']) / (df['atr'] + 1e-9)

        obv = (np.sign(c.diff()) * v).fillna(0).cumsum()
        s5  = min(5, max(1, n // 15))
        df['obv_slope']      = obv.diff(s5) / (obv.shift(s5).abs() + 1e-9)
        df['obv_slope_norm'] = df['obv_slope'] / (df['obv_slope'].rolling(p20).std() + 1e-9)

        df['returns']    = c.pct_change()
        df['volatility'] = df['returns'].rolling(p20).std()
        df['body_pct']   = (c - o).abs() / (h - l + 1e-9)
        df['upper_wick'] = (h - c.clip(upper=o)) / (h - l + 1e-9)
        df['lower_wick'] = (c.clip(lower=o) - l) / (h - l + 1e-9)
        df['body_size_ma'] = df['body_pct'].rolling(10).mean()
        df['wick_ratio']   = (df['upper_wick'] + df['lower_wick']) / (df['body_pct'] + 1e-9)

        df['hour']     = df['datetime'].dt.hour
        df['dow']      = df['datetime'].dt.dayofweek
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

        df['is_us']     = ((df['hour'] >= 13) & (df['hour'] <= 21)).astype(float)
        df['is_asia']   = ((df['hour'] >= 0)  & (df['hour'] <= 8)).astype(float)
        df['is_europe'] = ((df['hour'] >= 7)  & (df['hour'] <= 15)).astype(float)
        df['is_overlap_us_eu'] = ((df['hour'] >= 13) & (df['hour'] <= 15)).astype(float)
        df['is_monday']  = (df['dow'] == 0).astype(float)
        df['is_friday']  = (df['dow'] == 4).astype(float)
        df['is_weekend'] = (df['dow'] >= 5).astype(float)

        sr_window = min(50, max(5, n // 4))
        res_s = h.shift(1).rolling(sr_window, min_periods=1).max()
        sup_s = l.shift(1).rolling(sr_window, min_periods=1).min()
        df['dist_to_resistance'] = (res_s - c) / (df['atr'] + 1e-9)
        df['dist_to_support']    = (c - sup_s) / (df['atr'] + 1e-9)
        df['near_breakout']      = (
            (df['dist_to_resistance'] < 1.5) | (df['dist_to_support'] < 1.5)
        ).astype(float)
        df['sr_position'] = (c - sup_s) / (res_s - sup_s + 1e-9)

        vol_rank = df['atr_pct'].rolling(min(100, max(10, n // 3)), min_periods=5).rank(pct=True)
        df['vol_regime_eth'] = np.select(
            [vol_rank < 0.33, vol_rank > 0.66], [0, 2], default=1
        )

        df['funding_proxy'] = df['vol_ratio'] * df['atr_pct'] * np.sign(df['returns'])
        df['momentum_7']    = c.pct_change(min(7,  max(1, n // 15)))
        df['momentum_14']   = c.pct_change(min(14, max(2, n // 12)))
        df['momentum_30']   = c.pct_change(min(30, max(3, n // 10)))

        df['higher_high'] = ((h > h.shift(1)) & (l > l.shift(1))).astype(float)
        df['lower_low']   = ((h < h.shift(1)) & (l < l.shift(1))).astype(float)
        df['inside_bar']  = ((h <= h.shift(1)) & (l >= l.shift(1))).astype(float)
        df['outside_bar'] = ((h > h.shift(1)) & (l < l.shift(1))).astype(float)
        df['hh_count']    = df['higher_high'].rolling(5).sum()
        df['ll_count']    = df['lower_low'].rolling(5).sum()

        # ★ v7.0: market structure score
        df['market_structure_score'] = (
            (df['hh_count'] - df['ll_count']) / 5.0
        ).clip(-1, 1)


        # ═══════════════════════════════════════════════════════════════════
        # ★ SOL-SPECIFIC FEATURES — ميزات مصممة خصيصاً لسلوك SOL/USD
        #   SOL يتميز بـ:
        #     • حركات انفجارية مفاجئة (>3σ) — pump-and-dump شائعة
        #     • V-shaped recoveries بعد الشلالات (SOL famous for sharp bounces)
        #     • Whale volume shocks (concentrated holdings)
        #     • Trend runs طويلة جداً (SOL bull runs extreme)
        #     • حساسية عالية لـ memecoin ecosystem (BONK, WIF...)
        #     • نشاط weekend عالي (memecoin community غير مرتبط بجداول عمل)
        #     • US session dominance (Solana US-concentrated)
        # ═══════════════════════════════════════════════════════════════════
        n_local = len(df)

        # 1) US session strength — SOL heavy US concentration (staking, DeFi, memecoins)
        us_session = ((df['hour'] >= 13) & (df['hour'] <= 21)).astype(float)
        df['us_session_strength'] = (
            us_session * df['vol_ratio'] * df['atr_pct'].fillna(0) * 1.3  # ★ SOL: 1.3x weight
        )

        # 2) Weekend surge — SOL memecoin ecosystem thrives on weekends (unlike ETH DeFi)
        #    SOL weekend يشوف نشاط pump ملحوظ من memecoin traders
        df['weekend_memecoin_activity'] = (
            (df['dow'] >= 5).astype(float) * df['vol_ratio'] * df['atr_pct'].fillna(0)
        )

        # 3) Close position in last-20 range — SOL breaks strongly through ranges
        rr20_h = h.rolling(20, min_periods=3).max()
        rr20_l = l.rolling(20, min_periods=3).min()
        df['close_to_range_20'] = (c - rr20_l) / (rr20_h - rr20_l + 1e-9)

        # 4) EXPLOSIVE MOVE DETECTOR — SOL famous for >3σ moves (pump/dump)
        ret_std_20 = df['returns'].rolling(20, min_periods=5).std()
        ret_mean_20 = df['returns'].rolling(20, min_periods=5).mean()
        z_score = (df['returns'] - ret_mean_20) / (ret_std_20 + 1e-9)
        df['explosive_move_up'] = (z_score > 3.0).astype(float)
        df['explosive_move_dn'] = (z_score < -3.0).astype(float)
        df['explosive_intensity'] = z_score.clip(-5, 5)
        df['recent_explosion_up'] = df['explosive_move_up'].rolling(5, min_periods=1).max()
        df['recent_explosion_dn'] = df['explosive_move_dn'].rolling(5, min_periods=1).max()

        # 5) V-RECOVERY SIGNAL — SOL famous for sharp bounces after drops
        #    detect: recent drop > 4% then close > drop midpoint
        low_5 = l.rolling(5, min_periods=1).min()
        drop_5_from_high = (h.rolling(5, min_periods=1).max() - low_5) / (c + 1e-9)
        v_recovery_ratio = (c - low_5) / ((h.rolling(5, min_periods=1).max() - low_5) + 1e-9)
        df['v_recovery_signal'] = (
            (drop_5_from_high > 0.04).astype(float) *
            (v_recovery_ratio > 0.6).astype(float)
        )
        df['v_recovery_strength'] = v_recovery_ratio * drop_5_from_high

        # 6) VOLUME SHOCK — whale activity detector (SOL has concentrated holdings)
        vol_ma_20 = v.rolling(20, min_periods=5).mean()
        vol_std_20 = v.rolling(20, min_periods=5).std()
        vol_z = (v - vol_ma_20) / (vol_std_20 + 1e-9)
        df['vol_shock'] = (vol_z > 2.5).astype(float)
        df['vol_shock_intensity'] = vol_z.clip(-3, 5)
        df['recent_vol_shock'] = df['vol_shock'].rolling(10, min_periods=1).max()

        # 7) EXTENDED TREND RUN LENGTH — SOL trends run long (both directions)
        above_ema20 = (c > df['ema_20']).astype(int)
        # streak length of being above/below ema20
        streak_grp = (above_ema20 != above_ema20.shift(1)).cumsum()
        df['trend_run_length'] = above_ema20.groupby(streak_grp).cumcount() + 1
        df['trend_run_normalized'] = (df['trend_run_length'] / 30.0).clip(0, 3)

        # 8) BULL/BEAR PRESSURE — body × volume weighted (SOL: strong body = high conviction)
        body_size = (c - o).abs()
        body_dir = np.sign(c - o)
        df['bull_pressure'] = (
            (body_size * v * (body_dir > 0).astype(float))
            .rolling(10, min_periods=3).sum()
            / (v.rolling(10, min_periods=3).sum() + 1e-9)
        )
        df['bear_pressure'] = (
            (body_size * v * (body_dir < 0).astype(float))
            .rolling(10, min_periods=3).sum()
            / (v.rolling(10, min_periods=3).sum() + 1e-9)
        )
        # cap ratio: without cap it can spike to huge values when bear_pressure ≈ 0
        df['pressure_ratio'] = (
            df['bull_pressure'] / (df['bear_pressure'] + 1e-6)
        ).clip(-100, 100)

        # 9) MOMENTUM ASYMMETRY — SOL falls harder than it rises
        pos_returns = df['returns'].clip(lower=0)
        neg_returns = df['returns'].clip(upper=0).abs()
        df['upside_momentum']   = pos_returns.rolling(10, min_periods=3).sum()
        df['downside_momentum'] = neg_returns.rolling(10, min_periods=3).sum()
        df['momentum_asymmetry'] = (
            (df['upside_momentum'] - df['downside_momentum'])
            / (df['upside_momentum'] + df['downside_momentum'] + 1e-9)
        )

        # 10) RANGE COMPRESSION → EXPANSION (SOL: consolidation → violent break)
        bb_width_ma_30 = df['bb_width'].rolling(30, min_periods=5).mean()
        df['range_compression'] = (df['bb_width'] < bb_width_ma_30 * 0.65).astype(float)
        df['range_expansion_signal'] = (
            df['range_compression'].shift(1).fillna(0)
            * (df['bb_width'] > bb_width_ma_30).astype(float)
        )
        df['compression_ready'] = df['range_compression'].rolling(5, min_periods=1).sum()

        # 11) DISTANCE FROM ATH — SOL cycle-sensitive (crashed 96% from ATH in 2022!)
        ath_running = c.expanding(min_periods=1).max()
        df['dist_from_ath'] = (ath_running - c) / (ath_running + 1e-9)
        df['near_ath'] = (df['dist_from_ath'] < 0.05).astype(float)

        # 12) RETURN ACCELERATION (2nd derivative — early trend detection)
        ret_ma_5  = df['returns'].rolling(5,  min_periods=2).mean()
        ret_ma_10 = df['returns'].rolling(10, min_periods=3).mean()
        df['return_accel'] = ret_ma_5 - ret_ma_10

        # 13) BREAKOUT INTENSITY — SOL breaks strong when it moves
        df['breakout_up_intensity'] = ((c - h.shift(1).rolling(20, min_periods=3).max())
                                        / (df['atr'] + 1e-9)).clip(-5, 5)
        df['breakout_dn_intensity'] = ((l.shift(1).rolling(20, min_periods=3).min() - c)
                                        / (df['atr'] + 1e-9)).clip(-5, 5)
        df['breakout_signal'] = (
            (df['breakout_up_intensity'] > 0.3).astype(float)
            - (df['breakout_dn_intensity'] > 0.3).astype(float)
        )

        # 14) VOL OF VOL — SOL volatility clusters violently
        vol_20 = df['atr_pct'].rolling(20, min_periods=5).std()
        df['vol_of_vol'] = vol_20
        df['vol_of_vol_ratio'] = vol_20 / (vol_20.rolling(50, min_periods=10).mean() + 1e-9)
        df['vol_regime_shift'] = np.sign(vol_20.diff(5).fillna(0))

        # 15) MOMENTUM PERSISTENCE & DIRECTION STREAK
        ret_sign = np.sign(df['returns'].fillna(0))
        df['momentum_persistence_10'] = ret_sign.rolling(10, min_periods=3).sum() / 10.0
        streak_g = (ret_sign != ret_sign.shift(1)).cumsum()
        df['direction_streak'] = (ret_sign.groupby(streak_g).cumcount() + 1) * ret_sign

        # 16) CLOSE POSITION WITHIN CANDLE — SOL wick analysis
        df['close_pos_in_candle'] = (c - l) / (h - l + 1e-9)

        # 17) ROLLING SHARPE (10) + ATR-normalized returns
        r10_mean = df['returns'].rolling(10, min_periods=3).mean()
        r10_std  = df['returns'].rolling(10, min_periods=3).std()
        df['rolling_sharpe_10'] = (r10_mean / (r10_std + 1e-9)) * np.sqrt(10)
        df['atr_norm_return_5']  = df['returns'].rolling(5,  min_periods=2).sum() / (df['atr_pct'] + 1e-9)
        df['atr_norm_return_10'] = df['returns'].rolling(10, min_periods=3).sum() / (df['atr_pct'] + 1e-9)

        # 18) SWING INTENSITY — HH/LL pressure on 10 candles
        df['hh_intensity_10']  = df['higher_high'].rolling(10, min_periods=3).sum() / 10.0
        df['ll_intensity_10']  = df['lower_low'].rolling(10, min_periods=3).sum() / 10.0
        df['swing_pressure']   = df['hh_intensity_10'] - df['ll_intensity_10']

        # SOL funding proxy v2 — direction-weighted flow
        df['funding_proxy_v2'] = (
            (df['volume'] * np.sign(df['returns']))
            .rolling(20, min_periods=5).sum()
            / (df['volume'].rolling(20, min_periods=5).sum() + 1e-9)
        )

        # Multi-timeframe alignment (SOL trends align strongly)
        df['mtf_align_score'] = (
            np.sign(df['returns'].rolling(5, min_periods=2).mean().fillna(0))
            * np.sign(df['returns'].rolling(20, min_periods=5).mean().fillna(0))
        )

        # PUMP-AND-DUMP RISK SCORE (SOL susceptible to sudden pumps + dumps)
        df['pump_risk'] = (
            df['recent_explosion_up'].fillna(0)
            * (df['vol_shock_intensity'].fillna(0) > 2).astype(float)
        )
        df['dump_risk'] = (
            df['recent_explosion_dn'].fillna(0)
            * (df['vol_shock_intensity'].fillna(0) > 2).astype(float)
        )
        # ═══════════════════════════════════════════════════════════════════

        return df

    def add_htf_trend(self, df, htf_resample=None):
        df = df.copy()
        htf_cols = ['htf_trend', 'htf_ema_slope', 'htf_rsi', 'htf_above_ema200',
                    'htf_volatility', 'htf_dist_ema20']
        for col in htf_cols:
            df[col] = 0.0
        if htf_resample is None:
            return df
        try:
            df_s = df.sort_values('datetime').reset_index(drop=True)
            df_s['datetime'] = pd.to_datetime(df_s['datetime'])
            htf = (df_s.set_index('datetime')
                   .resample(htf_resample)
                   .agg({'open': 'first', 'high': 'max',
                         'low': 'min', 'close': 'last', 'volume': 'sum'})
                   .dropna())
            if len(htf) < 5:
                return df
            htf = htf.reset_index()
            if 'datetime' not in htf.columns:
                htf = htf.rename(columns={htf.columns[0]: 'datetime'})
            htf['datetime'] = pd.to_datetime(htf['datetime'])
            c_h = htf['close']
            nh  = len(htf)
            sp20  = min(20,  max(4, nh // 5))
            sp50  = min(50,  max(5, nh // 4))
            sp200 = min(200, max(10, nh // 2))
            htf['e20']  = c_h.ewm(span=sp20,  adjust=False).mean()
            htf['e50']  = c_h.ewm(span=sp50,  adjust=False).mean()
            htf['e200'] = c_h.ewm(span=sp200, adjust=False).mean()
            htf['htf_trend']        = np.sign(htf['e50'] - htf['e200'])
            htf['htf_ema_slope']    = htf['e50'].diff(min(3, max(1, nh // 15))) / (htf['e50'].shift(3) + 1e-9)
            htf['htf_above_ema200'] = (c_h > htf['e200']).astype(float)
            htf['htf_dist_ema20']   = (c_h - htf['e20']) / (c_h.rolling(sp20).std() + 1e-9)
            htf['htf_volatility']   = c_h.pct_change().rolling(sp20).std()
            p14h = min(14, max(3, nh // 6))
            d    = c_h.diff()
            g    = d.clip(lower=0).rolling(p14h).mean()
            ls   = (-d.clip(upper=0)).rolling(p14h).mean().clip(lower=1e-9)
            htf['htf_rsi'] = 100 - (100 / (1 + g / ls))
            slim = htf[['datetime'] + htf_cols].copy().sort_values('datetime').reset_index(drop=True)
            merged = pd.merge_asof(df_s, slim, on='datetime', direction='backward')
            for col in htf_cols:
                if col in merged.columns:
                    df_s[col] = merged[col].fillna(0).values
            for col in htf_cols:
                df[col] = df_s[col].fillna(0).values
        except Exception as e:
            logging.warning(f"HTF error: {e}")
        return df

    def add_regime_features(self, df):
        df = df.copy()
        n  = len(df)
        if HAS_TALIB:
            try:
                df['adx'] = _talib.ADX(
                    df['high'].values, df['low'].values,
                    df['close'].values, timeperiod=14
                )
            except Exception:
                df['adx'] = (df['atr'] / (df['close'] + 1e-9) * 500).clip(0, 100)
        else:
            df['adx'] = (df['atr'] / (df['close'] + 1e-9) * 500).clip(0, 100)

        vol_win  = min(100, max(10, n // 3))
        atr_rank = df['atr'].rolling(vol_win, min_periods=5).rank(pct=True)
        df['volatility_regime'] = np.select(
            [atr_rank < 0.33, atr_rank > 0.66], [0, 2], default=1
        )
        df['trend_strength']  = df['adx'] / 50.0
        df['market_regime']   = (df['adx'] > 20).astype(float)
        df['year_in_cycle']   = (df['datetime'].dt.year - 2012) % 4
        df['cycle_phase']     = df['year_in_cycle'] / 4.0

        df['strong_trend']    = (df['adx'] > 30).astype(float)
        df['ranging_market']  = (df['adx'] < 15).astype(float)
        return df

    def add_order_flow(self, df):
        df = df.copy()
        n       = len(df)
        cmf_win = min(21, max(5, n // 8))
        mfv = (
            ((df['close'] - df['low']) - (df['high'] - df['close']))
            / (df['high'] - df['low'] + 1e-9)
            * df['volume']
        )
        df['cmf'] = (mfv.rolling(cmf_win).sum()
                    / (df['volume'].rolling(cmf_win).sum() + 1e-9))

        buy_vol  = df['volume'] * ((df['close'] - df['low'])  / (df['high'] - df['low'] + 1e-9))
        sell_vol = df['volume'] * ((df['high'] - df['close']) / (df['high'] - df['low'] + 1e-9))
        df['cvd_proxy'] = (buy_vol - sell_vol).rolling(cmf_win).sum()
        df['cvd_slope'] = df['cvd_proxy'].diff(min(5, max(1, n // 15)))
        df['cvd_norm']  = df['cvd_proxy'] / (df['volume'].rolling(cmf_win).sum() + 1e-9)
        return df

    # ══════════════════════════════════════════════════════════
    # CLASSIC PATTERNS
    # ══════════════════════════════════════════════════════════
    def detect_classic_patterns(self, df, window=20, zigzag_pct=0.01,
                                 max_age=20, confirmation_bars=3):
        df = df.copy()
        n  = len(df)
        hi = df['high'].values
        lo = df['low'].values
        cl = df['close'].values
        vl = df['volume'].values

        cols = [
            'hs_pattern', 'hs_direction', 'hs_strength', 'hs_valid',
            'double_pattern', 'double_direction', 'double_strength', 'double_valid',
            'triple_pattern', 'triple_direction', 'triple_strength', 'triple_valid',
            'triangle_pattern', 'triangle_direction', 'triangle_strength',
            'flag_pattern', 'flag_direction', 'flag_strength',
            'wedge_pattern', 'wedge_direction', 'wedge_strength',
            'channel_pattern', 'channel_direction', 'channel_strength',
            'cup_handle_pattern', 'cup_handle_strength', 'cup_handle_valid',
            'rectangle_pattern', 'rectangle_direction', 'rectangle_strength',
            'pattern_age', 'pattern_volume_confirm'
        ]
        for col in cols:
            df[col] = 0.0

        vol_s  = pd.Series(vl)
        vol_ma = (vol_s.rolling(20, min_periods=3).mean()
                  .shift(1)
                  .fillna(vol_s.rolling(20, min_periods=3).mean())
                  .values)
        atr_v  = df['atr'].values

        hi_idx, lo_idx = zigzag_swings_non_repaint(
            df['high'], df['low'],
            pct_thresh=zigzag_pct, confirmation_bars=confirmation_bars
        )
        swings = sorted(
            [{'idx': i, 'price': hi[i], 'type': 'H'} for i in hi_idx]
            + [{'idx': i, 'price': lo[i], 'type': 'L'} for i in lo_idx],
            key=lambda x: x['idx']
        )

        for si in range(2, len(swings)):
            pts    = swings[:si + 1]
            i      = pts[-1]['idx']
            if i >= n or i + 1 >= n:
                continue
            a      = max(atr_v[i], 1e-9)
            types  = [p['type'] for p in pts]
            prices = [p['price'] for p in pts]
            vc     = float(vl[i] / (vol_ma[i] + 1e-9) > 2.0)

            if len(pts) >= 5:
                t5 = types[-5:]; p5 = prices[-5:]
                if t5 == ['H', 'L', 'H', 'L', 'H']:
                    sh_l, neck_l, head, neck_r, sh_r = p5
                    neck = (neck_l + neck_r) / 2
                    if head > sh_l * 1.008 and head > sh_r * 1.008:
                        s = min(1.0, (head - max(sh_l, sh_r)) / (a * 3)) * (1.4 if vc else 0.7)
                        df.at[i, 'hs_pattern']   = 1.0
                        df.at[i, 'hs_direction'] = -1.0
                        df.at[i, 'hs_strength']  = min(1.0, s)
                        df.at[i, 'hs_valid']     = float(cl[i] < neck)
                elif t5 == ['L', 'H', 'L', 'H', 'L']:
                    sh_l, neck_l, head, neck_r, sh_r = p5
                    neck = (neck_l + neck_r) / 2
                    if head < sh_l * 0.992 and head < sh_r * 0.992:
                        s = min(1.0, (min(sh_l, sh_r) - head) / (a * 3)) * (1.4 if vc else 0.7)
                        df.at[i, 'hs_pattern']   = 1.0
                        df.at[i, 'hs_direction'] = 1.0
                        df.at[i, 'hs_strength']  = min(1.0, s)
                        df.at[i, 'hs_valid']     = float(cl[i] > neck)

            if len(pts) >= 3:
                t3 = types[-3:]; p3 = prices[-3:]
                if t3 == ['H', 'L', 'H']:
                    h1, valley, h2 = p3
                    if abs(h1 - h2) / a < 2.0:
                        s = (1.0 - abs(h1 - h2) / (a * 2.0 + 1e-9)) * (1.3 if vc else 0.7)
                        df.at[i, 'double_pattern']   = 1.0
                        df.at[i, 'double_direction'] = -1.0
                        df.at[i, 'double_strength']  = min(1.0, s)
                        df.at[i, 'double_valid']     = float(cl[i] < valley)
                elif t3 == ['L', 'H', 'L']:
                    l1, peak, l2 = p3
                    if abs(l1 - l2) / a < 2.0:
                        s = (1.0 - abs(l1 - l2) / (a * 2.0 + 1e-9)) * (1.3 if vc else 0.7)
                        df.at[i, 'double_pattern']   = 1.0
                        df.at[i, 'double_direction'] = 1.0
                        df.at[i, 'double_strength']  = min(1.0, s)
                        df.at[i, 'double_valid']     = float(cl[i] > peak)

            if len(pts) >= 5:
                t5 = types[-5:]; p5 = prices[-5:]
                if t5 == ['H', 'L', 'H', 'L', 'H']:
                    h1, v1, h2, v2, h3 = p5
                    if abs(h1 - h2) / a < 2.0 and abs(h2 - h3) / a < 2.0:
                        neck = min(v1, v2)
                        s = max(0.0, 1.0 - (abs(h1 - h2) + abs(h2 - h3)) / (a * 4)) * (1.3 if vc else 0.7)
                        df.at[i, 'triple_pattern']   = 1.0
                        df.at[i, 'triple_direction'] = -1.0
                        df.at[i, 'triple_strength']  = min(1.0, s)
                        df.at[i, 'triple_valid']     = float(cl[i] < neck)
                elif t5 == ['L', 'H', 'L', 'H', 'L']:
                    l1, p1, l2, p2, l3 = p5
                    if abs(l1 - l2) / a < 2.0 and abs(l2 - l3) / a < 2.0:
                        neck = max(p1, p2)
                        s = max(0.0, 1.0 - (abs(l1 - l2) + abs(l2 - l3)) / (a * 4)) * (1.3 if vc else 0.7)
                        df.at[i, 'triple_pattern']   = 1.0
                        df.at[i, 'triple_direction'] = 1.0
                        df.at[i, 'triple_strength']  = min(1.0, s)
                        df.at[i, 'triple_valid']     = float(cl[i] > neck)

            lh2 = [p for p in pts if p['type'] == 'H'][-2:]
            ll2 = [p for p in pts if p['type'] == 'L'][-2:]
            if len(lh2) == 2 and len(ll2) == 2:
                h_dx = max(1, lh2[-1]['idx'] - lh2[-2]['idx'])
                l_dx = max(1, ll2[-1]['idx'] - ll2[-2]['idx'])
                h_sl = (lh2[-1]['price'] - lh2[-2]['price']) / h_dx
                l_sl = (ll2[-1]['price'] - ll2[-2]['price']) / l_dx
                if h_sl < -1e-6 and l_sl > 1e-6:
                    df.at[i, 'triangle_pattern']   = 1.0
                    df.at[i, 'triangle_direction'] = 0.0
                    df.at[i, 'triangle_strength']  = 0.7 * (1.2 if vc else 0.8)
                elif abs(h_sl) < 1e-6 and l_sl > 1e-6:
                    df.at[i, 'triangle_pattern']   = 1.0
                    df.at[i, 'triangle_direction'] = 1.0
                    df.at[i, 'triangle_strength']  = 0.80 * (1.3 if vc else 0.7)
                elif h_sl < -1e-6 and abs(l_sl) < 1e-6:
                    df.at[i, 'triangle_pattern']   = 1.0
                    df.at[i, 'triangle_direction'] = -1.0
                    df.at[i, 'triangle_strength']  = 0.80 * (1.3 if vc else 0.7)
                elif h_sl > 1e-6 and l_sl > 1e-6 and l_sl > h_sl:
                    df.at[i, 'wedge_pattern']   = 1.0
                    df.at[i, 'wedge_direction'] = -1.0
                    df.at[i, 'wedge_strength']  = min(1.0, abs(l_sl - h_sl) / a * 100 * (1.3 if vc else 0.7))
                elif h_sl < -1e-6 and l_sl < -1e-6 and l_sl > h_sl:
                    df.at[i, 'wedge_pattern']   = 1.0
                    df.at[i, 'wedge_direction'] = 1.0
                    df.at[i, 'wedge_strength']  = min(1.0, abs(h_sl - l_sl) / a * 100 * (1.3 if vc else 0.7))
                sd = abs(h_sl - l_sl) / a
                if (sd < 0.3
                        and df.at[i, 'triangle_pattern'] == 0
                        and df.at[i, 'wedge_pattern'] == 0):
                    df.at[i, 'channel_pattern']   = 1.0
                    df.at[i, 'channel_direction'] = (1.0 if h_sl > 0 else (-1.0 if h_sl < 0 else 0.0))
                    df.at[i, 'channel_strength']  = max(0.0, 1.0 - sd) * (1.1 if vc else 0.9)

            if i >= window:
                pm = abs(cl[i] - cl[i - window]) / a
                rr = (max(hi[max(0, i - 5):i + 1]) - min(lo[max(0, i - 5):i + 1])) / a
                if pm > 6 and rr < 2.5:
                    df.at[i, 'flag_pattern']   = 1.0
                    df.at[i, 'flag_direction'] = 1.0 if cl[i] > cl[i - window] else -1.0
                    df.at[i, 'flag_strength']  = min(1.0, pm / 12) * (1.3 if vc else 0.7)

            if len(pts) >= 3:
                t3 = types[-3:]; p3 = prices[-3:]
                if t3 == ['H', 'L', 'H']:
                    lh_c, cup_l, rh_c = p3
                    depth = (min(lh_c, rh_c) - cup_l) / a
                    rdiff = abs(lh_c - rh_c) / a
                    if depth > 4 and rdiff < 2.5 and cl[i] > cup_l * 1.01:
                        rim = max(lh_c, rh_c)
                        df.at[i, 'cup_handle_pattern']  = 1.0
                        df.at[i, 'cup_handle_strength'] = min(1.0, depth / 12) * (1.4 if vc else 0.7)
                        df.at[i, 'cup_handle_valid']    = float(cl[i] > rim)

            l3h = [p['price'] for p in pts if p['type'] == 'H'][-3:]
            l3l = [p['price'] for p in pts if p['type'] == 'L'][-3:]
            if len(l3h) == 3 and len(l3l) == 3:
                hs2 = np.std(l3h); ls2 = np.std(l3l)
                ha  = np.mean(l3h); la  = np.mean(l3l)
                if hs2 / a < 1.5 and ls2 / a < 1.5 and la < cl[i] < ha:
                    df.at[i, 'rectangle_pattern']   = 1.0
                    df.at[i, 'rectangle_direction'] = 0.0
                    df.at[i, 'rectangle_strength']  = max(0.0, 1.0 - (hs2 + ls2) / (a * 3 + 1e-9))

            df.at[i, 'pattern_volume_confirm'] = vc

        has_any = (
            df['hs_pattern'] + df['double_pattern'] + df['triple_pattern']
            + df['triangle_pattern'] + df['wedge_pattern'] + df['flag_pattern']
            + df['channel_pattern'] + df['cup_handle_pattern'] + df['rectangle_pattern']
        ) > 0
        df['pattern_intensity'] = (
            df['hs_pattern'] * 1.5 + df['double_pattern'] + df['triple_pattern'] * 1.2
            + df['triangle_pattern'] * 0.8 + df['wedge_pattern'] * 0.9 + df['flag_pattern'] * 1.8
            + df['channel_pattern'] * 0.5 + df['cup_handle_pattern'] * 1.3 + df['rectangle_pattern'] * 0.4
        )
        count = 999; bars = []
        for v_ in has_any:
            count = 0 if v_ else min(count + 1, 999)
            bars.append(count)
        df['pattern_age'] = bars
        return df

    # ══════════════════════════════════════════════════════════
    # HARMONIC PATTERNS
    # ══════════════════════════════════════════════════════════
    def detect_harmonic_patterns(self, df, zigzag_pct=0.01, confirmation_bars=3):
        df = df.copy()
        n  = len(df)
        for col in ['harmonic_pattern', 'harmonic_type', 'harmonic_direction',
                    'harmonic_strength', 'harmonic_prz', 'harmonic_prz_high',
                    'harmonic_prz_low', 'harmonic_valid']:
            df[col] = 0.0

        PATS = {
            'gartley':   {'AB_XA': (0.618, 0.618), 'BC_AB': (0.382, 0.886), 'CD_BC': (1.272, 1.618), 'AD_XA': (0.786, 0.786), 'sc': 4, 'prz_fib': 0.786},
            'butterfly': {'AB_XA': (0.786, 0.786), 'BC_AB': (0.382, 0.886), 'CD_BC': (1.618, 2.618), 'AD_XA': (1.272, 1.618), 'sc': 3, 'prz_fib': 1.272},
            'bat':       {'AB_XA': (0.382, 0.500), 'BC_AB': (0.382, 0.886), 'CD_BC': (1.618, 2.618), 'AD_XA': (0.886, 0.886), 'sc': 3, 'prz_fib': 0.886},
            'crab':      {'AB_XA': (0.382, 0.618), 'BC_AB': (0.382, 0.886), 'CD_BC': (2.240, 3.618), 'AD_XA': (1.618, 1.618), 'sc': 2, 'prz_fib': 1.618},
            'shark':     {'AB_XA': (0.446, 0.618), 'BC_AB': (1.130, 1.618), 'CD_BC': (0.886, 1.130), 'AD_XA': (0.886, 1.130), 'sc': 2, 'prz_fib': 0.886},
            'cypher':    {'AB_XA': (0.382, 0.618), 'BC_AB': (1.130, 1.414), 'CD_BC': (0.786, 0.786), 'AD_XA': (0.786, 0.786), 'sc': 2, 'prz_fib': 0.786},
        }

        hi_idx, lo_idx = zigzag_swings_non_repaint(
            df['high'], df['low'],
            pct_thresh=zigzag_pct, confirmation_bars=confirmation_bars
        )
        swings = sorted(
            [{'idx': i, 'price': df['high'].iloc[i], 'type': 'H'} for i in hi_idx]
            + [{'idx': i, 'price': df['low'].iloc[i],  'type': 'L'} for i in lo_idx],
            key=lambda x: x['idx']
        )
        closes = df['close'].values

        for i in range(4, len(swings)):
            pts    = swings[i - 4:i + 1]
            types  = [p['type']  for p in pts]
            prices = [p['price'] for p in pts]
            idxs   = [p['idx']   for p in pts]
            Di     = idxs[4]
            if Di >= n:
                continue
            is_bear = (types == ['H', 'L', 'H', 'L', 'H'])
            is_bull = (types == ['L', 'H', 'L', 'H', 'L'])
            if not (is_bear or is_bull):
                continue
            X_p, A, B, C, D = prices
            XA = abs(A - X_p); AB = abs(B - A)
            BC = abs(C - B);   CD = abs(D - C); AD = abs(D - A)
            if any(v < 1e-9 for v in [XA, AB, BC, CD]):
                continue
            ab_xa = leg_ratio(XA, AB); bc_ab = leg_ratio(AB, BC)
            cd_bc = leg_ratio(BC, CD); ad_xa = leg_ratio(XA, AD)
            t = FIB_TOL
            for pn, r in PATS.items():
                la, ha = r['AB_XA']; lb, hb = r['BC_AB']
                lc, hc = r['CD_BC']; ld, hd = r['AD_XA']
                if (la - t <= ab_xa <= ha + t and lb - t <= bc_ab <= hb + t
                        and lc - t <= cd_bc <= hc + t and ld - t <= ad_xa <= hd + t):
                    acc = 1.0 - (
                        abs(ab_xa - (la + ha) / 2) / (ha - la + 0.01)
                        + abs(bc_ab - (lb + hb) / 2) / (hb - lb + 0.01)
                        + abs(cd_bc - (lc + hc) / 2) / (hc - lc + 0.01)
                    ) / 3
                    prz_c = (
                        X_p + (A - X_p) * r['prz_fib'] if is_bull
                        else X_p - (X_p - A) * r['prz_fib']
                    )
                    atr_d = max(df['atr'].iloc[Di], 1e-9)
                    df.at[Di, 'harmonic_pattern']   = 1.0
                    df.at[Di, 'harmonic_type']      = float(r['sc'])
                    df.at[Di, 'harmonic_direction'] = -1.0 if is_bear else 1.0
                    df.at[Di, 'harmonic_strength']  = max(0.0, min(1.0, acc))
                    df.at[Di, 'harmonic_prz']       = 1.0
                    df.at[Di, 'harmonic_prz_high']  = prz_c + atr_d * 0.6
                    df.at[Di, 'harmonic_prz_low']   = prz_c - atr_d * 0.6
                    df.at[Di, 'harmonic_valid']     = float(
                        (prz_c - atr_d * 0.6) <= closes[Di] <= (prz_c + atr_d * 0.6)
                    )
                    break
        return df

    # ══════════════════════════════════════════════════════════
    # ELLIOTT WAVE
    # ══════════════════════════════════════════════════════════
    def detect_elliott_wave(self, df, zigzag_pct=0.01, confirmation_bars=3):
        df = df.copy()
        n  = len(df)
        ew_cols = [
            'elliott_impulse', 'elliott_wave_num', 'elliott_corrective',
            'elliott_wave3', 'elliott_bullish', 'elliott_strength',
            'elliott_extended_w3', 'elliott_diagonal', 'elliott_valid',
            'elliott_w1_len', 'elliott_w3_len', 'elliott_w5_len'
        ]
        for col in ew_cols:
            df[col] = 0.0

        hi_idx, lo_idx = zigzag_swings_non_repaint(
            df['high'], df['low'],
            pct_thresh=zigzag_pct, confirmation_bars=confirmation_bars
        )
        swings = sorted(
            [{'idx': i, 'price': df['high'].iloc[i], 'type': 'H'} for i in hi_idx]
            + [{'idx': i, 'price': df['low'].iloc[i],  'type': 'L'} for i in lo_idx],
            key=lambda x: x['idx']
        )
        atr = df['atr'].values

        for i in range(4, len(swings)):
            pts    = swings[i - 4:i + 1]
            types  = [p['type']  for p in pts]
            prices = [p['price'] for p in pts]
            idxs   = [p['idx']   for p in pts]

            if types == ['L', 'H', 'L', 'H', 'L']:
                w0, w1, w2, w3, w4 = prices
                l1 = w1 - w0; l2 = w1 - w2; l3 = w3 - w2; l4 = w3 - w4
                l5 = abs(prices[4] - w4)
                valid = True
                if l1 <= 0 or l3 <= 0: valid = False
                if w2 <= w0:            valid = False
                if w4 <= w1:            valid = False
                if l3 < l1 * 0.85:     valid = False
                w2_r = l2 / (l1 + 1e-9)
                if not (0.236 <= w2_r <= 0.900): valid = False
                if valid:
                    w4_r = l4 / (l3 + 1e-9)
                    ext  = l3 > l1 * 1.618
                    alt  = not (w2_r > 0.5 and w4_r > 0.5)
                    w5ok = abs(l5 - l1) / (l1 + 1e-9) < 0.35
                    qb   = 1.0 + (0.25 if ext else 0) + (0.15 if alt else 0) + (0.10 if w5ok else 0)
                    ci   = idxs[-1]
                    if ci < n:
                        ai = max(atr[ci], 1e-9)
                        df.at[ci, 'elliott_impulse']  = 1.0
                        df.at[ci, 'elliott_wave_num'] = 5.0
                        df.at[ci, 'elliott_bullish']  = 1.0
                        df.at[ci, 'elliott_valid']    = 1.0
                        df.at[ci, 'elliott_strength'] = min(1.0, l3 / (ai * 5) * qb)
                        df.at[ci, 'elliott_w1_len']   = l1 / ai
                        df.at[ci, 'elliott_w3_len']   = l3 / ai
                        df.at[ci, 'elliott_w5_len']   = l5 / ai
                    w3i = idxs[3]
                    if w3i < n:
                        aw = max(atr[w3i], 1e-9)
                        df.at[w3i, 'elliott_wave3']       = 1.0
                        df.at[w3i, 'elliott_impulse']     = 1.0
                        df.at[w3i, 'elliott_wave_num']    = 3.0
                        df.at[w3i, 'elliott_bullish']     = 1.0
                        df.at[w3i, 'elliott_valid']       = 1.0
                        df.at[w3i, 'elliott_strength']    = min(1.0, l3 / (aw * 3) * qb)
                        df.at[w3i, 'elliott_extended_w3'] = float(ext)

            elif types == ['H', 'L', 'H', 'L', 'H']:
                w0, w1, w2, w3, w4 = prices
                l1 = w0 - w1; l2 = w2 - w1; l3 = w2 - w3; l4 = w4 - w3
                l5 = abs(prices[4] - w4)
                valid = True
                if l1 <= 0 or l3 <= 0: valid = False
                if w2 >= w0:            valid = False
                if w4 >= w1:            valid = False
                if l3 < l1 * 0.85:     valid = False
                w2_r = l2 / (l1 + 1e-9)
                if not (0.236 <= w2_r <= 0.900): valid = False
                if valid:
                    w4_r = l4 / (l3 + 1e-9)
                    ext  = l3 > l1 * 1.618
                    alt  = not (w2_r > 0.5 and w4_r > 0.5)
                    w5ok = abs(l5 - l1) / (l1 + 1e-9) < 0.35
                    qb   = 1.0 + (0.25 if ext else 0) + (0.15 if alt else 0) + (0.10 if w5ok else 0)
                    ci   = idxs[-1]
                    if ci < n:
                        ai = max(atr[ci], 1e-9)
                        df.at[ci, 'elliott_impulse']  = 1.0
                        df.at[ci, 'elliott_wave_num'] = 5.0
                        df.at[ci, 'elliott_bullish']  = 0.0
                        df.at[ci, 'elliott_valid']    = 1.0
                        df.at[ci, 'elliott_strength'] = min(1.0, l3 / (ai * 5) * qb)
                        df.at[ci, 'elliott_w1_len']   = l1 / ai
                        df.at[ci, 'elliott_w3_len']   = l3 / ai
                        df.at[ci, 'elliott_w5_len']   = l5 / ai
                    w3i = idxs[3]
                    if w3i < n:
                        aw = max(atr[w3i], 1e-9)
                        df.at[w3i, 'elliott_wave3']       = 1.0
                        df.at[w3i, 'elliott_impulse']     = 1.0
                        df.at[w3i, 'elliott_wave_num']    = 3.0
                        df.at[w3i, 'elliott_bullish']     = 0.0
                        df.at[w3i, 'elliott_valid']       = 1.0
                        df.at[w3i, 'elliott_strength']    = min(1.0, l3 / (aw * 3) * qb)
                        df.at[w3i, 'elliott_extended_w3'] = float(ext)

            if types in [['L', 'H', 'L', 'H', 'L'], ['H', 'L', 'H', 'L', 'H']]:
                legs = [abs(prices[j + 1] - prices[j]) for j in range(4)]
                if all(legs[j] < legs[j - 1] for j in range(1, 4)):
                    ci = idxs[-1]
                    if ci < n:
                        df.at[ci, 'elliott_diagonal'] = 1.0
                        df.at[ci, 'elliott_bullish']  = float(types == ['L', 'H', 'L', 'H', 'L'])
                        df.at[ci, 'elliott_valid']    = 1.0

        for i in range(2, len(swings)):
            pts    = swings[i - 2:i + 1]
            types  = [p['type']  for p in pts]
            prices = [p['price'] for p in pts]
            ci     = pts[-1]['idx']
            if ci >= n:
                continue
            if types == ['H', 'L', 'H']:
                A, B, C = prices; lA = A - B; lB = C - B
                if lA > 0 and lB > 0 and 0.382 <= lB / (lA + 1e-9) <= 1.618:
                    df.at[ci, 'elliott_corrective'] = 1.0
                    df.at[ci, 'elliott_bullish']    = 1.0
                    df.at[ci, 'elliott_valid']      = 1.0
            elif types == ['L', 'H', 'L']:
                A, B, C = prices; lA = B - A; lB = B - C
                if lA > 0 and lB > 0 and 0.382 <= lB / (lA + 1e-9) <= 1.618:
                    df.at[ci, 'elliott_corrective'] = 1.0
                    df.at[ci, 'elliott_bullish']    = 0.0
                    df.at[ci, 'elliott_valid']      = 1.0
        return df

    # ══════════════════════════════════════════════════════════
    # PATTERN META
    # ══════════════════════════════════════════════════════════
    def add_pattern_meta(self, df, max_age=20):
        df = df.copy()

        def _s(col, w=1.0, vcol=None):
            base = df[col].fillna(0) if col in df.columns else pd.Series(0.0, index=df.index)
            if vcol:
                vv = df[vcol].fillna(0) if vcol in df.columns else pd.Series(1.0, index=df.index)
                return base * w * vv
            return base * w

        pcols = [
            'hs_pattern', 'double_pattern', 'triple_pattern', 'triangle_pattern',
            'flag_pattern', 'wedge_pattern', 'channel_pattern',
            'cup_handle_pattern', 'rectangle_pattern',
            'harmonic_pattern', 'elliott_impulse', 'elliott_corrective'
        ]
        df['pattern_count'] = df[pcols].clip(0, 1).sum(axis=1)

        ew3  = df['elliott_wave3'].clip(0, 1)       if 'elliott_wave3'       in df.columns else pd.Series(0.0, index=df.index)
        ewx3 = df['elliott_extended_w3'].clip(0, 1) if 'elliott_extended_w3' in df.columns else pd.Series(0.0, index=df.index)

        df['pattern_cluster'] = (
            _s('harmonic_pattern') + _s('hs_pattern') + _s('double_pattern')
            + _s('triple_pattern') + ew3 + ewx3
        )
        d_mean = df[[c for c in ['hs_direction', 'double_direction', 'triple_direction',
                                  'harmonic_direction'] if c in df.columns]].mean(axis=1).abs()
        df['cluster_boost'] = (df['pattern_cluster'] * (1.0 + d_mean)).fillna(df['pattern_cluster'])
        df['strong_cluster'] = (df['cluster_boost'] >= 2.0).astype(float)

        df['pattern_quality'] = (
            _s('harmonic_strength',  3.0, 'harmonic_valid')
            + _s('hs_strength',      2.5, 'hs_valid')
            + _s('elliott_strength', 2.2, 'elliott_valid')
            + _s('triple_strength',  2.0, 'triple_valid')
            + _s('cup_handle_strength', 1.8, 'cup_handle_valid')
            + _s('double_strength',  1.5, 'double_valid')
            + _s('triangle_strength',1.3)
            + _s('flag_strength',    1.2)
            + _s('wedge_strength',   1.0)
            + _s('channel_strength', 0.8)
            + _s('rectangle_strength', 0.6)
        )
        qmax = df['pattern_quality'].max()
        df['pattern_quality'] = df['pattern_quality'] / (qmax + 1e-9)

        vcols = [c for c in ['hs_valid', 'double_valid', 'triple_valid',
                              'cup_handle_valid', 'harmonic_valid', 'elliott_valid']
                 if c in df.columns]
        df['pattern_valid'] = (
            (df[vcols].sum(axis=1) > 0).astype(float) if vcols
            else pd.Series(0.0, index=df.index)
        )

        dcols = [c for c in ['hs_direction', 'double_direction', 'triple_direction',
                              'triangle_direction', 'harmonic_direction', 'elliott_bullish']
                 if c in df.columns]
        df['direction_consensus'] = df[dcols].mean(axis=1) if dcols else 0.0

        df['bars_since_pattern'] = df['pattern_age']
        df['pattern_freshness']  = 1.0 / (df['bars_since_pattern'] + 1)
        df['pattern_expired']    = (df['pattern_age'] > max_age).astype(float)

        df['pattern_htf_aligned'] = (
            ((df['direction_consensus'] > 0) & (df['htf_trend'] > 0))
            | ((df['direction_consensus'] < 0) & (df['htf_trend'] < 0))
        ).astype(float)

        if 'pattern_volume_confirm' in df.columns:
            df['pattern_with_volume'] = (
                (df['pattern_count'] >= 1) & (df['pattern_volume_confirm'] == 1)
            ).astype(float)
        else:
            df['pattern_with_volume'] = 0.0

        df['pattern_score'] = (
            df['pattern_quality'] * df['pattern_freshness']
            * (1.0 + df['pattern_htf_aligned'] * 0.6)
            * (1.0 + df['pattern_with_volume'] * 0.4)
            * (1.0 + df['pattern_valid'] * 0.5)
        )

        # ★ v7.0: multi-confirmation score
        df['multi_confirm_score'] = (
            (df['pattern_valid'].astype(float)) +
            (df['pattern_htf_aligned'].astype(float)) +
            ((df['adx'] > 20).astype(float) if 'adx' in df.columns else 0) +
            (df['vol_surge'].astype(float) if 'vol_surge' in df.columns else 0)
        )

        if 'harmonic_prz_high' in df.columns:
            prz_h = df['harmonic_prz_high'].shift(1).fillna(0.0)
            prz_l = df['harmonic_prz_low'].shift(1).fillna(0.0)
            df['in_prz']      = ((df['close'] >= prz_l) & (df['close'] <= prz_h) & (prz_h > 0)).astype(float)
            df['dist_to_prz'] = (df['close'] - (prz_h + prz_l) / 2).abs() / (df['atr'] + 1e-9)
        else:
            df['in_prz']      = 0.0
            df['dist_to_prz'] = 0.0

        return df

    def create_features(self, df, config, shift=True):
        w  = config.get('pattern_window',    20)
        hr = config.get('htf_resample',      None)
        zp = config.get('zigzag_pct',        0.01)
        ma = config.get('pattern_max_age',   20)
        cb = config.get('confirmation_bars',  3)

        df = df.reset_index(drop=True).copy()
        df = self.add_base_features(df)
        df = self.add_htf_trend(df, htf_resample=hr)
        df = self.add_regime_features(df)
        df = self.add_order_flow(df)
        df = self.detect_classic_patterns(df, window=w, zigzag_pct=zp,
                                           max_age=ma, confirmation_bars=cb)
        df = self.detect_harmonic_patterns(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.detect_elliott_wave(df, zigzag_pct=zp, confirmation_bars=cb)
        df = self.add_pattern_meta(df, max_age=ma)

        lag_cols = ['rsi', 'macd_hist', 'mfi', 'bb_pctb', 'volatility',
                    'pattern_score', 'direction_consensus', 'stoch_rsi_k',
                    'cvd_norm', 'obv_slope_norm', 'rsi_divergence',
                    'adx', 'trend_strength', 'vol_ratio']
        for col in lag_cols:
            if col in df.columns:
                df[f'{col}_lag1'] = df[col].shift(1)
                df[f'{col}_lag2'] = df[col].shift(2)

        excl = {'datetime', 'open', 'high', 'low', 'close', 'volume', 'hour', 'dow'}
        if shift:
            for col in [c for c in df.columns if c not in excl]:
                df[col] = df[col].shift(1)

        df = df.ffill().fillna(0)
        df.replace([np.inf, -np.inf], 0, inplace=True)
        warmup = max(10, min(60, len(df) // 10))
        df = df.iloc[warmup:].copy()

        thresh = int(len(df) * 0.3)
        df = df.dropna(axis=1, thresh=thresh)
        df = df.ffill().fillna(0)
        df.replace([np.inf, -np.inf], 0, inplace=True)

        excl_f = {'datetime', 'open', 'high', 'low', 'close', 'volume',
                  'future_close', 'future_high', 'future_low',
                  'pct_change', 'up_potential', 'down_potential', 'target'}
        self.feature_columns = [c for c in df.columns if c not in excl_f]
        logging.info(f"Features: {len(self.feature_columns)}")
        return df

    # ★ v7.0: create_target محسَّن — متوازن بين Buy وSell
        return df

    def build(self, df, config=None):
        # Live inference: the training signature is
        # `create_features(self, df, config, shift=True)`.
        # `config` is REQUIRED positional. HTF is read inside via
        # `config.get('htf_resample')` — so if the caller didn't supply one,
        # we pass an empty dict and add_htf_trend defensively zeros the HTF
        # columns.
        cfg = config or {}
        try:
            return self.create_features(df, cfg, shift=True)
        except TypeError:
            # Legacy variants without `shift` kwarg
            return self.create_features(df, cfg)


class ETHICTFeatureEngineerLive2:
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
        # البيتكوين بيتداول 24/7 من غير إغلاق ويكند زي الفوركس/المعادن —
        # سيولة السبت/الأحد أضعف عادة وأكتر عرضة لحركات مصطنعة (stop hunts)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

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

    def add_volume_features(self, df):
        """
        فيتشورز فوليوم حقيقي — ميزة موجودة في الكريبتو ومش موجودة أصلاً في
        موديلات الدهب/الفضة (فوليوم الفوركس/المعادن غالباً tick volume
        تقريبي، لكن BTC/USD وETH/USD عندهم فوليوم تداول حقيقي من البورصة).
        كان الفوليوم متسحوب من TwelveData بس متستخدمش في أي فيتشور خالص —
        فرصة ضايعة، خصوصاً إن مفهوم "effort vs result" (فوليوم مقابل الحركة)
        قريب جداً من منطق ICT نفسه (liquidity grabs، فخاخ السيولة).
        """
        df = df.copy()
        if "volume" not in df.columns or df["volume"].fillna(0).sum() == 0:
            return df  # احتياط لو مفيش فوليوم حقيقي لأي سبب

        vol = df["volume"]
        vol_ma20 = vol.rolling(20, min_periods=5).mean()
        vol_std20 = vol.rolling(20, min_periods=5).std()
        df["volume_z"] = ((vol - vol_ma20) / (vol_std20 + 1e-9)).clip(-4, 4)
        df["volume_ma_ratio"] = (vol / (vol_ma20 + 1e-9)).clip(0, 10)

        is_up = (df["close"] > df["open"]).astype(float)
        is_down = (df["close"] < df["open"]).astype(float)
        up_vol = (vol * is_up).rolling(20, min_periods=5).sum()
        down_vol = (vol * is_down).rolling(20, min_periods=5).sum()
        df["up_down_volume_ratio"] = (up_vol / (down_vol + 1e-9)).clip(0, 10)

        # OBV (On-Balance Volume) وانحرافه عن اتجاهه المعتاد — تراكم/توزيع
        obv_dir = np.sign(df["close"].diff()).fillna(0)
        obv = (obv_dir * vol).cumsum()
        obv_ma = obv.rolling(20, min_periods=5).mean()
        obv_std = obv.rolling(20, min_periods=5).std()
        df["obv_z"] = ((obv - obv_ma) / (obv_std + 1e-9)).clip(-4, 4)

        # Effort vs Result: فوليوم عالي + رينج صغير = احتمال امتصاص سيولة
        # (absorption) — فوليوم واطي + رينج كبير = حركة هشة ممكن ترجع
        # (فخ سيولة كلاسيكي). ده مباشرة بيدعم فيتشورز الـliquidity/FVG
        # الموجودة بالفعل بمعلومة مكانتش متاحة قبل كده.
        range_ma = df["candle_range"].rolling(20, min_periods=5).mean()
        range_std = df["candle_range"].rolling(20, min_periods=5).std()
        range_z = ((df["candle_range"] - range_ma) / (range_std + 1e-9)).clip(-4, 4)
        df["effort_vs_result"] = (df["volume_z"] - range_z).clip(-6, 6)

        return df

    def add_eth_btc_ratio(self, df):
        # ★ ETH v1: نسبة ETH/BTC — المؤشر الأشهر لقياس "altcoin season" مقابل
        # هيمنة البيتكوين. ارتفاع النسبة = سيولة بتتحرك ناحية ETH (ريسك أعلى)،
        # انخفاضها = رجوع السيولة لـ BTC كملاذ أكثر أماناً داخل الكريبتو.
        df = df.copy()
        if "btc_close" not in df.columns:
            return df
        eth_close_safe = df["close"].replace(0, np.nan)
        btc_close_safe = df["btc_close"].replace(0, np.nan)
        ratio = eth_close_safe / btc_close_safe
        ratio_ma = ratio.rolling(50, min_periods=10).mean()
        ratio_std = ratio.rolling(50, min_periods=10).std()

        df["eth_btc_ratio"] = ratio
        df["eth_btc_ratio_ma50"] = ratio_ma
        df["eth_btc_ratio_z"] = ((ratio - ratio_ma) / (ratio_std + 1e-9)).clip(-4, 4)
        # pct_change على سلسلة ممكن يبقى فيها NaN من أول الداتا (قبل ما تغطية
        # BTC تبدأ) — لو أي fillna(0) حصل قبل الخطوة دي، القسمة هتطلع inf.
        # الحماية هنا صريحة بدل ما نعتمد بس على إن حد تاني مايعملش fillna(0) قبلها.
        df["eth_btc_ratio_chg_10"] = ratio.pct_change(10).replace([np.inf, -np.inf], np.nan)

        if "returns" in df.columns:
            btc_returns = df["btc_close"].pct_change().replace([np.inf, -np.inf], np.nan)
            df["eth_btc_return_diff"] = df["returns"] - btc_returns

        df.drop(columns=["btc_close"], inplace=True)
        return df

    def add_eth_specific(self, df):
        # ★ ETH-specific features — تكمل مفاهيم ICT بخصائص سلوك ETH تحديداً
        df = df.copy()
        c, h, l = df["close"], df["high"], df["low"]

        # 1) قوة جلسة أمريكا — ETH بيستجيب بقوة لساعات تداول DeFi/CEX الأمريكية
        us_hours = ((df["hour"] >= 13) & (df["hour"] <= 21)).astype(float)
        vol_ratio_safe = df.get("volume_ma_ratio", pd.Series(1.0, index=df.index))
        df["us_session_strength"] = us_hours * vol_ratio_safe * df["atr_pct"].fillna(0)

        # 2) سيولة الويكند الضعيفة — ETH نشاطه بيقل في الويكند أكتر من BTC نسبياً
        df["weekend_low_liquidity"] = df["is_weekend"] * vol_ratio_safe

        # 3) تكتل التقلب (volatility clustering) — ETH معروف بيه بوضوح
        vol_20 = df["atr_pct"].rolling(20, min_periods=5).std()
        df["vol_of_vol"] = vol_20
        df["vol_of_vol_ratio"] = vol_20 / (vol_20.rolling(50, min_periods=10).mean() + 1e-9)

        # 4) قوة الاختراق فوق/تحت آخر 20 شمعة (يكمل مفهوم liquidity sweep في ICT)
        roll_high20 = h.shift(1).rolling(20, min_periods=5).max()
        roll_low20 = l.shift(1).rolling(20, min_periods=5).min()
        atr_safe = df["atr"].replace(0, np.nan)
        df["breakout_up_intensity"] = ((c - roll_high20) / (atr_safe + 1e-9)).clip(-5, 5).fillna(0)
        df["breakout_dn_intensity"] = ((roll_low20 - c) / (atr_safe + 1e-9)).clip(-5, 5).fillna(0)

        # 5) استمرارية الاتجاه (momentum persistence) — يكمل market_structure_trend
        ret_sign = np.sign(df["returns"].fillna(0))
        df["momentum_persistence_10"] = ret_sign.rolling(10, min_periods=3).sum() / 10.0

        return df

    # ══════════════════════════════════════════════════════════════
    # v4: FEATURE CLUSTERS ADDED TO STRENGTHEN THE SIGNAL
    # ══════════════════════════════════════════════════════════════
    def add_time_since_features(self, df):
        """
        v4: عدد الشموع من آخر مرة كل إشارة ICT مهمة اتحققت.
        السبب: الكود الحالي بيعامل FVG عمرها 2 شمعة زي FVG عمرها 200 —
        بس في الواقع الإشارات الطازجة أقوى بمراحل. ده feature بيحوّل
        state لحظي إلى context زمني، وده من أعلى تحسينات ML impact
        في تحويل event-based signals لـ predictive features.
        """
        df = df.copy()
        events = [
            "bos_up", "bos_down", "choch_bullish", "choch_bearish",
            "fvg_bullish", "fvg_bearish",
            "liquidity_sweep_up", "liquidity_sweep_down",
            "displacement_bullish", "displacement_bearish",
            "liquidity_raid_up", "liquidity_raid_down",
            "inducement_bull", "inducement_bear",
        ]
        max_gap = 500   # سقف عشان لو حدث ما ظهرش أبداً، الرقم مايبقاش inf
        for ev in events:
            if ev not in df.columns:
                continue
            # عدد الشموع من آخر حدوث (0 = بيحصل الآن، 1 = آخر شمعة، إلخ)
            positions = np.arange(len(df))
            last_event_pos = pd.Series(
                np.where(df[ev].values == 1, positions, np.nan),
                index=df.index,
            ).ffill()
            bars_since = (positions - last_event_pos.values)
            bars_since = np.where(np.isnan(bars_since), max_gap, bars_since)
            bars_since = np.clip(bars_since, 0, max_gap)
            df[f"bars_since_{ev}"] = bars_since
            # freshness score: بيتلاشى exponentially — إشارة عمرها 5 شموع
            # قوية جداً، 20 شمعة متوسطة، 100 شمعة تقريباً ملهاش أي تأثير
            df[f"{ev}_freshness"] = np.exp(-bars_since / 15.0)
        return df

    def add_multi_scale_momentum(self, df):
        """
        v4: عوائد على مقاييس زمنية متعددة، كلها معايرة بـ ATR الحالي.
        السبب: العائد الخام على 5 شموع في سوق هادي بيبقى مختلف تماماً
        عن العائد على 5 شموع في سوق مضطرب — معايرته بـ ATR بتخليه
        قابل للمقارنة عبر الأنظمة (regimes). موديل بيشوف زخم على 3
        مقاييس ممكن يمسك تلاقيات (convergence/divergence) مخفية.
        """
        df = df.copy()
        c = df["close"]
        atr = df["atr"].replace(0, np.nan)
        for w in [3, 5, 10, 20, 50]:
            ret_w = (c - c.shift(w)) / c.shift(w)
            df[f"return_{w}"] = ret_w
            # معايرة بـ ATR — عائد نسبة لتقلب الشمعة الحالية
            df[f"return_{w}_atr"] = (
                (c - c.shift(w)) / (atr * np.sqrt(w) + 1e-9)
            ).clip(-8, 8)
        # divergence بين المقاييس: هل الزخم القصير في نفس اتجاه الطويل؟
        df["momentum_alignment"] = (
            np.sign(df["return_5"].fillna(0))
            * np.sign(df["return_20"].fillna(0))
        )
        df["momentum_divergence_5_50"] = (
            df["return_5_atr"].fillna(0) - df["return_50_atr"].fillna(0)
        )
        return df

    def add_regime_features(self, df):
        """
        v4: فيتشورز بتوصف الـ market regime نفسه، مش الحركة اللحظية.
        نفس setup في regime trending vs ranging نتائجه مختلفة —
        الموديل محتاج يعرف الفرق ده صراحة.
        """
        df = df.copy()
        r = df["returns"]

        # 1) skewness/kurtosis للعوائد — بتوصف شكل توزيع الحركة
        # (skew سالب = ذيول هبوطية أكبر = خطر، skew موجب = spikes صاعدة)
        df["returns_skew_20"] = r.rolling(20, min_periods=8).skew().fillna(0).clip(-5, 5)
        df["returns_kurt_20"] = r.rolling(20, min_periods=8).kurt().fillna(0).clip(-5, 15)

        # 2) percentile rank للـ ATR الحالي مقابل آخر 200 شمعة
        # = هل احنا في تقلب أعلى/أقل من العادي؟
        atr_pct = df["atr_pct"]
        df["atr_percentile_200"] = (
            atr_pct.rolling(200, min_periods=30)
            .apply(lambda x: (x < x.iloc[-1]).mean() if len(x) > 0 else 0.5, raw=False)
        ).fillna(0.5)

        # 3) trend strength عبر EMA slope التصاعدي/التنازلي بشكل مستقر
        ema50 = df["ema_50"]
        ema50_slope = (ema50 - ema50.shift(10)) / (ema50.shift(10) + 1e-9)
        df["trend_slope_50"] = ema50_slope.fillna(0).clip(-0.2, 0.2)
        df["trend_slope_50_abs"] = ema50_slope.abs().fillna(0).clip(0, 0.2)

        # 4) consecutive up/down close streaks — مؤشر exhaustion محتمل
        c = df["close"]
        up_bar = (c > c.shift(1)).astype(int)
        dn_bar = (c < c.shift(1)).astype(int)
        # streaks بتُعاد تصفيرها عند كل تغيير اتجاه
        df["up_streak"] = up_bar.groupby((up_bar != up_bar.shift()).cumsum()).cumcount() * up_bar
        df["dn_streak"] = dn_bar.groupby((dn_bar != dn_bar.shift()).cumsum()).cumcount() * dn_bar

        # 5) volume-return correlation — لما الفوليوم بيتحرك مع الحركة
        # (agreement) الأداء عادة أفضل من اللما بيتباعد (divergence)
        if "volume" in df.columns and df["volume"].fillna(0).sum() > 0:
            vol_change = df["volume"].pct_change().replace([np.inf, -np.inf], np.nan)
            df["volume_return_corr_20"] = (
                r.rolling(20, min_periods=8).corr(vol_change).fillna(0).clip(-1, 1)
            )
        else:
            df["volume_return_corr_20"] = 0.0

        return df

    def add_ict_crosses(self, df):
        """
        v4: تركيبات ICT عالية القيمة (feature crosses).
        السبب: XGBoost بيكتشف تفاعلات pairwise كويس، بس التفاعلات من 4-5
        متغيرات بتضيع منه غالباً. الـ setups دي معروفة في تعليم ICT إن
        قوتها في التجمع (confluence) — نضيفها كـ features جاهزة.
        """
        df = df.copy()

        def _safe(col, default=0):
            return df[col] if col in df.columns else pd.Series(default, index=df.index)

        # 1) "perfect bull setup" الكلاسيكي: FVG صاعد + في OTE + displacement مؤكد
        # + BOS صاعد. لو كل ده مجتمع في شمعة واحدة، ده أقوى setup في ICT
        df["ict_perfect_bull"] = (
            _safe("fvg_bullish") * _safe("in_ote_bullish")
            * _safe("displacement_confirmed_bull") * _safe("bos_up")
        )
        df["ict_perfect_bear"] = (
            _safe("fvg_bearish") * _safe("in_ote_bearish")
            * _safe("displacement_confirmed_bear") * _safe("bos_down")
        )

        # 2) "sweep reversal" setup: liquidity sweep + في OTE للاتجاه المعاكس
        # + order block طازج. النموذج الأشهر لـ ICT trap reversal
        df["ict_bull_sweep_reversal"] = (
            _safe("liquidity_sweep_down") * _safe("in_ote_bullish")
            * _safe("price_inside_bull_ob")
        )
        df["ict_bear_sweep_reversal"] = (
            _safe("liquidity_sweep_up") * _safe("in_ote_bearish")
            * _safe("price_inside_bear_ob")
        )

        # 3) breaker + retest — لما order block اتكسر واتحول لدور معاكس
        df["ict_bull_breaker_retest"] = (
            _safe("bull_breaker_block") * _safe("in_ote_bullish")
        )
        df["ict_bear_breaker_retest"] = (
            _safe("bear_breaker_block") * _safe("in_ote_bearish")
        )

        # 4) killzone × confluence — الإشارة القوية في الوقت الصح
        df["ict_bull_killzone_confluence"] = (
            _safe("ict_confluence_bull")
            * (_safe("kz_london_open") + _safe("kz_ny_am") + _safe("kz_silver_bullet_am"))
        )
        df["ict_bear_killzone_confluence"] = (
            _safe("ict_confluence_bear")
            * (_safe("kz_london_open") + _safe("kz_ny_am") + _safe("kz_silver_bullet_am"))
        )

        # 5) HTF-aligned confluence signal (لو الـ HTF trend مدموج، هيتحسب في training.py)
        # موجود هنا كـ placeholder — القيم الفعلية بتُحسب لما merge_htf_bias بيتنفذ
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
        df = self.add_volume_features(df)
        df = self.add_eth_btc_ratio(df)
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
        df = self.add_eth_specific(df)

        # ★ v4: features جديدة قوية تتحسب بعد كل الـ ICT events خلصت
        df = self.add_time_since_features(df)   # كم شمعة من آخر حدوث لكل إشارة
        df = self.add_multi_scale_momentum(df)  # زخم على 3/5/10/20/50 شمعة معايراً بـ ATR
        df = self.add_regime_features(df)       # regime وصف حالة السوق نفسه
        df = self.add_ict_crosses(df)           # تركيبات ICT عالية القيمة (perfect setups)

        exclude_from_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap", "is_friday", "is_weekend",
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
        # نافذة أصغر بكتير من 50 (ATR=14، eth_btc_ratio بـ
        # min_periods=10)، فالفلور الآمن الحقيقي أقرب لـ 20-25 صف.
        warmup = max(20, len(df) // 20)
        df = df.iloc[warmup:].copy()
        # شبكة أمان أخيرة: أي inf ناتج من أي فيتشور (حالي أو مستقبلي) بيتحول
        # لـNaN هنا قبل الـffill/fillna، عشان محدش يوصل لـRobustScaler.fit
        # ويسيبه يطلع "Input X contains infinity".
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
        df = df.ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                          "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    def build(self, df, config=None):
        # Live inference: attach `btc_close` before running so add_*_btc_ratio
        # can compute the cross-asset ratio (SOL/BTC or ETH/BTC).
        # The training method is fully defensive — if btc_close is missing
        # it returns the df unchanged, so we never hard-fail.
        cfg = config or {}
        try:
            return self.create_features(df, cfg)
        except TypeError:
            # ICT/SMC create_features signatures may accept only (df)
            return self.create_features(df)


class SOLICTFeatureEngineerLive2:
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
        # البيتكوين بيتداول 24/7 من غير إغلاق ويكند زي الفوركس/المعادن —
        # سيولة السبت/الأحد أضعف عادة وأكتر عرضة لحركات مصطنعة (stop hunts)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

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

    def add_volume_features(self, df):
        """
        فيتشورز فوليوم حقيقي — ميزة موجودة في الكريبتو ومش موجودة أصلاً في
        موديلات الدهب/الفضة (فوليوم الفوركس/المعادن غالباً tick volume
        تقريبي، لكن BTC/USD وETH/USD عندهم فوليوم تداول حقيقي من البورصة).
        كان الفوليوم متسحوب من TwelveData بس متستخدمش في أي فيتشور خالص —
        فرصة ضايعة، خصوصاً إن مفهوم "effort vs result" (فوليوم مقابل الحركة)
        قريب جداً من منطق ICT نفسه (liquidity grabs، فخاخ السيولة).
        """
        df = df.copy()
        if "volume" not in df.columns or df["volume"].fillna(0).sum() == 0:
            return df  # احتياط لو مفيش فوليوم حقيقي لأي سبب

        vol = df["volume"]
        vol_ma20 = vol.rolling(20, min_periods=5).mean()
        vol_std20 = vol.rolling(20, min_periods=5).std()
        df["volume_z"] = ((vol - vol_ma20) / (vol_std20 + 1e-9)).clip(-4, 4)
        df["volume_ma_ratio"] = (vol / (vol_ma20 + 1e-9)).clip(0, 10)

        is_up = (df["close"] > df["open"]).astype(float)
        is_down = (df["close"] < df["open"]).astype(float)
        up_vol = (vol * is_up).rolling(20, min_periods=5).sum()
        down_vol = (vol * is_down).rolling(20, min_periods=5).sum()
        df["up_down_volume_ratio"] = (up_vol / (down_vol + 1e-9)).clip(0, 10)

        # OBV (On-Balance Volume) وانحرافه عن اتجاهه المعتاد — تراكم/توزيع
        obv_dir = np.sign(df["close"].diff()).fillna(0)
        obv = (obv_dir * vol).cumsum()
        obv_ma = obv.rolling(20, min_periods=5).mean()
        obv_std = obv.rolling(20, min_periods=5).std()
        df["obv_z"] = ((obv - obv_ma) / (obv_std + 1e-9)).clip(-4, 4)

        # Effort vs Result: فوليوم عالي + رينج صغير = احتمال امتصاص سيولة
        # (absorption) — فوليوم واطي + رينج كبير = حركة هشة ممكن ترجع
        # (فخ سيولة كلاسيكي). ده مباشرة بيدعم فيتشورز الـliquidity/FVG
        # الموجودة بالفعل بمعلومة مكانتش متاحة قبل كده.
        range_ma = df["candle_range"].rolling(20, min_periods=5).mean()
        range_std = df["candle_range"].rolling(20, min_periods=5).std()
        range_z = ((df["candle_range"] - range_ma) / (range_std + 1e-9)).clip(-4, 4)
        df["effort_vs_result"] = (df["volume_z"] - range_z).clip(-6, 6)

        return df

    def add_sol_btc_ratio(self, df):
        # ★ SOL: نسبة SOL/BTC — مؤشر altcoin dominance الأشهر.
        # ارتفاع النسبة = altseason شغّال + SOL بيتفوق (higher-beta risk-on).
        # انخفاضها = رجوع لـ BTC (SOL بيتضرر أكتر من ETH لأنه أعلى beta).
        df = df.copy()
        if "btc_close" not in df.columns:
            return df
        sol_close_safe = df["close"].replace(0, np.nan)
        btc_close_safe = df["btc_close"].replace(0, np.nan)
        ratio = sol_close_safe / btc_close_safe
        ratio_ma = ratio.rolling(50, min_periods=10).mean()
        ratio_std = ratio.rolling(50, min_periods=10).std()

        df["sol_btc_ratio"] = ratio
        df["sol_btc_ratio_ma50"] = ratio_ma
        df["sol_btc_ratio_z"] = ((ratio - ratio_ma) / (ratio_std + 1e-9)).clip(-4, 4)
        # pct_change حماية من inf — نفس منطق ETH v1
        df["sol_btc_ratio_chg_10"] = ratio.pct_change(10).replace([np.inf, -np.inf], np.nan)

        if "returns" in df.columns:
            btc_returns = df["btc_close"].pct_change().replace([np.inf, -np.inf], np.nan)
            df["sol_btc_return_diff"] = df["returns"] - btc_returns

        df.drop(columns=["btc_close"], inplace=True)
        return df

    def add_sol_specific(self, df):
        # ★ SOL-specific features — SOL يتميز بحركات انفجارية، V-recoveries،
        # whale volume shocks، وسلوك memecoin-driven في الويكند.
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]
        v = df["volume"] if "volume" in df.columns else pd.Series(0, index=df.index)

        # 1) US Session Strength — SOL heavy US concentration (weight 1.3x)
        us_hours = ((df["hour"] >= 13) & (df["hour"] <= 21)).astype(float)
        vol_ratio_safe = df.get("volume_ma_ratio", pd.Series(1.0, index=df.index))
        df["us_session_strength"] = us_hours * vol_ratio_safe * df["atr_pct"].fillna(0) * 1.3

        # 2) Weekend Memecoin Activity — SOL memecoin ecosystem thrives Fri-Sun
        # (على عكس ETH DeFi اللي بيقل نشاطه في الويكند)
        df["weekend_memecoin_activity"] = (
            df["is_weekend"] * vol_ratio_safe * df["atr_pct"].fillna(0)
        )

        # 3) Explosive Move Detector — SOL famous for >3σ moves (pump/dump)
        returns = df["returns"] if "returns" in df.columns else c.pct_change()
        ret_std_20 = returns.rolling(20, min_periods=5).std()
        ret_mean_20 = returns.rolling(20, min_periods=5).mean()
        z_score = (returns - ret_mean_20) / (ret_std_20 + 1e-9)
        df["explosive_move_up"] = (z_score > 3.0).astype(int)
        df["explosive_move_dn"] = (z_score < -3.0).astype(int)
        df["explosive_intensity"] = z_score.clip(-5, 5).fillna(0)
        df["recent_explosion_up"] = df["explosive_move_up"].rolling(5, min_periods=1).max()
        df["recent_explosion_dn"] = df["explosive_move_dn"].rolling(5, min_periods=1).max()

        # 4) V-Recovery Signal — SOL famous for sharp bounces after drops
        low_5 = l.rolling(5, min_periods=1).min()
        high_5 = h.rolling(5, min_periods=1).max()
        drop_5 = (high_5 - low_5) / (c + 1e-9)
        v_recovery_ratio = (c - low_5) / ((high_5 - low_5) + 1e-9)
        df["v_recovery_signal"] = (
            (drop_5 > 0.04).astype(int) * (v_recovery_ratio > 0.6).astype(int)
        )
        df["v_recovery_strength"] = (v_recovery_ratio * drop_5).fillna(0)

        # 5) Volume Shock — whale activity (SOL concentrated holdings)
        vol_ma_20 = v.rolling(20, min_periods=5).mean()
        vol_std_20 = v.rolling(20, min_periods=5).std()
        vol_z = (v - vol_ma_20) / (vol_std_20 + 1e-9)
        df["vol_shock"] = (vol_z > 2.5).astype(int)
        df["vol_shock_intensity"] = vol_z.clip(-3, 5).fillna(0)
        df["recent_vol_shock"] = df["vol_shock"].rolling(10, min_periods=1).max()

        # 6) Distance from ATH — SOL cycle-sensitive (crashed 96% في 2022)
        ath_running = c.expanding(min_periods=1).max()
        df["dist_from_ath"] = ((ath_running - c) / (ath_running + 1e-9)).clip(0, 1)
        df["near_ath"] = (df["dist_from_ath"] < 0.05).astype(int)

        # 7) Volatility Clustering (kept from ETH — universal)
        vol_20 = df["atr_pct"].rolling(20, min_periods=5).std()
        df["vol_of_vol"] = vol_20
        df["vol_of_vol_ratio"] = (vol_20 / (vol_20.rolling(50, min_periods=10).mean() + 1e-9)).fillna(0)

        # 8) Breakout Intensity (kept from ETH — universal for ICT)
        roll_high20 = h.shift(1).rolling(20, min_periods=5).max()
        roll_low20 = l.shift(1).rolling(20, min_periods=5).min()
        atr_safe = df["atr"].replace(0, np.nan)
        df["breakout_up_intensity"] = ((c - roll_high20) / (atr_safe + 1e-9)).clip(-5, 5).fillna(0)
        df["breakout_dn_intensity"] = ((roll_low20 - c) / (atr_safe + 1e-9)).clip(-5, 5).fillna(0)

        # 9) Momentum Persistence + SOL Trend Runs (SOL trends run very long)
        ret_sign = np.sign(returns.fillna(0))
        df["momentum_persistence_10"] = ret_sign.rolling(10, min_periods=3).sum() / 10.0
        if "ema_50" in df.columns:
            above_ema = (c > df["ema_50"]).astype(int)
            streak_grp = (above_ema != above_ema.shift(1)).cumsum()
            df["trend_run_length"] = (above_ema.groupby(streak_grp).cumcount() + 1)
            df["trend_run_normalized"] = (df["trend_run_length"] / 30.0).clip(0, 3)

        # 10) Pump/Dump Risk Score (SOL susceptible to combined explosion + whale)
        df["pump_risk"] = (
            df["recent_explosion_up"].fillna(0) *
            (df["vol_shock_intensity"].fillna(0) > 2).astype(int)
        )
        df["dump_risk"] = (
            df["recent_explosion_dn"].fillna(0) *
            (df["vol_shock_intensity"].fillna(0) > 2).astype(int)
        )
        return df

    # ══════════════════════════════════════════════════════════════
    # v4: FEATURE CLUSTERS ADDED TO STRENGTHEN THE SIGNAL
    # ══════════════════════════════════════════════════════════════
    def add_time_since_features(self, df):
        """
        v4: عدد الشموع من آخر مرة كل إشارة ICT مهمة اتحققت.
        السبب: الكود الحالي بيعامل FVG عمرها 2 شمعة زي FVG عمرها 200 —
        بس في الواقع الإشارات الطازجة أقوى بمراحل. ده feature بيحوّل
        state لحظي إلى context زمني، وده من أعلى تحسينات ML impact
        في تحويل event-based signals لـ predictive features.
        """
        df = df.copy()
        events = [
            "bos_up", "bos_down", "choch_bullish", "choch_bearish",
            "fvg_bullish", "fvg_bearish",
            "liquidity_sweep_up", "liquidity_sweep_down",
            "displacement_bullish", "displacement_bearish",
            "liquidity_raid_up", "liquidity_raid_down",
            "inducement_bull", "inducement_bear",
        ]
        max_gap = 500   # سقف عشان لو حدث ما ظهرش أبداً، الرقم مايبقاش inf
        for ev in events:
            if ev not in df.columns:
                continue
            # عدد الشموع من آخر حدوث (0 = بيحصل الآن، 1 = آخر شمعة، إلخ)
            positions = np.arange(len(df))
            last_event_pos = pd.Series(
                np.where(df[ev].values == 1, positions, np.nan),
                index=df.index,
            ).ffill()
            bars_since = (positions - last_event_pos.values)
            bars_since = np.where(np.isnan(bars_since), max_gap, bars_since)
            bars_since = np.clip(bars_since, 0, max_gap)
            df[f"bars_since_{ev}"] = bars_since
            # freshness score: بيتلاشى exponentially — إشارة عمرها 5 شموع
            # قوية جداً، 20 شمعة متوسطة، 100 شمعة تقريباً ملهاش أي تأثير
            df[f"{ev}_freshness"] = np.exp(-bars_since / 15.0)
        return df

    def add_multi_scale_momentum(self, df):
        """
        v4: عوائد على مقاييس زمنية متعددة، كلها معايرة بـ ATR الحالي.
        السبب: العائد الخام على 5 شموع في سوق هادي بيبقى مختلف تماماً
        عن العائد على 5 شموع في سوق مضطرب — معايرته بـ ATR بتخليه
        قابل للمقارنة عبر الأنظمة (regimes). موديل بيشوف زخم على 3
        مقاييس ممكن يمسك تلاقيات (convergence/divergence) مخفية.
        """
        df = df.copy()
        c = df["close"]
        atr = df["atr"].replace(0, np.nan)
        for w in [3, 5, 10, 20, 50]:
            ret_w = (c - c.shift(w)) / c.shift(w)
            df[f"return_{w}"] = ret_w
            # معايرة بـ ATR — عائد نسبة لتقلب الشمعة الحالية
            df[f"return_{w}_atr"] = (
                (c - c.shift(w)) / (atr * np.sqrt(w) + 1e-9)
            ).clip(-8, 8)
        # divergence بين المقاييس: هل الزخم القصير في نفس اتجاه الطويل؟
        df["momentum_alignment"] = (
            np.sign(df["return_5"].fillna(0))
            * np.sign(df["return_20"].fillna(0))
        )
        df["momentum_divergence_5_50"] = (
            df["return_5_atr"].fillna(0) - df["return_50_atr"].fillna(0)
        )
        return df

    def add_regime_features(self, df):
        """
        v4: فيتشورز بتوصف الـ market regime نفسه، مش الحركة اللحظية.
        نفس setup في regime trending vs ranging نتائجه مختلفة —
        الموديل محتاج يعرف الفرق ده صراحة.
        """
        df = df.copy()
        r = df["returns"]

        # 1) skewness/kurtosis للعوائد — بتوصف شكل توزيع الحركة
        # (skew سالب = ذيول هبوطية أكبر = خطر، skew موجب = spikes صاعدة)
        df["returns_skew_20"] = r.rolling(20, min_periods=8).skew().fillna(0).clip(-5, 5)
        df["returns_kurt_20"] = r.rolling(20, min_periods=8).kurt().fillna(0).clip(-5, 15)

        # 2) percentile rank للـ ATR الحالي مقابل آخر 200 شمعة
        # = هل احنا في تقلب أعلى/أقل من العادي؟
        atr_pct = df["atr_pct"]
        df["atr_percentile_200"] = (
            atr_pct.rolling(200, min_periods=30)
            .apply(lambda x: (x < x.iloc[-1]).mean() if len(x) > 0 else 0.5, raw=False)
        ).fillna(0.5)

        # 3) trend strength عبر EMA slope التصاعدي/التنازلي بشكل مستقر
        ema50 = df["ema_50"]
        ema50_slope = (ema50 - ema50.shift(10)) / (ema50.shift(10) + 1e-9)
        df["trend_slope_50"] = ema50_slope.fillna(0).clip(-0.2, 0.2)
        df["trend_slope_50_abs"] = ema50_slope.abs().fillna(0).clip(0, 0.2)

        # 4) consecutive up/down close streaks — مؤشر exhaustion محتمل
        c = df["close"]
        up_bar = (c > c.shift(1)).astype(int)
        dn_bar = (c < c.shift(1)).astype(int)
        # streaks بتُعاد تصفيرها عند كل تغيير اتجاه
        df["up_streak"] = up_bar.groupby((up_bar != up_bar.shift()).cumsum()).cumcount() * up_bar
        df["dn_streak"] = dn_bar.groupby((dn_bar != dn_bar.shift()).cumsum()).cumcount() * dn_bar

        # 5) volume-return correlation — لما الفوليوم بيتحرك مع الحركة
        # (agreement) الأداء عادة أفضل من اللما بيتباعد (divergence)
        if "volume" in df.columns and df["volume"].fillna(0).sum() > 0:
            vol_change = df["volume"].pct_change().replace([np.inf, -np.inf], np.nan)
            df["volume_return_corr_20"] = (
                r.rolling(20, min_periods=8).corr(vol_change).fillna(0).clip(-1, 1)
            )
        else:
            df["volume_return_corr_20"] = 0.0

        return df

    def add_ict_crosses(self, df):
        """
        v4: تركيبات ICT عالية القيمة (feature crosses).
        السبب: XGBoost بيكتشف تفاعلات pairwise كويس، بس التفاعلات من 4-5
        متغيرات بتضيع منه غالباً. الـ setups دي معروفة في تعليم ICT إن
        قوتها في التجمع (confluence) — نضيفها كـ features جاهزة.
        """
        df = df.copy()

        def _safe(col, default=0):
            return df[col] if col in df.columns else pd.Series(default, index=df.index)

        # 1) "perfect bull setup" الكلاسيكي: FVG صاعد + في OTE + displacement مؤكد
        # + BOS صاعد. لو كل ده مجتمع في شمعة واحدة، ده أقوى setup في ICT
        df["ict_perfect_bull"] = (
            _safe("fvg_bullish") * _safe("in_ote_bullish")
            * _safe("displacement_confirmed_bull") * _safe("bos_up")
        )
        df["ict_perfect_bear"] = (
            _safe("fvg_bearish") * _safe("in_ote_bearish")
            * _safe("displacement_confirmed_bear") * _safe("bos_down")
        )

        # 2) "sweep reversal" setup: liquidity sweep + في OTE للاتجاه المعاكس
        # + order block طازج. النموذج الأشهر لـ ICT trap reversal
        df["ict_bull_sweep_reversal"] = (
            _safe("liquidity_sweep_down") * _safe("in_ote_bullish")
            * _safe("price_inside_bull_ob")
        )
        df["ict_bear_sweep_reversal"] = (
            _safe("liquidity_sweep_up") * _safe("in_ote_bearish")
            * _safe("price_inside_bear_ob")
        )

        # 3) breaker + retest — لما order block اتكسر واتحول لدور معاكس
        df["ict_bull_breaker_retest"] = (
            _safe("bull_breaker_block") * _safe("in_ote_bullish")
        )
        df["ict_bear_breaker_retest"] = (
            _safe("bear_breaker_block") * _safe("in_ote_bearish")
        )

        # 4) killzone × confluence — الإشارة القوية في الوقت الصح
        df["ict_bull_killzone_confluence"] = (
            _safe("ict_confluence_bull")
            * (_safe("kz_london_open") + _safe("kz_ny_am") + _safe("kz_silver_bullet_am"))
        )
        df["ict_bear_killzone_confluence"] = (
            _safe("ict_confluence_bear")
            * (_safe("kz_london_open") + _safe("kz_ny_am") + _safe("kz_silver_bullet_am"))
        )

        # 5) HTF-aligned confluence signal (لو الـ HTF trend مدموج، هيتحسب في training.py)
        # موجود هنا كـ placeholder — القيم الفعلية بتُحسب لما merge_htf_bias بيتنفذ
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
        df = self.add_volume_features(df)
        df = self.add_sol_btc_ratio(df)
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
        df = self.add_sol_specific(df)

        # ★ v4: features جديدة قوية تتحسب بعد كل الـ ICT events خلصت
        df = self.add_time_since_features(df)   # كم شمعة من آخر حدوث لكل إشارة
        df = self.add_multi_scale_momentum(df)  # زخم على 3/5/10/20/50 شمعة معايراً بـ ATR
        df = self.add_regime_features(df)       # regime وصف حالة السوق نفسه
        df = self.add_ict_crosses(df)           # تركيبات ICT عالية القيمة (perfect setups)

        exclude_from_shift = [
            "datetime", "open", "high", "low", "close", "volume",
            "hour", "day_of_week", "hour_sin", "hour_cos",
            "is_asia", "is_london", "is_ny", "is_overlap", "is_friday", "is_weekend",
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
        # نافذة أصغر بكتير من 50 (ATR=14، eth_btc_ratio بـ
        # min_periods=10)، فالفلور الآمن الحقيقي أقرب لـ 20-25 صف.
        warmup = max(20, len(df) // 20)
        df = df.iloc[warmup:].copy()
        # شبكة أمان أخيرة: أي inf ناتج من أي فيتشور (حالي أو مستقبلي) بيتحول
        # لـNaN هنا قبل الـffill/fillna، عشان محدش يوصل لـRobustScaler.fit
        # ويسيبه يطلع "Input X contains infinity".
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
        df = df.ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                          "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    def build(self, df, config=None):
        # Live inference: attach `btc_close` before running so add_*_btc_ratio
        # can compute the cross-asset ratio (SOL/BTC or ETH/BTC).
        # The training method is fully defensive — if btc_close is missing
        # it returns the df unchanged, so we never hard-fail.
        cfg = config or {}
        try:
            return self.create_features(df, cfg)
        except TypeError:
            # ICT/SMC create_features signatures may accept only (df)
            return self.create_features(df)


class ETHSMCFeatureEngineerLive:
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

        # ── فيتشور خاص بالبيتكوين: is_weekend ──────────────────────
        # عكس الفوركس/المعادن، البيتكوين بيتداول 24/7 بما فيها الويكند،
        # لكن السيولة الفعلية (خصوصاً من اللاعبين المؤسساتيين ومنصات
        # العقود الكبيرة) بتقل بوضوح السبت/الأحد. سيولة أقل = دفتر أوامر
        # أرق = سهولة أكبر في صيد السيولة (stop hunts) وفتيل مبالغ فيه
        # بحركة صغيرة نسبياً — ده مباشرة بيأثر على تفسير الـ Order
        # Blocks/FVG/Liquidity Sweeps في نفس الشمعة، فمن المفيد الموديل
        # يعرف إننا في ويكند صراحة.
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

        # ICT Kill Zones التقريبية (UTC) — لو عايز دقة بالثانية اربطها
        # بتوقيت نيويورك الفعلي مع مراعاة DST. "Silver Bullet" هنا اسم
        # مفهوم ICT الأصلي (نافذة 10-11 صباحاً بتوقيت نيويورك) ومالوش
        # أي علاقة بمعدن الفضة — الاسم اتسابك زي ما هو للحفاظ على نفس
        # تسمية الفيتشورز عبر كل موديلات الأسرة. البيتكوين مالوش "جلسات"
        # مؤسساتية رسمية زي الفوركس، لكن فتح عقود CME وتدفقات الـ ETF
        # لسه بتركّز حوالين ساعات السوق الأمريكي/الأوروبي التقليدية،
        # فالفيتشورز دي لسه معقولة كمؤشرات وقت، مش بنفس القوة المفاهيمية
        # اللي عندها في الفوركس.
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

        # ── Trend Strength (خاص بتحسين الفريمات البطيئة) ────────────
        # نتائج التدريب الفعلية بيّنت إن الفريمات البطيئة (2h/4h/1d/1W)
        # أضعف بوضوح من السريعة. سبب محتمل: منهجية SMC هنا مبنية أساساً
        # حول انعكاس/صيد سيولة (mean-reversion flavour)، لكن البيتكوين
        # على الفريمات الكبيرة معروف تاريخياً باتجاهات ممتدة قوية
        # (secular trends) أكتر من الفضة/الدهب. فيتشور trend_strength =
        # المسافة بين السعر والـ EMA200 مطبَّعة بالـ ATR — بيدّي الموديل
        # مقياس مباشر لـ"إحنا في اتجاه قوي ولا سوق عرضي؟"، يفيد كسياق
        # إضافي بجانب فيتشورز SMC، خصوصاً على الفريمات البطيئة.
        atr_safe_trend = df["atr"].replace(0, np.nan)
        df["trend_strength"] = ((c - df["ema_200"]) / (atr_safe_trend + 1e-9)).fillna(0).clip(-10, 10)
        df["ema50_200_dist_atr"] = ((df["ema_50"] - df["ema_200"]) / (atr_safe_trend + 1e-9)).fillna(0).clip(-10, 10)

        df["body_size"] = (c - o).abs()
        df["candle_range"] = (h - l)
        df["upper_wick"] = h - c.where(c >= o, o)
        df["lower_wick"] = c.where(c <= o, o) - l
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["returns"] = c.pct_change()
        return df

    # ── 2ب) Volume Features — خاص بالبيتكوين ────────────────────────
    # الفوركس/المعادن سبوت غالباً حجمها صفر أو tick volume مش حقيقي
    # (لذلك الموديل الأصلي كان بيتجاهل الفوليوم تماماً — عمود موجود بس
    # مش داخل فيتشورز الموديل خالص). البيتكوين مختلف: مزودين زي
    # TwelveData بيرجّعوا حجم تداول مجمّع حقيقي من منصات كبيرة، وده
    # فيتشور مهم فعلياً في منهجية SMC — إزاحة (displacement) أو كسر
    # هيكل (BOS) بفوليوم عالي أقوى بكتير دليلاً على تدفق مؤسساتي حقيقي
    # من نفس الحركة بفوليوم ضعيف (ممكن تكون حركة سيولة رقيقة سهل
    # ارتدادها). لو مزود البيانات رجّع فوليوم صفر لأي سبب (خطة API لا
    # تدعمه)، الفيتشورز دي هتطلع كلها صفر/محايدة تلقائياً ومش هتكسر
    # حاجة — بس هتفقد قيمتها الإضافية.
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
    # eq_tol اتوسّع شوية عن نسخة الفضة/الدهب (0.0008) لـ 0.0012 — حركة
    # البيتكوين اللحظية أخشن نسبياً (noise أعلى)، فتولرانس أضيق كان
    # هيفوّت equal highs/lows حقيقية بسبب فروق سعرية تافهة مش جوهرية.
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
        breaker_component_bull = df.get("bull_breaker_strength", pd.Series(0, index=df.index)).fillna(0)
        breaker_component_bear = df.get("bear_breaker_strength", pd.Series(0, index=df.index)).fillna(0)

        # ── تأكيد فوليوم للإزاحة (خاص بالبيتكوين) ──────────────────
        # لو فيه فوليوم حقيقي فعلاً في البيانات، إزاحة (displacement)
        # بفوليوم مرتفع (relative_volume≥1.5) دليل أقوى على تدفق مؤسساتي
        # حقيقي من نفس الإزاحة بفوليوم عادي — بنستخدم multiplier ناعم
        # (0.7-1.0) مش بوابة صفر/واحد، عشان ما نلغيش الإشارة تماماً لو
        # الفوليوم متوسط. لو مفيش فوليوم حقيقي في البيانات أصلاً (مثلاً
        # مزود بيرجّع صفر)، الـ multiplier بيتثبّت على 1.0 دايماً — يعني
        # الفورمولا بترجع لنفس سلوك نسخة الفضة/الدهب الأصلية بالظبط.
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

    # ══════════════════════════════════════════════════════════════════
    # ★ v_eth: 5 FEATURE CLUSTERS ADDED TO STRENGTHEN SIGNAL
    # ══════════════════════════════════════════════════════════════════
    def add_eth_specific(self, df):
        """★ ETH-specific features (ما بيمشيش على BTC نفسه)."""
        df = df.copy()
        c, h, l = df["close"], df["high"], df["low"]

        # 1) قوة جلسة أمريكا — ETH بيستجيب بقوة لساعات DeFi/CEX الأمريكية
        us_hours = ((df["hour"] >= 13) & (df["hour"] <= 21)).astype(float)
        vol_ratio = df.get("relative_volume", pd.Series(1.0, index=df.index))
        df["us_session_strength"] = us_hours * vol_ratio * df["atr_pct"].fillna(0)

        # 2) سيولة الويكند الضعيفة (ETH يقل نشاطه أكتر من BTC في الويكند)
        df["weekend_low_liquidity"] = df["is_weekend"] * vol_ratio

        # 3) تكتل التقلب — ETH معروف بيه (volatility clustering)
        vol_20 = df["atr_pct"].rolling(20, min_periods=5).std()
        df["vol_of_vol"] = vol_20
        df["vol_of_vol_ratio"] = vol_20 / (vol_20.rolling(50, min_periods=10).mean() + 1e-9)

        # 4) قوة الاختراق فوق/تحت آخر 20 شمعة (يكمل liquidity sweep)
        roll_high20 = h.shift(1).rolling(20, min_periods=5).max()
        roll_low20 = l.shift(1).rolling(20, min_periods=5).min()
        atr_safe = df["atr"].replace(0, np.nan)
        df["breakout_up_intensity"] = ((c - roll_high20) / (atr_safe + 1e-9)).clip(-5, 5).fillna(0)
        df["breakout_dn_intensity"] = ((roll_low20 - c) / (atr_safe + 1e-9)).clip(-5, 5).fillna(0)

        # 5) استمرارية الاتجاه (momentum persistence)
        ret_sign = np.sign(df["returns"].fillna(0))
        df["momentum_persistence_10"] = ret_sign.rolling(10, min_periods=3).sum() / 10.0
        return df

    def add_time_since_features(self, df):
        """★ v_eth: عمر كل إشارة SMC (بالشموع) — freshness مهم جداً."""
        df = df.copy()
        events = [
            "bos_up", "bos_down", "choch_bullish", "choch_bearish",
            "fvg_bullish", "fvg_bearish",
            "liquidity_sweep_up", "liquidity_sweep_down",
            "displacement_bullish", "displacement_bearish",
            "liquidity_raid_up", "liquidity_raid_down",
            "inducement_bull", "inducement_bear",
        ]
        max_gap = 500
        for ev in events:
            if ev not in df.columns:
                continue
            positions = np.arange(len(df))
            last_event_pos = pd.Series(
                np.where(df[ev].values == 1, positions, np.nan),
                index=df.index,
            ).ffill()
            bars_since = (positions - last_event_pos.values)
            bars_since = np.where(np.isnan(bars_since), max_gap, bars_since)
            bars_since = np.clip(bars_since, 0, max_gap)
            df[f"bars_since_{ev}"] = bars_since
            # exponential freshness decay: عمر 15 شمعة → قوة نصف تقريباً
            df[f"{ev}_freshness"] = np.exp(-bars_since / 15.0)
        return df

    def add_multi_scale_momentum(self, df):
        """★ v_eth: عوائد على 5 مقاييس زمنية معايرة بـ ATR."""
        df = df.copy()
        c = df["close"]
        atr = df["atr"].replace(0, np.nan)
        for w in [3, 5, 10, 20, 50]:
            ret_w = (c - c.shift(w)) / c.shift(w)
            df[f"return_{w}"] = ret_w
            df[f"return_{w}_atr"] = (
                (c - c.shift(w)) / (atr * np.sqrt(w) + 1e-9)
            ).clip(-8, 8)
        df["momentum_alignment"] = (
            np.sign(df["return_5"].fillna(0))
            * np.sign(df["return_20"].fillna(0))
        )
        df["momentum_divergence_5_50"] = (
            df["return_5_atr"].fillna(0) - df["return_50_atr"].fillna(0)
        )
        return df

    def add_regime_features(self, df):
        """★ v_eth: فيتشورز بتوصف الـ market regime نفسه."""
        df = df.copy()
        r = df["returns"]
        df["returns_skew_20"] = r.rolling(20, min_periods=8).skew().fillna(0).clip(-5, 5)
        df["returns_kurt_20"] = r.rolling(20, min_periods=8).kurt().fillna(0).clip(-5, 15)

        atr_pct = df["atr_pct"]
        df["atr_percentile_200"] = (
            atr_pct.rolling(200, min_periods=30)
            .apply(lambda x: (x < x.iloc[-1]).mean() if len(x) > 0 else 0.5, raw=False)
        ).fillna(0.5)

        ema50 = df["ema_50"]
        ema50_slope = (ema50 - ema50.shift(10)) / (ema50.shift(10) + 1e-9)
        df["trend_slope_50"] = ema50_slope.fillna(0).clip(-0.2, 0.2)
        df["trend_slope_50_abs"] = ema50_slope.abs().fillna(0).clip(0, 0.2)

        c = df["close"]
        up_bar = (c > c.shift(1)).astype(int)
        dn_bar = (c < c.shift(1)).astype(int)
        df["up_streak"] = up_bar.groupby((up_bar != up_bar.shift()).cumsum()).cumcount() * up_bar
        df["dn_streak"] = dn_bar.groupby((dn_bar != dn_bar.shift()).cumsum()).cumcount() * dn_bar

        if "volume" in df.columns and df["volume"].fillna(0).sum() > 0:
            vol_change = df["volume"].pct_change().replace([np.inf, -np.inf], np.nan)
            df["volume_return_corr_20"] = (
                r.rolling(20, min_periods=8).corr(vol_change).fillna(0).clip(-1, 1)
            )
        else:
            df["volume_return_corr_20"] = 0.0
        return df

    def add_smc_crosses(self, df):
        """★ v_eth: تركيبات SMC عالية القيمة (perfect setups)."""
        df = df.copy()
        def _safe(col, default=0):
            return df[col] if col in df.columns else pd.Series(default, index=df.index)

        # Perfect bull setup: FVG صاعد + OTE + displacement مؤكد + BOS
        df["smc_perfect_bull"] = (
            _safe("fvg_bullish") * _safe("in_ote_bullish")
            * _safe("displacement_confirmed_bull") * _safe("bos_up")
        )
        df["smc_perfect_bear"] = (
            _safe("fvg_bearish") * _safe("in_ote_bearish")
            * _safe("displacement_confirmed_bear") * _safe("bos_down")
        )
        # Sweep reversal: liquidity sweep + OTE عكس الاتجاه + OB طازج
        df["smc_bull_sweep_reversal"] = (
            _safe("liquidity_sweep_down") * _safe("in_ote_bullish")
            * _safe("price_inside_bull_ob")
        )
        df["smc_bear_sweep_reversal"] = (
            _safe("liquidity_sweep_up") * _safe("in_ote_bearish")
            * _safe("price_inside_bear_ob")
        )
        # Breaker + retest
        df["smc_bull_breaker_retest"] = (
            _safe("bull_breaker_block") * _safe("in_ote_bullish")
        )
        df["smc_bear_breaker_retest"] = (
            _safe("bear_breaker_block") * _safe("in_ote_bearish")
        )
        # Confluence × killzone
        df["smc_bull_killzone_conf"] = (
            _safe("smc_confluence_bull")
            * (_safe("kz_london_open") + _safe("kz_ny_am") + _safe("kz_silver_bullet_am"))
        )
        df["smc_bear_killzone_conf"] = (
            _safe("smc_confluence_bear")
            * (_safe("kz_london_open") + _safe("kz_ny_am") + _safe("kz_silver_bullet_am"))
        )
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
        df = self.add_premium_discount(df)
        df = self.add_displacement(df)
        df = self.add_inducement(df)
        df = self.add_liquidity_void_raid(df)
        df = self.add_session_momentum(df)
        df = self.add_confluence_score(df, has_real_volume=has_real_volume)

        # ★ v_eth: 5 clusters جديدة تُحسب بعد كل SMC events خلصت
        df = self.add_eth_specific(df)         # ETH-specific behavioral features
        df = self.add_time_since_features(df)  # عمر كل إشارة SMC
        df = self.add_multi_scale_momentum(df) # زخم على 3/5/10/20/50
        df = self.add_regime_features(df)      # وصف حالة السوق
        df = self.add_smc_crosses(df)          # تركيبات SMC عالية القيمة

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

        # ── شبكة أمان عامة ضد ±inf ────────────────────────────────
        # ظهرت مشكلة فعلية أثناء التدريب: RobustScaler بيرفض أي عمود
        # فيه ±inf (ValueError: Input X contains infinity)، وده حصل
        # بسبب باگ محدد في حساب eth_btc_ratio_change_20 (pct_change على
        # صفر). تم إصلاح الباگ الأصلي، لكن كمان بنضيف هنا شبكة أمان
        # عامة على كل الأعمدة: أي ±inf (من أي فيتشور حالي أو مستقبلي،
        # معروف أو مش متوقع) بيتحول لـ NaN قبل الـ ffill/fillna العادية
        # تحت، بدل ما يتسرب لحد الـ scaler ويكسر التدريب بالكامل.
        n_inf = int(np.isinf(df.select_dtypes(include=[np.number])).sum().sum())
        if n_inf > 0:
            logging.warning(f"لقيت {n_inf} قيمة ±inf في الفيتشورز — بتتحول لـ NaN "
                             f"(هتتعوّض بـ ffill/0 زي أي NaN تاني)")
            df = df.replace([np.inf, -np.inf], np.nan)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        warmup = max(50, len(df) // 20)
        df = df.iloc[warmup:].copy()
        df = df.ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                          "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    def build(self, df, config=None):
        # Live inference: attach `btc_close` before running so add_*_btc_ratio
        # can compute the cross-asset ratio (SOL/BTC or ETH/BTC).
        # The training method is fully defensive — if btc_close is missing
        # it returns the df unchanged, so we never hard-fail.
        cfg = config or {}
        try:
            return self.create_features(df, cfg)
        except TypeError:
            # ICT/SMC create_features signatures may accept only (df)
            return self.create_features(df)


class SOLSMCFeatureEngineerLive:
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


        atr_safe_trend = df["atr"].replace(0, np.nan)
        df["trend_strength"] = ((c - df["ema_200"]) / (atr_safe_trend + 1e-9)).fillna(0).clip(-10, 10)
        df["ema50_200_dist_atr"] = ((df["ema_50"] - df["ema_200"]) / (atr_safe_trend + 1e-9)).fillna(0).clip(-10, 10)

        df["body_size"] = (c - o).abs()
        df["candle_range"] = (h - l)
        df["upper_wick"] = h - c.where(c >= o, o)
        df["lower_wick"] = c.where(c <= o, o) - l
        df["close_position"] = (c - l) / (h - l + 1e-9)
        df["returns"] = c.pct_change()
        return df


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
    # eq_tol أوسع من ETH (0.0012 → 0.0015) — SOL noise أعلى بكتير
    # من ETH بسبب pump-and-dump ومحدودية السيولة، فتولرانس أضيق كان
    # هيفوّت equal highs/lows حقيقية بسبب فروق سعرية تافهة مش جوهرية.
    def add_liquidity(self, df, eq_tol=0.0015, sweep_lookback=20):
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
        breaker_component_bull = df.get("bull_breaker_strength", pd.Series(0, index=df.index)).fillna(0)
        breaker_component_bear = df.get("bear_breaker_strength", pd.Series(0, index=df.index)).fillna(0)

        # ── تأكيد فوليوم للإزاحة (خاص بالبيتكوين) ──────────────────
        # لو فيه فوليوم حقيقي فعلاً في البيانات، إزاحة (displacement)
        # بفوليوم مرتفع (relative_volume≥1.5) دليل أقوى على تدفق مؤسساتي
        # حقيقي من نفس الإزاحة بفوليوم عادي — بنستخدم multiplier ناعم
        # (0.7-1.0) مش بوابة صفر/واحد، عشان ما نلغيش الإشارة تماماً لو
        # الفوليوم متوسط. لو مفيش فوليوم حقيقي في البيانات أصلاً (مثلاً
        # مزود بيرجّع صفر)، الـ multiplier بيتثبّت على 1.0 دايماً — يعني
        # الفورمولا بترجع لنفس سلوك نسخة الفضة/الدهب الأصلية بالظبط.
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

    # ══════════════════════════════════════════════════════════════════
    # ★ v_sol: 8 FEATURE CLUSTERS TAILORED TO SOL/USD BEHAVIOR
    # ══════════════════════════════════════════════════════════════════
    def add_sol_specific(self, df):
        """★ SOL-specific features — SOL يتميز بـ:
              • حركات انفجارية (>3σ) من pump-and-dump شائعة
              • V-shaped recoveries بعد الشلالات الحادة
              • Whale volume shocks (concentrated holdings)
              • Trend runs طويلة جداً في الاتجاهين
              • Weekend memecoin ecosystem activity
              • US session dominance (Solana US-heavy)
              • حساسية عالية لـ ATH (crashed 96% في 2022)
        """
        df = df.copy()
        c, h, l, o = df["close"], df["high"], df["low"], df["open"]
        v = df["volume"] if "volume" in df.columns else pd.Series(0, index=df.index)

        # 1) US Session Strength — SOL heavy US concentration (staking, DeFi, memecoins)
        us_hours = ((df["hour"] >= 13) & (df["hour"] <= 21)).astype(float)
        vol_ratio = df.get("relative_volume", pd.Series(1.0, index=df.index))
        df["us_session_strength"] = us_hours * vol_ratio * df["atr_pct"].fillna(0) * 1.3  # ★ SOL: 1.3× weight

        # 2) Weekend Memecoin Activity — SOL memecoin ecosystem thrives on weekends
        # (unlike ETH DeFi which slows down). Fri-Sun sees pumps from memecoin community.
        df["weekend_memecoin_activity"] = (
            df["is_weekend"] * vol_ratio * df["atr_pct"].fillna(0)
        )

        # 3) Explosive Move Detector — SOL famous for >3σ moves (pump/dump)
        returns = df["returns"] if "returns" in df.columns else c.pct_change()
        ret_std_20 = returns.rolling(20, min_periods=5).std()
        ret_mean_20 = returns.rolling(20, min_periods=5).mean()
        z_score = (returns - ret_mean_20) / (ret_std_20 + 1e-9)
        df["explosive_move_up"] = (z_score > 3.0).astype(int)
        df["explosive_move_dn"] = (z_score < -3.0).astype(int)
        df["explosive_intensity"] = z_score.clip(-5, 5).fillna(0)
        df["recent_explosion_up"] = df["explosive_move_up"].rolling(5, min_periods=1).max()
        df["recent_explosion_dn"] = df["explosive_move_dn"].rolling(5, min_periods=1).max()

        # 4) V-Recovery Signal — SOL famous for sharp bounces after drops
        # يكشف الحالة: drop >4% في آخر 5 شمعات ثم إغلاق فوق midpoint السقوط
        low_5 = l.rolling(5, min_periods=1).min()
        high_5 = h.rolling(5, min_periods=1).max()
        drop_5 = (high_5 - low_5) / (c + 1e-9)
        v_recovery_ratio = (c - low_5) / ((high_5 - low_5) + 1e-9)
        df["v_recovery_signal"] = (
            (drop_5 > 0.04).astype(int) * (v_recovery_ratio > 0.6).astype(int)
        )
        df["v_recovery_strength"] = (v_recovery_ratio * drop_5).fillna(0)

        # 5) Volume Shock — whale activity (SOL has concentrated holdings)
        vol_ma_20 = v.rolling(20, min_periods=5).mean()
        vol_std_20 = v.rolling(20, min_periods=5).std()
        vol_z = (v - vol_ma_20) / (vol_std_20 + 1e-9)
        df["vol_shock"] = (vol_z > 2.5).astype(int)
        df["vol_shock_intensity"] = vol_z.clip(-3, 5).fillna(0)
        df["recent_vol_shock"] = df["vol_shock"].rolling(10, min_periods=1).max()

        # 6) Distance from ATH — SOL cycle-sensitive (crashed 96% في 2022!)
        ath_running = c.expanding(min_periods=1).max()
        df["dist_from_ath"] = ((ath_running - c) / (ath_running + 1e-9)).clip(0, 1)
        df["near_ath"] = (df["dist_from_ath"] < 0.05).astype(int)

        # 7) Volatility Clustering + Breakout Intensity (universal — kept from ETH)
        vol_20 = df["atr_pct"].rolling(20, min_periods=5).std()
        df["vol_of_vol"] = vol_20
        df["vol_of_vol_ratio"] = (vol_20 / (vol_20.rolling(50, min_periods=10).mean() + 1e-9)).fillna(0)
        roll_high20 = h.shift(1).rolling(20, min_periods=5).max()
        roll_low20 = l.shift(1).rolling(20, min_periods=5).min()
        atr_safe = df["atr"].replace(0, np.nan)
        df["breakout_up_intensity"] = ((c - roll_high20) / (atr_safe + 1e-9)).clip(-5, 5).fillna(0)
        df["breakout_dn_intensity"] = ((roll_low20 - c) / (atr_safe + 1e-9)).clip(-5, 5).fillna(0)

        # 8) Momentum Persistence + SOL-specific Trend Runs
        # SOL trends run very long in both directions — track length above/below EMA20
        ret_sign = np.sign(returns.fillna(0))
        df["momentum_persistence_10"] = ret_sign.rolling(10, min_periods=3).sum() / 10.0
        if "ema_50" in df.columns:
            above_ema = (c > df["ema_50"]).astype(int)
            streak_grp = (above_ema != above_ema.shift(1)).cumsum()
            df["trend_run_length"] = (above_ema.groupby(streak_grp).cumcount() + 1)
            df["trend_run_normalized"] = (df["trend_run_length"] / 30.0).clip(0, 3)

        # 9) Pump-and-Dump Risk Score (SOL susceptible to pumps + dumps)
        df["pump_risk"] = (
            df["recent_explosion_up"].fillna(0) *
            (df["vol_shock_intensity"].fillna(0) > 2).astype(int)
        )
        df["dump_risk"] = (
            df["recent_explosion_dn"].fillna(0) *
            (df["vol_shock_intensity"].fillna(0) > 2).astype(int)
        )
        return df

    def add_time_since_features(self, df):
        """★ v_eth: عمر كل إشارة SMC (بالشموع) — freshness مهم جداً."""
        df = df.copy()
        events = [
            "bos_up", "bos_down", "choch_bullish", "choch_bearish",
            "fvg_bullish", "fvg_bearish",
            "liquidity_sweep_up", "liquidity_sweep_down",
            "displacement_bullish", "displacement_bearish",
            "liquidity_raid_up", "liquidity_raid_down",
            "inducement_bull", "inducement_bear",
        ]
        max_gap = 500
        for ev in events:
            if ev not in df.columns:
                continue
            positions = np.arange(len(df))
            last_event_pos = pd.Series(
                np.where(df[ev].values == 1, positions, np.nan),
                index=df.index,
            ).ffill()
            bars_since = (positions - last_event_pos.values)
            bars_since = np.where(np.isnan(bars_since), max_gap, bars_since)
            bars_since = np.clip(bars_since, 0, max_gap)
            df[f"bars_since_{ev}"] = bars_since
            # exponential freshness decay: عمر 15 شمعة → قوة نصف تقريباً
            df[f"{ev}_freshness"] = np.exp(-bars_since / 15.0)
        return df

    def add_multi_scale_momentum(self, df):
        """★ v_eth: عوائد على 5 مقاييس زمنية معايرة بـ ATR."""
        df = df.copy()
        c = df["close"]
        atr = df["atr"].replace(0, np.nan)
        for w in [3, 5, 10, 20, 50]:
            ret_w = (c - c.shift(w)) / c.shift(w)
            df[f"return_{w}"] = ret_w
            df[f"return_{w}_atr"] = (
                (c - c.shift(w)) / (atr * np.sqrt(w) + 1e-9)
            ).clip(-8, 8)
        df["momentum_alignment"] = (
            np.sign(df["return_5"].fillna(0))
            * np.sign(df["return_20"].fillna(0))
        )
        df["momentum_divergence_5_50"] = (
            df["return_5_atr"].fillna(0) - df["return_50_atr"].fillna(0)
        )
        return df

    def add_regime_features(self, df):
        """★ v_eth: فيتشورز بتوصف الـ market regime نفسه."""
        df = df.copy()
        r = df["returns"]
        df["returns_skew_20"] = r.rolling(20, min_periods=8).skew().fillna(0).clip(-5, 5)
        df["returns_kurt_20"] = r.rolling(20, min_periods=8).kurt().fillna(0).clip(-5, 15)

        atr_pct = df["atr_pct"]
        df["atr_percentile_200"] = (
            atr_pct.rolling(200, min_periods=30)
            .apply(lambda x: (x < x.iloc[-1]).mean() if len(x) > 0 else 0.5, raw=False)
        ).fillna(0.5)

        ema50 = df["ema_50"]
        ema50_slope = (ema50 - ema50.shift(10)) / (ema50.shift(10) + 1e-9)
        df["trend_slope_50"] = ema50_slope.fillna(0).clip(-0.2, 0.2)
        df["trend_slope_50_abs"] = ema50_slope.abs().fillna(0).clip(0, 0.2)

        c = df["close"]
        up_bar = (c > c.shift(1)).astype(int)
        dn_bar = (c < c.shift(1)).astype(int)
        df["up_streak"] = up_bar.groupby((up_bar != up_bar.shift()).cumsum()).cumcount() * up_bar
        df["dn_streak"] = dn_bar.groupby((dn_bar != dn_bar.shift()).cumsum()).cumcount() * dn_bar

        if "volume" in df.columns and df["volume"].fillna(0).sum() > 0:
            vol_change = df["volume"].pct_change().replace([np.inf, -np.inf], np.nan)
            df["volume_return_corr_20"] = (
                r.rolling(20, min_periods=8).corr(vol_change).fillna(0).clip(-1, 1)
            )
        else:
            df["volume_return_corr_20"] = 0.0
        return df

    def add_smc_crosses(self, df):
        """★ v_eth: تركيبات SMC عالية القيمة (perfect setups)."""
        df = df.copy()
        def _safe(col, default=0):
            return df[col] if col in df.columns else pd.Series(default, index=df.index)

        # Perfect bull setup: FVG صاعد + OTE + displacement مؤكد + BOS
        df["smc_perfect_bull"] = (
            _safe("fvg_bullish") * _safe("in_ote_bullish")
            * _safe("displacement_confirmed_bull") * _safe("bos_up")
        )
        df["smc_perfect_bear"] = (
            _safe("fvg_bearish") * _safe("in_ote_bearish")
            * _safe("displacement_confirmed_bear") * _safe("bos_down")
        )
        # Sweep reversal: liquidity sweep + OTE عكس الاتجاه + OB طازج
        df["smc_bull_sweep_reversal"] = (
            _safe("liquidity_sweep_down") * _safe("in_ote_bullish")
            * _safe("price_inside_bull_ob")
        )
        df["smc_bear_sweep_reversal"] = (
            _safe("liquidity_sweep_up") * _safe("in_ote_bearish")
            * _safe("price_inside_bear_ob")
        )
        # Breaker + retest
        df["smc_bull_breaker_retest"] = (
            _safe("bull_breaker_block") * _safe("in_ote_bullish")
        )
        df["smc_bear_breaker_retest"] = (
            _safe("bear_breaker_block") * _safe("in_ote_bearish")
        )
        # Confluence × killzone
        df["smc_bull_killzone_conf"] = (
            _safe("smc_confluence_bull")
            * (_safe("kz_london_open") + _safe("kz_ny_am") + _safe("kz_silver_bullet_am"))
        )
        df["smc_bear_killzone_conf"] = (
            _safe("smc_confluence_bear")
            * (_safe("kz_london_open") + _safe("kz_ny_am") + _safe("kz_silver_bullet_am"))
        )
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
        df = self.add_premium_discount(df)
        df = self.add_displacement(df)
        df = self.add_inducement(df)
        df = self.add_liquidity_void_raid(df)
        df = self.add_session_momentum(df)
        df = self.add_confluence_score(df, has_real_volume=has_real_volume)

        # ★ v_eth: 5 clusters جديدة تُحسب بعد كل SMC events خلصت
        df = self.add_sol_specific(df)         # SOL-specific behavioral features
        df = self.add_time_since_features(df)  # عمر كل إشارة SMC
        df = self.add_multi_scale_momentum(df) # زخم على 3/5/10/20/50
        df = self.add_regime_features(df)      # وصف حالة السوق
        df = self.add_smc_crosses(df)          # تركيبات SMC عالية القيمة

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

        # ── شبكة أمان عامة ضد ±inf ────────────────────────────────
        # ظهرت مشكلة فعلية أثناء التدريب: RobustScaler بيرفض أي عمود
        # فيه ±inf (ValueError: Input X contains infinity)، وده حصل
        # بسبب باگ محدد في حساب eth_btc_ratio_change_20 (pct_change على
        # صفر). تم إصلاح الباگ الأصلي، لكن كمان بنضيف هنا شبكة أمان
        # عامة على كل الأعمدة: أي ±inf (من أي فيتشور حالي أو مستقبلي،
        # معروف أو مش متوقع) بيتحول لـ NaN قبل الـ ffill/fillna العادية
        # تحت، بدل ما يتسرب لحد الـ scaler ويكسر التدريب بالكامل.
        n_inf = int(np.isinf(df.select_dtypes(include=[np.number])).sum().sum())
        if n_inf > 0:
            logging.warning(f"لقيت {n_inf} قيمة ±inf في الفيتشورز — بتتحول لـ NaN "
                             f"(هتتعوّض بـ ffill/0 زي أي NaN تاني)")
            df = df.replace([np.inf, -np.inf], np.nan)

        thresh = int(len(df) * 0.5)
        df = df.dropna(axis=1, thresh=thresh)
        warmup = max(50, len(df) // 20)
        df = df.iloc[warmup:].copy()
        df = df.ffill().fillna(0)

        exclude_final = ["datetime", "open", "high", "low", "close", "volume",
                          "future_close", "pct_change", "target"]
        self.feature_columns = [c for c in df.columns if c not in exclude_final]
        return df

    def build(self, df, config=None):
        # Live inference: attach `btc_close` before running so add_*_btc_ratio
        # can compute the cross-asset ratio (SOL/BTC or ETH/BTC).
        # The training method is fully defensive — if btc_close is missing
        # it returns the df unchanged, so we never hard-fail.
        cfg = config or {}
        try:
            return self.create_features(df, cfg)
        except TypeError:
            # ICT/SMC create_features signatures may accept only (df)
            return self.create_features(df)



# ══════════════════════════════════════════════════════════════
# ⑨  SIGNAL ENGINE
# ══════════════════════════════════════════════════════════════
def _price_decimals(price: float) -> int:
    """Pick sensible rounding precision based on price magnitude.
    BTC (~$60k) → 2dp, ETH (~$3k) → 2dp, SOL (~$150) → 3dp, sub-$1 → 5dp."""
    p = abs(price)
    if p >= 100:    return 2
    if p >= 1:      return 3
    if p >= 0.01:   return 5
    return 8


class SignalEngine:

    def __init__(self, mm: ModelsManager, fetcher: CryptoDataFetcher):
        self.mm      = mm
        self.fetcher = fetcher

        # ─── BTC engineers (existing) ───
        self.cfe     = ClassicFeatureEngineer()
        self.tfe     = TechnicalFeatureEngineer()          # BTC (default)
        self.ict_fe  = ICTFeatureEngineerLive()
        self.smc_fe  = SMCFeatureEngineerLive()

        # ─── Technical: per-symbol ───
        self.tfe_eth = ETHTechnicalFeatureEngineerLive()   # ETH — matches training
        self.tfe_sol = SOLTechnicalFeatureEngineerLive()   # SOL — matches training

        # ─── Classic: per-symbol (needs HTF) ───
        self.cfe_eth = ETHClassicFeatureEngineerLive()
        self.cfe_sol = SOLClassicFeatureEngineerLive()

        # ─── ICT: per-symbol (needs HTF + BTC ratio) ───
        self.ict_fe_eth = ETHICTFeatureEngineerLive2()
        self.ict_fe_sol = SOLICTFeatureEngineerLive2()

        # ─── SMC: per-symbol (needs HTF + BTC ratio) ───
        self.smc_fe_eth = ETHSMCFeatureEngineerLive()
        self.smc_fe_sol = SOLSMCFeatureEngineerLive()

        # ─── Shared reference-data fetchers (cached, 60s TTL) ───
        self.ref_fetcher = ReferenceDataFetcher(fetcher)
        self.htf_fetcher = HTFDataFetcher(fetcher)

        # ─── Harmonic detector (crypto-tuned; one instance for all 3 symbols) ───
        # ATR-based PRZ width auto-adapts to each symbol's volatility,
        # so BTC/ETH/SOL all use this same detector.
        self.hpd     = HarmonicPatternDetector(
            tolerance=0.18,
            swing_lookback=5,
            prz_atr_mult=2.5,
            atr_fallback_pct=0.02,
        )

    def _pick_fe(self, school: str, symbol: str):
        """Route to the right feature engineer based on (school, symbol).

        Every ETH/SOL model was trained with symbol-specific features
        (`add_eth_specific` / `add_sol_specific`, `eth_btc_ratio` /
        `sol_btc_ratio`, etc.). Using the BTC FE for these silently zeros
        out those features and degrades the signal to noise. BTC keeps
        the flat engineers it was trained on.
        """
        if school == "classic":
            if symbol == "ETH/USD": return self.cfe_eth
            if symbol == "SOL/USD": return self.cfe_sol
            return self.cfe
        # مدرسة Harmonic بتستخدم نفس فيتشور الكلاسيك للرمز — علشان الموديل
        # (المشترك مع الكلاسيك) يشتغل بنفس مجموعة الفيتشور اللي اتدرّب عليها.
        if school == "harmonic":
            if symbol == "ETH/USD": return self.cfe_eth
            if symbol == "SOL/USD": return self.cfe_sol
            return self.cfe
        if school == "technical":
            if symbol == "ETH/USD": return self.tfe_eth
            if symbol == "SOL/USD": return self.tfe_sol
            return self.tfe
        if school == "ict":
            if symbol == "ETH/USD": return self.ict_fe_eth
            if symbol == "SOL/USD": return self.ict_fe_sol
            return self.ict_fe
        if school == "smc":
            if symbol == "ETH/USD": return self.smc_fe_eth
            if symbol == "SOL/USD": return self.smc_fe_sol
            return self.smc_fe
        # Unknown school — safe default
        return self.tfe

    def _attach_btc_reference(self, raw_df):
        """Merge_asof BTC daily close onto the raw candles as `btc_close`.

        ICT/SMC FEs for ETH/SOL read this column to compute their cross-asset
        ratio. If BTC fetch fails, we still return the frame unchanged — the
        training methods are defensive and will just skip the ratio features
        (returning zeros), rather than crashing the request.
        """
        ref = self.ref_fetcher.get_daily("BTC/USD", outputsize=400)
        if ref is None or ref.empty:
            return raw_df
        try:
            merged = pd.merge_asof(
                raw_df.sort_values("datetime"),
                ref.sort_values("datetime"),
                on="datetime", direction="backward",
            )
            return merged
        except Exception as e:
            logger.warning(f"BTC ref merge failed: {e}")
            return raw_df

    async def generate(
        self,
        school:    str,
        timeframe: str,
        lang:      str,
        symbol:    str = DEFAULT_SYMBOL,
    ) -> dict:
        t = get_t(lang)
        symbol = normalize_symbol(symbol)

        # ── Harmonic School routing ─────────────────────────────
        # مدرسة "harmonic" مفيهاش موديل خاص. المنطق:
        #   ① بتستدعي موديل الكلاسيك للرمز نفسه (BTC/ETH/SOL)
        #   ② بتحسب فيتشورز الكلاسيك (per-symbol) وتاخد prob_up
        #   ③ بعدين تشغّل HarmonicPatternDetector على البيانات الخام
        #   ④ لو النمط متزامن مع اتجاه الكلاسيك → boost الإشارة
        #   ⑤ لو مفيش نمط → الإشارة زي ما هي من الكلاسيك (مفيش عقوبة)
        # ModelsManager بتخلي harmonic aliased على classic في الكاش،
        # فـmm.get("harmonic",...) بيرجع نفس bundle الكلاسيك تلقائياً.

        # 1. Model (cached per symbol+school+timeframe)
        bundle          = self.mm.get(school, timeframe, symbol)
        model           = bundle["model"]
        scaler          = bundle["scaler"]
        feature_columns = bundle["feature_columns"]

        # Config: use school-specific config if available, else fall back.
        # Harmonic reuses classic's TIMEFRAME_CONFIG (same feature contract).
        if school == "ict":
            default_cfg = ICT_TIMEFRAME_CONFIG.get(timeframe, {})
        elif school == "smc":
            default_cfg = SMC_TIMEFRAME_CONFIG.get(timeframe, {})
        else:
            # classic, technical, harmonic
            default_cfg = TIMEFRAME_CONFIG.get(timeframe, {})
        config = bundle.get("config", default_cfg)

        # 2. Fetch data
        raw_df = self.fetcher.fetch(timeframe, symbol)
        if raw_df.empty or len(raw_df) < 50:
            raise RuntimeError("Insufficient data from TwelveData")

        # 3. Feature engineering — pick the FE that matches the model.
        fe = self._pick_fe(school, symbol)

        # For ICT / SMC on ETH or SOL, the FE reads a `btc_close` column
        # to compute the cross-asset ratio. Attach it from the cached
        # ReferenceDataFetcher BEFORE calling build().
        if school in ("ict", "smc") and symbol in ("ETH/USD", "SOL/USD"):
            raw_df = self._attach_btc_reference(raw_df)

        if school == "technical":
            # Technical FEs don't take a config kwarg on the BTC one.
            feat_df = fe.build(raw_df) if fe is self.tfe else fe.build(raw_df, config)
        else:
            # classic / ict / smc / harmonic — all use build(raw_df, config).
            # For harmonic, _pick_fe already returned the classic FE for the symbol,
            # so we get the same 200-ish features the classic model was trained on.
            feat_df = fe.build(raw_df, config)

        # 4. Align columns with model
        for mc in [c for c in feature_columns if c not in feat_df.columns]:
            feat_df[mc] = 0.0

        # 5. Predict
        last_row    = feat_df[feature_columns].iloc[[-1]].fillna(0).replace([np.inf, -np.inf], 0)
        last_scaled = scaler.transform(last_row)
        prob_up     = float(model.predict_proba(last_scaled)[0][1])

        # ── 5.b) Crypto Harmonic filter — يشتغل بس لمدرسة "harmonic" ──
        # نافذة أطول (150) و max_bars_since أكبر (25) مقارنة بالفضة (120/20)
        # والدهب (100/15) — الكريبتو 24/7 وبيرسم أنماط بشمعات أكتر.
        # MAX_BOOST=0.10 (أقل من الفضة 0.12 والدهب 0.15) لأن ضجيج
        # الكريبتو بيخلي فرص الـ false patterns أعلى بكتير.
        harmonic_info = None
        original_prob_up = prob_up
        if school == "harmonic":
            harmonic_info = self.hpd.detect_last_pattern(
                raw_df, window=150, max_bars_since=25
            )
            if harmonic_info["found"]:
                p_dir    = harmonic_info["direction"]   # +1 صاعد / -1 هابط
                p_strn   = harmonic_info["strength"]    # 0..1
                in_prz   = harmonic_info["in_prz"]      # 0 أو 1
                prz_mult = 1.0 + 0.5 * in_prz

                # Crypto-tuned max boost — الأقل بين الأسواق الثلاثة
                # عشان false patterns أكتر في الكريبتو
                MAX_BOOST = 0.10

                if prob_up >= 0.5 and p_dir > 0:
                    # كلاسيك BUY + هارمونيك صاعد → تعزيز صاعد
                    boost   = MAX_BOOST * p_strn * prz_mult
                    prob_up = min(0.95, prob_up + boost)
                elif prob_up < 0.5 and p_dir < 0:
                    # كلاسيك SELL + هارمونيك هابط → تعزيز هابط
                    boost   = MAX_BOOST * p_strn * prz_mult
                    prob_up = max(0.05, prob_up - boost)
                # نمط معاكس → إضعاف بسيط (0.03 — الأقل بين الأسواق)
                elif prob_up >= 0.5 and p_dir < 0:
                    weaken  = 0.03 * p_strn
                    prob_up = max(0.50, prob_up - weaken)
                elif prob_up < 0.5 and p_dir > 0:
                    weaken  = 0.03 * p_strn
                    prob_up = min(0.50, prob_up + weaken)

        # 6. Decision — use school-specific thresholds
        if school == "classic":
            buy_th  = config.get("buy_threshold",  0.52)
            sell_th = config.get("sell_threshold", 0.48)
        elif school == "harmonic":
            # نفس عتبات الكلاسيك — الفلتر الهارموني اتطبّق فوق prob_up قبلها،
            # فلو النمط عزّز الإشارة هتتخطى العتبة أسهل (وده المطلوب).
            buy_th  = config.get("buy_threshold",  0.52)
            sell_th = config.get("sell_threshold", 0.48)
        elif school in ("ict", "smc"):
            buy_th  = config.get("buy_threshold",  0.55)
            sell_th = config.get("sell_threshold", 0.40)
        else:
            buy_th  = config.get("tech_buy_threshold",  0.57)
            sell_th = config.get("tech_sell_threshold", 0.43)

        # v7: regime-aware threshold adjustment
        adx_live = float(feat_df["adx"].iloc[-1]) if "adx" in feat_df.columns else 20.0
        if adx_live > 25:
            buy_th  = max(buy_th  - 0.02, 0.48)
            sell_th = min(sell_th + 0.02, 0.52)
        elif adx_live < 15:
            buy_th  = min(buy_th  + 0.03, 0.65)
            sell_th = max(sell_th - 0.03, 0.35)

        raw_sig = "buy" if prob_up >= buy_th else ("sell" if prob_up <= sell_th else "hold")

        # 7. Entry / SL / TP using ATR
        price   = float(raw_df["close"].iloc[-1])
        atr_val = float(feat_df["atr"].iloc[-1]) if "atr" in feat_df.columns else price * 0.015

        sl_mult = config.get("atr_sl_mult", ATR_SL_MULT)
        tp_mult = config.get("atr_tp_mult", ATR_TP_MULT)

        # TP1 partial target (40% of full TP)
        tp1_mult = tp_mult * 0.40

        # Price rounding precision: BTC (~$60k) is fine at 2dp, but SOL (~$150)
        # and low-priced alts need more decimals to be meaningful.
        _dp = _price_decimals(price)

        if raw_sig == "buy":
            entry = price
            sl    = round(price - sl_mult * atr_val, _dp)
            tp1   = round(price + tp1_mult * atr_val, _dp)
            tp    = round(price + tp_mult * atr_val, _dp)
        elif raw_sig == "sell":
            entry = price
            sl    = round(price + sl_mult * atr_val, _dp)
            tp1   = round(price - tp1_mult * atr_val, _dp)
            tp    = round(price - tp_mult * atr_val, _dp)
        else:
            entry = sl = tp1 = tp = price

        rr = round(tp_mult / sl_mult, 1)

        # 8. Confidence label
        if raw_sig == "hold":    conf_lbl = t["conf_neutral"]
        elif prob_up > 0.80:     conf_lbl = t["conf_strong"]
        elif prob_up > 0.65:     conf_lbl = t["conf_medium"]
        else:                    conf_lbl = t["conf_weak"]

        # 9. Pattern / structure message — نمرّر harmonic_info لمدرسة "harmonic"
        msg = self._build_message(feat_df, school, lang, harmonic_info)

        # 10. BTC-specific context
        bull_market = bool(feat_df["bull_market"].iloc[-1] > 0.5) if "bull_market" in feat_df.columns else None
        market_ctx  = t["bull_market"] if bull_market else t["bear_market"] if bull_market is not None else ""

        # 11. Pattern quality extras (classic + harmonic — both use classic FE)
        pattern_quality = 0.0
        pattern_score   = 0.0
        pattern_valid   = 0
        multi_confirm   = 0
        if school in ("classic", "harmonic"):
            pattern_quality = round(float(feat_df["pattern_quality"].iloc[-1]), 4) if "pattern_quality" in feat_df.columns else 0.0
            pattern_score   = round(float(feat_df["pattern_score"].iloc[-1]),   4) if "pattern_score"   in feat_df.columns else 0.0
            pattern_valid   = int(feat_df["pattern_valid"].iloc[-1])                if "pattern_valid"   in feat_df.columns else 0
            multi_confirm   = int(feat_df["multi_confirm_score"].iloc[-1])          if "multi_confirm_score" in feat_df.columns else 0

        response = {
            "signal":              t[raw_sig],
            "signal_code":         raw_sig.upper(),
            "confidence":          round(prob_up, 4),
            "confidence_percent":  round(prob_up * 100, 1),
            "confidence_label":    conf_lbl,
            "entry":               round(entry, _dp),
            "tp1":                 tp1,
            "tp_full":             tp,
            "sl":                  sl,
            "rr_ratio":            f"1:{rr}",
            "atr":                 round(atr_val, _dp),
            "sl_dist_usd":         round(abs(entry - sl), _dp),
            "tp_dist_usd":         round(abs(entry - tp), _dp),
            "current_price":       round(price, _dp),
            "adx":                 round(adx_live, 2),
            "market_context":      market_ctx,
            "bull_market":         bull_market,
            "message":             msg,
            "pattern_quality":     pattern_quality,
            "pattern_score":       pattern_score,
            "pattern_valid":       pattern_valid,
            "multi_confirm":       multi_confirm,
            "effective_buy_th":    round(buy_th, 3),
            "effective_sell_th":   round(sell_th, 3),
            "taker_fee_pct":       round(TAKER_FEE * 2 * 100, 4),
            "timeframe":           timeframe,
            "school":              t.get(school, school),
            "lang":                lang,
            "symbol":              symbol,
            "symbol_safe":         SYMBOLS.get(symbol, symbol),
            "market_group":        "CRYPTO",
            "timestamp":           str(raw_df["datetime"].iloc[-1]),
            "version":             {"classic": "v7_classic", "technical": "v3_technical",
                                    "ict": "v1_ict", "smc": "v1_smc",
                                    "harmonic": "v1_harmonic_over_classic"}.get(school, school),
        }

        # ── تفاصيل إضافية لمدرسة Harmonic ─────────────────────
        # قسم "harmonic" في الرد بيوضح: هل النمط اتكشف؟ نوعه، اتجاهه،
        # قوته، مسافة السعر عن PRZ، الاحتمال الأصلي قبل التعزيز،
        # والاحتمال بعد التعزيز — كل ده مفيد للتشخيص والعرض في الواجهة.
        # الأسعار مقربة حسب _dp (نفس دقة سعر الرمز).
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
                "prz_high":      round(float(hi["prz_high"]), _dp),
                "prz_low":       round(float(hi["prz_low"]), _dp),
                "classic_prob":  round(float(original_prob_up), 4),
                "boosted_prob":  round(float(prob_up), 4),
                "boost_applied": round(float(prob_up - original_prob_up), 4),
            }

        return response

    def _build_message(self, df: pd.DataFrame, school: str, lang: str,
                       harmonic_info: Optional[dict] = None) -> str:
        t    = get_t(lang)
        msgs = []

        # ── مدرسة Harmonic: نتايج الكاشف + سياق كلاسيك كخلفية ──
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
            # سياق السوق العام (bull/bear) من فيتشورز الكلاسيك
            if "bull_market" in df.columns and float(df["bull_market"].iloc[-1]) > 0.5:
                msgs.append(t["bull_market"])
            elif "bear_market" in df.columns and float(df["bear_market"].iloc[-1]) > 0.5:
                msgs.append(t["bear_market"])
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

            # Add BTC market structure
            if "bull_market" in df.columns and float(df["bull_market"].iloc[-1]) > 0.5:
                msgs.append(t["bull_market"])
            elif "bear_market" in df.columns and float(df["bear_market"].iloc[-1]) > 0.5:
                msgs.append(t["bear_market"])

        elif school in ("ict", "smc"):
            # ICT/SMC specific messages
            if "bos_up"   in df.columns and float(df["bos_up"].iloc[-1])   > 0: msgs.append(t["bos_up"])
            if "bos_down" in df.columns and float(df["bos_down"].iloc[-1]) > 0: msgs.append(t["bos_down"])
            if "choch_bullish" in df.columns and float(df["choch_bullish"].iloc[-1]) > 0: msgs.append(t["choch_bullish"])
            if "choch_bearish" in df.columns and float(df["choch_bearish"].iloc[-1]) > 0: msgs.append(t["choch_bearish"])

            if "price_inside_bull_ob" in df.columns and float(df["price_inside_bull_ob"].iloc[-1]) > 0: msgs.append(t["ob_bullish"])
            if "price_inside_bear_ob" in df.columns and float(df["price_inside_bear_ob"].iloc[-1]) > 0: msgs.append(t["ob_bearish"])

            if "fvg_bullish" in df.columns and float(df["fvg_bullish"].iloc[-1]) > 0: msgs.append(t["fvg_bullish"])
            if "fvg_bearish" in df.columns and float(df["fvg_bearish"].iloc[-1]) > 0: msgs.append(t["fvg_bearish"])

            if "liquidity_sweep_up"   in df.columns and float(df["liquidity_sweep_up"].iloc[-1])   > 0: msgs.append(t["liquidity_sweep_up"])
            if "liquidity_sweep_down" in df.columns and float(df["liquidity_sweep_down"].iloc[-1]) > 0: msgs.append(t["liquidity_sweep_down"])

            if "displacement_bullish" in df.columns and float(df["displacement_bullish"].iloc[-1]) > 0: msgs.append(t["displacement_bull"])
            if "displacement_bearish" in df.columns and float(df["displacement_bearish"].iloc[-1]) > 0: msgs.append(t["displacement_bear"])

            if "is_premium" in df.columns and float(df["is_premium"].iloc[-1]) > 0: msgs.append(t["premium_zone"])
            elif "is_discount" in df.columns and float(df["is_discount"].iloc[-1]) > 0: msgs.append(t["discount_zone"])

            tf_val = float(df["trend_filter"].iloc[-1]) if "trend_filter" in df.columns else 0
            msgs.append(t["uptrend"] if tf_val > 0 else t["downtrend"])

        else:
            # technical school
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
        total  = len(codes)

        if   buy_c  > total * 0.6: direction, sig = "BUY",  t["buy"]
        elif sell_c > total * 0.6: direction, sig = "SELL", t["sell"]
        else:                       direction, sig = "HOLD", t["hold"]

        probs = [float(r.get("confidence", 0)) for r in results.values()
                 if isinstance(r.get("confidence"), (int, float))]
        avg_c = round(sum(probs) / len(probs) * 100, 1) if probs else 0

        # BTC: weighted direction score
        prices  = [r.get("current_price", 0) for r in results.values() if "current_price" in r]
        avg_price = round(sum(prices) / len(prices), 2) if prices else 0

        return {
            "direction":      direction,
            "signal":         sig,
            "confidence":     f"{avg_c}%",
            "buy_count":      buy_c,
            "sell_count":     codes.count("SELL"),
            "hold_count":     codes.count("HOLD"),
            "total_frames":   total,
            "agreement_pct":  f"{round(max(buy_c, codes.count('SELL'), codes.count('HOLD')) / max(total,1) * 100, 1)}%",
            "avg_price":      avg_price,
        }


# ══════════════════════════════════════════════════════════════
# ⑩  FASTAPI APP
# ══════════════════════════════════════════════════════════════
startup_error = None
_mm      = None
_fetcher = None
_engine  = None

app = FastAPI(
    title="Crypto Trading Signal API — 3 Symbols × 5 Schools",
    description=(
        "توصيات البيتكوين — Classic v7 + Technical v3 + ICT + SMC\n"
        "AR · EN · FR · DE · TR"
    ),
    version="2.0.0",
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
        _fetcher = CryptoDataFetcher()
        _engine  = SignalEngine(_mm, _fetcher)
        logger.info("✅ Crypto API startup completed (BTC + ETH + SOL)")
    except Exception as e:
        startup_error = str(e)
        logger.error(f"❌ Startup failed: {startup_error}")


# ══════════════════════════════════════════════════════════════
# SCHEMAS & VALIDATION
# ══════════════════════════════════════════════════════════════
VALID_SCHOOLS    = ["classic", "technical", "ict", "smc", "harmonic"]
VALID_TIMEFRAMES = ["5min", "15min", "45min", "1h", "2h", "4h", "1d", "1W"]
VALID_SYMBOLS    = list(SYMBOLS.keys())

TF_ALIAS = {
    "5m": "5min", "15m": "15min", "45m": "45min",
    "1h": "1h",   "2h": "2h",    "4h": "4h",
    "1d": "1d",   "1w": "1W",    "1week": "1W",
}


class SignalRequest(BaseModel):
    school:          str           = "classic"
    timeframe:       str           = "1h"
    lang:            str           = "en"
    market_group:    Optional[str] = "CRYPTO"
    currency_symbol: Optional[str] = DEFAULT_SYMBOL   # accepts BTC/USD, ETH/USD, SOL/USD (+ aliases)


class MultiSignalRequest(BaseModel):
    school:          str           = "classic"
    timeframes:      list          = ["1h", "4h", "1d"]
    lang:            str           = "en"
    market_group:    Optional[str] = "CRYPTO"
    currency_symbol: Optional[str] = DEFAULT_SYMBOL


def _validate(school: str, timeframe: str, lang: str, symbol: str = None):
    if school    not in VALID_SCHOOLS:    raise HTTPException(400, f"school must be one of: {VALID_SCHOOLS}")
    if timeframe not in VALID_TIMEFRAMES: raise HTTPException(400, f"timeframe must be one of: {VALID_TIMEFRAMES}")
    if lang      not in VALID_LANGS:      raise HTTPException(400, f"lang must be one of: {VALID_LANGS}")
    if symbol is not None and symbol not in VALID_SYMBOLS:
        raise HTTPException(400, f"symbol must be one of: {VALID_SYMBOLS}")


# ══════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════

@app.get("/", tags=["Status"])
def root():
    return {
        "status":  "running 🟢",
        "api":     "Crypto Trading Signal API v3.0 — 3 Symbols × 4 Schools",
        "symbols": VALID_SYMBOLS,
        "schools": VALID_SCHOOLS,
    }


@app.get("/health", tags=["Status"])
def health():
    return {
        "status":        "healthy" if startup_error is None else "degraded",
        "startup_error": startup_error,
        "models":        _mm.info() if _mm else None,
        "symbols":       VALID_SYMBOLS,
        "dirs":          SYMBOL_DIRS,
        "lightgbm":      HAS_LGB,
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


@app.get("/timeframes", tags=["Status"])
def timeframes():
    return {
        "supported":  VALID_TIMEFRAMES,
        "aliases":    TF_ALIAS,
        "schools":    VALID_SCHOOLS,
        "market":     "CRYPTO",
        "symbols":    VALID_SYMBOLS,
    }


@app.get("/symbols", tags=["Status"])
def symbols():
    return {
        "supported": VALID_SYMBOLS,
        "aliases":   SYMBOL_ALIAS,
        "safe":      SYMBOLS,
    }


@app.post(
    "/signal",
    tags=["Signals"],
    summary="توصية فريم واحد | Single Timeframe Signal"
)
async def get_signal(req: SignalRequest):
    try:
        if _engine is None:
            raise HTTPException(500, f"Engine not initialized: {startup_error}")

        tf  = TF_ALIAS.get(req.timeframe, req.timeframe)
        sym = normalize_symbol(req.currency_symbol)
        _validate(req.school, tf, req.lang, sym)

        result = await _engine.generate(
            school    = req.school,
            timeframe = tf,
            lang      = req.lang,
            symbol    = sym,
        )
        return result

    except HTTPException as he:
        raise he
    except FileNotFoundError as fe:
        raise HTTPException(404, str(fe))
    except Exception as e:
        logger.error(f"Error in /signal: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.post(
    "/signal/multi",
    tags=["Signals"],
    summary="توصية متعددة الفريمات | Multi-Timeframe Signal"
)
async def get_multi_signal(req: MultiSignalRequest):
    try:
        if _engine is None:
            raise HTTPException(500, f"Engine not initialized: {startup_error}")

        t   = get_t(req.lang)
        sym = normalize_symbol(req.currency_symbol)
        results = {}

        for tf_raw in req.timeframes:
            tf = TF_ALIAS.get(tf_raw, tf_raw)
            if tf not in VALID_TIMEFRAMES:
                results[tf_raw] = {
                    "signal_code": "ERROR",
                    "signal": t["error"],
                    "error": f"Invalid timeframe: {tf_raw}"
                }
                continue
            try:
                _validate(req.school, tf, req.lang, sym)
                results[tf] = await _engine.generate(
                    school    = req.school,
                    timeframe = tf,
                    lang      = req.lang,
                    symbol    = sym,
                )
            except Exception as e:
                results[tf] = {
                    "signal_code": "ERROR",
                    "signal": t["error"],
                    "error": str(e)
                }

        return {
            "consensus":       _engine.consensus(results, req.lang),
            "by_timeframe":    results,
            "school":          t.get(req.school, req.school),
            "lang":            req.lang,
            "market_group":    req.market_group,
            "currency_symbol": sym,
            "symbol":          sym,
            "market":          "CRYPTO",
        }

    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error in /signal/multi: {e}", exc_info=True)
        raise HTTPException(500, str(e))


# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    uvicorn.run(
        "btc:app",
        host="0.0.0.0",
        port=8002,
        reload=False,
    )


# to test local http://localhost:8002/docs#/Signals/get_signal_signal_post

# to test local http://localhost:8002/docs#/Signals/get_signal_signal_post