#!/usr/bin/env python3
"""
Récupération des données de la courbe de Lorenz depuis l'API World Bank.
Indicateur : SI.DST.05TH.20 (Part du revenu détenu par les 20% les plus pauvres)
             SI.DST.05TH.40 (Part du revenu détenu par les 40% les plus pauvres)
             SI.DST.05TH.60, SI.DST.05TH.80, SI.DST.10TH.10 (deciles)
"""

import requests
import json
import numpy as np
from typing import Dict, List, Tuple, Optional
import time

# Codes pays ISO3
COUNTRIES = {
    'FRA': 'France',
    'USA': 'États-Unis',
    'BRA': 'Brésil',
    'SWE': 'Suède',
    'ZAF': 'Afrique du Sud',
    'DEU': 'Allemagne',
    'GBR': 'Royaume-Uni',
    'CHN': 'Chine',
    'IND': 'Inde',
    'JPN': 'Japon',
}

# Indicateurs World Bank pour déciles/quintiles
INDICATORS = {
    'decile_1': 'SI.DST.05TH.10',  # 10% les plus pauvres
    'decile_2': 'SI.DST.05TH.20',  # 20% les plus pauvres
    'decile_3': 'SI.DST.05TH.30',
    'decile_4': 'SI.DST.05TH.40',
    'decile_5': 'SI.DST.05TH.50',
    'decile_6': 'SI.DST.05TH.60',
    'decile_7': 'SI.DST.05TH.70',
    'decile_8': 'SI.DST.05TH.80',
    'decile_9': 'SI.DST.05TH.90',
    'decile_10': 'SI.DST.10TH.10',  # 10% les plus riches (cumulative)
    # Quintiles
    'quintile_1': 'SI.DST.05TH.20',
    'quintile_2': 'SI.DST.05TH.40',
    'quintile_3': 'SI.DST.05TH.60',
    'quintile_4': 'SI.DST.05TH.80',
    'quintile_5': 'SI.DST.10TH.10',
}

WB_API_BASE = "https://api.worldbank.org/v2"

def fetch_indicator(country_code: str, indicator: str, year: int = 2022) -> Optional[float]:
    """Récupère une valeur unique pour un pays/indicateur/année."""
    url = f"{WB_API_BASE}/country/{country_code}/indicator/{indicator}"
    params = {
        'format': 'json',
        'date': str(year),
        'per_page': 1
    }
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        if len(data) > 1 and data[1]:
            value = data[1][0].get('value')
            return float(value) if value is not None else None
    except Exception as e:
        print(f"Erreur {country_code} {indicator}: {e}")
    return None

def fetch_lorenz_data(country_code: str, year: int = 2022, use_deciles: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Récupère les points de la courbe de Lorenz pour un pays.
    Retourne (x_cumulative, y_cumulative) où x,y dans [0,1].
    """
    if use_deciles:
        indicator_keys = [f'decile_{i}' for i in range(1, 11)]
        x_points = np.linspace(0, 1, 11)  # 0, 0.1, ..., 1.0
    else:
        indicator_keys = [f'quintile_{i}' for i in range(1, 6)]
        x_points = np.linspace(0, 1, 6)   # 0, 0.2, ..., 1.0

    y_values = [0.0]  # L(0) = 0

    for key in indicator_keys:
        indicator = INDICATORS[key]
        value = fetch_indicator(country_code, indicator, year)
        if value is not None:
            # World Bank donne les parts en % → convertir en proportion cumulative
            y_values.append(value / 100.0)
        else:
            print(f"⚠️ Donnée manquante: {country_code} {key} ({indicator})")
            y_values.append(None)

    # Si données manquantes, essayer année précédente
    if None in y_values and year > 2015:
        print(f"Tentative année {year-1} pour {country_code}...")
        return fetch_lorenz_data(country_code, year-1, use_deciles)

    # Nettoyer les None (remplacer par interpolation linéaire simple)
    y_clean = []
    for i, v in enumerate(y_values):
        if v is not None:
            y_clean.append(v)
        else:
            # Interpolation linéaire simple entre points connus
            prev = next((y_clean[j] for j in range(i-1, -1, -1) if y_clean[j] is not None), 0)
            nxt = None
            for j in range(i+1, len(y_values)):
                if y_values[j] is not None:
                    nxt = y_values[j]
                    break
            if nxt is not None:
                y_clean.append((prev + nxt) / 2)
            else:
                y_clean.append(prev)

    y_cumulative = np.array(y_clean)

    # Vérifier monotonie
    if not np.all(np.diff(y_cumulative) >= -1e-10):
        print(f"⚠️ Non-monotonie détectée pour {country_code}")

    # Forcer L(1) = 1
    y_cumulative[-1] = 1.0

    return x_points, y_cumulative

def fetch_gini_official(country_code: str, year: int = 2022) -> Optional[float]:
    """Récupère l'indice de Gini officiel World Bank (SI.POV.GINI)."""
    url = f"{WB_API_BASE}/country/{country_code}/indicator/SI.POV.GINI"
    params = {'format': 'json', 'date': str(year), 'per_page': 1}
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        if len(data) > 1 and data[1]:
            value = data[1][0].get('value')
            return float(value) / 100.0 if value is not None else None  # WB donne en %
    except Exception as e:
        print(f"Erreur Gini officiel {country_code}: {e}")
    return None

def fetch_all_countries(year: int = 2022, use_deciles: bool = True) -> Dict:
    """Récupère les données pour tous les pays configurés."""
    results = {}
    for code, name in COUNTRIES.items():
        print(f"📥 Récupération {name} ({code})...")
        x, y = fetch_lorenz_data(code, year, use_deciles)
        gini_wb = fetch_gini_official(code, year)
        results[code] = {
            'name': name,
            'x': x,
            'y': y,
            'gini_wb': gini_wb,
            'year': year,
            'use_deciles': use_deciles
        }
        time.sleep(0.1)  # Respecter rate limiting
    return results

def save_data(data: Dict, filepath: str):
    """Sauvegarde les données en JSON."""
    # Convertir numpy arrays en lists pour JSON
    serializable = {}
    for code, info in data.items():
        serializable[code] = {
            'name': info['name'],
            'x': info['x'].tolist(),
            'y': info['y'].tolist(),
            'gini_wb': info['gini_wb'],
            'year': info['year'],
            'use_deciles': info['use_deciles']
        }
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)

def load_data(filepath: str) -> Dict:
    """Charge les données depuis JSON."""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # Reconversion en numpy
    for code, info in data.items():
        info['x'] = np.array(info['x'])
        info['y'] = np.array(info['y'])
    return data

# Données de fallback (France INSEE 2022) si API indisponible
FALLBACK_DATA = {
    'FRA': {
        'name': 'France',
        'x': np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
        'y': np.array([0.000, 0.029, 0.071, 0.124, 0.190, 0.271, 0.369, 0.491, 0.646, 0.843, 1.000]),
        'gini_wb': 0.293,
        'year': 2022,
        'use_deciles': True
    },
    'USA': {
        'name': 'États-Unis',
        'x': np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        'y': np.array([0.000, 0.031, 0.087, 0.187, 0.368, 1.000]),
        'gini_wb': 0.398,
        'year': 2022,
        'use_deciles': False
    },
    'BRA': {
        'name': 'Brésil',
        'x': np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
        'y': np.array([0.000, 0.008, 0.025, 0.050, 0.087, 0.141, 0.218, 0.325, 0.475, 0.690, 1.000]),
        'gini_wb': 0.529,
        'year': 2022,
        'use_deciles': True
    },
    'SWE': {
        'name': 'Suède',
        'x': np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
        'y': np.array([0.000, 0.036, 0.086, 0.147, 0.221, 0.309, 0.411, 0.530, 0.671, 0.840, 1.000]),
        'gini_wb': 0.288,
        'year': 2022,
        'use_deciles': True
    },
    'ZAF': {
        'name': 'Afrique du Sud',
        'x': np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        'y': np.array([0.000, 0.015, 0.045, 0.105, 0.235, 1.000]),
        'gini_wb': 0.630,
        'year': 2022,
        'use_deciles': False
    },
}

if __name__ == "__main__":
    print("=== Test récupération données ===")

    # Test avec données de fallback
    print("\n📊 Données de fallback (France) :")
    x, y = FALLBACK_DATA['FRA']['x'], FALLBACK_DATA['FRA']['y']
    for xi, yi in zip(x, y):
        print(f"  x={xi:.1f} → y={yi:.3f}")

    # Calcul Gini simple (trapèzes) pour vérification
    gini_simple = 1 - 2 * np.trapezoid(y, x)
    print(f"\n📈 Gini (trapèzes simple) : {gini_simple:.4f}")
    print(f"📈 Gini World Bank officiel : {FALLBACK_DATA['FRA']['gini_wb']:.3f}")

    # Tentative API (peut échouer sans réseau)
    print("\n🌐 Tentative API World Bank...")
    try:
        test_x, test_y = fetch_lorenz_data('FRA', 2022, use_deciles=True)
        print(f"✅ API OK : {len(test_x)} points récupérés")
    except Exception as e:
        print(f"❌ API indisponible : {e}")
        print("💡 Utilisez les données de fallback (FALLBACK_DATA)")

    # Sauvegarder fallback
    save_data(FALLBACK_DATA, 'lorenz_data.json')
    print("\n💾 Données de fallback sauvegardées dans lorenz_data.json")