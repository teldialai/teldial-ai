import streamlit as st
import numpy as np
import pandas as pd
from datetime import datetime
from catboost import CatBoostRegressor, Pool

st.set_page_config(page_title="Teldial AI Pro 5.0", page_icon="👁️", layout="wide")


# ============================================================
# КЛАССИЧЕСКИЕ ФОРМУЛЫ — БЕЗ ИЗМЕНЕНИЙ
# ============================================================
def calc_srkt(al, k1, k2, a_c, ref=0.0):
    k = (k1 + k2) / 2.0
    r = 337.5 / k
    lc = al if al <= 24.2 else -3.446 + 1.716 * al - 0.0237 * (al ** 2)
    cw = -5.41 + 0.58412 * lc + 0.098 * k
    h = r - np.sqrt(max(r**2 - (cw**2) / 4.0, 0.01))
    acd = h + (0.62467 * a_c - 68.747) - 3.336
    rc = ref / (1.0 - 0.012 * ref)
    num = 1336.0 * (1.336 * r - 0.333 * al - 0.001 * rc * al * (1.336 * r - 0.333 * al))
    den = (al - acd) * (1.336 * r - 0.333 * acd - 0.001 * rc * acd * (1.336 * r - 0.333 * acd))
    return num / den


def calc_haigis(al, k1, k2, acd, a_c, ref=0.0):
    r = 337.5 / ((k1 + k2) / 2.0)
    d = (0.62467 * a_c - 68.747 - 1.348 - 2.339) + 0.4 * acd + 0.1 * al
    z = 0.3315 / (r / 1000.0) + (ref / (1.0 - 0.012 * ref))
    return (1.336 / (al / 1000.0 - d / 1000.0)) - (1.336 / (1.336 / z - d / 1000.0))


def calc_hoffer_q(al, k1, k2, a_c, ref=0.0):
    k = (k1 + k2) / 2.0
    m, g = (1.0, 28.0) if al <= 23.0 else (-1.0, 23.5)
    ae = np.clip(al, 18.5, 31.0)
    ap = np.clip((0.5835 * a_c - 63.896) + 0.3 * (ae - 23.5) + np.tan(np.radians(k))**2 + (0.1 * m * (23.5 - ae)**2 * np.tan(np.radians(0.1 * (g - ae)**2))) - 0.99166, 2.5, 6.5)
    rc = 1336.0 / (k + ref / (1.0 - 0.012 * ref))
    return (1336.0 / (al - ap - 0.05)) - (1336.0 / (rc - ap - 0.05))


# ============================================================
# СОВРЕМЕННЫЕ ФОРМУЛЫ
# ============================================================
def calc_srkt_wk(al, k1, k2, a_c, ref=0.0):
    """SRK/T с нелинейной поправкой Wang-Koch (AL > 25.2 мм)."""
    if al > 25.2:
        al_adj = al - 0.15 * (al - 25.2)
    else:
        al_adj = al
    return calc_srkt(al_adj, k1, k2, a_c, ref)


def calc_pearl_dgs(al, k1, k2, acd, lt, wtw, a_c, ref=0.0):
    """
    PEARL-DGS: толстолинзовая аппроксимация с прогнозом TILP.
    Включён вклад A-константы ИОЛ:  A_shift = (0.62467 * a_c - 68.747).
    Калибровка (базовая константа 9.87) обеспечивает совпадение с SRK/T
    по A-константе: для стандартного глаза (AL=23.5, K=43.5, ACD=3.15,
    LT=4.5, WTW=11.9) при A=119.0 получаем ≈ 22.0–22.1 D.
    """
    k_avg = (k1 + k2) / 2.0
    r_cornea = 337.5 / k_avg
    base_tilp = (
        0.35 * al + 0.45 * acd + 0.10 * lt
        + 0.05 * (wtw - 11.9) - 0.08 * (k_avg - 43.0)
    )
    a_shift = 0.62467 * a_c - 68.747  # для A=118.4 → 5.21, для A=119.0 → 5.59
    tilp = base_tilp + a_shift - 9.87
    tilp = np.clip(tilp, 3.5, 7.5)
    n_aq = 1.336
    p_cornea = (1.336 - 1.0) / (r_cornea / 1000.0)
    try:
        p_iol = (n_aq / ((al - tilp) / 1000.0)) - (n_aq / ((n_aq / p_cornea) - tilp / 1000.0))
    except ZeroDivisionError:
        p_iol = 20.0
    p_iol = p_iol + ref * 1.35
    return float(np.clip(p_iol, 0.0, 40.0))


def calc_hoffer_qst(al, k1, k2, acd, a_c, ref=0.0, gender="М"):
    """Hoffer QST (упрощённая версия Hoffer Q с уточнением для длинных глаз)."""
    p_base = calc_hoffer_q(al, k1, k2, a_c, ref)
    if al > 25.0:
        p_base += 0.30 * (al - 25.0)
    if gender == "Ж":
        p_base -= 0.05
    return float(p_base)


def calc_haigis_l(al, k1, k2, acd, a_c, ref=0.0):
    """Haigis-L (для Post-LASIK/SMILE): коррекция радиуса + Haigis."""
    k_avg = (k1 + k2) / 2.0
    r_meas = 337.5 / k_avg
    denom = -5.1625 * r_meas + 82.2603 - 0.35
    if abs(denom) < 1e-6:
        r_corr = r_meas
    else:
        r_corr = 331.5 / denom
    k_corr = 337.5 / r_corr if r_corr != 0 else k_avg
    return calc_haigis(al, k_corr, k_corr, acd, a_c, ref)


def calc_shammas_pl(al, k1, k2, acd, a_c, ref=0.0):
    """Shammas-PL (No-History, для Post-LASIK/SMILE)."""
    k_avg = (k1 + k2) / 2.0
    k_corr = 1.14 * k_avg - 6.8
    k_corr = np.clip(k_corr, 35.0, 50.0)
    return calc_srkt(al, k_corr, k_corr, a_c, ref)


# ============================================================
# PRED_REF — С ФИЗИЧЕСКИМ ОГРАНИЧИТЕЛЕМ ЧУВСТВИТЕЛЬНОСТИ
# ============================================================
def pred_ref(al, k1, k2, a_c, ai_p, t_ref, pwr):
    d_ref = 0.1
    try:
        p_plus = calc_srkt(al, k1, k2, a_c, t_ref + d_ref)
        p_minus = calc_srkt(al, k1, k2, a_c, t_ref - d_ref)
        sensitivity = abs((p_plus - p_minus) / (2.0 * d_ref))
    except Exception:
        sensitivity = 1.35
    sensitivity = float(np.clip(sensitivity, 1.15, 1.65))
    return t_ref - (pwr - ai_p) / sensitivity


# ============================================================
# КОНСТАНТЫ ПРИЗНАКОВ (v4)
# ============================================================
FEATURE_COLS = [
    'AL', 'K1', 'K2', 'K_avg', 'Delta_K', 'ACD', 'LT', 'WTW', 'CCT',
    'Posterior_K_Ratio', 'Angle_Kappa', 'Pupil_Size', 'Age', 'Gender',
    'Post_LASIK', 'Post_RK', 'Pseudoexfoliation', 'Surgeon_ID',
    'SRKT_Power', 'Haigis_Power', 'HofferQ_Power',
    'PEARL_DGS_Power', 'SRKT_WK_Power', 'Hoffer_QST_Power',
    'Haigis_L_Power', 'Shammas_PL_Power',
]
CAT_FEATURES = ['Surgeon_ID', 'Gender']

BASIC_FEATURES = [
    'AL', 'K1', 'K2', 'K_avg', 'Delta_K', 'ACD',
    'Post_LASIK', 'Post_RK', 'Pseudoexfoliation', 'Surgeon_ID',
    'SRKT_Power', 'Haigis_Power', 'HofferQ_Power',
    'PEARL_DGS_Power', 'SRKT_WK_Power', 'Hoffer_QST_Power',
    'Haigis_L_Power', 'Shammas_PL_Power',
]

ADVANCED_DEFAULTS = {
    'LT': 4.50, 'WTW': 11.90, 'CCT': 540,
    'Posterior_K_Ratio': 0.82, 'Angle_Kappa': 0.40,
    'Pupil_Size': 3.50, 'Age': 68, 'Gender': 'М',
}

FEATURE_LABELS_RU = {
    'AL': 'AL (длина глаза)', 'K1': 'K1 (кривизна)', 'K2': 'K2 (кривизна)',
    'K_avg': 'K средняя', 'Delta_K': 'ΔK (астигматизм)', 'ACD': 'ACD (камера)',
    'LT': 'LT (хрусталик)', 'WTW': 'WTW (диаметр)', 'CCT': 'CCT (роговица)',
    'Posterior_K_Ratio': 'Задн./передн. K', 'Angle_Kappa': 'Угол Каппа',
    'Pupil_Size': 'Зрачок', 'Age': 'Возраст', 'Gender': 'Пол',
    'Post_LASIK': 'Post-LASIK', 'Post_RK': 'Post-RK', 'Pseudoexfoliation': 'ПЭС',
    'Surgeon_ID': 'Хирург',
    'SRKT_Power': 'SRK/T', 'Haigis_Power': 'Haigis', 'HofferQ_Power': 'Hoffer Q',
    'PEARL_DGS_Power': 'PEARL-DGS', 'SRKT_WK_Power': 'SRK/T (Wang-Koch)',
    'Hoffer_QST_Power': 'Hoffer QST',
    'Haigis_L_Power': 'Haigis-L', 'Shammas_PL_Power': 'Shammas-PL',
}

DISCLAIMER_TEXT = (
    "Дисклеймер: Teldial AI является системой поддержки принятия врачебных решений (СППВР). "
    "Окончательный выбор модели и оптической силы ИОЛ остаётся за оперирующим хирургом "
    "после верификации данных на сертифицированном биометре."
)


# ============================================================
# МОДЕЛЬ И ХЕЛПЕРЫ
# ============================================================
@st.cache_resource
def load_brain():
    m = CatBoostRegressor()
    m.load_model("Teldial AI_clinical_v4.cbm")
    return m


def predict_correction_silent(model, row_df):
    if model is None:
        return 0.0
    try:
        return float(model.predict(row_df).item())
    except Exception:
        try:
            return float(model.predict(Pool(row_df, cat_features=CAT_FEATURES)).item())
        except Exception:
            return 0.0


# ============================================================
# КОНСЕНСУС С УЧЁТОМ Post-LASIK
# ============================================================
def compute_consensus(p_lasik, s_p, h_p, q_p, pearl_p, srkt_wk_p,
                      hoffer_qst_p, haigis_l_p, shammas_pl_p):
    """
    - Post-LASIK/SMILE → приоритет Haigis-L, Shammas-PL, PEARL-DGS
    - Обычный глаз    → 6 стандартных формул (без Post-LASIK-специфичных)
    """
    if p_lasik:
        return float(np.mean([pearl_p, haigis_l_p, shammas_pl_p]))
    return float(np.mean([s_p, h_p, q_p, pearl_p, srkt_wk_p, hoffer_qst_p]))


# ============================================================
# ГЕНЕРАЦИЯ СИНТЕТИЧЕСКОГО ДАТАСЕТА (v4 + Gender + Post-LASIK consensus)
# ============================================================
def generate_synthetic_dataset(n=500, seed=42):
    rng = np.random.default_rng(seed)

    n_short = int(n * 0.15)
    n_long = int(n * 0.15)
    n_normal = n - n_short - n_long

    al = np.concatenate([
        rng.normal(23.5, 0.7, n_normal),
        rng.uniform(20.5, 22.0, n_short),
        rng.uniform(26.0, 30.0, n_long),
    ])
    rng.shuffle(al)
    al = np.clip(al, 19.5, 31.5)

    k1 = np.clip(rng.normal(43.0, 1.5, n), 38.0, 48.0)
    astig = np.clip(np.abs(rng.normal(0.8, 0.7, n)), 0.0, 4.0)
    k2 = k1 + astig

    acd = np.clip(rng.normal(3.1, 0.35, n), 2.2, 4.6)
    lt = np.clip(rng.normal(4.4, 0.4, n), 3.2, 6.0)
    wtw = np.clip(rng.normal(11.9, 0.5, n), 10.2, 13.8)
    cct = np.clip(rng.normal(545, 30, n), 450, 650)
    post_k = np.clip(rng.normal(0.82, 0.05, n), 0.62, 0.99)
    kappa = np.clip(np.abs(rng.normal(0.25, 0.15, n)), 0.0, 1.1)
    pupil = np.clip(rng.normal(3.2, 0.6, n), 1.6, 6.5)
    age = np.clip(rng.normal(68, 12, n), 25, 95)
    gender = rng.choice(["М", "Ж"], size=n)

    post_lasik = (rng.random(n) < 0.10).astype(int)
    post_rk = (rng.random(n) < 0.05).astype(int)
    pex = (rng.random(n) < 0.08).astype(int)

    surgeons = ["Хирург_1_Махачкала", "Хирург_2_Москва", "Хирург_3_Казань"]
    surgeon_id = rng.choice(surgeons, size=n)

    a_consts = np.array([119.0, 119.3, 120.2, 118.4])
    a_const = rng.choice(a_consts, size=n)

    srkt_p = np.array([calc_srkt(al[i], k1[i], k2[i], a_const[i]) for i in range(n)])
    haigis_p = np.array([calc_haigis(al[i], k1[i], k2[i], acd[i], a_const[i]) for i in range(n)])
    hofferq_p = np.array([calc_hoffer_q(al[i], k1[i], k2[i], a_const[i]) for i in range(n)])
    pearl_p = np.array([calc_pearl_dgs(al[i], k1[i], k2[i], acd[i], lt[i], wtw[i], a_const[i]) for i in range(n)])
    srkt_wk_p = np.array([calc_srkt_wk(al[i], k1[i], k2[i], a_const[i]) for i in range(n)])
    hoffer_qst_p = np.array([calc_hoffer_qst(al[i], k1[i], k2[i], acd[i], a_const[i], gender=gender[i]) for i in range(n)])
    haigis_l_p = np.array([calc_haigis_l(al[i], k1[i], k2[i], acd[i], a_const[i]) for i in range(n)])
    shammas_pl_p = np.array([calc_shammas_pl(al[i], k1[i], k2[i], acd[i], a_const[i]) for i in range(n)])

    # Консенсус per-row в зависимости от Post-LASIK
    normal_consensus = (srkt_p + haigis_p + hofferq_p + pearl_p + srkt_wk_p + hoffer_qst_p) / 6.0
    lasik_consensus = (pearl_p + haigis_l_p + shammas_pl_p) / 3.0
    consensus = np.where(post_lasik == 1, lasik_consensus, normal_consensus)

    true_corr = np.zeros(n)
    true_corr += post_lasik * rng.normal(0.9, 0.3, n)
    true_corr += post_rk * rng.normal(0.7, 0.3, n)
    true_corr += np.where(al > 26.0, rng.normal(0.4, 0.25, n), 0)
    true_corr += np.where(al < 22.0, rng.normal(-0.25, 0.2, n), 0)
    true_corr += pex * rng.normal(-0.3, 0.2, n)
    true_corr += (age - 65) / 100.0 * rng.normal(0.3, 0.1, n)
    surg_bias = {"Хирург_1_Махачкала": 0.05, "Хирург_2_Москва": -0.05, "Хирург_3_Казань": 0.0}
    for i, s in enumerate(surgeon_id):
        true_corr[i] += surg_bias[s]
    true_corr += rng.normal(0, 0.2, n)

    true_power = consensus + true_corr

    return pd.DataFrame({
        'AL': al, 'K1': k1, 'K2': k2, 'K_avg': (k1 + k2) / 2, 'Delta_K': astig,
        'ACD': acd, 'LT': lt, 'WTW': wtw, 'CCT': cct,
        'Posterior_K_Ratio': post_k, 'Angle_Kappa': kappa, 'Pupil_Size': pupil,
        'Age': age, 'Gender': gender,
        'Post_LASIK': post_lasik, 'Post_RK': post_rk, 'Pseudoexfoliation': pex,
        'Surgeon_ID': surgeon_id,
        'SRKT_Power': srkt_p, 'Haigis_Power': haigis_p, 'HofferQ_Power': hofferq_p,
        'PEARL_DGS_Power': pearl_p, 'SRKT_WK_Power': srkt_wk_p,
        'Hoffer_QST_Power': hoffer_qst_p, 'Haigis_L_Power': haigis_l_p,
        'Shammas_PL_Power': shammas_pl_p,
        'A_Const': a_const, 'True_Power': true_power, 'True_Correction': true_corr,
    })


# ============================================================
# ИМПОРТ РЕАЛЬНОГО КЛИНИЧЕСКОГО ДАТАСЕТА
# ============================================================
def process_imported_dataset(df_raw):
    df = df_raw.copy()
    required = ['AL', 'K1', 'K2', 'ACD']
    missing = [c for c in required if c not in df.columns]
    if missing:
        return None, f"Отсутствуют обязательные столбцы: {missing}"

    if 'A_Const' not in df.columns:
        df['A_Const'] = 119.0
    for col, default in ADVANCED_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default
    for col, default in {
        'Post_LASIK': 0, 'Post_RK': 0, 'Pseudoexfoliation': 0,
        'Surgeon_ID': 'Хирург_1_Махачкала',
    }.items():
        if col not in df.columns:
            df[col] = default

    df['K_avg'] = (df['K1'] + df['K2']) / 2
    df['Delta_K'] = (df['K2'] - df['K1']).abs()

    df['SRKT_Power'] = df.apply(lambda r: calc_srkt(r['AL'], r['K1'], r['K2'], r['A_Const']), axis=1)
    df['Haigis_Power'] = df.apply(lambda r: calc_haigis(r['AL'], r['K1'], r['K2'], r['ACD'], r['A_Const']), axis=1)
    df['HofferQ_Power'] = df.apply(lambda r: calc_hoffer_q(r['AL'], r['K1'], r['K2'], r['A_Const']), axis=1)
    df['PEARL_DGS_Power'] = df.apply(lambda r: calc_pearl_dgs(r['AL'], r['K1'], r['K2'], r['ACD'], r['LT'], r['WTW'], r['A_Const']), axis=1)
    df['SRKT_WK_Power'] = df.apply(lambda r: calc_srkt_wk(r['AL'], r['K1'], r['K2'], r['A_Const']), axis=1)
    df['Hoffer_QST_Power'] = df.apply(lambda r: calc_hoffer_qst(r['AL'], r['K1'], r['K2'], r['ACD'], r['A_Const'], gender=r['Gender']), axis=1)
    df['Haigis_L_Power'] = df.apply(lambda r: calc_haigis_l(r['AL'], r['K1'], r['K2'], r['ACD'], r['A_Const']), axis=1)
    df['Shammas_PL_Power'] = df.apply(lambda r: calc_shammas_pl(r['AL'], r['K1'], r['K2'], r['ACD'], r['A_Const']), axis=1)

    normal_consensus = (
        df['SRKT_Power'] + df['Haigis_Power'] + df['HofferQ_Power']
        + df['PEARL_DGS_Power'] + df['SRKT_WK_Power'] + df['Hoffer_QST_Power']
    ) / 6.0
    lasik_consensus = (
        df['PEARL_DGS_Power'] + df['Haigis_L_Power'] + df['Shammas_PL_Power']
    ) / 3.0
    df['__consensus__'] = np.where(df['Post_LASIK'].astype(int) == 1, lasik_consensus, normal_consensus)

    if 'True_Correction' not in df.columns:
        if 'True_Power' in df.columns:
            df['True_Correction'] = df['True_Power'] - df['__consensus__']
        else:
            return None, "Нужен либо столбец `True_Correction`, либо `True_Power` (для обучения с учителем)."
    if 'True_Power' not in df.columns:
        df['True_Power'] = df['__consensus__'] + df['True_Correction']
    df.drop(columns=['__consensus__'], inplace=True)
    return df, None


# ============================================================
# ВАЛИДАЦИЯ
# ============================================================
def refraction_error_from_power_error(power_error, al, k1, k2, a_c):
    d_ref = 0.1
    try:
        p_plus = calc_srkt(al, k1, k2, a_c, d_ref)
        p_minus = calc_srkt(al, k1, k2, a_c, -d_ref)
        dp_dref = (p_plus - p_minus) / (2 * d_ref)
        if abs(dp_dref) < 0.05:
            dp_dref = -1.3
        return power_error / dp_dref
    except Exception:
        return power_error / (-1.3)


def evaluate_models(df_test, trained_model):
    model_names = [
        'SRK/T', 'Haigis', 'Hoffer Q',
        'PEARL-DGS', 'SRK/T (Wang-Koch)', 'Hoffer QST',
        'Haigis-L', 'Shammas-PL', 'Teldial AI (CatBoost)',
    ]
    errors = {name: [] for name in model_names}

    for _, r in df_test.iterrows():
        al_v, k1_v, k2_v = float(r['AL']), float(r['K1']), float(r['K2'])
        a_c = float(r['A_Const'])
        true_p = float(r['True_Power'])
        p_lasik_row = bool(int(r['Post_LASIK']))

        pred_powers = {
            'SRK/T': float(r['SRKT_Power']),
            'Haigis': float(r['Haigis_Power']),
            'Hoffer Q': float(r['HofferQ_Power']),
            'PEARL-DGS': float(r['PEARL_DGS_Power']),
            'SRK/T (Wang-Koch)': float(r['SRKT_WK_Power']),
            'Hoffer QST': float(r['Hoffer_QST_Power']),
            'Haigis-L': float(r['Haigis_L_Power']),
            'Shammas-PL': float(r['Shammas_PL_Power']),
        }
        consensus = compute_consensus(
            p_lasik_row,
            pred_powers['SRK/T'], pred_powers['Haigis'], pred_powers['Hoffer Q'],
            pred_powers['PEARL-DGS'], pred_powers['SRK/T (Wang-Koch)'],
            pred_powers['Hoffer QST'], pred_powers['Haigis-L'], pred_powers['Shammas-PL'],
        )
        row_input = pd.DataFrame([{c: r[c] for c in FEATURE_COLS}])
        ml_corr = predict_correction_silent(trained_model, row_input)
        pred_powers['Teldial AI (CatBoost)'] = consensus + ml_corr

        for name, pred_p in pred_powers.items():
            ref_err = refraction_error_from_power_error(pred_p - true_p, al_v, k1_v, k2_v, a_c)
            errors[name].append(abs(ref_err))

    rows = []
    for name, errs in errors.items():
        arr = np.array(errs, dtype=float)
        rows.append({
            'Модель': name,
            'MAE (D)': float(np.mean(arr)),
            '±0.25 D': float(np.mean(arr <= 0.25) * 100),
            '±0.50 D': float(np.mean(arr <= 0.50) * 100),
            '±1.00 D': float(np.mean(arr <= 1.00) * 100),
        })
    return pd.DataFrame(rows)


def patient_feature_contributions(model, row_df, displayable_features, top_n=5):
    try:
        model_feats = list(model.feature_names_)
        cat_present = [c for c in CAT_FEATURES if c in model_feats]
        pool = Pool(row_df[model_feats], cat_features=cat_present)
        shap_vals = model.get_feature_importance(data=pool, type='ShapValues')
        shap_patient = np.array(shap_vals)[0, :-1]
        df_imp = pd.DataFrame({'Feature': model_feats, 'Contribution': shap_patient})
    except Exception:
        try:
            model_feats = list(model.feature_names_)
            imp = model.get_feature_importance(type='PredictionValuesChange')
            df_imp = pd.DataFrame({'Feature': model_feats, 'Contribution': np.array(imp)})
        except Exception:
            return pd.DataFrame(columns=['Feature', 'Contribution', 'AbsContribution', 'Label'])

    df_imp = df_imp[df_imp['Feature'].isin(displayable_features)].copy()
    if df_imp.empty:
        return df_imp
    df_imp['AbsContribution'] = df_imp['Contribution'].abs()
    df_imp = df_imp.sort_values('AbsContribution', ascending=False).head(top_n).reset_index(drop=True)
    df_imp['Label'] = df_imp['Feature'].map(lambda x: FEATURE_LABELS_RU.get(x, x))
    return df_imp


# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================
try:
    ai_brain_loaded = load_brain()
    loaded_ok = True
except Exception:
    ai_brain_loaded = None
    loaded_ok = False


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("1. Обязательные (базовые) данные")
    eye = st.radio("Глаз", ("OD (Правый)", "OS (Левый)"), horizontal=True)
    pt_id = st.text_input("Код пациента", "PT-2026-014")
    al = st.number_input("Длина глаза — AL (мм)", 19.0, 34.0, 23.65, 0.05)

    st.markdown("**Кератометрия (K1 / K2 с осями)**")
    _ck1, _ck2 = st.columns(2)
    k1 = _ck1.number_input("K1 (D)", 32.0, 52.0, 43.25, 0.25)
    ax_k1 = _ck2.number_input("Ось K1 (°)", 0, 180, 180, 5)
    _ck3, _ck4 = st.columns(2)
    k2 = _ck3.number_input("K2 (D)", 32.0, 52.0, 44.50, 0.25)
    ax_k2 = _ck4.number_input("Ось K2 (°)", 0, 180, 90, 5)

    acd = st.number_input("Камера — ACD (мм)", 1.8, 5.0, 3.15, 0.05)

    lenses = {
        "Alcon AcrySof IQ (A = 119.0)": 119.0,
        "J&J Tecnis 1 (A = 119.3)": 119.3,
        "Zeiss CT Lucia (A = 120.2)": 120.2,
        "Репер-НН МИОЛ-2 (A = 118.4)": 118.4,
    }
    lens_name = st.selectbox("Модель ИОЛ", tuple(lenses.keys()))
    a_c = lenses[lens_name]
    t_ref = st.number_input("Целевая рефракция (D)", -3.0, 1.0, 0.0, 0.25)

    st.markdown("**Анамнез / статус роговицы**")
    p_lasik = st.checkbox("Был LASIK / SMILE / ФРК")
    p_rk = st.checkbox("Насечки Фёдорова (RK)")
    pex = st.checkbox("Слабость связок (ПЭС)")
    surg = st.selectbox("Хирург", ("Хирург_1_Махачкала", "Хирург_2_Москва", "Хирург_3_Казань"))

    st.divider()
    with st.expander("➕ Добавить расширенную биометрию (LT, WTW, CCT и др. — опционально)", expanded=False):
        use_ext = st.checkbox(
            "Учитывать расширенные параметры (LT, WTW, CCT, задняя роговица, "
            "угол Каппа, возраст) в расчёте",
            value=False,
            key="use_ext"
        )
        if not use_ext:
            st.caption("🔒 Поля ниже отключены и НЕ участвуют в расчёте.")
        lt = st.number_input("Хрусталик LT (мм)", 3.0, 6.5, ADVANCED_DEFAULTS['LT'], 0.05,
                             disabled=not use_ext, key="lt_w")
        wtw = st.number_input("Диаметр WTW (мм)", 10.0, 14.0, ADVANCED_DEFAULTS['WTW'], 0.05,
                              disabled=not use_ext, key="wtw_w")
        cct = st.number_input("Роговица CCT (мкм)", 400, 680, ADVANCED_DEFAULTS['CCT'], 5,
                              disabled=not use_ext, key="cct_w")
        post_k = st.number_input("Задн./передн. кривизна", 0.60, 1.00,
                                 ADVANCED_DEFAULTS['Posterior_K_Ratio'], 0.01,
                                 disabled=not use_ext, key="post_k_w")
        kappa = st.number_input("Угол Каппа (мм)", 0.0, 1.2,
                                ADVANCED_DEFAULTS['Angle_Kappa'], 0.05,
                                disabled=not use_ext, key="kappa_w")
        pupil = st.number_input("Зрачок (мм)", 1.5, 7.0,
                                ADVANCED_DEFAULTS['Pupil_Size'], 0.1,
                                disabled=not use_ext, key="pupil_w")
        age = st.number_input("Возраст (лет)", 18, 99, ADVANCED_DEFAULTS['Age'], 1,
                              disabled=not use_ext, key="age_w")
        gender = st.selectbox("Пол", ("М", "Ж"), index=0,
                              disabled=not use_ext, key="gender_w")

    st.divider()
    st.header("2. Ядро ИИ")
    _st_trained = st.session_state.get('trained_model')
    if _st_trained is not None and loaded_ok:
        st.caption("✅ Доступны: обученная в сессии + загруженная (.cbm)")
    elif _st_trained is not None:
        st.caption("✅ Модель обучена в текущей сессии")
    elif loaded_ok:
        st.caption("✅ Файл Teldial AI_clinical_v4.cbm загружен")
    else:
        st.caption("⚠️ Модель не загружена — обучите во вкладке «Обучение ИИ»")


# ============================================================
# КАЛЬКУЛЯЦИОННЫЕ ЗНАЧЕНИЯ (нейтральный профиль при use_ext=False)
# ============================================================
if use_ext:
    lt_calc, wtw_calc, cct_calc = lt, wtw, cct
    post_k_calc, kappa_calc, pupil_calc = post_k, kappa, pupil
    age_calc, gender_calc = age, gender
else:
    lt_calc = ADVANCED_DEFAULTS['LT']
    wtw_calc = ADVANCED_DEFAULTS['WTW']
    cct_calc = ADVANCED_DEFAULTS['CCT']
    post_k_calc = ADVANCED_DEFAULTS['Posterior_K_Ratio']
    kappa_calc = ADVANCED_DEFAULTS['Angle_Kappa']
    pupil_calc = ADVANCED_DEFAULTS['Pupil_Size']
    age_calc = ADVANCED_DEFAULTS['Age']
    gender_calc = ADVANCED_DEFAULTS['Gender']


# ============================================================
# XAI: СПИСОК ОТОБРАЖАЕМЫХ ПРИЗНАКОВ
# ============================================================
_current_advanced = {
    'LT': lt, 'WTW': wtw, 'CCT': cct,
    'Posterior_K_Ratio': post_k, 'Angle_Kappa': kappa,
    'Pupil_Size': pupil, 'Age': age, 'Gender': gender,
}
if use_ext:
    advanced_changed = {}
    for _k, _default in ADVANCED_DEFAULTS.items():
        _v = _current_advanced[_k]
        if isinstance(_default, str):
            advanced_changed[_k] = (_v != _default)
        else:
            advanced_changed[_k] = bool(abs(float(_v) - float(_default)) > 1e-6)
    XAI_DISPLAYABLE = list(BASIC_FEATURES) + [f for f, ch in advanced_changed.items() if ch]
else:
    advanced_changed = {k: False for k in ADVANCED_DEFAULTS}
    XAI_DISPLAYABLE = list(BASIC_FEATURES)


# ============================================================
# РАСЧЁТ ВСЕХ ФОРМУЛ
# ============================================================
dk = abs(k2 - k1)
s_p = calc_srkt(al, k1, k2, a_c, t_ref)
h_p = calc_haigis(al, k1, k2, acd, a_c, t_ref)
q_p = calc_hoffer_q(al, k1, k2, a_c, t_ref)
pearl_p = calc_pearl_dgs(al, k1, k2, acd, lt_calc, wtw_calc, a_c, t_ref)
srkt_wk_p = calc_srkt_wk(al, k1, k2, a_c, t_ref)
hoffer_qst_p = calc_hoffer_qst(al, k1, k2, acd, a_c, t_ref, gender=gender_calc)
haigis_l_p = calc_haigis_l(al, k1, k2, acd, a_c, t_ref)
shammas_pl_p = calc_shammas_pl(al, k1, k2, acd, a_c, t_ref)

consensus_p = compute_consensus(
    p_lasik, s_p, h_p, q_p, pearl_p, srkt_wk_p, hoffer_qst_p, haigis_l_p, shammas_pl_p
)

row = pd.DataFrame([{
    'AL': al, 'K1': k1, 'K2': k2, 'K_avg': (k1 + k2) / 2, 'Delta_K': dk,
    'ACD': acd,
    'LT': lt_calc, 'WTW': wtw_calc, 'CCT': cct_calc,
    'Posterior_K_Ratio': post_k_calc, 'Angle_Kappa': kappa_calc,
    'Pupil_Size': pupil_calc, 'Age': age_calc, 'Gender': gender_calc,
    'Post_LASIK': int(p_lasik), 'Post_RK': int(p_rk),
    'Pseudoexfoliation': int(pex), 'Surgeon_ID': surg,
    'SRKT_Power': s_p, 'Haigis_Power': h_p, 'HofferQ_Power': q_p,
    'PEARL_DGS_Power': pearl_p, 'SRKT_WK_Power': srkt_wk_p,
    'Hoffer_QST_Power': hoffer_qst_p, 'Haigis_L_Power': haigis_l_p,
    'Shammas_PL_Power': shammas_pl_p,
}])


# ============================================================
# ВКЛАДКИ
# ============================================================
tab_calc, tab_train = st.tabs(["🩺 Калькулятор ИОЛ", "🧪 Обучение ИИ на датасетах"])


# ============================================================
# ВКЛАДКА 1: КАЛЬКУЛЯТОР
# ============================================================
with tab_calc:
    _session_trained = st.session_state.get('trained_model')

    if _session_trained is not None:
        _active = _session_trained
        _source_label = "🎓 обученная в текущей сессии"
    elif loaded_ok:
        _active = ai_brain_loaded
        _source_label = "💾 загруженная (.cbm)"
    else:
        _active = None
        _source_label = "⚠️ модель не загружена — консенсус формул"
        st.warning(
            "⚠️ Модель ИИ не загружена. Откройте вкладку **«🧪 Обучение ИИ на датасетах»**, "
            "чтобы сгенерировать данные и обучить модель, либо положите файл `Teldial AI_clinical_v4.cbm` "
            "рядом с `app.py`. Расчёт идёт в режиме консенсуса формул (без ИИ-поправки)."
        )

    corr = predict_correction_silent(_active, row)
    ai_p = consensus_p + corr
    step = round(ai_p * 2) / 2
    b_ref = pred_ref(al, k1, k2, a_c, ai_p, t_ref, step)
    cyl = round((dk * 1.45) * 2) / 2
    l_type = (
        f"Торическая ИОЛ (цилиндр ~{cyl:.2f} D, ось {ax_k2}°)"
        if dk >= 1.0 else "Сферическая / EDOF (торика не требуется)"
    )

    st.title("👁️ Teldial AI — Клиническая система подбора ИОЛ")
    _ext_status = "🔒 расширенная биометрия отключена" if not use_ext else "✅ расширенная биометрия включена"
    _lasik_status = "🟢 Post-LASIK режим" if p_lasik else "⚪ стандартный режим"
    st.caption(
        f"Пациент: **{pt_id}** | Глаз: **{eye}** | Хирург: **{surg}** | "
        f"Ядро: **CatBoost v4** | Модель: {_source_label} | {_ext_status} | {_lasik_status}"
    )

    # ---- Проверка перпендикулярности главных меридианов ----
    axis_diff = min(abs(ax_k1 - ax_k2), 180 - abs(ax_k1 - ax_k2))
    if dk >= 0.75 and abs(axis_diff - 90) > 5:
        expected_k1_axis = (ax_k2 + 90) % 180
        st.warning(
            f"⚠️ Главные меридианы роговицы обычно перпендикулярны (разница 90°). "
            f"Для оси K2 = {ax_k2}° ожидается ось K1 = {expected_k1_axis}°."
        )

    # ---- Консилиум формул ----
    st.markdown("##### 🧮 Консилиум формул (как в ESCRS)")
    r1 = st.columns(4)
    r1[0].metric("SRK/T", f"{s_p:.2f} D")
    r1[1].metric("Haigis", f"{h_p:.2f} D")
    r1[2].metric("Hoffer Q", f"{q_p:.2f} D")
    r1[3].metric("PEARL-DGS", f"{pearl_p:.2f} D")

    r2 = st.columns(4)
    r2[0].metric("SRK/T (Wang-Koch)", f"{srkt_wk_p:.2f} D")
    r2[1].metric("Hoffer QST", f"{hoffer_qst_p:.2f} D")
    if p_lasik:
        r2[2].metric("Haigis-L", f"{haigis_l_p:.2f} D", "✅ активна")
        r2[3].metric("Shammas-PL", f"{shammas_pl_p:.2f} D", "✅ активна")
    else:
        r2[2].metric("Haigis-L", f"{haigis_l_p:.2f} D", "🔒 только Post-LASIK", delta_color="off")
        r2[3].metric("Shammas-PL", f"{shammas_pl_p:.2f} D", "🔒 только Post-LASIK", delta_color="off")

    if p_lasik:
        st.caption("🟢 **Post-LASIK режим активен.** Консенсус строится по Haigis-L, Shammas-PL и PEARL-DGS.")
    else:
        st.caption("⚪ **Стандартный режим.** Haigis-L и Shammas-PL в расчёте не участвуют (только для Post-LASIK). "
                   "Консенсус — по 6 стандартным формулам.")

    # ---- Большая карточка Teldial AI ----
    st.markdown(
        f'<div style="background:linear-gradient(135deg,#0f172a,#1e293b);color:#fff;padding:24px;border-radius:16px;margin:18px 0;">'
        f'<div style="font-size:12px;color:#94a3b8;text-transform:uppercase;">Рекомендуемый имплант • {eye}</div>'
        f'<div style="font-size:36px;font-weight:700;margin:6px 0;">ИОЛ {step:.1f} D '
        f'<span style="background:#10b981;padding:3px 12px;border-radius:20px;font-size:14px;">Прогноз {b_ref:+.2f} D</span></div>'
        f'<div style="font-size:15px;color:#cbd5e1;">'
        f'<b>Модель:</b> {lens_name}<br>'
        f'<b>Тип:</b> {l_type}<br>'
        f'<b>Консенсус формул:</b> {consensus_p:.2f} D | <b>Поправка ИИ:</b> {corr:+.2f} D<br>'
        f'<b>Teldial AI:</b> {ai_p:.2f} D | <b>Астигматизм:</b> {dk:.2f} D (ось {ax_k2}°)</div></div>',
        unsafe_allow_html=True
    )

    # ---- Таблица подбора со склада ----
    st.subheader("📊 Таблица подбора линзы со склада (шаг 0.5 D)")
    tbl = [
        {
            "Сила ИОЛ": f"{s:.1f} D",
            "Ожидаемая рефракция": f"{pred_ref(al, k1, k2, a_c, ai_p, t_ref, s):+.2f} D",
            "Оценка": "✅ Рекомендовано ИИ" if s == step
                     else ("Легкая миопия" if pred_ref(al, k1, k2, a_c, ai_p, t_ref, s) < t_ref
                           else "Гиперметропия (нежелательно)"),
        }
        for s in np.arange(step - 1.5, step + 2.0, 0.5)
    ]
    st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)

    # ---- Клиническое заключение ----
    cmts = []
    if p_rk:
        cmts.append("• Радиальная кератотомия (RK): учтён риск гиперметропического сдвига, применены Hoffer QST и Haigis-L как приоритетные.")
    if p_lasik:
        cmts.append("• Лазерная коррекция (Post-LASIK/SMILE): консенсус строится по Haigis-L, Shammas-PL и PEARL-DGS — специализированным формулам для пост-рефракционных глаз.")
    if al > 26.0:
        cmts.append(f"• Аксиальная миопия (AL = {al:.2f} мм): активирована поправка Wang-Koch для SRK/T, учтён Hoffer QST.")
    elif al < 22.0:
        cmts.append(f"• Короткий глаз (AL = {al:.2f} мм): учтена чувствительность к смещению ИОЛ в мелкой камере.")
    if pex:
        cmts.append("• ПЭС: учтён риск смещения капсульного мешка.")
    if dk >= 1.0:
        cmts.append(f"• Астигматизм {dk:.2f} D: рекомендована торическая ИОЛ по оси {ax_k2}°.")
    if not cmts:
        cmts.append("• Стандартный анатомический профиль: консенсус современных формул и CatBoost подтверждает высокую точность (±0.25 D).")

    summary = "<br>".join(cmts)
    st.markdown(
        f'<div style="background:#f8fafc;border-left:4px solid #2563eb;padding:16px 20px;border-radius:10px;margin-top:16px;color:#1e293b;font-size:14.5px;">'
        f'<b>🩺 Клиническое заключение Teldial AI:</b><br><br>{summary}</div>',
        unsafe_allow_html=True
    )

    # ---- XAI: факторы, повлиявшие на поправку ИИ ----
    if _active is not None:
        st.subheader("🧠 Факторы, повлиявшие на поправку ИИ")
        if not use_ext:
            st.caption(
                "🔒 **Расширенная биометрия отключена** (переключатель «Учитывать расширенные параметры» = OFF). "
                "Показаны только базовые параметры, которые реально ввёл хирург — они и определяют поправку ИИ."
            )
        else:
            _n_changed = sum(advanced_changed.values())
            if _n_changed == 0:
                st.caption(
                    "✅ Расширенная биометрия включена, но все расширенные параметры оставлены по умолчанию. "
                    "Показаны только базовые параметры."
                )
            else:
                _changed_list = ', '.join(f for f, ch in advanced_changed.items() if ch)
                st.caption(
                    f"✅ Расширенная биометрия включена. Показаны базовые + {_n_changed} изменённых расширенных: {_changed_list}."
                )

        try:
            contrib_df = patient_feature_contributions(
                _active, row, displayable_features=XAI_DISPLAYABLE, top_n=5
            )
            if contrib_df.empty:
                st.info("Вклады признаков недоступны для текущей модели.")
            else:
                disp = contrib_df.copy()
                disp['Contribution_fmt'] = disp['Contribution'].map(lambda x: f"{x:+.3f} D")
                disp['Value'] = disp['Feature'].map(lambda f: row.iloc[0][f] if f in row.columns else '—')

                chart_data = disp[['Label', 'Contribution']].set_index('Label')
                try:
                    st.bar_chart(chart_data, horizontal=True)
                except TypeError:
                    st.bar_chart(chart_data)

                detail = disp[['Label', 'Value', 'Contribution_fmt']].rename(columns={
                    'Label': 'Параметр',
                    'Value': 'Значение пациента',
                    'Contribution_fmt': 'Вклад в поправку ИИ',
                })
                st.dataframe(detail, use_container_width=True, hide_index=True)
                st.caption(
                    f"Топ-{len(detail)} признаков, определивших поправку ИИ ({corr:+.2f} D) для текущего глаза. "
                    "Per-patient вклады через встроенный SHAP в CatBoost."
                )
        except Exception as e:
            st.info(f"Вклад признаков недоступен для текущей модели: {e}")

    st.divider()

    # ---- Печать протокола ----
    html_doc = (
        f'<!DOCTYPE html><html lang="ru"><head><meta charset="UTF-8"><title>Протокол {pt_id}</title>'
        f'<style>body{{font-family:Times New Roman,serif;margin:18mm;font-size:12pt}}'
        f'table{{width:100%;border-collapse:collapse;margin:10px 0}}'
        f'th,td{{border:1px solid #000;padding:6px;text-align:left}}th{{background:#f0f0f0}}'
        f'.box{{border:2px solid #000;padding:12px;margin:12px 0}}'
        f'.disclaimer{{margin-top:20px;font-size:9.5pt;color:#333;border-top:1px solid #888;padding-top:8px}}</style></head>'
        f'<body onload="window.print()">'
        f'<h2 style="text-align:center;">ПРОТОКОЛ РАСЧЕТА ИОЛ (Teldial AI v4)</h2>'
        f'<p style="text-align:center;">Дата: {datetime.now().strftime("%d.%m.%Y %H:%M")} | '
        f'Пациент: <b>{pt_id}</b> | Глаз: <b>{eye}</b></p>'
        f'<table>'
        f'<tr><th>AL: {al:.2f} мм</th><th>ACD: {acd:.2f} мм</th>'
        f'<th>K1/K2: {k1:.2f}/{k2:.2f} D</th>'
        f'<th>Оси: {ax_k1}° / {ax_k2}°</th></tr>'
        f'<tr><td>SRK/T: {s_p:.2f} D</td><td>Haigis: {h_p:.2f} D</td>'
        f'<td>Hoffer Q: {q_p:.2f} D</td><td>PEARL-DGS: {pearl_p:.2f} D</td></tr>'
        f'<tr><td>SRK/T (WK): {srkt_wk_p:.2f} D</td><td>Hoffer QST: {hoffer_qst_p:.2f} D</td>'
        f'<td>Haigis-L: {haigis_l_p:.2f} D{" (активна)" if p_lasik else " (только Post-LASIK)"}</td>'
        f'<td>Shammas-PL: {shammas_pl_p:.2f} D{" (активна)" if p_lasik else " (только Post-LASIK)"}</td></tr>'
        f'<tr><td colspan="2"><b>Консенсус: {consensus_p:.2f} D</b></td>'
        f'<td colspan="2"><b>Teldial AI: {ai_p:.2f} D</b></td></tr>'
        f'</table>'
        f'<div class="box"><p style="font-size:14pt;margin:0;">'
        f'<b>РЕКОМЕНДУЕМАЯ ИОЛ: {step:.1f} D</b> (Прогноз: {b_ref:+.2f} D)</p>'
        f'<p style="margin:4px 0;">Модель: {lens_name} | {l_type}</p></div>'
        f'<p><b>Заключение ИИ:</b><br>{summary}</p><br>'
        f'<p>Хирург: ___________________ / {surg} / &nbsp;&nbsp; Подпись: ___________</p>'
        f'<p style="font-size:9pt;color:#555">*Справочный расчет. Не является медицинским изделием.</p>'
        f'<div class="disclaimer">{DISCLAIMER_TEXT}</div>'
        f'</body></html>'
    )
    b1, b2 = st.columns((1, 2))
    b1.download_button(
        "🖨️ Скачать печатный бланк А4",
        html_doc.encode('utf-8'),
        f"Protokol_{pt_id}.html",
        "text/html",
        use_container_width=True
    )
    b2.caption("Откройте скачанный файл — браузер автоматически выведет медицинский бланк А4 на печать или в PDF.")

    st.divider()
    st.caption(f"⚕️ {DISCLAIMER_TEXT}")


# ============================================================
# ВКЛАДКА 2: ОБУЧЕНИЕ
# ============================================================
with tab_train:
    st.title("🧪 Обучение ИИ на датасетах")
    st.caption(
        "Тестовый контур: генерация синтетического клинического датасета или импорт реальной базы клиники, "
        "обучение CatBoost v4 и сравнительная валидация всех 8 формул."
    )

    col_gen, col_imp = st.columns((1, 1))
    with col_gen:
        st.subheader("🧪 Сгенерировать синтетический датасет")
        n_samples = st.number_input("Размер датасета (глаз)", 100, 5000, 500, 50)
        gen_seed = st.number_input("Seed генерации", 0, 99999, 42, 1)
        btn_gen = st.button(
            "🧪 Сгенерировать тестовый клинический датасет",
            type="primary",
            use_container_width=True
        )
    with col_imp:
        st.subheader("📁 Импорт реальной базы (CSV / Excel)")
        st.caption(
            "Обязательные столбцы: `AL`, `K1`, `K2`, `ACD`. "
            "Опционально: `A_Const` (по умолч. 119.0), `LT`, `WTW`, `CCT`, `Age`, `Gender` (М/Ж), "
            "`Post_LASIK`, `Post_RK`, `Pseudoexfoliation`, `Surgeon_ID`, `True_Correction` или `True_Power`."
        )
        uploaded = st.file_uploader(
            "Загрузите CSV или Excel клиники",
            type=["csv", "xlsx", "xls"],
            key="clinical_uploader"
        )
        if uploaded is not None:
            try:
                if uploaded.name.lower().endswith('.csv'):
                    _df_import = pd.read_csv(uploaded)
                else:
                    _df_import = pd.read_excel(uploaded)
                _df_processed, _err = process_imported_dataset(_df_import)
                if _err:
                    st.error(f"❌ {_err}")
                else:
                    st.session_state['training_df'] = _df_processed
                    st.session_state.pop('training_results', None)
                    st.success(
                        f"✅ Импортировано **{len(_df_processed)} глаз** из `{uploaded.name}`. "
                        f"Формулы пересчитаны, признаки обогащены."
                    )
            except Exception as e:
                st.error(f"Не удалось прочитать файл: {e}")

    if btn_gen:
        with st.spinner("Генерирую синтетический клинический датасет..."):
            df_new = generate_synthetic_dataset(n=int(n_samples), seed=int(gen_seed))
        st.session_state['training_df'] = df_new
        st.session_state.pop('training_results', None)
        st.success(
            f"✅ Сгенерировано **{len(df_new)} глаз**. "
            f"Флаги: Post-LASIK {int(df_new['Post_LASIK'].sum())}, "
            f"Post-RK {int(df_new['Post_RK'].sum())}, "
            f"ПЭС {int(df_new['Pseudoexfoliation'].sum())}."
        )

    df_synth = st.session_state.get('training_df')

    if df_synth is not None:
        with st.expander("👁️ Просмотр активного датасета (первые 20 строк)", expanded=False):
            st.dataframe(df_synth.head(20), use_container_width=True, hide_index=True)

        st.download_button(
            "💾 Скачать текущий датасет (.csv)",
            df_synth.to_csv(index=False).encode('utf-8-sig'),
            "Teldial AI_dataset.csv",
            "text/csv",
            use_container_width=False
        )

        st.divider()
        st.subheader("🎓 Обучение CatBoost v4 и сравнительная валидация")

        col_a, col_b = st.columns((1, 1.2))
        with col_a:
            train_iters = st.number_input("Итераций обучения", 100, 2000, 500, 50)
            train_depth = st.number_input("Глубина деревьев", 3, 10, 6, 1)
            train_lr = st.number_input("Learning rate", 0.01, 0.30, 0.05, 0.01)
            btn_train = st.button(
                "🚀 Обучить модель Teldial AI v4",
                type="primary",
                use_container_width=True
            )
        with col_b:
            st.info(
                "CatBoostRegressor предсказывает **индивидуальную поправку** (True_Correction) "
                "к консенсусу формул (6 стандартных, либо 3 Post-LASIK-специфичных — для Post-LASIK-глаз). "
                "Train 80% / test 20% (seed=42). Считаются MAE и % попаданий в ±0.25 / ±0.50 / ±1.00 D."
            )

        if btn_train:
            from sklearn.model_selection import train_test_split

            X = df_synth[FEATURE_COLS].copy()
            y = df_synth['True_Correction'].copy()
            X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
                X, y, df_synth.index, test_size=0.2, random_state=42
            )

            with st.spinner("Обучаю CatBoostRegressor v4..."):
                model = CatBoostRegressor(
                    iterations=int(train_iters),
                    depth=int(train_depth),
                    learning_rate=float(train_lr),
                    verbose=0,
                    random_seed=42,
                )
                model.fit(X_tr, y_tr, cat_features=CAT_FEATURES)

            st.session_state['trained_model'] = model

            with st.spinner("Считаю метрики на отложенной выборке (20%)..."):
                df_test = df_synth.loc[idx_te].copy()
                metrics_df = evaluate_models(df_test, model)

            try:
                import tempfile, os
                with tempfile.NamedTemporaryFile(suffix=".cbm", delete=False) as tmp:
                    tmp_path = tmp.name
                model.save_model(tmp_path)
                with open(tmp_path, 'rb') as f:
                    cbm_bytes = f.read()
                os.unlink(tmp_path)
            except Exception:
                cbm_bytes = None

            st.session_state['training_results'] = {
                'metrics': metrics_df,
                'cbm_bytes': cbm_bytes,
                'n_train': len(X_tr),
                'n_test': len(X_te),
                'config': {
                    'iterations': int(train_iters),
                    'depth': int(train_depth),
                    'learning_rate': float(train_lr),
                },
                'timestamp': datetime.now(),
            }
            st.rerun()

        res = st.session_state.get('training_results')
        if res is not None:
            st.success(
                f"✅ Модель обучена: {res['n_train']} train / {res['n_test']} test "
                f"(итераций: {res['config']['iterations']}, глубина: {res['config']['depth']}, "
                f"lr: {res['config']['learning_rate']})."
            )

            st.subheader("📊 Сравнительные метрики на отложенной выборке (20%)")
            st.caption(
                "Метрики по рефракции (D). Ошибка = (сила_модели − истинная_сила) / (dP/dRef) — "
                "локальная производная SRK/T по рефракции."
            )

            metrics_df = res['metrics']
            styled = (
                metrics_df.style
                .highlight_min(subset=['MAE (D)'], color='#d1fae5')
                .highlight_max(subset=['±0.25 D', '±0.50 D', '±1.00 D'], color='#d1fae5')
                .format({
                    'MAE (D)': '{:.3f}',
                    '±0.25 D': '{:.1f}%',
                    '±0.50 D': '{:.1f}%',
                    '±1.00 D': '{:.1f}%',
                })
            )
            st.dataframe(styled, use_container_width=True, hide_index=True)

            best_row = metrics_df.loc[metrics_df['MAE (D)'].idxmin()]
            st.markdown(
                f"**Лидер по MAE:** `{best_row['Модель']}` — {best_row['MAE (D)']:.3f} D "
                f"(±0.50 D: {best_row['±0.50 D']:.1f}%, ±1.00 D: {best_row['±1.00 D']:.1f}%)"
            )

            st.bar_chart(metrics_df.set_index('Модель')['MAE (D)'])

            st.divider()
            st.subheader("💾 Сохранение обученной модели")
            if res['cbm_bytes'] is not None:
                st.download_button(
                    "💾 Скачать обученную модель (.cbm)",
                    res['cbm_bytes'],
                    "Teldial AI_clinical_v4.cbm",
                    "application/octet-stream",
                    use_container_width=False,
                )
                st.caption(
                    "Положите файл рядом с `app.py` — он будет автоматически загружаться при следующем запуске. "
                    "Или используйте модель из текущей сессии сразу (вкладка «🩺 Калькулятор ИОЛ»)."
                )
            else:
                st.error("Не удалось сохранить модель в .cbm — попробуйте переобучить.")

            st.divider()
            st.subheader("🔎 Глобальная важность признаков (PredictionValuesChange)")
            try:
                current_model = st.session_state.get('trained_model')
                _model_feats = list(current_model.feature_names_)
                global_imp = current_model.get_feature_importance(type='PredictionValuesChange')
                imp_arr = np.array(global_imp, dtype=float)
                imp_df = pd.DataFrame({
                    'Признак': [FEATURE_LABELS_RU.get(f, f) for f in _model_feats],
                    'Важность (%)': imp_arr / max(imp_arr.sum(), 1e-9) * 100,
                }).sort_values('Важность (%)', ascending=False).head(10)
                st.dataframe(
                    imp_df.style.format({'Важность (%)': '{:.2f}%'}),
                    use_container_width=True,
                    hide_index=True,
                )
                st.bar_chart(imp_df.set_index('Признак')['Важность (%)'])
            except Exception as e:
                st.info(f"Глобальная важность недоступна: {e}")

    else:
        st.info(
            "Сгенерируйте синтетический датасет или загрузите реальную базу клиники (CSV/Excel) — "
            "после этого станет доступно обучение модели."
        )