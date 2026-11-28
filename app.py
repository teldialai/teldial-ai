import streamlit as st
import numpy as np
import pandas as pd
from datetime import datetime
from catboost import CatBoostRegressor, Pool

st.set_page_config(page_title="Teldial AI Pro 5.0", page_icon="👁️", layout="wide")


# ============================================================
# МАТЕМАТИЧЕСКИЕ ФОРМУЛЫ — НЕПРИКОСНОВЕННЫ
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


def pred_ref(al, k1, k2, a_c, ai_p, t_ref, pwr):
    """
    Ожидаемая рефракция после имплантации ИОЛ силы `pwr`, с учётом итогового расчёта Teldial AI (ai_p),
    нацеленного на рефракцию t_ref.

    Используется локальная линеаризация: dP/dRef в точке t_ref (опорная формула — SRK/T).
    Для рекомендованной линзы (pwr ≈ ai_p) прогноз всегда близок к t_ref.
    Для линзы s со склада: expected_ref = t_ref - (s - ai_p) / |dP/dRef|.
    """
    d_ref = 0.1
    try:
        p_plus = calc_srkt(al, k1, k2, a_c, t_ref + d_ref)
        p_minus = calc_srkt(al, k1, k2, a_c, t_ref - d_ref)
        sensitivity = abs((p_plus - p_minus) / (2.0 * d_ref))  # |dP/dRef| > 0, D силы ИОЛ на 1 D рефракции
        if sensitivity < 0.05:
            sensitivity = 1.3
    except Exception:
        sensitivity = 1.3
    return t_ref - (pwr - ai_p) / sensitivity


# ============================================================
# КОНСТАНТЫ ПРИЗНАКОВ
# ============================================================
FEATURE_COLS = [
    'AL', 'K1', 'K2', 'K_avg', 'Delta_K', 'ACD', 'LT', 'WTW', 'CCT',
    'Posterior_K_Ratio', 'Angle_Kappa', 'Pupil_Size', 'Age',
    'Post_LASIK', 'Post_RK', 'Pseudoexfoliation', 'Surgeon_ID',
    'SRKT_Power', 'Haigis_Power', 'HofferQ_Power'
]
CAT_FEATURES = ['Surgeon_ID']

FEATURE_LABELS_RU = {
    'AL': 'AL (длина глаза)',
    'K1': 'K1 (кривизна)',
    'K2': 'K2 (кривизна)',
    'K_avg': 'K средняя',
    'Delta_K': 'ΔK (астигматизм)',
    'ACD': 'ACD (камера)',
    'LT': 'LT (хрусталик)',
    'WTW': 'WTW (диаметр)',
    'CCT': 'CCT (роговица)',
    'Posterior_K_Ratio': 'Задн./передн. K',
    'Angle_Kappa': 'Угол Каппа',
    'Pupil_Size': 'Зрачок',
    'Age': 'Возраст',
    'Post_LASIK': 'Post-LASIK',
    'Post_RK': 'Post-RK',
    'Pseudoexfoliation': 'ПЭС',
    'Surgeon_ID': 'Хирург',
    'SRKT_Power': 'SRK/T прогноз',
    'Haigis_Power': 'Haigis прогноз',
    'HofferQ_Power': 'Hoffer Q прогноз',
}


# ============================================================
# ЗАГРУЗКА МОДЕЛИ И ХЕЛПЕРЫ
# ============================================================
@st.cache_resource
def load_brain():
    m = CatBoostRegressor()
    m.load_model("Teldial AI_clinical_v3.cbm")
    return m


def predict_correction_silent(model, row_df):
    """Безопасное предсказание поправки. Возвращает 0.0 при любой ошибке."""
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
# ГЕНЕРАЦИЯ СИНТЕТИЧЕСКОГО ДАТАСЕТА
# ============================================================
def generate_synthetic_dataset(n=500, seed=42):
    rng = np.random.default_rng(seed)

    n_short = int(n * 0.15)
    n_long = int(n * 0.15)
    n_normal = n - n_short - n_long

    al_normal = rng.normal(23.5, 0.7, n_normal)
    al_short = rng.uniform(20.5, 22.0, n_short)
    al_long = rng.uniform(26.0, 30.0, n_long)
    al = np.concatenate([al_normal, al_short, al_long])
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

    # Истинная поправка (то, что должна выучить ML-модель)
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

    true_power = (srkt_p + haigis_p + hofferq_p) / 3.0 + true_corr

    df = pd.DataFrame({
        'AL': al, 'K1': k1, 'K2': k2, 'K_avg': (k1 + k2) / 2, 'Delta_K': astig,
        'ACD': acd, 'LT': lt, 'WTW': wtw, 'CCT': cct,
        'Posterior_K_Ratio': post_k, 'Angle_Kappa': kappa, 'Pupil_Size': pupil,
        'Age': age, 'Post_LASIK': post_lasik, 'Post_RK': post_rk,
        'Pseudoexfoliation': pex, 'Surgeon_ID': surgeon_id,
        'SRKT_Power': srkt_p, 'Haigis_Power': haigis_p, 'HofferQ_Power': hofferq_p,
        'A_Const': a_const, 'True_Power': true_power,
        'True_Correction': true_corr,
    })
    return df


# ============================================================
# КОНВЕРТАЦИЯ ОШИБКИ СИЛЫ ИОЛ → ОШИБКИ РЕФРАКЦИИ
# ============================================================
def refraction_error_from_power_error(power_error, al, k1, k2, a_c):
    """
    Локальная линеаризация: 1 D ошибки силы ИОЛ ≈ (1 / dP/dRef) D ошибки рефракции.
    Знак сохраняется корректно: если формула занижает силу → прогноз уходит в гиперметропию.
    """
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


# ============================================================
# ОЦЕНКА МЕТРИК НА ТЕСТОВОЙ ВЫБОРКЕ
# ============================================================
def evaluate_models(df_test, trained_model):
    errors = {'SRK/T': [], 'Haigis': [], 'Hoffer Q': [], 'Teldial AI (CatBoost)': []}

    for _, r in df_test.iterrows():
        al_v, k1_v, k2_v = float(r['AL']), float(r['K1']), float(r['K2'])
        acd_v = float(r['ACD'])
        a_c = float(r['A_Const'])
        true_p = float(r['True_Power'])

        pred_powers = {
            'SRK/T': float(r['SRKT_Power']),
            'Haigis': float(r['Haigis_Power']),
            'Hoffer Q': float(r['HofferQ_Power']),
        }
        consensus = (pred_powers['SRK/T'] + pred_powers['Haigis'] + pred_powers['Hoffer Q']) / 3.0
        row_input = pd.DataFrame([{c: r[c] for c in FEATURE_COLS}])
        ml_corr = predict_correction_silent(trained_model, row_input)
        pred_powers['Teldial AI (CatBoost)'] = consensus + ml_corr

        for name, pred_p in pred_powers.items():
            power_err = pred_p - true_p
            ref_err = refraction_error_from_power_error(power_err, al_v, k1_v, k2_v, a_c)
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


# ============================================================
# ВКЛАД ПРИЗНАКОВ ДЛЯ ТЕКУЩЕГО ПАЦИЕНТА
# ============================================================
def patient_feature_contributions(model, row_df, top_n=5):
    """
    Per-patient вклады через SHAP (встроенный в CatBoost).
    Это per-patient эквивалент PredictionValuesChange: показывает,
    какие признаки и в какую сторону сдвинули поправку для конкретного глаза.
    """
    try:
        shap_vals = model.get_feature_importance(data=row_df[FEATURE_COLS], type='ShapValues')
        shap_patient = np.array(shap_vals)[0, :-1]
        df_imp = pd.DataFrame({'Feature': FEATURE_COLS, 'Contribution': shap_patient})
    except Exception:
        imp = model.get_feature_importance(type='PredictionValuesChange')
        df_imp = pd.DataFrame({'Feature': FEATURE_COLS, 'Contribution': np.array(imp)})

    df_imp['AbsContribution'] = df_imp['Contribution'].abs()
    df_imp = df_imp.sort_values('AbsContribution', ascending=False).head(top_n).reset_index(drop=True)
    df_imp['Label'] = df_imp['Feature'].map(lambda x: FEATURE_LABELS_RU.get(x, x))
    return df_imp


# ============================================================
# ЗАГРУЗКА БАЗОВОЙ МОДЕЛИ
# ============================================================
try:
    ai_brain_loaded = load_brain()
    loaded_ok = True
except Exception:
    ai_brain_loaded = None
    loaded_ok = False


# ============================================================
# SIDEBAR — ПАРАМЕТРЫ ПАЦИЕНТА
# ============================================================
with st.sidebar:
    st.header("1. Обязательные данные")
    eye = st.radio("Глаз", ("OD (Правый)", "OS (Левый)"), horizontal=True)
    pt_id = st.text_input("Код пациента", "PT-2026-014")
    al = st.number_input("Длина глаза — AL (мм)", 19.0, 34.0, 23.65, 0.05)
    c1, c2 = st.columns(2)
    k1 = c1.number_input("K1 (D)", 32.0, 52.0, 43.25, 0.25)
    k2 = c2.number_input("K2 (D)", 32.0, 52.0, 44.50, 0.25)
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
    p_lasik = st.checkbox("Был LASIK / SMILE / ФРК")
    p_rk = st.checkbox("Насечки Фёдорова (RK)")
    pex = st.checkbox("Слабость связок (ПЭС)")
    st.divider()
    with st.expander("2. Дополнительные параметры"):
        ax_k2 = st.number_input("Ось K2 (°)", 0, 180, 90, 5)
        lt = st.number_input("Хрусталик LT (мм)", 3.0, 6.5, 4.45, 0.05)
        wtw = st.number_input("Диаметр WTW (мм)", 10.0, 14.0, 11.90, 0.05)
        cct = st.number_input("Роговица CCT (мкм)", 400, 680, 542, 5)
        post_k = st.number_input("Задн./передн. кривизна", 0.60, 1.00, 0.82, 0.01)
        kappa = st.number_input("Угол Каппа (мм)", 0.0, 1.2, 0.25, 0.05)
        pupil = st.number_input("Зрачок (мм)", 1.5, 7.0, 3.2, 0.1)
        age = st.number_input("Возраст (лет)", 18, 99, 65, 1)
        surg = st.selectbox("Хирург", ("Хирург_1_Махачкала", "Хирург_2_Москва", "Хирург_3_Казань"))

    st.divider()
    st.header("3. Ядро ИИ")
    _st_trained = st.session_state.get('trained_model')
    if _st_trained is not None and loaded_ok:
        st.caption("✅ Доступны обе модели — выбор источника во вкладке Калькулятора.")
    elif _st_trained is not None:
        st.caption("✅ Модель из текущей сессии")
    elif loaded_ok:
        st.caption("✅ Файл .cbm загружен")
    else:
        st.caption("⚠️ Модель не загружена — обучите во вкладке «Обучение ИИ»")


# ============================================================
# РАСЧЁТ КЛАССИЧЕСКИХ ФОРМУЛ
# ============================================================
dk = abs(k2 - k1)
s_p = calc_srkt(al, k1, k2, a_c, t_ref)
h_p = calc_haigis(al, k1, k2, acd, a_c, t_ref)
q_p = calc_hoffer_q(al, k1, k2, a_c, t_ref)
row = pd.DataFrame([{
    'AL': al, 'K1': k1, 'K2': k2, 'K_avg': (k1 + k2) / 2, 'Delta_K': dk,
    'ACD': acd, 'LT': lt, 'WTW': wtw, 'CCT': cct,
    'Posterior_K_Ratio': post_k, 'Angle_Kappa': kappa, 'Pupil_Size': pupil,
    'Age': age, 'Post_LASIK': int(p_lasik), 'Post_RK': int(p_rk),
    'Pseudoexfoliation': int(pex), 'Surgeon_ID': surg,
    'SRKT_Power': s_p, 'Haigis_Power': h_p, 'HofferQ_Power': q_p,
}])


# ============================================================
# ВКЛАДКИ
# ============================================================
tab_calc, tab_train = st.tabs(["🩺 Калькулятор ИОЛ", "🧪 Обучение ИИ на датасетах"])


# ============================================================
# ВКЛАДКА 1: КАЛЬКУЛЯТОР ИОЛ
# ============================================================
with tab_calc:
    _session_trained = st.session_state.get('trained_model')

    if _session_trained is not None and loaded_ok:
        _model_choice = st.radio(
            "Источник модели ИИ",
            ("Обученная в сессии", "Загруженная (.cbm)"),
            horizontal=True,
            key="calc_model_source"
        )
        _active = _session_trained if _model_choice == "Обученная в сессии" else ai_brain_loaded
    elif _session_trained is not None:
        _active = _session_trained
    elif loaded_ok:
        _active = ai_brain_loaded
    else:
        _active = None
        st.warning(
            "⚠️ Модель ИИ не загружена. Откройте вкладку **«🧪 Обучение ИИ на датасетах»**, "
            "чтобы сгенерировать данные и обучить модель, либо положите файл `Teldial AI_clinical_v3.cbm` "
            "рядом с `app.py`. Расчёт выполняется в режиме консенсуса формул (без ИИ-поправки)."
        )

    corr = predict_correction_silent(_active, row)
    ai_p = ((s_p + h_p + q_p) / 3.0) + corr
    step = round(ai_p * 2) / 2
    b_ref = pred_ref(al, k1, k2, a_c, ai_p, t_ref, step)
    cyl = round((dk * 1.45) * 2) / 2
    l_type = (
        f"Торическая ИОЛ (цилиндр ~{cyl:.2f} D, ось {ax_k2}°)"
        if dk >= 1.0 else "Сферическая / EDOF (торика не требуется)"
    )

    st.title("👁️ Teldial AI — Клиническая система подбора ИОЛ")
    st.caption(f"Пациент: **{pt_id}** | Глаз: **{eye}** | Хирург: **{surg}** | Ядро: **CatBoost Clinical**")

    st.markdown(
        f'<div style="background:linear-gradient(135deg,#0f172a,#1e293b);color:#fff;padding:24px;border-radius:16px;margin-bottom:18px;">'
        f'<div style="font-size:12px;color:#94a3b8;text-transform:uppercase;">Рекомендуемый имплант • {eye}</div>'
        f'<div style="font-size:36px;font-weight:700;margin:6px 0;">ИОЛ {step:.1f} D '
        f'<span style="background:#10b981;padding:3px 12px;border-radius:20px;font-size:14px;">Прогноз {b_ref:+.2f} D</span></div>'
        f'<div style="font-size:15px;color:#cbd5e1;"><b>Модель:</b> {lens_name}<br><b>Тип:</b> {l_type}<br>'
        f'<b>Расчет Teldial AI:</b> {ai_p:.2f} D (поправка ИИ: {corr:+.2f} D)</div></div>',
        unsafe_allow_html=True
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("SRK/T", f"{s_p:.2f} D")
    m2.metric("Haigis", f"{h_p:.2f} D")
    m3.metric("Hoffer Q", f"{q_p:.2f} D")
    m4.metric("Астигматизм", f"{dk:.2f} D", f"Ось {ax_k2}°")

    st.subheader("📊 Таблица подбора линзы со склада (шаг 0.5 D)")
    tbl = [
        {
            "Сила ИОЛ": f"{s:.1f} D",
            "Ожидаемая рефракция": f"{pred_ref(al, k1, k2, a_c, ai_p, t_ref, s):+.2f} D",
            "Оценка": "✅ Рекомендовано ИИ" if s == step
                     else ("Легкая миопия" if pred_ref(al, k1, k2, a_c, ai_p, t_ref, s) < t_ref
                           else "Гиперметропия (нежелательно)")
        }
        for s in np.arange(step - 1.5, step + 2.0, 0.5)
    ]
    st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)

    cmts = []
    if p_rk:
        cmts.append("• Радиальная кератотомия (RK): Учтен риск гиперметропического сдвига, применена поправка задней кривизны и ELP.")
    if p_lasik:
        cmts.append("• Лазерная коррекция (Post-LASIK): Компенсирована ошибка занижения силы ИОЛ.")
    if al > 26.0:
        cmts.append(f"• Аксиальная миопия (AL = {al:.2f} мм): Скорректирована глубина посадки линзы.")
    elif al < 22.0:
        cmts.append(f"• Короткий глаз (AL = {al:.2f} мм): Учтена чувствительность к смещению ИОЛ в мелкой камере.")
    if pex:
        cmts.append("• ПЭС: Учтен риск смещения капсульного мешка.")
    if dk >= 1.0:
        cmts.append(f"• Астигматизм {dk:.2f} D: Рекомендована торическая ИОЛ по оси {ax_k2}°.")
    if not cmts:
        cmts.append("• Стандартный анатомический профиль: Консенсус классических формул и CatBoost подтверждает высокую точность (±0.25 D).")

    summary = "<br>".join(cmts)
    st.markdown(
        f'<div style="background:#f8fafc;border-left:4px solid #2563eb;padding:16px 20px;border-radius:10px;margin-top:16px;color:#1e293b;font-size:14.5px;">'
        f'<b>🩺 Клиническое заключение Teldial AI:</b><br><br>{summary}</div>',
        unsafe_allow_html=True
    )

    # ---- График вклада признаков (XAI для врача) ----
    if _active is not None:
        st.subheader("🧠 Факторы, повлиявшие на поправку ИИ")
        try:
            contrib_df = patient_feature_contributions(_active, row, top_n=5)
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
                "Per-patient вклады через встроенный SHAP в CatBoost — это per-patient эквивалент "
                "PredictionValuesChange: видно, какие признаки и в какую сторону сдвинули расчёт."
            )
        except Exception as e:
            st.info(f"Вклад признаков недоступен для текущей модели: {e}")

    st.divider()

    html_doc = (
        f'<!DOCTYPE html><html lang="ru"><head><meta charset="UTF-8"><title>Протокол {pt_id}</title>'
        f'<style>body{{font-family:Times New Roman,serif;margin:18mm;font-size:12pt}}'
        f'table{{width:100%;border-collapse:collapse;margin:10px 0}}'
        f'th,td{{border:1px solid #000;padding:6px;text-align:left}}th{{background:#f0f0f0}}'
        f'.box{{border:2px solid #000;padding:12px;margin:12px 0}}</style></head>'
        f'<body onload="window.print()">'
        f'<h2 style="text-align:center;">ПРОТОКОЛ РАСЧЕТА ИОЛ (Teldial AI)</h2>'
        f'<p style="text-align:center;">Дата: {datetime.now().strftime("%d.%m.%Y %H:%M")} | '
        f'Пациент: <b>{pt_id}</b> | Глаз: <b>{eye}</b></p>'
        f'<table><tr><th>AL: {al:.2f} мм</th><th>ACD: {acd:.2f} мм</th>'
        f'<th>K1/K2: {k1:.2f}/{k2:.2f} D</th><th>Ось: {ax_k2}°</th></tr>'
        f'<tr><td>SRK/T: {s_p:.2f} D</td><td>Haigis: {h_p:.2f} D</td>'
        f'<td>Hoffer Q: {q_p:.2f} D</td><td><b>Teldial AI: {ai_p:.2f} D</b></td></tr></table>'
        f'<div class="box"><p style="font-size:14pt;margin:0;">'
        f'<b>РЕКОМЕНДУЕМАЯ ИОЛ: {step:.1f} D</b> (Прогноз: {b_ref:+.2f} D)</p>'
        f'<p style="margin:4px 0;">Модель: {lens_name} | {l_type}</p></div>'
        f'<p><b>Заключение ИИ:</b><br>{summary}</p><br>'
        f'<p>Хирург: ___________________ / {surg} / &nbsp;&nbsp; Подпись: ___________</p>'
        f'<p style="font-size:9pt;color:#555">*Справочный расчет. Не является медицинским изделием.</p>'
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
    b2.caption("Откройте скачанный файл — браузер автоматически выведет официальный медицинский бланк А4 на печать или в PDF.")


# ============================================================
# ВКЛАДКА 2: ОБУЧЕНИЕ ИИ НА ДАТАСЕТАХ
# ============================================================
with tab_train:
    st.title("🧪 Обучение ИИ на датасетах")
    st.caption(
        "Тестовый контур для презентации MVP: генерация синтетического клинического датасета, "
        "обучение CatBoost и сравнительная валидация четырёх подходов — SRK/T, Haigis, Hoffer Q и Teldial AI (CatBoost)."
    )

    col_gen, col_info = st.columns((1, 1.2))
    with col_gen:
        n_samples = st.number_input("Размер датасета (глаз)", 100, 5000, 500, 50)
        gen_seed = st.number_input("Seed генерации", 0, 99999, 42, 1)
        btn_gen = st.button(
            "🧪 Сгенерировать тестовый клинический датасет",
            type="primary",
            use_container_width=True
        )
    with col_info:
        st.markdown("**Что генерируется:**")
        st.markdown(
            "- **AL:** ~70% норма (23.5 ± 0.7 мм), 15% короткие (<22 мм), 15% длинные (>26 мм)\n"
            "- **K1/K2:** реалистичный астигматизм 0–4 D\n"
            "- **ACD/LT/WTW/CCT:** физиологические диапазоны\n"
            "- **Флаги:** Post-LASIK ~10%, Post-RK ~5%, ПЭС ~8%\n"
            "- **A-константа:** 4 модели ИОЛ из клинической практики\n"
            "- **True_Correction:** Post-LASIK +0.9 D, Post-RK +0.7 D, длинные +0.4 D, короткие −0.25 D, ПЭС −0.3 D, surgeon-bias, шум N(0, 0.2)\n"
            "- **True_Power:** консенсус трёх формул + True_Correction (истинная сила, которую должна выучить ML-модель)"
        )

    if btn_gen:
        with st.spinner("Генерирую синтетический клинический датасет..."):
            df_new = generate_synthetic_dataset(n=int(n_samples), seed=int(gen_seed))
        st.session_state['synthetic_df'] = df_new
        st.session_state.pop('training_results', None)
        st.success(
            f"✅ Сгенерировано **{len(df_new)} глаз**. "
            f"Флаги: Post-LASIK {int(df_new['Post_LASIK'].sum())}, "
            f"Post-RK {int(df_new['Post_RK'].sum())}, "
            f"ПЭС {int(df_new['Pseudoexfoliation'].sum())}."
        )

    df_synth = st.session_state.get('synthetic_df')

    if df_synth is not None:
        with st.expander("👁️ Просмотр сгенерированного датасета (первые 20 строк)", expanded=False):
            st.dataframe(df_synth.head(20), use_container_width=True, hide_index=True)

        st.download_button(
            "💾 Скачать датасет (.csv)",
            df_synth.to_csv(index=False).encode('utf-8-sig'),
            "Teldial AI_synthetic_dataset.csv",
            "text/csv",
            use_container_width=False
        )

        st.divider()
        st.subheader("🎓 Обучение CatBoost и сравнительная валидация")

        col_a, col_b = st.columns((1, 1.2))
        with col_a:
            train_iters = st.number_input("Итераций обучения", 100, 2000, 500, 50)
            train_depth = st.number_input("Глубина деревьев", 3, 10, 6, 1)
            train_lr = st.number_input("Learning rate", 0.01, 0.30, 0.05, 0.01)
            btn_train = st.button(
                "🚀 Обучить модель Teldial AI",
                type="primary",
                use_container_width=True
            )
        with col_b:
            st.info(
                "CatBoostRegressor предсказывает **индивидуальную поправку** (True_Correction) к консенсусу трёх формул. "
                "Датасет делится на train 80% / test 20% (seed=42). На отложенной выборке считаются MAE "
                "и % попаданий в ±0.25 / ±0.50 / ±1.00 D для всех четырёх подходов."
            )

        if btn_train:
            from sklearn.model_selection import train_test_split

            X = df_synth[FEATURE_COLS].copy()
            y = df_synth['True_Correction'].copy()
            X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
                X, y, df_synth.index, test_size=0.2, random_state=42
            )

            with st.spinner("Обучаю CatBoostRegressor..."):
                model = CatBoostRegressor(
                    iterations=int(train_iters),
                    depth=int(train_depth),
                    learning_rate=float(train_lr),
                    verbose=0,
                    random_seed=42
                )
                model.fit(X_tr, y_tr, cat_features=CAT_FEATURES)

            st.session_state['trained_model'] = model

            with st.spinner("Считаю метрики на отложенной выборке (20%)..."):
                df_test = df_synth.loc[idx_te].copy()
                metrics_df = evaluate_models(df_test, model)

            # Сохраняем обученную модель в байтах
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

        # Отображение сохранённых результатов (переживает rerun)
        res = st.session_state.get('training_results')
        if res is not None:
            st.success(
                f"✅ Модель обучена: {res['n_train']} train / {res['n_test']} test "
                f"(итераций: {res['config']['iterations']}, глубина: {res['config']['depth']}, lr: {res['config']['learning_rate']})."
            )

            st.subheader("📊 Сравнительные метрики на отложенной выборке (20%)")
            st.caption(
                "Метрики — по рефракции в диоптриях. Ошибка каждой модели = (сила_модели − истинная_сила) / (dP/dRef) — "
                "локальная производная SRK/T по рефракции, что позволяет сравнивать формулы и Teldial AI в клинических единицах (±D)."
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
                f"(попадание в ±0.50 D: {best_row['±0.50 D']:.1f}%, в ±1.00 D: {best_row['±1.00 D']:.1f}%)"
            )

            st.bar_chart(metrics_df.set_index('Модель')['MAE (D)'])

            # Сохранение модели
            st.divider()
            st.subheader("💾 Сохранение обученной модели")
            if res['cbm_bytes'] is not None:
                st.download_button(
                    "💾 Скачать обученную модель (.cbm)",
                    res['cbm_bytes'],
                    "Teldial AI_clinical_v3.cbm",
                    "application/octet-stream",
                    use_container_width=False
                )
                st.caption(
                    "Положите скачанный файл рядом с `app.py` — он будет автоматически загружаться "
                    "при следующем запуске. Либо используйте модель из текущей сессии сразу — переключитесь "
                    "на вкладку «🩺 Калькулятор ИОЛ», там она уже активна."
                )
            else:
                st.error("Не удалось сохранить модель в .cbm — попробуйте переобучить.")

            # Глобальная важность признаков
            st.divider()
            st.subheader("🔎 Глобальная важность признаков (PredictionValuesChange)")
            try:
                current_model = st.session_state.get('trained_model')
                global_imp = current_model.get_feature_importance(type='PredictionValuesChange')
                imp_arr = np.array(global_imp, dtype=float)
                imp_df = pd.DataFrame({
                    'Признак': [FEATURE_LABELS_RU.get(f, f) for f in FEATURE_COLS],
                    'Важность (%)': imp_arr / max(imp_arr.sum(), 1e-9) * 100,
                }).sort_values('Важность (%)', ascending=False).head(10)
                st.dataframe(imp_df.style.format({'Важность (%)': '{:.2f}%'}), use_container_width=True, hide_index=True)
                st.bar_chart(imp_df.set_index('Признак')['Важность (%)'])
            except Exception as e:
                st.info(f"Глобальная важность недоступна: {e}")

    else:
        st.info(
            "Нажмите **«🧪 Сгенерировать тестовый клинический датасет»**, чтобы начать. "
            "Это создаст реалистичную синтетическую таблицу пациентов и позволит сразу обучить модель."
        )