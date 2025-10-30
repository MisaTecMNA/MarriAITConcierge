import streamlit as st, pandas as pd, numpy as np, joblib, datetime, os
from openai import OpenAI

# Cargar modelos
reg = joblib.load("modelo_eta.joblib")
clf = joblib.load("modelo_puntualidad.joblib")

st.set_page_config(page_title="MarriAIt Concierge MVP", page_icon="🛎️")
st.title("MarriAIt Concierge – Check-in predictivo con llave anticipada")

# --- Formulario ---
with st.form("reserva"):
    pais = st.selectbox("País", ["China","Australia","Indonesia","India","Malaysia","Singapore"])
    fecha = st.date_input("Fecha de check-in")
    hora_vuelo = st.number_input("Hora de vuelo (0-23)", 0, 23, 12)
    dia_semana = st.number_input("Día de semana (0=Lun ... 6=Dom)", 0, 6, 3)
    clima = st.selectbox("Clima", ["0 - bueno","1 - malo"])
    trafico = st.selectbox("Tráfico", ["0 - bueno","1 - malo"])
    festival = st.selectbox("Festival", ["0 - no","1 - sí"])
    llegadas_previas = st.selectbox("Llegadas previas (buen historial)", ["0 - no","1 - sí"])
    uso_app = st.selectbox("Uso de app", ["0 - no","1 - sí"])
    submitted = st.form_submit_button("Predecir")

if submitted:
    # Preparar features igual que en entrenamiento
    day_of_year = pd.to_datetime(pd.Series([fecha])).dt.dayofyear.iloc[0]
    row = pd.DataFrame([{
        "pais": pais,
        "hora_vuelo": int(hora_vuelo),
        "dia_semana": int(dia_semana),
        "clima": int(clima[0]),
        "trafico": int(trafico[0]),
        "festival": int(festival[0]),
        "llegadas_previas": int(llegadas_previas[0]),
        "uso_app": int(uso_app[0]),
        "day_of_year": int(day_of_year)
    }])

    # Predicciones
    eta = float(reg.predict(row)[0])
    on_time_prob = float(clf.predict_proba(row)[0,1])
    on_time = on_time_prob >= 0.5

    # Asignar id_cliente (simple)
    id_cliente = np.random.randint(10_000, 99_999)

    st.success(f"🆔 ID cliente asignado: **{id_cliente}**")
    st.write(f"⏱️ ETA (hora_llegada): **{eta:.2f}h**")
    st.write(f"✅ Llega a tiempo: **{'Sí' if on_time else 'No'}** (prob={on_time_prob:.2f})")

    # Mensaje tipo concierge
    if on_time:
        st.info("Tu llave digital se activará automáticamente al llegar. ¿Deseas reservar gimnasio o late checkout?")
    else:
        st.warning("Detectamos posible retraso. Podemos ajustar tu hora de check-in y mantener tu habitación disponible.")

st.divider()
st.header("Chat Concierge (demo)")

# --- Chat con OpenAI (opcional) ---
# exporta tu clave como variable de entorno:  export OPENAI_API_KEY=...
api_key = os.getenv("OPENAI_API_KEY", "")
if not api_key:
    st.caption("⚠️ Configura OPENAI_API_KEY para habilitar el chat.")
else:
    client = OpenAI(api_key=api_key)
    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role":"system",
            "content":(
                "Eres MarriAIt, concierge de Marriott. Ayuda en check-in predictivo, "
                "llave digital y recomendaciones. Sé breve, amable, y proactivo."
            )
        }]
    for m in st.session_state.messages[1:]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    prompt = st.chat_input("Escribe tu pregunta…")
    if prompt:
        st.session_state.messages.append({"role":"user","content":prompt})
        with st.chat_message("user"): st.markdown(prompt)

        resp = client.chat.completions.create(
            model="gpt-4o-mini",  # o el modelo permitido en tu curso
            messages=st.session_state.messages,
            temperature=0.3,
        )
        answer = resp.choices[0].message.content
        st.session_state.messages.append({"role":"assistant","content":answer})
        with st.chat_message("assistant"): st.markdown(answer)
