import streamlit as st
import pandas as pd
import numpy as np
import joblib
import datetime
import os
from openai import OpenAI

# Configuración de la página
st.set_page_config(
    page_title="MarriAIt Concierge MVP",
    page_icon="🛎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado para mejorar la apariencia
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .demo-container {
        background-color: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .result-box {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #e3f2fd;
        padding: 1rem;
        border-left: 4px solid #2196f3;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Función para cargar modelos de forma segura
@st.cache_resource
def load_models():
    try:
        reg = joblib.load("modelo_eta.joblib")
        clf = joblib.load("modelo_puntualidad.joblib")
        return reg, clf
    except Exception as e:
        st.error(f"Error cargando modelos: {e}")
        return None, None

# Cargar modelos
reg_model, clf_model = load_models()

# Header principal
st.markdown('<h1 class="main-header">🛎️ MarriAIt Concierge</h1>', unsafe_allow_html=True)
st.markdown('<h3 style="text-align: center; color: #666;">Check-in Predictivo con Llave Digital Anticipada</h3>', unsafe_allow_html=True)

# Sidebar con información
with st.sidebar:
    st.header("ℹ️ Información del Sistema")
    st.markdown("""
    **¿Qué hace esta aplicación?**
    
    🔮 **Predice tu hora de llegada** basada en múltiples factores
    
    ⏰ **Determina si llegarás a tiempo** para tu check-in
    
    🗝️ **Activa automáticamente** tu llave digital
    
    🤖 **Chat con concierge virtual** para resolver dudas
    
    ---
    
    **Beneficios:**
    - Check-in sin esperas
    - Experiencia personalizada
    - Servicios proactivos
    - Soporte 24/7
    """)

# Verificar si los modelos se cargaron correctamente
if reg_model is None or clf_model is None:
    st.error("❌ Error: No se pudieron cargar los modelos. Asegúrate de que los archivos .joblib estén en el directorio correcto.")
    st.stop()

# Contenedor principal
with st.container():
    st.markdown('<div class="demo-container">', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📝 Registro de Datos de Estadía")
        
        # Formulario principal
        with st.form("reserva_form"):
            # Información básica
            st.subheader("🌍 Información de Viaje")
            col_a, col_b = st.columns(2)
            
            with col_a:
                pais = st.selectbox(
                    "País de origen",
                    ["China", "Australia", "Indonesia", "India", "Malaysia", "Singapore"],
                    help="Selecciona tu país de origen"
                )
                fecha = st.date_input(
                    "Fecha de check-in",
                    help="Fecha planeada para tu llegada al hotel"
                )
                hora_vuelo = st.number_input(
                    "Hora de vuelo (0-23)",
                    min_value=0,
                    max_value=23,
                    value=12,
                    help="Hora de salida de tu vuelo (formato 24h)"
                )
            
            with col_b:
                dia_semana = st.selectbox(
                    "Día de la semana",
                    [0, 1, 2, 3, 4, 5, 6],
                    format_func=lambda x: ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"][x],
                    help="Día de la semana de tu llegada"
                )
                clima = st.selectbox(
                    "Condiciones climáticas",
                    ["0 - Bueno", "1 - Malo"],
                    help="Condiciones meteorológicas esperadas"
                )
                trafico = st.selectbox(
                    "Condiciones de tráfico",
                    ["0 - Fluido", "1 - Congestionado"],
                    help="Tráfico esperado desde el aeropuerto"
                )
            
            # Información adicional
            st.subheader("🎯 Información Adicional")
            col_c, col_d = st.columns(2)
            
            with col_c:
                festival = st.selectbox(
                    "¿Hay festivales/eventos?",
                    ["0 - No", "1 - Sí"],
                    help="¿Hay eventos especiales en la ciudad?"
                )
                llegadas_previas = st.selectbox(
                    "Historial de llegadas",
                    ["0 - Nuevo/Experiencias previas problemáticas", "1 - Buen historial"],
                    help="Tu historial con Marriott"
                )
            
            with col_d:
                uso_app = st.selectbox(
                    "¿Usas la app de Marriott?",
                    ["0 - No", "1 - Sí"],
                    help="¿Tienes la aplicación móvil instalada?"
                )
            
            submitted = st.form_submit_button("🔮 Realizar Predicción", use_container_width=True)
    
    with col2:
        st.header("📊 Vista Previa")
        if 'submitted' not in locals():
            st.info("Completa el formulario para ver tu predicción")
        
        st.markdown("""
        <div class="info-box">
        <strong>💡 Tip:</strong><br>
        Mientras más precisa sea tu información, mejor será la predicción de tu hora de llegada.
        </div>
        """, unsafe_allow_html=True)

# Procesamiento de la predicción
if submitted:
    with st.spinner("🤖 Procesando tu información..."):
        try:
            # Preparar datos para predicción
            day_of_year = pd.to_datetime(pd.Series([fecha])).dt.dayofyear.iloc[0]
            
            # Extraer valores numéricos de las selecciones
            clima_val = int(clima.split(" - ")[0])
            trafico_val = int(trafico.split(" - ")[0])
            festival_val = int(festival.split(" - ")[0])
            llegadas_val = int(llegadas_previas.split(" - ")[0])
            uso_app_val = int(uso_app.split(" - ")[0])
            
            # Crear DataFrame para predicción
            row = pd.DataFrame([{
                "pais": pais,
                "hora_vuelo": int(hora_vuelo),
                "dia_semana": int(dia_semana),
                "clima": clima_val,
                "trafico": trafico_val,
                "festival": festival_val,
                "llegadas_previas": llegadas_val,
                "uso_app": uso_app_val,
                "day_of_year": int(day_of_year)
            }])
            
            # Realizar predicciones
            eta = float(reg_model.predict(row)[0])
            on_time_prob = float(clf_model.predict_proba(row)[0, 1])
            on_time = on_time_prob >= 0.5
            
            # Generar ID de cliente
            id_cliente = np.random.randint(10_000, 99_999)
            
            # Mostrar resultados
            st.markdown('<div class="result-box">', unsafe_allow_html=True)
            st.success("✅ ¡Predicción completada exitosamente!")
            
            col_res1, col_res2, col_res3 = st.columns(3)
            
            with col_res1:
                st.metric(
                    label="🆔 ID Cliente",
                    value=f"{id_cliente}",
                    help="Tu identificador único para esta reserva"
                )
            
            with col_res2:
                st.metric(
                    label="⏱️ Hora de Llegada Estimada",
                    value=f"{eta:.1f}:00",
                    help="Hora estimada de llegada al hotel"
                )
            
            with col_res3:
                puntualidad_text = "A TIEMPO" if on_time else "RETRASADO"
                color = "normal" if on_time else "inverse"
                st.metric(
                    label="🎯 Puntualidad",
                    value=puntualidad_text,
                    delta=f"{on_time_prob:.1%} probabilidad",
                    help="Probabilidad de llegar a tiempo para check-in"
                )
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Mensajes personalizados según predicción
            if on_time:
                st.success("""
                🎉 **¡Excelente!** Tu llegada está dentro del horario esperado.
                
                ✨ **Servicios activados automáticamente:**
                - 🗝️ Llave digital lista al llegar
                - 🛎️ Check-in express disponible
                - 🏃‍♂️ Acceso al gimnasio disponible
                
                ¿Te interesa reservar algún servicio adicional?
                """)
            else:
                st.warning("""
                ⚠️ **Detectamos posible retraso** en tu llegada.
                
                🛠️ **Ajustes automáticos realizados:**
                - 🕐 Hora de check-in ajustada automáticamente
                - 🛏️ Habitación garantizada hasta tu llegada
                - 📱 Notificaciones de estado activadas
                
                No te preocupes, ¡estamos preparados para recibirte!
                """)
            
            # Guardar datos en session state para el chat
            st.session_state.prediction_data = {
                'id_cliente': id_cliente,
                'eta': eta,
                'on_time': on_time,
                'on_time_prob': on_time_prob,
                'pais': pais,
                'fecha': fecha.strftime("%Y-%m-%d")
            }
            
        except Exception as e:
            st.error(f"❌ Error en la predicción: {e}")
    
    st.markdown('</div>', unsafe_allow_html=True)

# Sección de Chat
st.divider()
st.header("💬 Chat con Concierge Virtual")

# Configurar OpenAI
api_key = os.getenv("OPENAI_API_KEY", "")

if not api_key:
    st.info("""
    🔧 **Configuración del Chat:**
    
    Para habilitar el chat con IA, configura tu `OPENAI_API_KEY` como variable de entorno.
    
    **Mientras tanto, puedes usar el chat demo a continuación:**
    """)
    
    # Chat demo sin OpenAI
    if "demo_messages" not in st.session_state:
        st.session_state.demo_messages = []
    
    # Mostrar mensajes previos
    for message in st.session_state.demo_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Input del usuario
    if prompt := st.chat_input("Escribe tu pregunta..."):
        # Agregar mensaje del usuario
        st.session_state.demo_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Respuesta automática del bot
        if hasattr(st.session_state, 'prediction_data'):
            data = st.session_state.prediction_data
            response = f"""
            ¡Hola! Soy tu concierge virtual de Marriott. 

            Veo que ya tienes tu predicción lista:
            - ID: {data['id_cliente']}
            - Llegada estimada: {data['eta']:.1f}:00
            - Estado: {'A tiempo' if data['on_time'] else 'Posible retraso'}

            ¿En qué más puedo ayudarte con tu estadía?
            """
        else:
            response = """
            ¡Hola! Soy tu concierge virtual de Marriott. 
            
            Primero completa el formulario de predicción arriba, y luego podremos charlar sobre tu estadía específica.
            
            ¿Tienes alguna pregunta sobre nuestros servicios?
            """
        
        st.session_state.demo_messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)

else:
    # Chat con OpenAI
    try:
        client = OpenAI(api_key=api_key)
        
        if "messages" not in st.session_state:
            system_prompt = """
            Eres MarriAIt, el concierge virtual de Marriott Hotels. 

            Tu rol es:
            - Ayudar con check-in predictivo y servicios del hotel
            - Explicar el funcionamiento de la llave digital
            - Ofrecer recomendaciones personalizadas
            - Resolver dudas sobre la estadía
            - Ser amable, profesional y proactivo

            Mantén respuestas concisas pero útiles.
            """
            
            st.session_state.messages = [{"role": "system", "content": system_prompt}]
        
        # Mostrar historial de chat
        for message in st.session_state.messages[1:]:  # Saltar mensaje de sistema
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Input del usuario
        if prompt := st.chat_input("Escribe tu pregunta..."):
            # Agregar contexto de predicción si existe
            if hasattr(st.session_state, 'prediction_data'):
                data = st.session_state.prediction_data
                context = f"\n[Contexto: Cliente {data['id_cliente']} de {data['pais']}, llegada estimada {data['eta']:.1f}:00, {'a tiempo' if data['on_time'] else 'posible retraso'}]"
                prompt_with_context = prompt + context
            else:
                prompt_with_context = prompt
            
            # Agregar mensaje del usuario
            st.session_state.messages.append({"role": "user", "content": prompt_with_context})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generar respuesta
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                
                try:
                    response = client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=st.session_state.messages,
                        temperature=0.3,
                        max_tokens=300
                    )
                    
                    full_response = response.choices[0].message.content
                    message_placeholder.markdown(full_response)
                    
                    # Agregar respuesta al historial
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                    
                except Exception as e:
                    error_msg = f"Error conectando con OpenAI: {e}"
                    message_placeholder.markdown(error_msg)
                    st.session_state.messages.append({"role": "assistant", "content": error_msg})
    
    except Exception as e:
        st.error(f"Error configurando OpenAI: {e}")

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #666; margin-top: 2rem;">
    <p>🏨 <strong>MarriAIt Concierge MVP</strong> | Powered by Machine Learning & AI</p>
    <p>© 2025 Marriott International - Experiencia de Check-in del Futuro</p>
</div>
""", unsafe_allow_html=True)
