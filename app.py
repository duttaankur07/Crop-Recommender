# smart_crop_advisor.py

import streamlit as st
import joblib, pandas as pd, numpy as np, requests, datetime as dt
import matplotlib.pyplot as plt
from geopy.geocoders import Nominatim
from soilgrid_fetcher import resilient_soil_fetcher, normalize_soilgrids

# ──────────────────────────────
# Page Configuration + CSS
# ──────────────────────────────
st.set_page_config(
    page_title="Smart Crop Advisor",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #f5f7fa 0%, #e8eef3 100%); }
.custom-card { background: rgba(255,255,255,0.95); padding: 2rem; border-radius: 20px; box-shadow: 0 8px 32px rgba(0,0,0,0.1); backdrop-filter: blur(10px); margin: 1rem 0; border: 1px solid rgba(255,255,255,0.2); }
.main-header { text-align: center; color: #2c3e50; padding: 2rem 0; }
.main-header h1 { font-size: 3rem; font-weight: 700; margin-bottom: 0.5rem; color: #2c3e50; }
.main-header p { font-size: 1.1rem; color: #5a6c7d; }
.stNumberInput > div > div > input, .stTextInput > div > div > input { border-radius: 12px; border: 2px solid #e0e0e0; padding: 0.75rem; font-size: 1rem; transition: all 0.3s ease; }
.stNumberInput > div > div > input:focus, .stTextInput > div > div > input:focus { border-color: #2c3e50; box-shadow: 0 0 0 3px rgba(44,62,80,.1); }
.stButton > button { width: 100%; background: #2c3e50; color: white; border: none; padding: 0.75rem 2rem; border-radius: 10px; font-size: 1rem; font-weight: 500; transition: all .3s ease; box-shadow: 0 2px 8px rgba(44,62,80,.15); }
.stButton > button:hover { background: #34495e; transform: translateY(-1px); box-shadow: 0 4px 12px rgba(44,62,80,.2); }
.section-header { color: #2c3e50; font-size: 1.5rem; font-weight: 600; margin: 2rem 0 1rem 0; }
#MainMenu {visibility: hidden;} footer {visibility: hidden;}
[data-testid="stSidebar"] { background: white; border-right: 1px solid #e8eef3; }
[data-testid="stSidebar"] .stMarkdown { color: #2c3e50; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────
# Load model & preprocessors (v2 with state feature)
# ──────────────────────────────
@st.cache_resource
def load_models():
    model = joblib.load('xgboost_crop_predictor_v2.joblib')
    scaler = joblib.load('minmax_scaler_v2.joblib')
    label_encoder = joblib.load('label_encoder_v2.joblib')
    state_encoder = joblib.load('state_encoder_v2.joblib')
    return model, scaler, label_encoder, state_encoder

model, scaler, label_encoder, state_encoder = load_models()

# ──────────────────────────────
# Helper: geocode + state
# ──────────────────────────────
def geocode(place):
    geolocator = Nominatim(user_agent="crop_app_locator_all")
    loc = geolocator.geocode(f"{place}, India", addressdetails=True)
    if not loc:
        return None, None, None
    state = None
    if hasattr(loc, "raw") and "address" in loc.raw:
        state = loc.raw["address"].get("state")
    return loc.latitude, loc.longitude, state

# ──────────────────────────────
# Weather (NASA POWER)
# ──────────────────────────────
def get_live_weather(place):
    lat, lon, _ = geocode(place)
    if lat is None:
        return None
    url = f"https://power.larc.nasa.gov/api/temporal/daily/point?parameters=T2M,RH2M,PRECTOTCORR&community=AG&longitude={lon}&latitude={lat}&format=JSON&start=20240101&end=20241231"
    res = requests.get(url).json()
    try:
        temp = np.mean(list(res['properties']['parameter']['T2M'].values()))
        hum  = np.mean(list(res['properties']['parameter']['RH2M'].values()))
        rain = np.mean(list(res['properties']['parameter']['PRECTOTCORR'].values()))
        return round(temp,2), round(hum,2), round(rain,2)
    except:
        return None

# ──────────────────────────────
# Rainfall Risk Index (10-year JJAS)
# ──────────────────────────────
@st.cache_data(show_spinner=False, ttl=60*60)
def compute_rri(place, years=10, season=("06-01","09-30")):
    lat, lon, _ = geocode(place)
    if lat is None: return None
    end_year = dt.date.today().year - 1
    start_year = end_year - years + 1
    totals = []
    for y in range(start_year, end_year+1):
        start = f"{y}{season[0].replace('-','')}"
        end   = f"{y}{season[1].replace('-','')}"
        url = f"https://power.larc.nasa.gov/api/temporal/daily/point?parameters=PRECTOTCORR&community=AG&longitude={lon}&latitude={lat}&format=JSON&start={start}&end={end}"
        try:
            js = requests.get(url, timeout=30).json()
            vals = js['properties']['parameter']['PRECTOTCORR']
            totals.append(sum([float(v) for v in vals.values()]))
        except:
            continue
    if len(totals) < 3: return None
    mu = np.mean(totals); sigma = np.std(totals, ddof=1)
    rri = sigma/mu if mu>0 else 0.0
    level = 'Low' if rri<0.20 else ('Moderate' if rri<0.35 else 'High')

    # chart
    data = pd.DataFrame({'Year': list(range(start_year, end_year+1)), 'Rainfall (mm)': totals})
    fig, ax = plt.subplots(figsize=(10,5))
    ax.bar(data['Year'], data['Rainfall (mm)'], color='#95a5a6', alpha=0.6, width=0.6)
    ax.plot(data['Year'], data['Rainfall (mm)'], color='#2c3e50', marker='o', linewidth=2, markersize=8)
    ax.set_title(f"{place} – Seasonal Rainfall Trend ({start_year}-{end_year})", fontsize=14, fontweight='600', color='#2c3e50')
    ax.set_ylabel('Total Rainfall (mm)'); ax.set_xlabel('Year'); ax.grid(True, alpha=.2, linestyle='--')
    ax.set_facecolor('#fafbfc'); fig.patch.set_facecolor('white'); plt.tight_layout()
    st.pyplot(fig)

    return {'rri': round(rri,2), 'level': level, 'mean': round(mu,1), 'std': round(sigma,1)}

# ──────────────────────────────
# SoilGrids fetcher (uses your resilient client)
# ──────────────────────────────
def get_soil_from_soilgrids(place: str):
    geolocator = Nominatim(user_agent="soil_locator_v2")
    loc = geolocator.geocode(f"{place}, India")
    if not loc:
        return None
    lat, lon = loc.latitude, loc.longitude
    offsets = [0, 0.05, -0.05, 0.1, -0.1]
    for dx in offsets:
        for dy in offsets:
            try:
                data = resilient_soil_fetcher(lat + dx, lon + dy)
                bundle = normalize_soilgrids(data)
                top = bundle.topsoil
                if top:
                    ph = round(float(top.ph_h2o), 2)
                    n = round(float(top.nitrogen_g_per_kg) * 10, 2)
                    p = round(float(top.soc_g_per_kg) * 2, 2)
                    k = round(float(top.clay_g_per_kg) / 10, 2)
                    return {"N": n, "P": p, "K": k, "ph": ph, "lat": lat, "lon": lon}
            except Exception:
                continue
    return None


# ──────────────────────────────
# Profit + mappings
# ──────────────────────────────
# ──────────────────────────────
# Season-aware Profit and Crop Data
# ──────────────────────────────
crop_yield = {
    # CEREALS
    'rice': {'Kharif': 45, 'Rabi': 40, 'Zaid': 42},
    'maize': {'Kharif': 30, 'Rabi': 28, 'Zaid': 27},

    # PULSES (Added missing seasons)
    'chickpea': {'Rabi': 18},
    'kidneybeans': {'Kharif': 15, 'Rabi': 16}, # Added Rabi
    'pigeonpeas': {'Kharif': 20},
    'mothbeans': {'Kharif': 15},
    'mungbean': {'Kharif': 16, 'Zaid': 15}, # Added Zaid
    'blackgram': {'Kharif': 17, 'Rabi': 18}, # Added Rabi
    'lentil': {'Rabi': 20},

    # FRUITS (Seasonal) - "Annual" removed
    'pomegranate': {'Rabi': 50},
    'mango': {'Zaid': 70, 'Kharif': 10}, # Main yield in Zaid, small late-season yield
    'grapes': {'Rabi': 65},
    'watermelon': {'Zaid': 55},
    'muskmelon': {'Zaid': 50},
    'apple': {'Kharif': 40}, # Main harvest starts end of Kharif
    'orange': {'Rabi': 50},

    # FRUITS (Year-round) - "Annual" is correct
    'banana': {'Annual': 60},
    'papaya': {'Annual': 80},
    'coconut': {'Annual': 90},

    # COMMERCIAL CROPS
    'cotton': {'Kharif': 25},
    'jute': {'Kharif': 40},
    'coffee': {'Kharif': 35} # Main harvest in Kharif/Rabi, assign yield to one
}

crop_price = {
    # CEREALS
    'rice': {'Kharif': 2100, 'Rabi': 2000, 'Zaid': 2050},
    'maize': {'Kharif': 1800, 'Rabi': 1750, 'Zaid': 1700},

    # PULSES
    'chickpea': {'Rabi': 5500},
    'kidneybeans': {'Kharif': 6000, 'Rabi': 6200},
    'pigeonpeas': {'Kharif': 6000},
    'mothbeans': {'Kharif': 5500},
    'mungbean': {'Kharif': 5800, 'Zaid': 5900},
    'blackgram': {'Kharif': 5600, 'Rabi': 5700},
    'lentil': {'Rabi': 5800},

    # FRUITS (Seasonal)
    'pomegranate': {'Rabi': 7000}, # Peak harvest is winter
    'mango': {'Zaid': 4500, 'Kharif': 5500}, # Price is lowest in Zaid (peak season)
    'grapes': {'Rabi': 4500}, # Peak harvest is winter
    'watermelon': {'Zaid': 1000},
    'muskmelon': {'Zaid': 900},
    'apple': {'Kharif': 6000, 'Rabi': 6200}, # Harvest starts end of Kharif, sold through Rabi
    'orange': {'Rabi': 4000}, # Peak harvest is winter

    # FRUITS (Year-round)
    'banana': {'Annual': 1200}, # Available year-round
    'papaya': {'Annual': 2500}, # Available year-round
    'coconut': {'Annual': 12000}, # Available year-round

    # COMMERCIAL CROPS
    'cotton': {'Kharif': 7000},
    'jute': {'Kharif': 4500},
    'coffee': {'Kharif': 16000, 'Rabi': 16200} # Harvest spans Oct-Jan
}

input_cost = {
    # CEREALS
    'rice': {'Kharif': 25000, 'Rabi': 24000, 'Zaid': 24500},
    'maize': {'Kharif': 16000, 'Rabi': 15500, 'Zaid': 15000},

    # PULSES (Added missing seasons)
    'chickpea': {'Rabi': 14000},
    'kidneybeans': {'Kharif': 15000, 'Rabi': 15500}, # Added Rabi
    'pigeonpeas': {'Kharif': 15000},
    'mothbeans': {'Kharif': 12000},
    'mungbean': {'Kharif': 13000, 'Zaid': 12500}, # Added Zaid
    'blackgram': {'Kharif': 13000, 'Rabi': 13200}, # Added Rabi
    'lentil': {'Rabi': 13500},

    # FRUITS (Seasonal) - These are ANNUAL costs for orchards
    'pomegranate': {'Annual': 35000},
    'mango': {'Annual': 30000},
    'grapes': {'Annual': 45000},
    'watermelon': {'Zaid': 25000}, # This is seasonal, not an orchard
    'muskmelon': {'Zaid': 22000}, # This is seasonal, not an orchard
    'apple': {'Annual': 40000},
    'orange': {'Annual': 28000},

    # FRUITS (Year-round) - "Annual" is correct
    'banana': {'Annual': 40000},
    'papaya': {'Annual': 20000},
    'coconut': {'Annual': 50000},

    # COMMERCIAL CROPS
    'cotton': {'Kharif': 26000},
    'jute': {'Kharif': 23000},
    'coffee': {'Annual': 45000} # Perennial, so cost is annual
}

def compute_profit(crop, season="Rabi"):
    """Return season-adjusted profit for the given crop."""
    s = season if season in crop_yield.get(crop, {}) else "Annual"
    y = crop_yield.get(crop, {}).get(s, 0)
    p = crop_price.get(crop, {}).get(s, 0)
    c = input_cost.get(crop, {}).get(s, 0)
    return (y * p) - c


crop_seasons = {
    # CEREALS
    'rice': ['Kharif', 'Rabi', 'Zaid'],  # FIX: Rice is grown in all 3 seasons (Aman, Boro, etc.)
    'maize': ['Kharif', 'Rabi', 'Zaid'], # CORRECT: Grown year-round.

    # PULSES
    'chickpea': ['Rabi'],                # CORRECT: Staple Rabi crop.
    'kidneybeans': ['Kharif', 'Rabi'],   # FIX: Grown in Kharif (plains) and Rabi (plateau).
    'pigeonpeas': ['Kharif'],            # CORRECT: Classic long-duration Kharif.
    'mothbeans': ['Kharif'],             # CORRECT: Kharif crop.
    'mungbean': ['Kharif', 'Zaid'],      # FIX: Famously grown in Zaid (summer) and Kharif.
    'blackgram': ['Kharif', 'Rabi'],     # FIX: Grown in Kharif (north) and Rabi (south).
    'lentil': ['Rabi'],                  # CORRECT: Staple Rabi crop.

    # FRUITS (Seasonal)
    'pomegranate': ['Rabi'],             # FIX: Main harvest is winter (Rabi).
    'mango': ['Zaid'],                   # FIX: Main harvest is summer (Zaid).
    'grapes': ['Rabi'],                  # FIX: Main harvest is Jan-Mar (Rabi).
    'watermelon': ['Zaid'],              # FIX: 'Summer' is redundant, Zaid is correct.
    'muskmelon': ['Zaid'],               # FIX: 'Summer' is redundant, Zaid is correct.
    'apple': ['Kharif'],                 # FIX: Harvest is Aug-Oct (end of Kharif).
    'orange': ['Rabi'],                  # FIX: Main harvest is winter (Rabi).

    # FRUITS (Perennial/Year-Round Harvest)
    'banana': ['Annual'],                # CORRECT: Harvested year-round.
    'papaya': ['Annual'],                # CORRECT: Harvested year-round.
    'coconut': ['Annual'],               # CORRECT: Harvested year-round.

    # COMMERCIAL CROPS
    'cotton': ['Kharif'],                # CORRECT: Main season.
    'jute': ['Kharif'],                  # CORRECT: Main season.
    'coffee': ['Kharif', 'Rabi']         # FIX: Harvest spans Oct-Jan (Kharif/Rabi).
}
perennials = ['banana','mango','grapes','papaya','pomegranate','coconut','orange','apple','coffee']


# A more comprehensive state map (from your crop list)
state_crop_map = {
    'West Bengal': ['rice', 'jute', 'banana', 'mango', 'maize', 'lentil'],
    'Punjab': ['rice', 'maize', 'cotton'], # Removed wheat as it's not in your list
    'Maharashtra': ['cotton', 'banana', 'maize', 'grapes', 'pigeonpeas', 'pomegranate', 'orange'],
    'Kerala': ['coconut', 'banana', 'coffee', 'rice'],
    'Tamil Nadu': ['rice', 'banana', 'coconut', 'maize', 'mungbean'],
    'Karnataka': ['maize', 'coffee', 'cotton', 'grapes', 'rice', 'mango', 'pomegranate'],
    'Uttar Pradesh': ['rice', 'maize', 'lentil', 'chickpea', 'mango', 'mungbean'],
    'Bihar': ['rice', 'maize', 'chickpea', 'lentil', 'mango'],
    'Gujarat': ['cotton', 'maize', 'pigeonpeas', 'banana', 'mango', 'chickpea'],
    'Andhra Pradesh': ['rice', 'banana', 'mango', 'maize', 'cotton', 'blackgram', 'mungbean'],
    'Telangana': ['cotton', 'maize', 'rice', 'pigeonpeas', 'mango'],
    'Odisha': ['rice', 'maize', 'pigeonpeas', 'jute', 'mungbean', 'blackgram'],
    'Chhattisgarh': ['rice', 'maize', 'lentil', 'chickpea'],
    'Assam': ['rice', 'jute', 'banana'],
    'Himachal Pradesh': ['apple', 'maize'], # Removed wheat
    'Jammu and Kashmir': ['apple', 'maize', 'mango'] # Removed wheat
}

# ──────────────────────────────
# Header
# ──────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🌾 Smart Crop Advisor</h1>
    <p>AI-Powered Crop Recommendations with Live Soil, Profit, Season, State & Risk Awareness</p>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────
# Layout
# ──────────────────────────────
col1, col2 = st.columns([1,1])

with col2:
    st.markdown('<p class="section-header">📍 Location & Settings</p>', unsafe_allow_html=True)
    place = st.text_input('🗺️ Enter Location', placeholder='e.g., Kharagpur, Mumbai, Delhi')
    conservative = st.checkbox('🌦️ Conservative Mode (Penalize High Risk)', value=True)

with col1:
    st.markdown('<p class="section-header">📊 Soil Parameters</p>', unsafe_allow_html=True)

    # --- Session defaults ---
    defaults = {"N": 90.0, "P": 42.0, "K": 43.0, "ph": 6.5}
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if "soil_fetched" not in st.session_state:
        st.session_state["soil_fetched"] = False
    if "soil_error" not in st.session_state:
        st.session_state["soil_error"] = None

    # --- Input Mode ---
    input_mode = st.radio(
        "Choose input method:",
        ("🧮 Manual Input", "🌍 Fetch Soil pH via SoilGrids (by location)")
    )

    # --- Reset Button (appears early, triggers safe rerun) ---
    reset_clicked = st.button("🔄 Reset Soil Data", use_container_width=True)
    if reset_clicked:
        # Update session defaults and rerun immediately before widgets render
        for k, v in defaults.items():
            st.session_state[k] = v
        st.session_state["soil_fetched"] = False
        st.session_state["soil_error"] = None
        if hasattr(st, "rerun"):
            st.rerun()
        else:
            st.experimental_rerun()

    # --- Fetch from SoilGrids (only if not already fetched) ---
    if input_mode == "🌍 Fetch Soil pH via SoilGrids (by location)" and not st.session_state["soil_fetched"]:
        if not place or not place.strip():
            st.warning("⚠️ Enter location first.")
        else:
            with st.spinner("🌱 Fetching soil data..."):
                soil_info = get_soil_from_soilgrids(place)
                if soil_info:
                    for k in ["N", "P", "K", "ph"]:
                        st.session_state[k] = soil_info[k]
                    st.session_state["soil_fetched"] = True
                    st.session_state["soil_error"] = None
                    st.success(
                        f"✅ SoilGrids: N={soil_info['N']} | P={soil_info['P']} | K={soil_info['K']} | pH={soil_info['ph']}"
                    )
                    if hasattr(st, "rerun"):
                        st.rerun()
                    else:
                        st.experimental_rerun()
                else:
                    st.session_state["soil_error"] = "❌ SoilGrids fetch failed: no soil data found in neighborhood"

    # --- Show previous error if exists ---
    if st.session_state["soil_error"]:
        st.error(st.session_state["soil_error"])

    # --- Stable number inputs (typed floats) ---
    N = st.number_input('🧪 Nitrogen (N)', 0.0, 200.0, float(st.session_state["N"]), key="N")
    P = st.number_input('🧫 Phosphorus (P)', 0.0, 200.0, float(st.session_state["P"]), key="P")
    K = st.number_input('⚗️ Potassium (K)', 0.0, 200.0, float(st.session_state["K"]), key="K")
    ph = st.number_input('🌡️ Soil pH', 0.0, 14.0, float(st.session_state["ph"]), key="ph")




# ──────────────────────────────
# Current Season + Calendar
# ──────────────────────────────
m = dt.datetime.now().month
if m in [6,7,8,9,10]: current_season='Kharif'
elif m in [11,12,1,2]: current_season='Rabi'
else: current_season='Zaid'

st.markdown(f"""
<div class="custom-card" style="text-align:center; background:#f9fdfb; border-left:5px solid #27ae60;">
    <h4>🌤 Current Cropping Season: <b style="color:#27ae60;">{current_season.upper()}</b></h4>
</div>
""", unsafe_allow_html=True)

st.markdown('<p class="section-header">📅 Seasonal Crop Calendar (India)</p>', unsafe_allow_html=True)
calendar_data = {
    'Kharif (Jun–Oct)': ['rice','maize','pigeonpeas','mungbean','blackgram','cotton','jute'],
    'Rabi (Nov–Feb)': ['wheat','chickpea','lentil','maize'],
    'Zaid / Summer (Mar–May)': ['muskmelon','watermelon','pumpkin','maize'],
    'Annual / Perennial': ['banana','mango','grapes','papaya','pomegranate','coconut','orange','apple','coffee']
}

def highlight_season(val):
    if current_season.lower() in val.lower():
        return 'background-color:#27ae60; color:white;'
    return ''

calendar_df = pd.DataFrame([(c, s) for s, lst in calendar_data.items() for c in lst], columns=['Crop','Season'])
styled_calendar = calendar_df.style.applymap(highlight_season, subset=['Season'])
st.dataframe(styled_calendar, use_container_width=True)

# ──────────────────────────────
# Actions
# ──────────────────────────────
st.markdown('<p class="section-header">🚀 Actions</p>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
weather_btn = c1.button('🌤️ Get Weather & Risk', use_container_width=True)
predict_btn = c2.button('🎯 Predict Crops', use_container_width=True)

# ──────────────────────────────
# Weather + Risk
# ──────────────────────────────
if weather_btn and place:
    weather = get_live_weather(place)
    risk_info = compute_rri(place, years=10)
    if weather:
        temp, hum, rain = weather
        cA, cB, cC = st.columns(3)
        cA.metric("Temperature (°C)", temp)
        cB.metric("Humidity (%)", hum)
        cC.metric("Rainfall (mm)", rain)
    if risk_info:
        st.write(f"**Rainfall Risk Index:** {risk_info['rri']} ({risk_info['level']})  |  Mean: {risk_info['mean']} mm, Std: {risk_info['std']} mm")

# ──────────────────────────────
# Prediction
# ──────────────────────────────
if predict_btn and place:
    weather = get_live_weather(place)
    risk_info = compute_rri(place, years=10)
    lat, lon, state_name = geocode(place)
    temp, hum, rain = weather if weather else (25, 70, 100)
    state_name = state_name or "Unknown"

    # state encoding for model
    try:
        state_encoded = state_encoder.transform([state_name])[0]
    except Exception:
        state_encoded = 0

    # feature row
    df_in = pd.DataFrame([[
        st.session_state.N, st.session_state.P, st.session_state.K,
        temp, hum, st.session_state.ph, rain, state_encoded]],
        columns=['N','P','K','temperature','humidity','ph','rainfall','state_encoded']
    )
    scaled = scaler.transform(df_in)
    probs = model.predict_proba(scaled)

    # full ranked list
    top_idx = np.argsort(probs[0])[::-1]
    results = []
    rri = risk_info['rri'] if risk_info else np.nan
    level = risk_info['level'] if risk_info else 'Unknown'
    for i in top_idx:
        crop = label_encoder.classes_[i]
        suitability = round(probs[0][i]*100, 2)
        profit = compute_profit(crop, current_season)

        results.append((crop, suitability, profit, rri, level))
    results_df = pd.DataFrame(results, columns=['Crop','Suitability (%)','Estimated Profit (₹/ha)','Rainfall Risk Index','Risk Level'])

    # 1) Seasonal filter
    seasonal_ok_mask = results_df['Crop'].apply(lambda c: (current_season in crop_seasons.get(c, [])) or ('Annual' in crop_seasons.get(c, [])))
    results_df = results_df[seasonal_ok_mask]

    # 2) State filter
    allowed = state_crop_map.get(state_name, [])
    st.markdown(f"""
    <div style="background:#ecf5ff; border-left:5px solid #3498db; padding:1rem; border-radius:10px; margin-top:1rem;">
        <b>📍 Detected State:</b> <span style="color:#2980b9;">{state_name}</span>
    </div>
    """, unsafe_allow_html=True)
    if allowed:
        st.caption(f"🌾 Major crops in {state_name}: {', '.join(allowed)}")
        # keep state crops + perennials with >1% suitability
        results_df = results_df[
            (results_df['Crop'].isin(allowed)) |
            ((results_df['Crop'].isin(perennials)) & (results_df['Suitability (%)'] > 1.0))
        ]

    # ──────────────────────────────
    # 3) Relaxed Filtering + Weighted Scoring (always 3 crops)
    # ──────────────────────────────

    # Keep state crops and relevant perennials; don't drop low probabilities too early
    allowed = state_crop_map.get(state_name, [])
    fallback = results_df.copy()

    # Mark matches (for scoring)
    fallback['State_match'] = fallback['Crop'].apply(lambda c: 1.0 if c in allowed else 0.0)
    fallback['Season_match'] = fallback['Crop'].apply(
        lambda c: 1.0 if (current_season in crop_seasons.get(c, [])) or ('Annual' in crop_seasons.get(c, [])) else 0.0
    )

    # Normalize key numeric scores
    s_max = max(fallback['Suitability (%)'].max(), 1e-6)
    p_max = max(fallback['Estimated Profit (₹/ha)'].max(), 1e-6)
    fallback['Suitability_norm'] = fallback['Suitability (%)'] / s_max
    fallback['Profit_norm']      = fallback['Estimated Profit (₹/ha)'] / p_max

    # Adjusted static weights (state + season dominate)
    w_state, w_season, w_pred, w_profit = 0.40, 0.30, 0.15, 0.15

    # Weighted composite score
    fallback['Weighted Score'] = (
        w_state  * fallback['State_match'] +
        w_season * fallback['Season_match'] +
        w_pred   * fallback['Suitability_norm'] +
        w_profit * fallback['Profit_norm']
    )

    # Mild rainfall risk penalty (only if available)
    if conservative and 'Rainfall Risk Index' in fallback.columns:
        fallback['Weighted Score'] -= (fallback['Rainfall Risk Index'] * 0.03)

    # Sort by score
    fallback = fallback.sort_values(by='Weighted Score', ascending=False).reset_index(drop=True)

    # Always ensure at least 3 outputs (even if same suitability)
    fallback = fallback.head(3)

    # ──────────────────────────────
    # Display Results
    # ──────────────────────────────
    st.markdown('<p class="section-header">🌿 Top Crop Recommendations</p>', unsafe_allow_html=True)
    styled_df = fallback[['Crop','Suitability (%)','Estimated Profit (₹/ha)',
                           'Rainfall Risk Index','Risk Level','Weighted Score']].style\
        .background_gradient(cmap='RdYlGn', subset=['Weighted Score'])\
        .format({'Suitability (%)':'{:.2f}%',
                 'Estimated Profit (₹/ha)':'₹{:,.0f}',
                 'Rainfall Risk Index':'{:.2f}',
                 'Weighted Score':'{:.2f}'})
    st.dataframe(styled_df, use_container_width=True)

    # Highlight top recommendation card
    if not fallback.empty:
        best = fallback.iloc[0]
        st.markdown(f"""
        <div style="background: white; padding: 2rem; border-radius: 12px; color: #2c3e50; text-align: center; 
                    box-shadow: 0 2px 12px rgba(0,0,0,.08); margin: 2rem 0; border-left: 4px solid #27ae60;">
            <div style="font-size:1rem; color:#27ae60; margin-bottom:.5rem; font-weight:600;">✅ RECOMMENDED CROP</div>
            <div style="font-size:2.2rem; font-weight:700; text-transform:capitalize; color:#2c3e50;">{best['Crop']}</div>
            <div style="font-size:1rem; margin-top:1rem; color:#5a6c7d;">
                🌾 State match: {best['State_match']:.0f} | 🌤 Season match: {best['Season_match']:.0f}<br>
                📊 Suitability: {best['Suitability (%)']:.2f}% | 💰 Profit: ₹{best['Estimated Profit (₹/ha)']:,.0f}/ha
            </div>
        </div>
        """, unsafe_allow_html=True)
        if conservative and (best.get('Risk Level','') == 'High'):
            st.warning('⚠️ Climate Advisory: Rainfall variability is high. Consider drought-tolerant varieties or irrigation.')
