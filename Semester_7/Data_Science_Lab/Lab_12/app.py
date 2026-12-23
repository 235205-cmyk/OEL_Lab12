from pathlib import Path
import runpy
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
st.set_page_config(page_title="VELOCITY AI: Bicycle Demand Forecasting", page_icon="🚲", layout="wide")


def html(code):
    st.markdown(code, unsafe_allow_html=True)


@st.cache_resource
def load_models():
    path = ROOT / "model" / "models.joblib"
    if not path.exists():  # hosted copy: build the models once
        runpy.run_path(str(ROOT / "train_model.py"))
    return joblib.load(path)


def gauge(value):
    """Half-circle gauge from 0 to 250 rentals."""
    offset = 283 - min(value, 250) / 250 * 283
    return (f'<svg viewBox="0 0 220 125" style="width:100%;max-width:260px;display:block;margin:10px auto 0">'
            '<defs><linearGradient id="g"><stop offset="0" stop-color="#2979FF"/><stop offset=".6" stop-color="#00E5FF"/>'
            '<stop offset="1" stop-color="#F59E0B"/></linearGradient></defs>'
            '<path d="M20 110A90 90 0 0 1 200 110" fill="none" stroke="#3B494C77" stroke-width="14" stroke-linecap="round"/>'
            f'<path d="M20 110A90 90 0 0 1 200 110" fill="none" stroke="url(#g)" stroke-width="14" '
            f'stroke-dasharray="283" stroke-dashoffset="{offset:.0f}"/></svg>')


def chart(series, hour, cutoff):
    """24-hour curve made from real Linear Regression outputs."""
    top = max(max(series), cutoff) * 1.15
    x = lambda h: 56 + h * 38
    y = lambda v: 260 - v / top * 220
    line = " ".join(f"{x(h):.0f},{y(v):.0f}" for h, v in enumerate(series))
    labels = "".join(f'<text x="{x(h)}" y="284">{h:02d}:00</text>' for h in range(0, 24, 3))
    return ('<div class="card"><svg viewBox="0 0 960 300" style="width:100%" fill="#BAC9CC" font-size="12" text-anchor="middle">'
            f'<polygon points="56,260 {line} {x(23)},260" fill="#00E5FF22"/>'
            f'<polyline points="{line}" fill="none" stroke="#00E5FF" stroke-width="3"/>'
            f'<line x1="56" y1="{y(cutoff):.0f}" x2="930" y2="{y(cutoff):.0f}" stroke="#F59E0B" stroke-width="2" stroke-dasharray="6 6"/>'
            f'<text x="34" y="{y(cutoff) + 4:.0f}" fill="#F59E0B">{cutoff}</text><text x="34" y="264">0</text>'
            f'<circle cx="{x(hour)}" cy="{y(series[hour]):.0f}" r="7" fill="#00E5FF" stroke="#080E1A" stroke-width="3"/>'
            f'{labels}</svg><div class="mono">ACTIVE HOUR: {hour:02d}:00 · Linear Regression estimates for your inputs</div></div>')


def reset():
    for key in ("hour", "day", "temp", "humidity"):
        st.session_state[key] = None
    st.session_state["holiday"] = "No"


bundle = load_models()
cutoff = bundle["cutoff"]
name = bundle["classifier_name"]
html(f"<style>{(ROOT / 'style.css').read_text(encoding='utf-8')}</style>")

html(f"""<div class="nav"><div class="brand">🚲 VELOCITY AI</div>
<div><a href="#workspace" target="_self">Forecasting</a><a href="#intelligence" target="_self">Demand Intelligence</a>
<a href="#transparency" target="_self">Model Transparency</a></div><span class="pill">THRESHOLD {cutoff}/HR</span></div>""")

left, right = st.columns(2, gap="large", vertical_alignment="center")
with left:
    html(f"""<div class="hero"><span class="pill">MOBILITY INTELLIGENCE PLATFORM</span>
<h1>Predict Demand. Prevent Shortages.</h1>
<p>For bicycle rental staff. Forecast hourly rental volume and get an alert when demand is likely to reach
{cutoff} or more rentals in an hour (assumed spare capacity).</p>
<a class="cta main" href="#workspace" target="_self">OPEN FORECASTING WORKSPACE ↓</a>
<a class="cta" href="#intelligence" target="_self">View Demand Curve</a></div>""")
with right:
    scene = (ROOT / "bike3d.html").read_text(encoding="utf-8")
    if hasattr(st, "iframe"):
        st.iframe(scene, height=430)
    else:
        st.components.v1.html(scene, height=430)

st.header("Demand Forecasting Workspace", anchor="workspace", divider="gray")
form_col, result_col = st.columns([7, 5], gap="large")

with form_col:
    with st.form("inputs"):
        st.subheader("Forecast Parameters", anchor=False)
        hour = st.number_input("🕒 Hour of day (0 to 23)", value=None, step=1, format="%d", key="hour")
        a, b = st.columns(2)
        day = a.selectbox("📅 Weekday", DAYS, index=None, placeholder="Choose a day", key="day")
        holiday = b.radio("🎉 Public holiday", ["No", "Yes"], horizontal=True, key="holiday")
        temp = a.number_input("🌡️ Forecast temperature (°C, -8 to 41)", value=None, step=0.5, key="temp")
        humidity = b.number_input("💧 Forecast humidity (%, 1 to 100)", value=None, step=1.0, key="humidity")
        submitted = st.form_submit_button("✨ GENERATE PREDICTION", type="primary")
        st.form_submit_button("↺ Reset", on_click=reset)

errors, result, series = [], None, None
if submitted:
    if hour is None or not 0 <= hour <= 23:
        errors.append("Hour: enter a whole number from 0 to 23.")
    if day is None:
        errors.append("Weekday: choose a day.")
    if temp is None or not -8 <= temp <= 41:
        errors.append("Temperature: enter a value from -8 to 41 °C.")
    if humidity is None or not 1 <= humidity <= 100:
        errors.append("Humidity: enter a value from 1 to 100 %.")
    if not errors:
        base = {"weekday": DAYS.index(day), "holiday": int(holiday == "Yes"),
                "temp_c": float(temp), "humidity": float(humidity)}
        row = pd.DataFrame([{"hr": int(hour), **base}])[bundle["features"]]
        estimate = float(bundle["regressor"].predict(row)[0])
        result = (estimate, int(bundle["classifier"].predict(row)[0]))
        day_rows = pd.DataFrame([{"hr": h, **base} for h in range(24)])[bundle["features"]]
        series = [max(float(v), 0) for v in bundle["regressor"].predict(day_rows)]

with result_col:
    for message in errors:
        st.error(message)
    shown = max(result[0], 0) if result else 0
    value = f"{shown:.0f}" if result else "—"
    html(f'<div class="card"><h3>Expected Hourly Rentals</h3><div class="mono">Model: Linear Regression</div>'
         f'{gauge(shown)}<div class="big">{value} <span>rentals / hr</span></div></div>')
    if not result:
        banner = '<div class="banner idle"><b>Waiting for input</b>Fill the form and click Generate Prediction.</div>'
    elif result[1]:
        banner = f'<div class="banner high"><b>⚠️ High Demand Alert</b>{bundle["labels"][1]}</div>'
    else:
        banner = f'<div class="banner ok"><b>✅ Normal Demand</b>Standard fleet allocation is sufficient.</div>'
    html(f'<div class="card"><h3>Demand Alert</h3><div class="mono">Model: {name} Classifier · Threshold {cutoff}/hr</div>{banner}</div>')

if result and (result[0] >= cutoff) != bool(result[1]):
    st.info("The estimate and the alert disagree because the two models learned different objectives. "
            "Check the latest weather forecast, local events and current stock before acting.")

st.header("Demand Intelligence", anchor="intelligence", divider="gray")
if series:
    html(chart(series, int(hour), cutoff))
else:
    html('<div class="card sub">Generate a prediction to see the 24-hour demand curve.</div>')

st.header("Model Transparency", anchor="transparency", divider="gray")
for col, (title, text) in zip(st.columns(3), [
        ("📈 Linear Regression", "Estimates hourly rentals from hour, weekday, holiday flag, temperature and humidity."),
        (f"🌳 {name} Classifier", f"Decides whether demand is likely to reach {cutoff} rentals in the hour."),
        ("⏱️ Capacity Threshold", f"{cutoff} rentals per hour is the assumed trigger for arranging extra bicycles.")]):
    with col:
        html(f'<div class="card" style="min-height:170px"><h3>{title}</h3><p class="sub">{text}</p></div>')
st.info("**Limitation:** predictions use Washington, D.C. data from 2011–2012 with recorded weather. "
        "Forecast errors, unusual events and current demand may not be reflected.")
html('<div class="foot">VELOCITY AI · Intelligent Bicycle Demand Forecasting · Streamlit · Pandas · Joblib</div>')