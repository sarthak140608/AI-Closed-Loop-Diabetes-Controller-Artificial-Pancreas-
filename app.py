import streamlit as st
import numpy as np
import joblib
import time

st.set_page_config(page_title="AI Closed-Loop Diabetes Controller", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("glucose_model.pkl")

model = load_model()

# Initialize virtual patient & controller state
if "history" not in st.session_state:
    st.session_state.history = [108.0, 110.0, 111.0, 110.0, 112.0, 114.0, 115.0]
    st.session_state.cob = 0.0
    st.session_state.iob = 0.0
    st.session_state.total_insulin = 0.0
    st.session_state.logs = ["00:30 | System initialized in safe range (115.0 mg/dL)."]
    st.session_state.auto_mode = True

def get_time_label():
    mins = (len(st.session_state.history) - 1) * 5
    hrs = mins // 60
    rem_mins = mins % 60
    return f"{hrs:02d}:{rem_mins:02d}"

def predict_30m():
    hist = st.session_state.history
    X_input = np.array([[hist[-1], hist[-4], hist[-7], st.session_state.cob, st.session_state.iob]])
    return round(float(model.predict(X_input)[0]), 1)

def run_ai_controller(pred_g):
    """Safety-bounded Proportional AI Closed-Loop Controller"""
    if not st.session_state.auto_mode:
        return
    target_g = 115.0
    # Suspend insulin if predicted glucose is low
    if pred_g < 85.0:
        st.session_state.logs.insert(0, f"{get_time_label()} | [AUTO-SUSPEND] Predicted low ({pred_g} mg/dL). Basal suspended.")
    # Deliver safe micro-bolus if predicted glucose > 155 mg/dL and IOB is not excessive
    elif pred_g > 155.0 and st.session_state.iob < 6.0:
        excess = pred_g - target_g
        # Insulin sensitivity factor ~45 mg/dL per unit, damped by 40% for safety
        micro_dose = round(min(2.5, max(0.2, (excess / 45.0) * 0.4)), 2)
        st.session_state.iob += micro_dose
        st.session_state.total_insulin += micro_dose
        st.session_state.logs.insert(
            0, f"{get_time_label()} | [AI AUTO-DOSE] Delivered {micro_dose}U micro-bolus (30m forecast: {pred_g} mg/dL)."
        )

def step_simulation(steps=3, exercise=False):
    for _ in range(steps):
        g_prev = st.session_state.history[-1]
        carb_absorbed = st.session_state.cob * 0.08
        insulin_used = st.session_state.iob * 0.06
        st.session_state.cob = max(0.0, st.session_state.cob - carb_absorbed)
        st.session_state.iob = max(0.0, st.session_state.iob - insulin_used)

        exercise_drop = 4.5 if exercise else 0.0
        delta_g = (carb_absorbed * 3.2) - (insulin_used * 38.0) - exercise_drop + (105.0 - g_prev) * 0.02
        g_next = float(np.clip(g_prev + delta_g + np.random.normal(0, 1.0), 45.0, 380.0))
        st.session_state.history.append(round(g_next, 1))

        # Run AI controller at every 15-minute cycle
        if len(st.session_state.history) % 3 == 0:
            pred = predict_30m()
            run_ai_controller(pred)

# --- SIDEBAR CONTROLS ---
st.sidebar.header("AI Controller Mode")
st.session_state.auto_mode = st.sidebar.toggle("Enable AI Auto-Insulin Loop", value=st.session_state.auto_mode)

st.sidebar.divider()
st.sidebar.header("Meal & Activity Simulator")

meal_choice = st.sidebar.selectbox(
    "Meal Preset",
    [
        "Breakfast Poha / Upma (35g)",
        "Chapati, Dal & Sabzi (45g)",
        "Full Lunch Thali + Rice (70g)",
        "Sweet / Dessert Snack (55g)",
        "Hypo Rescue Juice (15g)",
        "Custom Carb Input"
    ]
)
if meal_choice == "Custom Carb Input":
    carbs = st.sidebar.number_input("Enter Carbs (grams)", min_value=5, max_value=150, value=40, step=5)
else:
    carbs = int(meal_choice.split("(")[1].split("g")[0])

if st.sidebar.button("Log Meal", use_container_width=True):
    st.session_state.cob += carbs
    st.session_state.logs.insert(0, f"{get_time_label()} | [MEAL] Patient consumed {carbs}g carbs.")
    st.sidebar.success(f"Logged {carbs}g carbs!")

insulin_units = st.sidebar.slider("Manual Bolus Override (Units)", 0.5, 10.0, 2.0, 0.5)
if st.sidebar.button("Deliver Manual Bolus", use_container_width=True):
    st.session_state.iob += insulin_units
    st.session_state.total_insulin += insulin_units
    st.session_state.logs.insert(0, f"{get_time_label()} | [MANUAL BOLUS] Delivered {insulin_units}U insulin.")
    st.sidebar.info(f"Delivered {insulin_units}U insulin!")

st.sidebar.divider()
col1, col2 = st.sidebar.columns(2)
if col1.button("+15 Mins", use_container_width=True):
    step_simulation(steps=3, exercise=False)
if col2.button("15m Walk", use_container_width=True):
    st.session_state.logs.insert(0, f"{get_time_label()} | [EXERCISE] 15-minute brisk walk logged.")
    step_simulation(steps=3, exercise=True)

if st.sidebar.button("Simulate +1 Hour (Auto-Play)", use_container_width=True):
    step_simulation(steps=12, exercise=False)

if st.sidebar.button("Reset Simulation", use_container_width=True):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

# --- MAIN DASHBOARD ---
hist = st.session_state.history
pred_30m = predict_30m()
delta_pred = round(pred_30m - hist[-1], 1)
in_range = sum(70 <= g <= 180 for g in hist)
tir_pct = round((in_range / len(hist)) * 100, 1)
est_hba1c = round((np.mean(hist) + 46.7) / 28.7, 1)

st.title("AI Closed-Loop Diabetes Controller (Artificial Pancreas)")

mode_badge = "ACTIVE (Closed-Loop Auto-Dosing)" if st.session_state.auto_mode else "MONITORING ONLY (Open-Loop)"
st.caption(f"Controller Status: **{mode_badge}** | Simulated Time Elapsed: **{get_time_label()}**")

if pred_30m < 70:
    st.error(f"HYPOGLYCEMIA ALERT: 30-min AI forecast is {pred_30m} mg/dL. Insulin suspended — consume 15g fast carbs!")
elif pred_30m > 180:
    st.warning(f"HYPERGLYCEMIA TREND: 30-min AI forecast is {pred_30m} mg/dL. AI Controller is actively dosing micro-insulin.")
else:
    st.success(f"TARGET RANGE: Glucose stable. 30-minute AI forecast is {pred_30m} mg/dL.")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Current Glucose", f"{hist[-1]} mg/dL")
c2.metric("AI 30-Min Forecast", f"{pred_30m} mg/dL", f"{delta_pred:+} mg/dL")
c3.metric("Carbs / Insulin Active", f"{round(st.session_state.cob, 1)}g / {round(st.session_state.iob, 1)}U")
c4.metric("Time-in-Range (TIR)", f"{tir_pct}%")
c5.metric("Est. HbA1c", f"{est_hba1c}%")

# Layout: Left Chart + Right Live AI Controller Log
left_col, right_col = st.columns([2, 1])

with left_col:
    st.subheader("Live CGM Glucose Curve (mg/dL)")
    st.line_chart(hist)

with right_col:
    st.subheader("AI Controller Decision Log")
    log_text = "\n".join(st.session_state.logs[:12])
    st.text_area("Real-Time Telemetry & Micro-Dosing Events", value=log_text, height=260, disabled=True)

    # Export CSV report without needing pandas
    csv_lines = ["Step,Glucose_mg_dL"] + [f"{i*5},{val}" for i, val in enumerate(hist)]
    st.download_button(
        label="Download Clinical Telemetry (CSV)",
        data="\n".join(csv_lines),
        file_name="diabetes_controller_report.csv",
        mime="text/csv",
        use_container_width=True
    )