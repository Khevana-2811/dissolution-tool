import io
import re
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats

st.set_page_config(page_title="Dissolution Analyzer", page_icon="💊", layout="wide")

TEAL = "#0F766E"
ORANGE = "#EA580C"


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================
def read_table(file):
    """Read the file. Several vessel columns are averaged into one Absorbance column."""
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
    if "Time_min" not in df.columns:
        return df
    vessels = [c for c in df.columns if c != "Time_min"]
    for name in vessels:
        df[name] = pd.to_numeric(df[name], errors="coerce")
    vessels = [c for c in vessels if df[c].notna().any()]
    if len(vessels) == 0:
        return df
    data = df[["Time_min"] + vessels].copy()
    data["Time_min"] = pd.to_numeric(data["Time_min"], errors="coerce")
    data = data.dropna(subset=["Time_min"])
    data = data[~data[vessels].isna().all(axis=1)]
    partial = data[vessels].isna().any(axis=1)
    dropped = list(data.loc[partial, "Time_min"])
    data = data[~partial].sort_values("Time_min").reset_index(drop=True)
    out = pd.DataFrame({
        "Time_min": data["Time_min"],
        "Absorbance": data[vessels].mean(axis=1),
    })
    out.attrs["vessel_data"] = data.to_dict("list")
    out.attrs["dropped_times"] = dropped
    return out


def example_file(input_mode, vessel_mode):
    """Create an example worksheet matching the two selected input options."""
    times = [5, 10, 15, 30, 45, 60]
    base = [0.12, 0.25, 0.38, 0.55, 0.68, 0.74]
    data = {"Time_min": times}
    multiple = input_mode == "Multiple batches (same worksheet)"
    vessels = vessel_mode == "With vessels / replicates"

    if multiple and vessels:
        for batch_no, offset in [(1, 0.00), (2, 0.02), (3, -0.01)]:
            for vessel_no, vessel_offset in [(1, 0.00), (2, 0.01), (3, -0.01)]:
                data[f"B{batch_no}-V{vessel_no}"] = [round(x + offset + vessel_offset, 3) for x in base]
    elif multiple:
        for batch_no, offset in [(1, 0.00), (2, 0.02), (3, -0.01)]:
            data[f"B{batch_no}"] = [round(x + offset, 3) for x in base]
    elif vessels:
        for vessel_no, vessel_offset in [(1, 0.00), (2, 0.01), (3, -0.01)]:
            data[f"V{vessel_no}"] = [round(x + vessel_offset, 3) for x in base]
    else:
        data["Absorbance"] = base

    buffer = io.BytesIO()
    pd.DataFrame(data).to_excel(buffer, index=False)
    return buffer.getvalue()


def calc_release(df, slope_, intercept_, volume_, sample_, dose_, dilution_=1.0):
    """Absorbance -> concentration (x dilution factor) -> amount -> corrected percent release."""
    df = df[["Time_min", "Absorbance"]].copy()
    df["Time_min"] = pd.to_numeric(df["Time_min"], errors="coerce")
    df["Absorbance"] = pd.to_numeric(df["Absorbance"], errors="coerce")
    df = df.dropna().sort_values("Time_min").reset_index(drop=True)
    df["Concentration"] = (df["Absorbance"] - intercept_) / slope_ * dilution_
    earlier = df["Concentration"].cumsum() - df["Concentration"]
    df["Cumulative_mg"] = (df["Concentration"] * volume_ + sample_ * earlier) / 1000
    df["Percent_Release"] = df["Cumulative_mg"] / dose_ * 100
    return df


def fit_line(x, y):
    """Fit a straight line and return its slope and R squared."""
    r = stats.linregress(x, y)
    return r.slope, r.rvalue ** 2


def fit_quality(r2):
    if r2 >= 0.98:
        return "excellent"
    elif r2 >= 0.95:
        return "good"
    elif r2 >= 0.90:
        return "moderate"
    else:
        return "poor"


def kp_mechanism(n, form):
    cutoffs = {
        "Tablet (cylinder)": (0.45, 0.89),
        "Sphere": (0.43, 0.85),
        "Thin film (slab)": (0.5, 1.0),
    }
    low, high = cutoffs[form]
    if n <= low:
        return "Fickian diffusion"
    elif n < high:
        return "Anomalous (non-Fickian) transport"
    elif n <= high + 0.02:
        return "Case II transport"
    else:
        return "Super Case II transport"


def weibull_mechanism(b):
    if b <= 0.75:
        return "Fickian diffusion"
    elif b < 1:
        return "Combined mechanism (Fickian diffusion + Case II transport)"
    else:
        return "Complex release mechanism"


def fit_models(table):
    """Fit all release models. Returns the models table, n value and b value."""
    t = table["Time_min"]
    F = table["Percent_Release"]
    rows = []

    k, r2 = fit_line(t, F)
    rows.append(["Zero order", "k0 = " + str(round(k, 4)), r2, len(table)])

    ok = F < 100
    if ok.sum() >= 3:
        k, r2 = fit_line(t[ok], np.log(100 - F[ok]))
        rows.append(["First order", "k1 = " + str(round(-k, 4)), r2, int(ok.sum())])

    k, r2 = fit_line(np.sqrt(t), F)
    rows.append(["Higuchi", "kH = " + str(round(k, 4)), r2, len(table)])

    if ok.sum() >= 3:
        y = np.cbrt(100) - np.cbrt(100 - F[ok])
        k, r2 = fit_line(t[ok], y)
        rows.append(["Hixson-Crowell", "kHC = " + str(round(k, 4)), r2, int(ok.sum())])

    b_value = None
    wb = (t > 0) & (F > 0) & (F < 100)
    if wb.sum() >= 3:
        y = np.log(-np.log(1 - F[wb] / 100))
        b_value, r2 = fit_line(np.log(t[wb]), y)
        rows.append(["Weibull", "b = " + str(round(b_value, 3)), r2, int(wb.sum())])

    n_value = None
    early = (t > 0) & (F > 0) & (F <= 60)
    if early.sum() >= 3:
        n_value, r2 = fit_line(np.log10(t[early]), np.log10(F[early] / 100))
        rows.append(["Korsmeyer-Peppas", "n = " + str(round(n_value, 3)), r2, int(early.sum())])

    models = pd.DataFrame(
        rows, columns=["Model", "Parameter", "R_squared", "Points_used"]
    )
    models["R_squared"] = models["R_squared"].round(4)
    return models, n_value, b_value


def time_to_percent(table, target):
    F = table["Percent_Release"]
    if F.max() >= target and F.is_monotonic_increasing:
        return float(np.interp(target, F, table["Time_min"]))
    return None


MODEL_MEANING = {
    "Zero order": "The drug comes out at a steady rate, the same amount in every time interval (like a dripping tap).",
    "First order": "The release rate falls as the drug gets used up, so release is fast at first and then slows down (like hot tea cooling).",
    "Higuchi": "The drug diffuses out of a matrix and has farther to travel as time passes, so release slows down in proportion to the square root of time.",
    "Hixson-Crowell": "Release is controlled by the surface area of the dosage form, which shrinks as it dissolves layer by layer (like an ice cube melting).",
    "Weibull": "A flexible curve that can match many shapes. Its b value then hints at the mechanism.",
}

MECH_MEANING = {
    "Fickian diffusion": "The drug simply moves from where it is concentrated (inside the dosage form) to where it is dilute (the fluid), through the matrix or its water-filled pores. The matrix itself stays unchanged, and release slows over time because the drug has farther to travel.",
    "Anomalous (non-Fickian) transport": "Both diffusion and swelling or erosion of the polymer matter, at similar speeds. This is common in hydrophilic polymer matrices.",
    "Case II transport": "Release is controlled by the polymer swelling and relaxing. A swelling front moves inward at a steady speed, giving a nearly constant (zero-order-like) release.",
    "Super Case II transport": "Swelling and erosion dominate even more, and release can speed up as the matrix breaks down.",
    "Combined mechanism (Fickian diffusion + Case II transport)": "Diffusion and polymer swelling or relaxation both contribute to the release.",
    "Complex release mechanism": "The release does not follow a simple diffusion pattern. It is often S-shaped, for example a slow start followed by faster release.",
}

GLOSSARY = [
    ("Absorbance", "How much UV light your sample absorbs. More drug in the sample means higher absorbance."),
    ("Calibration curve", "A straight line made from solutions of known strength: absorbance = slope × concentration + intercept. It lets you turn any absorbance into a concentration."),
    ("Dilution factor", "How many times the sample was diluted before it was read. If 1 mL was made up to 10 mL, the factor is 10. The reading is multiplied by it to get the real concentration in the vessel."),
    ("Concentration", "How much drug is in each mL of the vessel fluid, found from the calibration curve and the dilution factor."),
    ("Medium volume", "The amount of fluid in the dissolution vessel, for example 900 mL."),
    ("Sampling correction", "Each sample you withdraw carries a little drug away. The tool adds that back so the release is not under-reported."),
    ("Percent release", "The cumulative amount of drug dissolved, divided by the dose, times 100."),
    ("Dissolution profile", "The curve of percent released against time."),
    ("Release model", "A simple equation that describes the shape of the curve. Comparing models hints at how the drug leaves the dosage form."),
    ("R² (R squared)", "How closely your points follow a model, from 0 to 1. Closer to 1 is a better match."),
    ("n value (Korsmeyer-Peppas)", "A number that hints at the release mechanism: diffusion, swelling and erosion, or a mix."),
    ("b value (Weibull)", "A shape number for the curve. It also hints at the release mechanism."),
    ("f1 (difference factor)", "The percentage difference between two profiles. 0 to 15 is accepted."),
    ("f2 (similarity factor)", "How similar two profiles are. 50 to 100 is accepted, and 100 means identical."),
]


def show_welcome():
    st.subheader("How to use this tool")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("**1. Enter your settings**")
            st.write("Use the panel on the left: calibration slope and intercept, medium volume, sample volume, dose and dilution factor.")
    with c2:
        with st.container(border=True):
            st.markdown("**2. Upload your file**")
            st.write("An Excel or CSV file with Time_min and absorbance. Use one column per vessel if you have replicates.")
    with c3:
        with st.container(border=True):
            st.markdown("**3. Read your results**")
            st.write("Percent release, a graph, the best-fit release model and the release mechanism, all explained in plain words.")


# ==========================================================
# PAGE HEADER AND SIDE PANEL
# ==========================================================
st.title("💊 Dissolution Analyzer")
st.caption("Upload absorbance and time. Get percent release, release kinetics, the release mechanism and f1 / f2, explained in plain language.")

st.sidebar.header("⚙️ Experiment settings")
st.sidebar.caption("Fill these in first. Hover over the ? icons for help.")

with st.sidebar.expander("1. Calibration curve", expanded=True):
    slope = st.number_input(
        "Calibration slope", value=0.02, format="%.5f",
        help="From your calibration line: absorbance = slope × concentration + intercept.",
    )
    intercept = st.number_input(
        "Calibration intercept", value=0.01, format="%.5f",
        help="The intercept of the same calibration line.",
    )

with st.sidebar.expander("2. Dissolution test", expanded=True):
    volume_ml = st.number_input(
        "Medium volume (mL)", value=900.0,
        help="The volume of fluid in the vessel.",
    )
    sample_ml = st.number_input(
        "Sample volume withdrawn (mL)", value=5.0,
        help="How much fluid you took out at each timepoint (replaced with fresh medium).",
    )
    dose_mg = st.number_input(
        "Dose / label claim (mg)", value=40.0,
        help="The amount of drug in the dosage form. Percent release is calculated against this.",
    )
    dilution = st.number_input(
        "Dilution factor", value=1.0, min_value=1.0,
        help="If you diluted each sample before reading it (for example 1 mL made up to 10 mL), enter 10. Enter 1 if you did not dilute.",
    )

with st.sidebar.expander("3. Dosage form", expanded=True):
    dosage_form = st.selectbox(
        "Dosage form type",
        [
            "Tablet", "Capsule", "Oral suspension", "Gel",
            "Microspheres / Microparticles", "Film / Patch",
            "Beads / Pellets", "Nanoparticles", "Other",
        ],
        help="Select the formulation type being studied. This is recorded with your results.",
    )
    shape = st.selectbox(
        "Dosage form shape",
        ["Tablet (cylinder)", "Sphere", "Thin film (slab)"],
        help="Used only to read the Korsmeyer-Peppas n value, because the limits depend on shape.",
    )

# ==========================================================
# UPLOAD AND CALCULATIONS
# ==========================================================
st.subheader("Input options")
input_mode = st.radio(
    "Batch input format",
    ["Single batch", "Multiple batches (same worksheet)"],
    horizontal=True,
)
vessel_mode = st.radio(
    "Vessel / replicate calculations",
    ["Without vessels", "With vessels / replicates"],
    horizontal=True,
)

# Give the user a matching template and exact naming instructions for the selected layout.
multiple_selected = input_mode == "Multiple batches (same worksheet)"
vessels_selected = vessel_mode == "With vessels / replicates"
if multiple_selected and vessels_selected:
    expected_columns = "Time_min, B1-V1, B1-V2, B1-V3, B2-V1, B2-V2, B2-V3, ..."
    filename_hint = "MultipleBatches_WithVessels.xlsx"
    instruction = "Use one worksheet for all batches. Name each column with the batch and vessel number, joined by a hyphen: B1-V1, B1-V2, B2-V1, B2-V2, and so on. Keep the same vessel numbering pattern for each batch."
    example_preview = pd.DataFrame({"Time_min": [5, 10, 15], "B1-V1": [0.12, 0.25, 0.38], "B1-V2": [0.13, 0.26, 0.39], "B1-V3": [0.11, 0.24, 0.37], "B2-V1": [0.14, 0.27, 0.40], "B2-V2": [0.15, 0.28, 0.41], "B2-V3": [0.13, 0.26, 0.39]})
elif multiple_selected:
    expected_columns = "Time_min, B1, B2, B3, ..."
    filename_hint = "MultipleBatches_WithoutVessels.xlsx"
    instruction = "Use one worksheet for all batches. Give each batch its own column, named B1, B2, B3, and so on. Each column should contain that batch's absorbance readings."
    example_preview = pd.DataFrame({"Time_min": [5, 10, 15], "B1": [0.12, 0.25, 0.38], "B2": [0.14, 0.27, 0.40], "B3": [0.11, 0.24, 0.37]})
elif vessels_selected:
    expected_columns = "Time_min, V1, V2, V3, ..."
    filename_hint = "SingleBatch_WithVessels.xlsx"
    instruction = "Use one worksheet for the single batch. Give each vessel/replicate its own column, named V1, V2, V3, and so on."
    example_preview = pd.DataFrame({"Time_min": [5, 10, 15], "V1": [0.12, 0.25, 0.38], "V2": [0.13, 0.26, 0.39], "V3": [0.11, 0.24, 0.37]})
else:
    expected_columns = "Time_min, Absorbance"
    filename_hint = "SingleBatch_WithoutVessels.xlsx"
    instruction = "Use one worksheet with one absorbance column for the single batch. Name the reading column Absorbance."
    example_preview = pd.DataFrame({"Time_min": [5, 10, 15], "Absorbance": [0.12, 0.25, 0.38]})

with st.expander("📄 File format instructions and example", expanded=True):
    st.write(instruction)
    st.markdown(f"**Required column headings:** `{expected_columns}`")
    st.caption(f"Suggested file name: {filename_hint} (the name is for your convenience; the column headings are what the analyzer checks).")
    st.dataframe(example_preview, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download example Excel file for these selections",
        data=example_file(input_mode, vessel_mode),
        file_name=filename_hint,
        help="This template changes automatically when you change the batch or vessel options above.",
    )

uploaded = st.file_uploader(
    "Upload your Excel or CSV file",
    type=["xlsx", "csv"],
)

if uploaded is None:
    show_welcome()
    st.stop()

try:
    source_df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
except Exception as exc:
    st.error(f"Could not read the uploaded file: {exc}")
    st.stop()

if "Time_min" not in source_df.columns:
    st.error("Your worksheet must contain a column named exactly Time_min.")
    st.stop()

source_df["Time_min"] = pd.to_numeric(source_df["Time_min"], errors="coerce")
source_df = source_df.dropna(subset=["Time_min"]).copy()

has_vessels = vessel_mode == "With vessels / replicates"
batch_mode = input_mode == "Multiple batches (same worksheet)"
batch_columns = {}

if batch_mode:
    if has_vessels:
        for col in source_df.columns:
            match = re.match(r"^(B\d+)[-_ ]V\d+$", str(col).strip(), flags=re.I)
            if match:
                batch_columns.setdefault(match.group(1).upper(), []).append(col)
    else:
        for col in source_df.columns:
            match = re.match(r"^(B\d+)$", str(col).strip(), flags=re.I)
            if match:
                batch_columns.setdefault(match.group(1).upper(), []).append(col)
    if len(batch_columns) < 2:
        expected = "B1-V1, B1-V2, B2-V1, B2-V2" if has_vessels else "B1, B2, B3"
        st.error(f"Multiple-batch format needs at least two batches. Expected columns like: Time_min, {expected}.")
        st.stop()
else:
    if has_vessels:
        vessel_cols = [c for c in source_df.columns if re.match(r"^V\d+$", str(c).strip(), flags=re.I)]
        if not vessel_cols:
            st.error("For a single batch with vessels, use columns Time_min, V1, V2, V3, etc.")
            st.stop()
        batch_columns = {"Single batch": vessel_cols}
    else:
        absorbance_cols = [c for c in source_df.columns if c != "Time_min"]
        if "Absorbance" in absorbance_cols:
            chosen_col = "Absorbance"
        elif len(absorbance_cols) == 1:
            chosen_col = absorbance_cols[0]
        else:
            st.error("For a single batch without vessels, provide one release-reading column named Absorbance.")
            st.stop()
        batch_columns = {"Single batch": [chosen_col]}

batch_names = list(batch_columns.keys())
selected_batch = st.selectbox("Select batch for detailed analysis", batch_names)
batch_profiles = {}
batch_raw_vessels = {}
for batch_name, cols in batch_columns.items():
    batch_data = source_df[["Time_min"] + cols].copy()
    for col in cols:
        batch_data[col] = pd.to_numeric(batch_data[col], errors="coerce")
    batch_data = batch_data.dropna(subset=["Time_min"])
    batch_data = batch_data[~batch_data[cols].isna().all(axis=1)].sort_values("Time_min").reset_index(drop=True)
    if has_vessels:
        # Keep complete vessel rows so all replicates share the same timepoints.
        batch_data = batch_data[~batch_data[cols].isna().any(axis=1)].reset_index(drop=True)
        averaged = pd.DataFrame({"Time_min": batch_data["Time_min"], "Absorbance": batch_data[cols].mean(axis=1)})
        averaged.attrs["vessel_data"] = batch_data.to_dict("list")
        averaged.attrs["dropped_times"] = []
        batch_raw_vessels[batch_name] = batch_data
    else:
        averaged = pd.DataFrame({"Time_min": batch_data["Time_min"], "Absorbance": batch_data[cols[0]]})
    if len(averaged) >= 3:
        batch_profiles[batch_name] = calc_release(averaged, slope, intercept, volume_ml, sample_ml, dose_mg, dilution)

if selected_batch not in batch_profiles:
    st.error(f"{selected_batch} has fewer than 3 valid timepoints. Please check the worksheet.")
    st.stop()

if has_vessels:
    selected_vessel_data = batch_raw_vessels[selected_batch].copy()
    raw = pd.DataFrame({
        "Time_min": selected_vessel_data["Time_min"],
        "Absorbance": selected_vessel_data[batch_columns[selected_batch]].mean(axis=1),
    })
    raw.attrs["vessel_data"] = selected_vessel_data.to_dict("list")
    raw.attrs["dropped_times"] = []
else:
    selected_col = batch_columns[selected_batch][0]
    raw = pd.DataFrame({
        "Time_min": pd.to_numeric(source_df["Time_min"], errors="coerce"),
        "Absorbance": pd.to_numeric(source_df[selected_col], errors="coerce"),
    }).dropna().sort_values("Time_min").reset_index(drop=True)
table = batch_profiles[selected_batch]
if len(table) < 3:
    st.error("At least 3 valid timepoints are needed.")
    st.stop()

if batch_mode:
    batch_summary = []
    for batch_name, profile in batch_profiles.items():
        batch_summary.append({
            "Batch": batch_name,
            "Vessels / readings": len(batch_columns[batch_name]),
            "Final release (%)": round(float(profile["Percent_Release"].iloc[-1]), 2),
        })
    st.subheader("Batch-wise overview")
    st.dataframe(pd.DataFrame(batch_summary), use_container_width=True, hide_index=True)
    if len(batch_profiles) > 1:
        fig_batches, ax_batches = plt.subplots(figsize=(8, 4.5))
        for batch_name, profile in batch_profiles.items():
            ax_batches.plot(profile["Time_min"], profile["Percent_Release"], marker="o", linewidth=2, label=batch_name)
        ax_batches.set_xlabel("Time (min)")
        ax_batches.set_ylabel("Cumulative drug release (%)")
        ax_batches.set_title("Comparison of batch dissolution profiles")
        ax_batches.grid(alpha=0.3)
        ax_batches.legend()
        st.pyplot(fig_batches)

models, n_value, b_value = fit_models(table)
ranked = models[models["Model"] != "Korsmeyer-Peppas"]
ranked = ranked.sort_values("R_squared", ascending=False).reset_index(drop=True)
best = ranked.loc[0]

F = table["Percent_Release"]
last_t = table["Time_min"].iloc[-1]
last_F = F.iloc[-1]
t50 = time_to_percent(table, 50)

# ---------- Summary cards ----------
st.subheader("Summary")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Released at " + format(last_t, "g") + " min", format(last_F, ".1f") + " %")
m2.metric("Time to 50 percent", format(t50, ".0f") + " min" if t50 is not None else "Not reached")
m3.metric("Best-fit model", best["Model"])
m4.metric("Fit quality (R²)", format(best["R_squared"], ".3f"))

summary = f"After {last_t:g} min, {last_F:.1f} percent of the drug was released."
if t50 is not None:
    summary += f" Half of it (50 percent) was out by about {t50:.0f} min."
summary += f" The release pattern fits the {best['Model']} model best."
if best["R_squared"] < 0.90:
    summary += " No model fits well, so treat the model result with caution."
st.info(summary)
if last_F > 105:
    st.warning("More than 100 percent released is not physically possible. Check the calibration slope and intercept, the volumes, the dose and the dilution factor.")


# ==========================================================
# TABS
# ==========================================================
tab_results, tab_models, tab_explain, tab_compare = st.tabs([
    "📊 Results",
    "🔬 Release models",
    "📖 Explained simply",
    "⚖️ Compare products (f1 / f2)",
])

# ---------- TAB 1: RESULTS ----------
with tab_results:
    st.subheader("Dissolution profile")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(table["Time_min"], F, marker="o", color=TEAL, linewidth=2)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Cumulative drug release (%)")
    ax.set_title("Dissolution profile")
    ax.set_ylim(0, max(105, F.max() + 5))
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)

    st.subheader("Results table")
    display = table.rename(columns={
        "Time_min": "Time (min)",
        "Concentration": "Concentration",
        "Cumulative_mg": "Cumulative amount (mg)",
        "Percent_Release": "Release (%)",
    }).round(3)
    st.dataframe(display)
    st.caption("Concentration includes the dilution factor. Release (%) includes the sampling correction.")

    settings_df = pd.DataFrame({
        "Setting": ["Calibration slope", "Calibration intercept", "Medium volume (mL)",
                    "Sample volume (mL)", "Dose (mg)", "Dilution factor", "Dosage form", "Dosage form shape"],
        "Value": [slope, intercept, volume_ml, sample_ml, dose_mg, dilution, dosage_form, shape],
    })
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="Release", index=False)
        models.to_excel(writer, sheet_name="Models", index=False)
        settings_df.to_excel(writer, sheet_name="Settings", index=False)
    st.download_button(
        "⬇️ Download results as Excel",
        data=buffer.getvalue(),
        file_name="dissolution_results.xlsx",
    )

# ---------- TAB 2: RELEASE MODELS ----------
with tab_models:
    st.subheader("How well does each model fit your data?")
    st.caption("R² close to 1 means the model matches your curve closely.")
    show = models.copy()
    show["Fit quality"] = show["R_squared"].apply(fit_quality)
    show = show.rename(columns={"R_squared": "R²", "Points_used": "Points used"})
    st.dataframe(show)

    st.success(
        f"Best fit: {best['Model']} (R² = {best['R_squared']:.4f}). "
        f"In simple words: {MODEL_MEANING[best['Model']]}"
    )
    if len(ranked) > 1:
        gap = best["R_squared"] - ranked.loc[1, "R_squared"]
        if gap < 0.01:
            st.warning(
                f"{ranked.loc[1, 'Model']} fits almost as well (difference {gap:.4f}). "
                "With such a small difference you cannot say one model is truly right, so treat both as possible."
            )
    st.caption("Korsmeyer-Peppas is shown but not ranked, because it uses only the first 60 percent of the release.")

    st.subheader("Release mechanism")
    col_kp, col_wb = st.columns(2)

    with col_kp:
        with st.container(border=True):
            st.markdown("**Korsmeyer-Peppas**")
            if n_value is not None:
                label = kp_mechanism(n_value, shape)
                pts = int(models[models["Model"] == "Korsmeyer-Peppas"]["Points_used"].iloc[0])
                st.metric("n value", format(n_value, ".3f"))
                st.markdown(f"**{label}**")
                st.write(MECH_MEANING[label])
                st.caption("n is the slope of log of the fraction released against log of time, first 60 percent only.")
                if pts < 5:
                    st.warning(f"Only {pts} points were at or below 60 percent release, so the n value is not reliable. Add earlier timepoints (for example 2, 5, 10 and 15 min).")
            else:
                st.info("Not calculated: fewer than 3 points between 0 and 60 percent release.")

    with col_wb:
        with st.container(border=True):
            st.markdown("**Weibull**")
            if b_value is not None:
                wlabel = weibull_mechanism(b_value)
                st.metric("b value", format(b_value, ".3f"))
                st.markdown(f"**{wlabel}**")
                st.write(MECH_MEANING[wlabel])
                st.caption("b is the slope of ln(−ln(1 − fraction released)) against ln of time.")
            else:
                st.info("Not calculated: fewer than 3 usable points.")

    st.caption("These labels come from curve fitting. They support a mechanism but do not prove it. Confirm with other evidence, such as swelling, erosion or microscopy studies.")

# ---------- TAB 3: EXPLAINED SIMPLY ----------
with tab_explain:
    st.subheader("How were my numbers calculated?")
    st.caption("Pick a timepoint to see each step with your own numbers.")
    times = list(table["Time_min"])
    i = st.selectbox(
        "Timepoint",
        list(range(len(table))),
        index=len(table) - 1,
        format_func=lambda k: format(times[k], "g") + " min",
    )
    row = table.iloc[i]
    A = row["Absorbance"]
    conc = row["Concentration"]
    measured = (A - intercept) / slope
    amount = conc * volume_ml / 1000
    earlier_sum = table["Concentration"].iloc[:i].sum()
    removed = sample_ml * earlier_sum / 1000
    total = row["Cumulative_mg"]
    pct = row["Percent_Release"]

    with st.container(border=True):
        st.markdown("**Step 1: absorbance to concentration**")
        st.write(
            f"The sample read an absorbance of {A:.3f}. Your calibration line is "
            f"absorbance = {slope:g} × concentration + {intercept:g}, so the concentration in the cuvette was "
            f"({A:.3f} − {intercept:g}) / {slope:g} = {measured:.2f} "
            "(µg/mL if your standards were made in µg/mL)."
        )
        if dilution == 1:
            st.write("No dilution was used, so this is also the concentration in the vessel.")
        else:
            st.write(
                f"The sample was diluted {dilution:g} times before reading, so the concentration in the vessel is "
                f"{measured:.2f} × {dilution:g} = {conc:.2f}."
            )
    with st.container(border=True):
        st.markdown("**Step 2: concentration to amount in the vessel**")
        st.write(f"{conc:.2f} × {volume_ml:g} mL / 1000 = {amount:.3f} mg dissolved in the vessel right now.")
    with st.container(border=True):
        st.markdown("**Step 3: sampling correction**")
        if i == 0:
            st.write("This is the first sample, so no earlier samples were removed and there is nothing to add back.")
        else:
            st.write(
                f"Earlier samples were each {sample_ml:g} mL, and each carried some drug away. "
                f"Adding that back: {sample_ml:g} mL × (sum of earlier concentrations, {earlier_sum:.2f}) / 1000 "
                f"= {removed:.3f} mg."
            )
    with st.container(border=True):
        st.markdown("**Step 4: cumulative amount and percent release**")
        st.write(
            f"{amount:.3f} + {removed:.3f} = {total:.3f} mg. "
            f"Then {total:.3f} mg / {dose_mg:g} mg × 100 = {pct:.1f} percent released."
        )

    st.subheader("What does each model mean?")
    st.caption("Models that fit your data well are described in plain words. Models that fit poorly are marked.")
    for _, r in ranked.iterrows():
        q = fit_quality(r["R_squared"])
        if q in ("excellent", "good"):
            st.markdown(f"**{r['Model']}** (R² = {r['R_squared']:.4f}, {q}): {MODEL_MEANING[r['Model']]}")
        else:
            st.markdown(f"**{r['Model']}** (R² = {r['R_squared']:.4f}, {q}): your data does not follow this pattern well.")

    with st.expander("📚 Key terms in plain words"):
        for term, meaning in GLOSSARY:
            st.markdown(f"**{term}**: {meaning}")

# ---------- TAB 4: COMPARE PRODUCTS ----------
with tab_compare:
    st.subheader("Compare two products (f1 and f2)")
    st.caption("The file you uploaded at the top is the TEST product. Add the REFERENCE product here.")

    same_settings = st.checkbox(
        "The reference product uses the same settings as the test product",
        value=True,
    )
    if same_settings:
        ref_slope, ref_intercept = slope, intercept
        ref_volume, ref_sample, ref_dose = volume_ml, sample_ml, dose_mg
        ref_dilution = dilution
    else:
        with st.container(border=True):
            st.markdown("**Settings for the REFERENCE product**")
            rc1, rc2, rc3 = st.columns(3)
            ref_slope = rc1.number_input("Calibration slope", value=float(slope), min_value=0.000001, format="%.5f", key="ref_slope")
            ref_intercept = rc2.number_input("Calibration intercept", value=float(intercept), format="%.5f", key="ref_intercept")
            ref_dose = rc3.number_input("Dose / label claim (mg)", value=float(dose_mg), min_value=0.001, key="ref_dose")
            rc4, rc5, rc6 = st.columns(3)
            ref_volume = rc4.number_input("Medium volume (mL)", value=float(volume_ml), min_value=1.0, key="ref_volume")
            ref_sample = rc5.number_input("Sample volume withdrawn (mL)", value=float(sample_ml), min_value=0.0, key="ref_sample")
            ref_dilution = rc6.number_input("Dilution factor", value=float(dilution), min_value=1.0, key="ref_dilution")

    ref_file = st.file_uploader(
        "Upload the REFERENCE file (columns: Time_min and absorbance)",
        type=["xlsx", "csv"],
        key="reference_file",
    )

    if ref_file is None:
        st.info("Upload the reference file to calculate f1 and f2. Both files need the same timepoints.")
    else:
        ref_raw = read_table(ref_file)
        if "Time_min" not in ref_raw.columns or "Absorbance" not in ref_raw.columns:
            st.error("The reference file must have a column named exactly Time_min, then one or more absorbance columns.")
        else:
            ref = calc_release(ref_raw, ref_slope, ref_intercept, ref_volume, ref_sample, ref_dose, ref_dilution)

            compare = ref[["Time_min", "Percent_Release"]].merge(
                table[["Time_min", "Percent_Release"]],
                on="Time_min",
                suffixes=("_ref", "_test"),
            )
            compare = compare.rename(
                columns={"Percent_Release_ref": "Reference_%", "Percent_Release_test": "Test_%"}
            )

            # Rule 1: time zero is not used
            compare = compare[compare["Time_min"] > 0].reset_index(drop=True)

            # Rule 2: keep only ONE point after both products pass 85 percent
            both85 = (compare["Reference_%"] >= 85) & (compare["Test_%"] >= 85)
            if both85.any():
                first_both = int(np.argmax(both85.values))
                compare = compare.iloc[: first_both + 1].reset_index(drop=True)

            if len(compare) < 3:
                st.warning(
                    "Fewer than 3 matching timepoints are available, so f1 and f2 cannot be calculated. "
                    "Both files need the same timepoints (Time_min values), at least 3 of them after time zero."
                )
            else:
                R = compare["Reference_%"]
                T = compare["Test_%"]
                n = len(compare)
                sum_abs = (R - T).abs().sum()
                sum_ref = R.sum()
                sum_sq = ((R - T) ** 2).sum()
                f1 = sum_abs / sum_ref * 100
                f2 = 50 * np.log10(100 / np.sqrt(1 + sum_sq / n))
                rms = np.sqrt(sum_sq / n)

                st.subheader("Result")
                c1, c2 = st.columns(2)
                c1.metric("f1 (difference factor)", format(f1, ".1f"), help="0 to 15 is accepted")
                c2.metric("f2 (similarity factor)", format(f2, ".1f"), help="50 to 100 is accepted")

                if f1 <= 15 and f2 >= 50:
                    st.success("The two profiles are similar: f1 is within 0 to 15 and f2 is within 50 to 100.")
                elif f2 >= 50:
                    st.warning("f2 says the profiles are similar, but f1 is above 15.")
                elif f1 <= 15:
                    st.warning("f1 is within 0 to 15, but f2 is below 50, so the profiles are not shown to be similar.")
                else:
                    st.error("The two profiles are NOT similar: f1 is above 15 and f2 is below 50.")
                st.write(f"In simple words: on average, the two curves differ by about {rms:.1f} percentage points.")

                fig2, ax2 = plt.subplots(figsize=(7, 4))
                ax2.plot(ref["Time_min"], ref["Percent_Release"], marker="o", color=ORANGE, linewidth=2, label="Reference")
                ax2.plot(table["Time_min"], F, marker="s", color=TEAL, linewidth=2, label="Test")
                ax2.set_xlabel("Time (min)")
                ax2.set_ylabel("Cumulative drug release (%)")
                ax2.set_title("Reference vs test")
                ax2.grid(alpha=0.3)
                ax2.spines["top"].set_visible(False)
                ax2.spines["right"].set_visible(False)
                ax2.legend()
                st.pyplot(fig2)

                with st.expander("Show the calculation step by step"):
                    table_show = pd.DataFrame({
                        "Time (min)": compare["Time_min"],
                        "Reference (%)": R.round(2),
                        "Test (%)": T.round(2),
                        "Difference (R - T)": (R - T).round(2),
                        "Absolute difference": (R - T).abs().round(2),
                        "Squared difference": ((R - T) ** 2).round(2),
                    })
                    st.dataframe(table_show)
                    st.markdown(
                        f"Only the {n} timepoints in this table are used. Time zero is left out, and only one point "
                        f"after both products pass 85 percent release is kept.\n\n"
                        f"**f1 = (sum of absolute differences / sum of reference values) × 100** "
                        f"= ({sum_abs:.2f} / {sum_ref:.2f}) × 100 = **{f1:.1f}**. "
                        f"0 means identical, and 0 to 15 is the accepted range.\n\n"
                        f"**f2 = 50 × log10( 100 / √(1 + (1/n) × sum of squared differences) )** "
                        f"= 50 × log10( 100 / √(1 + {sum_sq:.2f} / {n}) ) = **{f2:.1f}**. "
                        f"100 means identical, and 50 to 100 is the accepted range. "
                        f"An f2 of 50 corresponds to an average difference of about 10 percent."
                    )

                with st.expander("Settings used for each product"):
                    st.dataframe(pd.DataFrame({
                        "Setting": ["Calibration slope", "Calibration intercept", "Medium volume (mL)",
                                    "Sample volume (mL)", "Dose (mg)", "Dilution factor"],
                        "Test": [slope, intercept, volume_ml, sample_ml, dose_mg, dilution],
                        "Reference": [ref_slope, ref_intercept, ref_volume, ref_sample, ref_dose, ref_dilution],
                    }))

                st.info(
                    "Regulatory use normally requires more than this tool checks: 12 units per product (not just one mean profile), "
                    "a coefficient of variation (CV) of 20 percent or less at the earliest timepoint and 10 percent or less at later ones, "
                    "and no f2 calculation is needed if both products release 85 percent or more within 15 minutes."
                )


# ==========================================================
# HOW IS MY DRUG RELEASING? (plain-language story, shown in the Results tab)
# ==========================================================
STORIES = {
    "dissolution": {
        "title": "dissolution that slows down as the drug is used up",
        "steps": [
            "Fluid reaches the drug as soon as the dosage form is placed in the medium.",
            "The drug dissolves into the fluid. At the start there is plenty of drug, so a lot dissolves every minute.",
            "As more drug is used up, less is left to dissolve, so the release slows down and the curve flattens at the top.",
        ],
        "analogy": "Stirring sugar into tea: most of it disappears quickly, and the last grains take longer.",
        "typical": "Immediate-release tablets and capsules, and drugs that dissolve easily.",
    },
    "diffusion": {
        "title": "diffusion through the matrix (Fickian diffusion)",
        "steps": [
            "Fluid soaks into the tablet through tiny pores and channels.",
            "The drug dissolves inside the tablet. It is crowded there, while the surrounding fluid has very little drug.",
            "Drug molecules naturally move from the crowded inside to the empty outside, like a crowd leaving a packed room through small doors.",
            "The drug near the surface leaves first. Drug deeper inside has farther to travel, so the release gets slower and slower.",
        ],
        "analogy": "Perfume scent spreading from a wardrobe: the scent near the door reaches you first, and scent from deep inside takes longer.",
        "typical": "Matrix tablets made with an inert or insoluble material that stays intact while the drug diffuses out.",
    },
    "mixed": {
        "title": "a mix of diffusion and polymer swelling or erosion (anomalous transport)",
        "steps": [
            "Fluid enters the tablet and the polymer in it absorbs water and swells.",
            "The swollen polymer forms a soft, sticky gel layer around the tablet.",
            "The drug dissolves and slowly moves out through this gel layer by diffusion.",
            "At the same time, the gel layer swells further and its outer part slowly wears away. So both diffusion and swelling or erosion control the release.",
        ],
        "analogy": "A jelly sweet in water: the outside turns soft, the flavour leaks out through it, and the jelly slowly wears away.",
        "typical": "Hydrophilic polymer matrix tablets, for example those made with HPMC.",
    },
    "swelling": {
        "title": "polymer swelling and relaxation (Case II transport)",
        "steps": [
            "Fluid enters the outer layer of the tablet and the polymer there swells and relaxes.",
            "A swelling front moves inward at a steady speed, like a wet edge creeping through a dry sponge.",
            "The drug is released as the front moves, so the release is close to constant over time.",
        ],
        "analogy": "A dry sponge being soaked: the wet edge moves inward at a steady pace.",
        "typical": "Swellable polymer systems designed to release the drug at a steady rate.",
    },
    "swelling_fast": {
        "title": "swelling and erosion that speeds up (Super Case II transport)",
        "steps": [
            "Fluid enters and the polymer swells strongly.",
            "The swollen matrix becomes weak and starts to erode or break apart.",
            "As the matrix breaks down, more drug is exposed to the fluid, so the release speeds up.",
        ],
        "analogy": "A sandcastle hit by waves: it holds at first, then it collapses faster and faster.",
        "typical": "Highly swellable or quickly eroding polymer matrices.",
    },
    "erosion": {
        "title": "layer-by-layer dissolution of the dosage form (erosion)",
        "steps": [
            "The tablet dissolves from the outside, layer by layer, and keeps its shape.",
            "As it gets smaller, its surface area gets smaller.",
            "Less surface area means less contact with the fluid, so the release slows down as the tablet shrinks.",
        ],
        "analogy": "An ice cube melting: it melts quickly at first, and more slowly as it gets smaller.",
        "typical": "Tablets or particles that dissolve from the surface and have a uniform size and shape.",
    },
    "steady": {
        "title": "steady, controlled release (zero order)",
        "steps": [
            "Something controls how fast the drug leaves, for example a coating, a membrane, or a balance between swelling and erosion.",
            "Because this control stays the same, the same amount of drug is released in every time interval.",
            "The release does not depend on how much drug is left, so the curve is close to a straight line.",
        ],
        "analogy": "A dripping tap: the same number of drops every minute, however full the bucket is.",
        "typical": "Controlled-release products, such as osmotic pump or reservoir-type systems.",
    },
    "complex": {
        "title": "a complex, S-shaped release",
        "steps": [
            "Release starts slowly. The coating may need time to wet, or the polymer may need time to hydrate.",
            "Then the release speeds up as the structure opens up or swells.",
            "Finally it slows down again as the drug runs out.",
        ],
        "analogy": "A car engine on a cold morning: slow to start, then fast, then easing off as you arrive.",
        "typical": "Coated or layered products and some polymer systems.",
    },
}

EXPECTED_CURVE = {
    "dissolution": "slowing down",
    "diffusion": "slowing down",
    "erosion": "slowing down",
    "mixed": None,
    "steady": "steady",
    "swelling": "steady",
    "swelling_fast": "speeding up",
    "complex": "S-shaped",
}


BY_MODEL = {
    "Higuchi": "diffusion",
    "Hixson-Crowell": "erosion",
    "Zero order": "steady",
    "First order": "dissolution",
}


def observed_curve(table):
    """Describe the shape of the curve: slowing down, steady, speeding up or S-shaped."""
    t = table["Time_min"]
    F = table["Percent_Release"]
    if t.iloc[0] <= 0 or t.iloc[-1] <= t.iloc[-2]:
        return None, None, None, None
    rates = []
    previous_t = 0.0
    previous_F = 0.0
    for time_now, release_now in zip(t, F):
        rates.append((release_now - previous_F) / (time_now - previous_t))
        previous_t = time_now
        previous_F = release_now
    early_rate = rates[0]
    late_rate = rates[-1]
    peak_rate = max(rates)
    peak_place = rates.index(peak_rate)
    if early_rate <= 0:
        return None, None, None, None
    if (len(rates) >= 6 and 0 < peak_place < len(rates) - 1
            and peak_rate > 1.5 * early_rate and peak_rate > 1.5 * late_rate):
        return "S-shaped", early_rate, late_rate, peak_rate
    ratio = late_rate / early_rate
    if ratio < 0.6:
        return "slowing down", early_rate, late_rate, peak_rate
    elif ratio <= 1.4:
        return "steady", early_rate, late_rate, peak_rate
    else:
        return "speeding up", early_rate, late_rate, peak_rate


def choose_story(models, best, n_value, b_value, shape, curve_now):
    """Pick the mechanism story that best matches the results."""
    if curve_now == "S-shaped":
        return "complex", "the S-shaped curve (slow start, faster middle, slower end)"
    if n_value is not None:
        pts = int(models[models["Model"] == "Korsmeyer-Peppas"]["Points_used"].iloc[0])
        if pts >= 5:
            label = kp_mechanism(n_value, shape)
            keys = {
                "Fickian diffusion": "diffusion",
                "Anomalous (non-Fickian) transport": "mixed",
                "Case II transport": "swelling",
                "Super Case II transport": "swelling_fast",
            }
            key = keys[label]
            reason = "the Korsmeyer-Peppas n value (" + format(n_value, ".2f") + ")"
            if key == "swelling_fast" and curve_now != "speeding up":
                key = "swelling"
                reason = reason + " and the fact that your release is not speeding up"
            return key, reason
    name = best["Model"]
    if name in BY_MODEL:
        return BY_MODEL[name], "the best-fitting model (" + name + ")"
    if b_value is not None:
        if b_value <= 0.75:
            key = "diffusion"
        elif b_value < 1:
            key = "mixed"
        else:
            key = "complex"
        return key, "the Weibull b value (" + format(b_value, ".2f") + ")"
    return "dissolution", "the best-fitting model"


with tab_results:
    st.divider()
    st.header("💡 How is your drug releasing?")
    st.caption("A plain-language explanation based on your results.")

    curve_now, early_rate, late_rate, peak_rate = observed_curve(table)
    story_key, story_reason = choose_story(models, best, n_value, b_value, shape, curve_now)
    story = STORIES[story_key]
    st.success(
        "Your drug seems to be released mainly by " + story["title"]
        + ". This is based on " + story_reason + "."
    )

    st.subheader("What is happening inside the dosage form?")
    for number, step in enumerate(story["steps"], start=1):
        with st.container(border=True):
            st.markdown("**Step " + str(number) + "**")
            st.write(step)
    st.markdown("**An everyday picture:** " + story["analogy"])
    st.markdown("**Where this is usually seen:** " + story["typical"])

    st.subheader("Does this match your curve?")
    if curve_now is None:
        st.write("There is not enough data at the start and end of the curve to describe its shape.")
    else:
        if curve_now == "S-shaped":
            st.write(
                f"Your release started at about {early_rate:.2f} percent per minute, was fastest in the middle "
                f"(about {peak_rate:.2f} percent per minute) and slowed to about {late_rate:.2f} percent per minute at the end, "
                "so your curve is S-shaped."
            )
        else:
            st.write(
                f"In your data, the drug came out at about {early_rate:.2f} percent per minute at the start "
                f"and about {late_rate:.2f} percent per minute at the end, so your release is {curve_now}."
            )
        curve_expected = EXPECTED_CURVE[story_key]
        if curve_expected is None:
            st.write("This kind of mechanism can look different from one product to another, so the curve shape alone cannot confirm or rule it out.")
        elif curve_expected == curve_now:
            st.write("That matches what this mechanism usually looks like.")
        else:
            st.warning(
                f"This mechanism usually looks {curve_expected}, but your release is {curve_now}. "
                "Treat the mechanism with extra caution."
            )

    st.subheader("How sure are we?")
    notes = []
    kp_points = 0
    if n_value is not None:
        kp_points = int(models[models["Model"] == "Korsmeyer-Peppas"]["Points_used"].iloc[0])
    if len(table) < 5:
        notes.append(f"Only {len(table)} timepoints were measured. Six or more give a more reliable result.")
    if kp_points < 5:
        notes.append("There were fewer than 5 timepoints in the first 60 percent of the release, so the Korsmeyer-Peppas n value cannot be trusted much. Adding early timepoints (for example 2, 5, 10 and 15 min) would help.")
    if len(ranked) > 1:
        second_gap = best["R_squared"] - ranked.loc[1, "R_squared"]
        if second_gap < 0.01:
            notes.append(f"{ranked.loc[1, 'Model']} fits almost as well as {best['Model']}, so another mechanism is possible.")
    model_story = BY_MODEL.get(best["Model"])
    if model_story is not None and model_story != story_key:
        notes.append(
            f"The best-fitting model ({best['Model']}) points to {STORIES[model_story]['title']}, "
            f"while the mechanism above came from {story_reason}. These clues are close neighbours, so keep both in mind."
        )
    if best["R_squared"] < 0.90:
        notes.append("No model fits closely (R² below 0.90).")
    if notes:
        for note in notes:
            st.markdown("- " + note)
    else:
        st.write("The results hang together well: the fit is close, there are enough timepoints, and one model clearly fits best.")
    st.caption("This explanation comes from curve fitting. It suggests a mechanism but does not prove it. To confirm it, you could measure how the tablet swells and erodes, look at it under a microscope, or test how the release changes with the medium.")


# ==========================================================
# REPLICATES: MEAN, SD AND CV (shown in the Results tab)
# ==========================================================
def example_replicate_file():
    sample = pd.DataFrame({
        "Time_min": [5, 10, 15, 30, 45, 60],
        "V1": [0.12, 0.25, 0.38, 0.55, 0.68, 0.74],
        "V2": [0.13, 0.26, 0.37, 0.54, 0.69, 0.75],
        "V3": [0.11, 0.24, 0.39, 0.56, 0.67, 0.73],
        "V4": [0.12, 0.27, 0.38, 0.55, 0.70, 0.74],
        "V5": [0.14, 0.25, 0.36, 0.53, 0.68, 0.76],
        "V6": [0.12, 0.24, 0.40, 0.57, 0.66, 0.72],
    })
    buffer = io.BytesIO()
    sample.to_excel(buffer, index=False)
    return buffer.getvalue()


def replicate_stats(data, slope_, intercept_, volume_, sample_, dose_, dilution_):
    """Percent release of every vessel, then mean, SD and CV at each timepoint."""
    vessels = [c for c in data.columns if c != "Time_min"]
    columns = {}
    times = None
    for name in vessels:
        one = pd.DataFrame({"Time_min": data["Time_min"], "Absorbance": data[name]})
        result = calc_release(one, slope_, intercept_, volume_, sample_, dose_, dilution_)
        times = result["Time_min"].values
        columns[name] = result["Percent_Release"].values
    per_vessel = pd.DataFrame(columns)
    per_vessel.insert(0, "Time_min", times)
    values = per_vessel[vessels]
    mean = values.mean(axis=1)
    sd = values.std(axis=1, ddof=1)
    cv = (sd / mean * 100).replace([np.inf, -np.inf], np.nan)
    return per_vessel, vessels, mean, sd, cv


def show_replicates(label, data, slope_, intercept_, volume_, sample_, dose_, dilution_, color, key):
    """Show the replicate statistics and the CV check. Returns (all_pass, vessel_count)."""
    per_vessel, vessels, mean, sd, cv = replicate_stats(
        data, slope_, intercept_, volume_, sample_, dose_, dilution_
    )
    times = per_vessel["Time_min"]
    count = len(vessels)
    limits = [20 if k == 0 else 10 for k in range(len(times))]
    passed = [bool(c <= lim) if not np.isnan(c) else False for c, lim in zip(cv, limits)]

    st.subheader(label)
    c1, c2, c3 = st.columns(3)
    c1.metric("Vessels (n)", count)
    c2.metric("Highest CV", format(cv.max(), ".1f") + " %")
    c3.metric("Timepoints within the CV limit", str(sum(passed)) + " of " + str(len(passed)))

    summary_table = pd.DataFrame({
        "Time (min)": times,
        "Mean release (%)": mean.round(2),
        "SD": sd.round(2),
        "CV (%)": cv.round(1),
        "CV limit (%)": limits,
        "CV check": ["✅ Pass" if p else "❌ Fail" for p in passed],
    })
    st.dataframe(summary_table)

    fig3, ax3 = plt.subplots(figsize=(7, 4))
    for name in vessels:
        ax3.plot(times, per_vessel[name], color="#9CA3AF", linewidth=0.8, alpha=0.8)
    ax3.errorbar(times, mean, yerr=sd, fmt="o-", color=color, linewidth=2, capsize=4, label="Mean ± SD")
    ax3.set_xlabel("Time (min)")
    ax3.set_ylabel("Cumulative drug release (%)")
    ax3.set_title(label + ": mean ± SD (grey lines are single vessels)")
    ax3.grid(alpha=0.3)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend()
    st.pyplot(fig3)

    if count < 12:
        st.warning(
            f"{count} vessels were used. Regulatory use of f2 expects 12 units per product, "
            "so treat this as a screening result."
        )
    if all(passed):
        st.success("The variability is within the limits: CV is 20 percent or less at the earliest timepoint and 10 percent or less at the others.")
    else:
        st.warning("The variability is above the limit at some timepoints (CV above 20 percent at the earliest timepoint, or above 10 percent later).")
        distance = per_vessel[vessels].sub(mean, axis=0).abs().mean()
        worst = distance.idxmax()
        st.write(
            f"Vessel {worst} is furthest from the group, on average {distance.max():.1f} percentage points away. "
            "Check that vessel for a sampling, dilution or dosage form problem."
        )

    with st.expander("Release of each vessel"):
        st.dataframe(per_vessel.round(2))

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        per_vessel.to_excel(writer, sheet_name="Per_vessel", index=False)
        summary_table.to_excel(writer, sheet_name="Mean_SD_CV", index=False)
    st.download_button(
        "⬇️ Download these statistics as Excel",
        data=buffer.getvalue(),
        file_name="replicate_statistics_" + key + ".xlsx",
        key="download_stats_" + key,
    )
    return all(passed), count


with tab_results:
    st.divider()
    st.header("📈 Replicate statistics (mean, SD and CV)")
    st.caption("Upload a file with one column per vessel (for example V1 to V6) to see the spread between vessels.")

    vessel_data = raw.attrs.get("vessel_data")
    if vessel_data is not None:
        vessel_data = pd.DataFrame(vessel_data)
    dropped_times = raw.attrs.get("dropped_times", [])
    if dropped_times:
        st.warning(
            "These timepoints were left out because at least one vessel had no value: "
            + ", ".join(format(x, "g") for x in dropped_times) + " min."
        )

    if vessel_data is None or vessel_data.shape[1] - 1 < 2:
        st.info(
            "Your file has one vessel, so there is nothing to average. "
            "To use replicates, put each vessel in its own column next to Time_min. "
            "The mean of the vessels is then used for everything else in this tool."
        )
        st.download_button(
            "Download an example file with 6 vessels",
            data=example_replicate_file(),
            file_name="example_replicates.xlsx",
            key="example_replicates",
        )
    else:
        st.write(
            f"Your file has {vessel_data.shape[1] - 1} vessels. Every result in this tool, including the "
            "release models and f1 and f2, uses the mean of these vessels."
        )
        test_ok, test_count = show_replicates(
            "Test product", vessel_data, slope, intercept, volume_ml, sample_ml, dose_mg, dilution, TEAL, "test"
        )

        reference_data = None
        if ref_file is not None:
            reference_data = ref_raw.attrs.get("vessel_data")
            if reference_data is not None:
                reference_data = pd.DataFrame(reference_data)
        if reference_data is not None and reference_data.shape[1] - 1 >= 2:
            ref_ok, ref_count = show_replicates(
                "Reference product", reference_data, ref_slope, ref_intercept,
                ref_volume, ref_sample, ref_dose, ref_dilution, ORANGE, "reference"
            )
            st.subheader("Is f2 allowed for this comparison?")
            if test_ok and ref_ok and test_count >= 12 and ref_count >= 12:
                st.success("Both products have 12 or more vessels and their CV values are within the limits, so the conditions for using f2 are met.")
            else:
                st.warning("At least one condition for using f2 is not met: both products need 12 or more vessels and CV values within the limits. Treat f1 and f2 as a screening result.")


# ==========================================================
# OPTIONAL: MULTIPLE-BATCH ANALYSIS FROM ONE EXCEL WORKBOOK
# Each worksheet represents one batch and contains Time_min
# plus one or more absorbance/vessel columns.
# ==========================================================
with tab_results:
    st.divider()
    with st.expander("➕ Optional: Analyse more than one batch from an Excel workbook"):
        st.write(
            "Use this option only when you have multiple batches. "
            "Keep your usual single-file analysis above unchanged. "
            "In the Excel workbook, put each batch on a separate worksheet. "
            "Each worksheet must contain Time_min and one or more absorbance columns "
            "(for example V1, V2, V3)."
        )
        batch_file = st.file_uploader(
            "Upload multiple-batch Excel workbook",
            type=["xlsx"],
            key="multiple_batch_workbook",
        )

        if batch_file is not None:
            try:
                batch_excel = pd.ExcelFile(batch_file)
                if len(batch_excel.sheet_names) < 2:
                    st.warning(
                        "This workbook has only one worksheet. Add a separate worksheet "
                        "for each batch, or continue using the normal single-file upload."
                    )
                else:
                    batch_results = []
                    batch_profiles = {}
                    batch_models = {}

                    for sheet_name in batch_excel.sheet_names:
                        batch_raw = pd.read_excel(batch_excel, sheet_name=sheet_name)

                        if "Time_min" not in batch_raw.columns:
                            st.warning(
                                f"Worksheet '{sheet_name}' was skipped because it has no "
                                "column named Time_min."
                            )
                            continue

                        vessel_cols = [c for c in batch_raw.columns if c != "Time_min"]
                        for col in vessel_cols:
                            batch_raw[col] = pd.to_numeric(batch_raw[col], errors="coerce")

                        vessel_cols = [c for c in vessel_cols if batch_raw[c].notna().any()] if vessel_cols else []
                        if not vessel_cols:
                            st.warning(
                                f"Worksheet '{sheet_name}' was skipped because it has no "
                                "numeric absorbance columns."
                            )
                            continue

                        # Average the vessel absorbances at each timepoint, as in the
                        # existing single-batch workflow.
                        batch_data = batch_raw[["Time_min"] + vessel_cols].copy()
                        batch_data["Time_min"] = pd.to_numeric(
                            batch_data["Time_min"], errors="coerce"
                        )
                        batch_data = batch_data.dropna(subset=["Time_min"])
                        batch_data = batch_data[
                            ~batch_data[vessel_cols].isna().all(axis=1)
                        ]
                        partial_rows = batch_data[vessel_cols].isna().any(axis=1)
                        batch_data = batch_data[~partial_rows].sort_values(
                            "Time_min"
                        ).reset_index(drop=True)

                        averaged = pd.DataFrame({
                            "Time_min": batch_data["Time_min"],
                            "Absorbance": batch_data[vessel_cols].mean(axis=1),
                        })

                        if len(averaged) < 3:
                            st.warning(
                                f"Worksheet '{sheet_name}' was skipped because it has "
                                "fewer than 3 complete timepoints."
                            )
                            continue

                        calculated = calc_release(
                            averaged, slope, intercept, volume_ml,
                            sample_ml, dose_mg, dilution
                        )
                        fitted, batch_n, batch_b = fit_models(calculated)

                        ranked_batch = fitted[
                            fitted["Model"] != "Korsmeyer-Peppas"
                        ].sort_values("R_squared", ascending=False)

                        if ranked_batch.empty:
                            st.warning(
                                f"No release models could be fitted for worksheet '{sheet_name}'."
                            )
                            continue

                        best_batch = ranked_batch.iloc[0]
                        batch_results.append({
                            "Batch": sheet_name,
                            "Vessels averaged": len(vessel_cols),
                            "Final release (%)": round(
                                float(calculated["Percent_Release"].iloc[-1]), 2
                            ),
                            "Best-fit model": best_batch["Model"],
                            "Best-fit R²": float(best_batch["R_squared"]),
                            "Korsmeyer-Peppas n": (
                                round(float(batch_n), 3)
                                if batch_n is not None else "Not calculated"
                            ),
                        })
                        batch_profiles[sheet_name] = calculated
                        batch_models[sheet_name] = fitted

                    if batch_results:
                        st.subheader("Batch-wise summary")
                        st.dataframe(
                            pd.DataFrame(batch_results),
                            use_container_width=True,
                            hide_index=True,
                        )

                        st.subheader("Compare batch dissolution profiles")
                        batch_fig, batch_ax = plt.subplots(figsize=(8, 4.5))
                        for batch_name, profile in batch_profiles.items():
                            batch_ax.plot(
                                profile["Time_min"],
                                profile["Percent_Release"],
                                marker="o",
                                linewidth=2,
                                label=batch_name,
                            )
                        batch_ax.set_xlabel("Time (min)")
                        batch_ax.set_ylabel("Cumulative drug release (%)")
                        batch_ax.set_title("Comparison of batches")
                        batch_ax.grid(alpha=0.3)
                        batch_ax.spines["top"].set_visible(False)
                        batch_ax.spines["right"].set_visible(False)
                        batch_ax.legend()
                        st.pyplot(batch_fig)

                        with st.expander("View release-model results for each batch"):
                            for batch_name, fitted in batch_models.items():
                                st.markdown(f"**{batch_name}**")
                                st.dataframe(
                                    fitted,
                                    use_container_width=True,
                                    hide_index=True,
                                )

                        st.caption(
                            "Each batch is calculated separately using the experiment "
                            "settings in the left panel. Vessel columns within a worksheet "
                            "are averaged at each timepoint, matching the existing workflow."
                        )
            except Exception as exc:
                st.error(
                    "The workbook could not be read. Check that it is a valid .xlsx file "
                    "and that each batch worksheet has Time_min plus numeric absorbance columns. "
                    f"Details: {exc}"
                )
