import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats

st.set_page_config(page_title="Release data analyzer", page_icon="📈", layout="wide")

TEAL = "#0F766E"
ORANGE = "#EA580C"


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================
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
    t = table["Time"]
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
        return float(np.interp(target, F, table["Time"]))
    return None


def read_release_file(file, as_fraction, multiple_batches=False, with_vessels=False):
    """Read release profiles in one of the four supported batch/vessel layouts."""
    try:
        if file.name.lower().endswith(".csv"):
            raw = pd.read_csv(file)
        else:
            raw = pd.read_excel(file)
    except Exception as exc:
        return None, f"Could not read the file: {exc}"

    if raw.shape[1] < 2:
        return None, "The file needs a time column followed by at least one release column."

    raw = raw.copy()
    time_col = str(raw.columns[0])
    raw = raw.rename(columns={raw.columns[0]: "Time"})
    raw.columns = ["Time"] + [str(c).strip() for c in raw.columns[1:]]
    release_cols = list(raw.columns[1:])

    groups = {}
    if multiple_batches and with_vessels:
        import re
        for col in release_cols:
            match = re.fullmatch(r"(B\d+)[-_](V\d+)", col, flags=re.IGNORECASE)
            if not match:
                return None, (
                    f"Column '{col}' does not match the required format. Use B1-V1, B1-V2, "
                    "B2-V1, B2-V2, etc."
                )
            batch = match.group(1).upper()
            groups.setdefault(batch, []).append(col)
    elif multiple_batches:
        import re
        for col in release_cols:
            if not re.fullmatch(r"B\d+", col, flags=re.IGNORECASE):
                return None, f"Column '{col}' should be named B1, B2, B3, etc."
            groups[col.upper()] = [col]
    elif with_vessels:
        import re
        for col in release_cols:
            if not re.fullmatch(r"V\d+", col, flags=re.IGNORECASE):
                return None, f"Column '{col}' should be named V1, V2, V3, etc."
        groups["Batch 1"] = release_cols
    else:
        if len(release_cols) != 1 or release_cols[0].strip().lower() != "release_percent":
            return None, "For a single batch without vessels, use exactly one release column named Release_percent."
        groups["Batch 1"] = release_cols

    batches = {}
    for batch, cols in groups.items():
        part = raw[["Time"] + cols].copy()
        for name in ["Time"] + cols:
            part[name] = pd.to_numeric(part[name], errors="coerce")
        cols = [c for c in cols if part[c].notna().any()]
        if not cols:
            return None, f"No numeric release values were found for {batch}."
        part = part[["Time"] + cols].dropna(subset=["Time"])
        part = part[~part[cols].isna().all(axis=1)]
        partial = part[cols].isna().any(axis=1)
        dropped = list(part.loc[partial, "Time"])
        part = part[~partial]
        zero_rows = part["Time"] <= 0
        part = part[~zero_rows].sort_values("Time").reset_index(drop=True)
        if as_fraction:
            part[cols] = part[cols] * 100
        batches[batch] = {
            "data": part,
            "columns": cols,
            "dropped": dropped,
            "zero_removed": int(zero_rows.sum()),
        }

    if not batches:
        return None, "No valid batch profiles were found."
    return {"batches": batches, "batch_names": list(batches)}, None


def example_file(input_mode, vessel_mode, time_unit="h"):
    """Create an example worksheet matching the selected batch/vessel layout."""
    times = [1, 2, 4, 6, 8] if time_unit == "h" else [30, 60, 120, 180, 240]
    time_col = "Time_h" if time_unit == "h" else "Time_min"
    base = [24.3, 35.3, 49.39, 59.10, 68.80]
    multiple = input_mode == "Multiple batches (same worksheet)"
    vessels = vessel_mode == "With vessels / replicates"
    data = {time_col: times}

    if multiple and vessels:
        for batch_no, offset in [(1, 0.0), (2, -2.5)]:
            for vessel_no, vessel_offset in [(1, 0.0), (2, -0.5), (3, 0.5)]:
                data[f"B{batch_no}-V{vessel_no}"] = [round(x + offset + vessel_offset, 2) for x in base]
        filename = "MultipleBatches_WithVessels.xlsx"
    elif multiple:
        for batch_no, offset in [(1, 0.0), (2, -2.5), (3, 2.0)]:
            data[f"B{batch_no}"] = [round(x + offset, 2) for x in base]
        filename = "MultipleBatches_WithoutVessels.xlsx"
    elif vessels:
        for vessel_no, offset in [(1, 0.0), (2, -0.5), (3, 0.5)]:
            data[f"V{vessel_no}"] = [round(x + offset, 2) for x in base]
        filename = "SingleBatch_WithVessels.xlsx"
    else:
        data["Release_percent"] = base
        filename = "SingleBatch_WithoutVessels.xlsx"

    buffer = io.BytesIO()
    pd.DataFrame(data).to_excel(buffer, index=False)
    return buffer.getvalue(), filename


def show_file_instructions(input_mode, vessel_mode, time_unit="h"):
    """Display the same dynamic format guide used on the main Dissolution Analyzer page."""
    multiple = input_mode == "Multiple batches (same worksheet)"
    vessels = vessel_mode == "With vessels / replicates"
    time_col = "Time_h" if time_unit == "h" else "Time_min"

    if multiple and vessels:
        expected = f"{time_col}, B1-V1, B1-V2, B1-V3, B2-V1, B2-V2, B2-V3, ..."
        filename_hint = "MultipleBatches_WithVessels.xlsx"
        instruction = "Use one worksheet for all batches. Name each column with the batch and vessel number, joined by a hyphen: B1-V1, B1-V2, B2-V1, B2-V2, and so on. Keep the same vessel numbering pattern for each batch."
        preview = pd.DataFrame({time_col: [1, 2, 4], "B1-V1": [24.3, 35.3, 49.4], "B1-V2": [23.8, 34.9, 48.8], "B1-V3": [24.8, 35.8, 50.0], "B2-V1": [21.8, 33.1, 47.4], "B2-V2": [22.1, 33.4, 47.8], "B2-V3": [22.5, 33.8, 48.2]})
    elif multiple:
        expected = f"{time_col}, B1, B2, B3, ..."
        filename_hint = "MultipleBatches_WithoutVessels.xlsx"
        instruction = "Use one worksheet for all batches. Give each batch its own column, named B1, B2, B3, and so on. Each column should contain that batch's cumulative release readings."
        preview = pd.DataFrame({time_col: [1, 2, 4], "B1": [24.3, 35.3, 49.4], "B2": [21.8, 33.1, 47.4], "B3": [27.0, 38.2, 52.0]})
    elif vessels:
        expected = f"{time_col}, V1, V2, V3, ..."
        filename_hint = "SingleBatch_WithVessels.xlsx"
        instruction = "Use one worksheet for the single batch. Give each vessel/replicate its own column, named V1, V2, V3, and so on."
        preview = pd.DataFrame({time_col: [1, 2, 4], "V1": [24.3, 35.3, 49.4], "V2": [23.8, 34.9, 48.8], "V3": [24.8, 35.8, 50.0]})
    else:
        expected = f"{time_col}, Release_percent"
        filename_hint = "SingleBatch_WithoutVessels.xlsx"
        instruction = "Use one worksheet with one cumulative release column for the single batch. Name the reading column Release_percent."
        preview = pd.DataFrame({time_col: [1, 2, 4], "Release_percent": [24.3, 35.3, 49.4]})

    with st.expander("📄 File format instructions and example", expanded=True):
        st.write(instruction)
        st.markdown(f"**Required column headings:** `{expected}`")
        st.caption(f"Suggested file name: {filename_hint} (the name is for your convenience; the column headings are what the analyzer checks).")
        st.dataframe(preview, use_container_width=True, hide_index=True)
        payload, filename = example_file(input_mode, vessel_mode, time_unit)
        st.download_button("⬇️ Download example Excel file for these selections", data=payload, file_name=filename, help="This template changes automatically when you change the batch or vessel options above.")



# ==========================================================
# PAGE HEADER AND SIDE PANEL
# ==========================================================
st.title("📈 Release Data Analyzer")
st.caption("Already have cumulative release data? Upload time and percent released. Get release models, the mechanism and f1 / f2, explained in plain language.")

st.sidebar.header("⚙️ Settings")
time_unit = st.sidebar.selectbox(
    "Time unit in your file", ["min", "h"],
    help="Used for labels. The model fits do not depend on the unit, but the rate constants do.",
)
scale = st.sidebar.selectbox(
    "Release values are given as", ["Percent (0 to 100)", "Fraction (0 to 1)"],
)
# Batch and vessel options use the same two independent choices as the main app.
shape = st.sidebar.selectbox(
    "Dosage form shape", ["Tablet (cylinder)", "Sphere", "Thin film (slab)"],
    help="Used only to read the Korsmeyer-Peppas n value, because the limits depend on shape.",
)
time_label = "Time (" + time_unit + ")"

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
multiple_batches = input_mode == "Multiple batches (same worksheet)"
with_vessels = vessel_mode == "With vessels / replicates"
show_file_instructions(input_mode, vessel_mode, time_unit)
uploaded = st.file_uploader(
    "Upload your Excel or CSV file using the selected format",
    type=["xlsx", "csv"],
    key="release_file",
)

if uploaded is None:
    st.info("Upload a file to start the release analysis.")
    st.stop()

info, problem = read_release_file(
    uploaded, scale.startswith("Fraction"), multiple_batches, with_vessels
)
if problem is not None:
    st.error(problem)
    st.stop()

batch_names = info["batch_names"]
if multiple_batches:
    st.success(f"Detected {len(batch_names)} batch(es): " + ", ".join(batch_names))
    selected_batch = st.selectbox("Select batch for detailed analysis", batch_names)
    # Compare the mean release profiles of all batches in one overview.
    overview_rows = []
    fig_batches, ax_batches = plt.subplots(figsize=(8, 4))
    for batch_name in batch_names:
        batch_info = info["batches"][batch_name]
        batch_data = batch_info["data"]
        mean_profile = batch_data[batch_info["columns"]].mean(axis=1)
        overview_rows.append({
            "Batch": batch_name,
            "Number of vessels": len(batch_info["columns"]) if with_vessels else "Not applicable",
            "Final release (%)": round(float(mean_profile.iloc[-1]), 2) if len(mean_profile) else np.nan,
            "Valid timepoints": len(batch_data),
        })
        ax_batches.plot(batch_data["Time"], mean_profile, marker="o", linewidth=2, label=batch_name)
    ax_batches.set_xlabel(time_label)
    ax_batches.set_ylabel("Cumulative drug release (%)")
    ax_batches.set_title("Batch-wise release profile comparison")
    ax_batches.grid(alpha=0.3)
    ax_batches.legend()
    st.subheader("Batch overview")
    st.dataframe(pd.DataFrame(overview_rows), use_container_width=True)
    st.pyplot(fig_batches)
else:
    selected_batch = batch_names[0]

info = info["batches"][selected_batch]
data = info["data"]
vessel_cols = info["columns"]
if info["zero_removed"] > 0:
    st.info("Rows with time zero were ignored, as is usual for release model fitting.")
if info["dropped"]:
    st.warning(
        "These timepoints were left out because at least one selected release column had no value: "
        + ", ".join(format(x, "g") for x in info["dropped"]) + "."
    )

table = pd.DataFrame({
    "Time": data["Time"],
    "Percent_Release": data[vessel_cols].mean(axis=1),
})
if len(table) < 3:
    st.error("At least 3 valid timepoints after time zero are needed for the selected batch.")
    st.stop()

models, n_value, b_value = fit_models(table)
ranked = models[models["Model"] != "Korsmeyer-Peppas"]
ranked = ranked.sort_values("R_squared", ascending=False).reset_index(drop=True)
best = ranked.loc[0]

last_t = table["Time"].iloc[-1]
last_F = table["Percent_Release"].iloc[-1]
t50 = time_to_percent(table, 50)

F = table["Percent_Release"]
if F.max() > 105:
    st.warning("Release above 100 percent is not physically possible. Check your values, or check whether they are fractions (0 to 1) instead of percent.")
if not F.is_monotonic_increasing:
    st.warning("The release goes down between some timepoints. Check for typing errors or sampling problems.")

# ---------- Summary cards ----------
st.subheader("Summary")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Released at " + format(last_t, "g") + " " + time_unit, format(last_F, ".1f") + " %")
m2.metric("Time to 50 percent", format(t50, ".1f") + " " + time_unit if t50 is not None else "Not reached")
m3.metric("Best-fit model", best["Model"])
m4.metric("Fit quality (R²)", format(best["R_squared"], ".3f"))

summary = f"After {last_t:g} {time_unit}, {last_F:.1f} percent of the drug was released."
if t50 is not None:
    summary += f" Half of it (50 percent) was out by about {t50:.1f} {time_unit}."
summary += f" The release pattern fits the {best['Model']} model best."
if best["R_squared"] < 0.90:
    summary += " No model fits well, so treat the model result with caution."
st.info(summary)

# ==========================================================
# TEXTS FOR THE EXPLANATIONS
# ==========================================================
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
    ("Cumulative release", "The total percent of the dose that has dissolved up to each timepoint."),
    ("Replicate (vessel)", "One dissolution vessel. Running 6 or 12 vessels shows how much results vary."),
    ("Release model", "A simple equation that describes the shape of the curve. Comparing models hints at how the drug leaves the dosage form."),
    ("R² (R squared)", "How closely your points follow a model, from 0 to 1. Closer to 1 is a better match."),
    ("n value (Korsmeyer-Peppas)", "A number that hints at the release mechanism: diffusion, swelling and erosion, or a mix."),
    ("b value (Weibull)", "A shape number for the curve. It also hints at the release mechanism."),
    ("SD and CV", "SD shows how spread out the vessels are. CV is the SD as a percentage of the mean."),
    ("f1 (difference factor)", "The percentage difference between two profiles. 0 to 15 is accepted."),
    ("f2 (similarity factor)", "How similar two profiles are. 50 to 100 is accepted, and 100 means identical."),
]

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
    t = table["Time"]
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


def replicate_summary(data, columns):
    """Mean, SD and CV at each timepoint, and the CV check."""
    values = data[columns]
    mean = values.mean(axis=1)
    sd = values.std(axis=1, ddof=1)
    cv = (sd / mean * 100).replace([np.inf, -np.inf], np.nan)
    limits = [20 if k == 0 else 10 for k in range(len(mean))]
    passed = [bool(c <= lim) if not np.isnan(c) else False for c, lim in zip(cv, limits)]
    return mean, sd, cv, limits, passed


def show_replicates(label, data, columns, color, unit, key):
    """Show mean, SD, CV, the graph and the CV check. Returns (all_pass, vessel_count)."""
    mean, sd, cv, limits, passed = replicate_summary(data, columns)
    times = data["Time"]
    count = len(columns)

    st.subheader(label)
    c1, c2, c3 = st.columns(3)
    c1.metric("Vessels (n)", count)
    c2.metric("Highest CV", format(cv.max(), ".1f") + " %")
    c3.metric("Timepoints within the CV limit", str(sum(passed)) + " of " + str(len(passed)))

    summary_table = pd.DataFrame({
        "Time (" + unit + ")": times,
        "Mean release (%)": mean.round(2),
        "SD": sd.round(2),
        "CV (%)": cv.round(1),
        "CV limit (%)": limits,
        "CV check": ["✅ Pass" if p else "❌ Fail" for p in passed],
    })
    st.dataframe(summary_table)

    fig3, ax3 = plt.subplots(figsize=(7, 4))
    for name in columns:
        ax3.plot(times, data[name], color="#9CA3AF", linewidth=0.8, alpha=0.8)
    ax3.errorbar(times, mean, yerr=sd, fmt="o-", color=color, linewidth=2, capsize=4, label="Mean ± SD")
    ax3.set_xlabel("Time (" + unit + ")")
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
        distance = data[columns].sub(mean, axis=0).abs().mean()
        worst = distance.idxmax()
        st.write(
            f"Column {worst} is furthest from the group, on average {distance.max():.1f} percentage points away. "
            "Check that vessel for a sampling, dilution or dosage form problem."
        )
    return all(passed), count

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
    st.subheader("Release profile")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(table["Time"], F, marker="o", color=TEAL, linewidth=2)
    ax.set_xlabel(time_label)
    ax.set_ylabel("Cumulative drug release (%)")
    ax.set_title("Release profile")
    ax.set_ylim(0, max(105, F.max() + 5))
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    st.pyplot(fig)

    st.subheader("Data used")
    display = data.copy()
    display["Mean release (%)"] = F.round(3)
    display = display.rename(columns={"Time": time_label}).round(3)
    st.dataframe(display)
    st.caption(
        f"Detailed results shown for {selected_batch}. "
        + ("The mean of its vessel columns is used for model fitting." if with_vessels else "This batch has one release profile.")
    )

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        display.to_excel(writer, sheet_name="Release", index=False)
        models.to_excel(writer, sheet_name="Models", index=False)
    st.download_button(
        "⬇️ Download results as Excel",
        data=buffer.getvalue(),
        file_name="release_data_results.xlsx",
    )

    # ---------- How is the drug releasing? ----------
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
                f"Your release started at about {early_rate:.2f} percent per {time_unit}, was fastest in the middle "
                f"(about {peak_rate:.2f} percent per {time_unit}) and slowed to about {late_rate:.2f} percent per {time_unit} at the end, "
                "so your curve is S-shaped."
            )
        else:
            st.write(
                f"In your data, the drug came out at about {early_rate:.2f} percent per {time_unit} at the start "
                f"and about {late_rate:.2f} percent per {time_unit} at the end, so your release is {curve_now}."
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
        notes.append(f"Only {len(table)} timepoints were used. Six or more give a more reliable result.")
    if kp_points < 5:
        notes.append("There were fewer than 5 timepoints in the first 60 percent of the release, so the Korsmeyer-Peppas n value cannot be trusted much. Early timepoints would help.")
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

    # ---------- Replicates ----------
    if with_vessels and len(vessel_cols) >= 2:
        st.divider()
        st.header("📈 Replicate statistics (mean, SD and CV)")
        test_ok, test_count = show_replicates("Test product", data, vessel_cols, TEAL, time_unit, "test")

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
                    st.warning(f"Only {pts} points were at or below 60 percent release, so the n value is not reliable.")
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

    st.caption("These labels come from curve fitting. They support a mechanism but do not prove it.")

# ---------- TAB 3: EXPLAINED SIMPLY ----------
with tab_explain:
    st.subheader("What did this page do with my file?")
    with st.container(border=True):
        st.markdown("**Step 1: reading your file**")
        st.write(
            ("The first column was used as time. " +
            ("The remaining columns were grouped by batch and vessel." if multiple_batches and with_vessels else
             "Each batch column was analysed separately." if multiple_batches else
             "The remaining columns were treated as vessels." if with_vessels else
             "The second column was used as the release profile.") + " " +
            "Empty rows, text entries and time-zero rows were ignored.")
        )
    with st.container(border=True):
        st.markdown("**Step 2: one profile**")
        if with_vessels:
            st.write(f"You gave {len(vessel_cols)} vessel columns for {selected_batch}, so their mean at each timepoint was used.")
        elif multiple_batches:
            st.write(f"You selected {selected_batch}; its release column was used as the profile.")
        else:
            st.write("You gave one release column, so it was used as the profile.")
    with st.container(border=True):
        st.markdown("**Step 3: fitting the models**")
        st.write(
            "Each model is arranged so that, if it is the right one, your data forms a straight line. "
            "The page fits that line and reports R², which shows how straight it is."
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
    st.caption("The file you uploaded at the top is the TEST product. Add the REFERENCE product here, in the same format, with the same time unit.")

    ref_file = st.file_uploader(
        "Upload the REFERENCE file (first column = time, other columns = cumulative release)",
        type=["xlsx", "csv"],
        key="release_reference_file",
    )

    if ref_file is None:
        st.info("Upload the reference file to calculate f1 and f2. Both files need the same timepoints.")
    else:
        ref_info, ref_problem = read_release_file(
            ref_file, scale.startswith("Fraction"), multiple_batches, with_vessels
        )
        if ref_problem is not None:
            st.error(ref_problem)
        else:
            ref_batch_names = ref_info["batch_names"]
            if multiple_batches:
                default_ref = selected_batch if selected_batch in ref_batch_names else ref_batch_names[0]
                ref_batch = st.selectbox(
                    "Select reference batch to compare with " + selected_batch,
                    ref_batch_names,
                    index=ref_batch_names.index(default_ref),
                )
            else:
                ref_batch = ref_batch_names[0]
            ref_batch_info = ref_info["batches"][ref_batch]
            ref_data = ref_batch_info["data"]
            ref_cols = ref_batch_info["columns"]
            ref = pd.DataFrame({
                "Time": ref_data["Time"],
                "Percent_Release": ref_data[ref_cols].mean(axis=1),
            })

            compare = ref.merge(table, on="Time", suffixes=("_ref", "_test"))
            compare = compare.rename(
                columns={"Percent_Release_ref": "Reference_%", "Percent_Release_test": "Test_%"}
            )

            # Rule: keep only ONE point after both products pass 85 percent
            both85 = (compare["Reference_%"] >= 85) & (compare["Test_%"] >= 85)
            if both85.any():
                first_both = int(np.argmax(both85.values))
                compare = compare.iloc[: first_both + 1].reset_index(drop=True)

            if len(compare) < 3:
                st.warning(
                    "Fewer than 3 matching timepoints are available, so f1 and f2 cannot be calculated. "
                    "Both files need the same timepoints, at least 3 of them after time zero."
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
                ax2.plot(ref["Time"], ref["Percent_Release"], marker="o", color=ORANGE, linewidth=2, label="Reference")
                ax2.plot(table["Time"], F, marker="s", color=TEAL, linewidth=2, label="Test")
                ax2.set_xlabel(time_label)
                ax2.set_ylabel("Cumulative drug release (%)")
                ax2.set_title("Reference vs test")
                ax2.grid(alpha=0.3)
                ax2.spines["top"].set_visible(False)
                ax2.spines["right"].set_visible(False)
                ax2.legend()
                st.pyplot(fig2)

                with st.expander("Show the calculation step by step"):
                    table_show = pd.DataFrame({
                        time_label: compare["Time"],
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

                if with_vessels and len(vessel_cols) >= 2 and len(ref_cols) >= 2:
                    ref_ok, ref_count = show_replicates(
                        "Reference product", ref_data, ref_cols, ORANGE, time_unit, "reference"
                    )
                    st.subheader("Is f2 allowed for this comparison?")
                    if test_ok and ref_ok and test_count >= 12 and ref_count >= 12:
                        st.success("Both products have 12 or more vessels and their CV values are within the limits, so the conditions for using f2 are met.")
                    else:
                        st.warning("At least one condition for using f2 is not met: both products need 12 or more vessels and CV values within the limits. Treat f1 and f2 as a screening result.")
                else:
                    st.info(
                        "Regulatory use normally requires 12 units per product and CV limits (20 percent or less at the earliest timepoint, "
                        "10 percent or less later). Give each product one column per vessel to have the tool check this."
                    )