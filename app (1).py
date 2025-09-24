
import streamlit as st
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from datetime import datetime, timedelta
import base64
from numpy.polynomial import Polynomial

st.set_page_config(layout="wide", page_title="Latin Countries Historical Regression Explorer")

st.title("Latin Countries Historical Regression Explorer (10th-grade friendly)")
st.markdown("""
This app fetches real historical data (World Bank & OurWorldInData where available) for **Brazil, Mexico, and Argentina**.
You can choose a category (population, life expectancy, GDP per capita, etc.), fit a polynomial regression (degree ≥ 3), analyze the function (max/min, increasing/decreasing intervals, fastest change), extrapolate, and compare countries.  
*Notes:* some indicators don't have full 70-year coverage for all countries; the app will only show countries with sufficient data for the selected category.
""")

# -------------------- Indicator mappings --------------------
INDICATORS = {
    "Population": {"code":"SP.POP.TOTL", "source":"World Bank", "units":"people"},
    "Life expectancy": {"code":"SP.DYN.LE00.IN", "source":"World Bank", "units":"years"},
    "Birth rate": {"code":"SP.DYN.CBRT.IN", "source":"World Bank", "units":"births per 1000 people"},
    "Average income (GDP per capita, current US$)": {"code":"NY.GDP.PCAP.CD", "source":"World Bank", "units":"US$ per person"},
    "Unemployment rate": {"code":"SL.UEM.TOTL.ZS", "source":"World Bank", "units":"% of labor force"},
    "Net migration (immigration minus emigration)": {"code":"SM.POP.NETM", "source":"World Bank", "units":"net migrants"},
    "Murder rate (intentional homicides per 100k)": {"code":"VC.IHR.PSRC.P5", "source":"World Bank/UNODC", "units":"per 100,000 people"},
    "Average years of schooling (adults 25+)": {"code":"OWID_AVG_SCHOOLING", "source":"Our World in Data", "units":"years"}
}

COUNTRIES = {
    "Brazil":"BRA",
    "Mexico":"MEX",
    "Argentina":"ARG"
}

# Utility: fetch World Bank data
def fetch_wb(country_code, indicator_code, start_year=1955, end_year=None):
    if end_year is None:
        end_year = datetime.now().year
    url = f"http://api.worldbank.org/v2/country/{country_code}/indicator/{indicator_code}?date={start_year}:{end_year}&format=json&per_page=2000"
    r = requests.get(url, timeout=30)
    if r.status_code != 200:
        return None
    data = r.json()
    if not isinstance(data, list) or len(data) < 2:
        return None
    records = data[1]
    rows = []
    for rec in records:
        year = rec.get("date")
        value = rec.get("value")
        if value is not None:
            try:
                rows.append({"year":int(year), "value":float(value)})
            except:
                pass
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    return df

# Utility: fetch OWID average years of schooling CSV (fallback)
def fetch_owid_avg_schooling(country_name):
    # OurWorldInData provides a CSV; we'll attempt to fetch a commonly-hosted CSV
    csv_url = "https://ourworldindata.org/grapher/average-years-of-schooling.csv"
    try:
        r = requests.get(csv_url, timeout=30)
        df = pd.read_csv(BytesIO(r.content))
        if country_name in df.columns:
            tmp = df[['Year', country_name]].dropna().rename(columns={'Year':'year', country_name:'value'})
            tmp['year'] = tmp['year'].astype(int)
            return tmp.sort_values('year').reset_index(drop=True)
        else:
            # try country mapping
            # some countries may have slightly different names; try best-effort substring match
            cols = [c for c in df.columns if country_name in c]
            if cols:
                tmp = df[['Year', cols[0]]].dropna().rename(columns={'Year':'year', cols[0]:'value'})
                tmp['year'] = tmp['year'].astype(int)
                return tmp.sort_values('year').reset_index(drop=True)
    except Exception as e:
        return None
    return None

# Fetch data for a chosen category and country list
@st.cache_data(show_spinner=False)
def get_data_for_category(category, countries):
    start_year = 1955
    end_year = datetime.now().year
    result = {}
    for c in countries:
        code = COUNTRIES[c]
        ind = INDICATORS[category]
        if ind['source'] == "World Bank":
            df = fetch_wb(code, ind['code'], start_year, end_year)
        else:
            df = fetch_owid_avg_schooling(c)
        # Only keep if at least 40 data points (rough heuristic for "sufficient")
        if df is None or len(df) < 30:
            # mark insufficient
            result[c] = None
        else:
            result[c] = df
    return result

# -------------------- UI --------------------
category = st.selectbox("Select data category", list(INDICATORS.keys()))
available_countries = list(COUNTRIES.keys())
selected_countries = st.multiselect("Select country/countries (you can compare multiple)", available_countries, default=["Brazil"])

# Fetch data
with st.spinner("Fetching data..."):
    data_by_country = get_data_for_category(category, selected_countries)

# Show which countries lack sufficient data
insufficient = [c for c,v in data_by_country.items() if v is None]
if insufficient:
    st.warning(f"The following selected countries do not have enough reliable data (≥30 points) for **{category}** and were excluded: {', '.join(insufficient)}")

# Filter countries with data
good_countries = [c for c in selected_countries if data_by_country.get(c) is not None]
if not good_countries:
    st.stop()

# Show editable table for the first selected good country (user can switch via selectbox)
country_to_edit = st.selectbox("Choose country to view/edit raw data table (editable). Changes affect analysis for that country only in this session.", good_countries)
df_edit = data_by_country[country_to_edit].copy()
st.markdown("**Raw data (editable)** — edit numbers or years directly, then press 'Apply edits' to re-run regression for that country.")
edited = st.data_editor(df_edit, num_rows="dynamic", use_container_width=True)
apply_edits = st.button("Apply edits to selected country")

if apply_edits:
    # validate edited dataframe
    try:
        edited = edited.dropna(subset=['year','value'])
        edited['year'] = edited['year'].astype(int)
        edited['value'] = edited['value'].astype(float)
        edited = edited.sort_values('year').reset_index(drop=True)
        data_by_country[country_to_edit] = edited.copy()
        st.success("Edits applied.")
    except Exception as e:
        st.error("Could not apply edits — check that 'year' are integers and 'value' are numbers.")

# Regression settings
degree = st.slider("Polynomial degree (>=3)", min_value=3, max_value=8, value=3)
step = st.slider("Plot increment (years between plotted points)", min_value=1, max_value=10, value=1)
extrapolate_years = st.number_input("Extrapolate into the future (years)", min_value=0, max_value=50, value=0)
show_extrapolated = extrapolate_years > 0
interpolate_or_extrapolate = st.radio("Find a value by year?", options=["No", "Interpolate/Extrapolate a value"])
interp_year_input = None
if interpolate_or_extrapolate == "Interpolate/Extrapolate a value":
    interp_year_input = st.number_input("Year to evaluate the model at (can be outside data range)", value=datetime.now().year+1)

# Average rate of change calculator
st.markdown("### Average rate of change between two years (using the model)")
aroc_years = st.columns(3)
with aroc_years[0]:
    aroc_country = st.selectbox("Country for AROC", good_countries, key="aroc_country")
with aroc_years[1]:
    aroc_y1 = st.number_input("Start year", value=int(data_by_country[aroc_country]['year'].min()))
with aroc_years[2]:
    aroc_y2 = st.number_input("End year", value=int(data_by_country[aroc_country]['year'].max()))

# Fit and plot
st.markdown("---")
st.header("Regression plot & analysis")

fig, ax = plt.subplots(figsize=(10,5))
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
legend_entries = []

analysis_text = []

for i, country in enumerate(good_countries):
    df = data_by_country[country].copy()
    years = df['year'].values.astype(float)
    values = df['value'].values.astype(float)
    # Fit polynomial on year normalized to reduce numerical issues
    x_mean = years.mean()
    x_std = years.std() if years.std() != 0 else 1.0
    x_norm = (years - x_mean)/x_std
    coeffs = np.polyfit(x_norm, values, deg=degree)
    p = np.poly1d(coeffs)
    # Build plotting x domain (including extrapolation)
    year_min = int(years.min())
    year_max = int(years.max())
    domain_max = year_max + (extrapolate_years if show_extrapolated else 0)
    xs = np.arange(year_min, domain_max+1, step)
    xs_norm = (xs - x_mean)/x_std
    ys = p(xs_norm)
    # separate extrapolated portion
    if show_extrapolated:
        split_at = year_max
        xs_fit = xs[xs<=split_at]
        ys_fit = ys[xs<=split_at]
        xs_extra = xs[xs>split_at]
        ys_extra = ys[xs>split_at]
    else:
        xs_fit = xs; ys_fit = ys; xs_extra = np.array([]); ys_extra = np.array([])
    color = colors[i % len(colors)]
    ax.scatter(years, values, label=f"{country} data", alpha=0.6)
    ax.plot(xs_fit, ys_fit, color=color, linewidth=2, label=f"{country} fit")
    if show_extrapolated and len(xs_extra)>0:
        ax.plot(xs_extra, ys_extra, color=color, linestyle='--', linewidth=2, label=f"{country} extrapolation")
    legend_entries.append(country)
    # Equation display (in original year units)
    # Convert polynomial in normalized x back to polynomial in year: p((x - x_mean)/x_std) => compute coefficients in year units
    # Use Polynomial class for conversion: p_norm(t) where t=(x - x_mean)/x_std => substitute to get poly in x
    poly_norm = Polynomial(coeffs[::-1])  # Polynomial expects coeffs from lowest to highest
    # Build polynomial q(x) = poly_norm((x - x_mean)/x_std)
    # Use polynomial change of variable by building powers
    # We'll compute coefficients of q(x) up to degree
    deg = degree
    # Evaluate coefficients by expanding
    # q(x) = sum_{k=0..deg} a_k * ((x - m)/s)^k = sum a_k / s^k * (x - m)^k
    # expand (x - m)^k using binomial theorem
    q_coefs = np.zeros(deg+1)
    for k in range(deg+1):
        a_k = poly_norm.coef[k] if k < len(poly_norm.coef) else 0.0
        for j in range(k+1):
            binom = np.math.comb(k, j)
            q_coefs[j] += a_k * ( (-x_mean)**(k-j) ) * binom / (x_std**k)
    # q_coefs now are coefficients for x^j (j from 0..deg)
    # Format equation string
    terms = []
    for power, ccoef in enumerate(q_coefs):
        if abs(ccoef) < 1e-12:
            continue
        c = ccoef
        if power == 0:
            terms.append(f"{c:.6g}")
        elif power == 1:
            terms.append(f"{c:.6g}·x")
        else:
            terms.append(f"{c:.6g}·x^{power}")
    equation = " + ".join(terms[::-1])  # highest power first
    st.markdown(f"**{country} model equation (approx):**  {equation}")

    # Function analysis: compute derivative polynomial coefficients (in x-year units)
    # q_coefs[j] corresponds to x^j. derivative r(x) coefficients:
    deriv_coefs = np.array([j * q_coefs[j] for j in range(1, len(q_coefs))])  # for x^{j-1}
    # find critical points (roots of derivative)
    if len(deriv_coefs) >= 1:
        crit_roots = np.roots(deriv_coefs[::-1])  # numpy expects highest to lowest
        # filter real roots
        crit_real = [r.real for r in crit_roots if abs(r.imag) < 1e-6]
    else:
        crit_real = []
    # evaluate second derivative to classify
    second_coef = np.array([j*(j-1)*q_coefs[j] for j in range(2, len(q_coefs))]) if len(q_coefs)>2 else np.array([])
    local_extrema = []
    for r in crit_real:
        if year_min-5 <= r <= domain_max+5:  # keep those near domain
            val = np.polyval(q_coefs[::-1], r)
            # second derivative at r:
            if len(second_coef)>0:
                sec_val = np.polyval(second_coef[::-1], r)
            else:
                sec_val = 0.0
            typ = "inflection"
            if sec_val > 0:
                typ = "local minimum"
            elif sec_val < 0:
                typ = "local maximum"
            local_extrema.append((r, val, typ))
    # increasing/decreasing intervals: sample derivative over dense grid
    sample_x = np.linspace(year_min, domain_max, 1000)
    deriv_vals = np.polyval(deriv_coefs[::-1], sample_x) if len(deriv_coefs)>0 else np.zeros_like(sample_x)
    inc_intervals = []
    dec_intervals = []
    state = None
    start = sample_x[0]
    for xi, dv in zip(sample_x, deriv_vals):
        cur = dv > 0
        if state is None:
            state = cur
            start = xi
        elif cur != state:
            end = xi
            if state:
                inc_intervals.append((start, end))
            else:
                dec_intervals.append((start, end))
            state = cur
            start = xi
    # append final interval
    end = sample_x[-1]
    if state:
        inc_intervals.append((start, end))
    else:
        dec_intervals.append((start, end))
    # fastest increasing/decreasing: find max/min of derivative within data domain
    max_d_idx = np.argmax(deriv_vals)
    min_d_idx = np.argmin(deriv_vals)
    fastest_increase_year = sample_x[max_d_idx]
    fastest_decrease_year = sample_x[min_d_idx]
    fastest_increase_rate = deriv_vals[max_d_idx]
    fastest_decrease_rate = deriv_vals[min_d_idx]
    # Domain and range (approx from data & model on data domain)
    model_vals_on_data_domain = np.polyval(q_coefs[::-1], np.linspace(year_min, year_max, 200))
    domain_desc = f"[{year_min}, {year_max}] (years of observed data)"
    range_desc = f"[{model_vals_on_data_domain.min():.3g}, {model_vals_on_data_domain.max():.3g}] ({INDICATORS[category]['units']}) (model-predicted within observed years)"
    # add analysis text block
    analysis_text.append(f"### Analysis for {country}\n")
    # Local extrema listing
    if local_extrema:
        for r, val, typ in local_extrema:
            # convert decimal year to date string approx
            yr = r
            year_int = int(np.floor(yr))
            frac = yr - year_int
            approx_date = datetime(year_int,1,1) + timedelta(days=int(frac*365))
            analysis_text.append(f"The {category.lower()} of {country} reached a {typ} on {approx_date.strftime('%m/%d/%Y')}. The {category.lower()} was approximately {val:.3g} {INDICATORS[category]['units']}.")
    else:
        analysis_text.append(f"No clear local extrema found inside the approximate domain for {country}.")
    # increasing/decreasing summary
    inc_str = "; ".join([f"{int(a)}–{int(b)}" for a,b in inc_intervals]) if inc_intervals else "none found"
    dec_str = "; ".join([f"{int(a)}–{int(b)}" for a,b in dec_intervals]) if dec_intervals else "none found"
    analysis_text.append(f"The {category.lower()} was increasing (model) roughly on: {inc_str}.")
    analysis_text.append(f"The {category.lower()} was decreasing (model) roughly on: {dec_str}.")
    # fastest rates
    analysis_text.append(f"The {category.lower()} was growing fastest around {int(fastest_increase_year)} at a rate of about {fastest_increase_rate:.3g} {INDICATORS[category]['units']}/year. Conversely, it decreased fastest around {int(fastest_decrease_year)} at about {fastest_decrease_rate:.3g} {INDICATORS[category]['units']}/year.")
    # extrapolation prediction (if requested): show value for future year beyond dataset
    if interp_year_input is not None and country == country_to_edit:
        y_val = np.polyval(q_coefs[::-1], interp_year_input)
        analysis_text.append(f"Model evaluation for {country} at year {int(interp_year_input)}: {y_val:.3g} {INDICATORS[category]['units']} (this is an interpolation/extrapolation depending on whether year is inside data range).")
    # average rate of change calculation for AROC
    if country == aroc_country:
        # build a function evaluator
        def eval_model(y):
            return np.polyval(q_coefs[::-1], y)
        try:
            f1 = eval_model(aroc_y1); f2 = eval_model(aroc_y2)
            aroc = (f2 - f1) / (aroc_y2 - aroc_y1) if (aroc_y2 != aroc_y1) else np.nan
            analysis_text.append(f"Average rate of change for {country} from {int(aroc_y1)} to {int(aroc_y2)} is {aroc:.6g} {INDICATORS[category]['units']}/year (model-based).")
        except Exception as e:
            analysis_text.append("Could not compute AROC for selected years.")
    # provide conjectures (simple, grade-10 friendly)
    # Pick notable historical windows by checking large year-to-year percent changes in observed data
    pct_changes = pd.Series(values).pct_change().abs().sort_values(ascending=False)
    if not pct_changes.empty:
        top_idx = pct_changes.index[0]
        top_year = int(years[top_idx])
        analysis_text.append(f"Significant changes observed around {top_year}. Possible causes (conjectures): economic crises, political changes, policy reforms, or regional events (this is a conjecture; verify with historical sources).")
    st.write("---")

ax.set_xlabel("Year")
ax.set_ylabel(f"{category} ({INDICATORS[category]['units']})")
ax.legend()
st.pyplot(fig)

# Print analysis text
st.header("Function analysis & commentary (10th-grade friendly)")
for t in analysis_text:
    st.write(t)

# Provide downloadable files: current raw data and a printer-friendly report
st.markdown("---")
st.header("Downloads & Printer-friendly report")
# CSVs for each country
for country in good_countries:
    csv = data_by_country[country].to_csv(index=False).encode('utf-8')
    b64 = base64.b64encode(csv).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{country}_{category.replace(" ","_")}.csv">Download raw data CSV for {country}</a>'
    st.markdown(href, unsafe_allow_html=True)

# Create a simple printer-friendly report (HTML)
report_html = "<html><body>"
report_html += f"<h1>Report: {category}</h1>"
for country in good_countries:
    report_html += f"<h2>{country}</h2>"
    report_html += data_by_country[country].to_html(index=False)
report_html += "</body></html>"
b = report_html.encode('utf-8')
b64 = base64.b64encode(b).decode()
st.markdown(f'<a href="data:text/html;base64,{b64}" download="report_{category.replace(" ","_")}.html">Download printer-friendly HTML report</a>', unsafe_allow_html=True)

st.markdown("**Notes & limitations:** The app uses World Bank and Our World In Data series when available. Some indicators have gaps. Polynomial extrapolation beyond the data may be unreliable — treat long-term predictions cautiously.")

# Footer: show requirements file download
requirements_txt = "streamlit\npandas\nnumpy\nmatplotlib\nscipy\nrequests\n"
req_b = requirements_txt.encode('utf-8')
req_b64 = base64.b64encode(req_b).decode()
st.markdown(f'<a href="data:text/plain;base64,{req_b64}" download="requirements">Download requirements file</a>', unsafe_allow_html=True)
