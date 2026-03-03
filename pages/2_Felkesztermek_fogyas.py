import io
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# =================================================
# SEGÉDFÜGGVÉNYEK
# =================================================

@st.cache_data
def load_and_prepare(file_bytes, file_name):
    """Fájl betöltése – PRODUCT, QTY (negatív = fogyás), DATE"""
    if file_name.endswith(".xlsx"):
        df = pd.read_excel(file_bytes)
    else:
        df = pd.read_csv(file_bytes)
    df.columns = [c.strip() for c in df.columns]
    missing = {"PRODUCT", "QTY", "DATE"} - set(df.columns)
    if missing:
        return None, f"Hiányzó oszlopok: {', '.join(missing)}"
    df["DATE"] = pd.to_datetime(df["DATE"])
    df = df[df["QTY"] < 0].copy()
    df["QTY_ABS"] = df["QTY"].abs()
    return df, None


@st.cache_data
def filter_population(df, product, start_year):
    start_date = pd.Timestamp(f"{start_year}-01-01")
    return df[(df["PRODUCT"] == product) & (df["DATE"] >= start_date)].copy()


@st.cache_data
def compute_daily_consumption(df):
    """Napi aggregáció – hiányzó napok nullával töltve."""
    daily = df.groupby(df["DATE"].dt.date)["QTY_ABS"].sum()
    daily.index = pd.to_datetime(daily.index)
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(full_idx, fill_value=0.0)


def get_sample(pop_df, use_full, sample_size):
    if use_full:
        return pop_df
    n = min(int(sample_size), len(pop_df))
    return pop_df.sample(n)


def calculate_eoq(annual_demand, order_cost, holding_cost):
    """EOQ = sqrt(2·D·S / H)"""
    if annual_demand <= 0 or order_cost <= 0 or holding_cost <= 0:
        return 0.0
    return float(np.sqrt((2.0 * annual_demand * order_cost) / holding_cost))


def calculate_rop(avg_daily, std_daily, lead_time, service_level):
    """ROP = d̄·LT + z_α·σ_d·√LT"""
    z = norm.ppf(service_level)
    return float(avg_daily * lead_time + z * std_daily * np.sqrt(lead_time))


@st.cache_data
def simulate_inventory_fast(demand_tuple, eoq, rop, lead_time, initial_stock):
    """(s, Q) készletpolitika – on_order flag megakadályozza a halmozódó rendeléseket."""
    demand    = np.asarray(demand_tuple, dtype=float)
    n         = len(demand)
    inventory = np.empty(n)
    arrivals  = np.zeros(n + lead_time + 1)
    stock     = float(initial_stock)
    on_order  = False
    orders    = 0  # ✅ új

    for i in range(n):
        stock += arrivals[i]
        if arrivals[i] > 0:
            on_order = False

        stock -= demand[i]
        inventory[i] = stock

        if stock <= rop and not on_order:
            arrivals[i + lead_time] += eoq
            on_order = True
            orders += 1  # ✅ pontos számlálás

    return inventory, orders


@st.cache_data
def monte_carlo_simulation(demand_tuple, eoq, rop, lead_time, initial_stock,
                            sim_days, n_runs):
    """Bootstrap Monte Carlo – véletlenszerű seed, normáleloszlás nélkül."""
    demand_hist = np.asarray(demand_tuple, dtype=float)
    rng   = np.random.default_rng()
    paths = np.empty((n_runs, sim_days))

    for i in range(n_runs):
        future = rng.choice(demand_hist, size=sim_days, replace=True)

        # ✅ mivel a szimuláció már (inventory, orders)-t ad vissza
        inv_path, _ = simulate_inventory_fast(
            tuple(future.tolist()), eoq, rop, lead_time, initial_stock
        )

        paths[i] = inv_path

    return paths


def build_export_sheets(stats, eoq, rop, lead_time, service_level,
                         order_cost, holding_cost, annual_demand,
                         inv, daily_demand, order_events,
                         mc_paths=None, mc_days=None):

    z = norm.ppf(service_level)
    safety_stock = z * stats["Szórás"] * np.sqrt(lead_time)

    summary_df = pd.DataFrame({
        "Mutató": [
            "Éves felhasználás (D)", "Napi átlag felhasználás (d̄)",
            "Napi szórás (σ_d, ddof=1)", "Medián napi felhasználás",
            "CV (szórás / átlag)", "Szolgáltatási szint (α)", "z-érték",
            "Átfutási idő – nap (LT)", "Átállítási ktg. (S)",
            "Készlettartási ktg./év (H)", "EOQ – optimális tételméret",
            "Biztonsági készlet (SS = z·σ·√LT)", "ROP – újragyártási pont",
            "Célszint (ROP + EOQ)", "Szimuláció – hiányos napok",
            "Szimuláció – átlagos készlet", "Szimuláció – max készlet",
            "Szimuláció – min készlet", "Szimuláció – becsült sorozatok",
        ],
        "Érték": [
            round(annual_demand, 2),
            round(stats["Átlag"], 4),
            round(stats["Szórás"], 4),
            round(stats["Medián"], 4),
            round(stats["Szórás"] / stats["Átlag"], 4) if stats["Átlag"] > 0 else 0,
            f"{service_level:.0%}",
            round(z, 4),
            lead_time,
            order_cost,
            holding_cost,
            round(eoq, 2),
            round(safety_stock, 2),
            round(rop, 2),
            round(rop + eoq, 2),
            int(np.sum(inv < 0)),
            round(float(np.mean(inv)), 2),
            round(float(np.max(inv)), 2),
            round(float(np.min(inv)), 2),
            int(order_events),
        ],
    })

    # ⬇️ Csak az Összefoglaló lap marad
    return {"Összefoglaló": summary_df}


def to_excel_bytes(sheets_dict):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for sheet_name, df in sheets_dict.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    return buf.getvalue()


# =================================================
# STREAMLIT FELÜLET
# =================================================

st.title("🏭 Félkésztermék fogyás – EOQ / ROP / Monte Carlo")
st.caption("Input: PRODUCT · QTY (negatív fogyás) · DATE")

uploaded_file = st.file_uploader("Excel vagy CSV feltöltése", ["xlsx", "csv"])
if uploaded_file is None:
    st.stop()

df, err = load_and_prepare(uploaded_file.read(), uploaded_file.name)
if err:
    st.error(f"❌ {err}")
    st.stop()

products = sorted(df["PRODUCT"].dropna().unique())

# =================================================
# ELMÉLETI KITEKINTŐ – azonos a vevői rendelés oldallal
# =================================================

with st.expander("📚 Elméleti háttér – EOQ és ROP", expanded=False):
    tab_eoq, tab_rop, tab_ss, tab_limit = st.tabs([
        "EOQ – rendelési mennyiség",
        "ROP – újrarendelési pont",
        "Biztonsági készlet & szolgáltatási szint",
        "Modellek korlátai"
    ])

    with tab_eoq:
        st.markdown("""
### Economic Order Quantity (EOQ)

Az EOQ-modell célja a **teljes éves készletezési költség minimalizálása**.
A teljes költség két, egymással ellentétesen mozgó összetevőből áll:

| Költségelem | Ha sokat rendelsz egyszerre | Ha keveset rendelsz egyszerre |
|---|---|---|
| **Rendelési költség** | alacsony (kevés megrendelés/év) | magas (sok megrendelés/év) |
| **Készlettartási ktg.** | magas (nagy átlagkészlet) | alacsony (kis átlagkészlet) |

A két görbe metszéspontjában van a **minimum összköltség** – ez az EOQ.
""")
        st.latex(r"TC(Q) = \frac{D}{Q} \cdot S + \frac{Q}{2} \cdot H")
        st.latex(r"EOQ = Q^* = \sqrt{\frac{2 \cdot D \cdot S}{H}}")
        st.markdown("""
**Jelölések:**

- **D** – éves kereslet (darab/év)
- **S** – egy rendelés fix költsége (adminisztráció, szállítás, stb.)
- **H** – egy egység éves tárolási költsége (tőkelekötés, raktár, biztosítás, elavulás)
- **Q** – rendelési mennyiség (ezt optimalizáljuk)

**Hogyan értelmezd az eredményt?**

Az EOQ azt mondja meg, hogy *mekkora tételben* érdemes rendelni. Ha pl. EOQ = 500,
akkor optimális esetben mindig 500 darabos rendeléseket adj fel – sem 200-at
(túl sok a rendelési adminisztráció), sem 1 000-et (túl sok a raktáron fekvő készlet).

**Amit az EOQ NEM old meg:**
- Nem mondja meg, *mikor* kell rendelni → erre való a ROP
- Nem veszi figyelembe a keresletingadozást → erre való a biztonsági készlet
- Feltételezi az egyenletes keresletet és az állandó átfutási időt
""")

    with tab_rop:
        st.markdown("""
### Reorder Point (ROP) – Újrarendelési pont

A ROP azt a **készletszintet** jelöli, amelynél el kell indítani egy új rendelést,
hogy az **átfutási idő** alatt ne fogyjon el az áru.

Az alapgondolat egyszerű: ha tudjuk, hogy egy rendelés teljesítéséhez *LT* nap kell,
akkor *LT* nappal korábban kell rendelni – vagyis amikor a készlet épp akkora,
amennyit az átfutási idő alatt el fogunk fogyasztani.
""")
        st.latex(r"ROP = \bar{d} \cdot LT + SS")
        st.latex(r"SS = z_{\alpha} \cdot \sigma_d \cdot \sqrt{LT}")
        st.markdown("""
**Jelölések:**

- **d̄** – átlagos napi kereslet
- **LT** – átfutási idő napokban (Lead Time)
- **SS** – biztonsági készlet (Safety Stock)
- **z_α** – a választott szolgáltatási szinthez tartozó standard normális kvantyil
- **σ_d** – napi kereslet szórása

**Hogyan működik a gyakorlatban?**

Képzeld el, hogy minden nap figyeled a raktárkészletet.
Amint a készlet eléri (vagy átlépi lefelé) a ROP szintet,
azonnal feladasz egy EOQ méretű rendelést.
A rendelés *LT* nap múlva érkezik meg – addigra (ha a biztonsági készlet elegendő)
nem fogsz elfogytani.

**Kapcsolat az EOQ-val:**

Az EOQ és a ROP együtt alkotják az ún. **(s, Q) készletpolitikát**:
- **s** = ROP (az újrarendelési szint)
- **Q** = EOQ (a rendelési mennyiség)

Ez az egyik legelterjedtebb klasszikus készletgazdálkodási módszer.
""")

    with tab_ss:
        st.markdown("""
### Biztonsági készlet és szolgáltatási szint

A kereslet és az átfutási idő a valóságban **sosem teljesen kiszámítható**.
A biztonsági készlet (Safety Stock) azt a puffert jelenti, amely a váratlan
ingadozásokat absorbeálja.

**Szolgáltatási szint (Service Level, α)**

A szolgáltatási szint azt fejezi ki, hogy a rendelési ciklusok hány százalékában
szeretnénk *elkerülni* a készlethiányt.

| Szolgáltatási szint | z érték | Mit jelent? |
|---|---|---|
| 80% | 0,84 | 5-ből 1 ciklusban előfordulhat hiány |
| 90% | 1,28 | 10-ből 1 ciklusban előfordulhat hiány |
| 95% | 1,65 | 20-ból 1 ciklusban előfordulhat hiány |
| 99% | 2,33 | 100-ból 1 ciklusban előfordulhat hiány |

**Magasabb szolgáltatási szint = nagyobb biztonsági készlet = nagyobb tőkelekötés.**
Ez a klasszikus *kiszolgálási szint vs. készletköltség* kompromisszum.

**Fontos feltevés:** a modell normáleloszlást feltételez a napi keresletre.
Ha a kereslet erősen ferde vagy multimodális, a Monte Carlo szimuláció
pontosabb képet adhat a tényleges kockázatokról.
""")

    with tab_limit:
        st.markdown("""
### A klasszikus modellek korlátai

Az EOQ és a ROP modell **számos egyszerűsítő feltevésen** alapul.
Érdemes tisztában lenni ezekkel, mielőtt termelési vagy beszerzési döntéseket
hozol rájuk alapozva.

**Az EOQ feltételezi:**
- Állandó, egyenletes kereslet (nincs szezonalitás, trend)
- Állandó rendelési és tartási költség
- Azonnali vagy ismert, fix átfutási idő
- Nincs mennyiségi kedvezmény (töréspont-alapú árazás)
- Nincs készlethiány-megengedés (backorder)

**A ROP feltételezi:**
- A napi kereslet normáleloszlást követ
- Az átfutási idő determinisztikus (vagy szintén normálisan szórt)
- Egymástól független rendelési ciklusok

**Mit tehetünk a korlátok kezelésére?**

- **Szezonalitás esetén:** dinamikus EOQ, időszakos újraszámítás
- **Bizonytalan átfutási időnél:** kiterjesztett SS-képlet (σ_LT beépítése)
- **Mennyiségi kedvezménynél:** töréspont-EOQ elemzés
- **Nem normális keresletnél:** Monte Carlo szimuláció (ld. alább)

A Monte Carlo modul ebben az alkalmazásban pontosan ezt a hiányosságot pótolja:
a múltbeli tényleges keresleti adatokból bootstrap-mintavétellel generál
jövőbeli pályákat, így **nem kell normáleloszlást feltételezni**.
""")

# =================================================
# RENDELÉSI AJÁNLÓ
# =================================================

st.subheader("🛒 Gyártási / feltöltési ajánló")

_has_sim = st.session_state.get("sim_ready", False)
_eoq = st.session_state.get("eoq")
_rop = st.session_state.get("rop")
_avg = st.session_state.get("stats", {}).get("Átlag")

ra_col1, ra_col2 = st.columns([1, 2])

with ra_col1:
    current_stock = st.number_input(
        "📦 Jelenlegi félkésztermék készlet (egység)",
        min_value=0, value=int(_rop or 0), step=1,
        help="Add meg az aktuális félkésztermék raktárkészletet."
    )

with ra_col2:
    if not _has_sim:
        st.info("ℹ️ Futtasd le az alap szimulációt, hogy az ajánlás a tényleges EOQ/ROP értékeken alapuljon.")
    else:
        target_level = _rop + _eoq
        rop_order    = max(0.0, target_level - current_stock)
        days_left    = (current_stock / _avg) if (_avg and _avg > 0) else float("inf")

        if current_stock <= 0:
            urgency_label = "🔴 AZONNALI GYÁRTÁS SZÜKSÉGES – készlethiány!"
        elif current_stock <= _rop:
            urgency_label = "🟠 GYÁRTÁS INDÍTANDÓ – ROP szint alatt"
        elif current_stock <= _rop * 1.5:
            urgency_label = "🟡 HAMAROSAN GYÁRTANI KELL"
        else:
            urgency_label = "🟢 Készlet rendben – még nem kell gyártani"

        st.markdown(f"**Állapot:** {urgency_label}")
        a1, a2, a3 = st.columns(3)
        a1.metric("Jelenlegi készlet", f"{current_stock:,.0f}",
                  delta=f"ROP: {_rop:,.0f}",
                  delta_color="inverse" if current_stock <= _rop else "normal")
        a2.metric("Becsült napok száma",
                  f"{days_left:.0f} nap" if days_left != float("inf") else "–",
                  help="Meddig elég a félkésztermék az átlagos napi felhasználás alapján.")
        a3.metric("Célszint (ROP + EOQ)", f"{target_level:,.0f}",
                  help="Ideális feltöltési szint: ennyi kellene a raktárban egy gyártás után.")

        st.divider()
        b1, b2 = st.columns(2)
        with b1:
            st.markdown("##### 📐 EOQ-alapú ajánlás")
            st.markdown(
                f"Gyárts **{_eoq:,.0f} egységet** – "
                "ez az összköltséget minimalizáló tételméret, "
                "függetlenül a jelenlegi készletszinttől."
            )
            if current_stock <= _rop:
                st.success(f"✅ Gyártás javasolt: **{_eoq:,.0f} db**")
            else:
                st.info(f"📋 Következő sorozat mérete: **{_eoq:,.0f} db**")
        with b2:
            st.markdown("##### 🎯 ROP-alapú ajánlás")
            if rop_order <= 0:
                st.info(
                    f"Nincs szükség gyártásra – a készlet "
                    f"({current_stock:,.0f}) már eléri a célszintet ({target_level:,.0f})."
                )
            else:
                st.markdown(
                    f"Gyárts **{rop_order:,.0f} egységet** – "
                    f"ennyivel töltöd fel a készletet a célszintre "
                    f"({current_stock:,.0f} → {target_level:,.0f})."
                )
                if current_stock <= _rop:
                    st.success(f"✅ Gyártás javasolt: **{rop_order:,.0f} db**")
                else:
                    st.info(f"📋 Feltöltéshez szükséges: **{rop_order:,.0f} db**")

        with st.expander("ℹ️ Miben különbözik a két ajánlás?"):
            st.markdown(f"""
| | EOQ-alapú | ROP-alapú |
|---|---|---|
| **Gyártott mennyiség** | mindig {_eoq:,.0f} db | {rop_order:,.0f} db (most) |
| **Logika** | összköltség minimuma | célszintig feltöltés |
| **Mikor változik?** | csak ha D, S vagy H változik | minden alkalommal, a pillanatnyi készlet alapján |
| **Előnye** | kiszámítható, optimális | rugalmas, helyzetfüggő |
| **Hátránya** | nem veszi figyelembe az aktuális szintet | nem feltétlenül optimális összköltség |

**Ökölszabály:** ha a jelenlegi készlet közel van a ROP-hoz, az EOQ-ajánlást kövesd.
Ha nagy az eltérés a célszinttől, érdemes a ROP-alapú mennyiséget gyártani.
            """)

st.divider()

# =================================================
# PARAMÉTEREK – st.form
# =================================================

with st.form("params_form"):
    st.subheader("⚙️ Paraméterek")
    col1, col2, col3 = st.columns(3)

    with col1:
        selected_product = st.selectbox("🏭 Félkésztermék", products)
        start_year = st.number_input(
            "Adatok kezdő éve", min_value=2000,
            max_value=pd.Timestamp.now().year, value=2021,
        )
        use_full = st.checkbox("Teljes sokaság", value=True)
        sample_size = st.number_input(
            "Mintaméret (ha nem teljes)", min_value=1, value=200, disabled=use_full,
        )

    with col2:
        service_level = st.slider("Szolgáltatási szint", 0.80, 0.99, 0.95, step=0.01)
        order_cost    = st.number_input("Átállítási / indítási ktg. (S)", value=50.0, min_value=0.01)
        holding_cost  = st.number_input("Készlettartási ktg. (H/év)", value=5.0, min_value=0.01)

    with col3:
        lead_time = st.number_input("Gyártási átfutási idő (nap)", min_value=1, value=5)

    run_base = st.form_submit_button("🚀 Alap szimuláció futtatása", use_container_width=True)

# =================================================
# SZÁMÍTÁS
# =================================================

if run_base:
    pop_df = filter_population(df, selected_product, start_year)
    if pop_df.empty:
        st.warning("Nincs adat erre a termékre és időszakra.")
        st.stop()

    sample_df    = get_sample(pop_df, use_full, int(sample_size))
    daily_demand = compute_daily_consumption(sample_df)

    n_days = len(daily_demand)
    total_demand = float(daily_demand.sum())

    # ✅ HELYES ÉVESÍTÉS
    annual_demand = total_demand * (365.0 / n_days) if n_days > 0 else 0.0

    avg_d = float(daily_demand.mean())
    std_d = float(daily_demand.std(ddof=1)) if n_days > 1 else 0.0

    eoq         = calculate_eoq(annual_demand, order_cost, holding_cost)
    rop         = calculate_rop(avg_d, std_d, lead_time, service_level)
    start_stock = float(rop + eoq)

    stats = {
        "Átlag":           avg_d,
        "Szórás":          std_d,
        "Minimum":         float(daily_demand.min()),
        "Maximum":         float(daily_demand.max()),
        "Medián":          float(daily_demand.median()),
        "5% percentilis":  float(daily_demand.quantile(0.05)),
        "95% percentilis": float(daily_demand.quantile(0.95)),
    }

    st.session_state.update({
        "sim_ready":     True,
        "daily_demand":  daily_demand,
        "eoq":           eoq,
        "rop":           rop,
        "start_stock":   start_stock,
        "stats":         stats,
        "lead_time":     lead_time,
        "service_level": service_level,
        "order_cost":    order_cost,
        "holding_cost":  holding_cost,
        "annual_demand": annual_demand,
        "sample_df_len": len(sample_df),
        "use_full":      use_full,
        "product_name":  selected_product,
        "mc_paths":      None,
        "mc_days":       None,
    })

# =================================================
# EREDMÉNY – paraméterek és grafikon egy nézetben
# =================================================

if st.session_state.get("sim_ready"):
    daily_demand  = st.session_state["daily_demand"]
    eoq           = st.session_state["eoq"]
    rop           = st.session_state["rop"]
    start_stock   = st.session_state["start_stock"]
    stats         = st.session_state["stats"]
    lead_time     = st.session_state["lead_time"]
    service_level = st.session_state["service_level"]
    order_cost    = st.session_state["order_cost"]
    holding_cost  = st.session_state["holding_cost"]
    annual_demand = st.session_state["annual_demand"]
    avg_d         = stats["Átlag"]
    std_d         = stats["Szórás"]
    z = norm.ppf(service_level)
    safety_stock = z * std_d * np.sqrt(lead_time)

    st.caption(
        f"🏭 **{st.session_state['product_name']}** | "
        f"Tranzakciók: **{st.session_state['sample_df_len']}** "
        f"({'teljes sokaság' if st.session_state['use_full'] else 'minta'})"
    )

    # --- Fő metrikák ---
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("EOQ",                     f"{eoq:,.1f}")
    m2.metric("ROP",                     f"{rop:,.1f}")
    m3.metric("Biztonsági készlet (SS)", f"{safety_stock:,.1f}")
    m4.metric("Éves felhasználás",       f"{annual_demand:,.0f}")
    m5.metric("Napi átlag",              f"{avg_d:,.2f}")

    with st.expander("📊 Részletes statisztika", expanded=False):
        stat_cols = st.columns(len(stats))
        for col, (k, v) in zip(stat_cols, stats.items()):
            col.metric(k, f"{v:,.2f}")
        st.markdown("""
- **Átlag / Szórás** → ROP és biztonsági készlet alapja
- **Medián** → kiugróktól kevésbé torzított középérték
- **Percentilisek** → a normál keresleti sáv határai
        """)

    # --- Validációk ---
    warnings_list = []
    cv = std_d / avg_d if avg_d > 0 else 0
    if cv > 0.5:
        warnings_list.append(
            f"⚠️ **Magas keresletingadozás** (CV = {cv:.2f}): a szórás az átlag >50%-a. "
            "Az EOQ/ROP normáleloszlást feltételez – a Monte Carlo pontosabb képet adhat."
        )
    if safety_stock < 0:
        warnings_list.append(
            f"⚠️ **Negatív biztonsági készlet** ({safety_stock:,.1f}): "
            "a ROP kisebb, mint az átlagos átfutási idei fogyás. "
            "Ellenőrizd a szolgáltatási szint és az átfutási idő értékét."
        )
    if eoq > annual_demand * 0.5:
        warnings_list.append(
            f"⚠️ **Nagyon nagy EOQ** ({eoq:,.0f} vs. éves felhasználás {annual_demand:,.0f}): "
            "az optimális tételméret az éves felhasználás >50%-a. "
            "Ellenőrizd az átállítási és készlettartási költség arányát."
        )
    if len(daily_demand) < 30:
        warnings_list.append(
            f"⚠️ **Kevés historikus nap** ({len(daily_demand)} nap): "
            "az átlag és szórás becslése megbízhatatlan lehet."
        )
    zero_pct = float((daily_demand == 0).sum()) / len(daily_demand) * 100
    if zero_pct > 30:
        warnings_list.append(
            f"⚠️ **Sok nulla-felhasználásos nap** ({zero_pct:.0f}%): "
            "a kereslet valószínűleg nem normálisan eloszlott. "
            "A Monte Carlo bootstrap módszer jobban kezeli ezt az esetet."
        )

    if warnings_list:
        with st.expander("🔍 Validációs figyelmeztetések", expanded=True):
            for w in warnings_list:
                st.warning(w)
    else:
        st.success("✅ Validáció rendben – a paraméterek konzisztensek.")

    # ------------------------------------------------------------------
    # GRAFIKON + STATISZTIKA EGYMÁS MELLETT
    # ------------------------------------------------------------------
    st.subheader("📈 Alap (s, Q) készletpolitika")

    inv, order_events = simulate_inventory_fast(
    tuple(daily_demand.values.tolist()), eoq, rop, int(lead_time), start_stock
    )
    st.session_state["inv"] = inv

    stockouts    = int(np.sum(inv < 0))
    max_stock    = float(np.max(inv))
    min_stock    = float(np.min(inv))
    avg_stock    = float(np.mean(inv))

    fig, axes = plt.subplots(2, 1, figsize=(11, 5),
                             gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    fig.suptitle("(s, Q) készletpolitika – félkésztermék gyártási felhasználás alapján",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.plot(daily_demand.index, inv, lw=1.3, color="#2563eb",
            label="Készletszint", zorder=3)
    ax.axhline(rop,       ls="--", color="red",    lw=1.8,
               label=f"ROP = {rop:,.0f}  (újragyártási pont)", zorder=4)
    ax.axhline(avg_stock, ls=":",  color="orange", lw=1.4,
               label=f"Átlagos készlet = {avg_stock:,.0f}", zorder=4)
    ax.axhline(0,         ls=":",  color="black",  lw=0.9, zorder=4)
    ax.fill_between(daily_demand.index, inv, rop,
                    where=(inv > rop), alpha=0.07, color="#2563eb", label="Biztonsági zóna")
    ax.fill_between(daily_demand.index, inv, 0,
                    where=(inv < 0),  alpha=0.35, color="red",     label="Hiányos időszak")

    idx_max = daily_demand.index[int(np.argmax(inv))]
    idx_min = daily_demand.index[int(np.argmin(inv))]
    ax.annotate(f"Max: {max_stock:,.0f}", xy=(idx_max, max_stock),
                xytext=(10, 8), textcoords="offset points", fontsize=8, color="#1d4ed8",
                arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.8))
    if min_stock < 0:
        ax.annotate(f"Min: {min_stock:,.0f}", xy=(idx_min, min_stock),
                    xytext=(10, -14), textcoords="offset points", fontsize=8, color="red",
                    arrowprops=dict(arrowstyle="->", color="red", lw=0.8))

    ax.set_ylabel("Készletszint [egység]", fontsize=10)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.grid(True, alpha=0.25)

    ax2 = axes[1]
    ax2.bar(daily_demand.index, daily_demand.values,
            color="#94a3b8", width=1, alpha=0.75, label="Napi felhasználás")
    ax2.axhline(avg_d, ls="--", color="#475569", lw=1,
                label=f"Átlagos napi felhasználás = {avg_d:,.1f}")
    ax2.set_ylabel("Napi felhasználás", fontsize=9)
    ax2.set_xlabel("Dátum", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    st.pyplot(fig)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Hiányos napok",           f"{stockouts}",
              delta=None if stockouts == 0 else f"{stockouts} nap", delta_color="inverse")
    s2.metric("Max készletszint",         f"{max_stock:,.0f}")
    s3.metric("Átlagos készletszint",     f"{avg_stock:,.0f}")
    s4.metric("Becsült gyártási sorozat", f"{order_events}")

    # =================================================
    # MONTE CARLO
    # =================================================

    st.divider()
    st.subheader("🎲 Monte Carlo előretekintő szimuláció")

    with st.expander("📚 Elméleti háttér – Monte Carlo módszer", expanded=False):
        st.markdown("""
### Miért Monte Carlo?

A klasszikus EOQ/ROP modell **determinisztikus**: adott paraméterekből egyetlen
eredményt számol. A valóságban azonban a kereslet véletlenszerű – és a normáleloszlás
feltételezése sem mindig teljesül (gondolj szezonális csúcsokra, promóciókra,
vagy hosszú „csendes" időszakokra).

A Monte Carlo szimuláció **nem egyetlen jövőt próbál megjósolni**, hanem
**sok lehetséges jövőt generál** a múltbeli adatokból, és megmutatja,
hogy az egyes forgatókönyvek milyen valószínűséggel fordulnak elő.

### Hogyan működik – bootstrap mintavétel

1. A múltbeli napi keresletekből **véletlenszerűen húzunk vissza** (visszatevéssel)
   annyi értéket, ahány napra előre tekintünk.
2. Ezzel egy lehetséges jövőbeli keresleti sorozatot kapunk.
3. Erre lefuttatjuk ugyanazt az EOQ/ROP politikát.
4. Az egész folyamatot **n-szer megismételjük** (pl. 300-szor).

Ez a módszer **nem feltételez normáleloszlást** – a múltbeli adatok empirikus
eloszlása közvetlenül beépül a szimulációba.

### Mit mutat az eredmény?

| Görbe / Mutató | Jelentés |
|---|---|
| Középső vonal | Várható (átlagos) készletszint |
| P25–P75 sáv | A „tipikus" forgatókönyvek közepe (interkvartilis tartomány) |
| P10–P90 sáv | Szélesebb bizonytalansági tartomány |
| Készlethiány % | Az összes futtatás hány %-ában fordult elő negatív készlet |

### Mire használható a gyakorlatban?

- **Kockázatbecslés:** „Mekkora eséllyel fogunk elfogytani a következő 6 hónapban?"
- **Paraméter-érzékenység:** Mi történik, ha növelem a biztonsági készletet vagy csökkentem az átfutási időt?
- **Szolgáltatási szint validálása:** A választott ROP valóban hozza a kívánt kiszolgálási szintet?

Ez **döntéstámogató eszköz**, nem determinisztikus előrejelzés.
        """)

    with st.form("mc_form"):
        mc_col1, mc_col2 = st.columns(2)
        with mc_col1:
            mc_days_input = st.number_input("Előretekintés (nap)", 30, 365, 180, step=30)
        with mc_col2:
            mc_runs_input = st.number_input("Futások száma", 50, 1000, 300, step=50)
        run_mc = st.form_submit_button("🎲 Monte Carlo futtatása", use_container_width=True)

    if run_mc:
        with st.spinner(f"Monte Carlo fut ({int(mc_runs_input)} iteráció)..."):
            mc = monte_carlo_simulation(
                tuple(daily_demand.values.tolist()),
                eoq, rop, int(lead_time), start_stock,
                int(mc_days_input), int(mc_runs_input)
            )
        st.session_state["mc_paths"]    = mc
        st.session_state["mc_days"]     = int(mc_days_input)
        st.session_state["mc_runs_val"] = int(mc_runs_input)

    mc          = st.session_state.get("mc_paths")
    mc_days_val = st.session_state.get("mc_days")
    mc_runs_val = st.session_state.get("mc_runs_val", 300)

    if mc is not None:
        mean_path     = mc.mean(axis=0)
        p10           = np.percentile(mc, 10, axis=0)
        p25           = np.percentile(mc, 25, axis=0)
        p75           = np.percentile(mc, 75, axis=0)
        p90           = np.percentile(mc, 90, axis=0)
        stockout_prob = float(np.mean(np.any(mc < 0, axis=1)) * 100)

        c1, c2, c3 = st.columns(3)
        c1.metric("Készlethiány valószínűsége", f"{stockout_prob:.2f}%",
                  delta_color="inverse",
                  delta=("⚠️ Magas kockázat" if stockout_prob > 10 else "✅ Alacsony kockázat"))
        c2.metric("Átlagos záró készlet",       f"{mean_path[-1]:,.0f}")
        c3.metric("P10 záró készlet",           f"{p10[-1]:,.0f}",
                  help="Az esetek 90%-ában a záró készlet ennél magasabb lesz.")

        first_stockout_day = next((i for i, v in enumerate(p10) if v < 0), None)

        fig, axes = plt.subplots(2, 1, figsize=(11, 5),
                                 gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
        fig.suptitle(
            f"Monte Carlo szimuláció – {mc_runs_val} futtatás, {mc_days_val} nap előretekintés",
            fontsize=13, fontweight="bold"
        )

        ax = axes[0]
        days_arr = np.arange(mc_days_val)
        ax.fill_between(days_arr, p10, p90, alpha=0.18, color="#2563eb",
                        label="P10–P90 (80%-os bizonytalansági sáv)")
        ax.fill_between(days_arr, p25, p75, alpha=0.32, color="#2563eb",
                        label="P25–P75 (interkvartilis sáv)")
        ax.plot(days_arr, mean_path, color="#1d4ed8", lw=2.2,
                label="Várható készletszint (átlag)")
        ax.plot(days_arr, p10, color="#7c3aed", lw=1, ls="--",
                label="P10 – pesszimista pálya")
        ax.plot(days_arr, p90, color="#059669", lw=1, ls="--",
                label="P90 – optimista pálya")
        ax.axhline(rop, ls="--", color="red", lw=1.8,
                   label=f"ROP = {rop:,.0f}  (újragyártási pont)")
        ax.axhline(0,   ls=":",  color="black", lw=0.9,
                   label="Nullkészlet (hiányhatár)")
        ax.fill_between(days_arr, p10, 0, where=(p10 < 0),
                        alpha=0.25, color="red", label="Kockázati zóna (P10 < 0)")

        if first_stockout_day is not None:
            ax.axvline(first_stockout_day, ls=":", color="#dc2626", lw=1.2)
            ax.annotate(
                f"{first_stockout_day}. nap:\nP10 eléri a\nnullkészletet",
                xy=(first_stockout_day, 0),
                xytext=(first_stockout_day + max(3, mc_days_val * 0.03),
                        p90[first_stockout_day] * 0.5),
                fontsize=8, color="#dc2626",
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.8)
            )

        ax.annotate(f"Várható záró: {mean_path[-1]:,.0f}",
                    xy=(mc_days_val - 1, mean_path[-1]),
                    xytext=(-60, 10), textcoords="offset points",
                    fontsize=8, color="#1d4ed8",
                    arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.8))

        ax.set_ylabel("Készletszint [egység]", fontsize=10)
        ax.legend(fontsize=7.5, ncol=2, loc="upper right")
        ax.grid(True, alpha=0.25)

        daily_stockout_prob = (mc < 0).mean(axis=0) * 100
        ax2 = axes[1]
        ax2.fill_between(days_arr, daily_stockout_prob, alpha=0.6, color="#f87171")
        ax2.plot(days_arr, daily_stockout_prob, color="#dc2626", lw=1)
        ax2.axhline(5,  ls=":", color="orange", lw=1, label="5% küszöb")
        ax2.axhline(10, ls=":", color="red",    lw=1, label="10% küszöb")
        ax2.set_ylabel("Készlethiány\nvalószínűsége [%]", fontsize=9)
        ax2.set_xlabel("Nap (előretekintés)", fontsize=10)
        ax2.set_ylim(0, max(daily_stockout_prob.max() * 1.15, 12))
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.2)

        plt.tight_layout()
        st.pyplot(fig)

    # =================================================
    # EXCEL EXPORT
    # =================================================

st.divider()
st.subheader("📥 Excel export")

inv_export = st.session_state.get("inv")
order_events_export = order_events if "order_events" in locals() else 0

sheets = build_export_sheets(
    stats=stats,
    eoq=eoq,
    rop=rop,
    lead_time=int(lead_time),
    service_level=service_level,
    order_cost=order_cost,
    holding_cost=holding_cost,
    annual_demand=annual_demand,
    inv=inv_export,
    daily_demand=daily_demand,
    order_events=order_events_export,
    mc_paths=st.session_state.get("mc_paths"),
    mc_days=st.session_state.get("mc_days"),
)

product_slug = st.session_state["product_name"][:30].replace(" ", "_").replace("/", "-")

st.download_button(
    label="⬇️ Letöltés Excel formátumban",
    data=to_excel_bytes(sheets),
    file_name=f"felkesz_{product_slug}.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    use_container_width=True,
)

st.caption(f"Munkalapok: {' · '.join(sheets.keys())}")