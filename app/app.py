"""Staff screen: risk group and product offer for one customer."""
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from risk_screen import CITY_PROVINCE, assess, example_form_values, load_examples

st.set_page_config(
    page_title="Bank Product Risk Analysis | Customer Risk Assessment",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="auto",
)

DEFAULTS = {
    "age": 36,
    "gender": "Male",
    "city": "Karachi",
    "occupation": "Salaried",
    "years_with_bank": 5,
    "account_type": "Saving",
    "tax_status": "Filer",
    "monthly_income_pkr": 100_000.0,
    "monthly_spending_pkr": 70_000.0,
    "income_regularity": 0.92,
    "avg_balance": 300_000.0,
    "min_balance": 120_000.0,
    "monthly_installment_pkr": 0.0,
    "n_late_fees": 0,
    "n_late_installments": 0,
    "n_bill_payments": 9,
    "digital_share": 0.60,
    "has_credit_card": False,
    "has_personal_loan": False,
    "has_car_financing": False,
    "has_home_finance": False,
    "has_term_deposit": False,
}

RISK_COLOR = {"Low": "#167448", "Medium": "#925500", "High": "#B42318"}
OFFER_TONE = {
    "Standard offer": ("#E8F6EE", "#167448"),
    "Limited offer only": ("#FFF6E0", "#8A5A00"),
    "No new financing": ("#FDECEC", "#B42318"),
}


def init_state():
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def current_values():
    return {key: st.session_state[key] for key in DEFAULTS}


def rupees(amount):
    return f"Rs {amount:,.0f}"


def income_caption(share):
    months = int(round(share * 12))
    if months >= 11:
        meaning = "Salary or other income lands almost every month."
    elif months >= 8:
        meaning = "Income lands in most months."
    elif months >= 5:
        meaning = "Income is uneven — it skips several months."
    else:
        meaning = "Income often does not arrive."
    return f"{meaning} About {months} of the last 12 months."


def payment_caption(share):
    percent = int(round(share * 100))
    if percent >= 70:
        meaning = "They mostly pay on the mobile app or a shop card machine."
    elif percent >= 40:
        meaning = "They mix the app or card machine with cash and ATM."
    else:
        meaning = "They mostly use cash, an ATM, or the branch counter."
    return (
        f"{meaning} About {percent}% of payments are on the app or a card machine. "
        "The rest are cash, ATM or branch."
    )


def debt_caption(income, installment):
    if income <= 0:
        return "Enter monthly income first. The installment is judged against that income."
    share = installment / income
    if share >= 0.5:
        meaning = "This is on or above the 50% line, so new financing should stop."
    elif share >= 0.35:
        meaning = "This is getting heavy. Only a small new facility, if any."
    elif share > 0:
        meaning = "This is still under the 50% line."
    else:
        meaning = "They are not paying an installment right now."
    return f"Installments are {share:.0%} of income. {meaning}"


def score_chart(scores):
    frame = pd.DataFrame(
        {"Group": ["Low", "Medium", "High"], "Score": [scores[name] for name in ("Low", "Medium", "High")]}
    )
    colors = alt.Scale(
        domain=["Low", "Medium", "High"],
        range=[RISK_COLOR["Low"], RISK_COLOR["Medium"], RISK_COLOR["High"]],
    )
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=8, height=22)
        .encode(
            x=alt.X("Score:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("Group:N", sort=["Low", "Medium", "High"], title=None),
            color=alt.Color("Group:N", scale=colors, legend=None),
            tooltip=[alt.Tooltip("Group:N"), alt.Tooltip("Score:Q", format=".0%")],
        )
        .properties(height=150, title="Model score by risk group")
    )


def debt_chart(debt_burden):
    shown = min(float(debt_burden), 1.2)
    domain_end = max(0.8, shown)
    frame = pd.DataFrame({"share": [shown], "actual": [debt_burden]})
    track = pd.DataFrame({"share": [domain_end]})
    line = pd.DataFrame({"line": [0.5]})
    axis = alt.X(
        "share:Q",
        title="Share of monthly income",
        scale=alt.Scale(domain=[0, domain_end]),
        axis=alt.Axis(format="%"),
    )
    background = alt.Chart(track).mark_bar(color="#EEF2F6", size=36).encode(x=axis)
    bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=8, color="#2457D6", size=36)
        .encode(x=axis, tooltip=[alt.Tooltip("actual:Q", title="Installments", format=".0%")])
    )
    rule = alt.Chart(line).mark_rule(color="#B42318", strokeDash=[6, 4], strokeWidth=2).encode(x="line:Q")
    line_text = alt.Chart(line).mark_text(dy=-16, color="#B42318").encode(x="line:Q", text=alt.value("50% line"))
    return (background + bars + rule + line_text).properties(height=90, title="Installment burden")


def reason_chart(reasons):
    strongest = max(effect for _, effect in reasons)
    frame = pd.DataFrame(
        {
            "Factor": [label for label, _ in reasons],
            "Strength": [effect / strongest for _, effect in reasons],
        }
    )
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=8, color="#2457D6", height=18)
        .encode(
            x=alt.X("Strength:Q", title=None, axis=alt.Axis(labels=False, ticks=False), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y(
                "Factor:N",
                sort="-x",
                title=None,
                axis=alt.Axis(labelLimit=320, labelFontSize=13),
            ),
            tooltip=[alt.Tooltip("Factor:N", title="Factor")],
        )
        .properties(height=35 * len(reasons), title="Factors pushing the score toward High")
    )


def risk_gauge(risk, score):
    color = RISK_COLOR[risk]
    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score * 100,
            number={"suffix": "%", "valueformat": ".0f", "font": {"size": 34, "color": color}},
            gauge={
                "axis": {"range": [0, 100], "tickvals": [0, 25, 50, 75, 100], "ticksuffix": "%"},
                "bar": {"color": color, "thickness": 0.45},
                "bgcolor": "#E8EEF8",
                "borderwidth": 0,
            },
        )
    )
    return gauge.update_layout(
        height=185,
        margin={"l": 28, "r": 28, "t": 23, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial, sans-serif", "color": "#50617B", "size": 11},
    )


def assessment_report(result):
    scores = "\n".join(f"- {name}: {result['scores'][name]:.1%}" for name in RISK_COLOR)
    factors = "\n".join(f"- {label}" for label, _ in result["reasons"]) or "No positive factors found."
    warnings = "\n".join(f"- {warning}" for warning in result["warnings"]) or "No warnings."
    return (
        "Bank Product Risk Analysis | Customer Risk Assessment\n"
        "Academic project · Synthetic banking data\n\n"
        f"Risk classification: {result['risk']}\nModel: {result['model_name']}\n"
        f"Province: {result['province']}\n\nModel scores\n{scores}\n\n"
        f"Spending / income: {result['spending_to_income']:.1%}\n"
        f"Installments / income: {result['debt_burden']:.1%}\n\n"
        f"Product eligibility: {result['offer_band']}\n"
        f"Financing: {result['financing']}\nDeposit: {result['deposit']}\n\n"
        f"Factors pushing the score toward High\n{factors}\n\nWarnings\n{warnings}\n"
    )


def show_result(result):
    risk = result["risk"]
    st.html(
        f'<div class="risk-class" style="--ink:{RISK_COLOR[risk]};--tint:#F3F6FB">'
        f'{risk} risk</div>'
    )
    score = result["scores"][risk]
    st.plotly_chart(risk_gauge(risk, score), theme=None, config={"displayModeBar": False})
    st.caption(f"{risk} class score {score:.0%} · {result['model_name']}")
    offer_tab, detail_tab = st.tabs(["Product eligibility", "Risk explanation"])

    with offer_tab:
        background, ink = OFFER_TONE[result["offer_band"]]
        st.html(
            f'<div class="risk-offer" style="--tint:{background};--ink:{ink}">'
            f'<article><span class="risk-eyebrow">Financing</span>'
            f'<h3>{escape(result["offer_band"])}</h3><p>{escape(result["financing"])}</p></article>'
            f'<article><h3>Deposits</h3><p>{escape(result["deposit"])}</p></article></div>'
        )
        for warning in result["warnings"]:
            st.warning(warning)

    with detail_tab:
        st.altair_chart(score_chart(result["scores"]), width="stretch")
        st.caption("Scores reflect a model trained on rebalanced data and are not population risk rates.")
        st.altair_chart(debt_chart(result["debt_burden"]), width="stretch")
        st.caption(f"Existing installments are {result['debt_burden']:.0%} of income. The financing cutoff is 50%.")
        if result["reasons"]:
            st.altair_chart(reason_chart(result["reasons"]), width="stretch")
            st.caption("Bar lengths compare the factors that pushed this customer's score toward High.")
        else:
            st.success("No entered factors pushed this customer's score toward High.")

    st.download_button(
        "Download assessment", assessment_report(result), "customer-risk-assessment.txt",
        mime="text/plain", icon=":material/download:", width="stretch", on_click="ignore",
    )


def run_assessment():
    values = current_values()
    try:
        st.session_state["result"] = assess(values)
        st.session_state["assessed_values"] = values
        st.session_state["form_error"] = None
    except (ValueError, FileNotFoundError) as error:
        st.session_state["result"] = None
        st.session_state["form_error"] = str(error)


def load_into_form(level):
    st.session_state.update(example_form_values(load_examples()[level]))
    run_assessment()


def reset_assessment():
    st.session_state.update(DEFAULTS)
    st.session_state["profile_tab"] = "Personal"
    st.session_state["result"] = None
    st.session_state["assessed_values"] = None
    st.session_state["form_error"] = None


def show_summary(values):
    income = values["monthly_income_pkr"]
    installments = values["monthly_installment_pkr"]
    with st.container(key="financial-summary"):
        left, mid, right, last = st.columns(4)
        left.metric("Monthly income", rupees(income))
        mid.metric("Monthly spending", rupees(values["monthly_spending_pkr"]))
        right.metric("Monthly installments", rupees(installments))
        last.metric("Installments / income", f"{installments / income:.0%}" if income > 0 else "—")


def next_profile_tab(tab):
    st.button(
        "Next", key=f"next-to-{tab.lower()}", type="primary", icon=":material/arrow_forward:",
        width="stretch", on_click=st.session_state.__setitem__, args=("profile_tab", tab),
    )


def show_profile():
    st.subheader("Customer profile", anchor=False)
    personal, financial, payments, existing = st.tabs(
        ["Personal", "Financial", "Payments", "Products"], key="profile_tab", on_change="rerun",
    )
    with personal:
        left, right = st.columns(2)
        left.slider("Age", min_value=18, max_value=80, step=1, key="age", help="Completed years.")
        right.selectbox("Gender", ["Female", "Male"], key="gender")
        left.selectbox(
            "Work",
            ["Salaried", "Business", "Freelancer", "Student", "Retired", "Unknown"],
            key="occupation",
            help="Salaried means a monthly job. Business and freelancer income is less regular.",
        )
        right.selectbox("City", list(CITY_PROVINCE), key="city")
        st.caption(f"Province is filled from the city: {CITY_PROVINCE[st.session_state['city']]}.")
        left.slider(
            "Years as our customer",
            min_value=0,
            max_value=30,
            step=1,
            key="years_with_bank",
            help="How long they have held this account.",
        )
        right.selectbox(
            "Account",
            ["Current", "Saving", "Islamic"],
            key="account_type",
            help="Current is for everyday payments. Saving is for keeping money. Islamic follows Shariah rules.",
        )
        st.selectbox(
            "Do they file a tax return?",
            ["Filer", "Non-filer"],
            format_func=lambda value: "Yes, they file a tax return" if value == "Filer" else "No, they do not file",
            key="tax_status",
            help="Filer means they submit an income-tax return. It is not the same as simply having an account.",
        )
        next_profile_tab("Financial")

    with financial:
        left, right = st.columns(2)
        left.number_input(
            "Monthly income",
            min_value=0.0,
            max_value=5_000_000.0,
            step=5_000.0,
            key="monthly_income_pkr",
            help="The pay, pension or business income that lands in the account in a normal month.",
        )
        right.number_input(
            "Monthly spending",
            min_value=0.0,
            max_value=5_000_000.0,
            step=5_000.0,
            key="monthly_spending_pkr",
            help="Everyday spending. Do not include loan installments here.",
        )
        income_now = float(st.session_state["monthly_income_pkr"])
        spend_now = float(st.session_state["monthly_spending_pkr"])
        money_note = f"Income {rupees(income_now)} · Spending {rupees(spend_now)}"
        if income_now > 0:
            money_note += f" · Spending is {spend_now / income_now:.0%} of income"
        st.caption(money_note)

        st.slider(
            "How often does income arrive?",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            key="income_regularity",
            help="Left means many months with no income. Right means income landed in every month of the last year.",
        )
        st.caption(income_caption(float(st.session_state["income_regularity"])))

        left, right = st.columns(2)
        left.number_input(
            "Usual balance in the account",
            min_value=-15_000_000.0,
            max_value=15_000_000.0,
            step=5_000.0,
            key="avg_balance",
            help="A typical end-of-month balance over the last year.",
        )
        right.number_input(
            "Lowest balance in the last year",
            min_value=-15_000_000.0,
            max_value=15_000_000.0,
            step=5_000.0,
            key="min_balance",
            help="The smallest balance after a transaction. Negative means the account went below zero.",
        )
        st.caption(
            f"Usual balance {rupees(st.session_state['avg_balance'])} · "
            f"Lowest {rupees(st.session_state['min_balance'])}"
        )
        next_profile_tab("Payments")

    with payments:
        left, right = st.columns(2)
        left.number_input(
            "Monthly loan or card installment",
            min_value=0.0,
            max_value=2_000_000.0,
            step=500.0,
            key="monthly_installment_pkr",
            help="What they already pay each month on a card, personal loan, car or home finance. Use 0 if none.",
        )
        right.slider(
            "Late fees in the last 12 months",
            min_value=0,
            max_value=12,
            step=1,
            key="n_late_fees",
            help="How many times the bank charged a late-payment fee.",
        )
        st.caption(debt_caption(income_now, float(st.session_state["monthly_installment_pkr"])))
        fee_count = int(st.session_state["n_late_fees"])
        st.caption("No late fees." if fee_count == 0 else f"{fee_count} late fee{'s' if fee_count != 1 else ''} in the last year.")

        left, right = st.columns(2)
        left.slider(
            "Installments paid late",
            min_value=0,
            max_value=36,
            step=1,
            key="n_late_installments",
            help="A payment on the 15th or later counts as late. Early-month payments do not.",
        )
        right.slider(
            "Utility bills paid",
            min_value=0,
            max_value=36,
            step=1,
            key="n_bill_payments",
            help="Electricity, gas, water or similar bills paid from this account in the last year.",
        )
        late_count = int(st.session_state["n_late_installments"])
        bill_count = int(st.session_state["n_bill_payments"])
        st.caption(
            f"{'No late installments' if late_count == 0 else str(late_count) + ' late installment' + ('s' if late_count != 1 else '')}"
            f" · {bill_count} utility bill{'s' if bill_count != 1 else ''} paid"
        )

        st.slider(
            "How do they usually pay?",
            min_value=0.0,
            max_value=1.0,
            step=0.01,
            key="digital_share",
            help="Left is cash, ATM or the branch counter. Right is the mobile app or a card machine in a shop. Salary landing in the account is not counted here.",
        )
        st.caption(payment_caption(float(st.session_state["digital_share"])))
        next_profile_tab("Products")

    with existing:
        st.caption("Tick only what is still active. A closed loan does not count.")
        products = st.columns(2)
        products[0].checkbox("Credit card", key="has_credit_card")
        products[1].checkbox("Personal loan", key="has_personal_loan")
        products[0].checkbox("Car finance", key="has_car_financing")
        products[1].checkbox("Home finance", key="has_home_finance")
        products[0].checkbox("Term deposit", key="has_term_deposit")

        st.button(
            "Run assessment", type="primary", icon=":material/arrow_forward:",
            width="stretch", on_click=run_assessment,
        )


init_state()
st.html(Path(__file__).with_name("dashboard.css"))
with st.sidebar:
    st.html(
        '<div class="risk-brand">'
        '<strong>Bank Product Risk Analysis</strong></div>'
        '<a class="risk-nav" href="#assessment">Customer assessment</a>'
    )
    st.divider()
    st.markdown("**Example customers**")
    try:
        examples = load_examples()
    except FileNotFoundError as error:
        examples = {}
        st.warning(str(error))
    if examples:
        for level in examples:
            st.button(
                f"{level} risk example", key=f"example-{level}", on_click=load_into_form,
                args=(level,), width="stretch",
            )
    else:
        st.caption("Example data is unavailable.")
    st.divider()
    st.button("Reset assessment", icon=":material/restart_alt:", width="stretch", on_click=reset_assessment)
    st.html('<p class="risk-side-footer">Academic project · Synthetic banking data</p>')

st.html(
    """
    <header class="risk-heading" id="assessment">
        <div class="risk-heading-copy">
            <h1>Customer Risk Assessment</h1>
            <p>Assess customer risk and determine which bank products can be offered.</p>
        </div>
        <dl class="risk-heading-context">
            <div><dt>Assessment scope</dt><dd>Individual customer</dd></div>
            <div><dt>Project data</dt><dd>Synthetic bank records</dd></div>
        </dl>
    </header>
    """
)
values = current_values()
show_summary(values)

with st.container(key="workspace"):
    profile, assessment = st.columns([1.08, 1], gap="medium")
    with profile:
        with st.container(border=True, key="profile"):
            show_profile()
    with assessment:
        with st.container(border=True, key="assessment"):
            st.subheader("Risk Assessment & Product Recommendations", anchor=False)
            if st.session_state.get("form_error"):
                st.error(st.session_state["form_error"])
            result = st.session_state.get("result")
            if result and values == st.session_state.get("assessed_values"):
                show_result(result)
            else:
                detail = (
                    "The profile changed. Run the assessment to refresh the results."
                    if result else "Run an assessment or load an example customer to see results."
                )
                st.html(
                    '<div class="risk-empty"><strong>Awaiting assessment</strong>'
                    f'<p>{detail}</p></div>'
                )
