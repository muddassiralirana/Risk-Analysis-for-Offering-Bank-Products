"""Staff screen: risk group and product offer for one customer."""
import altair as alt
import pandas as pd
import streamlit as st

from risk_screen import CITY_PROVINCE, assess, example_form_values, load_examples

st.set_page_config(page_title="Bank product offer check", page_icon="🏦", layout="wide")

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

RISK_COLOR = {"Low": "#1B7F4E", "Medium": "#B8860B", "High": "#B42318"}
OFFER_TONE = {
    "Standard offer": ("#E8F6EE", "#1B7F4E"),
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
    frame = pd.DataFrame({"share": [shown]})
    track = pd.DataFrame({"share": [domain_end]})
    line = pd.DataFrame({"line": [0.5]})
    label = pd.DataFrame({"share": [min(max(shown, 0.02), domain_end - 0.02)], "text": [f"{debt_burden:.0%}"]})
    axis = alt.X(
        "share:Q",
        title="Share of monthly income",
        scale=alt.Scale(domain=[0, domain_end]),
        axis=alt.Axis(format="%"),
    )
    background = alt.Chart(track).mark_bar(color="#EEF2F6", size=36).encode(x=axis)
    bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=8, color="#1F4E79", size=36)
        .encode(x=axis, tooltip=[alt.Tooltip("share:Q", title="Installments", format=".0%")])
    )
    rule = alt.Chart(line).mark_rule(color="#B42318", strokeDash=[6, 4], strokeWidth=2).encode(x="line:Q")
    line_text = alt.Chart(line).mark_text(dy=-16, color="#B42318").encode(x="line:Q", text=alt.value("50% line"))
    value_text = alt.Chart(label).mark_text(align="left", dx=8, color="#1F4E79", fontWeight="bold").encode(
        x="share:Q", text="text:N"
    )
    return (background + bars + rule + line_text + value_text).properties(
        height=130, title="Installments against the 50% line"
    )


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
        .mark_bar(cornerRadiusEnd=8, color="#1F4E79", height=18)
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
        .properties(height=220, title="What pushed the score toward High")
    )


def show_result(result):
    risk = result["risk"]
    color = RISK_COLOR[risk]
    st.markdown(
        f"<div style='background:{color};color:white;padding:1.1rem 1.4rem;"
        f"border-radius:14px;margin:0.4rem 0 1rem 0'>"
        f"<div style='font-size:0.85rem;letter-spacing:0.04em;opacity:0.9'>RISK GROUP</div>"
        f"<div style='font-size:2.4rem;font-weight:750;line-height:1.1'>{risk}</div>"
        f"<div style='opacity:0.92;margin-top:0.25rem'>High score {result['scores']['High']:.0%}"
        f" · from the saved {result['model_name']} model</div></div>",
        unsafe_allow_html=True,
    )

    left, mid, right = st.columns(3)
    left.metric("Low", f"{result['scores']['Low']:.0%}")
    mid.metric("Medium", f"{result['scores']['Medium']:.0%}")
    right.metric("High", f"{result['scores']['High']:.0%}")
    st.caption(
        "These are model scores, not the share of customers in each group. "
        "Training was rebalanced so the rare High group would not be ignored."
    )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.altair_chart(score_chart(result["scores"]), width="stretch")
    with chart_right:
        st.altair_chart(debt_chart(result["debt_burden"]), width="stretch")

    if result["reasons"]:
        st.altair_chart(reason_chart(result["reasons"]), width="stretch")
        st.caption("The longest bar is the strongest push toward High for this customer. Shorter bars still count, but less.")
    else:
        st.success("None of the entered figures are pushing this customer toward High.")

    background, ink = OFFER_TONE[result["offer_band"]]
    st.markdown(
        f"<div style='background:{background};color:{ink};padding:1rem 1.2rem;"
        f"border-radius:14px;border:1px solid {ink}22;margin-top:0.4rem'>"
        f"<div style='font-size:1.25rem;font-weight:750'>{result['offer_band']}</div>"
        f"<p style='margin:0.55rem 0 0.35rem 0'>{result['financing']}</p>"
        f"<p style='margin:0'>{result['deposit']}</p></div>",
        unsafe_allow_html=True,
    )
    st.write(
        f"Existing installments are **{result['debt_burden']:.0%}** of monthly income. "
        "The line used here is 50%."
    )
    if result["warnings"]:
        st.subheader("Look at these before offering anything")
        for sign in result["warnings"]:
            st.warning(sign)


def load_into_form(level):
    values = example_form_values(load_examples()[level])
    for key, value in values.items():
        st.session_state[key] = value
    st.session_state["result"] = assess(values)
    st.session_state["form_error"] = None


def apply_style():
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px;}
        h1 {font-weight: 750; letter-spacing: -0.03em;}
        h2, h3 {font-weight: 700;}
        div[data-testid="stMetric"] {
            background: #F4F7FB;
            border: 1px solid #E4EAF2;
            border-radius: 12px;
            padding: 0.7rem 0.8rem;
        }
        div[data-testid="stForm"] {border: none;}
        </style>
        """,
        unsafe_allow_html=True,
    )


init_state()
apply_style()

st.title("Offer check")
st.write(
    "Enter what the bank already knows about the customer. "
    "Press **Check this customer** to see the risk group, the charts, and which products the rule allows. "
    "This is a class project on synthetic data, not a live credit decision."
)

examples = load_examples()
if examples:
    low, medium, high = st.columns(3)
    low.button("Try a calm customer", on_click=load_into_form, args=("Low",), width="stretch")
    medium.button("Try a middle customer", on_click=load_into_form, args=("Medium",), width="stretch")
    high.button("Try a risky customer", on_click=load_into_form, args=("High",), width="stretch")

with st.container(border=True):
    st.subheader("Who is the customer?")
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

with st.container(border=True):
    st.subheader("Money in and money out")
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
    ends = st.columns(3)
    ends[0].caption("Rarely")
    ends[1].caption("About half the months")
    ends[2].caption("Every month")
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

with st.container(border=True):
    st.subheader("Loans, late payments and how they pay")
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
    pay_ends = st.columns(3)
    pay_ends[0].caption("Mostly cash or ATM")
    pay_ends[1].caption("A mix")
    pay_ends[2].caption("Mostly app or card machine")
    st.caption(payment_caption(float(st.session_state["digital_share"])))

    st.write("**Products they already have**")
    st.caption("Tick only what is still active. A closed loan does not count.")
    products = st.columns(3)
    products[0].checkbox("Credit card", key="has_credit_card")
    products[1].checkbox("Personal loan", key="has_personal_loan")
    products[2].checkbox("Car finance", key="has_car_financing")
    products[0].checkbox("Home finance", key="has_home_finance")
    products[1].checkbox("Term deposit", key="has_term_deposit")

check_col, _space = st.columns([1, 2])
with check_col:
    pressed = st.button("Check this customer", type="primary", width="stretch")

if pressed:
    try:
        st.session_state["result"] = assess(current_values())
        st.session_state["form_error"] = None
    except ValueError as error:
        st.session_state["result"] = None
        st.session_state["form_error"] = str(error)
    except FileNotFoundError as error:
        st.session_state["result"] = None
        st.session_state["form_error"] = str(error)

if st.session_state.get("form_error"):
    st.error(st.session_state["form_error"])

st.divider()
if st.session_state.get("result"):
    show_result(st.session_state["result"])
else:
    st.info("The risk group, score chart, installment chart and the offer appear here after you press the button.")
