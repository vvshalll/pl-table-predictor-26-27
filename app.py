import pandas as pd
import streamlit as st

st.set_page_config(page_title="PL 2026/27 Predictor")
table = pd.read_csv("predicted_table_2026_27.csv")

st.title("Premier League 2026/27 Predictor")
st.caption("Standings as of 20 December 2026")

team = st.selectbox("Team", sorted(table.team), index=sorted(table.team).index("Man United"))
row = table[table.team == team].iloc[0]
a, b, c = st.columns(3)
a.metric("Predicted finish", int(row.position))
b.metric("Predicted points", int(row.predicted))
c.metric("Relegation chance", f"{row['releg_%']:.0f}%")

st.subheader("Predicted final table")
st.dataframe(table.drop(columns="last"), hide_index=True, height=740)

st.subheader("Predicted points")
st.bar_chart(table, x="team", y="predicted", horizontal=True, sort="-predicted")

st.subheader("Man United: unlucky or bad?")
st.write("Both. After 15 games they had fewer points than expected, "
         "but had also given up more expected goals than they created.")
st.table(pd.DataFrame({"Measure": ["Points", "Goals scored", "Goals conceded"],
                       "Actual": [11, 19, 32], "Expected": [19.4, 26.8, 29.6]}))
st.caption("Expected figures: xg.football")
