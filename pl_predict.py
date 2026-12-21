import sys, glob, numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression

# Past seasons: clone https://github.com/datasets/football-datasets and pass its premier-league folder
folder = sys.argv[1]
def season(code):
    d = pd.read_csv(f"{folder}/season-{code}.csv", encoding="latin1").dropna(subset=["HomeTeam","FTHG"])
    d["Date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
    h = pd.DataFrame({"Date":d.Date,"team":d.HomeTeam,"gd":d.FTHG-d.FTAG})
    a = pd.DataFrame({"Date":d.Date,"team":d.AwayTeam,"gd":d.FTAG-d.FTHG})
    g = pd.concat([h,a]).sort_values("Date")
    g["pts"] = np.select([g.gd>0, g.gd==0],[3,1],0)
    return g

# Current table, 20 Dec 2026: team (won, drawn, lost)
NOW = {"Arsenal":(11,4,1),"Man City":(9,4,3),"Brighton":(9,3,4),"Liverpool":(8,5,3),
"Leeds":(7,6,3),"Brentford":(6,7,3),"Newcastle":(7,4,5),"Hull":(6,6,4),"Chelsea":(7,2,6),
"Bournemouth":(6,5,5),"Aston Villa":(5,7,3),"Tottenham":(5,5,6),"Nott'm Forest":(4,6,6),
"Everton":(4,6,6),"Coventry":(5,1,10),"Sunderland":(3,5,8),"Fulham":(2,7,7),
"Crystal Palace":(3,3,10),"Ipswich":(3,3,10),"Man United":(2,5,9)}

codes = [f"{y%100:02d}{(y+1)%100:02d}" for y in range(2000, 2026)]
totals = {c: season(c).groupby("team").pts.sum() for c in codes}
PROMOTED = 35  # stand-in "last season" points for promoted clubs
rows = []
for prev, c in zip(codes, codes[1:]):
    g = season(c)
    for n in (15, 16):
        early = g.groupby("team").head(n).groupby("team").pts.sum()
        for t, p in early.items():
            rows.append((c, n, t, p/n, totals[prev].get(t, PROMOTED), (totals[c][t]-p)/(38-n)))
df = pd.DataFrame(rows, columns=["season","n","team","ppg","last","rest_ppg"])
X = ["ppg","last"]

# Backtest: predict each season using only earlier seasons
err, base = [], []
for c in codes[11:]:
    tr, te = df[df.season < c], df[(df.season==c)&(df.n==16)]
    m = LinearRegression().fit(tr[X], tr.rest_ppg)
    err += list(np.abs(m.predict(te[X]) - te.rest_ppg)*22)
    base += list(np.abs(te.ppg - te.rest_ppg)*22)
print(f"Backtest mean error: model {np.mean(err):.1f} pts, current-pace baseline {np.mean(base):.1f} pts")

model = LinearRegression().fit(df[X], df.rest_ppg)
sigma = np.std((df.rest_ppg - model.predict(df[X]))*(38-df.n))
now = pd.DataFrame([(t, w+d+l, 3*w+d) for t,(w,d,l) in NOW.items()], columns=["team","played","points"])
now["ppg"] = now.points/now.played
now["last"] = [totals["2526"].get(t, PROMOTED) for t in now.team]
left = 38 - now.played
pred = now.points + model.predict(now[X])*left

rng = np.random.default_rng(1)
sims = pred.values + rng.normal(0, sigma, (100000, 20))
pos = (-sims).argsort(1).argsort(1) + 1
now["predicted"] = pred.round().astype(int)
now["title_%"] = ((pos==1).mean(0)*100).round(1)
now["top4_%"] = ((pos<=4).mean(0)*100).round(1)
now["releg_%"] = ((pos>=18).mean(0)*100).round(1)
out = now.assign(raw=pred).sort_values("raw", ascending=False)[["team","points","last","predicted","title_%","top4_%","releg_%"]]
out.index = range(1,21); out.index.name = "position"
print(out.to_string())
out.to_csv("predicted_table_2026_27.csv")
