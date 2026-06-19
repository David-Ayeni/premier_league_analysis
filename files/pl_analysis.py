"""
Premier League Stats Analysis
===============================
Sources:
  - jalapic/engsoccerdata  (match results 1888–2024)
  - openfootball/football.json (2019-20 to 2023-24 with halftime scores)
"""
import os
import requests, json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from io import StringIO

# ── Styling ───────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#c9d1d9",
    "grid.color":       "#21262d",
    "grid.linestyle":   "--",
    "grid.alpha":       0.7,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   12,
    "axes.labelsize":   10,
})

PL_PURPLE  = "#380050"
PL_CYAN    = "#00d4ff"
GREEN      = "#3fb950"
ORANGE     = "#f78166"
YELLOW     = "#e3b341"
PINK       = "#bc8cff"
WHITE      = "#e6edf3"

# ── 1. Load Data ──────────────────────────────────────────────────────────────
print("📥  Loading historical match data …")
url_hist = "https://raw.githubusercontent.com/jalapic/engsoccerdata/master/data-raw/england.csv"
df_hist  = pd.read_csv(StringIO(requests.get(url_hist, timeout=30).text), low_memory=False)
pl = df_hist[(df_hist["tier"] == 1) & (df_hist["Season"] >= 1992)].copy()
pl["Season"] = pl["Season"].astype(int)

print("📥  Loading recent season detail (2019-24) …")
seasons_detail = ["2019-20","2020-21","2021-22","2022-23","2023-24"]
matches = []
for s in seasons_detail:
    url = f"https://raw.githubusercontent.com/openfootball/football.json/master/{s}/en.1.json"
    r   = requests.get(url, timeout=15)
    if r.status_code == 200:
        data = json.loads(r.text)
        for m in data["matches"]:
            if "score" in m and "ft" in m["score"]:
                matches.append({
                    "season":      s,
                    "date":        m["date"],
                    "home":        m["team1"].replace(" FC",""),
                    "away":        m["team2"].replace(" FC",""),
                    "home_goals":  m["score"]["ft"][0],
                    "away_goals":  m["score"]["ft"][1],
                    "ht_home":     m["score"].get("ht", [None,None])[0],
                    "ht_away":     m["score"].get("ht", [None,None])[1],
                })
recent = pd.DataFrame(matches)
print(f"✅  {len(pl):,} historical PL matches  |  {len(recent):,} detailed recent matches")

# ── 2. Derived Stats ──────────────────────────────────────────────────────────
# Home-goal + away-goal stacks per team per season (historical)
gh = pl.groupby(["Season","home"])["hgoal"].sum().reset_index()
gh.columns = ["season","team","goals"]
ga = pl.groupby(["Season","visitor"])["vgoal"].sum().reset_index()
ga.columns = ["season","team","goals"]
tsg = pd.concat([gh, ga]).groupby(["season","team"])["goals"].sum().reset_index()

# Wins per team per season
wh = pl[pl["result"]=="H"].groupby(["Season","home"]).size().reset_index(name="wins")
wh.columns = ["season","team","wins"]
wa = pl[pl["result"]=="A"].groupby(["Season","visitor"]).size().reset_index(name="wins")
wa.columns = ["season","team","wins"]
wins_ts = pd.concat([wh, wa]).groupby(["season","team"])["wins"].sum().reset_index()

# Historical top 10 by total goals
total_goals = tsg.groupby("team")["goals"].sum().sort_values(ascending=False).head(10)
top10 = total_goals.index.tolist()

# Season-by-season goals for top 6 (since 2000)
big6 = ["Arsenal","Liverpool","Chelsea","Manchester United","Manchester City","Tottenham Hotspur"]
tsg_big6 = tsg[tsg["team"].isin(big6) & (tsg["season"] >= 2000)]

# Recent 5 seasons: goals per team
recent_goals = pd.concat([
    recent[["season","home","home_goals"]].rename(columns={"home":"team","home_goals":"goals"}),
    recent[["season","away","away_goals"]].rename(columns={"away":"team","away_goals":"goals"}),
]).groupby(["season","team"])["goals"].sum().reset_index()

# Total goals in recent seasons per team (for top scorers bar)
recent_total = recent_goals.groupby("team")["goals"].sum().sort_values(ascending=False).head(12)

# Home vs Away goal split recent
home_avg = recent.groupby("season")["home_goals"].mean()
away_avg = recent.groupby("season")["away_goals"].mean()

# Goals per match by season (historical)
gpm = pl.groupby("Season").apply(lambda x: (x["hgoal"].sum()+x["vgoal"].sum())/len(x)).reset_index()
gpm.columns = ["season","gpm"]
gpm["smooth"] = gpm["gpm"].rolling(4, center=True).mean()

# Win distribution recent: H/D/A %
recent["result"] = np.where(recent["home_goals"] > recent["away_goals"], "H",
                   np.where(recent["home_goals"] < recent["away_goals"], "A", "D"))
result_pct = recent.groupby("season")["result"].value_counts(normalize=True).unstack().fillna(0)

# ── 3. Figure ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 16))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Premier League  •  Goals, Teams & Trends", fontsize=20,
             color=WHITE, fontweight="bold", y=0.99)

axes = fig.subplot_mosaic(
    [["bar_teams",  "bar_teams",  "donut",     "donut"   ],
     ["gpm",        "gpm",        "big6",      "big6"    ],
     ["home_away",  "home_away",  "results",   "results" ]],
    gridspec_kw={"hspace": 0.48, "wspace": 0.38},
)

# ── A: Top 12 teams by goals (recent 5 seasons) ──────────────────────────────
ax = axes["bar_teams"]
colors_bar = [PL_CYAN if t.startswith("Manchester") else
              GREEN   if t == "Liverpool" else
              ORANGE  if t == "Arsenal" else
              PINK    for t in recent_total.index]
bars = ax.bar(recent_total.index, recent_total.values,
              color=colors_bar, edgecolor="none", width=0.65)
for bar in bars:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2,
            f"{int(bar.get_height())}", ha="center", fontsize=8.5, color=WHITE)
ax.set_title("Goals Scored by Team — Last 5 Seasons (2019–24)", color=WHITE, pad=8)
ax.set_ylabel("Total Goals")
ax.tick_params(axis="x", rotation=35)
ax.grid(True, axis="y")
ax.set_ylim(0, recent_total.max()*1.12)

# ── B: Home vs Away win donut (recent seasons combined) ──────────────────────
ax = axes["donut"]
h = (recent["result"]=="H").sum()
a = (recent["result"]=="A").sum()
d = (recent["result"]=="D").sum()
sizes  = [h, d, a]
labels = ["Home Win","Draw","Away Win"]
cols   = [GREEN, YELLOW, ORANGE]
wedges, texts, autotexts = ax.pie(
    sizes, labels=labels, colors=cols,
    autopct="%1.1f%%", startangle=90,
    wedgeprops={"width": 0.55, "edgecolor": "#0d1117", "linewidth": 2},
    pctdistance=0.75,
)
for t in texts:    t.set_color(WHITE); t.set_fontsize(10)
for t in autotexts: t.set_color("#0d1117"); t.set_fontsize(9); t.set_fontweight("bold")
ax.set_title("Match Outcome Split (2019–24)", color=WHITE, pad=8)

# ── C: Goals per match across all PL history ─────────────────────────────────
ax = axes["gpm"]
ax.fill_between(gpm["season"], gpm["gpm"], alpha=0.25, color=PL_CYAN)
ax.plot(gpm["season"], gpm["gpm"],   color=PL_CYAN, lw=1.2, alpha=0.5)
ax.plot(gpm["season"], gpm["smooth"],color=PL_CYAN, lw=2.5, label="4-yr rolling avg")
ax.axvline(1992, color=YELLOW, lw=1.2, linestyle=":", alpha=0.8)
ax.text(1992.5, gpm["gpm"].max()*0.96, "PL era →", color=YELLOW, fontsize=8)
ax.set_title("Goals per Match — Premier League History (1992–2024)", color=WHITE, pad=8)
ax.set_xlabel("Season")
ax.set_ylabel("Avg Goals / Match")
ax.legend(framealpha=0.2, fontsize=9)
ax.grid(True)

# ── D: Big 6 goals per season (since 2000) ───────────────────────────────────
ax = axes["big6"]
pal = {
    "Arsenal":           ORANGE,
    "Liverpool":         GREEN,
    "Chelsea":           PL_CYAN,
    "Manchester United": YELLOW,
    "Manchester City":   PINK,
    "Tottenham Hotspur": WHITE,
}
for team in big6:
    sub = tsg_big6[tsg_big6["team"] == team].sort_values("season")
    ax.plot(sub["season"], sub["goals"], marker="o", markersize=3,
            lw=2, color=pal[team], label=team.replace(" Hotspur",""))
ax.set_title("Big 6 Goals per Season (2000–2024)", color=WHITE, pad=8)
ax.set_xlabel("Season")
ax.set_ylabel("Goals Scored")
ax.legend(framealpha=0.15, fontsize=8, ncol=2)
ax.grid(True)

# ── E: Home vs Away avg goals per season (recent) ────────────────────────────
ax = axes["home_away"]
x = np.arange(len(home_avg))
w = 0.38
ax.bar(x - w/2, home_avg.values, w, color=GREEN,  label="Home", alpha=0.85)
ax.bar(x + w/2, away_avg.values, w, color=ORANGE, label="Away", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(home_avg.index, rotation=20)
ax.set_title("Average Goals per Match — Home vs Away (2019–24)", color=WHITE, pad=8)
ax.set_ylabel("Avg Goals")
ax.legend(framealpha=0.2)
ax.grid(True, axis="y")

# ── F: Stacked home/draw/away win % by season ────────────────────────────────
ax = axes["results"]
seasons_r = result_pct.index.tolist()
h_pct = result_pct.get("H", pd.Series(0, index=result_pct.index)).values
d_pct = result_pct.get("D", pd.Series(0, index=result_pct.index)).values
a_pct = result_pct.get("A", pd.Series(0, index=result_pct.index)).values
ax.bar(seasons_r, h_pct, color=GREEN,  alpha=0.85, label="Home Win")
ax.bar(seasons_r, d_pct, color=YELLOW, alpha=0.85, label="Draw",     bottom=h_pct)
ax.bar(seasons_r, a_pct, color=ORANGE, alpha=0.85, label="Away Win", bottom=h_pct+d_pct)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax.set_title("Result Distribution by Season (2019–24)", color=WHITE, pad=8)
ax.set_ylabel("Share of Matches")
ax.legend(framealpha=0.2, fontsize=9)
ax.grid(True, axis="y")

# ── Save ──────────────────────────────────────────────────────────────────────
out = os.path.join(os.path.dirname(__file__), "pl_stats.png")
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"✅  Saved → {out}")
