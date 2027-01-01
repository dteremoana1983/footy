"""Premier League predictor (time-weighted Dixon-Coles).
pip install pandas numpy scipy
python epl_predictor.py "Arsenal" "Chelsea"
"""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

URL = "https://www.football-data.co.uk/mmz4281/{}/E0.csv"
SEASONS = ["2324", "2425", "2526", "2627"]

def load():
    cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    df = pd.concat([pd.read_csv(URL.format(s), usecols=cols) for s in SEASONS])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    return df.dropna()

def fit(df, half_life=180):
    teams = sorted(set(df.HomeTeam) | set(df.AwayTeam))
    n = len(teams)
    h = df.HomeTeam.map(teams.index).to_numpy()
    a = df.AwayTeam.map(teams.index).to_numpy()
    x, y = df.FTHG.to_numpy(int), df.FTAG.to_numpy(int)
    w = 0.5 ** ((df.Date.max() - df.Date).dt.days.to_numpy() / half_life)

    def loss(p):
        att, dfn, home, rho = p[:n], p[n:2*n], p[-2], p[-1]
        l = np.exp(att[h] - dfn[a] + home)
        m = np.exp(att[a] - dfn[h])
        tau = np.ones(len(x))
        for i, j, t in [(0, 0, 1 - l*m*rho), (0, 1, 1 + l*rho),
                        (1, 0, 1 + m*rho), (1, 1, np.full(len(x), 1 - rho))]:
            tau = np.where((x == i) & (y == j), t, tau)
        ll = np.log(np.clip(tau, 1e-9, None)) + poisson.logpmf(x, l) + poisson.logpmf(y, m)
        # small penalty keeps ratings identifiable and tames newly promoted teams
        return -(w * ll).sum() + 0.5 * (p[:2*n] ** 2).sum()

    start = np.r_[np.zeros(2*n), 0.25, 0.0]
    bounds = [(-3, 3)] * (2*n) + [(-1, 1), (-0.2, 0.2)]
    res = minimize(loss, start, bounds=bounds, method="L-BFGS-B")
    return teams, res.x

def predict(teams, p, home_team, away_team, home_adj=1.0, away_adj=1.0):
    """home_adj / away_adj scale expected goals, e.g. 0.9 if a key striker is out."""
    n = len(teams)
    i, j = teams.index(home_team), teams.index(away_team)
    l = np.exp(p[i] - p[n+j] + p[-2]) * home_adj
    m = np.exp(p[j] - p[n+i]) * away_adj
    g = np.arange(16)
    s = np.outer(poisson.pmf(g, l), poisson.pmf(g, m))
    rho = p[-1]
    s[:2, :2] *= [[1 - l*m*rho, 1 + l*rho], [1 + m*rho, 1 - rho]]
    s /= s.sum()
    home, draw, away = np.tril(s, -1).sum(), np.trace(s), np.triu(s, 1).sum()
    out = {"1": home, "X": draw, "2": away,
           "1X": home + draw, "12": home + away, "X2": draw + away}
    total = np.add.outer(g, g)
    for line in (1.5, 2.5, 3.5, 4.5):
        out[f"Over {line}"] = s[total > line].sum()
        out[f"Under {line}"] = s[total < line].sum()
    top = sorted(((s[a, b], f"{a}-{b}") for a in range(6) for b in range(6)), reverse=True)[:5]
    return l, m, out, top

if __name__ == "__main__":
    teams, params = fit(load())
    if len(sys.argv) != 3 or any(t not in teams for t in sys.argv[1:]):
        sys.exit("Usage: python epl_predictor.py HOME AWAY\nTeams: " + ", ".join(teams))
    l, m, out, top = predict(teams, params, *sys.argv[1:])
    print(f"Expected goals: {l:.2f} - {m:.2f}")
    for k, v in out.items():
        print(f"{k:10} {v:6.1%}   fair odds {1/v:.2f}")
    print("Likely scores:", ", ".join(f"{sc} ({v:.1%})" for v, sc in top))
