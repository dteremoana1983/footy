"""Log predictions before kickoff, score finished ones, build the web page."""
import html, os
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import epl_predictor as e

FIXTURES = "https://www.football-data.co.uk/fixtures.csv"
LOG, UK = "predictions.csv", ZoneInfo("Europe/London")
MARKETS = ["1", "X", "2", "1X", "12", "X2"] + [f"{s} {l}" for l in (1.5, 2.5, 3.5, 4.5) for s in ("Over", "Under")]
KEY = ["date", "home", "away"]

def implied(row, cols):
    try:
        inv = np.array([1 / float(row[c]) for c in cols])
        return inv / inv.sum()
    except (KeyError, ValueError, ZeroDivisionError):
        return [np.nan] * len(cols)

def happened(h, a):
    r = {"1": h > a, "X": h == a, "2": h < a, "1X": h >= a, "12": h != a, "X2": h <= a}
    for l in (1.5, 2.5, 3.5, 4.5):
        r[f"Over {l}"], r[f"Under {l}"] = h + a > l, h + a < l
    return r

def main():
    results = e.load()
    teams, p = e.fit(results)
    log = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=KEY)
    seen = set(map(tuple, log[KEY].values))
    now = datetime.now(UK)
    new = []
    fx = pd.read_csv(FIXTURES, encoding="utf-8-sig")
    for _, f in fx[fx.Div == "E0"].iterrows():
        ko = datetime.strptime(f"{f.Date} {f.Time}", "%d/%m/%Y %H:%M").replace(tzinfo=UK)
        key = (ko.strftime("%Y-%m-%d"), f.HomeTeam, f.AwayTeam)
        if ko <= now or key in seen or f.HomeTeam not in teams or f.AwayTeam not in teams:
            continue
        _, _, out, top = e.predict(teams, p, f.HomeTeam, f.AwayTeam)
        row = dict(zip(KEY, key), kickoff=ko.isoformat(), logged=now.isoformat(timespec="minutes"), score=top[0][1])
        row.update({m: round(float(out[m]), 4) for m in MARKETS})
        row["mkt 1"], row["mkt X"], row["mkt 2"] = implied(f, ["AvgH", "AvgD", "AvgA"])
        row["mkt Over 2.5"], _ = implied(f, ["Avg>2.5", "Avg<2.5"])
        new.append(row)
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True)
        log.to_csv(LOG, index=False)
    build(log, results)
    print(f"Added {len(new)} predictions, {len(log)} logged in total")

def build(log, results):
    done = {(r.Date.strftime("%Y-%m-%d"), r.HomeTeam, r.AwayTeam): (int(r.FTHG), int(r.FTAG))
            for r in results.itertuples()}
    now = datetime.now(UK)
    cards, scored = [], []
    for row in log.to_dict("records"):
        key = tuple(row[k] for k in KEY)
        if key in done:
            scored.append((row, happened(*done[key])))
        elif datetime.fromisoformat(row["kickoff"]) > now:
            lines = "".join(f"<tr><td>{m}</td><td>{row[m]:.0%}</td><td>{'' if pd.isna(row.get('mkt '+m, np.nan)) else format(row['mkt '+m], '.0%')}</td></tr>" for m in MARKETS)
            cards.append(f"<details><summary>{html.escape(key[1])} v {html.escape(key[2])}<br><small>{key[0]} · likely score {row['score']}</small></summary><table><tr><th>Market</th><th>Model</th><th>Bookies</th></tr>{lines}</table></details>")
    record = "<p>No finished predictions yet.</p>"
    if scored:
        rows = ""
        for m in MARKETS:
            pr = np.array([r[m] for r, _ in scored])
            y = np.array([o[m] for _, o in scored], float)
            mk = np.array([r.get("mkt " + m, np.nan) for r, _ in scored], float)
            ok = ~np.isnan(mk)
            cmp = f"{((pr[ok]-y[ok])**2).mean():.3f} / {((mk[ok]-y[ok])**2).mean():.3f}" if ok.any() else ""
            rows += f"<tr><td>{m}</td><td>{pr.mean():.0%}</td><td>{y.mean():.0%}</td><td>{cmp}</td></tr>"
        record = f"<p>{len(scored)} matches scored.</p><table><tr><th>Market</th><th>Predicted</th><th>Happened</th><th>Error: model / bookies</th></tr>{rows}</table><p><small>Lower error is better.</small></p>"
    page = f"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="manifest" href="manifest.json"><title>Footy Model</title>
<style>:root{{color-scheme:light dark}}body{{font:16px system-ui;max-width:32rem;margin:auto;padding:1rem}}
details{{border:1px solid #8886;border-radius:8px;padding:.7rem;margin:.5rem 0}}table{{width:100%;font-size:.85rem}}td,th{{text-align:left}}</style>
<h1>Premier League predictions</h1><p><small>Updated {now:%d %b %Y %H:%M} UK time. Test model, no guaranteed results. 18+. Gambling Help 1800 858 858 (AU), 0800 654 655 (NZ).</small></p>
{"".join(cards) or "<p>No upcoming fixtures listed yet.</p>"}<h2>Track record</h2>{record}"""
    os.makedirs("site", exist_ok=True)
    open("site/index.html", "w", encoding="utf-8").write(page)
    open("site/manifest.json", "w").write('{"name":"Footy Model","short_name":"Footy","start_url":"./","display":"standalone","background_color":"#111111","theme_color":"#111111"}')

if __name__ == "__main__":
    main()
