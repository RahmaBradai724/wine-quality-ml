import json, sys
import pandas as pd
d = json.load(open("data.json", encoding="utf-8"))
df = pd.read_csv(sys.argv[1]).drop_duplicates()
d["scale"] = [[fr, round(float(df[c].mean()), 4), round(float(df[c].std()), 4)]
              for fr, c in [("Sulfites totaux", "total sulfur dioxide"), ("Sucre résiduel", "residual sugar"),
                            ("Alcool", "alcohol"), ("Densité", "density")]]
t = open("template.html", encoding="utf-8").read()
open("index.html", "w", encoding="utf-8").write(t.replace("__DATA__", json.dumps(d, ensure_ascii=False, separators=(",", ":"))))
print(d["scale"])
