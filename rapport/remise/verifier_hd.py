"""Contrôler la cohorte et recalculer les statistiques de distance sans les masques."""
from pathlib import Path
import ast
import pandas as pd
import numpy as np

base = Path(__file__).resolve().parent
d = base / "sources_unet"
def lire(nom):
    return pd.read_csv(d / nom, sep=";", decimal=",")

def fonction(fichier):
    arbre = ast.parse(fichier.read_text(encoding="utf-8-sig"))
    return ast.dump(next(f for f in arbre.body if isinstance(f, ast.FunctionDef) and f.name=="hausdorff"))

assert fonction(d/"HausdorffV2.py")==fonction(base.parents[1]/"src/metriques.py")
p = lire("HD_patients.csv")
s = lire("HD_synthese.csv")
v = lire("patients.csv").set_index("patient", verify_integrity=True)
g = pd.read_csv(d/"dice_git.csv").set_index("patient", verify_integrity=True)
assert len(v)==32 and set(v.index)==set(g.index)
assert set(v.index[v.hors_developpement==0])=={"prostate_"+i for i in ("00","01","02","41")}
assert len(p)==92 and not p.duplicated(["patient","region"]).any()
assert (p.statut=="ok").all() and np.isfinite(p[["HD_mm","HD95_mm"]]).all().all()
assert (p.HD_mm>=p.HD95_mm).all() and (p.HD95_mm>=0).all()
assert (p.pli==p.patient.map(g.fold)).all() and (p.pli==p.patient.map(v.pli)).all()
assert (p.hors_developpement==p.patient.map(v.hors_developpement)).all()
assert len(s)==6 and not s.duplicated(["region","groupe"]).any()
for zone in ("prostate","PZ","TZ"):
    a=p[p.region==zone]
    assert set(a.patient)==set(v.index)-(set() if zone=="prostate" else {"prostate_18","prostate_32"})
    for groupe,t in [("tous",a),("hors_developpement",a[a.hors_developpement==1])]:
        r=s[(s.region==zone)&(s.groupe==groupe)].iloc[0]
        assert r.n_valides==r.n_eligibles==len(t) and r.n_vides==0
        for k in ["HD","HD95"]:
            x=t[k+"_mm"]
            np.testing.assert_allclose([x.mean(),x.median(),x.std(ddof=1)],
                [r[k+"_"+m+"_mm"] for m in ["moyenne","mediane","ecart_type"]],rtol=1e-8)
        print(zone,groupe,len(t),"OK")
print(p[p.region=="prostate"].nlargest(4,"HD_mm").to_string(index=False))
print(p[p.region=="prostate"].nlargest(3,"HD95_mm").to_string(index=False))
