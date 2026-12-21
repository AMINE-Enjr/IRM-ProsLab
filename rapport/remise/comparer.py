"""Comparer les quatre mesures aux mêmes volumes experts, sans compter deux fois un patient."""
from pathlib import Path
import pandas as pd
import numpy as np

ici = Path(__file__).resolve().parent
def lire(nom):
    return pd.read_csv(nom, sep=";", decimal=",", na_values="ND")

u = lire(ici/"sources_unet/patients.csv").set_index("patient", verify_integrity=True)
scores = pd.read_csv(ici/"sources_unet/dice_git.csv").set_index("patient")
v = lire("results/phase3/volumes.csv")
expert = v[v.methode=="expert"].set_index("cas", verify_integrity=True)
b = lire("results/evaluation_28/bilan_v2.csv")
assert len(u)==32 and set(u.index)==set(expert.index)==set(scores.index)
np.testing.assert_allclose(u.prostate_reference_ml, expert.loc[u.index,"voxels_ml"], atol=.0001)
np.testing.assert_allclose(u.prostate_dice, scores.loc[u.index,"whole"], atol=1e-7)
assert (scores.loc[u.index,"fold"]==u.pli).all()
ids = u.index[u.hors_developpement==1]
assert len(ids)==28
ref = expert.loc[ids,"voxels_ml"]
def bilan(nom,x,dice=None):
    e=x-ref
    assert len(e)==28 and e.notna().all()
    return dict(methode=nom,n=len(e),dice=dice.mean() if dice is not None else None,
                biais_ml=e.mean(),erreur_absolue_ml=e.abs().mean(),
                erreur_absolue_pct=(100*e.abs()/ref).mean())
lignes=[bilan("Ellipsoïde expert",expert.loc[ids,"ellipsoide_ml"])]
for nom in ["A","B"]:
    t=b[(b.initialisation=="automatique")&(b.methode==nom)].set_index("cas",verify_integrity=True)
    assert set(t.index)==set(ids)
    lignes.append(bilan(nom,t.volume_ml,t.dice))
lignes.append(bilan("U-Net V2",u.loc[ids,"prostate_unet_v2_ml"],u.loc[ids,"prostate_dice"]))
table=pd.DataFrame(lignes)
print(table.to_string(index=False))
table.to_csv(ici/"comparaison_28.csv",sep=";",decimal=",",index=False,float_format="%.6f")
print(b.groupby(["groupe","initialisation","methode"])[["dice","erreur_absolue_pct","HD_mm","HD95_mm"]].mean().round(4).to_string())

