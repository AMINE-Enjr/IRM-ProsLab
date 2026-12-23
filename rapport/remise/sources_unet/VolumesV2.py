"""Analyse locale des masques V2 hors pli. Aucun accès réseau, aucun entraînement."""
import csv
import json
import os
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import stats

DESKTOP = Path.home() / 'Desktop'
PROJECT = DESKTOP / 'IRM-ProsLab'
DATA = DESKTOP / 'Mini Project IRM/Mini Project IRM Prostate/Mini Project IRM Prostate/Task05_Prostate'
DEV = {'prostate_00','prostate_01','prostate_02','prostate_41'}
PARTIAL = {'prostate_18','prostate_32'}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load_rows(path, sep=','):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter=sep))


def write(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=';')
        w.writeheader()
        for r in rows:
            w.writerow({k:format(v,'.10g').replace('.',',') if isinstance(v,(float,np.floating))
                        else v for k,v in r.items()})


def measure(project, data):
    run = project / 'unet/runs_v2'
    folds = json.loads((run/'folds.json').read_text())
    check(folds == json.loads((project/'unet/folds.json').read_text()), 'Plis V2 incompatibles')
    ids = {pid:i for i,g in enumerate(folds,1) for pid in g}
    scores = load_rows(run/'patients.csv')
    check(len(ids)==len(scores)==32 and len(folds)==5 and sum(map(len,folds))==32
          and {r['patient'] for r in scores}==set(ids), 'Cohorte V2 incomplète ou dupliquée')
    refs = {r['cas']:float(r['prostate_ml'].replace(',','.'))
            for r in load_rows(project/'results/references.csv',';')}
    rows = []
    for r in sorted(scores,key=lambda row:row['patient']):
        pid = r['patient']
        fold = ids[pid]
        check(fold==int(r['fold']), 'Pli incorrect '+pid)
        name = pid+'.nii.gz'
        a = nib.load(data/'labelsTr'/name)
        b = nib.load(run/str(fold)/name)
        check(len(a.shape)==3 and a.shape==b.shape and np.allclose(a.affine,b.affine),
              'Grille incorrecte '+pid)
        check(a.header.get_xyzt_units()[0] in ('mm','unknown'), 'Unité spatiale '+pid)
        ml = float(np.prod(a.header.get_zooms()[:3],dtype=float))/1000
        y,p = np.asarray(a.dataobj),np.asarray(b.dataobj)
        check(np.isin(y,[0,1,2]).all() and np.isin(p,[0,1,2]).all(), 'Masque incorrect '+pid)
        row = dict(patient=pid,pli=fold,hors_developpement=int(pid not in DEV))
        for zone,k in [('prostate',0),('PZ',1),('TZ',2)]:
            if k and pid in PARTIAL:
                continue
            ref,pred = [(m==k if k else m>0) for m in (y,p)]
            n,m = int(ref.sum()),int(pred.sum())
            check(n>0, 'Référence vide '+pid+' '+zone)
            dice = 2*int((ref & pred).sum())/(n+m)
            check(abs(dice-float(r['whole' if not k else zone]))<1e-6,
                  'Dice incompatible avec V2 '+pid+' '+zone)
            if not k:
                check(abs(n*ml-refs[pid])<.01, 'Volume expert incohérent '+pid)
            for key,value in dict(reference_ml=n*ml,unet_v2_ml=m*ml,moyenne_ml=(m+n)*ml/2,
                                  difference_ml=(m-n)*ml,erreur_absolue_ml=abs(m-n)*ml,
                                  erreur_pct=100*(m-n)/n,erreur_absolue_pct=100*abs(m-n)/n,
                                  dice=dice).items():
                row[zone+'_'+key]=value
        rows.append(row)
    return rows


def summary(rows, zone, group):
    a,b = np.array([[r[zone+'_reference_ml'],r[zone+'_unet_v2_ml']] for r in rows
                    if zone+'_reference_ml' in r]).T
    d = b-a
    n = len(d)
    bias,sd = d.mean(), d.std(ddof=1)
    margin = stats.t.ppf(.975,n-1)*sd/np.sqrt(n)
    return dict(region=zone,groupe=group,n=n,reference_moyenne_ml=a.mean(),
                unet_v2_moyenne_ml=b.mean(),biais_ml=bias,ecart_type_ml=sd,
                limite_basse_ml=bias-1.96*sd,limite_haute_ml=bias+1.96*sd,
                IC95_biais_bas_ml=bias-margin,IC95_biais_haut_ml=bias+margin,
                erreur_absolue_moyenne_ml=abs(d).mean(),erreur_absolue_moyenne_pct=(100*abs(d)/a).mean(),
                RMSE_ml=np.sqrt(np.mean(d*d)),mediane_diff_ml=np.median(d))


def generate(project,data,desktop):
    rows=measure(project,data)
    extra=[r for r in rows if r['hors_developpement']]
    sums=[summary(rows,k,'Tous admissibles') for k in ('prostate','PZ','TZ')]
    sums.append(summary(extra,'prostate','Hors développement classique'))
    check([r['n'] for r in sums]==[32,30,30,28], 'Effectifs incorrects')
    fig,ax=plt.subplots(figsize=(10,6))
    fig.subplots_adjust(left=.12,right=.76,top=.83,bottom=.15)
    fig.text(.12,.92,'Accord des volumes prostatiques',fontsize=19,weight='bold',color='#173751')
    fig.text(.12,.865,'U-Net V2 hors pli et référence experte  /  32 patients  /  Bland–Altman',fontsize=11)
    ax.set_axisbelow(True)
    ax.grid(color='#e4ebef')
    ax.scatter([r['prostate_moyenne_ml'] for r in rows],[r['prostate_difference_ml'] for r in rows],
               color='#096e78',edgecolors='white',s=60,zorder=4)
    ax.axhline(0,color='#aaa',lw=1)
    for field,label,col in [('limite_haute_ml','Limite haute','#bd5529'),
                            ('biais_ml','Biais','#193e63'),('limite_basse_ml','Limite basse','#bd5529')]:
        v=sums[0][field]
        ax.axhline(v,color=col,ls='-' if field=='biais_ml' else '--')
        ax.text(1.025,v,label+'  '+f'{v:+.2f}'.replace('.',',')+' mL',transform=ax.get_yaxis_transform(),
                va='center',color=col,weight='bold')
    ax.margins(y=.13)
    ax.set(xlabel='Moyenne des deux volumes (mL)',ylabel='U-Net V2 − référence (mL)')
    fig.text(.12,.035,'Limites d’accord : biais ± 1,96 × écart-type des différences individuelles.',color='#526679')
    out=Path(tempfile.mkdtemp(prefix='Pour_Amine_',dir=desktop))
    fig.savefig(out/'bland_altman.png',dpi=220,bbox_inches='tight')
    plt.close(fig)
    write(out/'patients.csv',rows)
    write(out/'synthese.csv',sums)
    return out


if __name__=='__main__':
    folder=generate(PROJECT,DATA,DESKTOP)
    print('OK - 32 patients, 30 cas zonaux. Trois fichiers dans',folder)
    if os.name=='nt':
        os.startfile(folder)
