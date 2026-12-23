"""Réunir les chiffres calculés et les figures dans une page HTML autonome."""
from base64 import b64encode

from .accord import TITRES, FIG, lire, SORTIE


def image(nom):
    contenu = b64encode((FIG / f"{nom}.png").read_bytes()).decode()
    return f'<img alt="{nom}" src="data:image/png;base64,{contenu}">'


def tableau(t):
    def nombre(v):
        return (f"{v:.2g}" if 0 < abs(v) < .01 else f"{v:.3f}").replace(".", ",")
    return t.to_html(index=False, na_rep="—", float_format=nombre, border=0)


def generer():
    t = lire("statistiques")
    html = """<!doctype html><html lang="fr"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>IRM de la prostate | Phase 3</title>
    <style>body{font:16px/1.5 system-ui;color:#143755;max-width:1150px;margin:3% auto;padding:1rem}
    h1,h2,summary{color:#066874}section{overflow:auto}img{max-width:100%;display:block;margin:auto}
    th,td{padding:7px;text-align:right}tr:nth-child(even){background:#edf5f6}
    table{width:100%;border-collapse:collapse;font-size:.87rem}summary{cursor:pointer;font-weight:bold}
    details{padding:12px;background:#f4f8f9;margin:12px 0}th{background:#16405e;color:white}</style>
    <h1>Volumes prostatiques et accord des méthodes</h1>
    <p>Phase 3 du prototype pédagogique IRM-ProsLab. A désigne la croissance de région et B le contour actif.
    Les sept cas appariés figurent une fois par initialisation. Les quatre cas de développement restent séparés.</p>
    <p>Les volumes sont en mL. Le biais est la moyenne des différences annoncées dans chaque titre.
    Les limites d’accord décrivent les écarts individuels. L’IC du biais décrit la précision de la moyenne.
    Les petits groupes et les cas extrêmes invitent à la prudence.</p>"""
    libelles = dict(groupe="Groupe", initialisation="Départ", methode="Méthode", n="Paires",
                    biais_ml="Biais", IC95_bas_ml="IC bas", IC95_haut_ml="IC haut",
                    limite_basse_ml="Limite basse", limite_haute_ml="Limite haute",
                    erreur_absolue_ml="Écart absolu moyen", p_t="p Student",
                    p_wilcoxon="p Wilcoxon", p_holm_secondaire="p Holm")
    for code, titre in TITRES.items():
        lignes = t[t.comparaison==titre]
        html += f"<h2>{titre}</h2><section>{tableau(lignes[list(libelles)].rename(columns=libelles))}</section>"
        if lignes.exclus.notna().any():
            html += "<p>Pour A automatique sur les sept, prostate_42 est exclu ici car le masque est vide et ses diamètres sont indéfinis.</p>"
        html += '<details '+('open' if code=="expert" else '')+'><summary>Graphique de Bland-Altman</summary>'
        html += image("accord_"+code)+"</details>"
    html += """<h2>Effets de l’espacement et des erreurs de contour</h2>
    <p>La variation absolue est rapportée au volume natif de chaque méthode. Le pas Z doublé ou triplé
    simule une réduction du nombre de coupes. Les courbes de Dice utilisent les tiers inférieur, moyen et supérieur de la référence.</p>"""
    for nom in ["anisotropie","niveaux","extremes"]:
        html += image(nom)
    html += """<p>Données et figures dérivées du Medical Segmentation Decathlon, Antonelli et al. (2022), CC BY-SA 4.0.
    Analyse réalisée avec l’aide de Codex. Usage pédagogique uniquement.</p></html>"""
    (SORTIE/"synthese.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    generer()
