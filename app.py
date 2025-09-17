# -*- coding: utf-8 -*-
import os, calendar
from datetime import date, datetime
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# --- Hugging Face Hub (persistance) ---
from huggingface_hub import HfApi, hf_hub_download

HF_TOKEN = os.environ.get("HF_TOKEN")  # défini dans Settings > Secrets de ta Space
HF_DATASET_REPO = "Romain2786/data"  # <-- remplace par ton dataset repo (user/org)/name

# ============================
# CONFIG DE BASE
# ============================
st.set_page_config(page_title="Affectations quotidiennes – Saisie & Analyse", layout="wide")
DATA_DIR   = "data"
AFF_FILE   = os.path.join(DATA_DIR, "affectations.csv")
AGENTS_FILE= os.path.join(DATA_DIR, "agents.csv")

CATEGORIES = [
    "Référent qualités",
    "Métrologie",
    "Gestion des stocks",
    "H/S",
    "Référents paillasses",
]

# ============================
# UTILITAIRES I/O
# ============================
def ensure_storage():
    os.makedirs(DATA_DIR, exist_ok=True)

def _download_from_hub(filename: str):
    """Télécharge filename depuis le dataset repo vers data/ (si dispo)."""
    try:
        hf_hub_download(
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            filename=filename,
            token=HF_TOKEN,
            local_dir=DATA_DIR,
            local_dir_use_symlinks=False
        )
    except Exception:
        # pas encore de fichier sur le Hub -> on créera localement
        pass

def _upload_to_hub(local_path: str, path_in_repo: str, msg: str):
    """Upload d'un fichier local vers le dataset repo."""
    try:
        api = HfApi()
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=path_in_repo,
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            token=HF_TOKEN,
            commit_message=msg,
        )
    except Exception as e:
        st.warning(f"⚠️ Échec upload vers Hugging Face ({path_in_repo}) : {e}")

def load_data():
    """Lecture robuste des CSV + normalisation colonnes.
       Sources: télécharge depuis le Hub si dispo, puis lit localement.
    """
    ensure_storage()

    # tenter de récupérer la dernière version depuis le Hub
    _download_from_hub("affectations.csv")
    _download_from_hub("agents.csv")

    # si absent localement, créer des fichiers vides
    if not os.path.exists(AFF_FILE):
        pd.DataFrame(columns=["date","agent","categorie","equipement"]).to_csv(AFF_FILE, index=False)
    if not os.path.exists(AGENTS_FILE):
        pd.DataFrame({"agent": []}).to_csv(AGENTS_FILE, index=False)

    # --- affectations.csv ---
    aff = pd.read_csv(
        AFF_FILE,
        sep=",",                      # CSV à virgules
        skipinitialspace=True,        # tolère "date, agent, ..."
        keep_default_na=False,
        on_bad_lines="skip"
    )
    # normalisation entêtes
    aff.columns = aff.columns.str.strip().str.lower()
    for col in ["date", "agent", "categorie", "equipement"]:
        if col not in aff.columns:
            aff[col] = "" if col != "equipement" else 0

    aff["agent"]     = aff["agent"].astype("string").str.strip()
    aff["categorie"] = aff["categorie"].astype("string").str.strip()
    aff["date"] = pd.to_datetime(
        aff["date"].astype(str).str.strip(),
        errors="coerce", dayfirst=True, infer_datetime_format=True
    )
    aff = aff.dropna(subset=["date"]).reset_index(drop=True)
    aff["equipement"] = pd.to_numeric(aff["equipement"], errors="coerce").fillna(0).astype("Int64")

    # --- agents.csv (lecture tolérante 1ère colonne) ---
    try:
        ag = pd.read_csv(
            AGENTS_FILE,
            sep=",",
            skipinitialspace=True,
            header=None, usecols=[0], names=["agent"],
            keep_default_na=False, on_bad_lines="skip"
        )
    except Exception:
        ag = pd.DataFrame({"agent": []})
    ag["agent"] = ag["agent"].astype("string").str.strip()
    ag = ag[ag["agent"] != ""]

    return aff, ag

def save_affectations(df: pd.DataFrame):
    """Écrit localement + pousse sur le Hub (dates FR)."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.strftime("%d/%m/%Y")
    out["agent"] = out["agent"].astype("string").str.strip()
    out["categorie"] = out["categorie"].astype("string").str.strip()
    out["equipement"] = pd.to_numeric(out.get("equipement", 0), errors="coerce").fillna(0).astype(int)
    out = out[["date","agent","categorie","equipement"]]
    out.to_csv(AFF_FILE, index=False)

    # push vers le Hub
    if HF_TOKEN and HF_DATASET_REPO:
        _upload_to_hub(AFF_FILE, "affectations.csv", "update affectations")

def save_agents(df: pd.DataFrame):
    """Écrit localement + pousse agents.csv sur le Hub."""
    df_out = df.copy()
    df_out["agent"] = df_out["agent"].astype("string").str.strip()
    df_out = df_out[df_out["agent"]!=""]
    df_out.to_csv(AGENTS_FILE, index=False, header=False)

    if HF_TOKEN and HF_DATASET_REPO:
        _upload_to_hub(AGENTS_FILE, "agents.csv", "update agents")

def list_agents(aff: pd.DataFrame, ag: pd.DataFrame):
    base = sorted(set(aff["agent"].dropna().tolist()))
    if not ag.empty:
        base = sorted(set(base).union(set(ag["agent"].dropna().tolist())))
    return base

def add_affectation(when: date, who: str, cat: str, equipement: bool):
    aff, _ = load_data()
    new_row = pd.DataFrame([{
        "date": pd.to_datetime(when),
        "agent": who.strip(),
        "categorie": cat.strip(),
        "equipement": int(bool(equipement))
    }])
    aff = pd.concat([aff, new_row], ignore_index=True)
    save_affectations(aff)
    return f"Ajout: {when.strftime('%d/%m/%Y')} • {who} • {cat}{' (Équipement)' if equipement else ''}"

def remove_affectation(when: date, who: str, cat: str, equipement: bool):
    aff, _ = load_data()
    if "equipement" not in aff.columns:
        aff["equipement"] = pd.Series([0]*len(aff), dtype="Int64")
    eq = int(bool(equipement))
    mask = (
        (aff["date"].dt.date == when) &
        (aff["agent"] == who.strip()) &
        (aff["categorie"] == cat.strip()) &
        (aff["equipement"].fillna(0).astype(int) == eq)
    )
    idx = aff[mask].index
    if len(idx)==0:
        return "Aucune affectation correspondante à supprimer."
    last_idx = idx[-1]
    row = aff.loc[last_idx].copy()
    aff = aff.drop(index=last_idx).reset_index(drop=True)
    save_affectations(aff)
    return f"Suppression: {row['date'].date().strftime('%d/%m/%Y')} • {row['agent']} • {row['categorie']}{' (Équipement)' if eq else ''}"

# ============================
# SIDEBAR : données & export
# ============================
with st.sidebar:
    st.header("⚙️ Données")
    aff, ag = load_data()
    st.caption("• Données persistées dans un Dataset Hugging Face.\n• Ajoute des agents si besoin.")
    new_agent = st.text_input("Ajouter un agent (optionnel)")
    if st.button("Ajouter l’agent"):
        if new_agent.strip():
            ag = pd.concat([ag, pd.DataFrame({"agent":[new_agent.strip()]})], ignore_index=True).drop_duplicates()
            save_agents(ag)
            st.success(f"Agent ajouté : {new_agent.strip()}")

    if st.button("Exporter les affectations (CSV)"):
        st.download_button(
            "Télécharger",
            data=aff.to_csv(index=False).encode("utf-8"),
            file_name=f"affectations_{date.today().isoformat()}.csv",
            mime="text/csv",
            use_container_width=True
        )

# Recharge après éventuel ajout
aff, ag = load_data()
agents_options = list_agents(aff, ag)

st.title("📅 Affectations quotidiennes – Saisie & Analyse")

# =============================
# 1) BLOC SAISIE
# =============================
left, mid, right = st.columns([2,1,2], gap="large")

with left:
    st.subheader("Saisie")
    d = st.date_input("Date", value=date.today(), format="DD/MM/YYYY")
    c1, c2 = st.columns([3,2])
    with c1:
        agent = st.selectbox("Agent", options=["— saisir un nom —"] + agents_options, index=0)
    with c2:
        new_name = st.text_input("…ou saisir un nouveau", value="")
        if new_name.strip():
            agent = new_name.strip()

    col_cat, col_eq = st.columns([2,1])
    with col_cat:
        categorie = st.selectbox("Catégorie", options=CATEGORIES, index=0)
    with col_eq:
        equipement = st.checkbox("Équipement", value=False)

    b1, b2 = st.columns([1,1])
    last_action_placeholder = st.empty()

    if b1.button("➕ Valider l’affectation", use_container_width=True):
        if not agent or agent.startswith("—"):
            last_action_placeholder.warning("Choisis un agent (ou saisis un nouveau).")
        else:
            msg = add_affectation(d, agent, categorie, equipement)
            last_action_placeholder.success(msg)
            aff, ag = load_data()
            if agent not in ag["agent"].tolist():
                ag = pd.concat([ag, pd.DataFrame({"agent":[agent]})], ignore_index=True).drop_duplicates()
                save_agents(ag)

    if b2.button("➖ Annuler cette affectation", use_container_width=True):
        if not agent or agent.startswith("—"):
            last_action_placeholder.warning("Choisis un agent (ou saisis un nouveau).")
        else:
            msg = remove_affectation(d, agent, categorie, equipement)
            last_action_placeholder.info(msg)

with right:
    st.subheader("Derniers mouvements")
    if aff.empty:
        st.info("Aucune affectation enregistrée pour l’instant.")
    else:
        last10 = aff.sort_values("date", ascending=False).head(10)
        df_show = last10.copy()
        df_show["date"] = pd.to_datetime(df_show["date"], errors="coerce").dt.strftime("%d/%m/%Y")
        df_show["equipement"] = df_show["equipement"].fillna(0).astype(int)
        st.dataframe(df_show, use_container_width=True, height=260)

st.markdown("---")

# =============================
# 2) ANALYSE (Dates + Agent + Catégorie + Équipement)
# =============================
st.subheader("Analyse par plage de dates")

if aff.empty:
    min_d = max_d = date.today()
else:
    min_d = aff["date"].min().date()
    max_d = aff["date"].max().date()

cA, cB, cC, cD, cE = st.columns([1,1,1.4,1.4,1.1])

with cA:
    d1 = st.date_input("Du", value=min_d, min_value=min_d, max_value=max_d, format="DD/MM/YYYY", key="du")
with cB:
    d2 = st.date_input("Au", value=max_d, min_value=min_d, max_value=max_d, format="DD/MM/YYYY", key="au")

all_agents = sorted(list_agents(aff, ag))
all_categories = CATEGORIES

with cC:
    agent_opt = ["Tous"] + all_agents
    agent_sel = st.selectbox("Agent", options=agent_opt, index=0)
with cD:
    categ_opt = ["Toutes"] + all_categories
    categ_sel = st.selectbox("Catégorie", options=categ_opt, index=0)
with cE:
    eq_opt = ["Tous", "Oui", "Non"]
    eq_sel = st.selectbox("Équipement", options=eq_opt, index=0)

mask_date  = (aff["date"].dt.date >= d1) & (aff["date"].dt.date <= d2)
mask_agent = True if agent_sel == "Tous"   else (aff["agent"] == agent_sel)
mask_categ = True if categ_sel == "Toutes" else (aff["categorie"] == categ_sel)

# Série booléenne pour equipement
if eq_sel == "Tous":
    mask_eq = pd.Series(True, index=aff.index)
elif eq_sel == "Oui":
    mask_eq = (aff["equipement"].fillna(0).astype(int) == 1)
else:
    mask_eq = (aff["equipement"].fillna(0).astype(int) == 0)

sub = aff.loc[mask_date & mask_agent & mask_categ & mask_eq].copy()

# ====== TABLEAU 1 : Nb de jours par catégorie (mois + Total) ======
st.markdown("### Tableau – Nb de jours par catégorie")
if sub.empty:
    st.info("Aucune donnée pour ces filtres.")
else:
    sub["mois"] = sub["date"].dt.month
    pivot_cat = sub.groupby(["categorie","mois"], dropna=False).size().unstack(fill_value=0)
    mois_index = list(range(1,13))
    pivot_cat = pivot_cat.reindex(columns=mois_index, fill_value=0)
    for c in CATEGORIES:
        if c not in pivot_cat.index:
            pivot_cat.loc[c] = [0]*12
    pivot_cat = pivot_cat.loc[CATEGORIES]
    pivot_cat["Total"] = pivot_cat.sum(axis=1)
    total_row = pd.DataFrame([pivot_cat.sum(axis=0)], index=["Total"])
    tableau1 = pd.concat([pivot_cat, total_row], axis=0)
    mois_noms = ["Janvier","Février","Mars","Avril","Mai","Juin","Juillet","Août","Septembre","Octobre","Novembre","Décembre","Total"]
    tableau1.columns = mois_noms
    st.dataframe(tableau1, use_container_width=True, height=260)

# ====== TABLEAU 2 : Nb de jours par agent (mois + Total) ======
st.markdown("### Tableau – Nb de jours par agent")
if sub.empty:
    st.info("Aucune donnée pour ces filtres.")
else:
    sub["mois"] = sub["date"].dt.month
    pivot_ag = sub.groupby(["agent","mois"], dropna=False).size().unstack(fill_value=0)
    pivot_ag = pivot_ag.reindex(columns=list(range(1,13)), fill_value=0)

    if agent_sel == "Tous":
        pivot_ag["Total"] = pivot_ag.sum(axis=1)
        pivot_ag = pivot_ag[pivot_ag["Total"] > 0].sort_values("Total", ascending=False)
        total_row = pd.DataFrame([pivot_ag.sum(axis=0)], index=["Total"])
        tableau2 = pd.concat([pivot_ag.drop(columns=[]), total_row], axis=0)
    else:
        if agent_sel not in pivot_ag.index:
            pivot_ag.loc[agent_sel] = [0]*12
        pivot_ag = pivot_ag.loc[[agent_sel]]
        pivot_ag["Total"] = pivot_ag.sum(axis=1)
        total_row = pd.DataFrame([pivot_ag.sum(axis=0)], index=["Total"])
        tableau2 = pd.concat([pivot_ag, total_row], axis=0)

    mois_noms = ["Janvier","Février","Mars","Avril","Mai","Juin","Juillet","Août","Septembre","Octobre","Novembre","Décembre","Total"]
    tableau2.columns = mois_noms
    st.dataframe(tableau2, use_container_width=True, height=520)

# =============================
# 3) CALENDRIER (filtré Agent/Catégorie/Équipement)
# =============================
st.markdown("### Calendrier du mois")

today = date.today()
if "cal_year" not in st.session_state:  st.session_state.cal_year  = today.year
if "cal_month" not in st.session_state: st.session_state.cal_month = today.month
if "selected_date" not in st.session_state: st.session_state.selected_date = None

# Filtres globaux (hors plage Du/Au) → séries booléennes
mask_agent_all = pd.Series(True, index=aff.index) if agent_sel=="Tous" else (aff["agent"]==agent_sel)
mask_categ_all = pd.Series(True, index=aff.index) if categ_sel=="Toutes" else (aff["categorie"]==categ_sel)
if eq_sel == "Tous":
    mask_eq_all = pd.Series(True, index=aff.index)
elif eq_sel == "Oui":
    mask_eq_all = (aff["equipement"].fillna(0).astype(int)==1)
else:
    mask_eq_all = (aff["equipement"].fillna(0).astype(int)==0)

aff_fc = aff.loc[mask_agent_all & mask_categ_all & mask_eq_all].copy()

def dates_with_data(year, month):
    if aff_fc.empty: return set()
    month_mask = (aff_fc["date"].dt.year==year) & (aff_fc["date"].dt.month==month)
    return set(aff_fc.loc[month_mask, "date"].dt.date.tolist())

FR_MONTHS = ["","Janvier","Février","Mars","Avril","Mai","Juin","Juillet","Août","Septembre","Octobre","Novembre","Décembre"]
c_prev, c_title, c_next, _ = st.columns([0.6,2.2,0.6,5], gap="small")
with c_prev:
    if st.button("◀", key="cal_prev", use_container_width=True):
        m = st.session_state.cal_month - 1
        y = st.session_state.cal_year
        if m < 1: m, y = 12, y-1
        st.session_state.cal_month, st.session_state.cal_year = m, y
with c_title:
    st.markdown(f"#### {FR_MONTHS[st.session_state.cal_month]} {st.session_state.cal_year}")
with c_next:
    if st.button("▶", key="cal_next", use_container_width=True):
        m = st.session_state.cal_month + 1
        y = st.session_state.cal_year
        if m > 12: m, y = 1, y+1
        st.session_state.cal_month, st.session_state.cal_year = m, y

left_cal, right_panel = st.columns([2,3], gap="large")

with left_cal:
    wd = ["Lu","Ma","Me","Je","Ve","Sa","Di"]
    cols = st.columns(7)
    for i, dlabel in enumerate(wd):
        cols[i].markdown(f"**{dlabel}**")

    cal = calendar.Calendar(firstweekday=0)  # lundi
    year, month = st.session_state.cal_year, st.session_state.cal_month
    marked = dates_with_data(year, month)

    for week in cal.monthdatescalendar(year, month):
        cols = st.columns(7)
        for i, day in enumerate(week):
            if day.month != month:
                cols[i].markdown("&nbsp;"); continue
            has_data = (day in marked)
            label = f"{'🟢 ' if has_data else ''}{day.day}"
            if cols[i].button(label, key=f"cal_{day.isoformat()}", use_container_width=True):
                st.session_state.selected_date = day

with right_panel:
    st.markdown("#### Affectations du jour sélectionné")
    sel = st.session_state.selected_date
    if sel is None:
        st.info("Clique un jour dans le calendrier pour afficher le détail.")
    else:
        if aff_fc.empty:
            st.warning("Aucune donnée avec ces filtres.")
        else:
            day_mask = (aff_fc["date"].dt.date == sel)
            day_df = aff_fc.loc[day_mask, ["date","agent","categorie","equipement"]].copy()
            if day_df.empty:
                st.warning(f"Aucune affectation le {sel.strftime('%d/%m/%Y')} pour ces filtres.")
            else:
                day_df["date"] = day_df["date"].dt.strftime("%d/%m/%Y")
                day_df["equipement"] = day_df["equipement"].fillna(0).astype(int).map({0:"Non",1:"Oui"})
                st.dataframe(
                    day_df.rename(columns={"date":"Date","agent":"Agent","categorie":"Catégorie","equipement":"Équipement"}),
                    use_container_width=True, height=240
                )

# =============================
# 4) GRAPHIQUES (sur sub)
# =============================
if not sub.empty:
    st.markdown("### Graphiques")

    # 2 premiers graphes
    g1, g2 = st.columns(2)

    with g1:
        sub["mois"] = sub["date"].dt.month
        cat_month = sub.groupby(["mois","categorie"], dropna=False).size().reset_index(name="nb")
        pivot = cat_month.pivot(index="mois", columns="categorie", values="nb").fillna(0).sort_index()
        fig1, ax1 = plt.subplots()
        pivot.plot(ax=ax1)
        ax1.set_title("Nb de jours par catégorie (mensuel)")
        ax1.set_xlabel("Mois"); ax1.set_ylabel("Jours")
        ax1.set_xticks(range(1,13))
        st.pyplot(fig1, use_container_width=True)

    with g2:
        by_agent = sub.groupby("agent").size().sort_values(ascending=False)
        fig2, ax2 = plt.subplots()
        by_agent.plot(kind="bar", ax=ax2)
        ax2.set_title("Nb de jours par agent")
        ax2.set_xlabel("Agent"); ax2.set_ylabel("Jours")
        ax2.tick_params(axis='x', labelrotation=45)
        st.pyplot(fig2, use_container_width=True)

    # 3e graphe : Taux équipement dans paillasse (donut) — compact
    st.markdown("#### Taux équipement dans paillasse")
    sub_pail = sub[sub["categorie"] == "Référents paillasses"].copy()

    if sub_pail.empty:
        st.info("Aucune donnée 'Référents paillasses' avec ces filtres.")
    else:
        equip_ct = (sub_pail["equipement"].fillna(0).astype(int) == 1).sum()
        nonequip_ct = (sub_pail["equipement"].fillna(0).astype(int) == 0).sum()

        fig3, ax3 = plt.subplots(figsize=(3.5, 3.5))
        wedges, texts, autotexts = ax3.pie(
            [nonequip_ct, equip_ct],
            labels=["Paillasse", "Équipement"],
            autopct="%1.0f%%",
            startangle=90,
            wedgeprops={"width": 0.4}
        )
        for t in texts: t.set_fontsize(9)
        for at in autotexts: at.set_fontsize(9)
        ax3.axis("equal")
        st.pyplot(fig3, use_container_width=False)
