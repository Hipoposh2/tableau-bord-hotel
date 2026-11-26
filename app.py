import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration générale de la page
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Pilotage Hôtelier — Lisbonne & Algarve",
    page_icon="🏨",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Fonctions d'affichage à la française (identiques au notebook TD2)
# ---------------------------------------------------------------------------
def fr(nombre, decimales=0):
    return f"{nombre:,.{decimales}f}".replace(",", " ").replace(".", ",")

def pc(proportion):
    return f"{100 * proportion:.1f}".replace(".", ",") + " %"

# ---------------------------------------------------------------------------
# Étape 1 : Chargement et nettoyage des données (mis en cache)
# ---------------------------------------------------------------------------
@st.cache_data
def charger_et_nettoyer_donnees(chemin="reservations_hotels.csv"):
    donnees = pd.read_csv(chemin)
    anomalies = (
        donnees["enfants"].isna()
        | (donnees["prix_nuit"] < 0)
        | (donnees["nuits"] == 0)
        | ((donnees["adultes"].fillna(0) + donnees["enfants"].fillna(0)) == 0)
        | (donnees["prix_nuit"] > 1000)
        | (donnees["adultes"] > 20)
        | (donnees["enfants"] >= 10)
    )
    propres = donnees[~anomalies].copy()
    propres["enfants"] = propres["enfants"].astype(int)
    propres["ca"] = propres["nuits"] * propres["prix_nuit"]
    propres["annee_mois"] = propres["date_arrivee"].str.slice(0, 7)
    propres["classe_delai"] = pd.cut(
        propres["delai_reservation"],
        bins=[-1, 7, 30, 90, 180, 365, 9999],
        labels=["0-7j", "8-30j", "31-90j", "91-180j", "181-365j", ">365j"],
    )
    return propres, int(anomalies.sum())

# ---------------------------------------------------------------------------
# Étape 3 : Entraînement du modèle sans fuite de données (mis en cache)
# ---------------------------------------------------------------------------
@st.cache_resource
def entrainer_modele(propres):
    features_cols = [
        "hotel", "annee", "mois", "delai_reservation", "nuits",
        "adultes", "enfants", "segment", "type_client",
        "client_habitue", "annulations_precedentes", "depot",
        "prix_nuit", "demandes_speciales",
    ]
    cat_cols = ["hotel", "segment", "type_client", "depot"]

    X = pd.get_dummies(propres[features_cols], columns=cat_cols, dtype=int)
    y = propres["annulee"]

    masque_train = propres["date_arrivee"] < "2017-01-01"
    masque_test = propres["date_arrivee"] >= "2017-01-01"

    X_train, y_train = X[masque_train], y[masque_train]
    X_test, y_test = X[masque_test], y[masque_test]

    modele = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    modele.fit(X_train, y_train)
    y_proba_test = modele.predict_proba(X_test)[:, 1]

    return modele, X.columns.tolist(), features_cols, cat_cols, y_test.to_numpy(), y_proba_test

# Chargement initial
try:
    propres, nb_retirees = charger_et_nettoyer_donnees()
except FileNotFoundError:
    st.error("Le fichier `reservations_hotels.csv` est introuvable à la racine du dépôt.")
    st.stop()

modele, colonnes_X, features_cols, cat_cols, y_test, y_proba_test = entrainer_modele(propres)

# ---------------------------------------------------------------------------
# En-tête et filtres latéraux
# ---------------------------------------------------------------------------
st.title("🏨 Tableau de bord — Suivi & Prévision des Annulations")
st.caption(
    f"Périmètre : {fr(len(propres))} réservations valides "
    f"({fr(nb_retirees)} anomalies écartées) · Arrivées de juillet 2015 à août 2017"
)

st.sidebar.header("🎛️ Filtres des indicateurs")
choix_hotel = st.sidebar.multiselect(
    "Hôtel",
    options=["Lisbonne", "Algarve"],
    default=["Lisbonne", "Algarve"],
)
choix_annee = st.sidebar.multiselect(
    "Année d'arrivée",
    options=sorted(propres["annee"].unique().tolist()),
    default=sorted(propres["annee"].unique().tolist()),
)
choix_segment = st.sidebar.multiselect(
    "Segment de réservation",
    options=sorted(propres["segment"].unique().tolist()),
    default=sorted(propres["segment"].unique().tolist()),
)

df_filtre = propres[
    propres["hotel"].isin(choix_hotel)
    & propres["annee"].isin(choix_annee)
    & propres["segment"].isin(choix_segment)
]

# ---------------------------------------------------------------------------
# Onglets principaux
# ---------------------------------------------------------------------------
onglet_kpi, onglet_analyse, onglet_outil = st.tabs([
    "📊 1. Indicateurs de gestion",
    "🔍 2. Analyse des annulations",
    "🎯 3. Outil de prévision (dès la réservation)",
])

# ===========================================================================
# ONGLET 1 : LES 5 INDICATEURS DE GESTION
# ===========================================================================
with onglet_kpi:
    if df_filtre.empty:
        st.warning("Aucune réservation ne correspond aux filtres sélectionnés.")
    else:
        realise = df_filtre[df_filtre["annulee"] == 0]
        annule = df_filtre[df_filtre["annulee"] == 1]

        taux_annul = df_filtre["annulee"].mean()
        ca_realise = realise["ca"].sum()
        nuits_vendues = realise["nuits"].sum()
        prix_moyen = ca_realise / nuits_vendues if nuits_vendues > 0 else 0.0
        ca_annule = annule["ca"].sum()

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Taux d'annulation", pc(taux_annul))
        c2.metric("CA réalisé", f"{fr(ca_realise, 0)} €")
        c3.metric("Nuits vendues", fr(nuits_vendues))
        c4.metric("Prix moyen / nuit", f"{fr(prix_moyen, 2)} €")
        c5.metric("CA annulé (perdu)", f"{fr(ca_annule, 0)} €")

        st.divider()
        st.subheader("Évolution mensuelle du chiffre d'affaires réalisé (€)")
        ca_mensuel = (
            realise.groupby(["annee_mois", "hotel"])["ca"]
            .sum()
            .unstack(fill_value=0)
            .sort_index()
        )
        st.bar_chart(ca_mensuel)

        st.subheader("Synthèse comparative par hôtel (sur la sélection)")
        lignes_synth = []
        for h, grp in df_filtre.groupby("hotel"):
            r_h = grp[grp["annulee"] == 0]
            a_h = grp[grp["annulee"] == 1]
            ca_r = r_h["ca"].sum()
            n_v = r_h["nuits"].sum()
            lignes_synth.append({
                "Hôtel": h,
                "Réservations": fr(len(grp)),
                "Taux d'annulation": pc(grp["annulee"].mean()),
                "CA réalisé (€)": fr(ca_r, 2),
                "Nuits vendues": fr(n_v),
                "Prix moyen / nuit (€)": fr(ca_r / n_v if n_v > 0 else 0, 2),
                "CA annulé (€)": fr(a_h["ca"].sum(), 2),
            })
        st.dataframe(pd.DataFrame(lignes_synth), use_container_width=True, hide_index=True)

# ===========================================================================
# ONGLET 2 : QUI ANNULE ?
# ===========================================================================
with onglet_analyse:
    if df_filtre.empty:
        st.warning("Aucune réservation ne correspond aux filtres sélectionnés.")
    else:
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.subheader("Taux d'annulation selon le délai de réservation (%)")
            taux_delai = (
                df_filtre.groupby("classe_delai", observed=False)["annulee"]
                .mean()
                .mul(100)
                .round(1)
            )
            st.bar_chart(taux_delai)

        with col_g2:
            st.subheader("Taux d'annulation selon le type de dépôt (%)")
            taux_depot = (
                df_filtre.groupby("depot")["annulee"]
                .mean()
                .mul(100)
                .round(1)
                .sort_values(ascending=False)
            )
            st.bar_chart(taux_depot)

        st.subheader("Taux d'annulation par segment de clientèle (%)")
        taux_seg = (
            df_filtre.groupby("segment")["annulee"]
            .agg(Réservations="count", Taux="mean")
            .sort_values("Taux", ascending=False)
        )
        taux_seg["Taux (%)"] = (taux_seg["Taux"] * 100).round(1)
        st.bar_chart(taux_seg["Taux (%)"])

# ===========================================================================
# ONGLET 3 : OUTIL DE PRÉVISION DÈS LA RÉSERVATION
# ===========================================================================
with onglet_outil:
    st.subheader("Évaluer le risque d'annulation d'une nouvelle réservation")
    st.info(
        "Cet outil n'utilise que les informations connues **au moment de la réservation** "
        "(aucune fuite de données). Modèle : régression logistique entraînée avant 2017."
    )

    col_form, col_res = st.columns([1.2, 1])

    with col_form:
        with st.form("form_prevision"):
            f1, f2 = st.columns(2)
            hotel_in = f1.selectbox("Hôtel", ["Lisbonne", "Algarve"])
            mois_in = f2.slider("Mois d'arrivée", 1, 12, 7)

            f3, f4 = st.columns(2)
            delai_in = f3.number_input("Délai avant arrivée (jours)", min_value=0, max_value=737, value=60)
            nuits_in = f4.number_input("Nombre de nuits", min_value=1, max_value=60, value=3)

            f5, f6 = st.columns(2)
            adultes_in = f5.number_input("Adultes", min_value=1, max_value=10, value=2)
            enfants_in = f6.number_input("Enfants", min_value=0, max_value=5, value=0)

            f7, f8 = st.columns(2)
            segment_in = f7.selectbox(
                "Segment",
                ["Agence en ligne", "Agence ou voyagiste", "Groupe", "Direct", "Entreprise", "Offert", "Aviation"],
            )
            type_client_in = f8.selectbox(
                "Type de client",
                ["Individuel", "Individuel lié", "Contrat", "Groupe"],
            )

            f9, f10 = st.columns(2)
            depot_in = f9.selectbox("Politique de dépôt", ["Sans dépôt", "Non remboursable", "Remboursable"])
            prix_in = f10.number_input("Prix moyen par nuit (€)", min_value=0.0, max_value=1000.0, value=105.0, step=5.0)

            f11, f12, f13 = st.columns(3)
            habitue_in = f11.selectbox("Client habitué ?", [0, 1], format_func=lambda x: "Oui" if x == 1 else "Non")
            annul_prec_in = f12.number_input("Annulations précédentes", min_value=0, max_value=30, value=0)
            demandes_in = f13.number_input("Demandes spéciales", min_value=0, max_value=5, value=0)

            seuil_in = st.slider(
                "Seuil d'alerte retenu (recommandation : 0,40 relance / 0,55 surbooking)",
                min_value=0.10,
                max_value=0.90,
                value=0.40,
                step=0.05,
            )
            soumis = st.form_submit_button("Calculer le risque d'annulation", use_container_width=True)

    with col_res:
        # Performances du modèle sur 2017 au seuil choisi
        pred_test_seuil = (y_proba_test >= seuil_in).astype(int)
        acc_s = accuracy_score(y_test, pred_test_seuil)
        prec_s = precision_score(y_test, pred_test_seuil, zero_division=0)
        rec_s = recall_score(y_test, pred_test_seuil, zero_division=0)

        st.markdown(f"**Performance du modèle sur 2017 au seuil `{fr(seuil_in, 2)}` :**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Exactitude", pc(acc_s))
        m2.metric("Précision", pc(prec_s))
        m3.metric("Rappel", pc(rec_s))

        st.divider()

        nouvelle_resa = pd.DataFrame([{
            "hotel": hotel_in,
            "annee": 2017,
            "mois": mois_in,
            "delai_reservation": delai_in,
            "nuits": nuits_in,
            "adultes": adultes_in,
            "enfants": enfants_in,
            "segment": segment_in,
            "type_client": type_client_in,
            "client_habitue": habitue_in,
            "annulations_precedentes": annul_prec_in,
            "depot": depot_in,
            "prix_nuit": prix_in,
            "demandes_speciales": demandes_in,
        }])

        X_new = pd.get_dummies(nouvelle_resa[features_cols], columns=cat_cols, dtype=int)
        X_new = X_new.reindex(columns=colonnes_X, fill_value=0)
        proba_annul = float(modele.predict_proba(X_new)[0, 1])

        st.metric("Probabilité estimée d'annulation", pc(proba_annul))
        st.progress(min(max(proba_annul, 0.0), 1.0))

        if proba_annul >= seuil_in:
            st.error(
                f"⚠️ **Alerte annulation** (probabilité {pc(proba_annul)} ≥ seuil {pc(seuil_in)}). "
                "Action conseillée : demander une confirmation / un dépôt ou intégrer au quota de surréservation."
            )
        else:
            st.success(
                f"✅ **Réservation jugée fiable** (probabilité {pc(proba_annul)} < seuil {pc(seuil_in)})."
            )
