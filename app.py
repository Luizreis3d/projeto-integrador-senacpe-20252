import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

# ML imports
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, silhouette_score
from sklearn.model_selection import train_test_split

# Helpers for maps
try:
    import folium
    from streamlit_folium import st_folium
    FOLIUM_AVAILABLE = True
except Exception:
    FOLIUM_AVAILABLE = False

# -------------------------
# CONFIG
# -------------------------
st.set_page_config(page_title="Delegacia 5.0 — Painel Operacional", layout="wide")
st.title("🚓 Delegacia 5.0 — Painel Operacional")
st.caption("Versão ajustada para o feedback do professor: linguagem simples, filtros, clusters, anomalias e predição dinâmica.")

RANDOM_STATE = 42
CSV_PATH = "dataset_ocorrencias_delegacia_5.csv"

# -------------------------
# DATA LOADING & PREP
# -------------------------
@st.cache_data(show_spinner=False)
def load_and_prepare(path=CSV_PATH):
    df = pd.read_csv(path)
    # basic parsing - robust to different column names where possible
    if 'data_ocorrencia' in df.columns:
        df['data_ocorrencia'] = pd.to_datetime(df['data_ocorrencia'], errors='coerce')
    else:
        # try common alternatives
        for c in df.columns:
            if 'data' in c.lower():
                df['data_ocorrencia'] = pd.to_datetime(df[c], errors='coerce')
                break

    # derived time features
    df['ano'] = df['data_ocorrencia'].dt.year
    df['mes'] = df['data_ocorrencia'].dt.to_period('M').astype(str)
    df['hora'] = df['data_ocorrencia'].dt.hour.fillna(-1).astype(int)
    df['dia_semana'] = df['data_ocorrencia'].dt.day_name().fillna('Desconhecido')
    df['turno'] = df['hora'].apply(lambda h: 'Desconhecido' if h<0 else ('Madrugada' if h<6 else ('Manhã' if h<12 else ('Tarde' if h<18 else 'Noite'))))

    # target: risco alto se arma de fogo ou explosivos (ajuste conforme colunas)
    if 'arma_utilizada' in df.columns:
        df['risco_alto'] = df['arma_utilizada'].isin(['Arma de Fogo', 'Explosivos']).astype(int)
    else:
        # fallback: cria coluna com zeros se não existir
        df['risco_alto'] = 0

    # fill lat/lon if present
    if 'latitude' in df.columns:
        df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
    if 'longitude' in df.columns:
        df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')

    # small cleanup: fill missing categories
    for c in ['bairro','tipo_crime','sexo_suspeito','descricao_modus_operandi']:
        if c in df.columns:
            df[c] = df[c].fillna('Ignorado')
    return df

try:
    df = load_and_prepare(CSV_PATH)
    st.success(f"Dataset carregado automaticamente ({len(df):,} registros).")
except Exception as e:
    st.error("Erro ao carregar dataset. Verifique se 'dataset_ocorrencias_delegacia_5.csv' está na pasta do app.")
    st.exception(e)
    st.stop()

# -------------------------
# SIDEBAR: filtros
# -------------------------
st.sidebar.header("Filtros (use para focar análise)")
min_date = df['data_ocorrencia'].min()
max_date = df['data_ocorrencia'].max()
date_range = st.sidebar.date_input("Período", [min_date.date(), max_date.date()]) if pd.notnull(min_date) else None

bairros = ["Todos"] + sorted(df['bairro'].dropna().unique().tolist()) if 'bairro' in df.columns else ["Todos"]
tipo_crime_vals = ["Todos"] + sorted(df['tipo_crime'].dropna().unique().tolist()) if 'tipo_crime' in df.columns else ["Todos"]

bairro_sel = st.sidebar.selectbox("Bairro", bairros, index=0)
tipo_sel = st.sidebar.selectbox("Tipo de crime", tipo_crime_vals, index=0)
turno_sel = st.sidebar.multiselect("Turno (opcional)", options=["Madrugada","Manhã","Tarde","Noite"], default=[])

# apply filters
df_view = df.copy()
if date_range and len(date_range)==2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    df_view = df_view[(df_view['data_ocorrencia'] >= start) & (df_view['data_ocorrencia'] <= end + pd.Timedelta(days=1))]
if bairro_sel != "Todos":
    df_view = df_view[df_view['bairro'] == bairro_sel]
if tipo_sel != "Todos":
    df_view = df_view[df_view['tipo_crime'] == tipo_sel]
if turno_sel:
    df_view = df_view[df_view['turno'].isin(turno_sel)]

# -------------------------
# MAIN LAYOUT: TABS
# -------------------------
tab_overview, tab_clusters, tab_anom, tab_predict, tab_model, tab_report = st.tabs([
    "Overview", "Padrões (Agrupamentos)", "Ocorrências fora do padrão", "Predição de novo caso", "Modelo Preditivo", "Relatório/Download"
])

# -------------------------
# OVERVIEW TAB
# -------------------------
with tab_overview:
    st.header("Overview — O que você precisa saber rapidamente")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Ocorrências (filtro)", f"{len(df_view):,}")
    with c2:
        risco_pct = df_view['risco_alto'].mean() if len(df_view)>0 else 0
        st.metric("Proporção alto risco", f"{risco_pct:.1%}")
    with c3:
        if 'data_ocorrencia' in df_view.columns and pd.notnull(df_view['data_ocorrencia'].min()):
            st.metric("Período (dados)", f"{df_view['data_ocorrencia'].min().date()} → {df_view['data_ocorrencia'].max().date()}")
        else:
            st.metric("Período (dados)", "Não disponível")
    with c4:
        st.metric("Bairros distintos", df_view['bairro'].nunique() if 'bairro' in df_view.columns else "—")

    st.markdown("**Resumo rápido — linguagem para policial**")
    st.write(
        "Esse painel mostra onde e quando as ocorrências com maior risco para o policial (uso de arma/explosivos) acontecem. "
        "Use os filtros à esquerda para focar por período, bairro e tipo de crime. "
        "Abaixo você tem os gráficos principais: bairros com maior risco, distribuição por horário e um mapa."
    )

    # Top bairros por risco
    if 'bairro' in df_view.columns:
        st.subheader("Top bairros por risco médio")
        top_bairros = (df_view.groupby('bairro')['risco_alto']
                       .mean().sort_values(ascending=False).head(10).reset_index())
        top_bairros['risco_pct'] = (top_bairros['risco_alto']*100).round(1)
        st.dataframe(top_bairros[['bairro','risco_pct']].rename(columns={'risco_pct':'Risco (%)'}), use_container_width=True)
    else:
        st.info("Coluna 'bairro' não encontrada para ranking.")

    # Distribuição por hora/turno
    st.subheader("Quando acontecem os casos de maior risco?")
    if 'hora' in df_view.columns:
        hr = (df_view.groupby('hora')['risco_alto'].mean()).fillna(0)
        st.line_chart(hr)
        st.caption("Gráfico: proporção de ocorrências de alto risco por hora do dia.")
    else:
        st.info("Coluna 'hora' indisponível.")

    # Mapa
    st.subheader("Mapa de ocorrências (amostra)")
    if FOLIUM_AVAILABLE and {'latitude','longitude'}.issubset(df_view.columns):
        sample = df_view.dropna(subset=['latitude','longitude']).sample(min(1000, len(df_view)), random_state=RANDOM_STATE) if len(df_view)>0 else df_view
        if len(sample)>0:
            m = folium.Map(location=[sample['latitude'].mean(), sample['longitude'].mean()], zoom_start=12)
            for _, r in sample.iterrows():
                color = 'red' if int(r.get('risco_alto',0))==1 else 'blue'
                folium.CircleMarker(location=[r['latitude'], r['longitude']],
                                    radius=3, color=color, fill=True, fill_opacity=0.6,
                                    popup=f"{r.get('tipo_crime','')} | Risco: {int(r.get('risco_alto',0))}").add_to(m)
            st_folium(m, width=900, height=450)
        else:
            st.info("Sem coordenadas disponíveis na amostra.")
    else:
        st.info("Folium não disponível ou colunas latitude/longitude ausentes — mapa desativado.")

# -------------------------
# CLUSTERS TAB
# -------------------------
with tab_clusters:
    st.header("Padrões detectados — Agrupamentos de ocorrências")
    st.write("Agrupamos ocorrências com comportamento/tempo/local semelhantes para revelar padrões operacionais. "
             "Explicação simples: cada grupo contém ocorrências parecidas — útil para identificar rotas ou modus operandi recorrentes.")
    # Prepare features for clustering
    # Use: hora (cíclica), dia_semana (one-hot), bairro (one-hot), tipo_crime (one-hot)
    features = []
    Xc = pd.DataFrame()
    if 'hora' in df_view.columns:
        # hour cyclic
        Xc['hora_sin'] = np.sin(2*np.pi*(df_view['hora'].fillna(0)/24))
        Xc['hora_cos'] = np.cos(2*np.pi*(df_view['hora'].fillna(0)/24))
        features += ['hora_sin','hora_cos']
    if 'dia_semana' in df_view.columns:
        dummies = pd.get_dummies(df_view['dia_semana'], prefix='dia')
        Xc = pd.concat([Xc, dummies], axis=1)
        features += list(dummies.columns)
    if 'bairro' in df_view.columns:
        bd = pd.get_dummies(df_view['bairro'].astype(str), prefix='bairro', drop_first=True)
        # keep most frequent N bairros to avoid dimensional explosion
        top_b = df_view['bairro'].value_counts().index[:20]
        bd = pd.get_dummies(df_view['bairro'].astype(str), prefix='bairro').loc[:, [c for c in bd.columns if any(tb in c for tb in top_b)]]
        Xc = pd.concat([Xc, bd], axis=1)
        features += list(bd.columns)
    if 'tipo_crime' in df_view.columns:
        tc = pd.get_dummies(df_view['tipo_crime'].astype(str), prefix='crime', drop_first=True)
        Xc = pd.concat([Xc, tc], axis=1)
        features += list(tc.columns)

    # if too many NaNs or empty, handle gracefully
    if Xc.shape[0] == 0 or Xc.shape[1] == 0:
        st.info("Não há colunas suficientes para agrupar; verifique filtros/colunas.")
    else:
        # scale
        Xc_fill = Xc.fillna(0)
        try:
            # choose k by silhouette for a small range to be fast
            sil_scores = {}
            candidate_k = [2,3,4,5,6]
            for k in candidate_k:
                km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
                labels = km.fit_predict(Xc_fill)
                sil = silhouette_score(Xc_fill, labels) if len(set(labels))>1 else -1
                sil_scores[k] = sil
            best_k = max(sil_scores, key=lambda k: sil_scores[k])
            st.write("Sugestão de quantos grupos (k) baseada em Silhouette:", sil_scores)
        except Exception as e:
            best_k = 3
            st.warning("Cálculo de Silhouette falhou — usando k=3.")
        # final fit
        k_final = st.slider("Número de grupos (k)", min_value=2, max_value=8, value=int(best_k))
        km = KMeans(n_clusters=k_final, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(Xc_fill)
        df_view['_cluster'] = labels
        st.success(f"Agrupamento aplicado: {k_final} grupos.")

        # Show cluster sizes and simple summary
        summary = (df_view.groupby('_cluster').agg(freq=('risco_alto','size'),
                                                   risco_medio=('risco_alto','mean')).sort_values('freq', ascending=False))
        summary['risco_medio_pct'] = (summary['risco_medio']*100).round(1)
        st.subheader("Resumo por grupo (maiores primeiro)")
        st.table(summary[['freq','risco_medio_pct']].rename(columns={'freq':'Qtd','risco_medio_pct':'Risco (%)'}))

        # allow user to pick a cluster to inspect examples
        pick = st.selectbox("Filtrar por grupo para ver exemplos", options=["Todos"] + list(map(int, sorted(df_view['_cluster'].unique()))))
        df_cluster_view = df_view if pick=="Todos" else df_view[df_view['_cluster']==int(pick)]
        st.write(f"Exibindo exemplos do grupo: {pick} (até 20 linhas)")
        cols_show = ['data_ocorrencia','bairro','tipo_crime','hora','turno','risco_alto']
        cols_show = [c for c in cols_show if c in df_cluster_view.columns]
        st.dataframe(df_cluster_view[cols_show].sort_values('data_ocorrencia', ascending=False).head(20), use_container_width=True)

        st.markdown("**Interpretação (guia para o policial)**: Leia o resumo do grupo acima. Um grupo com `Risco (%)` alto contém mais ocorrências que envolveram arma/explosivos — útil para orientações táticas e rotas de patrulha específicas.")

# -------------------------
# ANOMALIES TAB
# -------------------------
with tab_anom:
    st.header("Ocorrências fora do padrão — Detecção de anomalias")
    st.write("Aqui mostramos registros que são diferentes do conjunto típico — pode indicar casos raros ou registros com características incomuns.")
    # Build features for anomaly detection (numeric + some encoded)
    X_an = pd.DataFrame()
    numeric_cols = []
    if 'hora' in df_view.columns:
        numeric_cols.append('hora')
    for c in ['quantidade_vitimas','quantidade_suspeitos','idade_suspeito']:
        if c in df_view.columns:
            numeric_cols.append(c)
    for c in numeric_cols:
        X_an[c] = pd.to_numeric(df_view[c].fillna(0), errors='coerce')

    # encode a small set of categorical top values
    for c in ['tipo_crime','bairro']:
        if c in df_view.columns:
            top_vals = df_view[c].value_counts().index[:10]
            for v in top_vals:
                X_an[f"{c}_{v}"] = (df_view[c]==v).astype(int)

    if X_an.shape[1] == 0 or X_an.shape[0] == 0:
        st.info("Sem colunas numéricas/categóricas suficientes ou registros após filtro para detecção de anomalias.")
    else:
        # fit isolation forest
        iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=RANDOM_STATE)
        iso.fit(X_an.fillna(0))
        scores = iso.decision_function(X_an.fillna(0))
        is_anom = iso.predict(X_an.fillna(0)) == -1
        df_view['_anomaly_score'] = scores
        df_view['_is_anomaly'] = is_anom.astype(int)

        n_anom = int(df_view['_is_anomaly'].sum())
        st.metric("Ocorrências fora do padrão (detectadas)", n_anom)

        # show counts by tipo_crime
        if 'tipo_crime' in df_view.columns:
            st.subheader("Quantas anomalias por tipo de crime?")
            anom_by_type = (df_view[df_view['_is_anomaly']==1].groupby('tipo_crime').size().sort_values(ascending=False).head(10).reset_index(name='qtd'))
            st.dataframe(anom_by_type, use_container_width=True)
        # show example anomalies with short explanation heuristic
        st.subheader("Exemplos de ocorrências fora do padrão")
        cols_show = ['data_ocorrencia','bairro','tipo_crime','hora','turno','risco_alto','_anomaly_score']
        cols_show = [c for c in cols_show if c in df_view.columns]
        ex = df_view[df_view['_is_anomaly']==1].sort_values('_anomaly_score').head(10)
        if len(ex)>0:
            st.dataframe(ex[cols_show], use_container_width=True)
            st.markdown("**Por que isso pode ser uma anomalia?** (explicação simples)")
            st.write(
                "- O algoritmo identifica registros que têm combinação rara de hora, local e tipo de crime;\n"
                "- Uma ocorrência com alta pontuação de anomalia pode ser: um crime em bairro incomum, número de suspeitos muito acima da média, ou descrição do modus operandi única.\n"
                "- Sempre revise manualmente: anomalia ≠ erro; pode indicar caso crítico ou erro de registro."
            )
        else:
            st.info("Nenhuma anomalia detectada com os parâmetros atuais.")

        # let user adjust contamination
        with st.expander("Ajustar sensibilidade (opcional)"):
            cont = st.slider("Fração presumida de anomalias", min_value=0.005, max_value=0.1, value=0.02, step=0.005)
            if st.button("Recalcular detecção com nova sensibilidade"):
                iso2 = IsolationForest(n_estimators=200, contamination=float(cont), random_state=RANDOM_STATE)
                iso2.fit(X_an.fillna(0))
                df_view['_is_anomaly'] = (iso2.predict(X_an.fillna(0)) == -1).astype(int)
                st.success(f"Recalculado: agora {int(df_view['_is_anomaly'].sum())} anomalias detectadas.")

# -------------------------
# PREDICTION TAB
# -------------------------
with tab_predict:
    st.header("Predição de risco para um novo caso (formulário)")
    st.write("Insira informações do chamado e obtenha uma estimativa de risco (probabilidade de envolver arma/explosivos). A resposta é uma **ajuda**, não uma decisão final.")

    # We'll train a small model on the fly (temporal split)
    # Select features for modeling
    model_ready = False
    target = 'risco_alto'
    if target not in df.columns:
        st.info("O dataset não tem a coluna alvo 'risco_alto' definida — impossível treinar modelo.")
    else:
        # pick features
        model_num = []
        model_cat = []
        for c in ['quantidade_vitimas','quantidade_suspeitos','idade_suspeito','hora']:
            if c in df.columns:
                model_num.append(c)
        for c in ['bairro','tipo_crime','sexo_suspeito','turno']:
            if c in df.columns:
                model_cat.append(c)

        if len(model_cat)+len(model_num) == 0:
            st.info("Sem features para treinar o modelo.")
        else:
            # build dataset with temporal split to avoid leakage
            # use same cuts as notebook idea if dates available, else random split
            if 'data_ocorrencia' in df.columns and pd.notnull(df['data_ocorrencia'].min()):
                cut_train = df['data_ocorrencia'].quantile(0.6)
                cut_valid = df['data_ocorrencia'].quantile(0.85)
                train_df = df[df['data_ocorrencia'] <= cut_train]
                valid_df = df[(df['data_ocorrencia'] > cut_train) & (df['data_ocorrencia'] <= cut_valid)]
                test_df = df[df['data_ocorrencia'] > cut_valid]
                # fallback if any is empty
                if len(train_df)<50 or len(valid_df)<20:
                    train_df, test_df = train_test_split(df, test_size=0.25, random_state=RANDOM_STATE, stratify=df[target] if df[target].nunique()>1 else None)
                    valid_df = test_df
            else:
                train_df, valid_df = train_test_split(df, test_size=0.3, random_state=RANDOM_STATE, stratify=df[target] if df[target].nunique()>1 else None)

            X_train = train_df[model_num + model_cat].fillna(0)
            y_train = train_df[target]
            X_valid = valid_df[model_num + model_cat].fillna(0)
            y_valid = valid_df[target] if target in valid_df else None

            # pipeline
            num_pipe = Pipeline([('scaler', StandardScaler())]) if len(model_num)>0 else FunctionTransformer(lambda x: x)
            cat_pipe = Pipeline([('oh', OneHotEncoder(handle_unknown='ignore'))]) if len(model_cat)>0 else FunctionTransformer(lambda x: x)
            prep = ColumnTransformer(
                transformers=[
                    ('num', num_pipe, model_num),
                    ('cat', cat_pipe, model_cat)
                ],
                remainder='drop'
            )

            # train two quick models and pick by F1 on validation
            pipe_lr = Pipeline([('prep', prep), ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE))])
            pipe_rf = Pipeline([('prep', prep), ('clf', RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1))])

            with st.spinner("Treinando modelos — isso acontece automaticamente para possibilitar a predição..."):
                try:
                    pipe_lr.fit(X_train, y_train)
                    pipe_rf.fit(X_train, y_train)
                    # choose best by f1 on valid
                    if y_valid is not None and len(y_valid)>0:
                        p_lr = pipe_lr.predict_proba(X_valid)[:,1]
                        p_rf = pipe_rf.predict_proba(X_valid)[:,1]
                        thr_search = lambda p,y: max([(t, f1_score(y, (p>=t).astype(int))) for t in np.linspace(0.2,0.8,61)], key=lambda x: x[1])
                        thr_lr, f1_lr = thr_search(p_lr, y_valid)
                        thr_rf, f1_rf = thr_search(p_rf, y_valid)
                        best_model = pipe_rf if f1_rf>=f1_lr else pipe_lr
                        best_thr = thr_rf if f1_rf>=f1_lr else thr_lr
                        chosen_name = "RandomForest" if best_model==pipe_rf else "LogisticRegression"
                    else:
                        # no valid y -> pick RF
                        best_model = pipe_rf
                        best_thr = 0.5
                        chosen_name = "RandomForest"
                    model_ready = True
                except Exception as e:
                    st.error("Falha ao treinar modelos automaticamente.")
                    st.exception(e)
                    model_ready = False

            st.markdown(f"Modelo escolhido: **{chosen_name}** (threshold para decisão final: **{best_thr:.2f}**)")

            # show simple metrics
            if model_ready and y_valid is not None and len(y_valid)>0:
                pbest = best_model.predict_proba(X_valid)[:,1]
                st.write("Métricas (conjunto de validação)")
                st.write({
                    "Precision": precision_score(y_valid, (pbest>=best_thr).astype(int), zero_division=0),
                    "Recall": recall_score(y_valid, (pbest>=best_thr).astype(int), zero_division=0),
                    "F1": f1_score(y_valid, (pbest>=best_thr).astype(int), zero_division=0),
                    "ROC-AUC (apenas referência)": roc_auc_score(y_valid, pbest) if len(set(y_valid))>1 else "N/A"
                })

            st.subheader("Inserir novo caso")
            # build form inputs using available features
            with st.form("novo_caso_form"):
                in_vals = {}
                for c in model_cat:
                    opts = sorted(df[c].dropna().unique().tolist())
                    in_vals[c] = st.selectbox(c, options=["(não informar)"] + opts, index=0)
                for c in model_num:
                    # numeric input
                    if c=='hora':
                        in_vals[c] = st.slider("Hora da ocorrência", min_value=0, max_value=23, value=20)
                    else:
                        in_vals[c] = st.number_input(c, min_value=0, max_value=100, value=0)
                submitted = st.form_submit_button("Estimar risco")
            if submitted and model_ready:
                # build DF for prediction
                row = {}
                for c in model_num:
                    row[c] = [in_vals[c]]
                for c in model_cat:
                    v = in_vals[c]
                    row[c] = [v if v!="(não informar)" else np.nan]
                X_new = pd.DataFrame(row)
                # impute nan for cat with 'Ignorado'
                for c in model_cat:
                    X_new[c] = X_new[c].fillna('Ignorado')
                proba = float(best_model.predict_proba(X_new)[0,1])
                pred = int(proba >= best_thr)
                st.metric("Probabilidade estimada de alto risco", f"{proba:.1%}")
                st.write("Decisão (com base no threshold):", "Alto risco — ação: priorizar suporte/segurança" if pred==1 else "Baixo risco — rotina padrão")
                st.markdown("**Observações (explicação simples):**")
                st.write("- Essa estimativa é baseada em padrões aprendidos de ocorrências anteriores (ex.: tipos de crime, bairro, horário).")
                st.write("- Use como insumo para priorização — sempre confirme com equipe e informações locais.")
            elif submitted and not model_ready:
                st.warning("Modelo não está pronto — verifique erros de treino.")

# -------------------------
# MODEL TAB
# -------------------------
with tab_model:
    st.header("Informações do modelo preditivo (para uso interno)")
    st.write("Esta aba mostra os detalhes técnicos (métricas e interpretação breve). Terminologia em linguagem simples para facilitar o entendimento operacional.")
    if model_ready:
        st.subheader("Resumo de desempenho (validação)")
        if y_valid is not None and len(y_valid)>0:
            pbest = best_model.predict_proba(X_valid)[:,1]
            st.write("Precision:", precision_score(y_valid, (pbest>=best_thr).astype(int), zero_division=0))
            st.write("Recall:", recall_score(y_valid, (pbest>=best_thr).astype(int), zero_division=0))
            st.write("F1:", f1_score(y_valid, (pbest>=best_thr).astype(int), zero_division=0))
            st.write("ROC-AUC:", roc_auc_score(y_valid, pbest) if len(set(y_valid))>1 else "N/A")
        else:
            st.info("Métricas de validação não disponíveis (sem rótulos no período escolhido).")

        st.subheader("O que o modelo prevê (texto simples)")
        st.write("O modelo estima a probabilidade desta ocorrência envolver armamento perigoso (arma de fogo/explosivos). "
                 "Se a probabilidade for alta, recomenda-se priorizar suporte policial e medidas de segurança.")
        st.markdown("**Limitações**: Dados históricos podem ter viés; a predição é um auxílio, não substitui avaliação humana.")

        # simple feature importance for RF (if applicable)
        try:
            if hasattr(best_model.named_steps['clf'], "feature_importances_"):
                st.subheader("Importância das características (visão resumida)")
                # need feature names from ColumnTransformer
                prep = best_model.named_steps['prep']
                # build feature names
                feat_names = []
                if len(model_num)>0:
                    feat_names += model_num
                if len(model_cat)>0:
                    oh = prep.named_transformers_['cat'].named_steps['oh'] if 'cat' in prep.named_transformers_ else None
                    if oh is not None:
                        oh_names = oh.get_feature_names_out(model_cat).tolist()
                        feat_names += oh_names
                importances = best_model.named_steps['clf'].feature_importances_
                top_idx = np.argsort(importances)[::-1][:10]
                imp_df = pd.DataFrame({
                    "feature": [feat_names[i] for i in top_idx],
                    "importance": importances[top_idx]
                })
                st.table(imp_df)
        except Exception:
            st.info("Importância de features não disponível para este modelo.")

    else:
        st.info("Modelo ainda não treinado (rodou apenas se houver dados suficientes).")

# -------------------------
# REPORT TAB
# -------------------------
with tab_report:
    st.header("Relatório resumido e download")
    st.write("Gere um relatório simples com os principais achados do filtro atual. Você pode copiar o texto / baixar como .txt para anexar à apresentação.")

    def build_report(df_subset):
        linhas = []
        linhas.append("Relatório — Delegacia 5.0 (gerado automaticamente)")
        linhas.append(f"Data do relatório: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        linhas.append(f"Período (filtro): {date_range[0]} → {date_range[1]}" if date_range else "Período: todos")
        linhas.append(f"Registros analisados: {len(df_subset):,}")
        linhas.append(f"Proporção de alto risco (armas/explosivos): {(df_subset['risco_alto'].mean()*100):.1f}%")
        # top bairros
        if 'bairro' in df_subset.columns:
            topb = (df_subset.groupby('bairro')['risco_alto'].mean().sort_values(ascending=False).head(5))
            linhas.append("Top 5 bairros (maior risco médio):")
            for b,v in topb.items():
                linhas.append(f" - {b}: {v*100:.1f}%")
        # top tipos
        if 'tipo_crime' in df_subset.columns:
            topt = (df_subset.groupby('tipo_crime')['risco_alto'].mean().sort_values(ascending=False).head(5))
            linhas.append("Top 5 tipos de crime (maior risco médio):")
            for b,v in topt.items():
                linhas.append(f" - {b}: {v*100:.1f}%")
        linhas.append("Observações:")
        linhas.append("- Use as informações para priorizar suporte policial; revise manualmente ocorrências marcadas como anomalias.")
        linhas.append("- Limitações: possíveis vieses de registro; modelos são auxiliares.")
        return "\n".join(linhas)

    report_text = build_report(df_view)
    st.text_area("Relatório (texto)", value=report_text, height=300)
    st.download_button("Baixar relatório (.txt)", data=report_text, file_name="relatorio_delegacia5_relatorio.txt", mime="text/plain")
