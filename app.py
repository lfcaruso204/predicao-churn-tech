import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from sklearn.metrics import (
    confusion_matrix, 
    roc_curve, 
    auc, 
    accuracy_score,
    recall_score
)

# ---------------------------------------------------------
# CONFIGURAÇÃO DA PÁGINA
# ---------------------------------------------------------
st.set_page_config(
    page_title="Predição de Churn - Licenciamento Tech",
    page_icon="💻",
    layout="wide"
)
# Oculta o menu superior direito (ícone do GitHub, Deploy e opções) e o rodapé padrão
hide_streamlit_style = """
    <style>
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stToolbar"] {visibility: hidden; display: none;}
    [data-testid="stDecoration"] {display: none;}
    </style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# ---------------------------------------------------------
# 1. GERAÇÃO DE DADOS REALISTAS DO SETOR DE LICENCIAMENTO
# ---------------------------------------------------------
@st.cache_data
def carregar_dados():
    np.random.seed(42)
    n_amostras = 1500
    
    tempo_contrato_meses = np.random.randint(1, 60, n_amostras)
    valor_contrato_anual = np.random.normal(45000, 25000, n_amostras).clip(5000, 250000)
    chamados_abertos = np.random.poisson(2.2, n_amostras)
    usabilidade_console_pct = np.random.uniform(10, 100, n_amostras)
    dias_medios_acesso_mes = np.random.randint(1, 30, n_amostras)
    cross_sell_produtos = np.random.randint(0, 5, n_amostras)
    reducao_licencas_pct = np.random.choice(
        (0, 10, 20, 30, 40, 50, 75), 
        n_amostras, 
        p=(0.5, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05)
    )
    
    taxa_ativacao_licencas_pct = np.random.uniform(25, 100, n_amostras)
    dias_para_renovacao = np.random.randint(5, 365, n_amostras)
    nps_ultimo_atendimento = np.random.randint(1, 11, n_amostras)

    score_risco = (
        0.25 * (usabilidade_console_pct < 40).astype(int) +
        0.20 * (reducao_licencas_pct > 0).astype(int) +
        0.20 * (dias_medios_acesso_mes < 8).astype(int) +
        0.15 * (chamados_abertos >= 4).astype(int) +
        0.15 * (taxa_ativacao_licencas_pct < 50).astype(int) +
        0.15 * (cross_sell_produtos == 0).astype(int) +
        0.10 * (nps_ultimo_atendimento <= 5).astype(int) +
        0.10 * (tempo_contrato_meses <= 12).astype(int) +
        np.random.normal(0, 0.12, n_amostras)
    )
    
    churn = (score_risco > 0.48).astype(int)
    
    df = pd.DataFrame({
        'Tempo_Contrato_Meses': tempo_contrato_meses,
        'Valor_Contrato_Anual': np.round(valor_contrato_anual, 2),
        'Chamados_Abertos': chamados_abertos,
        'Usabilidade_Console_Pct': np.round(usabilidade_console_pct, 1),
        'Dias_Medios_Acesso_Mes': dias_medios_acesso_mes,
        'Qtd_Produtos_CrossSell': cross_sell_produtos,
        'Reducao_Licencas_Pct': reducao_licencas_pct,
        'Taxa_Ativacao_Licencas_Pct': np.round(taxa_ativacao_licencas_pct, 1),
        'Dias_Para_Renovacao': dias_para_renovacao,
        'NPS_Suporte': nps_ultimo_atendimento,
        'Churn': churn
    })
    return df

df = carregar_dados()

# ---------------------------------------------------------
# 2. BARRA LATERAL - LOGOTIPO REDUZIDO E PARÂMETROS DO MODELO
# ---------------------------------------------------------
diretorio_atual = os.path.dirname(os.path.abspath(__file__))
caminho_logo = os.path.join(diretorio_atual, "novologo.png")

if os.path.exists(caminho_logo):
    st.sidebar.image(caminho_logo, width=85)

st.sidebar.header("⚙️ Parâmetros do Modelo (ML)")
test_size = st.sidebar.slider("Proporção Base de Teste (X_test)", 0.15, 0.40, 0.25, 0.05)
max_depth = st.sidebar.slider("Profundidade da Árvore de Decisão", 2, 10, 5, 1)
n_estimators = st.sidebar.slider("Qtd. de Árvores (Random Forest)", 50, 300, 100, 25)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Definição do Alvo:**\n"
    "- **SIM (Churn):** Cliente não renovará ou cancelará o licenciamento.\n"
    "- **NÃO (Retido):** Cliente manterá o contrato ativo."
)

# ---------------------------------------------------------
# 3. TREINAMENTO E VALIDAÇÃO (X_train / X_test)
# ---------------------------------------------------------
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=y
)

modelo = RandomForestClassifier(
    n_estimators=n_estimators, 
    max_depth=max_depth, 
    random_state=42
)
modelo.fit(X_train, y_train)

y_train_pred = modelo.predict(X_train)
y_pred = modelo.predict(X_test)
y_prob = modelo.predict_proba(X_test)[:, 1]

# ---------------------------------------------------------
# 4. INTERFACE EM ABAS
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "🎯 Simulador de Risco de Churn", 
    "📊 Avaliação Técnica & Gráficos", 
    "🗂️ Base Histórica (X_train / X_test)"
])

# === ABA 1: SIMULADOR DE NEGÓCIO ===
with tab1:
    st.subheader("Simulação de Conta / Cliente B2B")
    st.write("Preencha os indicadores de uso e contrato do cliente para calcular a probabilidade de cancelamento:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**📄 Dados Contratuais**")
        in_tempo = st.number_input("Tempo de Contrato (Meses)", min_value=1, max_value=120, value=11)
        in_valor = st.number_input("Valor do Contrato Anual (R$)", min_value=1000.0, max_value=1000000.0, value=48000.0, step=2000.0)
        in_renovacao = st.number_input("Dias para a Renovação", min_value=1, max_value=365, value=45)
        in_cross = st.selectbox("Qtd. de Produtos Adicionais / Outros Fabricantes (Cross-sell)", options=(0, 1, 2, 3, 4), index=0)

    with col2:
        st.markdown("**🖥️ Engajamento & Adoção**")
        in_usabilidade = st.slider("Usabilidade do Console (%)", 0, 100, 32)
        in_ativacao = st.slider("Taxa de Ativação de Licenças (%)", 0, 100, 45)
        in_dias_acesso = st.slider("Dias Médios de Acesso / Mês", 0, 30, 6)

    with col3:
        st.markdown("**⚠️ Sinais de Atrito / Downgrade**")
        in_reducao = st.selectbox("Redução Recente de Licenças (%)", options=(0, 10, 20, 30, 40, 50, 75), index=2)
        in_chamados = st.number_input("Chamados Abertos (Últimos 90 dias)", min_value=0, max_value=50, value=5)
        in_nps = st.slider("Nota NPS / Último Suporte (1 a 10)", 1, 10, 5)
        
    st.markdown("---")
    
    input_cliente = pd.DataFrame({
        'Tempo_Contrato_Meses': [in_tempo],
        'Valor_Contrato_Anual': [in_valor],
        'Chamados_Abertos': [in_chamados],
        'Usabilidade_Console_Pct': [in_usabilidade],
        'Dias_Medios_Acesso_Mes': [in_dias_acesso],
        'Qtd_Produtos_CrossSell': [in_cross],
        'Reducao_Licencas_Pct': [in_reducao],
        'Taxa_Ativacao_Licencas_Pct': [in_ativacao],
        'Dias_Para_Renovacao': [in_renovacao],
        'NPS_Suporte': [in_nps]
    })
    
    if st.button("🔍 Analisar Risco do Cliente", type="primary"):
        probabilidades = modelo.predict_proba(input_cliente)
        prob_nao_churn = float(probabilidades.item(0, 0)) * 100
        prob_churn = float(probabilidades.item(0, 1)) * 100
        
        c1, c2, c3, c4 = st.columns(4)
        
        status = "RISCO" if prob_churn >= 50 else "SEGURO"
        c1.metric("Diagnóstico do Modelo", status)
        c2.metric("Probabilidade de CHURN (Sim)", f"{prob_churn:.1f}%")
        c3.metric("Probabilidade de RENOVAÇÃO", f"{prob_nao_churn:.1f}%")
        c4.metric("Receita em Risco", f"R$ {in_valor:,.2f}" if prob_churn >= 50 else "R$ 0,00")
        
        st.progress(int(prob_churn))
        
        if prob_churn >= 50:
            st.error(
                f"🚨 **Alerta de Churn ({prob_churn:.1f}% de probabilidade de cancelamento):** "
                f"Recomenda-se acionar imediatamente o time de Customer Success (CS) para plano de adoção técnica, "
                f"revisão de chamados e oferta de treinamento antes do vencimento em {in_renovacao} dias."
            )
        else:
            st.success(
                f"✅ **Conta Saudável ({prob_nao_churn:.1f}% de probabilidade de renovação):** "
                f"Cliente apresenta bom engajamento. Cenário propício para abordagem comercial de **Up-sell ou Cross-sell**."
            )

# === ABA 2: GRÁFICOS E MÉTRICAS DE AVALIAÇÃO ===
with tab2:
    st.subheader("Validação Estatística do Modelo (Base de Teste)")
    
    acc_treino = accuracy_score(y_train, y_train_pred)
    acc_teste = accuracy_score(y_test, y_pred)
    sensibilidade = recall_score(y_test, y_pred)
    gap_overfitting = (acc_treino - acc_teste) * 100
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Acurácia (Teste)", 
        f"{acc_teste*100:.1f}%", 
        help="Percentual total de previsões corretas (Renovações e Churns) na base de teste."
    )
    m2.metric(
        "Sensibilidade / Recall", 
        f"{sensibilidade*100:.1f}%", 
        help="De todos os clientes que realmente cancelaram, quantos o modelo conseguiu detectar."
    )
    
    if gap_overfitting > 10.0:
        status_overfit = "Alto"
    elif gap_overfitting > 5.0:
        status_overfit = "Moderado"
    else:
        status_overfit = "Baixo"
        
    m3.metric(
        "Sinal de Overfitting", 
        status_overfit, 
        delta=f"{gap_overfitting:.1f}% gap (Treino vs Teste)", 
        delta_color="inverse",
        help=f"Acurácia no Treino: {acc_treino*100:.1f}% | Acurácia no Teste: {acc_teste*100:.1f}%. Diferenças maiores que 10% indicam que o modelo decorou os dados."
    )
    m4.metric(
        "AUC (Curva ROC)", 
        f"{roc_auc:.3f}",
        help="Capacidade geral do modelo de distinguir clientes que cancelam dos que renovam."
    )
    
    if gap_overfitting > 10.0:
        st.warning(
            f"⚠️ **Alerta de Overfitting Detectado:** A acurácia no treino ({acc_treino*100:.1f}%) está **{gap_overfitting:.1f} pontos percentuais** "
            f"acima da acurácia no teste ({acc_teste*100:.1f}%). Tente reduzir a *Profundidade da Árvore de Decisão* na barra lateral para melhorar a generalização."
        )
    else:
        st.info(
            f"ℹ️ **Diagnóstico de Generalização:** Acurácia no Treino = **{acc_treino*100:.1f}%** vs. Acurácia no Teste = **{acc_teste*100:.1f}%** "
            f"(diferença de **{gap_overfitting:.1f}%**). O modelo apresenta bom equilíbrio sem decorar excessivamente a base."
        )
    
    st.markdown("---")
    
    g1, g2 = st.columns(2)
    
    with g1:
        st.markdown("**1. Matriz de Confusão (Acertos vs. Erros)**")
        fig_cm, ax_cm = plt.subplots(figsize=(6, 4))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax_cm,
            xticklabels=['Previsto: Renova (Não)', 'Previsto: Churn (Sim)'],
            yticklabels=['Real: Renovou (Não)', 'Real: Cancelou (Sim)']
        )
        ax_cm.set_ylabel('Cenário Real')
        ax_cm.set_xlabel('Previsão do Modelo')
        st.pyplot(fig_cm)
        
    with g2:
        st.markdown("**2. Curva ROC / AUC**")
        fig_roc, ax_roc = plt.subplots(figsize=(6, 4))
        ax_roc.plot(fpr, tpr, color='#d9534f', lw=2.5, label=f'Modelo Random Forest (AUC = {roc_auc:.2f})')
        ax_roc.plot((0, 1), (0, 1), color='gray', lw=1.5, linestyle='--', label='Chute Aleatório (0.50)')
        ax_roc.set_xlim([0.0, 1.0])
        ax_roc.set_ylim([0.0, 1.05])
        ax_roc.set_xlabel('Falsos Positivos (Alarmes Falsos de Churn)')
        ax_roc.set_ylabel('Verdadeiros Positivos (Sensibilidade)')
        ax_roc.legend(loc="lower right")
        ax_roc.grid(alpha=0.3)
        st.pyplot(fig_roc)
        
    st.markdown("---")
    
    g3, g4 = st.columns([1, 1.5])
    
    with g3:
        st.markdown("**3. O que mais causa Churn? (Importância das Variáveis)**")
        importancias = pd.Series(modelo.feature_importances_, index=X.columns).sort_values(ascending=True)
        fig_imp, ax_imp = plt.subplots(figsize=(6, 5))
        importancias.plot(kind='barh', color='#2b5c8f', ax=ax_imp)
        ax_imp.set_xlabel('Peso na Decisão do Modelo')
        st.pyplot(fig_imp)
        
    with g4:
        st.markdown("**4. Regras de Decisão da Árvore (Amostra Visual)**")
        fig_tree, ax_tree = plt.subplots(figsize=(13, 6))
        plot_tree(
            modelo.estimators_[0], 
            feature_names=X.columns, 
            class_names=('Renova', 'Churn'), 
            filled=True, 
            rounded=True, 
            max_depth=3,
            fontsize=8,
            ax=ax_tree
        )
        st.pyplot(fig_tree)

# === ABA 3: DADOS ===
with tab3:
    st.subheader("Auditoria das Bases de Treino e Teste")
    st.write(f"Total de contratos separados: **{len(X_train)} no Treino** e **{len(X_test)} no Teste**.")
    
    d1, d2 = st.columns(2)
    with d1:
        st.markdown(f"**Base de Treino — X_train ({len(X_train)} contratos)**")
        st.dataframe(X_train.head(15), use_container_width=True)
    with d2:
        st.markdown(f"**Base de Teste — X_test ({len(X_test)} contratos)**")
        st.dataframe(X_test.head(15), use_container_width=True)


        

#%%
# cd "C:\Users\Luca Caruso\Desktop\Aprendizado Machine Learning (Felype)\Agentes_IA"
# streamlit run app.py

