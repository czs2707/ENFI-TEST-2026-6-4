import streamlit as st
import pickle
import numpy as np
import pandas as pd

# 页面配置
st.set_page_config(
    page_title="老年神经重症ENFI风险预测",
    page_icon="🏥",
    layout="centered"
)

# 自定义样式
st.markdown("""
<style>
    .main-header {
        font-size: 28px;
        font-weight: bold;
        color: #1E3A5F;
        text-align: center;
        margin-bottom: 5px;
    }
    .sub-header {
        font-size: 16px;
        color: #555;
        text-align: center;
        margin-bottom: 30px;
    }
    .risk-high { color: #D32F2F; font-weight: bold; font-size: 20px; }
    .risk-medium { color: #F57C00; font-weight: bold; font-size: 20px; }
    .risk-low { color: #388E3C; font-weight: bold; font-size: 20px; }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        margin-top: 20px;
    }
    .footer {
        font-size: 12px;
        color: #888;
        text-align: center;
        margin-top: 40px;
        padding-top: 20px;
        border-top: 1px solid #eee;
    }
</style>
""", unsafe_allow_html=True)

# 标题
st.markdown('<div class="main-header">老年神经重症患者肠内营养喂养不耐受风险预测</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">基于机器学习的ENFI风险预测模型 | 广州医科大学附属番禺中心医院</div>', unsafe_allow_html=True)

# 加载模型
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("features.pkl", "rb") as f:
        features = pickle.load(f)
    return model, scaler, features

try:
    model, scaler, features = load_model()
    feature_cols = features["feature_cols"]
    continuous_vars = features["continuous_vars"]
except Exception as e:
    st.error(f"模型加载失败: {e}")
    st.stop()

# 变量标签
var_labels = {
    "age": "年龄(岁)", "gender": "性别", "bmi": "BMI(kg/m²)", "gcs": "GCS评分",
    "hypertension": "高血压", "diabetes": "糖尿病", "heart_disease": "心脏病",
    "other_comorbidities": "其他基础疾病", "nrs2002": "NRS2002评分",
    "apache2": "APACHE II评分", "body_temp": "体温(°C)",
    "surgery": "手术", "ventricular_drainage": "脑室引流", "crrt": "CRRT",
    "mechanical_ventilation": "机械通气", "ventilation_days": "机械通气时间(天)",
    "sedation": "镇静", "analgesia": "镇痛", "acid_suppression": "抑酸药(PPI)",
    "potassium_supplement": "钾制剂", "vasoactive_drugs": "血管活性药物",
    "prokinetics": "促胃动力药", "antibiotics": "抗生素",
    "glucocorticoids": "糖皮质激素", "diuretics": "利尿剂",
    "en_route": "置管途径", "nutrition_type": "营养液类型",
    "en_daily_volume": "EN每日总量(ml)", "en_start_time": "EN开始时间(小时)",
    "feeding_method": "喂养方式", "blood_glucose": "血糖(mmol/L)",
    "rbc": "红细胞(×10¹²/L)", "hemoglobin": "血红蛋白(g/L)",
    "wbc": "白细胞(×10⁹/L)", "platelet": "血小板(×10⁹/L)",
    "albumin": "白蛋白(g/L)", "lactate": "乳酸(mmol/L)",
    "serum_k": "血钾(mmol/L)", "serum_na": "血钠(mmol/L)",
    "serum_cl": "血氯(mmol/L)", "serum_ca": "血钙(mmol/L)", "crp": "CRP(mg/L)"
}

# 创建输入表单
st.markdown("---")
st.subheader("📋 患者信息录入")

# 使用4列布局
col1, col2 = st.columns(2)

input_data = {}

# 一般资料
with col1:
    st.markdown("**一般资料**")
    input_data["age"] = st.number_input(var_labels["age"], min_value=60, max_value=100, value=75)
    input_data["gender"] = st.selectbox(var_labels["gender"], options=[0, 1], format_func=lambda x: "女" if x==0 else "男")
    input_data["bmi"] = st.number_input(var_labels["bmi"], min_value=15.0, max_value=35.0, value=22.0, step=0.1)
    input_data["gcs"] = st.slider(var_labels["gcs"], min_value=3, max_value=15, value=8)
    input_data["hypertension"] = st.selectbox(var_labels["hypertension"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["diabetes"] = st.selectbox(var_labels["diabetes"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["heart_disease"] = st.selectbox(var_labels["heart_disease"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["other_comorbidities"] = st.selectbox(var_labels["other_comorbidities"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")

with col2:
    st.markdown("**临床评估**")
    input_data["nrs2002"] = st.slider(var_labels["nrs2002"], min_value=0, max_value=6, value=4)
    input_data["apache2"] = st.number_input(var_labels["apache2"], min_value=0, max_value=50, value=25)
    input_data["body_temp"] = st.number_input(var_labels["body_temp"], min_value=35.0, max_value=42.0, value=37.5, step=0.1)

st.markdown("---")
col3, col4 = st.columns(2)

with col3:
    st.markdown("**治疗措施**")
    input_data["surgery"] = st.selectbox(var_labels["surgery"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["ventricular_drainage"] = st.selectbox(var_labels["ventricular_drainage"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["crrt"] = st.selectbox(var_labels["crrt"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["mechanical_ventilation"] = st.selectbox(var_labels["mechanical_ventilation"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["ventilation_days"] = st.number_input(var_labels["ventilation_days"], min_value=0, max_value=60, value=5)
    input_data["sedation"] = st.selectbox(var_labels["sedation"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["analgesia"] = st.selectbox(var_labels["analgesia"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["acid_suppression"] = st.selectbox(var_labels["acid_suppression"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是", index=1)
    input_data["potassium_supplement"] = st.selectbox(var_labels["potassium_supplement"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["vasoactive_drugs"] = st.selectbox(var_labels["vasoactive_drugs"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["prokinetics"] = st.selectbox(var_labels["prokinetics"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["antibiotics"] = st.selectbox(var_labels["antibiotics"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是", index=1)
    input_data["glucocorticoids"] = st.selectbox(var_labels["glucocorticoids"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")
    input_data["diuretics"] = st.selectbox(var_labels["diuretics"], options=[0, 1], format_func=lambda x: "否" if x==0 else "是")

with col4:
    st.markdown("**EN实施与实验室指标**")
    input_data["en_route"] = st.selectbox(var_labels["en_route"], options=[0, 1, 2], format_func=lambda x: ["鼻胃管", "鼻肠管", "胃造瘘"][x])
    input_data["nutrition_type"] = st.selectbox(var_labels["nutrition_type"], options=[0, 1, 2, 3], format_func=lambda x: ["整蛋白型", "短肽型", "疾病专用型", "免疫增强型"][x])
    input_data["en_daily_volume"] = st.number_input(var_labels["en_daily_volume"], min_value=200, max_value=2500, value=1200, step=50)
    input_data["en_start_time"] = st.number_input(var_labels["en_start_time"], min_value=0, max_value=96, value=30)
    input_data["feeding_method"] = st.selectbox(var_labels["feeding_method"], options=[0, 1, 2], format_func=lambda x: ["持续泵入", "间歇重力滴注", "推注"][x])

    st.markdown("<br>", unsafe_allow_html=True)
    input_data["blood_glucose"] = st.number_input(var_labels["blood_glucose"], min_value=2.0, max_value=25.0, value=8.0, step=0.1)
    input_data["rbc"] = st.number_input(var_labels["rbc"], min_value=2.0, max_value=6.5, value=3.8, step=0.1)
    input_data["hemoglobin"] = st.number_input(var_labels["hemoglobin"], min_value=60, max_value=180, value=120)
    input_data["wbc"] = st.number_input(var_labels["wbc"], min_value=1.0, max_value=35.0, value=9.0, step=0.1)
    input_data["platelet"] = st.number_input(var_labels["platelet"], min_value=20, max_value=600, value=200)
    input_data["albumin"] = st.number_input(var_labels["albumin"], min_value=15.0, max_value=55.0, value=35.0, step=0.1)
    input_data["lactate"] = st.number_input(var_labels["lactate"], min_value=0.3, max_value=12.0, value=1.5, step=0.1)
    input_data["serum_k"] = st.number_input(var_labels["serum_k"], min_value=2.5, max_value=7.0, value=4.0, step=0.1)
    input_data["serum_na"] = st.number_input(var_labels["serum_na"], min_value=120, max_value=170, value=140)
    input_data["serum_cl"] = st.number_input(var_labels["serum_cl"], min_value=80, max_value=130, value=103)
    input_data["serum_ca"] = st.number_input(var_labels["serum_ca"], min_value=1.5, max_value=3.0, value=2.1, step=0.01)
    input_data["crp"] = st.number_input(var_labels["crp"], min_value=0.1, max_value=500.0, value=35.0, step=0.1)

# 预测按钮
st.markdown("---")
col_btn, _ = st.columns([1, 3])
with col_btn:
    predict_btn = st.button("🚀 预测ENFI风险", use_container_width=True, type="primary")

if predict_btn:
    # 构建DataFrame
    input_df = pd.DataFrame([input_data])
    input_df = input_df[feature_cols]

    # 标准化
    input_scaled = input_df.copy()
    input_scaled[continuous_vars] = scaler.transform(input_df[continuous_vars])

    # 预测
    prob = model.predict_proba(input_scaled)[0, 1]
    pred = model.predict(input_scaled)[0]

    # 风险分级
    if prob >= 0.5:
        risk_level = "高风险"
        risk_class = "risk-high"
        advice = "⚠️ <b>建议:</b> 建议采用鼻肠管或胃造瘘途径；使用短肽型或疾病专用型营养液；持续泵入喂养；起始速度20-30ml/h缓慢递增；考虑预防性使用促胃动力药；每4h评估胃残余量；必要时联合肠外营养。"
    elif prob >= 0.3:
        risk_level = "中风险"
        risk_class = "risk-medium"
        advice = "⚡ <b>建议:</b> 建议持续泵入喂养；起始速度30-40ml/h；每6h评估胃残余量；监测腹部体征；如条件允许使用短肽型营养液。"
    else:
        risk_level = "低风险"
        risk_class = "risk-low"
        advice = "✅ <b>建议:</b> 可按标准EN方案喂养；起始速度40-50ml/h；每8h评估胃残余量；常规监测。"

    # 显示结果
    st.markdown("---")
    st.markdown("""
    <div class="result-box">
        <h3 style="text-align:center; color:#1E3A5F;">📊 预测结果</h3>
        <p style="text-align:center; font-size:36px; font-weight:bold; color:#1E3A5F;">
            {:.1f}%
        </p>
        <p style="text-align:center;">
            ENFI发生概率
        </p>
        <p style="text-align:center;">
            风险等级: <span class="{}">{}</span>
        </p>
        <hr>
        <p style="font-size:14px; line-height:1.6;">
            {}
        </p>
    </div>
    """.format(prob*100, risk_class, risk_level, advice), unsafe_allow_html=True)

# 页脚
st.markdown("""
<div class="footer">
    <b>老年神经重症患者肠内营养喂养不耐受风险预测模型</b><br>
    广州医科大学附属番禺中心医院 重症医学科二区 | 项目编号: 2026-Z04-XXX<br>
    模型AUC=0.620 | 基于900例回顾性数据构建 | 仅供临床参考
</div>
""", unsafe_allow_html=True)
