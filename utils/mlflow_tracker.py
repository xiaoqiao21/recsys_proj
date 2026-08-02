import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from utils.mlflow_tracker import RecSysTracker

# 加载样本数据
df = pd.read_parquet('/home/jovyan/data/clickstream_raw.parquet')
print(f"数据加载成功: {len(df)} 行")

# 构造极简基线特征与标签（仅为验证流程）
df['label'] = (df['page_url'] == '/checkout').astype(int)
features = ['dwell_time_ms']
X, y = df[features], df['label']

# 训练基线模型
model = RandomForestClassifier(n_estimators=10, max_depth=3)
model.fit(X, y)
metrics = {'accuracy': model.score(X, y)}

# 使用封装模板记录实验
tracker = RecSysTracker("clickstream_intent_baseline")
tracker.log_experiment(
    params={'n_estimators': 10, 'max_depth': 3},
    metrics=metrics,
    df_sample=df.head(100),
    model=model
)