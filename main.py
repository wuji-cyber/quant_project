import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_auc_score

# ========== 1. 生成虚拟股票数据 ==========
print("生成虚拟股票数据...")

# 参数设置
stock_list = ['A', 'B', 'C', 'D', 'E']   # 5只虚拟股票
start_date = datetime(2023, 1, 1)
end_date = datetime(2026, 3, 24)
days = (end_date - start_date).days

np.random.seed(42)  # 固定随机种子，保证结果可复现

all_data = []
for stock in stock_list:
    # 生成日期序列
    dates = pd.date_range(start=start_date, end=end_date, freq='B')  # 工作日
    n = len(dates)
    
    # 生成价格序列：随机游走 + 微小趋势
    returns = np.random.normal(0.0005, 0.02, n)   # 平均收益0.05%日，波动2%
    prices = 100 * np.exp(np.cumsum(returns))
    opens = prices * (1 + np.random.normal(0, 0.005, n))
    highs = np.maximum(opens, prices) * (1 + np.random.uniform(0, 0.01, n))
    lows = np.minimum(opens, prices) * (1 - np.random.uniform(0, 0.01, n))
    volumes = np.random.uniform(1e6, 1e8, n)
    
    df = pd.DataFrame({
        'date': dates,
        'open': opens,
        'high': highs,
        'low': lows,
        'close': prices,
        'volume': volumes,
        'stock_code': stock
    })
    all_data.append(df)

df_raw = pd.concat(all_data, ignore_index=True)
print(f"生成数据行数: {len(df_raw)}")

# ========== 2. 特征工程 ==========
df_raw = df_raw.sort_values(['stock_code', 'date'])
df = df_raw.copy()

def add_features(g):
    g = g.copy()
    g['ret_1'] = g['close'].pct_change(1)          # 过去1天收益率
    g['ret_5'] = g['close'].pct_change(5)          # 过去5天收益率
    g['volatility_5'] = g['ret_1'].rolling(5).std() # 5天波动率
    g['volume_ratio'] = g['volume'] / g['volume'].rolling(5).mean()  # 成交量比
    g['future_return'] = g['close'].shift(-1) / g['close'] - 1   # 未来1天收益率（标签）
    g['label'] = (g['future_return'] > 0).astype(int)            # 分类标签：上涨为1
    return g

df = df.groupby('stock_code', group_keys=False).apply(add_features)
df = df.dropna().reset_index(drop=True)
print(f"特征工程后数据行数: {len(df)}")

# ========== 3. 按时间划分 ==========
all_dates = sorted(df['date'].unique())
total_days = len(all_dates)
train_days = all_dates[:int(total_days*0.6)]
val_days = all_dates[int(total_days*0.6):int(total_days*0.8)]
test_days = all_dates[int(total_days*0.8):]

train_data = df[df['date'].isin(train_days)]
val_data = df[df['date'].isin(val_days)]
test_data = df[df['date'].isin(test_days)]

feature_cols = ['ret_1', 'ret_5', 'volatility_5', 'volume_ratio']
X_train, y_train = train_data[feature_cols], train_data['label']
X_val, y_val = val_data[feature_cols], val_data['label']
X_test, y_test = test_data[feature_cols], test_data['label']

print(f"训练集: {len(X_train)} 样本")
print(f"验证集: {len(X_val)} 样本")
print(f"测试集: {len(X_test)} 样本")

# ========== 4. 训练 XGBoost ==========
# 4. 训练 XGBoost
print("训练模型...")
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.05,
    random_state=42,
    verbosity=0,
    use_label_encoder=False,
    eval_metric='auc'
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
print("训练完成")

# ========== 5. 评估 ==========
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]
acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print(f"\n测试集准确率: {acc:.4f}")
print(f"测试集 AUC: {auc:.4f}")

importance = pd.DataFrame({
    '特征': feature_cols,
    '重要性': model.feature_importances_
}).sort_values('重要性', ascending=False)
print("\n特征重要性:")
print(importance)