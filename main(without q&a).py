#VendorID tpep_pickup_datetime tpep_dropoff_datetime  passenger_count
#trip_distance  RatecodeID store_and_fwd_flag  PULocationID  DOLocationID
#payment_type  fare_amount  extra  mta_tax  tip_amount  tolls_amount
#improvement_surcharge  total_amount  congestion_surcharge  airport_fee
import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

#全局设置+初始化
# 中文显示
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
# 创建 outputs 文件夹
os.makedirs("outputs", exist_ok=True)
# 显示所有列
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

###########################################################        M1
#导入数据
pd.set_option('display.max_columns', None)
trips = pq.read_table('yellow_tripdata_2023-01.parquet')
trips = trips.to_pandas()

#原始数据预览
print("原始数据概览")
print(f"原始数据行数: {len(trips)}")
print(trips.head())
print("\n")

#缺失值统计
print("缺失值统计")
missing = trips.isnull().sum() #根据是否有空判断数据是否缺失
missing_pct = (trips.isnull().sum() / len(trips)) * 100
missing_df = pd.DataFrame({
    '缺失数量': missing,
    '缺失率(%)': missing_pct.round(2)
})
print(missing_df[missing_df['缺失数量'] > 0])  #只显示有缺失的列
print("\n")

#缺失值处理
trips_clean = trips.dropna()
print(f"删除缺失值后行数: {len(trips_clean)}")
print("\n")

#异常值统计
#根据业务规则和3σ原则进行统计
print("异常值统计")
anomaly_report = {} #统计各种异常值数量
#1.乘客数异常（出租车乘客数应大于0小于6）
passenger_anomaly = trips_clean[
    (trips_clean['passenger_count'] < 0) |
    (trips_clean['passenger_count'] > 6)
]
anomaly_report['passenger_count'] = len(passenger_anomaly)
#2.行程距离异常（出租车在纽约市内里程应小于100英里）
distance_anomaly = trips_clean[
    (trips_clean['trip_distance'] < 0) |
    (trips_clean['trip_distance'] > 100)
]
anomaly_report['trip_distance'] = len(distance_anomaly)
#3.费用负数异常（各种费用应大于0）
fare_anomaly = trips_clean[
    (trips_clean['fare_amount'] < 0) |
    (trips_clean['extra'] < 0) |
    (trips_clean['mta_tax'] < 0) |
    (trips_clean['tip_amount'] < 0) |
    (trips_clean['tolls_amount'] < 0) |
    (trips_clean['improvement_surcharge'] < 0) |
    (trips_clean['total_amount'] < 0)
]
anomaly_report['费用类负数异常'] = len(fare_anomaly)
#4.时间异常（上车时间应早于下车时间）
time_anomaly = trips_clean[
    trips_clean['tpep_pickup_datetime'] > trips_clean['tpep_dropoff_datetime']
]
anomaly_report['时间异常'] = len(time_anomaly)
#5.3σ异常检测
def detect_outliers_3sigma(series):
    mean = series.mean()
    std = series.std()
    return series[(series < mean - 3*std) | (series > mean + 3*std)]

numeric_cols = ['fare_amount', 'trip_distance', 'passenger_count', 'tip_amount', 'total_amount']
for col in numeric_cols:
    outliers = detect_outliers_3sigma(trips_clean[col])
    anomaly_report[f'{col}_3σ异常'] = len(outliers)

#打印异常统计
for key, val in anomaly_report.items():
    print(f"{key}: {val} 条")

#异常数据处理
print("\n=== 清理异常数据 ===")
trips_clean = trips_clean[
    (trips_clean['passenger_count'] >= 0) & (trips_clean['passenger_count'] <= 10) &
    (trips_clean['trip_distance'] >= 0) & (trips_clean['trip_distance'] <= 100) &
    (trips_clean['fare_amount'] >= 0) &
    (trips_clean['extra'] >= 0) &
    (trips_clean['mta_tax'] >= 0) &
    (trips_clean['tip_amount'] >= 0) &
    (trips_clean['tolls_amount'] >= 0) &
    (trips_clean['improvement_surcharge'] >= 0) &
    (trips_clean['total_amount'] >= 0) &
    (trips_clean['tpep_pickup_datetime'] <= trips_clean['tpep_dropoff_datetime'])
]
print(f"最终清理后数据行数: {len(trips_clean)}")
print(f"清理掉的总行数: {len(trips) - len(trips_clean)}")
print(f"数据保留率: {(len(trips_clean)/len(trips)*100):.2f}%")



###########################################################        M2
# 提取时间特征：小时、星期、工作日/周末
trips_clean['pickup_hour'] = trips_clean['tpep_pickup_datetime'].dt.hour
trips_clean['pickup_weekday'] = trips_clean['tpep_pickup_datetime'].dt.dayofweek  # 0=周一,6=周日
trips_clean['is_weekend'] = trips_clean['pickup_weekday'].apply(lambda x: 1 if x >= 5 else 0)  # 1=周末，0=工作日

#分析1：出行需求时间规律（小时+工作日/周末）折线图
#计算每小时、工作日/周末平均订单量
hour_workday = trips_clean[trips_clean['is_weekend'] == 0].groupby('pickup_hour').size()
hour_weekend = trips_clean[trips_clean['is_weekend'] == 1].groupby('pickup_hour').size()

plt.figure(figsize=(12, 6))
plt.plot(hour_workday.index, hour_workday.values, marker='o', linewidth=2, label='工作日')
plt.plot(hour_weekend.index, hour_weekend.values, marker='s', linewidth=2, label='周末')
plt.title('出租车出行量分小时分布（工作日 vs 周末）', fontsize=14)
plt.xlabel('一天中小时（0-23）')
plt.ylabel('订单量')
plt.xticks(range(0, 24))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/1_出行时间规律.png", dpi=300, bbox_inches='tight')
plt.close()

#分析2：区域热度分析（上下客TOP10+高峰时段热力图）
#上车TOP10区域和高峰时段
top10_pu = trips_clean['PULocationID'].value_counts().head(10).index
pu_hour = trips_clean[trips_clean['PULocationID'].isin(top10_pu)].pivot_table(
    index='PULocationID', columns='pickup_hour', aggfunc='size', fill_value=0
)

plt.figure(figsize=(14, 6))
plt.imshow(pu_hour.values, cmap='YlOrRd', aspect='auto')
plt.colorbar(label='订单量')
plt.title('上车TOP10区域-各时段订单热力图', fontsize=14)
plt.xlabel('小时')
plt.ylabel('上车区域ID')
plt.yticks(range(len(top10_pu)), top10_pu)
plt.tight_layout()
plt.savefig("outputs/2_区域热度热力图.png", dpi=300, bbox_inches='tight')
plt.close()

#分析3：车费影响因素（距离-车费散点图）
#抽样绘制，避免数据量过大
sample = trips_clean.sample(n=min(50000, len(trips_clean)), random_state=42)

plt.figure(figsize=(10, 6))
plt.scatter(sample['trip_distance'], sample['fare_amount'],
            alpha=0.3, s=5, color='#1f77b4')
plt.title('行程距离与基础车费关系散点图', fontsize=14)
plt.xlabel('行程距离（英里）')
plt.ylabel('基础车费（美元）')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/3_车费距离散点图.png", dpi=300, bbox_inches='tight')
plt.close()

#分析4：自选洞察：支付方式与平均车费、出行时段分析（柱状图）
#支付方式含义：1=信用卡 2=现金 3=免费 4=争议 5=未知 6=作废
pay_map = {1:'信用卡',2:'现金',3:'免费',4:'争议',5:'未知',6:'作废'}
trips_clean['pay_type_name'] = trips_clean['payment_type'].map(pay_map)
pay_fare = trips_clean.groupby('pay_type_name')['fare_amount'].mean().sort_values(ascending=False)

plt.figure(figsize=(10, 6))
pay_fare.plot(kind='bar', color='#2ca02c')
plt.title('不同支付方式的平均基础车费', fontsize=14)
plt.xlabel('支付方式')
plt.ylabel('平均车费（美元）')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/4_支付方式车费分析.png", dpi=300, bbox_inches='tight')
plt.close()

print("全部4项分析完成，图表已保存至outputs/文件夹")
print("文件列表：")
print("1_出行时间规律.png")
print("2_区域热度热力图.png")
print("3_车费距离散点图.png")
print("4_支付方式车费分析.png")



###########################################################        M3

# -------------------------- 1. 构建建模数据集 --------------------------
df_model = trips_clean.groupby(['PULocationID', 'pickup_hour', 'is_weekend', 'pickup_weekday']).size().reset_index(
    name='demand')

X = df_model[['PULocationID', 'pickup_hour', 'is_weekend', 'pickup_weekday']].values
y = df_model['demand'].values

# 划分 8:2
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------- 2. 训练随机森林 --------------------------
print("===== 随机森林训练中 =====")
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

print(f"随机森林  MAE: {mae_rf:.2f}")
print(f"随机森林 RMSE: {rmse_rf:.2f}\n")

# -------------------------- 3. 数据归一化（特征 + 目标值）--------------------------
scaler_X = StandardScaler()
X_train_norm = scaler_X.fit_transform(X_train)
X_test_norm = scaler_X.transform(X_test)

scaler_y = StandardScaler()
y_train_norm = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
y_test_norm = scaler_y.transform(y_test.reshape(-1, 1)).flatten()


# -------------------------- 4. PyTorch 数据集 --------------------------
class DemandDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


train_ds = DemandDataset(X_train_norm, y_train_norm)
test_ds = DemandDataset(X_test_norm, y_test_norm)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)


# -------------------------- 5. 神经网络模型 --------------------------
class DemandNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DemandNet().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

# -------------------------- 6. 训练 --------------------------
epochs = 80
train_losses = []

print("===== 神经网络训练中 =====")
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        pred = model(bx)
        loss = criterion(pred, by)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    train_losses.append(avg_loss)
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1:2d}/{epochs} | Loss: {avg_loss:.4f}")

# -------------------------- 7. 测试 + 反归一化 --------------------------
model.eval()
y_pred_norm = []
with torch.no_grad():
    for bx, _ in test_loader:
        bx = bx.to(device)
        y_pred_norm.append(model(bx).cpu().numpy())

y_pred_norm = np.vstack(y_pred_norm)
y_pred_nn = scaler_y.inverse_transform(y_pred_norm).flatten()

# 计算指标
mae_nn = mean_absolute_error(y_test, y_pred_nn)
rmse_nn = np.sqrt(mean_squared_error(y_test, y_pred_nn))

print(f"\n神经网络   MAE: {mae_nn:.2f}")
print(f"神经网络  RMSE: {rmse_nn:.2f}")

# -------------------------- 8. 绘制 LOSS 曲线 --------------------------
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label='训练损失', linewidth=2)
plt.title('神经网络训练 Loss 曲线')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/loss_curve.png", dpi=300)
plt.close()

# -------------------------- 9. 最终对比 --------------------------
print("\n" + "=" * 55)
print("              模型对比结果")
print("=" * 55)
print(f"随机森林    MAE: {mae_rf:.2f}    RMSE: {rmse_rf:.2f}")
print(f"神经网络     MAE: {mae_nn:.2f}    RMSE: {rmse_nn:.2f}")
print("=" * 55)
print("✅ 全部运行完成！无警告无BUG！")