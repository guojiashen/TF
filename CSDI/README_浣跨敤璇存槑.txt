CSDI Indoor mid5 官方源码适配包
============================================================

这个压缩包不包含完整官方 CSDI 源码，而是一个“适配层”。
原因：当前环境不能直接 git clone GitHub；同时也更建议你从官方仓库拉取最新代码。

官方仓库：
https://github.com/ermongroup/CSDI

适配目标：
- 只输入轨迹 pkl 文件，不使用地图、不使用 grid_id、不使用邻接矩阵
- 数据任务与你的 FlowField_TrajImpute 对齐：seq_len=25, pred_start=10, pred_end=14
- 输入特征只使用 scaled/full x,y 坐标
- 输出指标与你的方法对齐：test_mse, test_mae, test_rmse, test_ade, test_fde, step_metrics
- 额外输出稳定性/轨迹形状指标：MaxDE, MR@0.5, MR@1.0, VelocityError, PathLengthError, DirectionCosine

一、放置方式
------------------------------------------------------------
推荐目录：
E:\FlowField_TrajImpute\compares\CSDI

步骤：
1. 进入 compares 文件夹：
   Set-Location "E:\FlowField_TrajImpute\compares"

2. 克隆官方仓库：
   git clone https://github.com/ermongroup/CSDI.git CSDI

3. 将本压缩包里的所有文件复制/解压到：
   E:\FlowField_TrajImpute\compares\CSDI

复制后 CSDI 根目录中应出现：
   dataset_indoor_mid5.py
   main_model_indoor.py
   metrics_indoor.py
   exe_indoor_mid5.py
   config\indoor_mid5.yaml

二、安装依赖
------------------------------------------------------------
进入官方仓库目录：
   Set-Location "E:\FlowField_TrajImpute\compares\CSDI"

安装官方依赖：
   pip install -r requirements.txt

如果缺少 tqdm/yaml：
   pip install tqdm pyyaml

三、训练 + 测试一行命令 PowerShell
------------------------------------------------------------
Set-Location "E:\FlowField_TrajImpute\compares\CSDI"; python .\exe_indoor_mid5.py --train_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_train_data.pkl" --val_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_val_data.pkl" --test_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_test_data.pkl" --out_dir ".\save\indoor_mid5_csdi" --device cuda:0 --epochs 200 --batch_size 64 --nsample 20

如果没有 GPU，改成：
Set-Location "E:\FlowField_TrajImpute\compares\CSDI"; python .\exe_indoor_mid5.py --train_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_train_data.pkl" --val_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_val_data.pkl" --test_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_test_data.pkl" --out_dir ".\save\indoor_mid5_csdi" --device cpu --epochs 200 --batch_size 32 --nsample 10

四、仅测试已有模型
------------------------------------------------------------
python .\exe_indoor_mid5.py --eval_only --model_path ".\save\indoor_mid5_csdi\best_model.pth" --train_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_train_data.pkl" --val_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_val_data.pkl" --test_masked_pkl "..\..\Data\Traj_mid5\Norm_Masked_test_data.pkl" --out_dir ".\save\indoor_mid5_csdi" --device cuda:0 --nsample 20

五、输出文件
------------------------------------------------------------
输出目录默认：
E:\FlowField_TrajImpute\compares\CSDI\save\indoor_mid5_csdi

主要结果：
- test_metrics.json
- result_summary.json
- train_history.json
- per_sample_metrics.csv
- csdi_predictions.npz
- best_model.pth
- latest_model.pth

六、公平性说明
------------------------------------------------------------
这个适配包保持官方 CSDI 的核心模型结构：CSDI_base + diff_CSDI。
改变的部分只有：
1. 数据读取器：读取你的 Indoor mid5 pkl；
2. 固定 mask：只补第 10~14 个点；
3. 评估指标：按你的 FlowField 方法同样的 MSE/MAE/RMSE/ADE/FDE 输出；
4. 不使用地图、grid_id、邻接矩阵或任何额外输入。

注意：
CSDI 是概率生成模型，测试时会生成 nsample 条补全样本。
默认用 sample mean 得到一个确定性预测，与其他确定性 baseline 公平比较。
如果想用 median，可以加参数：--agg median
