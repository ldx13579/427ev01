import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import os
from datetime import datetime

from data_loader import StockDataLoader
from models import (
    build_basic_lstm_model, 
    build_attention_lstm_model,
    build_attention_lstm_with_weights_model,
    ModelFactory
)
from train_evaluate import (
    train_model, predict_model, calculate_metrics, 
    print_metrics, plot_training_history, plot_predictions,
    plot_attention_weights, compare_models_metrics,
    plot_r2_comparison, create_comparison_report,
    inverse_transform_predictions, inverse_transform_labels,
    compare_training_histories, compare_predictions,
    create_multi_model_report, create_comprehensive_comparison,
    ModelComparisonManager, get_model_colors, generate_distinct_colors
)

import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


def run_experiment(config):
    print("="*100)
    print("基于LSTM的股票价格预测系统")
    print("="*100)
    print(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    print("当前配置:")
    print(f"  - 股票代码: {config['ticker']}")
    print(f"  - 时间范围: {config['start_date']} 至 {config['end_date']}")
    print(f"  - 序列长度: {config['sequence_length']}")
    print(f"  - 使用多头注意力: {config['use_multi_head']}")
    if config['use_multi_head']:
        print(f"  - 注意力头数: {config['num_attention_heads']}")
    print(f"  - MAPE平滑处理: {config['mape_smooth_zero']}")
    print()
    
    os.makedirs(config['output_dir'], exist_ok=True)
    
    print("第1步: 加载和预处理数据...")
    print("-"*100)
    
    data_loader = StockDataLoader(
        ticker=config['ticker'],
        start_date=config['start_date'],
        end_date=config['end_date'],
        sequence_length=config['sequence_length']
    )
    
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = data_loader.load_and_preprocess()
    
    print(f"训练集形状: X={X_train.shape}, y={y_train.shape}")
    print(f"验证集形状: X={X_val.shape}, y={y_val.shape}")
    print(f"测试集形状: X={X_test.shape}, y={y_test.shape}")
    print(f"特征数量: {X_train.shape[2]}")
    print()
    
    comparison_manager = ModelComparisonManager(baseline_model_name='Basic LSTM')
    
    print("第2步: 构建并训练基础LSTM模型...")
    print("-"*100)
    
    basic_model = build_basic_lstm_model(
        sequence_length=config['sequence_length'],
        num_features=X_train.shape[2],
        lstm_units=config['lstm_units'],
        dropout_rate=config['dropout_rate'],
        learning_rate=config['learning_rate']
    )
    
    print("基础LSTM模型结构:")
    basic_model.summary()
    print()
    
    print("开始训练基础LSTM模型...")
    basic_history = train_model(
        basic_model,
        X_train, y_train,
        X_val, y_val,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        model_path=os.path.join(config['output_dir'], 'basic_lstm_best.h5')
    )
    
    print("\n第3步: 构建并训练注意力机制增强的LSTM模型...")
    print("-"*100)
    print(f"配置: use_multi_head={config['use_multi_head']}, num_heads={config['num_attention_heads']}")
    
    attention_model = build_attention_lstm_with_weights_model(
        sequence_length=config['sequence_length'],
        num_features=X_train.shape[2],
        lstm_units=config['lstm_units'],
        dropout_rate=config['dropout_rate'],
        learning_rate=config['learning_rate'],
        use_multi_head=config['use_multi_head'],
        num_heads=config['num_attention_heads']
    )
    
    if config['use_multi_head']:
        model_name = f"Multi-Head Attention LSTM ({config['num_attention_heads']} heads)"
    else:
        model_name = "Attention LSTM"
    
    print(f"\n{model_name} 模型结构:")
    attention_model.summary()
    print()
    
    print(f"开始训练 {model_name}...")
    attention_history = train_model(
        attention_model,
        X_train, y_train,
        X_val, y_val,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        model_path=os.path.join(config['output_dir'], 'attention_lstm_best.h5')
    )
    
    print("\n第4步: 模型预测与评估...")
    print("-"*100)
    
    print("\n基础LSTM模型预测 (输出标准化值)...")
    basic_preds_scaled = predict_model(
        basic_model, X_test, is_attention_model=False
    )
    
    print(f"\n{model_name} 预测 (输出标准化值)...")
    attention_preds_scaled, attention_weights = predict_model(
        attention_model, X_test, is_attention_model=True
    )
    
    print("\n执行逆缩放转换 (统一在评估流程外部进行)...")
    y_test_actual = inverse_transform_labels(y_test, data_loader.scaler_close)
    basic_predictions = inverse_transform_predictions(basic_preds_scaled, data_loader.scaler_close)
    attention_predictions = inverse_transform_predictions(attention_preds_scaled, data_loader.scaler_close)
    
    print("\n计算评估指标...")
    basic_metrics = calculate_metrics(
        y_test_actual.flatten(), 
        basic_predictions.flatten(),
        smooth_zero=config['mape_smooth_zero']
    )
    print_metrics(basic_metrics, "基础LSTM模型")
    
    attention_metrics = calculate_metrics(
        y_test_actual.flatten(), 
        attention_predictions.flatten(),
        smooth_zero=config['mape_smooth_zero']
    )
    print_metrics(attention_metrics, model_name)
    
    print("\n将模型添加到对比管理器...")
    comparison_manager.add_model(
        'Basic LSTM',
        metrics=basic_metrics,
        history=basic_history,
        predictions=basic_predictions.flatten(),
        model_config={'use_multi_head': False, 'num_heads': 1}
    )
    
    comparison_manager.add_model(
        model_name,
        metrics=attention_metrics,
        history=attention_history,
        predictions=attention_predictions.flatten(),
        model_config={
            'use_multi_head': config['use_multi_head'],
            'num_heads': config['num_attention_heads']
        }
    )
    
    print("\n第5步: 模型对比与可视化...")
    print("-"*100)
    
    histories_dict = {
        'Basic LSTM': basic_history,
        model_name: attention_history
    }
    
    print("\n生成训练历史对比图 (使用动态分配的颜色)...")
    compare_training_histories(
        histories_dict,
        save_path=os.path.join(config['output_dir'], 'training_history_comparison.png')
    )
    
    print("\n生成各模型单独的训练历史图...")
    plot_training_history(
        basic_history, 
        model_name="Basic LSTM",
        save_path=os.path.join(config['output_dir'], 'basic_lstm_training_history.png')
    )
    
    plot_training_history(
        attention_history, 
        model_name=model_name,
        save_path=os.path.join(config['output_dir'], 'attention_lstm_training_history.png')
    )
    
    predictions_dict = {
        'Basic LSTM': basic_predictions.flatten(),
        model_name: attention_predictions.flatten()
    }
    
    print("\n生成综合预测结果对比图...")
    compare_predictions(
        y_test_actual.flatten(),
        predictions_dict,
        save_path=os.path.join(config['output_dir'], 'all_predictions_comparison.png')
    )
    
    print("\n生成各模型单独的预测结果图...")
    plot_predictions(
        y_test_actual.flatten(), basic_predictions.flatten(),
        model_name="Basic LSTM",
        save_path=os.path.join(config['output_dir'], 'basic_lstm_predictions.png')
    )
    
    plot_predictions(
        y_test_actual.flatten(), attention_predictions.flatten(),
        model_name=model_name,
        save_path=os.path.join(config['output_dir'], 'attention_lstm_predictions.png')
    )
    
    print(f"\n生成注意力权重可视化 (使用配置中的参数: use_multi_head={config['use_multi_head']})...")
    
    sample_indices = [0, len(attention_weights) // 2, -1]
    
    for sample_idx in sample_indices:
        actual_idx = sample_idx if sample_idx >= 0 else len(attention_weights) + sample_idx
        
        print(f"\n可视化样本 {actual_idx} 的注意力权重...")
        
        if config['use_multi_head']:
            plot_attention_weights(
                attention_weights, 
                sequence_length=config['sequence_length'],
                sample_idx=actual_idx,
                model_name=model_name,
                plot_type='bar',
                num_heads=config['num_attention_heads'],
                save_path=os.path.join(
                    config['output_dir'], 
                    f'attention_weights_sample_{actual_idx}_bar.png'
                )
            )
            
            plot_attention_weights(
                attention_weights, 
                sequence_length=config['sequence_length'],
                sample_idx=actual_idx,
                model_name=model_name,
                plot_type='line',
                num_heads=config['num_attention_heads'],
                save_path=os.path.join(
                    config['output_dir'], 
                    f'attention_weights_sample_{actual_idx}_line.png'
                )
            )
        else:
            plot_attention_weights(
                attention_weights, 
                sequence_length=config['sequence_length'],
                sample_idx=actual_idx,
                model_name=model_name,
                plot_type='bar',
                num_heads=1,
                save_path=os.path.join(
                    config['output_dir'], 
                    f'attention_weights_sample_{actual_idx}.png'
                )
            )
    
    metrics_dict = {
        'Basic LSTM': basic_metrics,
        model_name: attention_metrics
    }
    
    print("\n生成模型指标对比图...")
    compare_models_metrics(
        metrics_dict,
        save_path=os.path.join(config['output_dir'], 'metrics_comparison.png')
    )
    
    plot_r2_comparison(
        metrics_dict,
        save_path=os.path.join(config['output_dir'], 'r2_comparison.png')
    )
    
    print("\n生成综合对比报告...")
    comprehensive_df = comparison_manager.generate_all_reports(
        y_true=y_test_actual.flatten(),
        output_dir=config['output_dir']
    )
    
    print("\n第6步: 总结分析...")
    print("="*100)
    
    valid_basic = not np.isnan(basic_metrics['MSE'])
    valid_attn = not np.isnan(attention_metrics['MSE'])
    
    if valid_basic and valid_attn:
        mse_improvement = ((basic_metrics['MSE'] - attention_metrics['MSE']) / basic_metrics['MSE']) * 100
        rmse_improvement = ((basic_metrics['RMSE'] - attention_metrics['RMSE']) / basic_metrics['RMSE']) * 100
        mae_improvement = ((basic_metrics['MAE'] - attention_metrics['MAE']) / basic_metrics['MAE']) * 100
        
        if not np.isnan(basic_metrics['R2']) and not np.isnan(attention_metrics['R2']):
            r2_improvement = attention_metrics['R2'] - basic_metrics['R2']
        else:
            r2_improvement = np.nan
        
        print(f"\n{model_name} 相对于基础LSTM的性能提升:")
        print(f"  - MSE 降低: {mse_improvement:+.2f}%")
        print(f"  - RMSE 降低: {rmse_improvement:+.2f}%")
        print(f"  - MAE 降低: {mae_improvement:+.2f}%")
        if not np.isnan(r2_improvement):
            print(f"  - R² 提升: {r2_improvement:+.4f}")
        
        avg_improvement = (mse_improvement + rmse_improvement + mae_improvement) / 3
        
        print("\n结论:")
        if avg_improvement > 0:
            print(f"  ✓ 注意力机制成功增强了模型对长期依赖信息的捕捉能力")
            print(f"  ✓ 预测准确率得到了显著提升 (平均提升约{avg_improvement:.2f}%)")
            if config['use_multi_head']:
                print(f"  ✓ 多头注意力 ({config['num_attention_heads']} heads) 提供了更丰富的特征表示")
        else:
            print(f"  ✗ 注意力机制在本次实验中未带来显著提升，可能需要调整超参数")
            print(f"  建议尝试: 调整学习率、增加训练轮数、调整序列长度、调整LSTM单元数")
    else:
        print("\n警告: 部分指标无法计算，无法进行完整对比")
    
    print("\n本次改进的关键特性:")
    print("  1. ✓ 配置统一驱动: use_multi_head 参数同时控制模型结构和可视化")
    print("  2. ✓ 确保一致性: num_attention_heads 在模型创建和可视化时完全一致")
    print("  3. ✓ 综合对比报告: 支持任意模型列表，动态计算相对于基准的提升")
    print("  4. ✓ ModelComparisonManager: 统一管理多模型的指标、历史、预测结果")
    print("  5. ✓ MAPE安全处理: 平滑处理分母为零的情况，避免程序中断")
    print("  6. ✓ 逆缩放独立: 预测函数仅输出标准化值，逆缩放统一在外部进行")
    
    print(f"\n所有结果已保存至: {os.path.abspath(config['output_dir'])}")
    print("="*100)
    
    return {
        'basic_model': basic_model,
        'attention_model': attention_model,
        'basic_metrics': basic_metrics,
        'attention_metrics': attention_metrics,
        'y_test_actual': y_test_actual,
        'basic_predictions': basic_predictions,
        'attention_predictions': attention_predictions,
        'attention_weights': attention_weights,
        'config': config,
        'model_name': model_name
    }


def main():
    config = {
        'ticker': 'AAPL',
        'start_date': '2018-01-01',
        'end_date': '2024-01-01',
        'sequence_length': 60,
        'train_ratio': 0.8,
        'val_ratio': 0.1,
        'lstm_units': [128, 64, 32],
        'dropout_rate': 0.2,
        'learning_rate': 0.001,
        'epochs': 100,
        'batch_size': 32,
        'output_dir': './results',
        'use_multi_head': False,
        'num_attention_heads': 8,
        'mape_smooth_zero': True
    }
    
    results = run_experiment(config)
    
    return results


if __name__ == '__main__':
    main()
