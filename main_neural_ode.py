import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import os
from datetime import datetime

from data_loader import StockDataLoader
from models import build_basic_lstm_model
from advanced_models import (
    calculate_sharpe_ratio, calculate_max_drawdown,
    calculate_sortino_ratio, calculate_calmar_ratio,
    identify_market_regimes, evaluate_by_regime
)
from neural_ode_gcn import (
    ODEFunction, NeuralODELayer,
    IrregularTimeEncoder,
    GraphConvolutionLayer, IndustryGCNLayer,
    ProbabilisticForecastLayer,
    build_neural_ode_gcn_model,
    prepare_irregular_time_data,
    simulate_circuit_breaker_data,
    calculate_volatility_error,
    evaluate_stability,
    build_synthetic_industry_nodes,
    quantile_loss, gaussian_nll
)
from train_evaluate import (
    calculate_metrics, print_metrics,
    inverse_transform_predictions, inverse_transform_labels,
    compare_models_metrics, plot_r2_comparison,
    create_comprehensive_comparison, get_model_colors
)

import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


def plot_probabilistic_forecast(forecast_dict, actuals, sample_idx=0, 
                                 forecast_horizon=5, save_path=None):
    mean = forecast_dict['mean'][sample_idx]
    std = forecast_dict['std'][sample_idx]
    lower = forecast_dict['lower'][sample_idx]
    upper = forecast_dict['upper'][sample_idx]
    quantiles = forecast_dict['quantiles'][sample_idx]
    
    actual = actuals[sample_idx] if len(actuals.shape) > 1 else actuals
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    days = np.arange(forecast_horizon)
    
    ax1.plot(days, mean, 'b-', linewidth=2, label='Mean')
    ax1.plot(days, actual[:forecast_horizon], 'r--', linewidth=2, label='Actual')
    ax1.fill_between(days, lower, upper, alpha=0.3, color='blue', label='80% CI')
    
    ax1.set_xlabel('Forecast Day')
    ax1.set_ylabel('Price')
    ax1.set_title(f'Probabilistic Forecast (Sample {sample_idx})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[0, 1]
    x = np.arange(forecast_horizon)
    colors = plt.cm.RdYlGn(np.linspace(0, 1, quantiles.shape[1]))
    
    for q_idx in range(quantiles.shape[1]):
        ax2.plot(x, quantiles[:, q_idx], color=colors[q_idx], 
                linewidth=1.5, alpha=0.7,
                label=f'Q={0.1+q_idx*0.2:.1f}')
    
    ax2.plot(x, actual[:forecast_horizon], 'k--', linewidth=2, label='Actual')
    ax2.set_xlabel('Forecast Day')
    ax2.set_ylabel('Price')
    ax2.set_title('Quantile Forecasts')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[1, 0]
    ax3.bar(days, std, color='orange', alpha=0.7)
    ax3.set_xlabel('Forecast Day')
    ax3.set_ylabel('Predicted Std Dev')
    ax3.set_title('Uncertainty Over Forecast Horizon')
    ax3.grid(True, alpha=0.3, axis='y')
    
    ax4 = axes[1, 1]
    day_to_plot = 0
    if len(mean) > day_to_plot:
        mu = mean[day_to_plot]
        sigma = std[day_to_plot]
        actual_day = actual[day_to_plot] if len(actual) > day_to_plot else actual
        
        x_vals = np.linspace(mu - 3*sigma, mu + 3*sigma, 100)
        pdf = (1/(sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_vals - mu)/sigma)**2)
        
        ax4.plot(x_vals, pdf, 'b-', linewidth=2, label='Predicted Distribution')
        ax4.axvline(x=actual_day, color='r', linestyle='--', linewidth=2, label='Actual')
        ax4.axvline(x=mu, color='g', linestyle='-', linewidth=1.5, label='Mean')
        ax4.axvspan(mu - sigma, mu + sigma, alpha=0.2, color='blue', label='±1σ')
        
        ax4.set_xlabel('Price')
        ax4.set_ylabel('Probability Density')
        ax4.set_title(f'Predictive Distribution (Day {day_to_plot+1})')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_adjacency_matrix(adjacency, node_names=None, save_path=None):
    if len(adjacency.shape) == 3:
        adjacency = np.mean(adjacency, axis=0)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    im = ax.imshow(adjacency, cmap='viridis', aspect='auto')
    
    if node_names is None:
        num_nodes = adjacency.shape[0]
        node_names = [f'Node {i+1}' for i in range(num_nodes)]
        node_names[0] = 'Target Stock'
    
    ax.set_xticks(np.arange(len(node_names)))
    ax.set_yticks(np.arange(len(node_names)))
    ax.set_xticklabels(node_names, rotation=45, ha='right')
    ax.set_yticklabels(node_names)
    
    for i in range(len(node_names)):
        for j in range(len(node_names)):
            text = ax.text(j, i, f'{adjacency[i, j]:.2f}',
                          ha='center', va='center', color='white')
    
    ax.set_title('Learned Industry Graph Adjacency Matrix')
    plt.colorbar(im, ax=ax, label='Connection Strength')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_circuit_breaker_comparison(results_dict, save_path=None):
    models = list(results_dict.keys())
    colors = get_model_colors(models)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    volatility_errors = [results_dict[m]['volatility_error']['mse'] for m in models]
    bars = ax1.bar(models, volatility_errors, color=colors, alpha=0.7)
    ax1.set_ylabel('Volatility Prediction MSE')
    ax1.set_title('Volatility Prediction Error Under Circuit Breaker')
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars, volatility_errors):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.6f}',
                ha='center', va='bottom', fontsize=10)
    
    ax2 = axes[0, 1]
    coverage_errors = [results_dict[m]['stability']['coverage_error'] for m in models]
    bars2 = ax2.bar(models, coverage_errors, color=colors, alpha=0.7)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax2.set_ylabel('Coverage Error (Actual - Expected)')
    ax2.set_title('Prediction Interval Coverage Error')
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars2, coverage_errors):
        height = bar.get_height()
        va = 'bottom' if height >= 0 else 'top'
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}',
                ha='center', va=va, fontsize=10)
    
    ax3 = axes[1, 0]
    sharpness = [results_dict[m]['stability']['sharpness'] for m in models]
    bars3 = ax3.bar(models, sharpness, color=colors, alpha=0.7)
    ax3.set_ylabel('Sharpness (Interval Width / |Mean|)')
    ax3.set_title('Prediction Interval Sharpness')
    ax3.set_xticklabels(models, rotation=45, ha='right')
    ax3.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars3, sharpness):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}',
                ha='center', va='bottom', fontsize=10)
    
    ax4 = axes[1, 1]
    autocorr = [results_dict[m]['stability']['residual_autocorrelation_lag1'] for m in models]
    bars4 = ax4.bar(models, autocorr, color=colors, alpha=0.7)
    ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax4.set_ylabel('Residual Autocorrelation (Lag 1)')
    ax4.set_title('Prediction Stability (Lower = Better)')
    ax4.set_xticklabels(models, rotation=45, ha='right')
    ax4.grid(True, alpha=0.3, axis='y')
    
    for bar, val in zip(bars4, autocorr):
        height = bar.get_height()
        va = 'bottom' if height >= 0 else 'top'
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}',
                ha='center', va=va, fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def prepare_multi_step_targets(y, forecast_horizon=5):
    targets = []
    for i in range(len(y) - forecast_horizon + 1):
        targets.append(y[i:i+forecast_horizon].flatten())
    return np.array(targets)


def run_neural_ode_experiment(config):
    print("="*120)
    print("神经微分方程 + 图卷积股票预测系统")
    print("="*120)
    print(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    print("当前配置:")
    print(f"  - 股票代码: {config['ticker']}")
    print(f"  - 预测 horizon: {config['forecast_horizon']} 天")
    print(f"  - 使用神经ODE: {config['use_neural_ode']}")
    print(f"  - 使用行业图卷积: {config['use_gcn']}")
    print(f"  - 使用非均匀时间处理: {config['use_irregular_time']}")
    print(f"  - 概率预测分位数: {config['num_quantiles']}")
    print()
    
    os.makedirs(config['output_dir'], exist_ok=True)
    
    print("第1步: 加载和预处理数据...")
    print("-"*120)
    
    data_loader = StockDataLoader(
        ticker=config['ticker'],
        start_date=config['start_date'],
        end_date=config['end_date'],
        sequence_length=config['sequence_length']
    )
    
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = data_loader.load_and_preprocess()
    
    num_features = X_train.shape[2]
    
    print(f"原始数据形状:")
    print(f"  训练集: X={X_train.shape}, y={y_train.shape}")
    print(f"  验证集: X={X_val.shape}, y={y_val.shape}")
    print(f"  测试集: X={X_test.shape}, y={y_test.shape}")
    
    y_train_multi = prepare_multi_step_targets(y_train, config['forecast_horizon'])
    y_val_multi = prepare_multi_step_targets(y_val, config['forecast_horizon'])
    y_test_multi = prepare_multi_step_targets(y_test, config['forecast_horizon'])
    
    train_len = min(len(X_train), len(y_train_multi))
    val_len = min(len(X_val), len(y_val_multi))
    test_len = min(len(X_test), len(y_test_multi))
    
    X_train, y_train_multi = X_train[:train_len], y_train_multi[:train_len]
    X_val, y_val_multi = X_val[:val_len], y_val_multi[:val_len]
    X_test, y_test_multi = X_test[:test_len], y_test_multi[:test_len]
    
    print(f"\n多步预测目标形状:")
    print(f"  训练集: {y_train_multi.shape}")
    print(f"  验证集: {y_val_multi.shape}")
    print(f"  测试集: {y_test_multi.shape}")
    
    print("\n第2步: 准备行业节点数据...")
    print("-"*120)
    
    num_industry_nodes = config['num_industry_nodes']
    industry_feature_dim = config['industry_feature_dim']
    
    industry_nodes_train = build_synthetic_industry_nodes(
        num_nodes=num_industry_nodes,
        feature_dim=industry_feature_dim,
        batch_size=len(X_train)
    )
    
    industry_nodes_val = build_synthetic_industry_nodes(
        num_nodes=num_industry_nodes,
        feature_dim=industry_feature_dim,
        batch_size=len(X_val)
    )
    
    industry_nodes_test = build_synthetic_industry_nodes(
        num_nodes=num_industry_nodes,
        feature_dim=industry_feature_dim,
        batch_size=len(X_test)
    )
    
    print(f"行业节点数据形状:")
    print(f"  训练集: {industry_nodes_train.shape}")
    print(f"  验证集: {industry_nodes_val.shape}")
    print(f"  测试集: {industry_nodes_test.shape}")
    
    print("\n第3步: 准备非均匀时间数据...")
    print("-"*120)
    
    if config['use_irregular_time']:
        dates = data_loader.data.index
        
        features = data_loader.features.values
        
        irregular_data = prepare_irregular_time_data(
            features,
            dates,
            sequence_length=config['sequence_length']
        )
        
        print(f"非均匀时间数据形状:")
        print(f"  特征: {irregular_data['features'].shape}")
        print(f"  时间差: {irregular_data['time_deltas'].shape}")
        print(f"  掩码: {irregular_data['mask'].shape}")
        
        train_size = int(len(irregular_data['features']) * 0.8)
        val_size = int(len(irregular_data['features']) * 0.1)
        
        time_deltas_train = irregular_data['time_deltas'][:train_size]
        time_deltas_val = irregular_data['time_deltas'][train_size:train_size+val_size]
        time_deltas_test = irregular_data['time_deltas'][train_size+val_size:]
        
        mask_train = irregular_data['mask'][:train_size]
        mask_val = irregular_data['mask'][train_size:train_size+val_size]
        mask_test = irregular_data['mask'][train_size+val_size:]
        
        min_train = min(len(X_train), len(time_deltas_train))
        min_val = min(len(X_val), len(time_deltas_val))
        min_test = min(len(X_test), len(time_deltas_test))
        
        X_train = X_train[:min_train]
        X_val = X_val[:min_val]
        X_test = X_test[:min_test]
        
        y_train_multi = y_train_multi[:min_train]
        y_val_multi = y_val_multi[:min_val]
        y_test_multi = y_test_multi[:min_test]
        
        industry_nodes_train = industry_nodes_train[:min_train]
        industry_nodes_val = industry_nodes_val[:min_val]
        industry_nodes_test = industry_nodes_test[:min_test]
        
        time_deltas_train = time_deltas_train[:min_train]
        time_deltas_val = time_deltas_val[:min_val]
        time_deltas_test = time_deltas_test[:min_test]
        
        mask_train = mask_train[:min_train]
        mask_val = mask_val[:min_val]
        mask_test = mask_test[:min_test]
        
        train_inputs = {
            'price_features': X_train,
            'time_deltas': time_deltas_train,
            'mask': mask_train,
            'industry_nodes': industry_nodes_train
        }
        
        val_inputs = {
            'price_features': X_val,
            'time_deltas': time_deltas_val,
            'mask': mask_val,
            'industry_nodes': industry_nodes_val
        }
        
        test_inputs = {
            'price_features': X_test,
            'time_deltas': time_deltas_test,
            'mask': mask_test,
            'industry_nodes': industry_nodes_test
        }
    else:
        train_inputs = {
            'price_features': X_train,
            'industry_nodes': industry_nodes_train
        }
        
        val_inputs = {
            'price_features': X_val,
            'industry_nodes': industry_nodes_val
        }
        
        test_inputs = {
            'price_features': X_test,
            'industry_nodes': industry_nodes_test
        }
    
    print("\n第4步: 构建和训练神经ODE-GCN模型...")
    print("-"*120)
    
    model = build_neural_ode_gcn_model(
        sequence_length=config['sequence_length'],
        num_features=num_features,
        num_industry_nodes=num_industry_nodes,
        industry_feature_dim=industry_feature_dim,
        hidden_dim=128,
        ode_hidden_dim=64,
        forecast_horizon=config['forecast_horizon'],
        num_quantiles=config['num_quantiles'],
        use_irregular_time=config['use_irregular_time'],
        learning_rate=config['learning_rate']
    )
    
    print("神经ODE-GCN模型结构:")
    model.summary()
    print()
    
    print("开始训练...")
    history = model.fit(
        train_inputs,
        y_train_multi,
        validation_data=(val_inputs, y_val_multi),
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        verbose=1
    )
    
    model.save_weights(os.path.join(config['output_dir'], 'neural_ode_gcn_best.h5'))
    
    print("\n第5步: 模型预测和评估...")
    print("-"*120)
    
    predictions = model.predict(test_inputs)
    
    print("预测输出结构:")
    for key in predictions.keys():
        print(f"  {key}: {predictions[key].shape}")
    
    print("\n可视化概率预测...")
    for sample_idx in [0, len(X_test)//2, -1]:
        actual_idx = sample_idx if sample_idx >= 0 else len(y_test_multi) + sample_idx
        
        plot_probabilistic_forecast(
            predictions,
            y_test_multi,
            sample_idx=actual_idx,
            forecast_horizon=config['forecast_horizon'],
            save_path=os.path.join(
                config['output_dir'],
                f'prob_forecast_sample_{actual_idx}.png'
            )
        )
    
    if 'adjacency' in predictions:
        print("\n可视化学习到的行业关系图...")
        plot_adjacency_matrix(
            predictions['adjacency'],
            save_path=os.path.join(config['output_dir'], 'industry_adjacency.png')
        )
    
    print("\n逆缩放预测值...")
    y_test_actual = np.zeros_like(y_test_multi)
    predictions_actual = np.zeros_like(predictions['mean'])
    
    for i in range(config['forecast_horizon']):
        y_test_actual[:, i] = inverse_transform_labels(
            y_test_multi[:, i], data_loader.scaler_close
        ).flatten()
        
        predictions_actual[:, i] = inverse_transform_labels(
            predictions['mean'][:, i], data_loader.scaler_close
        ).flatten()
    
    predictions_lower = np.zeros_like(predictions['lower'])
    predictions_upper = np.zeros_like(predictions['upper'])
    
    for i in range(config['forecast_horizon']):
        predictions_lower[:, i] = inverse_transform_labels(
            predictions['lower'][:, i], data_loader.scaler_close
        ).flatten()
        
        predictions_upper[:, i] = inverse_transform_labels(
            predictions['upper'][:, i], data_loader.scaler_close
        ).flatten()
    
    print("\n计算预测指标...")
    all_metrics = {}
    for day in range(config['forecast_horizon']):
        metrics = calculate_metrics(
            y_test_actual[:, day].flatten(),
            predictions_actual[:, day].flatten(),
            smooth_zero=True
        )
        all_metrics[f'Day_{day+1}'] = metrics
    
    print("\n各预测日指标:")
    for day in range(config['forecast_horizon']):
        metrics = all_metrics[f'Day_{day+1}']
        print(f"\n  第 {day+1} 天:")
        print(f"    MSE: {metrics['MSE']:.6f}, RMSE: {metrics['RMSE']:.6f}")
        print(f"    MAE: {metrics['MAE']:.6f}, MAPE: {metrics['MAPE']:.4f}%")
        print(f"    R²: {metrics['R²']:.4f}")
    
    avg_metrics = {}
    for metric_key in ['MSE', 'RMSE', 'MAE', 'MAPE', 'R²']:
        values = [all_metrics[f'Day_{d+1}'][metric_key] for d in range(config['forecast_horizon'])]
        avg_metrics[metric_key] = np.mean([v for v in values if not np.isnan(v)])
    
    print("\n平均指标:")
    for key, val in avg_metrics.items():
        print(f"  {key}: {val:.6f}")
    
    print("\n第6步: 熔断行情模拟与评估...")
    print("-"*120)
    
    print("模拟熔断行情场景...")
    test_features = test_inputs['price_features']
    
    circuit_breaker_scenarios = simulate_circuit_breaker_data(
        test_features.reshape(len(test_features), -1),
        num_scenarios=config['num_circuit_breaker_scenarios'],
        volatility_factor=config['volatility_factor'],
        sequence_length=config['sequence_length'],
        forecast_horizon=config['forecast_horizon']
    )
    
    print(f"生成了 {len(circuit_breaker_scenarios)} 个熔断场景")
    
    scenario_results = []
    
    for scenario_idx, scenario in enumerate(circuit_breaker_scenarios):
        scenario_data = scenario['data'].reshape(
            len(scenario['data']),
            config['sequence_length'],
            num_features
        )
        
        scenario_inputs = test_inputs.copy()
        scenario_inputs['price_features'] = scenario_data[:len(test_inputs['price_features'])]
        
        scenario_preds = model.predict(scenario_inputs, verbose=0)
        
        actual_returns = np.diff(y_test_actual.flatten()) / y_test_actual.flatten()[:-1]
        predicted_vol = scenario_preds['std'].flatten()
        
        vol_error = calculate_volatility_error(
            predicted_vol,
            actual_returns,
            window=min(5, len(actual_returns))
        )
        
        stability = evaluate_stability(
            scenario_preds['mean'].flatten(),
            {
                'lower': scenario_preds['lower'].flatten(),
                'upper': scenario_preds['upper'].flatten(),
                'mean': scenario_preds['mean'].flatten()
            },
            y_test_actual.flatten()
        )
        
        scenario_results.append({
            'scenario_idx': scenario_idx,
            'crash_start': scenario['crash_start'],
            'crash_duration': scenario['crash_duration'],
            'volatility_error': vol_error,
            'stability': stability
        })
    
    avg_vol_mse = np.mean([r['volatility_error']['mse'] for r in scenario_results])
    avg_vol_mae = np.mean([r['volatility_error']['mae'] for r in scenario_results])
    avg_coverage_error = np.mean([r['stability']['coverage_error'] for r in scenario_results])
    avg_autocorr = np.mean([r['stability']['residual_autocorrelation_lag1'] for r in scenario_results])
    
    print("\n熔断行情平均表现:")
    print(f"  波动率预测 MSE: {avg_vol_mse:.6f}")
    print(f"  波动率预测 MAE: {avg_vol_mae:.6f}")
    print(f"  覆盖误差: {avg_coverage_error:.4f}")
    print(f"  残差自相关 (Lag 1): {avg_autocorr:.4f}")
    
    neural_ode_results = {
        'volatility_error': {'mse': avg_vol_mse, 'mae': avg_vol_mae},
        'stability': {
            'coverage_error': avg_coverage_error,
            'sharpness': np.mean([r['stability']['sharpness'] for r in scenario_results]),
            'residual_autocorrelation_lag1': avg_autocorr
        }
    }
    
    results_dict = {
        'Neural ODE-GCN': neural_ode_results
    }
    
    print("\n绘制熔断行情对比图...")
    plot_circuit_breaker_comparison(
        results_dict,
        save_path=os.path.join(config['output_dir'], 'circuit_breaker_comparison.png')
    )
    
    print("\n第7步: 总结...")
    print("="*120)
    
    print("\n神经ODE-GCN模型特性:")
    print("  1. ✓ 连续时间动态: 用神经微分方程替代离散LSTM")
    print("  2. ✓ 非均匀时间处理: 支持缺失交易日和不规则间隔")
    print("  3. ✓ 行业联动图卷积: 自动学习板块间因果关系")
    print("  4. ✓ 概率预测: 输出未来5日走势区间和概率密度")
    print("  5. ✓ 熔断行情评估: 波动率预测误差和稳定性分析")
    
    print(f"\n\n所有结果已保存至: {os.path.abspath(config['output_dir'])}")
    print("="*120)
    
    return {
        'model': model,
        'history': history,
        'predictions': predictions,
        'predictions_actual': predictions_actual,
        'predictions_lower': predictions_lower,
        'predictions_upper': predictions_upper,
        'y_test_actual': y_test_actual,
        'all_metrics': all_metrics,
        'avg_metrics': avg_metrics,
        'scenario_results': scenario_results,
        'neural_ode_results': neural_ode_results,
        'config': config
    }


def main():
    config = {
        'ticker': 'AAPL',
        'start_date': '2018-01-01',
        'end_date': '2024-01-01',
        'sequence_length': 60,
        'forecast_horizon': 5,
        'num_quantiles': 5,
        'num_industry_nodes': 5,
        'industry_feature_dim': 32,
        'use_neural_ode': True,
        'use_gcn': True,
        'use_irregular_time': True,
        'learning_rate': 0.001,
        'epochs': 50,
        'batch_size': 32,
        'output_dir': './results_neural_ode',
        'num_circuit_breaker_scenarios': 10,
        'volatility_factor': 5.0
    }
    
    results = run_neural_ode_experiment(config)
    
    return results


if __name__ == '__main__':
    main()
