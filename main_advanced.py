import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import os
from datetime import datetime

from data_loader import StockDataLoader
from models import (
    build_basic_lstm_model, 
    build_attention_lstm_with_weights_model,
    ModelFactory
)
from advanced_models import (
    build_dual_branch_gan_model,
    build_simple_predictor_model,
    AdversarialTrainer,
    TemporalPatternAttention,
    identify_market_regimes,
    evaluate_by_regime,
    calculate_sharpe_ratio,
    calculate_max_drawdown,
    calculate_sortino_ratio,
    calculate_calmar_ratio
)
from train_evaluate import (
    train_model, predict_model, calculate_metrics, 
    print_metrics, plot_training_history, plot_predictions,
    plot_attention_weights, compare_models_metrics,
    plot_r2_comparison,
    inverse_transform_predictions, inverse_transform_labels,
    compare_training_histories, compare_predictions,
    create_comprehensive_comparison,
    ModelComparisonManager, get_model_colors, generate_distinct_colors
)

import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


def plot_regime_comparison(regime_metrics_dict, save_path=None):
    models = list(regime_metrics_dict.keys())
    regimes = ['bull', 'bear', 'sideways']
    metrics_to_plot = ['sharpe', 'max_drawdown', 'sortino', 'calmar']
    
    colors = get_model_colors(models)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    metric_titles = {
        'sharpe': 'Sharpe Ratio (越高越好)',
        'max_drawdown': 'Max Drawdown (绝对值越小越好)',
        'sortino': 'Sortino Ratio (越高越好)',
        'calmar': 'Calmar Ratio (越高越好)'
    }
    
    for ax_idx, metric in enumerate(metrics_to_plot):
        ax = axes[ax_idx]
        
        x = np.arange(len(regimes))
        width = 0.8 / len(models)
        
        for model_idx, model_name in enumerate(models):
            values = []
            for regime in regimes:
                val = regime_metrics_dict[model_name][regime][metric]
                values.append(val if not np.isnan(val) else 0)
            
            bars = ax.bar(x + model_idx * width, values, width, 
                         label=model_name, color=colors[model_idx], alpha=0.7)
            
            for bar, val in zip(bars, values):
                height = bar.get_height()
                if not np.isnan(val):
                    va = 'bottom' if height >= 0 else 'top'
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{val:.3f}',
                           ha='center', va=va, fontsize=8, rotation=0)
        
        ax.set_title(metric_titles[metric], fontsize=12)
        ax.set_xlabel('Market Regime', fontsize=10)
        ax.set_ylabel(metric.capitalize(), fontsize=10)
        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels(['Bull Market', 'Bear Market', 'Sideways Market'])
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')
        
        if metric == 'max_drawdown':
            ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_temporal_weights(window_weights, window_sizes, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = generate_distinct_colors(len(window_sizes))
    
    ax1 = axes[0]
    bars = ax1.bar(range(len(window_sizes)), window_weights, color=colors, alpha=0.7)
    ax1.set_xlabel('Window Size')
    ax1.set_ylabel('Attention Weight')
    ax1.set_title('Temporal Pattern Attention Weights by Window Size')
    ax1.set_xticks(range(len(window_sizes)))
    ax1.set_xticklabels([f'{w} days' for w in window_sizes])
    ax1.grid(True, alpha=0.3, axis='y')
    
    for bar, weight in zip(bars, window_weights):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{weight:.4f}',
                ha='center', va='bottom', fontsize=10)
    
    ax2 = axes[1]
    ax2.pie(window_weights, labels=[f'{w}d' for w in window_sizes], 
            colors=colors, autopct='%1.1f%%', startangle=90)
    ax2.set_title('Distribution of Window Importance')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def run_advanced_experiment(config):
    print("="*120)
    print("高级LSTM股票预测系统 - 对抗训练 + 时间模式注意力")
    print("="*120)
    print(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    print("当前配置:")
    print(f"  - 股票代码: {config['ticker']}")
    print(f"  - 时间范围: {config['start_date']} 至 {config['end_date']}")
    print(f"  - 序列长度: {config['sequence_length']}")
    print(f"  - 使用对抗训练: {config['use_adversarial']}")
    print(f"  - 使用时间模式注意力: {config['use_temporal_attention']}")
    if config['use_temporal_attention']:
        print(f"  - 候选窗口大小: {config['window_sizes']}")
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
    
    print(f"训练集形状: X={X_train.shape}, y={y_train.shape}")
    print(f"验证集形状: X={X_val.shape}, y={y_val.shape}")
    print(f"测试集形状: X={X_test.shape}, y={y_test.shape}")
    print()
    
    print("第2步: 识别市场状态 (牛/熊/震荡市)...")
    print("-"*120)
    
    all_close_prices = data_loader.data['Close'].values
    regimes_info = identify_market_regimes(
        all_close_prices,
        window=20,
        bull_threshold=0.02,
        bear_threshold=-0.02
    )
    
    print(f"识别到的市场阶段:")
    print(f"  - 牛市阶段数: {len(regimes_info['bull_periods'])}")
    print(f"  - 熊市阶段数: {len(regimes_info['bear_periods'])}")
    print(f"  - 震荡市阶段数: {len(regimes_info['sideways_periods'])}")
    
    for i, period in enumerate(regimes_info['bull_periods'][:3]):
        print(f"    牛市阶段 {i+1}: 索引 {period['start']}-{period['end']}, 持续 {period['duration']} 天")
    
    for i, period in enumerate(regimes_info['bear_periods'][:3]):
        print(f"    熊市阶段 {i+1}: 索引 {period['start']}-{period['end']}, 持续 {period['duration']} 天")
    
    print()
    
    comparison_manager = ModelComparisonManager(baseline_model_name='Basic LSTM')
    
    print("第3步: 训练基础LSTM模型 (基准)...")
    print("-"*120)
    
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
    
    basic_preds_scaled = predict_model(
        basic_model, X_test, is_attention_model=False
    )
    
    y_test_actual = inverse_transform_labels(y_test, data_loader.scaler_close)
    basic_predictions = inverse_transform_predictions(basic_preds_scaled, data_loader.scaler_close)
    
    basic_metrics = calculate_metrics(
        y_test_actual.flatten(),
        basic_predictions.flatten(),
        smooth_zero=config['mape_smooth_zero']
    )
    print_metrics(basic_metrics, "基础LSTM模型")
    
    comparison_manager.add_model(
        'Basic LSTM',
        metrics=basic_metrics,
        history=basic_history,
        predictions=basic_predictions.flatten(),
        model_config={'use_temporal_attention': False, 'use_adversarial': False}
    )
    
    print("\n第4步: 训练带时间模式注意力的LSTM模型...")
    print("-"*120)
    
    temporal_model = build_simple_predictor_model(
        sequence_length=config['sequence_length'],
        num_features=X_train.shape[2],
        lstm_units=config['lstm_units'],
        use_temporal_attention=config['use_temporal_attention'],
        window_sizes=config['window_sizes'],
        learning_rate=config['learning_rate']
    )
    
    print("时间模式注意力LSTM模型结构:")
    temporal_model.summary()
    print()
    
    print("开始训练时间模式注意力LSTM模型...")
    temporal_history = train_model(
        temporal_model,
        X_train, y_train,
        X_val, y_val,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        model_path=os.path.join(config['output_dir'], 'temporal_lstm_best.h5')
    )
    
    temporal_preds_scaled, temporal_weights = predict_model(
        temporal_model, X_test, is_attention_model=True
    )
    
    temporal_predictions = inverse_transform_predictions(temporal_preds_scaled, data_loader.scaler_close)
    
    temporal_metrics = calculate_metrics(
        y_test_actual.flatten(),
        temporal_predictions.flatten(),
        smooth_zero=config['mape_smooth_zero']
    )
    print_metrics(temporal_metrics, "时间模式注意力LSTM模型")
    
    comparison_manager.add_model(
        'Temporal Attention LSTM',
        metrics=temporal_metrics,
        history=temporal_history,
        predictions=temporal_predictions.flatten(),
        model_config={'use_temporal_attention': True, 'use_adversarial': False}
    )
    
    if config['use_temporal_attention'] and temporal_weights is not None:
        print("\n可视化时间模式注意力权重...")
        
        avg_window_weights = np.mean(temporal_weights, axis=0) if len(temporal_weights.shape) > 1 else temporal_weights
        
        plot_temporal_weights(
            avg_window_weights,
            config['window_sizes'],
            save_path=os.path.join(config['output_dir'], 'temporal_attention_weights.png')
        )
        
        print(f"学习到的窗口权重:")
        for w, weight in zip(config['window_sizes'], avg_window_weights):
            print(f"  - {w}天窗口: {weight:.4f}")
        
        best_window_idx = np.argmax(avg_window_weights)
        print(f"\n模型自动选择的最优窗口大小: {config['window_sizes'][best_window_idx]} 天")
    
    print("\n第5步: 训练双分支对抗LSTM模型...")
    print("-"*120)
    
    gan_models = build_dual_branch_gan_model(
        sequence_length=config['sequence_length'],
        num_features=X_train.shape[2],
        lstm_units=config['lstm_units'],
        noise_hidden_units=64,
        disc_hidden_units=64,
        use_temporal_attention=config['use_temporal_attention'],
        window_sizes=config['window_sizes'],
        learning_rate_g=0.001,
        learning_rate_d=0.0005
    )
    
    print("对抗训练器初始化...")
    print(f"  - 真实样本权重: 1.0, 假样本权重: 1.0 (系数相等)")
    
    adv_trainer = AdversarialTrainer(
        gan_models,
        learning_rate_g=0.001,
        learning_rate_d=0.0005,
        lambda_adv=0.1,
        lambda_cyc=0.5,
        real_fake_weight_ratio=1.0
    )
    
    checkpoint_dir = os.path.join(config['output_dir'], 'adv_checkpoint')
    best_checkpoint_dir = os.path.join(config['output_dir'], 'adv_best_checkpoint')
    
    start_epoch = 0
    if config.get('resume_training', False) and os.path.exists(checkpoint_dir):
        print(f"\n发现检查点，尝试加载继续训练...")
        loaded_config = adv_trainer.load_checkpoint(checkpoint_dir)
        if loaded_config:
            start_epoch = loaded_config.get('epochs_completed', 0)
            print(f"将从 epoch {start_epoch + 1} 继续训练")
    
    print("开始对抗训练...")
    print("  注意: 对抗训练可能需要更多轮次才能收敛")
    print("  特性: 生成器和判别器权重 + 优化器状态都将被保存")
    
    best_val_loss = float('inf')
    patience_counter = 0
    max_patience = config.get('early_stopping_patience', 15)
    
    for epoch in range(start_epoch, config['epochs']):
        epoch_g_losses = []
        epoch_d_losses = []
        epoch_d_real_losses = []
        epoch_d_fake_losses = []
        epoch_pred_losses = []
        
        for i in range(0, len(X_train), config['batch_size']):
            batch_x = X_train[i:i+config['batch_size']]
            batch_y = y_train[i:i+config['batch_size']]
            
            if len(batch_x) < config['batch_size']:
                continue
            
            metrics = adv_trainer.train_step(batch_x, batch_y)
            epoch_g_losses.append(metrics['g_loss'].numpy())
            epoch_d_losses.append(metrics['d_loss'].numpy())
            epoch_d_real_losses.append(metrics.get('d_loss_real', metrics['d_loss']).numpy())
            epoch_d_fake_losses.append(metrics.get('d_loss_fake', metrics['d_loss']).numpy())
            epoch_pred_losses.append(metrics['pred_loss'].numpy())
        
        avg_g_loss = np.mean(epoch_g_losses)
        avg_d_loss = np.mean(epoch_d_losses)
        avg_d_real_loss = np.mean(epoch_d_real_losses)
        avg_d_fake_loss = np.mean(epoch_d_fake_losses)
        avg_pred_loss = np.mean(epoch_pred_losses)
        
        val_preds_scaled, _ = adv_trainer.predict(X_val)
        val_preds = inverse_transform_predictions(val_preds_scaled, data_loader.scaler_close)
        val_actual = inverse_transform_labels(y_val, data_loader.scaler_close)
        
        val_mse = np.mean((val_preds.flatten() - val_actual.flatten()) ** 2)
        
        if (epoch + 1) % 5 == 0 or epoch == start_epoch:
            print(f"Epoch {epoch+1}/{config['epochs']} - "
                  f"G_loss: {avg_g_loss:.4f}, "
                  f"D_loss: {avg_d_loss:.4f} (real: {avg_d_real_loss:.4f}, fake: {avg_d_fake_loss:.4f}), "
                  f"Pred_loss: {avg_pred_loss:.4f}, Val_MSE: {val_mse:.4f}")
        
        adv_trainer.epochs_completed = epoch + 1
        adv_trainer.save_checkpoint(
            checkpoint_dir,
            epoch=epoch + 1,
            val_loss=val_mse
        )
        
        if val_mse < best_val_loss:
            best_val_loss = val_mse
            patience_counter = 0
            
            adv_trainer.save_checkpoint(
                best_checkpoint_dir,
                epoch=epoch + 1,
                val_loss=val_mse
            )
            print(f"  [保存] 新的最佳模型已保存 (Val_MSE: {val_mse:.6f})")
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"\n早停触发! 在 epoch {epoch+1}")
                break
    
    print(f"\n加载最佳对抗模型检查点...")
    adv_trainer.load_checkpoint(best_checkpoint_dir)
    
    print("对抗模型预测...")
    adv_preds_scaled, generated_noise = adv_trainer.predict(X_test)
    adv_predictions = inverse_transform_predictions(adv_preds_scaled, data_loader.scaler_close)
    
    adv_metrics = calculate_metrics(
        y_test_actual.flatten(),
        adv_predictions.flatten(),
        smooth_zero=config['mape_smooth_zero']
    )
    print_metrics(adv_metrics, "双分支对抗LSTM模型")
    
    comparison_manager.add_model(
        'Adversarial LSTM',
        metrics=adv_metrics,
        predictions=adv_predictions.flatten(),
        model_config={'use_temporal_attention': config['use_temporal_attention'], 'use_adversarial': True}
    )
    
    print("\n分析生成的市场噪音特性...")
    noise_magnitude = np.mean(np.abs(generated_noise))
    noise_std = np.std(generated_noise)
    
    print(f"  - 平均噪音幅度: {noise_magnitude:.6f}")
    print(f"  - 噪音标准差: {noise_std:.6f}")
    
    print("\n第6步: 按市场状态评估各模型表现...")
    print("-"*120)
    
    test_start_idx = len(all_close_prices) - len(y_test_actual)
    test_close_prices = all_close_prices[test_start_idx:]
    
    test_regimes_info = identify_market_regimes(
        test_close_prices,
        window=10,
        bull_threshold=0.01,
        bear_threshold=-0.01
    )
    
    print(f"测试集市场状态分布:")
    print(f"  - 牛市样本数: {np.sum(test_regimes_info['regimes'] == 'bull')}")
    print(f"  - 熊市样本数: {np.sum(test_regimes_info['regimes'] == 'bear')}")
    print(f"  - 震荡市样本数: {np.sum(test_regimes_info['regimes'] == 'sideways')}")
    print()
    
    regime_metrics_dict = {}
    
    print("基础LSTM模型 - 分市场状态评估:")
    basic_regime_metrics = evaluate_by_regime(
        basic_predictions.flatten(),
        y_test_actual.flatten(),
        test_regimes_info
    )
    regime_metrics_dict['Basic LSTM'] = basic_regime_metrics
    
    for regime in ['bull', 'bear', 'sideways']:
        metrics = basic_regime_metrics[regime]
        if metrics['count'] > 0:
            print(f"  {regime.upper()} 市场 (n={metrics['count']}):")
            print(f"    Sharpe: {metrics['sharpe']:.3f}, MaxDD: {metrics['max_drawdown']:.3f}")
            print(f"    Sortino: {metrics['sortino']:.3f}, Calmar: {metrics['calmar']:.3f}")
    
    print("\n时间模式注意力LSTM模型 - 分市场状态评估:")
    temporal_regime_metrics = evaluate_by_regime(
        temporal_predictions.flatten(),
        y_test_actual.flatten(),
        test_regimes_info
    )
    regime_metrics_dict['Temporal Attention LSTM'] = temporal_regime_metrics
    
    for regime in ['bull', 'bear', 'sideways']:
        metrics = temporal_regime_metrics[regime]
        if metrics['count'] > 0:
            print(f"  {regime.upper()} 市场 (n={metrics['count']}):")
            print(f"    Sharpe: {metrics['sharpe']:.3f}, MaxDD: {metrics['max_drawdown']:.3f}")
            print(f"    Sortino: {metrics['sortino']:.3f}, Calmar: {metrics['calmar']:.3f}")
    
    print("\n对抗LSTM模型 - 分市场状态评估:")
    adv_regime_metrics = evaluate_by_regime(
        adv_predictions.flatten(),
        y_test_actual.flatten(),
        test_regimes_info
    )
    regime_metrics_dict['Adversarial LSTM'] = adv_regime_metrics
    
    for regime in ['bull', 'bear', 'sideways']:
        metrics = adv_regime_metrics[regime]
        if metrics['count'] > 0:
            print(f"  {regime.upper()} 市场 (n={metrics['count']}):")
            print(f"    Sharpe: {metrics['sharpe']:.3f}, MaxDD: {metrics['max_drawdown']:.3f}")
            print(f"    Sortino: {metrics['sortino']:.3f}, Calmar: {metrics['calmar']:.3f}")
    
    print("\n第7步: 生成综合对比报告和可视化...")
    print("-"*120)
    
    print("\n生成市场状态对比图...")
    plot_regime_comparison(
        regime_metrics_dict,
        save_path=os.path.join(config['output_dir'], 'regime_comparison.png')
    )
    
    histories_dict = {
        'Basic LSTM': basic_history,
        'Temporal Attention LSTM': temporal_history
    }
    
    print("\n生成训练历史对比图...")
    compare_training_histories(
        histories_dict,
        save_path=os.path.join(config['output_dir'], 'training_history_comparison.png')
    )
    
    predictions_dict = {
        'Basic LSTM': basic_predictions.flatten(),
        'Temporal Attention LSTM': temporal_predictions.flatten(),
        'Adversarial LSTM': adv_predictions.flatten()
    }
    
    print("\n生成预测结果对比图...")
    compare_predictions(
        y_test_actual.flatten(),
        predictions_dict,
        save_path=os.path.join(config['output_dir'], 'all_predictions_comparison.png')
    )
    
    print("\n生成综合对比报告...")
    comprehensive_df = comparison_manager.generate_all_reports(
        y_true=y_test_actual.flatten(),
        output_dir=config['output_dir']
    )
    
    regime_comparison_data = []
    for model_name, regime_metrics in regime_metrics_dict.items():
        for regime in ['bull', 'bear', 'sideways']:
            metrics = regime_metrics[regime]
            regime_comparison_data.append({
                'Model': model_name,
                'Regime': regime,
                'Sample_Count': metrics['count'],
                'Sharpe': metrics['sharpe'],
                'Max_Drawdown': metrics['max_drawdown'],
                'Sortino': metrics['sortino'],
                'Calmar': metrics['calmar'],
                'MSE': metrics['mse'],
                'MAE': metrics['mae']
            })
    
    regime_comparison_df = pd.DataFrame(regime_comparison_data)
    regime_comparison_df.to_csv(
        os.path.join(config['output_dir'], 'regime_comparison.csv'),
        index=False,
        float_format='%.4f'
    )
    
    print("\n第8步: 总结分析...")
    print("="*120)
    
    metrics_dict = {
        'Basic LSTM': basic_metrics,
        'Temporal Attention LSTM': temporal_metrics,
        'Adversarial LSTM': adv_metrics
    }
    
    print("\n各模型总体表现对比:")
    for model_name, metrics in metrics_dict.items():
        print(f"\n  {model_name}:")
        print(f"    MSE: {metrics['MSE']:.4f}, RMSE: {metrics['RMSE']:.4f}")
        print(f"    MAE: {metrics['MAE']:.4f}, MAPE: {metrics['MAPE']:.4f}%")
        print(f"    R²: {metrics['R2']:.4f}")
    
    print("\n对抗训练效果分析:")
    adv_vs_basic_mse = ((basic_metrics['MSE'] - adv_metrics['MSE']) / basic_metrics['MSE']) * 100
    adv_vs_temporal_mse = ((temporal_metrics['MSE'] - adv_metrics['MSE']) / temporal_metrics['MSE']) * 100
    
    print(f"  对抗模型 vs 基础模型 MSE 变化: {adv_vs_basic_mse:+.2f}%")
    print(f"  对抗模型 vs 时间注意力模型 MSE 变化: {adv_vs_temporal_mse:+.2f}%")
    
    if adv_vs_basic_mse > 0 or adv_vs_temporal_mse > 0:
        print("  ✓ 对抗训练在一定程度上提升了模型的鲁棒性")
    else:
        print("  ✗ 对抗训练未带来显著提升，可能需要调整超参数或增加训练轮数")
    
    print("\n时间模式注意力效果分析:")
    temporal_vs_basic_mse = ((basic_metrics['MSE'] - temporal_metrics['MSE']) / basic_metrics['MSE']) * 100
    
    print(f"  时间注意力模型 vs 基础模型 MSE 变化: {temporal_vs_basic_mse:+.2f}%")
    
    if config['use_temporal_attention'] and temporal_weights is not None:
        avg_weights = np.mean(temporal_weights, axis=0)
        best_window = config['window_sizes'][np.argmax(avg_weights)]
        print(f"  模型自动选择的最优窗口: {best_window} 天")
        print(f"  这表明模型认为{best_window}天的历史信息对预测最有价值")
    
    print("\n牛熊市表现差异分析:")
    
    for model_name in ['Basic LSTM', 'Temporal Attention LSTM', 'Adversarial LSTM']:
        metrics = regime_metrics_dict[model_name]
        
        bull_sharpe = metrics['bull']['sharpe']
        bear_sharpe = metrics['bear']['sharpe']
        
        if not np.isnan(bull_sharpe) and not np.isnan(bear_sharpe):
            sharpe_diff = bull_sharpe - bear_sharpe
            print(f"\n  {model_name}:")
            print(f"    牛市Sharpe: {bull_sharpe:.3f}, 熊市Sharpe: {bear_sharpe:.3f}")
            print(f"    牛熊差异: {sharpe_diff:+.3f}")
            
            bull_maxdd = metrics['bull']['max_drawdown']
            bear_maxdd = metrics['bear']['max_drawdown']
            
            if not np.isnan(bull_maxdd) and not np.isnan(bear_maxdd):
                print(f"    牛市MaxDD: {bull_maxdd:.3f}, 熊市MaxDD: {bear_maxdd:.3f}")
    
    print("\n本次实验的关键特性:")
    print("  1. ✓ 双分支对抗结构: 价格预测分支 + 市场噪音生成分支")
    print("  2. ✓ 时间模式注意力: 自动学习最优历史窗口长度")
    print("  3. ✓ 市场状态识别: 自动划分牛/熊/震荡市")
    print("  4. ✓ 高级风控指标: Sharpe, Sortino, Calmar比率, 最大回撤")
    print("  5. ✓ 分阶段评估: 对比不同市场状态下的模型表现")
    print("  6. ✓ 判别器损失均衡: 真假样本系数相等 (真实:1.0, 假样本:1.0)")
    print("  7. ✓ 完整检查点保存: 生成器+判别器权重 + 优化器状态")
    print("  8. ✓ 断点续训支持: 可从上次中断处继续训练")
    print("  9. ✓ 多输出模型兼容: 支持字典格式的模型输出")
    
    print(f"\n所有结果已保存至: {os.path.abspath(config['output_dir'])}")
    print(f"检查点目录: {os.path.join(config['output_dir'], 'adv_checkpoint')}")
    print(f"最佳检查点: {os.path.join(config['output_dir'], 'adv_best_checkpoint')}")
    print("="*120)
    
    return {
        'basic_model': basic_model,
        'temporal_model': temporal_model,
        'adv_trainer': adv_trainer,
        'gan_models': gan_models,
        'basic_metrics': basic_metrics,
        'temporal_metrics': temporal_metrics,
        'adv_metrics': adv_metrics,
        'regime_metrics_dict': regime_metrics_dict,
        'y_test_actual': y_test_actual,
        'basic_predictions': basic_predictions,
        'temporal_predictions': temporal_predictions,
        'adv_predictions': adv_predictions,
        'temporal_weights': temporal_weights,
        'generated_noise': generated_noise,
        'regimes_info': regimes_info,
        'test_regimes_info': test_regimes_info,
        'config': config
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
        'epochs': 50,
        'batch_size': 32,
        'output_dir': './results_advanced',
        'use_adversarial': True,
        'use_temporal_attention': True,
        'window_sizes': [5, 10, 20, 30, 60],
        'mape_smooth_zero': True,
        'lambda_adv': 0.1,
        'lambda_cyc': 0.5,
        'real_fake_weight_ratio': 1.0,
        'resume_training': False,
        'early_stopping_patience': 15
    }
    
    results = run_advanced_experiment(config)
    
    return results


if __name__ == '__main__':
    main()
