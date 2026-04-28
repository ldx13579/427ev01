import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import seaborn as sns
from models import get_callbacks
import warnings
warnings.filterwarnings('ignore')


def generate_distinct_colors(n, saturation=0.85, lightness=0.55):
    hues = np.linspace(0, 1, n, endpoint=False)
    colors = []
    for h in hues:
        if h < 1/6:
            r = 1.0
            g = h * 6
            b = 0.0
        elif h < 2/6:
            r = 1.0 - (h - 1/6) * 6
            g = 1.0
            b = 0.0
        elif h < 3/6:
            r = 0.0
            g = 1.0
            b = (h - 2/6) * 6
        elif h < 4/6:
            r = 0.0
            g = 1.0 - (h - 3/6) * 6
            b = 1.0
        elif h < 5/6:
            r = (h - 4/6) * 6
            g = 0.0
            b = 1.0
        else:
            r = 1.0
            g = 0.0
            b = 1.0 - (h - 5/6) * 6
        
        r = r * saturation + (1 - saturation) * lightness
        g = g * saturation + (1 - saturation) * lightness
        b = b * saturation + (1 - saturation) * lightness
        
        colors.append(f'#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}')
    
    return colors


MODEL_COLORS = {
    'Basic LSTM': '#3498db',
    'Attention LSTM': '#e74c3c',
    'Multi-Head Attention': '#2ecc71',
    'Stacked LSTM': '#9b59b6',
    'Bidirectional LSTM': '#f39c12',
    'GRU': '#1abc9c',
    'Transformer': '#e91e63',
    'Ensemble': '#00bcd4',
}


def get_model_colors(model_names):
    colors = []
    for name in model_names:
        if name in MODEL_COLORS:
            colors.append(MODEL_COLORS[name])
        else:
            remaining = [c for c in MODEL_COLORS.values() if c not in colors]
            if remaining:
                colors.append(remaining[0])
            else:
                extra_colors = generate_distinct_colors(len(model_names) - len(colors) + 5)
                colors.extend(extra_colors)
                break
    
    if len(colors) < len(model_names):
        extra_needed = len(model_names) - len(colors)
        extra_colors = generate_distinct_colors(extra_needed + 10)
        for ec in extra_colors:
            if ec not in colors and len(colors) < len(model_names):
                colors.append(ec)
    
    return colors[:len(model_names)]


def calculate_metrics(y_true, y_pred, eps=1e-8, smooth_zero=True):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    if smooth_zero:
        y_true_safe = np.where(np.abs(y_true) < eps, eps, y_true)
        abs_errors = np.abs((y_true - y_pred) / y_true_safe)
        mape = np.mean(abs_errors) * 100
    else:
        valid_mask = np.abs(y_true) >= eps
        if np.sum(valid_mask) == 0:
            mape = np.nan
        else:
            valid_true = y_true[valid_mask]
            valid_pred = y_pred[valid_mask]
            abs_errors = np.abs((valid_true - valid_pred) / valid_true)
            mape = np.mean(abs_errors) * 100
    
    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R2': r2,
        'valid_samples': int(np.sum(np.abs(y_true) >= eps) if not smooth_zero else len(y_true)),
        'total_samples': len(y_true)
    }
    
    return metrics


def print_metrics(metrics, model_name="Model"):
    print(f"\n{'='*60}")
    print(f"{model_name} 评估指标:")
    print(f"{'='*60}")
    print(f"MSE (均方误差):       {metrics['MSE']:.4f}")
    print(f"RMSE (均方根误差):    {metrics['RMSE']:.4f}")
    print(f"MAE (平均绝对误差):   {metrics['MAE']:.4f}")
    if np.isnan(metrics['MAPE']):
        print(f"MAPE (平均绝对百分比误差): 无法计算 (所有样本实际值为0)")
    else:
        print(f"MAPE (平均绝对百分比误差): {metrics['MAPE']:.4f}%")
    print(f"R² (决定系数):        {metrics['R2']:.4f}")
    if 'valid_samples' in metrics and metrics['valid_samples'] != metrics.get('total_samples', 0):
        print(f"有效样本数:           {metrics['valid_samples']}/{metrics['total_samples']}")
    print(f"{'='*60}\n")


def train_model(model, X_train, y_train, X_val, y_val, 
                epochs=100, batch_size=32, model_path='best_model.h5'):
    callbacks = get_callbacks(model_path=model_path)
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    return history


def predict_model(model, X_test, is_attention_model=False):
    predictions = model.predict(X_test)
    
    if is_attention_model:
        if isinstance(predictions, dict):
            pred_key = None
            weight_key = None
            
            for key in predictions.keys():
                if 'prediction' in key.lower() or 'price' in key.lower():
                    pred_key = key
                elif 'attention' in key.lower() or 'weight' in key.lower():
                    weight_key = key
            
            if pred_key is None:
                pred_key = list(predictions.keys())[0]
            if weight_key is None and len(predictions.keys()) > 1:
                weight_key = list(predictions.keys())[1]
            
            pred_output = predictions[pred_key]
            weight_output = predictions[weight_key] if weight_key is not None else None
            
            return pred_output, weight_output
        
        elif isinstance(predictions, (list, tuple)) and len(predictions) >= 2:
            return predictions[0], predictions[1]
        else:
            return predictions, None
    else:
        if isinstance(predictions, dict):
            for key in predictions.keys():
                if 'prediction' in key.lower() or 'price' in key.lower():
                    return predictions[key]
            return predictions[list(predictions.keys())[0]]
        
        elif isinstance(predictions, (list, tuple)):
            return predictions[0]
        
        return predictions


def inverse_transform_predictions(predictions, scaler):
    predictions = np.asarray(predictions)
    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)
    return scaler.inverse_transform(predictions)


def inverse_transform_labels(y_scaled, scaler):
    y_scaled = np.asarray(y_scaled)
    if y_scaled.ndim == 1:
        y_scaled = y_scaled.reshape(-1, 1)
    return scaler.inverse_transform(y_scaled)


def plot_training_history(history, model_name="Model", save_path=None, ax=None):
    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    else:
        axes = ax
    
    colors = get_model_colors([model_name])
    color = colors[0]
    
    axes[0].plot(history.history['loss'], label=f'{model_name} Train', color=color, linewidth=1.5)
    axes[0].plot(history.history['val_loss'], label=f'{model_name} Val', color=color, 
                 linestyle='--', linewidth=1.5, alpha=0.7)
    axes[0].set_title('Model Loss (MSE)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history.history['mae'], label=f'{model_name} Train', color=color, linewidth=1.5)
    axes[1].plot(history.history['val_mae'], label=f'{model_name} Val', color=color,
                 linestyle='--', linewidth=1.5, alpha=0.7)
    axes[1].set_title('Model MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    if ax is None:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def compare_training_histories(histories_dict, save_path=None):
    models = list(histories_dict.keys())
    colors = get_model_colors(models)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    for idx, model_name in enumerate(models):
        history = histories_dict[model_name]
        color = colors[idx]
        
        axes[0].plot(history.history['loss'], label=f'{model_name} (Train)', 
                     color=color, linewidth=1.5, alpha=0.8)
        axes[0].plot(history.history['val_loss'], label=f'{model_name} (Val)', 
                     color=color, linestyle='--', linewidth=1.2, alpha=0.5)
    
    axes[0].set_title('Training Loss Comparison (MSE)', fontsize=12)
    axes[0].set_xlabel('Epoch', fontsize=10)
    axes[0].set_ylabel('Loss', fontsize=10)
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(True, alpha=0.3)
    
    for idx, model_name in enumerate(models):
        history = histories_dict[model_name]
        color = colors[idx]
        
        axes[1].plot(history.history['mae'], label=f'{model_name} (Train)', 
                     color=color, linewidth=1.5, alpha=0.8)
        axes[1].plot(history.history['val_mae'], label=f'{model_name} (Val)', 
                     color=color, linestyle='--', linewidth=1.2, alpha=0.5)
    
    axes[1].set_title('Training MAE Comparison', fontsize=12)
    axes[1].set_xlabel('Epoch', fontsize=10)
    axes[1].set_ylabel('MAE', fontsize=10)
    axes[1].legend(fontsize=8, ncol=2)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_predictions(y_true, y_pred, model_name="Model", save_path=None, ax=None, 
                     show_legend=True):
    if ax is None:
        plt.figure(figsize=(14, 7))
        ax = plt.gca()
    
    colors = get_model_colors([model_name])
    actual_color = '#2c3e50'
    pred_color = colors[0]
    
    ax.plot(y_true, label='Actual Price' if show_legend else '', 
            color=actual_color, linewidth=2, alpha=0.8)
    ax.plot(y_pred, label=f'{model_name} Prediction' if show_legend else '', 
            color=pred_color, linewidth=1.5, alpha=0.9, linestyle='-')
    
    ax.set_title(f'{model_name} - Stock Price Prediction', fontsize=14)
    ax.set_xlabel('Time Step', fontsize=12)
    ax.set_ylabel('Stock Price', fontsize=12)
    if show_legend:
        ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    if ax is None:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


def compare_predictions(y_true, predictions_dict, save_path=None):
    models = list(predictions_dict.keys())
    colors = get_model_colors(models)
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 12), 
                             gridspec_kw={'height_ratios': [2, 1]})
    
    ax_main = axes[0]
    ax_main.plot(y_true, label='Actual Price', color='#2c3e50', linewidth=2.5, alpha=0.9)
    
    for idx, model_name in enumerate(models):
        y_pred = predictions_dict[model_name]
        ax_main.plot(y_pred, label=f'{model_name}', color=colors[idx], 
                     linewidth=1.2, alpha=0.7, linestyle='-')
    
    ax_main.set_title('All Models Prediction Comparison', fontsize=14)
    ax_main.set_xlabel('Time Step', fontsize=12)
    ax_main.set_ylabel('Stock Price', fontsize=12)
    ax_main.legend(fontsize=10, ncol=3)
    ax_main.grid(True, alpha=0.3)
    
    ax_error = axes[1]
    x = np.arange(len(y_true))
    bar_width = 0.8 / len(models)
    
    for idx, model_name in enumerate(models):
        y_pred = predictions_dict[model_name]
        abs_error = np.abs(y_true.flatten() - y_pred.flatten())
        ax_error.bar(x + idx * bar_width, abs_error, width=bar_width, 
                     label=model_name, color=colors[idx], alpha=0.6)
    
    ax_error.set_title('Absolute Prediction Error per Sample', fontsize=14)
    ax_error.set_xlabel('Time Step', fontsize=12)
    ax_error.set_ylabel('Absolute Error', fontsize=12)
    ax_error.legend(fontsize=10, ncol=3)
    ax_error.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_attention_weights(attention_weights, sequence_length, sample_idx=0, 
                           model_name="Attention Model", save_path=None,
                           plot_type='bar', num_heads=None):
    weights = np.asarray(attention_weights)
    
    is_multi_head = len(weights.shape) == 4
    
    if is_multi_head:
        if num_heads is None:
            num_heads = weights.shape[2]
        weights_sample = weights[sample_idx, :, :num_heads, 0] if len(weights.shape) == 4 else weights[sample_idx, :, :num_heads]
    else:
        if len(weights.shape) == 3:
            weights_sample = weights[sample_idx, :, 0]
        else:
            weights_sample = weights[sample_idx, :]
        num_heads = 1
    
    colors = get_model_colors([model_name])
    base_color = colors[0]
    
    if is_multi_head and num_heads > 1:
        head_colors = generate_distinct_colors(num_heads, saturation=0.75, lightness=0.6)
        
        fig, axes = plt.subplots(2, 1, figsize=(14, 10), 
                                 gridspec_kw={'height_ratios': [1, 1]})
        
        ax_heatmap = axes[0]
        if plot_type == 'bar':
            x = np.arange(sequence_length)
            bar_width = 0.8 / num_heads
            
            for h in range(num_heads):
                ax_heatmap.bar(x + h * bar_width, weights_sample[:, h], 
                              width=bar_width, color=head_colors[h], 
                              alpha=0.7, label=f'Head {h+1}')
            
            ax_heatmap.set_xlabel('Time Step')
            ax_heatmap.set_ylabel('Attention Weight')
            ax_heatmap.set_title(f'{model_name} - Multi-Head Attention Weights (Sample {sample_idx})', fontsize=12)
            ax_heatmap.legend(loc='upper right', ncol=min(num_heads, 4), fontsize=8)
            ax_heatmap.set_xticks(np.arange(0, sequence_length, 5))
        else:
            im = ax_heatmap.imshow(weights_sample.T, aspect='auto', cmap='viridis', 
                                   interpolation='nearest')
            ax_heatmap.set_xlabel('Time Step')
            ax_heatmap.set_ylabel('Attention Head')
            ax_heatmap.set_title(f'{model_name} - Multi-Head Attention Heatmap (Sample {sample_idx})', fontsize=12)
            ax_heatmap.set_yticks(np.arange(num_heads))
            ax_heatmap.set_yticklabels([f'Head {h+1}' for h in range(num_heads)])
            plt.colorbar(im, ax=ax_heatmap, label='Attention Weight')
        
        ax_line = axes[1]
        for h in range(num_heads):
            ax_line.plot(np.arange(sequence_length), weights_sample[:, h], 
                        color=head_colors[h], linewidth=1.5, alpha=0.8, 
                        label=f'Head {h+1}')
        
        avg_weights = np.mean(weights_sample, axis=1)
        ax_line.plot(np.arange(sequence_length), avg_weights, 
                    color=base_color, linewidth=3, alpha=0.9, linestyle='--',
                    label='Average')
        
        ax_line.axvline(x=sequence_length-1, color='red', linestyle='--', 
                        alpha=0.5, label='Prediction Day')
        ax_line.set_xlabel('Time Step (from past to present)')
        ax_line.set_ylabel('Attention Weight')
        ax_line.set_title(f'{model_name} - Attention Weights Over Time (Sample {sample_idx})', fontsize=12)
        ax_line.legend(loc='upper left', ncol=min(num_heads+2, 5), fontsize=8)
        ax_line.grid(True, alpha=0.3)
        ax_line.set_xticks(np.arange(0, sequence_length, 5))
        
        plt.tight_layout()
        
    else:
        if len(weights_sample.shape) > 1:
            weights_sample = weights_sample[:, 0] if weights_sample.shape[1] == 1 else np.mean(weights_sample, axis=1)
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        if plot_type == 'bar':
            x = np.arange(sequence_length)
            bars = ax.bar(x, weights_sample, color=base_color, alpha=0.7, width=0.8)
            
            for i, bar in enumerate(bars):
                height = bar.get_height()
                if i == sequence_length - 1:
                    bar.set_color('#e74c3c')
        else:
            ax.plot(np.arange(sequence_length), weights_sample, color=base_color, 
                   linewidth=2, alpha=0.8)
            ax.fill_between(np.arange(sequence_length), 0, weights_sample, 
                           color=base_color, alpha=0.3)
        
        ax.axvline(x=sequence_length-1, color='red', linestyle='--', 
                   alpha=0.5, label='Prediction Day (Most Recent)')
        ax.set_title(f'{model_name} - Attention Weights Visualization (Sample {sample_idx})', fontsize=14)
        ax.set_xlabel('Time Step (from past to present: 0 = furthest past)', fontsize=12)
        ax.set_ylabel('Attention Weight', fontsize=12)
        ax.set_xticks(np.arange(0, sequence_length, 5))
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def compare_models_metrics(metrics_dict, save_path=None):
    models = list(metrics_dict.keys())
    colors = get_model_colors(models)
    metrics = ['MSE', 'RMSE', 'MAE', 'MAPE']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        values = []
        valid_models = []
        for model in models:
            val = metrics_dict[model][metric]
            if not np.isnan(val):
                values.append(val)
                valid_models.append(model)
        
        bars = axes[idx].bar(valid_models, values, 
                             color=colors[:len(valid_models)], alpha=0.7)
        axes[idx].set_title(f'{metric} Comparison', fontsize=12)
        axes[idx].set_ylabel(metric, fontsize=10)
        axes[idx].grid(True, alpha=0.3, axis='y')
        axes[idx].tick_params(axis='x', rotation=45, labelsize=8)
        
        for bar, val in zip(bars, values):
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                          f'{val:.4f}',
                          ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_r2_comparison(metrics_dict, save_path=None):
    models = list(metrics_dict.keys())
    colors = get_model_colors(models)
    
    r2_values = []
    valid_models = []
    valid_colors = []
    
    for idx, model in enumerate(models):
        val = metrics_dict[model]['R2']
        if not np.isnan(val):
            r2_values.append(val)
            valid_models.append(model)
            valid_colors.append(colors[idx])
    
    if not valid_models:
        print("警告: 没有有效的R²分数可用于绘制")
        return
    
    plt.figure(figsize=(12, 7))
    
    x_pos = np.arange(len(valid_models))
    bars = plt.bar(x_pos, r2_values, color=valid_colors, alpha=0.7, width=0.6)
    
    plt.title('R² Score Comparison', fontsize=14)
    plt.ylabel('R² Score', fontsize=12)
    plt.xticks(x_pos, valid_models, rotation=45, fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.axhline(y=0, color='gray', linestyle='-', alpha=0.5)
    plt.axhline(y=1.0, color='green', linestyle=':', alpha=0.5, label='Perfect Fit')
    
    for bar, val in zip(bars, r2_values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., 
                height + (0.01 if height >= 0 else -0.03),
                f'{val:.4f}',
                ha='center', 
                va='bottom' if val >= 0 else 'top', 
                fontsize=11,
                fontweight='bold')
    
    plt.legend()
    plt.ylim(min(-0.1, min(r2_values) - 0.1), max(1.1, max(r2_values) + 0.1))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_comparison_report(basic_metrics, attention_metrics, save_path=None):
    comparison = {
        'Metric': ['MSE', 'RMSE', 'MAE', 'MAPE', 'R2'],
        'Basic LSTM': [
            basic_metrics['MSE'],
            basic_metrics['RMSE'],
            basic_metrics['MAE'],
            basic_metrics['MAPE'],
            basic_metrics['R2']
        ],
        'Attention LSTM': [
            attention_metrics['MSE'],
            attention_metrics['RMSE'],
            attention_metrics['MAE'],
            attention_metrics['MAPE'],
            attention_metrics['R2']
        ],
    }
    
    improvement = []
    for metric_idx, metric_name in enumerate(['MSE', 'RMSE', 'MAE', 'MAPE', 'R2']):
        basic_val = comparison['Basic LSTM'][metric_idx]
        attn_val = comparison['Attention LSTM'][metric_idx]
        
        if metric_name == 'R2':
            if not np.isnan(basic_val) and not np.isnan(attn_val):
                if abs(basic_val) > 1e-10:
                    imp = ((attn_val - basic_val) / abs(basic_val)) * 100
                else:
                    imp = (attn_val - basic_val) * 100 if attn_val != basic_val else 0
            else:
                imp = np.nan
        else:
            if not np.isnan(basic_val) and not np.isnan(attn_val) and abs(basic_val) > 1e-10:
                imp = ((basic_val - attn_val) / basic_val) * 100
            else:
                imp = np.nan
        improvement.append(imp)
    
    comparison['Improvement (%)'] = improvement
    
    df = pd.DataFrame(comparison)
    
    pd.set_option('display.float_format', '{:.4f}'.format)
    
    print("\n" + "="*80)
    print("模型性能对比报告")
    print("="*80)
    
    display_df = df.copy()
    for col in display_df.columns:
        if col != 'Metric':
            display_df[col] = display_df[col].apply(
                lambda x: 'NaN' if np.isnan(x) else f'{x:.4f}'
            )
    
    print(display_df.to_string(index=False))
    print("="*80 + "\n")
    
    if save_path:
        df.to_csv(save_path, index=False, float_format='%.4f', na_rep='NaN')
        print(f"对比报告已保存至: {save_path}")
    
    return df


def create_multi_model_report(metrics_dict, save_path=None):
    models = list(metrics_dict.keys())
    metrics_list = ['MSE', 'RMSE', 'MAE', 'MAPE', 'R2']
    
    data = {'Metric': metrics_list}
    for model in models:
        data[model] = [metrics_dict[model][m] for m in metrics_list]
    
    df = pd.DataFrame(data)
    
    ranks = {}
    for metric in metrics_list:
        if metric == 'R2':
            ranks[metric] = df[metric].rank(ascending=False)
        else:
            ranks[metric] = df[metric].rank(ascending=True)
    
    avg_rank = pd.DataFrame(ranks).mean(axis=1)
    df['Average Rank'] = avg_rank.values
    
    print("\n" + "="*100)
    print("多模型综合对比报告")
    print("="*100)
    
    display_df = df.copy()
    for col in display_df.columns:
        if col != 'Metric':
            display_df[col] = display_df[col].apply(
                lambda x: 'NaN' if np.isnan(x) else f'{x:.4f}'
            )
    
    print(display_df.to_string(index=False))
    print("="*100 + "\n")
    
    print("模型综合排名 (平均排名越低越好):")
    rank_summary = pd.DataFrame({
        'Model': models,
        'Average Rank': [avg_rank[models.index(m)] for m in models]
    }).sort_values('Average Rank')
    
    for idx, row in enumerate(rank_summary.itertuples()):
        print(f"  {idx+1}. {row.Model}: 平均排名 = {row._2:.2f}")
    
    if save_path:
        df.to_csv(save_path, index=False, float_format='%.4f', na_rep='NaN')
        print(f"\n多模型报告已保存至: {save_path}")
    
    return df


def create_comprehensive_comparison(metrics_dict, baseline_model=None, save_path=None):
    models = list(metrics_dict.keys())
    metrics_list = ['MSE', 'RMSE', 'MAE', 'MAPE', 'R2']
    
    if baseline_model is None:
        baseline_model = models[0]
        print(f"警告: 未指定基准模型，默认使用第一个模型 '{baseline_model}' 作为基准")
    elif baseline_model not in models:
        raise ValueError(f"基准模型 '{baseline_model}' 不在模型列表中。可用模型: {models}")
    
    data = {'Metric': metrics_list}
    
    for model in models:
        data[model] = [metrics_dict[model][m] for m in metrics_list]
    
    for model in models:
        if model != baseline_model:
            improvement_col = f'{model} vs {baseline_model} (%)'
            improvements = []
            
            for metric_idx, metric_name in enumerate(metrics_list):
                baseline_val = metrics_dict[baseline_model][metric_name]
                model_val = metrics_dict[model][metric_name]
                
                if np.isnan(baseline_val) or np.isnan(model_val):
                    improvements.append(np.nan)
                    continue
                
                if abs(baseline_val) < 1e-10:
                    if baseline_val == model_val:
                        improvements.append(0.0)
                    else:
                        improvements.append(np.nan)
                    continue
                
                if metric_name == 'R2':
                    improvement = ((model_val - baseline_val) / abs(baseline_val)) * 100
                else:
                    improvement = ((baseline_val - model_val) / baseline_val) * 100
                
                improvements.append(improvement)
            
            data[improvement_col] = improvements
    
    df = pd.DataFrame(data)
    
    ranks = {}
    for metric in metrics_list:
        valid_mask = ~df[metric].isna()
        if metric == 'R2':
            rank_vals = df[metric].copy()
            rank_vals[~valid_mask] = -np.inf
            ranks[metric] = rank_vals.rank(ascending=False)
        else:
            rank_vals = df[metric].copy()
            rank_vals[~valid_mask] = np.inf
            ranks[metric] = rank_vals.rank(ascending=True)
    
    rank_df = pd.DataFrame(ranks)
    avg_rank = rank_df.mean(axis=1)
    df['Average Rank'] = avg_rank.values
    
    print("\n" + "="*120)
    print("综合模型对比报告")
    print("="*120)
    print(f"基准模型: {baseline_model}")
    print(f"对比模型: {[m for m in models if m != baseline_model]}")
    print("-"*120)
    
    display_df = df.copy()
    for col in display_df.columns:
        if col != 'Metric':
            display_df[col] = display_df[col].apply(
                lambda x: 'NaN' if np.isnan(x) else f'{x:.4f}'
            )
    
    print(display_df.to_string(index=False))
    print("-"*120)
    
    print("\n模型综合排名 (平均排名越低越好):")
    rank_summary = pd.DataFrame({
        'Model': models,
        'Average Rank': [avg_rank[models.index(m)] for m in models]
    }).sort_values('Average Rank')
    
    for idx, row in enumerate(rank_summary.itertuples()):
        marker = "★" if row.Model == baseline_model else "  "
        print(f"  {marker} 第{idx+1}名: {row.Model} (平均排名 = {row._2:.2f})")
    
    improvement_cols = [c for c in df.columns if 'vs' in c]
    if improvement_cols:
        print("\n相对于基准模型的提升汇总:")
        for imp_col in improvement_cols:
            model_name = imp_col.split(' vs ')[0]
            imp_values = []
            
            for metric_idx, metric_name in enumerate(metrics_list):
                imp_val = df[imp_col].iloc[metric_idx]
                if not np.isnan(imp_val):
                    imp_values.append(imp_val)
            
            if imp_values:
                avg_imp = np.mean(imp_values)
                if avg_imp > 0:
                    status = "✓ 提升"
                elif avg_imp < 0:
                    status = "✗ 下降"
                else:
                    status = "─ 持平"
                print(f"  {model_name}: 平均提升 {avg_imp:+.2f}% ({status})")
    
    print("\n" + "="*120)
    
    if save_path:
        df.to_csv(save_path, index=False, float_format='%.4f', na_rep='NaN')
        print(f"综合对比报告已保存至: {save_path}")
    
    return df


class ModelComparisonManager:
    def __init__(self, baseline_model_name='Basic LSTM'):
        self.baseline_model = baseline_model_name
        self.metrics_dict = {}
        self.histories_dict = {}
        self.predictions_dict = {}
        self.model_configs = {}
        
    def add_model(self, model_name, metrics, history=None, predictions=None, model_config=None):
        self.metrics_dict[model_name] = metrics
        if history is not None:
            self.histories_dict[model_name] = history
        if predictions is not None:
            self.predictions_dict[model_name] = predictions
        if model_config is not None:
            self.model_configs[model_name] = model_config
    
    def set_baseline(self, model_name):
        if model_name not in self.metrics_dict:
            raise ValueError(f"模型 '{model_name}' 尚未添加。已添加的模型: {list(self.metrics_dict.keys())}")
        self.baseline_model = model_name
    
    def get_attention_config(self, model_name):
        if model_name in self.model_configs:
            config = self.model_configs[model_name]
            return {
                'use_multi_head': config.get('use_multi_head', False),
                'num_heads': config.get('num_heads', 1)
            }
        return {'use_multi_head': False, 'num_heads': 1}
    
    def generate_all_reports(self, y_true=None, output_dir='./results'):
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*120)
        print("开始生成综合对比报告...")
        print("="*120)
        
        print("\n1. 生成综合指标对比报告...")
        comparison_df = create_comprehensive_comparison(
            self.metrics_dict,
            baseline_model=self.baseline_model,
            save_path=os.path.join(output_dir, 'comprehensive_comparison.csv')
        )
        
        print("\n2. 生成指标对比图...")
        compare_models_metrics(
            self.metrics_dict,
            save_path=os.path.join(output_dir, 'metrics_comparison.png')
        )
        
        plot_r2_comparison(
            self.metrics_dict,
            save_path=os.path.join(output_dir, 'r2_comparison.png')
        )
        
        if self.histories_dict and len(self.histories_dict) > 1:
            print("\n3. 生成训练历史对比图...")
            compare_training_histories(
                self.histories_dict,
                save_path=os.path.join(output_dir, 'training_history_comparison.png')
            )
        
        if y_true is not None and self.predictions_dict:
            print("\n4. 生成预测结果对比图...")
            compare_predictions(
                y_true,
                self.predictions_dict,
                save_path=os.path.join(output_dir, 'predictions_comparison.png')
            )
        
        print("\n" + "="*120)
        print("所有报告生成完成!")
        print("="*120)
        
        return comparison_df
