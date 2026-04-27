import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import seaborn as sns
from models import get_callbacks
import warnings
warnings.filterwarnings('ignore')


def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R2': r2
    }
    
    return metrics


def print_metrics(metrics, model_name="Model"):
    print(f"\n{'='*60}")
    print(f"{model_name} 评估指标:")
    print(f"{'='*60}")
    print(f"MSE (均方误差):       {metrics['MSE']:.4f}")
    print(f"RMSE (均方根误差):    {metrics['RMSE']:.4f}")
    print(f"MAE (平均绝对误差):   {metrics['MAE']:.4f}")
    print(f"MAPE (平均绝对百分比误差): {metrics['MAPE']:.4f}%")
    print(f"R² (决定系数):        {metrics['R2']:.4f}")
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


def predict_model(model, X_test, scaler_close, is_attention_model=False):
    if is_attention_model:
        predictions, attention_weights = model.predict(X_test)
        predictions = scaler_close.inverse_transform(predictions)
        return predictions, attention_weights
    else:
        predictions = model.predict(X_test)
        predictions = scaler_close.inverse_transform(predictions)
        return predictions


def plot_training_history(history, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(history.history['loss'], label='Training Loss', color='blue')
    axes[0].plot(history.history['val_loss'], label='Validation Loss', color='red')
    axes[0].set_title('Model Loss (MSE)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history.history['mae'], label='Training MAE', color='blue')
    axes[1].plot(history.history['val_mae'], label='Validation MAE', color='red')
    axes[1].set_title('Model MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_predictions(y_true, y_pred, model_name="Model", save_path=None):
    plt.figure(figsize=(14, 7))
    
    plt.plot(y_true, label='Actual Price', color='blue', linewidth=1.5, alpha=0.7)
    plt.plot(y_pred, label='Predicted Price', color='red', linewidth=1.5, alpha=0.7)
    
    plt.title(f'{model_name} - Stock Price Prediction', fontsize=14)
    plt.xlabel('Time Step', fontsize=12)
    plt.ylabel('Stock Price', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_attention_weights(attention_weights, sequence_length, sample_idx=0, save_path=None):
    if len(attention_weights.shape) == 3:
        weights = attention_weights[sample_idx, :, 0]
    else:
        weights = attention_weights[sample_idx, :]
    
    plt.figure(figsize=(12, 6))
    
    x = np.arange(sequence_length)
    plt.bar(x, weights, color='steelblue', alpha=0.7)
    
    plt.title('Attention Weights Visualization', fontsize=14)
    plt.xlabel('Time Step (from past to present)', fontsize=12)
    plt.ylabel('Attention Weight', fontsize=12)
    plt.xticks(np.arange(0, sequence_length, 5))
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.axvline(x=sequence_length-1, color='red', linestyle='--', 
                alpha=0.5, label='Prediction Day')
    plt.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def compare_models_metrics(metrics_dict, save_path=None):
    models = list(metrics_dict.keys())
    metrics = ['MSE', 'RMSE', 'MAE', 'MAPE']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
    
    for idx, metric in enumerate(metrics):
        values = [metrics_dict[model][metric] for model in models]
        
        bars = axes[idx].bar(models, values, color=colors[:len(models)], alpha=0.7)
        axes[idx].set_title(f'{metric} Comparison', fontsize=12)
        axes[idx].set_ylabel(metric, fontsize=10)
        axes[idx].grid(True, alpha=0.3, axis='y')
        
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
    r2_values = [metrics_dict[model]['R2'] for model in models]
    
    plt.figure(figsize=(10, 6))
    
    bars = plt.bar(models, r2_values, color=['#3498db', '#e74c3c'], alpha=0.7)
    plt.title('R² Score Comparison', fontsize=14)
    plt.ylabel('R² Score', fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')
    plt.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    
    for bar, val in zip(bars, r2_values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.4f}',
                ha='center', va='bottom' if val >= 0 else 'top', fontsize=11)
    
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
        'Improvement': [
            ((basic_metrics['MSE'] - attention_metrics['MSE']) / basic_metrics['MSE']) * 100,
            ((basic_metrics['RMSE'] - attention_metrics['RMSE']) / basic_metrics['RMSE']) * 100,
            ((basic_metrics['MAE'] - attention_metrics['MAE']) / basic_metrics['MAE']) * 100,
            ((basic_metrics['MAPE'] - attention_metrics['MAPE']) / basic_metrics['MAPE']) * 100,
            ((attention_metrics['R2'] - basic_metrics['R2']) / abs(basic_metrics['R2'])) * 100 if basic_metrics['R2'] != 0 else 0
        ]
    }
    
    df = pd.DataFrame(comparison)
    
    pd.set_option('display.float_format', '{:.4f}'.format)
    
    print("\n" + "="*80)
    print("模型性能对比报告")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80 + "\n")
    
    if save_path:
        df.to_csv(save_path, index=False, float_format='%.4f')
        print(f"对比报告已保存至: {save_path}")
    
    return df
