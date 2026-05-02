import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Input, Dense, Dropout, Layer, Concatenate,
    Multiply, Add, Lambda, Reshape, LSTM,
    GlobalAveragePooling1D, BatchNormalization,
    Activation, LeakyReLU, Permute, RepeatVector
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from tensorflow.keras.losses import MeanSquaredError, BinaryCrossentropy
from tensorflow.keras.regularizers import L2

import warnings
warnings.filterwarnings('ignore')

tf.keras.backend.set_floatx('float32')


class ODEFunction(Layer):
    def __init__(self, hidden_dim=64, num_layers=2, **kwargs):
        super(ODEFunction, self).__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
    def build(self, input_shape):
        self.dense_layers = []
        for i in range(self.num_layers):
            units = self.hidden_dim
            self.dense_layers.append(Dense(units, activation='tanh'))
        self.output_layer = Dense(input_shape[0][-1] if isinstance(input_shape, list) else input_shape[-1])
        
        super(ODEFunction, self).build(input_shape)
    
    def call(self, t, inputs):
        if isinstance(inputs, list):
            h = inputs[0]
            context = inputs[1] if len(inputs) > 1 else None
        else:
            h = inputs
            context = None
        
        x = h
        for dense in self.dense_layers:
            x = dense(x)
        
        if context is not None:
            context_expanded = tf.expand_dims(context, 1) if len(context.shape) == 2 else context
            x = tf.concat([x, context_expanded], axis=-1)
        
        dh_dt = self.output_layer(x)
        return dh_dt
    
    def get_config(self):
        config = super(ODEFunction, self).get_config()
        config.update({
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers
        })
        return config


class NeuralODELayer(Layer):
    def __init__(self, ode_func, output_time=1.0, method='euler', num_steps=10, **kwargs):
        super(NeuralODELayer, self).__init__(**kwargs)
        self.ode_func = ode_func
        self.output_time = output_time
        self.method = method
        self.num_steps = num_steps
        
    def build(self, input_shape):
        super(NeuralODELayer, self).build(input_shape)
    
    def _euler_step(self, h, t, dt, context=None):
        inputs = [h, context] if context is not None else h
        dh_dt = self.ode_func(t, inputs)
        return h + dh_dt * dt
    
    def _rk4_step(self, h, t, dt, context=None):
        inputs = [h, context] if context is not None else h
        
        k1 = self.ode_func(t, inputs)
        k2 = self.ode_func(t + dt/2, [h + k1 * dt/2, context] if context else h + k1 * dt/2)
        k3 = self.ode_func(t + dt/2, [h + k2 * dt/2, context] if context else h + k2 * dt/2)
        k4 = self.ode_func(t + dt, [h + k3 * dt, context] if context else h + k3 * dt)
        
        return h + (k1 + 2*k2 + 2*k3 + k4) * dt / 6
    
    def call(self, inputs):
        if isinstance(inputs, list):
            h0 = inputs[0]
            context = inputs[1] if len(inputs) > 1 else None
            times = inputs[2] if len(inputs) > 2 else None
        else:
            h0 = inputs
            context = None
            times = None
        
        batch_size = tf.shape(h0)[0]
        
        if times is None:
            dt = self.output_time / self.num_steps
            h = h0
            
            for step in range(self.num_steps):
                t = step * dt
                if self.method == 'rk4':
                    h = self._rk4_step(h, t, dt, context)
                else:
                    h = self._euler_step(h, t, dt, context)
            
            return h
        else:
            outputs = []
            for i in range(batch_size):
                h = h0[i:i+1]
                t_span = times[i]
                
                for j in range(1, len(t_span)):
                    t_start = t_span[j-1]
                    t_end = t_span[j]
                    dt = t_end - t_start
                    
                    if dt > 0:
                        num_substeps = tf.maximum(1, tf.cast(dt / (self.output_time / self.num_steps), tf.int32))
                        sub_dt = dt / tf.cast(num_substeps, tf.float32)
                        
                        for _ in range(num_substeps):
                            if self.method == 'rk4':
                                h = self._rk4_step(h, t_start, sub_dt, 
                                                    context[i:i+1] if context is not None else None)
                            else:
                                h = self._euler_step(h, t_start, sub_dt,
                                                    context[i:i+1] if context is not None else None)
                
                outputs.append(h)
            
            return tf.concat(outputs, axis=0)
    
    def get_config(self):
        config = super(NeuralODELayer, self).get_config()
        config.update({
            'ode_func': self.ode_func,
            'output_time': self.output_time,
            'method': self.method,
            'num_steps': self.num_steps
        })
        return config


class IrregularTimeEncoder(Layer):
    def __init__(self, time_embedding_dim=32, **kwargs):
        super(IrregularTimeEncoder, self).__init__(**kwargs)
        self.time_embedding_dim = time_embedding_dim
        
    def build(self, input_shape):
        self.time_embed_dense = Dense(self.time_embedding_dim, activation='sin')
        self.time_projector = Dense(input_shape[-1] if len(input_shape) == 3 else input_shape[0][-1])
        super(IrregularTimeEncoder, self).build(input_shape)
    
    def call(self, inputs):
        if isinstance(inputs, list):
            features = inputs[0]
            time_deltas = inputs[1] if len(inputs) > 1 else None
            mask = inputs[2] if len(inputs) > 2 else None
        else:
            features = inputs
            time_deltas = None
            mask = None
        
        if time_deltas is not None:
            time_embedding = self._time_embedding(time_deltas)
            time_embedding = self.time_embed_dense(time_embedding)
            time_proj = self.time_projector(time_embedding)
            features = features + time_proj
        
        if mask is not None:
            features = features * tf.expand_dims(mask, -1)
        
        return features
    
    def _time_embedding(self, times):
        times = tf.cast(times, tf.float32)
        half_dim = self.time_embedding_dim // 2
        emb = tf.math.log(10000.0) / (half_dim - 1)
        emb = tf.exp(tf.range(half_dim, dtype=tf.float32) * -emb)
        times_flat = tf.reshape(times, [-1, 1])
        emb = times_flat * emb[None, :]
        emb = tf.concat([tf.sin(emb), tf.cos(emb)], axis=-1)
        
        original_shape = tf.concat([tf.shape(times), [self.time_embedding_dim]], axis=0)
        return tf.reshape(emb, original_shape)
    
    def get_config(self):
        config = super(IrregularTimeEncoder, self).get_config()
        config.update({
            'time_embedding_dim': self.time_embedding_dim
        })
        return config


class GraphConvolutionLayer(Layer):
    def __init__(self, output_dim, activation='relu', use_bias=True, **kwargs):
        super(GraphConvolutionLayer, self).__init__(**kwargs)
        self.output_dim = output_dim
        self.activation = tf.keras.activations.get(activation)
        self.use_bias = use_bias
        
    def build(self, input_shape):
        self.kernel = self.add_weight(
            shape=(input_shape[0][-1], self.output_dim),
            initializer='glorot_uniform',
            name='kernel'
        )
        if self.use_bias:
            self.bias = self.add_weight(
                shape=(self.output_dim,),
                initializer='zeros',
                name='bias'
            )
        super(GraphConvolutionLayer, self).build(input_shape)
    
    def call(self, inputs):
        features = inputs[0]
        adjacency = inputs[1]
        
        batch_size = tf.shape(features)[0]
        num_nodes = tf.shape(features)[1]
        
        row_sum = tf.reduce_sum(adjacency, axis=-1, keepdims=True)
        d_inv_sqrt = tf.pow(tf.maximum(row_sum, 1e-6), -0.5)
        d_mat_inv_sqrt = tf.linalg.diag(tf.squeeze(d_inv_sqrt, axis=-1))
        norm_adj = tf.matmul(tf.matmul(d_mat_inv_sqrt, adjacency), d_mat_inv_sqrt)
        
        output = tf.matmul(features, self.kernel)
        output = tf.matmul(norm_adj, output)
        
        if self.use_bias:
            output = output + self.bias
        
        if self.activation is not None:
            output = self.activation(output)
        
        return output
    
    def get_config(self):
        config = super(GraphConvolutionLayer, self).get_config()
        config.update({
            'output_dim': self.output_dim,
            'activation': tf.keras.activations.serialize(self.activation),
            'use_bias': self.use_bias
        })
        return config


class IndustryGCNLayer(Layer):
    def __init__(self, hidden_dim=64, num_layers=2, num_nodes=10, **kwargs):
        super(IndustryGCNLayer, self).__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_nodes = num_nodes
        
    def build(self, input_shape):
        self.gcn_layers = []
        for i in range(self.num_layers):
            self.gcn_layers.append(GraphConvolutionLayer(self.hidden_dim))
        
        self.adjacency_mlp = Sequential([
            Dense(self.num_nodes * self.num_nodes // 2, activation='relu'),
            Dense(self.num_nodes * self.num_nodes, activation='sigmoid'),
            Reshape((self.num_nodes, self.num_nodes))
        ])
        
        super(IndustryGCNLayer, self).build(input_shape)
    
    def call(self, inputs):
        node_features = inputs[0]
        context_features = inputs[1] if len(inputs) > 1 else None
        
        batch_size = tf.shape(node_features)[0]
        
        if context_features is not None:
            if len(context_features.shape) > 2:
                context_features = GlobalAveragePooling1D()(context_features)
            adjacency = self.adjacency_mlp(context_features)
        else:
            adjacency = tf.eye(self.num_nodes, batch_shape=[batch_size])
        
        identity = tf.eye(self.num_nodes, batch_shape=[batch_size])
        adjacency = adjacency + identity
        
        x = node_features
        for gcn in self.gcn_layers:
            x = gcn([x, adjacency])
        
        target_node_features = x[:, 0, :]
        all_nodes_pooled = GlobalAveragePooling1D()(x)
        
        return {
            'target_node': target_node_features,
            'all_nodes': x,
            'all_nodes_pooled': all_nodes_pooled,
            'adjacency': adjacency
        }
    
    def get_config(self):
        config = super(IndustryGCNLayer, self).get_config()
        config.update({
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'num_nodes': self.num_nodes
        })
        return config


class ProbabilisticForecastLayer(Layer):
    def __init__(self, forecast_horizon=5, num_quantiles=5, **kwargs):
        super(ProbabilisticForecastLayer, self).__init__(**kwargs)
        self.forecast_horizon = forecast_horizon
        self.num_quantiles = num_quantiles
        
        self.quantiles = np.linspace(0.1, 0.9, num_quantiles)
        self.quantiles_tf = tf.constant(self.quantiles, dtype=tf.float32)
        
    def build(self, input_shape):
        hidden_dim = input_shape[-1]
        
        self.mean_dense = Dense(self.forecast_horizon, activation='linear')
        self.std_dense = Dense(self.forecast_horizon, activation='softplus')
        self.quantile_dense = Dense(self.forecast_horizon * self.num_quantiles, activation='linear')
        
        super(ProbabilisticForecastLayer, self).build(input_shape)
        
    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        
        mean = self.mean_dense(inputs)
        std = self.std_dense(inputs) + 1e-6
        
        quantiles = self.quantile_dense(inputs)
        quantiles = tf.reshape(quantiles, [-1, self.forecast_horizon, self.num_quantiles])
        
        return {
            'mean': mean,
            'std': std,
            'quantiles': quantiles,
            'lower': quantiles[:, :, 0],
            'upper': quantiles[:, :, -1],
            'median': quantiles[:, :, self.num_quantiles // 2]
        }
    
    def get_config(self):
        config = super(ProbabilisticForecastLayer, self).get_config()
        config.update({
            'forecast_horizon': self.forecast_horizon,
            'num_quantiles': self.num_quantiles
        })
        return config


def quantile_loss(y_true, y_pred, quantile=0.5):
    error = y_true - y_pred
    return tf.reduce_mean(tf.maximum(quantile * error, (quantile - 1) * error))


def gaussian_nll(y_true, mean, std):
    dist = tf.keras.backend.random_normal(shape=tf.shape(mean), mean=mean, stddev=std)
    log_likelihood = -0.5 * tf.math.log(2 * np.pi * tf.square(std)) - \
                      0.5 * tf.square(y_true - mean) / tf.square(std)
    return -tf.reduce_mean(log_likelihood)


def build_neural_ode_gcn_model(
    sequence_length=60,
    num_features=20,
    num_industry_nodes=5,
    industry_feature_dim=32,
    hidden_dim=128,
    ode_hidden_dim=64,
    forecast_horizon=5,
    num_quantiles=5,
    use_irregular_time=True,
    learning_rate=0.001
):
    price_features = Input(shape=(sequence_length, num_features), name='price_features')
    
    if use_irregular_time:
        time_deltas = Input(shape=(sequence_length,), name='time_deltas')
        mask = Input(shape=(sequence_length,), name='mask')
        time_encoder = IrregularTimeEncoder(time_embedding_dim=32)
        encoded_features = time_encoder([price_features, time_deltas, mask])
    else:
        encoded_features = price_features
    
    lstm_encoder = LSTM(hidden_dim, return_sequences=True)(encoded_features)
    lstm_encoder = LSTM(hidden_dim // 2, return_sequences=False)(lstm_encoder)
    
    industry_nodes = Input(shape=(num_industry_nodes, industry_feature_dim), name='industry_nodes')
    gcn_layer = IndustryGCNLayer(hidden_dim=hidden_dim//2, num_layers=2, num_nodes=num_industry_nodes)
    gcn_outputs = gcn_layer([industry_nodes, lstm_encoder])
    
    combined_features = Concatenate()([lstm_encoder, gcn_outputs['target_node']])
    
    ode_func = ODEFunction(hidden_dim=ode_hidden_dim, num_layers=2)
    neural_ode = NeuralODELayer(ode_func, output_time=1.0, method='rk4', num_steps=10)
    
    ode_initial = Dense(ode_hidden_dim)(combined_features)
    ode_context = Dense(ode_hidden_dim)(combined_features)
    
    ode_output = neural_ode([ode_initial, ode_context])
    
    final_features = Concatenate()([combined_features, ode_output])
    
    prob_forecast = ProbabilisticForecastLayer(
        forecast_horizon=forecast_horizon,
        num_quantiles=num_quantiles
    )
    
    forecast_outputs = prob_forecast(final_features)
    
    model_inputs = {
        'price_features': price_features
    }
    
    if use_irregular_time:
        model_inputs.update({
            'time_deltas': time_deltas,
            'mask': mask
        })
    
    model_inputs['industry_nodes'] = industry_nodes
    
    model_outputs = {
        'mean': forecast_outputs['mean'],
        'std': forecast_outputs['std'],
        'quantiles': forecast_outputs['quantiles'],
        'lower': forecast_outputs['lower'],
        'upper': forecast_outputs['upper'],
        'median': forecast_outputs['median'],
        'adjacency': gcn_outputs['adjacency']
    }
    
    model = Model(inputs=model_inputs, outputs=model_outputs)
    
    def _extract_predictions(y_pred):
        mean = None
        std = None
        quantiles = None
        
        if isinstance(y_pred, dict):
            mean = y_pred.get('mean')
            std = y_pred.get('std')
            quantiles = y_pred.get('quantiles')
            
            if mean is None:
                for key in y_pred.keys():
                    if 'mean' in key.lower() or 'pred' in key.lower():
                        mean = y_pred[key]
                        break
            
            if std is None:
                for key in y_pred.keys():
                    if 'std' in key.lower() or 'sigma' in key.lower():
                        std = y_pred[key]
                        break
            
            if quantiles is None:
                for key in y_pred.keys():
                    if 'quantile' in key.lower():
                        quantiles = y_pred[key]
                        break
        
        elif isinstance(y_pred, (list, tuple)):
            if len(y_pred) >= 1:
                mean = y_pred[0]
            if len(y_pred) >= 2:
                std = y_pred[1]
            if len(y_pred) >= 3:
                quantiles = y_pred[2]
        
        else:
            mean = y_pred
            std = tf.ones_like(mean) * 0.01
            quantiles = tf.stack([mean for _ in range(num_quantiles)], axis=-1)
        
        if std is None:
            std = tf.ones_like(mean) * 0.01
        
        if quantiles is None:
            quantiles = tf.stack([mean for _ in range(num_quantiles)], axis=-1)
        
        return mean, std, quantiles
    
    def combined_loss(y_true, y_pred):
        mean, std, quantiles = _extract_predictions(y_pred)
        
        y_true_reshaped = tf.reshape(y_true, [-1, forecast_horizon])
        
        mse_loss = tf.reduce_mean(tf.square(y_true_reshaped - mean))
        
        nll_loss = gaussian_nll(y_true_reshaped, mean, std)
        
        q_loss = 0.0
        quantile_values = np.linspace(0.1, 0.9, num_quantiles)
        
        if len(quantiles.shape) == 3:
            for i, q in enumerate(quantile_values):
                q_loss += quantile_loss(y_true_reshaped, quantiles[:, :, i], q)
        elif len(quantiles.shape) == 2:
            q_loss = quantile_loss(y_true_reshaped, quantiles, 0.5)
        
        q_loss = q_loss / num_quantiles
        
        total_loss = mse_loss + 0.1 * nll_loss + 0.5 * q_loss
        
        return total_loss
    
    optimizer = Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss=combined_loss,
        metrics={
            'mean': ['mae', 'mse']
        }
    )
    
    return model


def prepare_irregular_time_data(prices, dates, sequence_length=60, use_trading_days=True):
    dates = pd.to_datetime(dates)
    n_days = len(prices)
    
    if use_trading_days:
        trading_day_deltas = np.ones(n_days, dtype=np.float32)
        
        if n_days > 1:
            calendar_days_diff = np.diff(dates).astype('timedelta64[D]').astype(np.float32)
            calendar_days_diff = np.insert(calendar_days_diff, 0, 1.0)
            
            for i in range(1, n_days):
                if calendar_days_diff[i] > 1.5:
                    actual_trading_days = 1.0
                    
                    start_date = dates[i-1]
                    end_date = dates[i]
                    
                    trading_days_between = np.busday_count(
                        start_date.date() + pd.Timedelta(days=1),
                        end_date.date()
                    )
                    
                    if trading_days_between > 0:
                        actual_trading_days = trading_days_between + 1.0
                    
                    trading_day_deltas[i] = actual_trading_days
                else:
                    trading_day_deltas[i] = 1.0
        
        time_deltas = trading_day_deltas
    else:
        calendar_seconds = np.diff(dates.astype(np.int64) // 10**9)
        time_deltas = np.insert(calendar_seconds, 0, calendar_seconds[0] if len(calendar_seconds) > 0 else 86400)
        time_deltas = time_deltas / 86400.0
    
    mask = np.ones(n_days, dtype=np.float32)
    
    for i in range(n_days):
        if np.isnan(time_deltas[i]):
            mask[i] = 0.0
            time_deltas[i] = 1.0
    
    X_features = []
    X_time_deltas = []
    X_masks = []
    
    for i in range(sequence_length, n_days):
        X_features.append(prices[i-sequence_length:i].copy())
        X_time_deltas.append(time_deltas[i-sequence_length:i].copy())
        X_masks.append(mask[i-sequence_length:i].copy())
    
    return {
        'features': np.array(X_features, dtype=np.float32),
        'time_deltas': np.array(X_time_deltas, dtype=np.float32),
        'mask': np.array(X_masks, dtype=np.float32)
    }


def simulate_circuit_breaker_data(base_data, num_scenarios=10, volatility_factor=5.0, 
                                   sequence_length=60, forecast_horizon=5):
    scenarios = []
    
    base_data_array = np.asarray(base_data)
    original_shape = base_data_array.shape
    
    for _ in range(num_scenarios):
        data_copy = np.copy(base_data_array)
        
        num_samples = len(data_copy)
        
        if len(original_shape) == 3:
            num_days = original_shape[1]
            use_3d = True
        else:
            num_days = num_samples
            use_3d = False
        
        min_idx = sequence_length + 10
        max_idx = num_samples - forecast_horizon - 10
        
        if max_idx <= min_idx:
            crash_start = min(num_samples // 2, num_samples - forecast_horizon - 5)
            crash_duration = min(3, num_samples - crash_start - forecast_horizon)
        else:
            crash_start = np.random.randint(min_idx, max_idx)
            crash_duration = np.random.randint(3, 8)
        
        if use_3d:
            volatility = np.std(data_copy[:, :, 0]) * volatility_factor
        else:
            volatility = np.std(data_copy[:, 0]) * volatility_factor
        
        for sample_idx in range(crash_start, min(crash_start + crash_duration, num_samples)):
            if use_3d:
                feature_dim = data_copy.shape[-1]
                for day_idx in range(data_copy.shape[1]):
                    shock = np.random.normal(0, volatility, size=feature_dim)
                    shock[0] = shock[0] * 2.0
                    data_copy[sample_idx, day_idx] = data_copy[sample_idx, day_idx] + shock
            else:
                feature_dim = data_copy.shape[1] if len(data_copy.shape) > 1 else 1
                if feature_dim > 1:
                    shock = np.random.normal(0, volatility, size=feature_dim)
                    shock[0] = shock[0] * 2.0
                else:
                    shock = np.random.normal(0, volatility * 2.0)
                data_copy[sample_idx] = data_copy[sample_idx] + shock
        
        scenarios.append({
            'data': data_copy,
            'crash_start': crash_start,
            'crash_duration': crash_duration,
            'volatility_factor': volatility_factor
        })
    
    return scenarios


def calculate_volatility_error(predicted_vol, actual_returns, window=5):
    actual_vol = np.zeros(len(actual_returns) - window + 1)
    for i in range(len(actual_vol)):
        actual_vol[i] = np.std(actual_returns[i:i+window])
    
    min_len = min(len(predicted_vol), len(actual_vol))
    mse = np.mean((predicted_vol[:min_len] - actual_vol[:min_len]) ** 2)
    mae = np.mean(np.abs(predicted_vol[:min_len] - actual_vol[:min_len]))
    
    return {'mse': mse, 'mae': mae}


def evaluate_stability(predictions, confidence_intervals, actuals, alpha=0.05):
    lower = confidence_intervals['lower'] if isinstance(confidence_intervals, dict) else confidence_intervals[0]
    upper = confidence_intervals['upper'] if isinstance(confidence_intervals, dict) else confidence_intervals[1]
    mean = confidence_intervals['mean'] if isinstance(confidence_intervals, dict) else confidence_intervals[2]
    
    coverage = np.mean((actuals >= lower) & (actuals <= upper))
    
    interval_widths = upper - lower
    avg_width = np.mean(interval_widths)
    
    sharpness = np.mean(interval_widths / (np.abs(mean) + 1e-8))
    
    residuals = actuals - mean
    autocorr = np.correlate(residuals, residuals, mode='full')
    autocorr = autocorr[len(autocorr)//2:] / autocorr[len(autocorr)//2]
    lag1_autocorr = autocorr[1] if len(autocorr) > 1 else 0.0
    
    return {
        'coverage_probability': coverage,
        'expected_coverage': 1 - alpha,
        'coverage_error': coverage - (1 - alpha),
        'average_interval_width': avg_width,
        'sharpness': sharpness,
        'residual_autocorrelation_lag1': lag1_autocorr
    }


def build_synthetic_industry_nodes(num_nodes=5, feature_dim=32, batch_size=None):
    if batch_size is None:
        node_features = np.random.randn(num_nodes, feature_dim).astype(np.float32)
        return node_features
    else:
        node_features = np.random.randn(batch_size, num_nodes, feature_dim).astype(np.float32)
        return node_features


def create_adjacency_matrix(num_nodes=5, connection_prob=0.5):
    adj = np.random.random((num_nodes, num_nodes)) < connection_prob
    adj = adj.astype(np.float32)
    np.fill_diagonal(adj, 1.0)
    return adj


def inverse_transform_close_scaled(scaled_data, scaler, forecast_horizon=1):
    scaled_data = np.asarray(scaled_data)
    
    if scaled_data.ndim == 1:
        scaled_data = scaled_data.reshape(-1, 1)
    
    if scaled_data.ndim == 2 and scaled_data.shape[1] == forecast_horizon:
        result = np.zeros_like(scaled_data)
        for i in range(forecast_horizon):
            result[:, i] = scaler.inverse_transform(
                scaled_data[:, i].reshape(-1, 1)
            ).flatten()
        return result
    else:
        return scaler.inverse_transform(scaled_data)


def inverse_transform_single_column(scaled_data, scaler):
    scaled_data = np.asarray(scaled_data)
    
    original_shape = scaled_data.shape
    
    if scaled_data.ndim > 2:
        scaled_data = scaled_data.reshape(-1, 1)
    elif scaled_data.ndim == 1:
        scaled_data = scaled_data.reshape(-1, 1)
    
    inversed = scaler.inverse_transform(scaled_data)
    
    if len(original_shape) > 2:
        inversed = inversed.reshape(original_shape)
    elif len(original_shape) == 1:
        inversed = inversed.flatten()
    
    return inversed
