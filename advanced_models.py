import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, Layer, Concatenate,
    Multiply, Add, Subtract, Lambda, Reshape,
    Conv1D, GlobalAveragePooling1D, GlobalMaxPooling1D,
    BatchNormalization, Activation, LeakyReLU, Flatten
)
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras import backend as K
from tensorflow.keras.losses import BinaryCrossentropy, MeanSquaredError

import warnings
warnings.filterwarnings('ignore')


class TemporalPatternAttention(Layer):
    def __init__(self, window_sizes=None, num_heads=4, **kwargs):
        super(TemporalPatternAttention, self).__init__(**kwargs)
        if window_sizes is None:
            self.window_sizes = [5, 10, 20, 30, 60]
        else:
            self.window_sizes = window_sizes
        self.num_heads = num_heads
        self.window_weights = None
        
    def build(self, input_shape):
        self.feature_dim = input_shape[-1]
        self.num_windows = len(self.window_sizes)
        
        self.window_weights = self.add_weight(
            shape=(self.num_windows,),
            initializer='ones',
            trainable=True,
            name='window_importance_weights'
        )
        
        self.dense_q = Dense(self.feature_dim)
        self.dense_k = Dense(self.feature_dim)
        self.dense_v = Dense(self.feature_dim)
        
        self.output_dense = Dense(self.feature_dim)
        
        super(TemporalPatternAttention, self).build(input_shape)
    
    def call(self, inputs, training=False):
        batch_size = tf.shape(inputs)[0]
        seq_length = tf.shape(inputs)[1]
        
        window_outputs = []
        window_masks = []
        
        for idx, window_size in enumerate(self.window_sizes):
            if window_size > seq_length:
                effective_size = seq_length
            else:
                effective_size = window_size
            
            start_idx = seq_length - effective_size
            window_slice = inputs[:, start_idx:, :]
            
            if effective_size < seq_length:
                padding = tf.zeros((batch_size, seq_length - effective_size, self.feature_dim))
                window_slice_padded = tf.concat([padding, window_slice], axis=1)
            else:
                window_slice_padded = window_slice
            
            q = self.dense_q(window_slice_padded)
            k = self.dense_k(window_slice_padded)
            v = self.dense_v(window_slice_padded)
            
            attn_scores = tf.matmul(q, k, transpose_b=True) / tf.sqrt(tf.cast(self.feature_dim, tf.float32))
            attn_weights = tf.nn.softmax(attn_scores, axis=-1)
            attn_output = tf.matmul(attn_weights, v)
            
            window_outputs.append(attn_output)
            window_masks.append(tf.cast(tf.range(seq_length) >= (seq_length - effective_size), tf.float32))
        
        stacked_outputs = tf.stack(window_outputs, axis=1)
        
        normalized_weights = tf.nn.softmax(self.window_weights)
        weighted_outputs = stacked_outputs * tf.reshape(normalized_weights, (1, self.num_windows, 1, 1))
        
        combined_output = tf.reduce_sum(weighted_outputs, axis=1)
        
        output = self.output_dense(combined_output)
        
        return output, normalized_weights
    
    def get_config(self):
        config = super(TemporalPatternAttention, self).get_config()
        config.update({
            'window_sizes': self.window_sizes,
            'num_heads': self.num_heads
        })
        return config


class MarketNoiseGenerator(Layer):
    def __init__(self, noise_dim=32, hidden_units=64, **kwargs):
        super(MarketNoiseGenerator, self).__init__(**kwargs)
        self.noise_dim = noise_dim
        self.hidden_units = hidden_units
        
    def build(self, input_shape):
        self.feature_dim = input_shape[-1]
        self.seq_length = input_shape[1]
        
        self.lstm_1 = LSTM(self.hidden_units, return_sequences=True)
        self.lstm_2 = LSTM(self.hidden_units, return_sequences=True)
        self.lstm_3 = LSTM(self.hidden_units, return_sequences=True)
        
        self.dense_noise = Dense(self.noise_dim)
        self.dense_output = Dense(self.feature_dim)
        
        self.leaky_relu = LeakyReLU(alpha=0.2)
        
        super(MarketNoiseGenerator, self).build(input_shape)
    
    def call(self, inputs, training=False):
        batch_size = tf.shape(inputs)[0]
        
        x = self.lstm_1(inputs)
        x = self.leaky_relu(x)
        x = self.lstm_2(x)
        x = self.leaky_relu(x)
        x = self.lstm_3(x)
        x = self.leaky_relu(x)
        
        noise = tf.random.normal((batch_size, tf.shape(x)[1], self.noise_dim))
        noise_features = self.dense_noise(noise)
        noise_features = self.leaky_relu(noise_features)
        
        combined = tf.concat([x, noise_features], axis=-1)
        
        generated_noise = self.dense_output(combined)
        generated_noise = self.leaky_relu(generated_noise)
        
        return generated_noise
    
    def get_config(self):
        config = super(MarketNoiseGenerator, self).get_config()
        config.update({
            'noise_dim': self.noise_dim,
            'hidden_units': self.hidden_units
        })
        return config


class PricePredictor(Layer):
    def __init__(self, lstm_units=[128, 64], use_temporal_attention=True, 
                 window_sizes=None, **kwargs):
        super(PricePredictor, self).__init__(**kwargs)
        self.lstm_units = lstm_units
        self.use_temporal_attention = use_temporal_attention
        self.window_sizes = window_sizes
        
    def build(self, input_shape):
        self.feature_dim = input_shape[-1]
        
        self.lstm_layers = []
        for i, units in enumerate(self.lstm_units):
            return_seqs = True if i < len(self.lstm_units) - 1 else (self.use_temporal_attention)
            self.lstm_layers.append(LSTM(units, return_sequences=return_seqs))
        
        if self.use_temporal_attention:
            self.temporal_attention = TemporalPatternAttention(window_sizes=self.window_sizes)
        
        self.dense_1 = Dense(64)
        self.dense_2 = Dense(32)
        self.output_layer = Dense(1, activation='linear')
        
        self.dropout = Dropout(0.2)
        self.leaky_relu = LeakyReLU(alpha=0.2)
        
        super(PricePredictor, self).build(input_shape)
    
    def call(self, inputs, training=False):
        x = inputs
        
        for i, lstm in enumerate(self.lstm_layers):
            x = lstm(x)
            x = self.leaky_relu(x)
            if training:
                x = self.dropout(x)
        
        temporal_weights = None
        if self.use_temporal_attention:
            x, temporal_weights = self.temporal_attention(x)
        
        x = self.dense_1(x)
        x = self.leaky_relu(x)
        if training:
            x = self.dropout(x)
        
        x = self.dense_2(x)
        x = self.leaky_relu(x)
        
        output = self.output_layer(x)
        
        return output, temporal_weights
    
    def get_config(self):
        config = super(PricePredictor, self).get_config()
        config.update({
            'lstm_units': self.lstm_units,
            'use_temporal_attention': self.use_temporal_attention,
            'window_sizes': self.window_sizes
        })
        return config


class MarketDiscriminator(Layer):
    def __init__(self, hidden_units=64, **kwargs):
        super(MarketDiscriminator, self).__init__(**kwargs)
        self.hidden_units = hidden_units
        
    def build(self, input_shape):
        self.feature_dim = input_shape[-1]
        
        self.lstm_1 = LSTM(self.hidden_units, return_sequences=True)
        self.lstm_2 = LSTM(self.hidden_units, return_sequences=False)
        
        self.dense_1 = Dense(64)
        self.dense_2 = Dense(32)
        self.output_layer = Dense(1, activation='sigmoid')
        
        self.leaky_relu = LeakyReLU(alpha=0.2)
        self.dropout = Dropout(0.3)
        
        super(MarketDiscriminator, self).build(input_shape)
    
    def call(self, inputs, training=False):
        x = self.lstm_1(inputs)
        x = self.leaky_relu(x)
        if training:
            x = self.dropout(x)
        
        x = self.lstm_2(x)
        x = self.leaky_relu(x)
        
        x = self.dense_1(x)
        x = self.leaky_relu(x)
        if training:
            x = self.dropout(x)
        
        x = self.dense_2(x)
        x = self.leaky_relu(x)
        
        validity = self.output_layer(x)
        
        return validity
    
    def get_config(self):
        config = super(MarketDiscriminator, self).get_config()
        config.update({
            'hidden_units': self.hidden_units
        })
        return config


def build_dual_branch_gan_model(sequence_length, num_features,
                                  lstm_units=[128, 64, 32],
                                  noise_hidden_units=64,
                                  disc_hidden_units=64,
                                  use_temporal_attention=True,
                                  window_sizes=None,
                                  learning_rate_g=0.001,
                                  learning_rate_d=0.0005):
    if window_sizes is None:
        window_sizes = [5, 10, 20, 30, 60]
    
    market_inputs = Input(shape=(sequence_length, num_features), name='market_inputs')
    
    price_predictor = PricePredictor(
        lstm_units=lstm_units[:2],
        use_temporal_attention=use_temporal_attention,
        window_sizes=window_sizes,
        name='price_predictor'
    )
    
    noise_generator = MarketNoiseGenerator(
        noise_dim=32,
        hidden_units=noise_hidden_units,
        name='noise_generator'
    )
    
    generated_noise = noise_generator(market_inputs)
    augmented_market = Add()([market_inputs, generated_noise])
    
    predicted_price, temporal_weights = price_predictor(augmented_market)
    predicted_price_original, _ = price_predictor(market_inputs)
    
    discriminator = MarketDiscriminator(
        hidden_units=disc_hidden_units,
        name='market_discriminator'
    )
    
    real_validity = discriminator(market_inputs)
    fake_validity = discriminator(augmented_market)
    
    generator_model = Model(
        inputs=market_inputs,
        outputs=[predicted_price, predicted_price_original, generated_noise]
    )
    
    discriminator_model = Model(
        inputs=market_inputs,
        outputs=[real_validity, fake_validity]
    )
    
    combined_model = Model(
        inputs=market_inputs,
        outputs=[predicted_price, predicted_price_original, real_validity, fake_validity]
    )
    
    return {
        'generator': generator_model,
        'discriminator': discriminator_model,
        'combined': combined_model,
        'price_predictor': price_predictor,
        'noise_generator': noise_generator,
        'discriminator_layer': discriminator
    }


def build_simple_predictor_model(sequence_length, num_features,
                                   lstm_units=[128, 64, 32],
                                   use_temporal_attention=True,
                                   window_sizes=None,
                                   learning_rate=0.001):
    if window_sizes is None:
        window_sizes = [5, 10, 20, 30, 60]
    
    inputs = Input(shape=(sequence_length, num_features))
    
    x = inputs
    for i, units in enumerate(lstm_units[:-1]):
        x = LSTM(units, return_sequences=True)(x)
        x = LeakyReLU(alpha=0.2)(x)
        x = Dropout(0.2)(x)
    
    return_sequences = use_temporal_attention
    x = LSTM(lstm_units[-1], return_sequences=return_sequences)(x)
    x = LeakyReLU(alpha=0.2)(x)
    
    temporal_weights = None
    if use_temporal_attention:
        temporal_layer = TemporalPatternAttention(window_sizes=window_sizes)
        x, temporal_weights = temporal_layer(x)
    
    x = Dense(64, activation='relu')(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    outputs = Dense(1, activation='linear')(x)
    
    if temporal_weights is not None:
        model = Model(inputs=inputs, outputs=[outputs, temporal_weights])
    else:
        model = Model(inputs=inputs, outputs=outputs)
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    
    return model


class AdversarialTrainer:
    def __init__(self, models, learning_rate_g=0.001, learning_rate_d=0.0005,
                 lambda_adv=0.1, lambda_cyc=0.5):
        self.generator = models['generator']
        self.discriminator = models['discriminator']
        self.combined = models['combined']
        
        self.lambda_adv = lambda_adv
        self.lambda_cyc = lambda_cyc
        
        self.optimizer_g = Adam(learning_rate=learning_rate_g)
        self.optimizer_d = Adam(learning_rate=learning_rate_d)
        
        self.mse_loss = MeanSquaredError()
        self.bce_loss = BinaryCrossentropy()
        
        self.g_loss_tracker = tf.keras.metrics.Mean(name='g_loss')
        self.d_loss_tracker = tf.keras.metrics.Mean(name='d_loss')
        self.pred_loss_tracker = tf.keras.metrics.Mean(name='pred_loss')
        
    @property
    def metrics(self):
        return [self.g_loss_tracker, self.d_loss_tracker, self.pred_loss_tracker]
    
    @tf.function
    def train_step(self, x, y_true):
        batch_size = tf.shape(x)[0]
        
        valid = tf.ones((batch_size, 1))
        fake = tf.zeros((batch_size, 1))
        
        with tf.GradientTape() as tape_d:
            real_validity, fake_validity = self.discriminator(x, training=True)
            
            pred_price, pred_price_original, gen_noise = self.generator(x, training=True)
            
            augmented = x + gen_noise
            _, fake_validity_gen = self.discriminator(augmented, training=True)
            
            d_loss_real = self.bce_loss(valid, real_validity)
            d_loss_fake = self.bce_loss(fake, fake_validity)
            d_loss_fake_gen = self.bce_loss(fake, fake_validity_gen)
            
            d_loss = d_loss_real + 0.5 * (d_loss_fake + d_loss_fake_gen)
        
        grads_d = tape_d.gradient(d_loss, self.discriminator.trainable_variables)
        self.optimizer_d.apply_gradients(zip(grads_d, self.discriminator.trainable_variables))
        
        with tf.GradientTape() as tape_g:
            pred_price, pred_price_original, gen_noise = self.generator(x, training=True)
            
            augmented = x + gen_noise
            real_validity_g, fake_validity_g = self.discriminator(augmented, training=True)
            
            pred_loss = self.mse_loss(y_true, pred_price)
            pred_loss_original = self.mse_loss(y_true, pred_price_original)
            
            consistency_loss = self.mse_loss(pred_price, pred_price_original)
            
            adv_loss_g = self.bce_loss(valid, fake_validity_g)
            
            noise_magnitude = tf.reduce_mean(tf.square(gen_noise))
            noise_penalty = tf.maximum(0.0, noise_magnitude - 0.1)
            
            g_loss = (pred_loss + 0.3 * pred_loss_original + 
                      self.lambda_adv * adv_loss_g + 
                      self.lambda_cyc * consistency_loss +
                      0.1 * noise_penalty)
        
        grads_g = tape_g.gradient(g_loss, self.generator.trainable_variables)
        self.optimizer_g.apply_gradients(zip(grads_g, self.generator.trainable_variables))
        
        self.g_loss_tracker.update_state(g_loss)
        self.d_loss_tracker.update_state(d_loss)
        self.pred_loss_tracker.update_state(pred_loss)
        
        return {
            'g_loss': self.g_loss_tracker.result(),
            'd_loss': self.d_loss_tracker.result(),
            'pred_loss': self.pred_loss_tracker.result()
        }
    
    @tf.function
    def test_step(self, x, y_true):
        pred_price, pred_price_original, _ = self.generator(x, training=False)
        
        pred_loss = self.mse_loss(y_true, pred_price)
        
        self.pred_loss_tracker.update_state(pred_loss)
        
        return {'pred_loss': self.pred_loss_tracker.result()}
    
    def predict(self, x):
        pred_price, pred_price_original, gen_noise = self.generator(x, training=False)
        return pred_price, gen_noise


def calculate_sharpe_ratio(returns, risk_free_rate=0.0, periods=252):
    returns = np.asarray(returns)
    if len(returns) < 2:
        return np.nan
    
    excess_returns = returns - risk_free_rate / periods
    if np.std(excess_returns) == 0:
        return 0.0 if np.mean(excess_returns) == 0 else np.inf
    
    sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(periods)
    return sharpe


def calculate_max_drawdown(cumulative_returns):
    cumulative = np.asarray(cumulative_returns)
    if len(cumulative) < 2:
        return 0.0
    
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max) / running_max
    max_dd = np.min(drawdown)
    
    return max_dd


def calculate_sortino_ratio(returns, target_return=0.0, periods=252):
    returns = np.asarray(returns)
    if len(returns) < 2:
        return np.nan
    
    excess_returns = returns - target_return / periods
    
    downside_returns = np.where(returns < target_return / periods, returns, 0)
    downside_std = np.std(downside_returns)
    
    if downside_std == 0:
        return 0.0 if np.mean(excess_returns) == 0 else np.inf
    
    sortino = np.mean(excess_returns) / downside_std * np.sqrt(periods)
    return sortino


def calculate_calmar_ratio(cumulative_returns, periods=252):
    cumulative = np.asarray(cumulative_returns)
    if len(cumulative) < 2:
        return np.nan
    
    total_return = (cumulative[-1] / cumulative[0]) - 1
    annualized_return = (1 + total_return) ** (periods / len(cumulative)) - 1
    
    max_dd = calculate_max_drawdown(cumulative)
    
    if max_dd == 0:
        return np.inf if annualized_return > 0 else 0.0
    
    calmar = annualized_return / abs(max_dd)
    return calmar


def identify_market_regimes(prices, window=20, bull_threshold=0.02, bear_threshold=-0.02):
    prices = np.asarray(prices).flatten()
    
    returns = np.diff(prices) / prices[:-1]
    
    sma_short = np.convolve(prices, np.ones(window)/window, mode='valid')
    sma_long = np.convolve(prices, np.ones(window*2)/window/2, mode='valid')
    
    min_len = min(len(sma_short), len(sma_long))
    sma_short = sma_short[-min_len:]
    sma_long = sma_long[-min_len:]
    
    regimes = []
    
    for i in range(min_len):
        if sma_short[i] > sma_long[i] * (1 + bull_threshold):
            regimes.append('bull')
        elif sma_short[i] < sma_long[i] * (1 + bear_threshold):
            regimes.append('bear')
        else:
            regimes.append('sideways')
    
    regimes = np.array(regimes)
    
    regime_changes = np.where(regimes[:-1] != regimes[1:])[0]
    
    bull_periods = []
    bear_periods = []
    sideways_periods = []
    
    if len(regimes) > 0:
        current_regime = regimes[0]
        start_idx = 0
        
        for i in range(1, len(regimes)):
            if regimes[i] != current_regime:
                period_info = {
                    'start': start_idx + len(prices) - min_len,
                    'end': i + len(prices) - min_len,
                    'duration': i - start_idx
                }
                
                if current_regime == 'bull':
                    bull_periods.append(period_info)
                elif current_regime == 'bear':
                    bear_periods.append(period_info)
                else:
                    sideways_periods.append(period_info)
                
                current_regime = regimes[i]
                start_idx = i
        
        period_info = {
            'start': start_idx + len(prices) - min_len,
            'end': len(prices) - 1,
            'duration': len(regimes) - start_idx
        }
        
        if current_regime == 'bull':
            bull_periods.append(period_info)
        elif current_regime == 'bear':
            bear_periods.append(period_info)
        else:
            sideways_periods.append(period_info)
    
    return {
        'regimes': regimes,
        'bull_periods': bull_periods,
        'bear_periods': bear_periods,
        'sideways_periods': sideways_periods,
        'offset': len(prices) - min_len
    }


def evaluate_by_regime(predictions, actual_prices, regimes_info, scaler=None):
    if scaler is not None:
        predictions = scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
        actual_prices = scaler.inverse_transform(actual_prices.reshape(-1, 1)).flatten()
    
    regimes = regimes_info['regimes']
    offset = regimes_info['offset']
    
    aligned_start = max(0, offset)
    aligned_end = min(len(predictions), len(regimes) + offset)
    
    pred_aligned = predictions[aligned_start:aligned_end]
    actual_aligned = actual_prices[aligned_start:aligned_end]
    regimes_aligned = regimes[aligned_start - offset:aligned_end - offset]
    
    actual_returns = np.diff(actual_aligned) / actual_aligned[:-1]
    
    regime_metrics = {}
    
    for regime_type in ['bull', 'bear', 'sideways']:
        mask = regimes_aligned[:-1] == regime_type
        
        if np.sum(mask) == 0:
            regime_metrics[regime_type] = {
                'count': 0,
                'sharpe': np.nan,
                'max_drawdown': np.nan,
                'sortino': np.nan,
                'calmar': np.nan,
                'mse': np.nan,
                'mae': np.nan
            }
            continue
        
        regime_returns = actual_returns[mask]
        regime_pred = pred_aligned[:-1][mask]
        regime_actual = actual_aligned[:-1][mask]
        
        cumulative = np.cumprod(1 + regime_returns)
        
        mse = np.mean((regime_pred - regime_actual) ** 2)
        mae = np.mean(np.abs(regime_pred - regime_actual))
        
        regime_metrics[regime_type] = {
            'count': np.sum(mask),
            'sharpe': calculate_sharpe_ratio(regime_returns),
            'max_drawdown': calculate_max_drawdown(cumulative),
            'sortino': calculate_sortino_ratio(regime_returns),
            'calmar': calculate_calmar_ratio(cumulative),
            'mse': mse,
            'mae': mae
        }
    
    return regime_metrics
