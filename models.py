import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, Attention, 
    Multiply, Concatenate, Layer, GlobalAveragePooling1D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


class AttentionLayer(Layer):
    def __init__(self, return_attention_weights=False, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.return_attention_weights = return_attention_weights
        
    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], 1),
            initializer='glorot_uniform',
            trainable=True,
            name='attention_weights'
        )
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, inputs, training=False):
        e = tf.matmul(inputs, self.W)
        e = tf.squeeze(e, axis=-1)
        alpha = tf.nn.softmax(e, axis=-1)
        alpha = tf.expand_dims(alpha, axis=-1)
        
        output = inputs * alpha
        output = tf.reduce_sum(output, axis=1)
        
        if self.return_attention_weights:
            return output, alpha
        return output
    
    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        config.update({
            'return_attention_weights': self.return_attention_weights
        })
        return config


class MultiHeadAttentionLayer(Layer):
    def __init__(self, num_heads=8, key_dim=64, **kwargs):
        super(MultiHeadAttentionLayer, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        
    def build(self, input_shape):
        self.dense_q = Dense(self.key_dim)
        self.dense_k = Dense(self.key_dim)
        self.dense_v = Dense(self.key_dim)
        self.dense_output = Dense(input_shape[-1])
        super(MultiHeadAttentionLayer, self).build(input_shape)
    
    def split_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.key_dim // self.num_heads))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def call(self, inputs, training=False):
        batch_size = tf.shape(inputs)[0]
        
        q = self.dense_q(inputs)
        k = self.dense_k(inputs)
        v = self.dense_v(inputs)
        
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
        
        matmul_qk = tf.matmul(q, k, transpose_b=True)
        dk = tf.cast(tf.shape(k)[-1], tf.float32)
        scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
        
        attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
        output = tf.matmul(attention_weights, v)
        
        output = tf.transpose(output, perm=[0, 2, 1, 3])
        output = tf.reshape(output, (batch_size, -1, self.key_dim))
        
        output = self.dense_output(output)
        
        return output
    
    def get_config(self):
        config = super(MultiHeadAttentionLayer, self).get_config()
        config.update({
            'num_heads': self.num_heads,
            'key_dim': self.key_dim
        })
        return config


def build_basic_lstm_model(sequence_length, num_features, lstm_units=[128, 64, 32], 
                            dropout_rate=0.2, learning_rate=0.001):
    inputs = Input(shape=(sequence_length, num_features))
    
    x = LSTM(units=lstm_units[0], return_sequences=True)(inputs)
    x = Dropout(dropout_rate)(x)
    
    for units in lstm_units[1:-1]:
        x = LSTM(units=units, return_sequences=True)(x)
        x = Dropout(dropout_rate)(x)
    
    x = LSTM(units=lstm_units[-1], return_sequences=False)(x)
    x = Dropout(dropout_rate)(x)
    
    x = Dense(units=32, activation='relu')(x)
    x = Dropout(dropout_rate)(x)
    
    outputs = Dense(units=1, activation='linear')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=['mae'])
    
    return model


def build_attention_lstm_model(sequence_length, num_features, lstm_units=[128, 64, 32], 
                                 dropout_rate=0.2, learning_rate=0.001, 
                                 use_multi_head=False, num_heads=8):
    inputs = Input(shape=(sequence_length, num_features))
    
    x = LSTM(units=lstm_units[0], return_sequences=True)(inputs)
    x = Dropout(dropout_rate)(x)
    
    for units in lstm_units[1:]:
        x = LSTM(units=units, return_sequences=True)(x)
        x = Dropout(dropout_rate)(x)
    
    if use_multi_head:
        attention = MultiHeadAttentionLayer(num_heads=num_heads, key_dim=lstm_units[-1])(x)
        x = GlobalAveragePooling1D()(attention)
    else:
        x = AttentionLayer()(x)
    
    x = Dense(units=64, activation='relu')(x)
    x = Dropout(dropout_rate)(x)
    
    x = Dense(units=32, activation='relu')(x)
    x = Dropout(dropout_rate)(x)
    
    outputs = Dense(units=1, activation='linear')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=['mae'])
    
    return model


def build_attention_lstm_with_weights_model(sequence_length, num_features, 
                                              lstm_units=[128, 64, 32], 
                                              dropout_rate=0.2, learning_rate=0.001):
    inputs = Input(shape=(sequence_length, num_features))
    
    x = LSTM(units=lstm_units[0], return_sequences=True)(inputs)
    x = Dropout(dropout_rate)(x)
    
    for units in lstm_units[1:]:
        x = LSTM(units=units, return_sequences=True)(x)
        x = Dropout(dropout_rate)(x)
    
    attention_layer = AttentionLayer(return_attention_weights=True)
    x, attention_weights = attention_layer(x)
    
    x = Dense(units=64, activation='relu')(x)
    x = Dropout(dropout_rate)(x)
    
    x = Dense(units=32, activation='relu')(x)
    x = Dropout(dropout_rate)(x)
    
    outputs = Dense(units=1, activation='linear')(x)
    
    model = Model(inputs=inputs, outputs=[outputs, attention_weights])
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=['mean_squared_error', None], metrics=['mae'])
    
    return model


def get_callbacks(model_path='best_model.h5', patience=10, reduce_lr_patience=5):
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=patience,
        verbose=1,
        restore_best_weights=True
    )
    
    model_checkpoint = ModelCheckpoint(
        filepath=model_path,
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=reduce_lr_patience,
        min_lr=1e-7,
        verbose=1
    )
    
    return [early_stopping, model_checkpoint, reduce_lr]
