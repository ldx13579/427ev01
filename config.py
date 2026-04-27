import os

class Config:
    TICKER = 'AAPL'
    START_DATE = '2018-01-01'
    END_DATE = '2024-01-01'
    SEQUENCE_LENGTH = 60
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    
    LSTM_UNITS = [128, 64, 32]
    DROPOUT_RATE = 0.2
    LEARNING_RATE = 0.001
    EPOCHS = 100
    BATCH_SIZE = 32
    
    OUTPUT_DIR = './results'
    
    USE_MULTI_HEAD_ATTENTION = False
    NUM_ATTENTION_HEADS = 8
    
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key.upper()):
                setattr(self, key.upper(), value)
    
    def to_dict(self):
        return {
            'ticker': self.TICKER,
            'start_date': self.START_DATE,
            'end_date': self.END_DATE,
            'sequence_length': self.SEQUENCE_LENGTH,
            'train_ratio': self.TRAIN_RATIO,
            'val_ratio': self.VAL_RATIO,
            'lstm_units': self.LSTM_UNITS,
            'dropout_rate': self.DROPOUT_RATE,
            'learning_rate': self.LEARNING_RATE,
            'epochs': self.EPOCHS,
            'batch_size': self.BATCH_SIZE,
            'output_dir': self.OUTPUT_DIR,
            'use_multi_head_attention': self.USE_MULTI_HEAD_ATTENTION,
            'num_attention_heads': self.NUM_ATTENTION_HEADS
        }
