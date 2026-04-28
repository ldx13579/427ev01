import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from ta.volume import VolumeWeightedAveragePrice
import warnings
warnings.filterwarnings('ignore')


class StockDataLoader:
    def __init__(self, ticker, start_date, end_date, sequence_length=60):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.scaler_close = MinMaxScaler(feature_range=(0, 1))
        self.data = None
        self.features_data = None
        
    def download_data(self):
        print(f"正在下载 {self.ticker} 的股票数据...")
        self.data = yf.download(self.ticker, start=self.start_date, end=self.end_date)
        print(f"数据下载完成，共 {len(self.data)} 条记录")
        return self.data
    
    def calculate_technical_indicators(self):
        if self.data is None:
            raise ValueError("请先下载数据")
        
        df = self.data.copy()
        
        df['SMA_10'] = SMAIndicator(close=df['Close'], window=10).sma_indicator()
        df['SMA_20'] = SMAIndicator(close=df['Close'], window=20).sma_indicator()
        df['SMA_50'] = SMAIndicator(close=df['Close'], window=50).sma_indicator()
        
        df['EMA_10'] = EMAIndicator(close=df['Close'], window=10).ema_indicator()
        df['EMA_20'] = EMAIndicator(close=df['Close'], window=20).ema_indicator()
        
        macd = MACD(close=df['Close'])
        df['MACD'] = macd.macd()
        df['MACD_signal'] = macd.macd_signal()
        df['MACD_diff'] = macd.macd_diff()
        
        df['RSI_14'] = RSIIndicator(close=df['Close'], window=14).rsi()
        
        bollinger = BollingerBands(close=df['Close'], window=20)
        df['BB_hband'] = bollinger.bollinger_hband()
        df['BB_lband'] = bollinger.bollinger_lband()
        df['BB_mband'] = bollinger.bollinger_mavg()
        df['BB_width'] = bollinger.bollinger_wband()
        
        if 'Volume' in df.columns:
            vwap = VolumeWeightedAveragePrice(
                high=df['High'], low=df['Low'], 
                close=df['Close'], volume=df['Volume']
            )
            df['VWAP'] = vwap.volume_weighted_average_price()
            
            df['Volume_Change'] = df['Volume'].pct_change()
        
        df['Close_Change'] = df['Close'].pct_change()
        df['High_Low_Pct'] = (df['High'] - df['Low']) / df['Close']
        df['Close_Open_Pct'] = (df['Close'] - df['Open']) / df['Open']
        
        df = df.dropna()
        
        self.data = df
        return self.data
    
    def prepare_features(self):
        if self.data is None:
            raise ValueError("请先下载数据并计算技术指标")
        
        feature_columns = [
            'Open', 'High', 'Low', 'Close', 'Volume',
            'SMA_10', 'SMA_20', 'SMA_50',
            'EMA_10', 'EMA_20',
            'MACD', 'MACD_signal', 'MACD_diff',
            'RSI_14',
            'BB_hband', 'BB_lband', 'BB_mband', 'BB_width',
            'VWAP',
            'Volume_Change', 'Close_Change',
            'High_Low_Pct', 'Close_Open_Pct'
        ]
        
        available_columns = [col for col in feature_columns if col in self.data.columns]
        
        self.features_data = self.data[available_columns].values
        self.close_prices = self.data['Close'].values.reshape(-1, 1)
        
        return self.features_data
    
    def normalize_data(self):
        if self.features_data is None:
            raise ValueError("请先准备特征数据")
        
        self.scaled_features = self.scaler.fit_transform(self.features_data)
        self.scaled_close = self.scaler_close.fit_transform(self.close_prices)
        
        return self.scaled_features, self.scaled_close
    
    def create_sequences(self):
        if self.scaled_features is None:
            raise ValueError("请先归一化数据")
        
        X, y = [], []
        
        for i in range(self.sequence_length, len(self.scaled_features)):
            X.append(self.scaled_features[i-self.sequence_length:i, :])
            y.append(self.scaled_close[i, 0])
        
        X = np.array(X)
        y = np.array(y)
        
        return X, y
    
    def split_data(self, X, y, train_ratio=0.8, val_ratio=0.1):
        train_size = int(len(X) * train_ratio)
        val_size = int(len(X) * val_ratio)
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        
        X_val = X[train_size:train_size+val_size]
        y_val = y[train_size:train_size+val_size]
        
        X_test = X[train_size+val_size:]
        y_test = y[train_size+val_size:]
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def inverse_transform_close(self, scaled_data):
        return self.scaler_close.inverse_transform(scaled_data.reshape(-1, 1))
    
    def load_and_preprocess(self):
        self.download_data()
        self.calculate_technical_indicators()
        self.prepare_features()
        self.normalize_data()
        X, y = self.create_sequences()
        return self.split_data(X, y)
