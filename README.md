I built AgnelloTrades, an educational stock forecasting app powered by Google Research’s TimesFM model. Users can enter a ticker, generate short-term forecasts with uncertainty bands, and run backtests that hide recent trading days to compare TimesFM’s predictions against actual market outcomes. I also added a naive baseline so users can see whether the model performs better than simply carrying forward the last known price.

The app emphasizes uncertainty and model evaluation rather than trading advice. It is designed as a research tool for learning how time-series foundation models behave on noisy financial data.

## Screenshots

### Forecast View
![Forecast View](screenshots/forecast.png)

### Backtest Mode
![Backtest Mode](screenshots/backtest.png)


