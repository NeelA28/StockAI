"""The stocks the experiment runs on: roughly the 100 largest US companies.

This is today's list applied to the past, so it leaves out companies that
shrank or failed along the way (survivorship bias). That flatters "did it go
up" results; "did it beat the market" is less affected.
"""

MARKET = "SPY"  # S&P 500 fund, used as "the market"

TICKERS = """
AAPL MSFT NVDA GOOGL AMZN META BRK-B TSLA AVGO LLY JPM V UNH XOM MA COST HD PG JNJ WMT
NFLX ABBV BAC CRM ORCL CVX KO MRK AMD PEP ADBE TMO LIN CSCO ACN MCD WFC ABT IBM GE
PM QCOM TXN INTU DHR CAT VZ AMGN DIS NOW ISRG PFE NEE SPGI RTX CMCSA GS UNP AMAT LOW
T HON AXP BKNG PGR UBER COP BLK TJX MS ETN SYK ELV C VRTX LMT BSX MDT ADP CB
PLD ADI REGN GILD MU BMY DE SBUX LRCX PANW KLAC SO UPS MDLZ CI MO NKE SCHW BA DUK INTC
""".split()
