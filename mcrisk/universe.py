"""Stock menu shown in the app, grouped by category. Edit freely: any Yahoo ticker works.
Keep each ticker in only one category, so un-selecting it in its tab removes it from the basket."""

CATEGORY_ICONS = {
    "Technology": "💻", "Hot / AI & momentum": "🔥", "Finance": "🏦", "Healthcare": "🩺",
    "Consumer": "🛒", "Energy & Industrials": "⚡", "Index ETFs": "📊", "Bonds & Gold (defensive)": "🛡️",
}

CATEGORIES = {
    "Technology": {
        "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Alphabet (Google)",
        "META": "Meta Platforms", "AMZN": "Amazon", "ORCL": "Oracle", "CRM": "Salesforce",
        "ADBE": "Adobe", "CSCO": "Cisco", "IBM": "IBM", "INTC": "Intel", "QCOM": "Qualcomm",
    },
    "Hot / AI & momentum": {
        "NVDA": "NVIDIA", "PLTR": "Palantir", "AMD": "AMD", "AVGO": "Broadcom", "TSLA": "Tesla",
        "NFLX": "Netflix", "CRWD": "CrowdStrike", "COIN": "Coinbase", "ARM": "Arm Holdings",
        "SMCI": "Super Micro Computer",
    },
    "Finance": {
        "JPM": "JPMorgan Chase", "BAC": "Bank of America", "GS": "Goldman Sachs",
        "MS": "Morgan Stanley", "WFC": "Wells Fargo", "C": "Citigroup", "V": "Visa",
        "MA": "Mastercard", "AXP": "American Express", "BRK-B": "Berkshire Hathaway",
    },
    "Healthcare": {
        "LLY": "Eli Lilly", "UNH": "UnitedHealth", "JNJ": "Johnson & Johnson", "ABBV": "AbbVie",
        "MRK": "Merck", "PFE": "Pfizer", "TMO": "Thermo Fisher", "ISRG": "Intuitive Surgical",
    },
    "Consumer": {
        "WMT": "Walmart", "COST": "Costco", "KO": "Coca-Cola", "PEP": "PepsiCo",
        "PG": "Procter & Gamble", "MCD": "McDonald's", "NKE": "Nike", "SBUX": "Starbucks",
        "HD": "Home Depot", "DIS": "Disney",
    },
    "Energy & Industrials": {
        "XOM": "ExxonMobil", "CVX": "Chevron", "COP": "ConocoPhillips", "CAT": "Caterpillar",
        "GE": "GE Aerospace", "HON": "Honeywell", "BA": "Boeing", "UPS": "UPS",
    },
    "Index ETFs": {
        "SPY": "S&P 500", "QQQ": "Nasdaq-100", "VTI": "Total US Market", "DIA": "Dow Jones 30",
        "IWM": "Russell 2000 small caps", "VXUS": "International stocks", "EEM": "Emerging markets",
    },
    "Bonds & Gold (defensive)": {
        "BND": "Total US Bond Market", "TLT": "20+ Year Treasuries", "IEF": "7-10 Year Treasuries",
        "SHY": "1-3 Year Treasuries", "GLD": "Gold", "SLV": "Silver",
    },
}

NAMES = {t: n for cat in CATEGORIES.values() for t, n in cat.items()}


def label(ticker):
    return f"{ticker} · {NAMES[ticker]}" if ticker in NAMES else ticker
