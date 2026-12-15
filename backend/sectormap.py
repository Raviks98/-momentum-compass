"""One sector name per stock.

NSE's list and Yahoo describe sectors with different names ("Information Technology" vs "Information Technology
Services" / "Software - Application"). This turns both into the same set of sector names so a sector never shows up
twice. Names that match nothing are kept as they are, so no stock is lost. Edit RULES to change how things are grouped.
"""

NAMES = {
    "Automobile and Auto Components", "Capital Goods", "Chemicals", "Construction", "Construction Materials",
    "Consumer Durables", "Consumer Services", "Diversified", "Fast Moving Consumer Goods", "Financial Services",
    "Forest Materials", "Healthcare", "Information Technology", "Media Entertainment & Publication",
    "Metals & Mining", "Oil Gas & Consumable Fuels", "Power", "Realty", "Services", "Telecommunication", "Textiles",
}

# first rule whose keyword is found in the lower-cased name wins
RULES = [
    ("Healthcare", ["pharmaceutical", "drug", "biotech", "health", "medical", "diagnostic", "hospital"]),
    ("Financial Services", ["bank", "credit services", "asset management", "capital markets", "insurance", "mortgage",
                            "financial", "shell compan"]),
    ("Oil Gas & Consumable Fuels", ["oil", "gas", "coal", "petroleum"]),
    ("Capital Goods", ["solar", "machinery", "electrical equipment", "aerospace", "defense", "industrial distribution",
                       "electronic components", "scientific & technical", "tools & accessories", "pollution",
                       "metal fabrication"]),
    ("Information Technology", ["software", "information technology", "it services", "computer hardware",
                                "semiconductor", "computer distribution"]),
    ("Telecommunication", ["telecom", "wireless", "communication equipment"]),
    ("Media Entertainment & Publication", ["broadcasting", "entertainment", "publishing", "advertising", "gaming",
                                           "internet content", "media"]),
    ("Automobile and Auto Components", ["auto", "recreational vehicles"]),
    ("Metals & Mining", ["steel", "aluminum", "copper", "metals", "mining", "gold", "silver", "uranium"]),
    ("Chemicals", ["chemical", "agricultural inputs", "fertilizer"]),
    ("Realty", ["real estate", "realty", "residential construction"]),
    ("Construction Materials", ["building materials", "building products", "cement", "construction materials"]),
    ("Construction", ["engineering & construction", "infrastructure", "construction"]),
    ("Power", ["utilities", "power", "electric"]),
    ("Textiles", ["textile", "apparel manufacturing", "leather"]),
    ("Consumer Durables", ["furnishings", "appliances", "consumer electronics", "footwear", "luxury", "durables"]),
    ("Fast Moving Consumer Goods", ["packaged foods", "beverages", "tobacco", "household", "confectioners",
                                    "farm products", "food distribution", "fast moving"]),
    ("Forest Materials", ["paper", "packaging", "lumber", "forest"]),
    ("Diversified", ["conglomerate", "diversified"]),
    ("Consumer Services", ["retail", "lodging", "restaurants", "travel services", "resorts", "casinos", "leisure",
                           "gambling", "education", "personal services", "consumer services", "grocery",
                           "department stores", "discount stores"]),
    ("Services", ["airlines", "airport", "railroads", "trucking", "marine shipping", "freight", "logistics",
                  "waste", "business services", "business equipment", "consulting", "staffing", "rental", "security & protection",
                  "services"]),
]


# Fine detail: Yahoo's own industry names are kept. Only NSE names that clearly mean the same as one Yahoo
# industry are renamed to it, so the same sector never shows up twice. Other NSE names stay until Yahoo's
# own name has been looked up for the stock (a few scans).
SAME = {
    "Information Technology": "Information Technology Services",
    "Realty": "Real Estate - Development",
    "Textiles": "Textile Manufacturing",
    "Construction Materials": "Building Materials",
}
MODE = "fine"


def set_mode(m):
    global MODE
    MODE = "broad" if m == "broad" else "fine"


def canon(name):
    if not name:
        return name
    if MODE == "fine":
        return SAME.get(name, name)
    if name in NAMES:
        return name
    low = name.lower()
    for out, keys in RULES:
        if any(k in low for k in keys):
            return out
    return name


def broad_name(name):
    """NSE-style broad sector for any name, whatever the display mode is (used for the Broad view toggle)."""
    if not name:
        return name
    if name in NAMES:
        return name
    low = name.lower()
    for out, keys in RULES:
        if any(k in low for k in keys):
            return out
    return name
