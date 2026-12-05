import sys
from connectors.generic_navigator import GenericNavigator, load_portal_configs
from connectors.navigator import strip_html
from connectors.base import SearchCriteria

import logging
logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(name)s %(message)s")

cfg = {c["id"]: c for c in load_portal_configs()}[sys.argv[1]]
crit = SearchCriteria(price_min_pence=20_000_000, price_max_pence=48_000_000,
                      price_buffer_pct=5, postcode_prefixes=["NG"],
                      property_types=["retail"], max_results=5)

pages = GenericNavigator(cfg, delay=1.5).fetch_results_pages(crit)
print(len(pages), "pages")
if pages:
    url, html = pages[0]
    text = strip_html(html)
    print(url, "| stripped chars:", len(text))
    with open("stripped.txt", "w", encoding="utf-8") as f:
        f.write(text)