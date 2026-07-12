import sqlite3
conn = sqlite3.connect('data/properties.db')
conn.row_factory = sqlite3.Row

run_id = conn.execute(
    "SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1"
).fetchone()['run_id']

rows = conn.execute("""
    SELECT r.title, ex.tenure_type, ex.tenant_name, ex.passing_rent_pa,
           ex.location_type, ex.vat_elected, ex.extraction_confidence, ex.t3_notes
    FROM extracted_data ex
    JOIN raw_listings r ON ex.listing_id = r.listing_id
    WHERE ex.run_id = ?
""", (run_id,)).fetchall()

for r in rows:
    print(f"{r['title'][:40]}")
    print(f"  tenure={r['tenure_type']} tenant={r['tenant_name']} rent={r['passing_rent_pa']}")
    print(f"  location={r['location_type']} vat={r['vat_elected']} confidence={r['extraction_confidence']}")
    print(f"  notes={r['t3_notes']}")
    print()

conn.close()