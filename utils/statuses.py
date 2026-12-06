"""
Status values stored in the database, kept in a module with no third-party
imports so the report and the dashboard can use them without loading the
model clients or PDF libraries.
"""

# t3_status for a listing whose model call failed or gave nothing usable.
# Code checks still ran; Tier 4 sends it to manual check (or rejects it).
MODEL_FAILED = "model_failed"

# t4_status for a listing whose narrative could not be generated.
NARRATIVE_FAILED = "narrative_failed"
