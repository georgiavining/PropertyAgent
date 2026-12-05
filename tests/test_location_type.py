"""
location_type: a mention of the city centre that only gives a distance or
direction to it ("2 miles northwest of Nottingham city centre") does not make
a listing city_centre, while "in Nottingham city centre" and "heart of the city
centre" still do. Covers the keyword check, the check on the model's answer,
the prompt and the report. Uses saved Rightmove page text; the model is a
fake and the network is blocked.
"""

import unittest

from pipeline.extract import (
    EXTRACTION_PROMPT, MODEL_FAILED, extract_listing,
    _centre_mentions, _guard_location_type, _keyword_location_type,
)
from pipeline.report import write_report
from utils.db import create_run, get_shortlist
from tests.helpers import FakeLLM, block_network, fixture_text, llm_response
from tests.test_t3_model_failure import CRITERIA, TempDbTestCase, raw

# Wording that gives a distance or direction to the centre: not city_centre
AWAY = [
    "The property is located approximately 2 miles northwest of Nottingham city centre.",
    "Situated within Radford approximately 1.5 miles north west from Nottingham City Centre.",
    "The unit is 0.8 km to the city centre.",
    "The shop lies north of the city centre on the A60.",
    "Prominent position on Mansfield Road, within easy walking distance of Nottingham City Centre.",
    "The location is within close proximity of Nottingham City Centre, "
    "which lies approximately 1 mile to the north.",
    "Nottingham city centre is easily accessible by foot, cycle, & public transport.",
    "Guests benefit from the property's proximity to Nottingham city centre.",
    "Guests have easy access to the city centre's retail and cultural amenities.",
    "A 10 minute walk from the town centre.",
    "Located 500 metres from Derby city centre.",
    "Close to the city center.",
]

# Wording that puts the property in the centre: city_centre
IN = [
    "Retail unit in Nottingham city centre.",
    "Eldon Chambers in the heart of the city centre.",
    "Eldon Chambers is in the heart of Nottingham City Centre.",
    "Well positioned in the City Centre just off the main Market Square.",
    "Nottingham City Centre location",
    "The property sits within the city centre, close to the Victoria Centre.",
    "Busy Town Centre location.",
]


def run_extract(text, llm, listing_id="t"):
    listing = {"listing_id": listing_id, "url": f"https://example.invalid/{listing_id}",
               "title": "", "description": text, "brochure_url": None, "is_auction": 0}
    return extract_listing(listing, llm, "fake-model", "unused-brochures-dir",
                           "test-agent", request_delay=0, criteria=CRITERIA)


class KeywordCheckTests(unittest.TestCase):

    def test_distance_and_direction_do_not_count(self):
        for text in AWAY:
            with self.subTest(text=text):
                in_centre, away = _centre_mentions(text)
                self.assertEqual(in_centre, [])
                self.assertEqual(len(away), 1)
                self.assertNotEqual(_keyword_location_type(text), "city_centre")

    def test_in_the_centre_counts(self):
        for text in IN:
            with self.subTest(text=text):
                self.assertTrue(_centre_mentions(text)[0])
                self.assertEqual(_keyword_location_type(text), "city_centre")

    def test_in_centre_mention_wins_over_distance_mention(self):
        text = ("Shop in Nottingham city centre. The station is 0.5 miles from "
                "the city centre.")
        self.assertEqual(_keyword_location_type(text), "city_centre")

    def test_decimal_distance_is_not_a_sentence_end(self):
        text = "Approximately 1.5 miles from the town centre."
        self.assertEqual(_centre_mentions(text), ([], [text.rstrip(".")]))

    def test_rightmove_high_street_retail_label_does_not_count(self):
        text = ("High street retail for sale in Unit 1, Meadow Lane, Nottingham\n"
                "Primary use\nHigh street retail\nHigh street retail property for sale\n")
        self.assertIsNone(_keyword_location_type(text))

    def test_high_street_wording_still_counts(self):
        text = "A prime high street retail pitch close to the Market Square."
        self.assertEqual(_keyword_location_type(text), "city_centre")

    def test_other_location_keywords_used_when_centre_is_only_a_distance(self):
        text = fixture_text("rightmove_listing_89793087.txt")   # "a parade of three retail units"
        self.assertEqual(_keyword_location_type(text), "suburban_parade")


class RealPageTests(unittest.TestCase):
    """Location wording from saved Rightmove pages (data/html, 2026-12-05)."""

    def test_alfreton_road_is_not_city_centre(self):
        # "proximity to Nottingham city centre", "easy access to the city centre's retail"
        text = fixture_text("rightmove_listing_166841597_excerpt.txt")
        in_centre, away = _centre_mentions(text)
        self.assertEqual(in_centre, [])
        self.assertEqual(len(away), 2)
        self.assertNotEqual(_keyword_location_type(text), "city_centre")

    def test_meadow_lane_is_not_city_centre(self):
        # "Nottingham City Centre, which lies approximately 1 mile to the north",
        # plus Rightmove's "High street retail" label
        text = fixture_text("rightmove_listing_773404246933921_excerpt.txt")
        in_centre, away = _centre_mentions(text)
        self.assertEqual(in_centre, [])
        self.assertEqual(len(away), 2)
        self.assertIsNone(_keyword_location_type(text))

    def test_commodore_court_is_not_city_centre(self):
        text = fixture_text("rightmove_listing_89793087.txt")
        self.assertEqual(_centre_mentions(text)[0], [])

    def test_newcastle_chambers_is_city_centre(self):
        text = fixture_text("rightmove_listing_161259788_excerpt.txt")
        self.assertEqual(_keyword_location_type(text), "city_centre")

    def test_eldon_chambers_is_city_centre(self):
        text = fixture_text("eldon_chambers_card.txt")
        self.assertEqual(_keyword_location_type(text), "city_centre")


class ModelAnswerCheckTests(unittest.TestCase):

    def setUp(self):
        block_network(self)

    def test_model_city_centre_on_meadow_lane_becomes_unknown(self):
        text = fixture_text("rightmove_listing_773404246933921_excerpt.txt")
        status, data = run_extract(text, FakeLLM(llm_response(location_type="city_centre")))

        self.assertEqual(status, "pass")
        self.assertEqual(data["location_type"], "unknown")
        self.assertIn("only gives the distance or direction", data["location_override"])
        self.assertIn("1 mile to the north", data["location_override"])
        self.assertIn("Location changed from city_centre to unknown", data["t3_notes"])
        self.assertNotIn("CHECK LOCATION", data["t3_notes"])

    def test_model_city_centre_on_alfreton_road_becomes_unknown(self):
        text = fixture_text("rightmove_listing_166841597_excerpt.txt")
        _, data = run_extract(text, FakeLLM(llm_response(location_type="city_centre")))
        self.assertEqual(data["location_type"], "unknown")
        self.assertIn("proximity to Nottingham city centre", data["location_override"])

    def test_model_city_centre_kept_when_text_says_in_the_centre(self):
        for name in ["eldon_chambers_card.txt", "rightmove_listing_161259788_excerpt.txt"]:
            with self.subTest(fixture=name):
                _, data = run_extract(fixture_text(name),
                                      FakeLLM(llm_response(location_type="city_centre")))
                self.assertEqual(data["location_type"], "city_centre")
                self.assertNotIn("location_override", data)
                self.assertIn("CHECK LOCATION", data["t3_notes"])

    def test_model_city_centre_kept_when_text_never_mentions_a_centre(self):
        data = {"location_type": "city_centre"}
        _guard_location_type(data, "Shop on Angel Row, Nottingham NG1.")
        self.assertEqual(data["location_type"], "city_centre")

    def test_model_city_centre_kept_with_prime_retail_wording(self):
        data = {"location_type": "city_centre"}
        _guard_location_type(data, "Prime retail pitch, 200 metres from the city centre.")
        self.assertEqual(data["location_type"], "city_centre")

    def test_other_model_answers_untouched(self):
        text = fixture_text("rightmove_listing_773404246933921_excerpt.txt")
        _, data = run_extract(text, FakeLLM(llm_response(location_type="out_of_town")))
        self.assertEqual(data["location_type"], "out_of_town")
        self.assertNotIn("location_override", data)

    def test_failed_model_call_keeps_no_city_centre_from_keywords(self):
        class Broken:
            def extract(self, prompt, model):
                raise ConnectionError("API unreachable")
        text = fixture_text("rightmove_listing_773404246933921_excerpt.txt")
        with self.assertLogs("pipeline.extract", level="ERROR"):
            status, data = run_extract(text, Broken())
        self.assertEqual(status, MODEL_FAILED)
        self.assertNotEqual(data.get("location_type"), "city_centre")

    def test_prompt_explains_distance_wording(self):
        llm = FakeLLM(llm_response(location_type="unknown"))
        run_extract(fixture_text("rightmove_listing_773404246933921_excerpt.txt"), llm)
        prompt = llm.prompts[0]
        for phrase in ["puts the property itself in a city or",
                       "2 miles northwest of the city centre", "within walking distance of",
                       "High street retail"]:
            self.assertIn(phrase, prompt)
        self.assertIn("in the heart of the city", EXTRACTION_PROMPT)


class ReportTests(TempDbTestCase):

    def setUp(self):
        super().setUp()
        block_network(self)
        self.run_id = create_run(self.db)

    def report_for(self, fixture):
        text = fixture_text(fixture)
        _, data = run_extract(text, FakeLLM(llm_response(
            location_type="city_centre", passing_rent_pa=40_000, tenant_name="Tenant Ltd")))
        lid = self.to_tier3(self.run_id, raw(description=text), "pass", extracted=data,
                            enriched={"residential_value_psf": 400})
        self.tier4(self.run_id)
        shortlist = get_shortlist(self.db, self.run_id)
        path = write_report(shortlist, self.run_id, {}, str(self.tmpdir / "reports"))
        return lid, shortlist, path.read_text(encoding="utf-8")

    def test_report_shows_why_location_was_changed(self):
        lid, shortlist, text = self.report_for("rightmove_listing_773404246933921_excerpt.txt")
        self.assertEqual([p["listing_id"] for p in shortlist], [lid])
        row = next(l for l in text.splitlines() if l.startswith("| Location type |"))
        self.assertIn("Unknown", row)
        self.assertIn("changed by code check from City Centre", row)
        self.assertIn("1 mile to the north", row)
        self.assertEqual(row.count("|"), 3)   # reason doesn't break the table

    def test_report_unchanged_when_location_not_changed(self):
        lid, shortlist, text = self.report_for("rightmove_listing_161259788_excerpt.txt")
        # Stays city_centre: manual check, with the plain location row
        self.assertEqual(shortlist[0]["recommendation"], "manual_check")
        self.assertIsNone(shortlist[0]["location_override"])
        self.assertIn("| Location type | City Centre |", text)
        self.assertNotIn("changed by code check", text)

if __name__ == "__main__":
    unittest.main()
