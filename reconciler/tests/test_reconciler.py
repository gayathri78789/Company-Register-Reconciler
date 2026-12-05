"""Automated test suite for Problem A: The Reconciler."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from reconciler.cli import main as cli_main
from reconciler.evaluator import evaluate_predictions, load_predictions_csv
from reconciler.matcher import Reconciler, reconcile_files
from reconciler.models import ColumnMapping, ReconcileConfig
from reconciler.normalizer import (
    normalize_address,
    normalize_company_name,
    normalize_row,
    parse_date_flexible,
)
from reconciler.schema import InputDataError, read_register_csv


def _write_csv(path: Path, headers: list[str] | None, rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        if headers is not None:
            writer.writerow(headers)
        writer.writerows(rows)
    return path


class TestNormalization(unittest.TestCase):
    def test_company_name_variations_and_unicode(self) -> None:
        c1, _, l1, _, _, _ = normalize_company_name("The Société Générale & Co., Ltd.")
        c2, _, l2, _, _, _ = normalize_company_name("Societe Generale and Company Limited")
        self.assertEqual(c1, "societe generale")
        self.assertEqual(c2, "societe generale")
        self.assertEqual(l1, "ltd")
        self.assertEqual(l2, "ltd")

        c3, _, _, _, _, _ = normalize_company_name("I.B.M. Corp.")
        c4, _, _, _, acr4, _ = normalize_company_name("International Business Machines Corporation")
        self.assertEqual(c3, "ibm")
        self.assertEqual(acr4, "ibm")

    def test_abbreviations(self) -> None:
        c1, _, l1, _, _, _ = normalize_company_name("Apex Intl. Tech. Mfg. Svcs., Inc.")
        c2, _, l2, _, _, _ = normalize_company_name("Apex International Technology Manufacturing Services Incorporated")
        self.assertEqual(c1, c2)
        self.assertEqual(l1, "inc")
        self.assertEqual(l2, "inc")

    def test_address_variations(self) -> None:
        a1 = normalize_address("1200 W. Main St., Ste 400", "Austin", "Texas", "78701-1234", "United States")
        a2 = normalize_address("1200 West Main Street Suite 400", "Austin", "TX", "78701", "USA")
        self.assertEqual(a1[2], "1200")
        self.assertEqual(a2[2], "1200")
        self.assertEqual(a1[4], a2[4])  # postcode prefix 78701
        self.assertEqual(a1[6], a2[6])  # state tx
        self.assertEqual(a1[7], a2[7])  # country usa
        self.assertEqual(a1[1], a2[1])  # addr tokens

    def test_date_formats_and_ambiguity(self) -> None:
        d_iso = parse_date_flexible("2018-04-09")
        d_slash = parse_date_flexible("09/04/2018")  # ambiguous DD/MM vs MM/DD
        d_text = parse_date_flexible("April 9, 2018")
        d_ts = parse_date_flexible("2018-04-09T14:22:00Z")
        d_unambig = parse_date_flexible("25-Dec-2020")

        self.assertEqual(d_iso[0], (2018, 4, 9))
        self.assertEqual(d_text[0], (2018, 4, 9))
        self.assertEqual(d_ts[0], (2018, 4, 9))
        self.assertIn((2018, 4, 9), (d_slash[0], d_slash[1]))
        self.assertEqual(d_unambig[0], (2020, 12, 25))

    def test_missing_values(self) -> None:
        mapping = ColumnMapping(record_id="id", name="name", address="addr", date="dt", reg_number="reg")
        rec = normalize_row(
            0,
            {"id": "A1", "name": "Beacon Labs LLC", "addr": "N/A", "dt": "null", "reg": "-"},
            mapping,
        )
        self.assertEqual(rec.core_name, "beacon labs")
        self.assertEqual(rec.reg_number, "")
        self.assertEqual(rec.address_norm, "")
        self.assertIsNone(rec.date_ymd)


class TestMatchingAndEdgeCases(unittest.TestCase):
    def test_end_to_end_variants_and_similar_but_different(self) -> None:
        headers = ["record_id", "company_name", "registration_number", "address", "city", "state", "postcode", "country", "incorporation_date"]
        rows_a = [
            ["A1", "Apex Intl. Tech. Inc.", "REG-1001", "100 Main St., Ste 200", "Austin", "TX", "78701", "USA", "2015-03-07"],
            ["A2", "Beacon Logistics North Ltd.", "REG-2001", "50 Oak Ave", "Chicago", "IL", "60601", "US", "2012-11-20"],
            ["A3", "Cascade Energy 1 LLC", "", "200 Pine Blvd", "Seattle", "WA", "98101", "USA", "2019-06-01"],
            ["A4", "Meridian Holdings Corp.", "REG-4001", "100 Main Street", "Austin", "TX", "78701", "USA", "2015-03-07"],
            ["A5", "The Horizon Bio-Tech Co., Ltd.", "", "N/A", "", "", "", "", "null"],
        ]
        rows_b = [
            ["B1", "Apex International Technology Incorporated", "REG1001", "100 Main Street Suite 200", "Austin", "Texas", "78701-0001", "United States", "07/03/2015"],
            # Similar but different directional: South vs North + distinct reg_no
            ["B2", "Beacon Logistics South Limited", "REG-2099", "50 Oak Avenue", "Chicago", "IL", "60601", "USA", "2012-11-20"],
            # Similar but different ordinal: 2 vs 1
            ["B3", "Cascade Energy 2 L.L.C.", "", "200 Pine Boulevard", "Seattle", "WA", "98101", "USA", "2019-06-01"],
            # Same registered-agent address & date as A4, completely different company name
            ["B4", "Quantum Robotics Inc.", "REG-4999", "100 Main Street", "Austin", "TX", "78701", "USA", "2015-03-07"],
            # Missing address/date match on normalized name
            ["B5", "Horizon Biotech Company Limited", "", "-", "", "", "", "", ""],
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pa = _write_csv(tmp / "register_a.csv", headers, rows_a)
            pb = _write_csv(tmp / "register_b.csv", headers, rows_b)
            out = tmp / "matches.csv"

            matches, stats = reconcile_files(pa, pb, out, config=ReconcileConfig(threshold=0.78))
            pairs = {(m.id_a, m.id_b) for m in matches}

            self.assertIn(("A1", "B1"), pairs)
            self.assertIn(("A5", "B5"), pairs)
            self.assertNotIn(("A2", "B2"), pairs)
            self.assertNotIn(("A3", "B3"), pairs)
            self.assertNotIn(("A4", "B4"), pairs)
            self.assertEqual(stats.records_a, 5)
            self.assertEqual(stats.records_b, 5)

            # Verify output formatting: strictly 2 columns, no header, LF endings
            raw_text = out.read_text(encoding="utf-8")
            self.assertNotIn("\r\n", raw_text)
            lines = [ln for ln in raw_text.splitlines() if ln]
            self.assertEqual(len(lines), len(pairs))
            for ln in lines:
                cols = ln.split(",")
                self.assertEqual(len(cols), 2)
                self.assertTrue(cols[0].startswith("A"))
                self.assertTrue(cols[1].startswith("B"))

    def test_duplicate_pairs_and_determinism(self) -> None:
        headers = ["id", "name", "address"]
        rows_a = [
            ["A10", "Orion Systems Ltd", "10 Elm Rd"],
            ["A10", "Orion Systems Limited", "10 Elm Road"],  # duplicate ID in register A
            ["A20", "Orion Systems Ltd", "10 Elm Road"],
        ]
        rows_b = [
            ["B10", "Orion Systems Limited", "10 Elm Road"],
            ["B10", "Orion Systems Ltd.", "10 Elm Rd"],  # duplicate ID in register B
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pa = _write_csv(tmp / "a.csv", headers, rows_a)
            pb = _write_csv(tmp / "b.csv", headers, rows_b)
            out1 = tmp / "m1.csv"
            out2 = tmp / "m2.csv"

            reconcile_files(pa, pb, out1)
            reconcile_files(pa, pb, out2)

            txt1 = out1.read_text(encoding="utf-8")
            txt2 = out2.read_text(encoding="utf-8")
            self.assertEqual(txt1, txt2)

            preds = load_predictions_csv(out1)
            self.assertEqual(len(preds), 1)

    def test_invalid_inputs_raise_clear_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with self.assertRaises(InputDataError):
                read_register_csv(tmp / "does_not_exist.csv")

            empty = tmp / "empty.csv"
            empty.write_text("", encoding="utf-8")
            with self.assertRaises(InputDataError):
                read_register_csv(empty)

            bad_schema = _write_csv(tmp / "bad_schema.csv", ["foo", "bar"], [["1", "2"]])
            with self.assertRaises(InputDataError):
                read_register_csv(bad_schema)

            bad_rows = tmp / "bad_rows.csv"
            bad_rows.write_text("id,name\n1,Acme,EXTRA_UNQUOTED\n", encoding="utf-8")
            with self.assertRaises(InputDataError):
                read_register_csv(bad_rows)

    def test_evaluator_two_and_three_column_sample_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            key2 = _write_csv(tmp / "key2.csv", None, [["A1", "B1"], ["A2", "B2"]])
            res2 = evaluate_predictions({("A1", "B1"), ("A2", "B9"), ("A99", "B99")}, key2)
            self.assertEqual(res2.mode, "positive_key")
            self.assertEqual(res2.true_positives, 1)
            self.assertEqual(res2.false_positives, 1)
            self.assertEqual(res2.false_negatives, 1)
            self.assertAlmostEqual(res2.f1, 0.5)

            key3 = _write_csv(
                tmp / "key3.csv",
                ["id_a", "id_b", "label"],
                [["A1", "B1", "1"], ["A2", "B2", "1"], ["A3", "B3", "0"]],
            )
            res3 = evaluate_predictions({("A1", "B1"), ("A3", "B3")}, key3)
            self.assertEqual(res3.mode, "labeled_pairs")
            self.assertEqual(res3.true_positives, 1)
            self.assertEqual(res3.false_positives, 1)
            self.assertEqual(res3.false_negatives, 1)
            self.assertEqual(res3.true_negatives, 0)
            self.assertAlmostEqual(res3.f1, 0.5)

    def test_cli_reconcile_and_evaluate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pa = _write_csv(tmp / "a.csv", ["id", "name"], [["A1", "Vector Robotics Inc"]])
            pb = _write_csv(tmp / "b.csv", ["id", "name"], [["B1", "Vector Robotics Incorporated"]])
            key = _write_csv(tmp / "key.csv", None, [["A1", "B1"]])
            out = tmp / "matches.csv"

            rc1 = cli_main(["reconcile", "--register-a", str(pa), "--register-b", str(pb), "--output", str(out)])
            self.assertEqual(rc1, 0)
            rc2 = cli_main(["evaluate", "--matches", str(out), "--sample-key", str(key)])
            self.assertEqual(rc2, 0)

    def test_typos_reordering_acronyms_and_reg_conflicts(self) -> None:
        headers = ["id", "company_name", "reg_no", "address", "postcode", "date"]
        rows_a = [
            ["A1", "Microsft Corporation", "", "1 Microsoft Way", "98052", "1975-04-04"],
            ["A2", "Alpha Beta Gamma Systems Ltd", "", "10 High St", "EC2N 2DB", "2010-01-15"],
            ["A3", "International Business Machines Corp.", "", "1 New Orchard Rd", "10504", "1911-06-16"],
            ["A4", "ADS", "", "", "", ""],  # uncorroborated acronym only -> stay conservative
            ["A5", "Summit Partners LLC", "REG-11111", "50 Broad St", "10004", "2008-05-01"],
        ]
        rows_b = [
            ["B1", "Microsoft Corp.", "", "1 Microsoft Way", "98052", "04/04/1975"],
            ["B2", "Gamma Alpha Beta Systems Limited", "", "10 High Street", "EC2N 2DB", "15-Jan-2010"],
            ["B3", "IBM", "", "1 New Orchard Road", "10504", "1911-06-16"],
            ["B4", "Acme Dynamic Systems", "", "", "", ""],
            ["B5", "Summit Partners LLC", "REG-99999", "50 Broad Street", "10004", "2008-05-01"],
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pa = _write_csv(tmp / "a.csv", headers, rows_a)
            pb = _write_csv(tmp / "b.csv", headers, rows_b)
            out = tmp / "matches.csv"
            matches, _ = reconcile_files(pa, pb, out)
            pairs = {(m.id_a, m.id_b) for m in matches}

            self.assertIn(("A1", "B1"), pairs)
            self.assertIn(("A2", "B2"), pairs)
            self.assertIn(("A3", "B3"), pairs)
            self.assertNotIn(("A4", "B4"), pairs)
            self.assertNotIn(("A5", "B5"), pairs)

    def test_latin1_and_semicolon_csv_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pa = tmp / "a.csv"
            pb = tmp / "b.csv"
            pa.write_bytes(b"record_id;company_name\nA1;Caf\xe9 Roasters Ltd\n")
            pb.write_bytes(b"record_id;company_name\nB1;Cafe Roasters Limited\n")
            out = tmp / "matches.csv"
            matches, _ = reconcile_files(pa, pb, out)
            self.assertEqual([(m.id_a, m.id_b) for m in matches], [("A1", "B1")])


if __name__ == "__main__":
    unittest.main()
