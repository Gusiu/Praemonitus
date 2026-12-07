"""Console interface: interactive prediction, history, CSV export and batch mode.

Examples:
    python cli.py
    python cli.py --history 10
    python cli.py --export history.csv
    python cli.py --batch runs.csv
"""

import argparse
import csv
import sys

import database
from ml.predictor import FIELD_LABELS, check_field, check_input, load_model, predict


def ask_value(name, ranges, read=input, write=print):
    """Ask for one value until it is valid and return it converted."""
    label = FIELD_LABELS[name]
    if name == "type":
        hint = "L/M/H"
    else:
        hint = f"training range {ranges[name]['min']:g}-{ranges[name]['max']:g}"
    while True:
        value, error = check_field(name, read(f"{label} ({hint}): "))
        if error is None:
            return value
        write(f"  Invalid value - {error}. Try again.")


def format_result(result, record_id):
    """The prediction as text for the console."""
    decision = "FAILURE - stop and inspect the machine" if result["prediction"] else "no failure"
    derived = result["derived"]
    lines = [
        f"Failure probability: {result['probability']:.3f} (threshold {result['threshold']:.3f})",
        f"Decision: {decision}",
        f"Derived: temperature difference {derived['temp_diff_k']:.1f} K, "
        f"power {derived['power_w']:.0f} W, strain {derived['strain_min_nm']:.0f} min*Nm",
    ]
    if result["out_of_range_fields"]:
        labels = ", ".join(FIELD_LABELS[name] for name in result["out_of_range_fields"])
        lines.append(f"WARNING: outside the training data range: {labels}")
    lines.append(f"Model: {result['model_id']}, saved as record {record_id}")
    return "\n".join(lines)


def interactive(model, card, db_path, read=input, write=print):
    """Ask for the six inputs, predict and save the result."""
    values = {name: ask_value(name, card["training_ranges"], read, write) for name in FIELD_LABELS}
    result = predict(model, card, values)
    record_id = database.save_prediction(db_path, result, "cli")
    write(format_result(result, record_id))


def run_batch(model, card, db_path, path, write=print):
    """Predict every row of a CSV file with the six input columns; invalid rows are reported.

    Returns the number of predicted and rejected rows.
    """
    predicted = rejected = 0
    with open(path, newline="", encoding="utf-8-sig") as handle:
        # Line 1 of the file is the header, so the first row is line 2.
        for line_no, row in enumerate(csv.DictReader(handle), start=2):
            values, errors = check_input({name: row.get(name) for name in FIELD_LABELS})
            if errors:
                rejected += 1
                write(f"line {line_no}: rejected - " + "; ".join(errors))
                continue
            result = predict(model, card, values)
            database.save_prediction(db_path, result, "batch")
            predicted += 1
            label = "FAILURE" if result["prediction"] else "no failure"
            flag = " (out of range)" if result["out_of_range_fields"] else ""
            write(f"line {line_no}: p={result['probability']:.3f} -> {label}{flag}")
    write(f"Batch done: {predicted} predicted, {rejected} rejected.")
    return predicted, rejected


def print_history(db_path, limit, write=print):
    """The last `limit` predictions, newest first."""
    rows = database.get_history(db_path, limit)
    if not rows:
        write("No predictions yet.")
    for row in rows:
        decision = "FAILURE" if row["prediction"] else "ok"
        flag = "out-of-range" if row["out_of_range"] else ""
        write(
            f"{row['id']:>5}  {row['created_at']}  {row['source']:<9}  p={row['probability']:.3f}"
            f"  {decision:<7}  {flag}  {row['input_json']}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Praemonitus - machine failure prediction")
    parser.add_argument("--history", type=int, metavar="N", help="show the last N predictions")
    parser.add_argument("--export", metavar="FILE", help="export the prediction history to CSV")
    parser.add_argument("--batch", metavar="FILE", help="predict every row of a CSV file")
    parser.add_argument("--db", metavar="FILE", help="database path (default predictions.db)")
    args = parser.parse_args(argv)
    db_path = args.db or database.DEFAULT_DB_PATH

    if args.history is not None:
        print_history(db_path, args.history)
        return 0
    if args.export:
        count = database.export_csv(db_path, args.export)
        print(f"Exported {count} rows to {args.export}")
        return 0

    model, card = load_model()
    if args.batch:
        _, rejected = run_batch(model, card, db_path, args.batch)
        return 1 if rejected else 0
    try:
        interactive(model, card, db_path)
    except (KeyboardInterrupt, EOFError):
        print()
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
