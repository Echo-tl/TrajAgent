"""Prepare taxi stop sequences from Porto TAXI_ID,TIMESTAMP,POLYLINE,NUM_POINT."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def project(point):
    lon, lat = point
    return ((lon + 8.62) * 111195 * math.cos(math.radians(41.15)), (lat - 41.15) * 111195)


def prepare(source, output):
    rides = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            count = int(row["NUM_POINT"])
            if count < 2:
                continue
            line = row["POLYLINE"].strip()
            start = project(json.loads(line[1:line.index("]") + 1]))
            end = project(json.loads(line[line.rindex("["):-1]))
            timestamp = int(row["TIMESTAMP"])
            rides[row["TAXI_ID"]].append((timestamp, timestamp + 15 * (count - 1), start, end))
    sequences = defaultdict(list)
    for taxi, trips in rides.items():
        trips.sort()
        for previous, current in zip(trips, trips[1:]):
            arrival, departure = previous[1], current[0]
            x, y = previous[3]
            if (180 <= departure - arrival <= 14400 and math.dist((x, y), current[2]) <= 200
                    and abs(x) < 30000 and abs(y) < 30000 and arrival // 86400 == departure // 86400):
                sequences[arrival // 86400, taxi].append((x, y, arrival, departure))
    days = sorted({day for day, taxi in sequences})
    val_day, test_day = days[len(days) * 8 // 10], days[len(days) * 9 // 10]
    output.mkdir(parents=True, exist_ok=True)
    for split, low, high in (("train", days[0], val_day), ("val", val_day, test_day),
                             ("test", test_day, days[-1] + 1)):
        count = visits = 0
        with (output / f"{split}.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sequence_id", "region_id", "x", "y", "arrival_time", "departure_time"])
            for (day, taxi), stops in sorted(sequences.items()):
                if not low <= day < high or len(stops) < 2:
                    continue
                count += 1
                for x, y, arrival, departure in stops:
                    writer.writerow([f"{day}-{taxi}", f"{int(x//500)}_{int(y//500)}",
                                     round(x, 2), round(y, 2), arrival, departure])
                    visits += 1
        print(split, count, visits, low, high)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
