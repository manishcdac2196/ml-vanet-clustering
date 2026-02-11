import xml.etree.ElementTree as ET
import csv

INPUT_FILE = "../../data/raw/vehicle_output.xml"
OUTPUT_FILE = "../../data/raw/vehicle_output.csv"

tree = ET.parse(INPUT_FILE)
root = tree.getroot()

with open(OUTPUT_FILE, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    
    # header
    writer.writerow(["time", "vehicle_id", "x", "y", "speed", "lane"])

    for timestep in root.findall("timestep"):
        time = timestep.get("time")

        for vehicle in timestep.findall("vehicle"):
            writer.writerow([
                time,
                vehicle.get("id"),
                vehicle.get("x"),
                vehicle.get("y"),
                vehicle.get("speed"),
                vehicle.get("lane")
            ])

print("CSV file generated successfully.")
