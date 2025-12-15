import csv


input_csv = "<Path to classified training-data folder/inferred.csv"                 #TODO: Input correct path

accession_numbers = set() 


with open(input_csv, newline="", encoding="utf-8") as csvfile:
    reader = csv.DictReader(csvfile)
    
    # Get all column names that are considered anomalies
    all_columns = reader.fieldnames
    non_anomaly_columns = {"AccessionNo", "report_text"}
    anomaly_columns = [col for col in all_columns if col not in non_anomaly_columns]

    for row in reader:
        # Check if any anomaly is present (== 1.0)
        if any(row.get(anom) and float(row[anom]) == 1.0 for anom in anomaly_columns):
            accession_numbers.add(row["AccessionNo"])

# Save to a text file
output_txt = "<output-file path (.txt)>"                                            #TODO: Input correct path
with open(output_txt, "w", encoding="utf-8") as f:
    for acc_no in sorted(accession_numbers):
        f.write(acc_no + "\n")

print("Number of accession numbers with any anomaly present:", len(accession_numbers))
