from pathlib import Path
import numpy as np
import pandas as pd

def kepler_df(TLEFile: str, CSVFile: str = None):
    """
    Generates pandas dataframe from CelesTrak TLE data .txt file.
    
    If desired, UCS Satellite Database .csv file can also be attached. 
    Uses CelesTrak as master database and grabs any associated 
    Launch Masses from UCS Database if matching name. 

    returns dataframe generated and number of satellites in frame.
    
    :param TLEFile: file name of TLE data. Must be in same directory.
    :type TLEFile: str
    :param CSVFile: file name of UCS file. Must be in same directory.
    :type CSVFile: str
    """

    BASE_DIR = Path(__file__).resolve().parent

    tle_input_path = BASE_DIR / TLEFile

    with open(tle_input_path, "r") as f:
        lines = [line.rstrip() for line in f]

    num_entries = int(len(lines) / 3)

    # add error handling here

    # Pre-Allocating Arrays for TLE Parsing
    names = np.empty(num_entries, dtype=object)
    norad_ids = np.empty(num_entries, dtype=int)
    inclinations = np.empty(num_entries, dtype=float)
    raans = np.empty(num_entries, dtype=float)
    eccentricities = np.empty(num_entries, dtype=float)
    aops = np.empty(num_entries, dtype=float)
    mean_anomalies = np.empty(num_entries, dtype=float)
    mean_motions = np.empty(num_entries, dtype=float)

    i = 0
    entry_idx = 0

    # Loop through TLE File and add data to empty numpy arrays

    while i < len(lines) - 2:

        name = lines[i]
        line2 = lines[i + 2]

        norad_id = line2[2:7].strip()
        inclination = line2[8:16].strip()
        raan = line2[17:25].strip()
        eccentricity = line2[26:33].strip()
        aop = line2[34:42].strip()
        mean_anomaly = line2[43:51].strip()
        mean_motion = line2[52:63].strip()

        
        names[entry_idx] = name
        norad_ids[entry_idx] = norad_id
        inclinations[entry_idx] = inclination
        raans[entry_idx] = raan
        eccentricities[entry_idx] = string_to_float_leading_zeros(eccentricity)
        aops[entry_idx] = aop
        mean_anomalies[entry_idx] = mean_anomaly
        mean_motions[entry_idx] = mean_motion

        i += 3
        entry_idx += 1


    # Create Dataframe from numpy arrays

    df = pd.DataFrame({
        "Name": names,
        "Norad ID": norad_ids,
        "Inclination": inclinations,
        "RAAN": raans,
        "Eccentricity": eccentricities,
        "AOP": aops,
        "Mean Anomaly": mean_anomalies,
        "Mean Motion": mean_motions
    })

    if CSVFile != None:

        csv_input_path = BASE_DIR / CSVFile

        # Read UCS CSV file and merge with TLE dataframe if matching name

        csv_df = pd.read_csv(csv_input_path)

        df = df.merge(
            csv_df[["NORAD Number", "Launch Mass"]],
            left_on="Norad ID",
            right_on="NORAD Number",
            how="left"
        )

        df = df.drop(columns=["NORAD Number"])

        print(df.head())
        print(f"Matched {df['Launch Mass'].notna().sum()} entries")

        df = df[df['Launch Mass'].notna()]  # Remove NaN/None
        df = df[df['Launch Mass'] != '']     # Remove empty strings (if applicable)

        print(f"Kept {len(df)} entries with valid Launch Mass data")

        return df, num_entries
    
    else:

        return df, num_entries
    

def string_to_float_leading_zeros(value):
    """
    Function to convert string representing decimal with leading zeros
    into float:

    str = 0006703 converted to float = 0.0006703
    
    :param value: string to be converted
    """
    
    if value.strip() == '' or int(value) == 0:
        return 0.0
    
    leading_zeros = len(value) - len(value.lstrip('0'))

    return float(value) * (10 ** -leading_zeros)

def tle_dictionary(TLEFile: str):

    BASE_DIR = Path(__file__).resolve().parent

    tle_input_path = BASE_DIR / TLEFile

    with open(tle_input_path, "r") as f:
        lines = [line.rstrip() for line in f]

    num_entries = int(len(lines) / 3)

    tle_lines = {}
    for i in range(0, len(lines), 3):
        name = lines[i].strip()
        line1 = lines[i+1]
        line2 = lines[i+2]
        tle_lines[name] = (line1, line2)

    return tle_lines, num_entries