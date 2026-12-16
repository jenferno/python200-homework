import os
from pathlib import Path
from urllib.parse import urlparse
from weather_model.weather_model.classifier import WeatherClassifier
from prefect import task, flow
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI

# Video : https://youtu.be/ENSHWucO-dw

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# Load environment variables from the repository's root .env file
load_dotenv(PROJECT_ROOT / ".env", override=True)

# Retrieve Supabase credentials
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")

if not supabase_url or not supabase_key:
    raise ValueError("Missing SUPABASE_URL or SUPABASE_KEY in .env")

# Check the URL before creating the client
parsed_url = urlparse(supabase_url)
print("Supabase URL:", supabase_url)
print("URL path:", repr(parsed_url.path))

supabase = create_client(supabase_url, supabase_key)

# Check whether the OpenAI key is available
openai_api_key = os.getenv("OPENAI_API_KEY")
print("OpenAI API key loaded:", bool(openai_api_key))

openai_client = OpenAI(api_key=openai_api_key) if openai_api_key else None

# Load the trained ML classifier
classifier = WeatherClassifier(
    str(BASE_DIR / "models" / "weather_classifier.pkl")
)

from urllib.parse import urlparse

parsed_url = urlparse(supabase_url)

print("URL path:", repr(parsed_url.path))

# Test Supabase connection
response = (
    supabase.table("weather_raw")
    .select("date")
    .limit(1)
    .execute()
)

print("Supabase connection successful!")
print(f"Records retrieved: {len(response.data)}")

# Step 1: Incremental Read

@task
def read_unprocessed():
    raw_rows = supabase.table("weather_raw").select("*").execute().data

    enriched_rows = (
        supabase.table("weather_enriched")
        .select("date")
        .execute()
        .data
    )

    already_done = {row["date"] for row in enriched_rows}

    to_process = [
        row for row in raw_rows
        if row["date"] not in already_done
    ]

    print(f"Total raw records: {len(raw_rows)}")
    print(f"Already enriched: {len(already_done)}")
    print(f"Records to process: {len(to_process)}")

    return to_process

# Step 2: ML Transform

@task
def classify_records(raw_records):
    if not raw_records:
        return []

    predictions = classifier.predict(raw_records)

    classified_records = []

    for row, pred in zip(raw_records, predictions):
        classified_records.append({
            "date": row["date"],
            "good_for_running": pred.label == "good",
            "confidence": round(pred.probability, 4),
            "llm_summary": None
        })

    good_count = sum(
        1 for record in classified_records
        if record["good_for_running"]
    )

    probabilities = [
        record["confidence"]
        for record in classified_records
    ]

    print(f"Total classified records: {len(classified_records)}")
    print(f"Good for running: {good_count}")
    print(f"Not good for running: {len(classified_records) - good_count}")
    print(f"Confidence range: {min(probabilities):.4f} - {max(probabilities):.4f}")

    return classified_records

# System prompt for LLM enrichment

SYSTEM_PROMPT = (
    "You are writing a one-sentence running recommendation "
    "for a daily weather summary app. "
    "You will receive weather conditions for a single day "
    "and a machine learning prediction about whether the "
    "day is good for running. "
    "Write exactly one sentence that is direct, practical, "
    "and specific to the weather conditions. "
    "Keep the recommendation consistent with the model's "
    "prediction and do not invent weather conditions. "
    "Do not use bullet points, headers, or phrases like "
    "'Based on the data'."
)

def make_user_message(row, good_for_running, confidence):
    prediction_text = (
        "good for running"
        if good_for_running
        else "not ideal for running"
    )

    return (
        f"Date: {row['date']}\n"
        f"High: {row['temperature_2m_max']}°C\n"
        f"Low: {row['temperature_2m_min']}°C\n"
        f"Precipitation: {row['precipitation_sum']} mm\n"
        f"Max wind speed: {row['wind_speed_10m_max']} km/h\n"
        f"Model prediction: {prediction_text}\n"
        f"Probability of good running conditions: {confidence:.0%}"
    )

# Step 3: LLM Transform

@task
def enrich_records(raw_records, classified_records):
    by_date = {
        row["date"]: row for row in raw_records
    }

    for i, record in enumerate(classified_records, start=1):
        raw = by_date[record["date"]]

        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": make_user_message(
                            raw,
                            record["good_for_running"],
                            record["confidence"]
                        )
                    }
                ],
                max_tokens=100
            )

            summary = response.choices[0].message.content

            record["llm_summary"] = (
                (summary or "").strip()
                or "Recommendation unavailable."
            )

        except Exception as e:
            print(f"LLM error for {record['date']}: {e}")
            record["llm_summary"] = "Recommendation unavailable."

        if i % 50 == 0:
            print(f"Enriched {i}/{len(classified_records)} records")

    print(f"Total enriched records: {len(classified_records)}")

    return classified_records

# Step 4: Load

@task
def load_records(enriched_records):
    if not enriched_records:
        print("No records to load.")
        return 0

    result = (
        supabase.table("weather_enriched")
        .upsert(enriched_records, on_conflict="date")
        .execute()
    )

    loaded_count = len(result.data)

    print(f"Records upserted: {loaded_count}")

    return loaded_count

# Verify enriched records in Supabase

def verify_results():
    total_count = (
        supabase.table("weather_enriched")
        .select("date", count="exact")
        .limit(1)
        .execute()
        .count
    )

    sample_rows = (
        supabase.table("weather_enriched")
        .select("date,good_for_running,confidence,llm_summary")
        .order("date")
        .limit(5)
        .execute()
        .data
    )

    good_count = (
        supabase.table("weather_enriched")
        .select("date", count="exact")
        .eq("good_for_running", True)
        .limit(1)
        .execute()
        .count
    )

    print("\n--- Verification Results ---")
    print(f"Total enriched records: {total_count}")
    print(f"Good for running: {good_count}")
    print(f"Not good for running: {total_count - good_count}")

    print("\n--- Five Sample Records ---")

    for row in sample_rows:
        print(f"\nDate: {row['date']}")
        print(f"Good for running: {row['good_for_running']}")
        print(f"Confidence: {row['confidence']}")
        print(f"LLM summary: {row['llm_summary']}")

# Prefect flow for the double-transform pipeline

@flow(log_prints=True)
def double_transform_flow():
    print("Starting double-transform pipeline...")

    # Task 1: Read unprocessed records
    raw_records = read_unprocessed()

    if not raw_records:
        print("No new records to process.")
        verify_results()
        return

    # Task 2
    classified_records = classify_records(raw_records)

    # Task 3
    enriched_records = enrich_records(
        raw_records,
        classified_records
    )

    # Task 4
    loaded_count = load_records(enriched_records)

    print(f"Pipeline completed. Records loaded: {loaded_count}")

    verify_results()


if __name__ == "__main__":
    double_transform_flow()


# LLM Recommendation Evaluation

# I reviewed five sample recommendations and compared them against 
# the original weather conditions and ML classifier predictions. 
# All five recommendations agreed with the classifier's predictions 
# and followed the required one-sentence format.

# A particularly strong recommendation was generated for 2023-01-03. 
# The LLM referenced the high temperature of 24.5°C and precipitation, 
# explaining how wet conditions could create slippery surfaces and make 
# running less suitable. The recommendation provided a practical 
# explanation supported by the weather data.

# A weaker recommendation was generated for 2023-01-02. Although it 
# agreed with the ML prediction, it mentioned high humidity and strong 
# winds without sufficient support from the provided weather measurements. 
# The maximum wind speed was only 12.2 km/h, and the recommendation could 
# have been more specific by referencing the actual weather conditions.

# Overall, the LLM successfully translated structured weather data and ML 
# predictions into readable, practical recommendations. The SQL quality 
# check also confirmed that all 366 records had non-empty recommendations, 
# with zero missing or fallback summaries. However, reviewing only five 
# samples does not guarantee that every generated recommendation is accurate 
# or fully supported by the underlying data.

# Final Reflection

# The trained ML classifier was applied to weather data from Houston, Texas, 
# which differs from the location used to train the original model. Differences 
# in climate, seasonal patterns, and weather conditions could affect the model's 
# ability to generalize to an unfamiliar location. Although the classifier 
# successfully processed all 365 records in the current pipeline run, labeled 
# testing data would be necessary to evaluate its actual predictive accuracy in 
# Houston.

# The LLM cannot directly override the ML classifier's prediction because its 
# responsibility is limited to generating the llm_summary field. However, it 
# could still produce a recommendation that contradicts the classifier if it 
# misinterprets the weather data or fails to follow the prompt instructions. 
# This demonstrates why generated recommendations should be validated against 
# the original data and model predictions.

# Processing 50,000 records would significantly increase execution time and API 
# costs. Since the current pipeline processes records sequentially, scaling to a 
# larger dataset could take several hours and potentially exceed 10 hours, 
# depending on API response times and rate limits. I would improve the pipeline 
# by implementing pagination, batch processing, concurrent API requests, retry 
# mechanisms, and checkpointing. Incremental processing would also reduce 
# unnecessary API calls by ensuring that only new or unprocessed records are 
# enriched. These improvements would make the pipeline more efficient, scalable, 
# and reliable.