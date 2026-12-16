import os
from datetime import date
from dotenv import load_dotenv
from supabase import create_client

# Part 1: Warmup

# --- Supabase Connection ---

# Q1
# To connect to a Supabase project using supabase-py, you need
# the project's URL and its anon API key.

# The project URL identifies your Supabase project, while the
# anon key provides the credentials needed to access it based
# on the project's configured permissions.

# Both values can be retrieved from your Supabase dashboard
# under Project Settings > API.

# For security, avoid storing credentials directly in your code.
# Instead, keep them in a .env file and add that file to
# .gitignore to prevent sensitive information from being
# accidentally uploaded to GitHub.


# Q2

def get_client():
    load_dotenv(override=True)

    url = os.getenv('SUPABASE_URL')
    key = os.getenv('SUPABASE_KEY')

    if not url or not key:
        raise ValueError('Missing Supabase URL or API key.')

    print(f'Loaded URL: {url}')

    return create_client(url, key)

# Q3
# Row Level Security (RLS) is a database feature that
# restricts access to specific rows based on the security
# policies assigned to each user.

# For this course, RLS was turned off to make database
# interactions easier and allow Python scripts to access
# and modify records without setting up additional policies.

# In a production environment, RLS should be enabled to
# protect sensitive information and control user access.
# For example, banking or healthcare applications use
# security policies to ensure users can only view or modify
# records they have permission to access.


# --- CRUD Operations ---

# Q1

def insert_test_record(supabase):
    record = {
        'date': date.today().isoformat(),
        'temperature_2m_max': 18.5,
        'temperature_2m_min': 8.2,
        'precipitation_sum': 2.5,
        'wind_speed_10m_max': 15.0
    }

    response = supabase.table('weather_raw').insert(record).execute()

    print('Record inserted successfully!')
    print(response.data)


# The initial execution successfully inserted a weather record
# into the database.

# When the function was executed again, it returned error 23505
# because the date column is the primary key and does not allow
# duplicate values.

# To prevent duplicate key errors, we can use upsert() instead
# of insert(), specifying the date column as the conflict target.

# This allows the database to insert a new record if the date
# does not already exist or update the existing record if a
# matching date is found.

# Q2

def get_records_by_date_range(supabase, start, end):
    response = (
        supabase.table('weather_raw')
        .select('*')
        .gte('date', start)
        .lte('date', end)
        .execute()
    )

    return response.data

# Q3

# insert() creates a new database record. However, it will
# return an error if a record with the same primary key
# already exists.

# upsert() provides more flexibility by inserting a new
# record when the primary key does not exist or updating
# the existing record when a match is found.

# For example, insert() is useful when registering a new
# customer with a unique customer ID.

# In comparison, upsert() is useful for regularly importing
# daily weather data because it prevents duplicate records
# by updating existing entries when necessary.

def safe_upsert(supabase, records):
    response = (
        supabase.table('weather_raw')
        .upsert(records, on_conflict='date')
        .execute()
    )

    print(f'Rows affected: {len(response.data)}')

# --- Idempotency ---

# Q1

# Idempotency ensures that executing the same operation
# multiple times produces the same final result without
# introducing unintended changes or duplicate records.
# This is especially important in data pipelines, where
# processes can fail due to network interruptions, server
# errors, or other unexpected issues.
# For example, imagine a pipeline designed to load 365 days
# of weather data that stops after successfully inserting
# the first 200 records. Restarting the pipeline with insert() 
# could result in duplicate key errors when it attempts to load 
# recordsthat are already stored in the database.

# Using upsert() solves this issue by updating the existing
# 200 records and inserting the remaining 165 records.
# This approach prevents duplicate entries, improves
# pipeline reliability, and allows data processes to
# recover safely after unexpected failures.

# Run and Test Functions

if __name__ == '__main__':
    supabase = get_client()

    records = get_records_by_date_range(
        supabase, '2026-11-01', '2026-11-30'
    )

    print('Records within the date range:')
    print(records)

    safe_upsert(supabase, records)