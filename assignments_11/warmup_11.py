from prefect import task, get_run_logger


# --- Section 1: Prefect Orchestration ---

# Question 1:

# A @task represents an individual unit of work within 
# a Prefect workflow. It allows Prefect to monitor 
# execution, track task status, record logs, and 
# automatically retry the task if an error occurs. 
# A @flow organizes and coordinates multiple tasks 
# into a complete workflow. It manages how tasks are 
# executed and provides an overall view of the pipeline's 
# execution and status. I wouldn't decorate a temperature 
# conversion. A Celsius-to-Fahrenheit conversion 
# is a simple, predictable calculation that does not depend 
# on external services or require independent monitoring and 
# retries. A regular Python function is sufficient 


# Question 2:

@task(retries=3, retry_delay_seconds=30)
def call_api():
    pass


# Question 3:

# I would start by opening the Prefect UI and locating the 
# failed flow run. From there, I would identify the transform 
# task and review its execution logs and traceback to 
# understand why it failed.

# The traceback would help me identify the type of exception, 
# the error message, and the specific line of code where the 
# failure occurred. Based on that information, I could investigate 
# whether the issue originated from the ML model, an API request, 
# database operations, or another part of the transformation process. 
# Since load_enriched depends on the successful completion of transform, 
# it would not run after the transformation task failed.


# --- Section 2: Production Patterns ---

# Question 1:

# The raise_for_status() method raises an exception when an HTTP 
# request returns an unsuccessful status code, such as a 500 server 
# error. This allows Prefect to recognize that the task failed and 
# retry it based on the configured retry settings.

# Simply printing an error message does not stop the task from 
# continuing to execute. As a result, the pipeline could process 
# invalid or incomplete data, potentially causing additional failures 
# in downstream tasks or inserting incorrect records into the database. 
# Raising an exception ensures that failures are properly handled 
# before the pipeline continues.


# Question 2:

# Why use upsert instead of insert when restarting
# a pipeline that previously failed?

# The upsert() method allows the pipeline to insert new records or 
# update existing records based on a specified conflict column, such 
# as the date.

# If the pipeline is restarted after a failure, records that have 
# already been saved can be updated instead of inserted again. This 
# prevents duplicate records and allows the pipeline to resume 
# processing more safely.

# Using a regular insert() operation could create duplicate records 
# or trigger primary key constraint errors when the same data is 
# loaded more than once. Using upsert() makes the pipeline more 
# reliable and supports safe, repeatable execution.


# Question 3:

@task
def log_enrichment(enrichment_records):
    logger = get_run_logger()
    logger.info(f"Enrichment records: {len(enrichment_records)}")


# Question 4:

# The incremental check identifies which records have already been 
# enriched and processes only those that are still missing enrichment 
# data. This helps maintain idempotency by preventing unnecessary 
# changes to records that have already been processed.

# Without this check, the pipeline would classify every record again 
# and send repeated requests to the OpenAI API. This would increase 
# processing time and API costs while performing work that has already 
# been completed.

# Additionally, the LLM could generate different summaries for the 
# same weather conditions each time it is called. Although upsert() 
# prevents duplicate dates, it could still overwrite existing 
# summaries with newly generated responses. Incremental processing 
# helps preserve previously generated results and makes the pipeline
# more efficient and consistent.