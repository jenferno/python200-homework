# Week 10: Warmup Exercises

# Part 1: ML vs. LLM in Pipelines

# Question 1

# The machine learning (ML) classifier analyzes numerical weather 
# data and predicts whether a particular day is suitable for running. 
# It also provides a probability score indicating how confident the 
# prediction is. The LLM then uses the weather conditions and the 
# ML prediction to generate a recommendation in natural language 
# that is easier for users to understand.

# The ML classifier is better suited for this task because it was 
# trained on structured weather data to recognize patterns and make 
# predictions. The LLM, on the other hand, is better suited for 
# generating human-readable recommendations because it can interpret 
# information and communicate it in natural language.

# Using an LLM to make the initial binary prediction could produce 
# less consistent results while also increasing processing time and 
# API costs. Similarly, using the ML classifier to generate 
# recommendations would not work because it was designed to predict 
# categories rather than generate natural language.

# Question 2

# 1. Converting a date string to a day of the week

# I would use deterministic code because this is a calculation with 
# a predictable result. Python's datetime library can convert a date 
# into the corresponding day of the week without requiring an ML 
# model or LLM.

# 2. Classifying a job posting based on freeform text

# I would use an LLM because job descriptions are written in natural 
# language and can describe experience levels in different ways. 
# An LLM can interpret the wording and identify whether a position 
# is entry-level, junior, or senior.

# 3. Predicting customer churn

# I would use a trained ML model because the task involves analyzing 
# structured data with 15 numerical features and labeled training 
# examples. The model can learn patterns from previous customer 
# behavior and use those patterns to predict the likelihood of a 
# customer leaving.

# 4. Normalizing inconsistent city names

# I would use deterministic code because a mapping dictionary can 
# standardize known variations of city names. This approach produces 
# consistent results without requiring a model to interpret the input.

# 5. Summing a column of revenue figures

# I would use deterministic code because addition follows fixed 
# mathematical rules and always produces a predictable result 
# when given the same inputs. Using an ML model or LLM for this 
# task would be unnecessary.

# Question 3

# Incremental processing means only processing new records or records 
# that have not already been processed, rather than running the entire 
# dataset through the pipeline every time. In this project, we compare 
# the dates in weather_raw against the dates in weather_enriched to 
# identify which records still need to be processed and enriched.

# This approach is important because it reduces unnecessary API calls, 
# processing time, and overall costs. For example, if the pipeline 
# reprocessed all 365 weather records every time it ran, it would 
# repeatedly send the same information to the LLM, even when those 
# records had already been processed.

# Although using upsert() prevents duplicate dates from being inserted 
# into the database, repeatedly processing existing records could still 
# overwrite previous recommendations with new LLM-generated responses. 
# Incremental processing helps preserve existing results, avoid 
# unnecessary work, and make the overall pipeline more efficient and 
# consistent.

# Part 2: Prompt Design

# Prompt Question 1

ALTERNATIVE_SYSTEM_PROMPT = (
    'You are a personal clothing recommendation assistant. Your task'
    'is to recommend appropriate clothing based on the provided weather' 
    'conditions. Consider factors such as temperature, humidity,' 
    'precipitation, wind speed, and overall weather conditions when' 
    'making recommendations. Suggest practical clothing items, such' 
    'as shirts, pants, jackets, sweaters, or raincoats, as well as' 
    'appropriate footwear and accessories when necessary. Adjust your' 
    'recommendations based on whether the weather is hot, cold, rainy,' 
    'windy, or humid. Keep your recommendations concise, practical, and' 
    'easy to understand. Explain why the recommended clothing is' 
    'appropriate for the given weather conditions. Do not make' 
    'assumptions about the weather beyond the information provided.'
    'Write exactly in two sentences. The first sentence states the weather'
    'conditions. The second sentence gives suggestions on what to wear.'
    'Be clear, straight to the point, and practical.'
)

# # The validation logic should be updated to ensure that the API response
# contains exactly two sentences rather than one. Empty responses or responses
# with fewer or more than two sentences should fail validation. If the response
# does not meet the requirements, the pipeline should either retry the API
# request or provide a predefined fallback recommendation to ensure a valid
# response is returned.

# Prompt Question 2

import time


def call_with_retry(client, messages, max_retries=3):
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model='gpt-4o-mini',
                messages=messages,
                max_tokens=100
            )
            return response

        except Exception as e:
            print(f'Attempt {attempt + 1} failed: {e}')

            if attempt < max_retries:
                time.sleep(2)

    return None


# This retry approach is useful in production pipelines because temporary
# network issues or API failures can interrupt the processing workflow.
# Retrying unsuccessful requests increases reliability and gives the pipeline
# another opportunity to complete the operation. Returning None when all
# retry attempts fail allows the pipeline to handle permanent errors gracefully
# without causing the entire process to stop.