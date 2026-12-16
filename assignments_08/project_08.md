# Week 8 Project

## Part A: Supabase Setup

My project environment is successfully set up. I installed the required Python dependencies, configured my Supabase credentials in a .env file, and successfully created the weather_raw and weather_enriched tables with Row Level Security disabled as instructed. I did not encounter any major issues during setup.

## Part B: Cloud Cost Analysis

## Part B: Cloud Cost Analysis

**Scenario A — Lightweight Compute:**

The estimated monthly cost for running a t3.micro EC2 instance for approximately 160 hours per month was $14.31. I thought this was surprisingly affordable than expected considering the amount of computing resources provided.

**Scenario B — Heavy Analytics Workload:**

The estimated monthly cost for the p3.2xlarge EC2 instance, db.m5.large RDS instance, and 1 TB of S3 Standard storage was $4,945.30. The most expensive service was the Amazon EC2 instance, which accounted for the largest portion of the overall cost.

**Comparison:**

The difference between the two scenarios demonstrates how much more expensive resource-intensive cloud computing can become, especially when using GPU-powered instances continuously. GPU instances are worthwhile when workloads require significant parallel processing, such as machine learning and deep learning. However, for lightweight applications or tasks that don't require GPU acceleration, a smaller instance is generally more cost-effective.

## Youtube Video

https://youtu.be/4nrB_2x_YJY