import pandas as pd
import psycopg2
import time

# Retry loop — keeps trying until Postgres is ready
def connect_with_retry(retries=10, delay=3):
    for attempt in range(retries):
        try:
            conn = psycopg2.connect(
                host="db",
                port=5432,
                database="athletes",
                user="postgres",
                password="secret"
            )
            print("Connected to database!")
            return conn
        except psycopg2.OperationalError as e:
            print(f"Attempt {attempt + 1}/{retries} failed — retrying in {delay}s...")
            time.sleep(delay)
    raise Exception("Could not connect to database after multiple attempts")

conn = connect_with_retry()

df = pd.read_sql("SELECT * FROM athletes", conn)
conn.close()

print("\n=== Athlete Report ===")
print(df.to_string(index=False))
print(f"\nAvg speed:   {round(df['speed'].mean(), 2)}")
print(f"Top scorers: {df[df['score'] >= 85]['name'].tolist()}")