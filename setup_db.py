"""
setup_db.py
Creates data/sales.db (SQLite) with ~180 sample sales records
spread across the last 3 months. Run this once before starting the app.
"""

import sqlite3
import random
from datetime import date, timedelta

random.seed(42)  # deterministic sample data

DB_PATH = "data/sales.db"

PRODUCTS = [
    ("Laptop Pro 14", "Electronics", 78000),
    ("Wireless Mouse", "Electronics", 900),
    ("Office Chair", "Furniture", 6500),
    ("Standing Desk", "Furniture", 15000),
    ("ERP License (Annual)", "Software", 45000),
    ("CRM License (Annual)", "Software", 38000),
    ("Noise Cancelling Headset", "Electronics", 5200),
    ("Monitor 27-inch", "Electronics", 14000),
]

REGIONS = ["Mumbai", "Delhi", "Bangalore", "Pune", "Chennai"]
SALESPEOPLE = ["Rahul Sharma", "Priya Nair", "Aman Verma", "Sneha Iyer", "Karan Mehta"]


def build_database():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS sales")
    cur.execute(
        """
        CREATE TABLE sales (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sale_date TEXT NOT NULL,
            product TEXT NOT NULL,
            category TEXT NOT NULL,
            region TEXT NOT NULL,
            salesperson TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            amount REAL NOT NULL
        )
        """
    )

    today = date.today()
    start_date = today - timedelta(days=90)

    rows = []
    num_days = (today - start_date).days
    for _ in range(180):
        day_offset = random.randint(0, num_days)
        sale_date = start_date + timedelta(days=day_offset)
        product, category, unit_price = random.choice(PRODUCTS)
        region = random.choice(REGIONS)
        salesperson = random.choice(SALESPEOPLE)
        quantity = random.randint(1, 5)
        amount = round(unit_price * quantity * random.uniform(0.95, 1.05), 2)

        rows.append(
            (sale_date.isoformat(), product, category, region, salesperson, quantity, amount)
        )

    cur.executemany(
        """
        INSERT INTO sales (sale_date, product, category, region, salesperson, quantity, amount)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )

    conn.commit()
    conn.close()
    print(f"Created {DB_PATH} with {len(rows)} sample sales records.")


if __name__ == "__main__":
    build_database()
