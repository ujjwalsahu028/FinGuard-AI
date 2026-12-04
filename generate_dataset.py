import pandas as pd
import random

random.seed(42)

transactions = []

for i in range(1, 10001):

    transaction = {
        "transaction_id": i,
        "country": random.choice([
            "Singapore",
            "Malaysia",
            "Indonesia",
            "Thailand",
            "Vietnam",
            "Philippines"
        ]),
        "amount": round(random.uniform(5, 5000), 2),
        "status": random.choices(
            ["Success", "Failed"],
            weights=[92, 8]
        )[0],
        "payment_method": random.choice([
            "Wallet",
            "Card",
            "Bank"
        ])
    }

    transactions.append(transaction)

df = pd.DataFrame(transactions)

df.to_csv("transactions_large.csv", index=False)

print("Dataset generated successfully!")
print("Total Transactions:", len(df))
print(df.head())