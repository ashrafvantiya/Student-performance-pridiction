"""Creates student_data.csv. The data is SYNTHETIC (simulated), not real student records."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)          # fixed seed: same data every run
n = 1000

hours = rng.uniform(0.5, 9, n).round(1)          # study hours per day
attendance = rng.uniform(40, 100, n).round(1)    # percent
previous = rng.normal(65, 13, n).clip(30, 100).round(1)
assignments = rng.integers(0, 11, n)             # completed out of 10
sleep = rng.normal(7, 1.2, n).clip(4, 10).round(1)

# Final score = weighted mix of the inputs + random noise
score = (2.6 * hours + 0.22 * attendance + 0.36 * previous + 1.1 * assignments
         - 1.8 * np.abs(sleep - 7.5) - 2 + rng.normal(0, 4.5, n)).clip(0, 100).round(1)

pd.DataFrame({
    "study_hours": hours, "attendance": attendance, "previous_score": previous,
    "assignments_done": assignments, "sleep_hours": sleep, "final_score": score,
}).to_csv("student_data.csv", index=False)
print("Saved student_data.csv with", n, "rows")
