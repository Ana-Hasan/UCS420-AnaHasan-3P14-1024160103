import numpy as np
import pandas as pd

marks = np.array([[78, 85, 90],
                  [92, 88, 95],
                  [65, 70, 68],
                  [80, 75, 82]])

print("Shape:", marks.shape)
print("Dimensions:", marks.ndim)

total = np.sum(marks, axis=1)
print("Total marks per student:", total)

avg = np.mean(marks, axis=0)
print("Average marks per subject:", avg)

df = pd.DataFrame({"Student": ["Student 1", "Student 2", "Student 3", "Student 4"],
                   "Total Marks": total})
print(df)

top = np.argmax(total)
print("Topper:", df.loc[top, "Student"], "with", total[top], "marks")

print("Marks > 80:", marks[marks > 80])