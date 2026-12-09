import pandas as pd

path = "/Users/sauravkumar/Desktop/Coding/GenAi/3Dec_/sample pdf/student_marks_100.xlsx"

df = pd.read_excel(path)
# print(df)
# print(dir(pd))

sheets = pd.read_excel(path, sheet_name=None)

print(sheets.keys())