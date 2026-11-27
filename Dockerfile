FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY employee_attrition_hpt.py .
COPY data/ ./data/
COPY src/ ./src/
COPY reports/ ./reports/

CMD ["python", "employee_attrition_hpt.py"]