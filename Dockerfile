FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# build data, models and dashboard inside the image
RUN python generate_data.py && python weather_model.py && python delivery_model.py && python export_dashboard.py
EXPOSE 8000
CMD ["python", "serve.py"]
