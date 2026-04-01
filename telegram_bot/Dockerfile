FROM python:3.9-slim

WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY telegram_bot/requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Create directory structure
RUN mkdir -p /app/source /app/processed_data /app/logs

# Copy the application files
COPY telegram_bot/*.py /app/
COPY telegram_bot/*.sh /app/
COPY source/ /app/source/

# Set environment variables
ENV PYTHONPATH=/app

# Command to run the bot
CMD ["python", "run_bot.py"] 